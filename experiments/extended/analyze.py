"""Recompute three conditional preference analyses from the released per-pair records."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from run import ci, cluster_bootstrap, csv_file, sign

SUBSETS = ("helpful", "harmless")
BANDS = ("[1,1.25)", "[1.25,1.5)", "[1.5,2)", "[2,infinity)")
SEED, DRAWS = 20261211, 5000


def load_rows(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected input checksum for {path.name}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(values, prompts, seed_key):
    estimate = float(np.mean(values))
    replicates = cluster_bootstrap(values, prompts, DRAWS,
                                  np.random.default_rng(np.random.SeedSequence([SEED, seed_key])))
    low, high = ci(replicates)
    return {"n_pairs": len(values), "n_prompts": len(set(prompts)),
            "rate": round(estimate, 8), "ci95_low": round(low, 8), "ci95_high": round(high, 8)}


def length_bands(pairs):
    result = []
    for si, subset in enumerate(SUBSETS):
        bins = [[] for _ in BANDS]
        for row in (r for r in pairs if r["subset"] == subset):
            chosen, rejected = int(row["chosen_chars"]), int(row["rejected_chars"])
            longer, shorter = max(chosen, rejected), min(chosen, rejected)
            band = sum(longer * denominator >= shorter * numerator
                       for numerator, denominator in ((5, 4), (3, 2), (2, 1)))
            bins[band].append((row["prompt_sha256"], (1 + sign(chosen - rejected)) / 2))
        for bi, values in enumerate(bins):
            prompts, match = zip(*values)
            result.append({"subset": subset, "bin": bi + 1, "length_ratio": BANDS[bi],
                           "longer_chosen": match.count(1), "equal": match.count(.5),
                           "shorter_chosen": match.count(0),
                           **summarize(match, prompts, 10 * si + bi)})
    return result


def aggregate_votes(rows):
    cross = Counter()
    details = []
    for row in rows:
        votes = [int(v) for v in row["raw_strengths"].split("|")]
        if len(votes) != int(row["n_votes"]) or not all(abs(v) <= 3 for v in votes):
            raise ValueError("Invalid source vote")
        released = sign(int(row["published_strength"]))
        majority = sign(sum(sign(v) for v in votes))
        intensity = sign(sum(votes))
        details.append({"file_line": row["file_line_1based"], "prompt_sha256": row["prompt_sha256"],
                        "published": released, "majority": majority, "intensity_sum": intensity,
                        "sum_strength": sum(votes), "raw_votes": row["raw_strengths"]})
        for method, modified in (("majority", majority), ("intensity_sum", intensity)):
            cross[method, released, modified] += 1
    cells = [{"method": method, "published": released, "recomputed": recomputed,
              "pairs": cross[method, released, recomputed]}
             for method in ("majority", "intensity_sum") for released in (-1, 0, 1)
             for recomputed in (-1, 0, 1)]
    return cells, details


def reward_strata(rows, published):
    strata, members, sensitivity = [], [], []
    for si, subset in enumerate(SUBSETS):
        sub = [r for r in rows if r["subset"] == subset]
        ranked = sorted(sub, key=lambda r: (abs(float(r["reward_margin"])), int(r["source_line"])))
        if len(ranked) % 4 or len(ranked) < 4:
            raise ValueError("The released sample is expected to split into four equal groups")
        size = len(ranked) // 4
        for q in range(4):
            data = ranked[q*size:(q+1)*size]
            margins = [abs(float(r["reward_margin"])) for r in data]
            values = [float(r["model_match"]) for r in data]
            prompts = [r["prompt_sha256"] for r in data]
            strata.append({"subset": subset, "quartile": q+1, "abs_margin_min": min(margins),
                           "abs_margin_max": max(margins), "matched": values.count(1),
                           "ties": values.count(.5), **summarize(values, prompts, 100+10*si+q)})
            for row in data:
                members.append({"subset": subset, "source_line": row["source_line"],
                                "prompt_sha256": row["prompt_sha256"], "quartile": q+1,
                                "abs_margin": abs(float(row["reward_margin"])),
                                "model_match": row["model_match"], "length_match": row["length_match"]})
        full_input = [r for r in ranked if all(r["raw_"+field+"_tokens"] == r["kept_"+field+"_tokens"]
                                                for field in ("history","chosen","rejected"))]
        for label, data in (("all", ranked), ("no_truncation", full_input)):
            model = [float(r["model_match"]) for r in data]
            length = [float(r["length_match"]) for r in data]
            prompts = [r["prompt_sha256"] for r in data]
            difference = np.asarray(model) - np.asarray(length)
            stat = summarize(difference, prompts, 200+10*si+int(label=="all"))
            if label == "all":
                reference = published[subset]
                if abs(float(np.mean(difference))-reference["paired_difference"]) > 1e-10:
                    raise ValueError("The baseline delta does not match the original calculation")
                stat["ci95_low"], stat["ci95_high"] = [
                    round(endpoint, 8) for endpoint in reference["paired_difference_ci95"]]
            sensitivity.append({"subset": subset, "condition": label,
                                "model_rate": round(float(np.mean(model)),8),
                                "length_rate": round(float(np.mean(length)),8),
                                "model_minus_length": stat.pop("rate"), **stat})
    return strata, members, sensitivity


def selective_coverage(members):
    """Condition on the original score bands and reuse each draw for retained and full sets."""
    groups = {}
    estimates = {}
    for si, subset in enumerate(SUBSETS):
        for q in range(1,5):
            data = [r for r in members if r["subset"]==subset and r["quartile"]==q]
            observed = [float(r["model_match"]) for r in data]
            prompts = [r["prompt_sha256"] for r in data]
            if len(observed) != 64 or len(set(prompts)) != 64:
                raise ValueError("Coverage expects 64 distinct prompt histories per stratum")
            groups[subset,q] = observed
            rng = np.random.default_rng(np.random.SeedSequence([SEED,300+10*si+q]))
            estimates[subset,q] = cluster_bootstrap(observed,prompts,DRAWS,rng)
    coverage = []
    differences = []
    for minimum in range(1,5):
        row = {"coverage":(5-minimum)/4, "min_quartile":minimum}
        combined = []
        for subset in SUBSETS:
            scores = [value for q in range(minimum,5) for value in groups[subset,q]]
            row.update({subset+"_pairs":len(scores), subset+"_wins":int(sum(scores)),
                        subset+"_rate":round(float(np.mean(scores)),8)})
            combined.extend(scores)
        row.update(pooled_pairs=len(combined), pooled_wins=int(sum(combined)),
                   pooled_rate=round(float(np.mean(combined)),8))
        coverage.append(row)
    draws_by_task = {}
    for subset in SUBSETS:
        all_four = [estimates[subset,q] for q in range(1,5)]
        draws_by_task[subset] = all_four[-1] - np.mean(all_four,axis=0)
    draws_by_task["pooled"] = np.mean(list(draws_by_task.values()),axis=0)
    for population, draws in draws_by_task.items():
        diff = coverage[-1][population+"_wins"]/coverage[-1][population+"_pairs"] - (
            coverage[0][population+"_wins"]/coverage[0][population+"_pairs"])
        low,high = ci(draws)
        differences.append({"population":population,"q4_minus_all":round(diff,8),
                            "ci95_low":round(low,8),"ci95_high":round(high,8)})
    return coverage,differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=EXP.parent/"results")
    parser.add_argument("--output", type=Path)
    config = parser.parse_args()
    results = config.results_dir
    out = config.output or results/"extended"
    out.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((results/"reproduction.json").read_text("utf-8"))["result_sha256"]
    neural = json.loads((results/"neural/device_comparison.json").read_text("utf-8"))["multi_device"]
    hh = length_bands(load_rows(results/"hh_length_pairs.csv", receipt["hh_length_pairs.csv"]))
    cross, details = aggregate_votes(load_rows(results/"helpsteer2_val_annotations.csv",
                                               receipt["helpsteer2_val_annotations.csv"]))
    original = json.loads((results/"neural/metrics.json").read_text("utf-8"))["subsets"]
    strata, members, sensitivity = reward_strata(
        load_rows(results/"neural/pair_scores.csv", neural["pair_scores_sha256"]),
        {row["subset"]: row for row in original})
    coverage, differences = selective_coverage(members)
    if sum(r["n_pairs"] for r in hh) != 4642 or len(details) != 448 or len(members) != 512:
        raise ValueError("Input partitions did not recover the reviewed samples")
    for name, data in (("length_bands", hh), ("aggregation_cells", cross),
                       ("aggregation_items", details), ("reward_quartiles", strata),
                       ("reward_items", members), ("truncation_sensitivity", sensitivity),
                       ("reward_coverage", coverage), ("coverage_change", differences)):
        csv_file(out/(name+".csv"), data)
    print(f"Verified inputs and analyzed {sum(r['n_pairs'] for r in hh)} HH pairs, "
          f"{len(details)} vote records and {len(members)} frozen-model comparisons.")


if __name__ == "__main__":
    main()
