"""Run the HH length baseline and HelpSteer2 annotator-agreement study on CPU."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fetch_data import HERE, LOCK, acquire, default_cache

ROLE = "\n\nAssistant:"


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            yield line_number, json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sign(value):
    return int(value > 0) - int(value < 0)


def csv_file(out, rows):
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ci(values):
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def cluster_bootstrap(values, groups, draws, rng):
    """Resample entire prompt histories; keep the original pair-weighted estimand."""
    totals = defaultdict(lambda: [0.0, 0])
    for group, value in zip(groups, values):
        totals[group][0] += value
        totals[group][1] += 1
    summed = np.asarray(list(totals.values()), dtype=np.float64)
    rates = []
    for start in range(0, draws, 100):
        take = min(100, draws - start)
        pick = rng.integers(len(summed), size=(take, len(summed)))
        counts = summed[pick].sum(axis=1)
        rates.extend(counts[:, 0] / counts[:, 1])
    return np.asarray(rates)


def read_hh(path, key):
    counts = Counter()
    pairs = []
    for line, row in records(path):
        counts["raw_pairs"] += 1
        a_hist, a_marker, chosen = row["chosen"].rpartition(ROLE)
        b_hist, b_marker, rejected = row["rejected"].rpartition(ROLE)
        if not a_marker or not b_marker:
            counts["missing_assistant_marker"] += 1
            continue
        if a_hist != b_hist:
            counts["different_histories"] += 1
            continue
        chosen, rejected = chosen.strip(), rejected.strip()
        if not chosen or not rejected:
            counts["empty_response"] += 1
            continue
        if chosen == rejected:
            counts["identical_responses"] += 1
            continue
        pairs.append({
            "subset": key, "source_line": line, "prompt_sha256": digest(a_hist),
            "chosen_chars": len(chosen), "rejected_chars": len(rejected),
            "chosen_words": len(chosen.split()), "rejected_words": len(rejected.split()),
        })
    exclusion = {k: counts[k] for k in (
        "raw_pairs", "missing_assistant_marker", "different_histories", "empty_response",
        "identical_responses")}
    exclusion["usable_pairs"] = len(pairs)
    return pairs, exclusion


def length_study(paths, out, draws, seeds):
    all_rows, rate_rows, group_sets = [], [], {}
    stage = {}
    estimates = {}
    for subset in ("helpful", "harmless"):
        pairs, stage[subset] = read_hh(paths[subset], subset)
        groups = [p["prompt_sha256"] for p in pairs]
        group_sets[subset] = set(groups)
        stage[subset]["unique_prompts"] = len(set(groups))
        all_rows.extend(pairs)
        for measure in ("chars", "words"):
            marks = [sign(p[f"chosen_{measure}"] - p[f"rejected_{measure}"]) for p in pairs]
            values = [(s + 1) / 2 for s in marks]
            boot = cluster_bootstrap(values, groups, draws, next(seeds))
            estimates[subset, measure] = (float(np.mean(values)), boot)
            lo, hi = ci(boot)
            rate_rows.append({
                "subset": subset, "unit": measure, "pairs": len(marks),
                "longer_chosen": marks.count(1), "shorter_chosen": marks.count(-1),
                "equal_length": marks.count(0), "agreement": float(np.mean(values)),
                "ci95_low": lo, "ci95_high": hi,
            })
    overlap = len(group_sets["helpful"] & group_sets["harmless"])
    if overlap:
        raise ValueError("The fixed split assumptions changed: shared prompt histories across subsets")
    diff_rows = []
    for measure in ("chars", "words"):
        helpful, hboot = estimates["helpful", measure]
        harmless, sboot = estimates["harmless", measure]
        lower, upper = ci(hboot - sboot)
        diff_rows.append({
            "contrast": "helpful_minus_harmless", "unit": measure,
            "difference": helpful - harmless, "ci95_low": lower, "ci95_high": upper,
        })
    csv_file(out / "hh_length_pairs.csv", all_rows)
    csv_file(out / "hh_length_summary.csv", rate_rows)
    return {"filtering": stage, "cross_subset_prompt_overlap": overlap,
            "rates": rate_rows, "contrasts": diff_rows}


def agreement_study(path, out, draws, seeds):
    split_counts = Counter()
    rows = []
    for line, record in records(path):
        split_counts[record["split"]] += 1
        if record["split"] != "val":
            continue
        val_line = split_counts["val"]
        votes = [r["strength"] for r in record["all_preferences_unprocessed"]]
        if not votes or any(type(v) is not int or v not in range(-3, 4) for v in votes):
            raise ValueError(f"Unexpected preference vote at line {line}")
        a = sum(v < 0 for v in votes)
        b = sum(v > 0 for v in votes)
        t = sum(v == 0 for v in votes)
        if len(votes) < 2:
            group = "one_vote"
        elif a and b:
            group = "opposing_preferences"
        elif t and (a or b):
            group = "ties_and_one_direction"
        else:
            group = "same_direction"
        # agreement among all unordered rater pairs, treating a tie as a third label
        matching = sum(n * (n - 1) // 2 for n in (a, b, t))
        total = len(votes) * (len(votes) - 1) // 2
        rows.append({"file_line_1based": line, "validation_row_1based": val_line,
                     "prompt_sha256": digest(record["prompt"]),
                     "response1_sha256": digest(record["response_1"]),
                     "response2_sha256": digest(record["response_2"]),
                     "n_votes": len(votes), "prefer_response1": a, "tie_votes": t,
                     "prefer_response2": b, "raw_strengths": "|".join(map(str, votes)),
                     "published_strength": record["preference_strength"], "direction_group": group,
                     "same_direction_rater_pairs": matching, "possible_rater_pairs": total})
    multi = [r for r in rows if r["n_votes"] >= 2]
    groups = [r["prompt_sha256"] for r in multi]
    agree = [int(r["direction_group"] == "same_direction") for r in multi]
    opposing = [int(r["direction_group"] == "opposing_preferences") for r in multi]
    same, opposed = sum(agree), sum(opposing)
    n = len(multi)
    by_raters = []
    for size in sorted({r["n_votes"] for r in multi}):
        bucket = [r for r in multi if r["n_votes"] == size]
        by_raters.append({"n_raters": size, "pairs": len(bucket),
                          "same_direction": sum(r["direction_group"] == "same_direction" for r in bucket),
                          "opposing_preferences": sum(r["direction_group"] == "opposing_preferences" for r in bucket),
                          "ties_and_one_direction": sum(r["direction_group"] == "ties_and_one_direction" for r in bucket)})
    by_published = []
    for strength in sorted({abs(r["published_strength"]) for r in multi}):
        bucket = [r for r in multi if abs(r["published_strength"]) == strength]
        by_published.append({"abs_published_strength": strength, "pairs": len(bucket),
                             "with_opposing_votes": sum(r["direction_group"] == "opposing_preferences" for r in bucket)})
    detail = Counter(r["direction_group"] for r in rows)
    csv_file(out / "helpsteer2_val_annotations.csv", rows)
    csv_file(out / "helpsteer2_by_rater_count.csv", by_raters)
    csv_file(out / "helpsteer2_by_published_strength.csv", by_published)
    same_comparisons = sum(r["same_direction_rater_pairs"] for r in multi)
    all_comparisons = sum(r["possible_rater_pairs"] for r in multi)
    example = next(r for r in rows if r["prompt_sha256"] ==
                   "e0bb8a678792ce797b071c31f9d90434f735878e55c295862b200e3677e1d495")
    return {"all_split_counts": dict(split_counts), "validation_pairs": len(rows),
            "used_pairs": n, "unique_prompts": len(set(groups)), "annotations": sum(r["n_votes"] for r in rows),
            "direction_group_counts": dict(detail), "individual_tie_votes": sum(r["tie_votes"] for r in rows),
            "same_direction_rate": same / n, "same_direction_ci95": ci(cluster_bootstrap(agree, groups, draws, next(seeds))),
            "opposing_preferences_rate": opposed / n, "opposing_preferences_ci95": ci(cluster_bootstrap(opposing, groups, draws, next(seeds))),
            "same_direction_rater_pairs": same_comparisons, "all_rater_pairs": all_comparisons,
            "pooled_pairwise_agreement": same_comparisons / all_comparisons,
            "by_n_raters": by_raters, "by_published_strength": by_published, "case": example}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=default_cache())
    parser.add_argument("--output", type=Path, default=HERE.parent / "results")
    parser.add_argument("--offline", action="store_true", help="verify and reuse the three cached .gz files")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    paths = {key: acquire(key, args.cache_dir, args.offline) for key in LOCK}
    args.output.mkdir(parents=True, exist_ok=True)
    children = np.random.SeedSequence(args.seed).spawn(6)
    seeds = iter(np.random.default_rng(s) for s in children)
    results = {"schema_version": 1, "seed": args.seed, "bootstrap_draws": args.draws,
               "length": length_study(paths, args.output, args.draws, seeds),
               "agreement": agreement_study(paths["pref"], args.output, args.draws, seeds)}
    (args.output / "metrics.json").write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
