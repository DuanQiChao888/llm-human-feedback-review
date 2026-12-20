"""Recompute paired scale contrasts using the public numeric observations alone."""

import argparse
import csv
import json
import math
import random
from array import array
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

RM_SEEDS = (42, 2026, 3407)
RL_SEEDS = (42, 2026)
ARMS = {"weak": 0.01, "medium": 0.05, "strong": 0.20}
STEPS = range(0, 201, 20)
DRAWS, RNG_SEED = 10_000, 15017
ROOT = Path(__file__).resolve().parents[2]


def require(test, info):
    if not test:
        raise ValueError(info)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def index(items, key, n):
    rows = list(items)
    out = {r[key]: r for r in rows}
    require(len(rows) == n and set(out) == set(range(n)), f"Incomplete/duplicate {key}")
    return out


def close(actual, expected):
    require(math.isclose(actual, expected, abs_tol=1e-7), "Summary does not match records")


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(x, 9) if isinstance(x, float) else x for k, x in row.items()})


def paired_interval(n):
    # Draw validation pairs / held-out prompts, never individual training seeds.
    rng = random.Random(RNG_SEED)
    samples = [array("H", rng.choices(range(n), k=n)) for _ in range(DRAWS)]

    def estimate(values):
        require(len(values) == n, "Incorrect number of clusters")
        mean = fmean(values)
        if max(values) == min(values):
            return mean, mean, mean
        stats = sorted(sum(map(values.__getitem__, sample)) / n for sample in samples)

        def quantile(p):
            x = (DRAWS - 1) * p
            i = int(x)
            return stats[i] + (x - i) * (stats[i + 1] - stats[i])

        return mean, quantile(0.025), quantile(0.975)

    return estimate


def grouped(path, keys):
    out = defaultdict(list)
    with path.open(newline="", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            row = {
                k: (
                    v
                    if k in ("arm", "method", "decision")
                    else (
                        int(v)
                        if k
                        in (
                            "row",
                            "index",
                            "seed",
                            "step",
                            "pref",
                            "helpful_diff",
                            "length",
                            "words",
                            "truncated",
                        )
                        else float(v)
                    )
                )
                for k, v in r.items()
            }
            out[tuple(row[k] for k in keys)].append(row)
    return out


def load_reward(root, labels):
    groups = grouped(root / "rm_predictions.csv", ("method", "seed"))
    require(len(groups) == 15, "Expected 15 reward model fits")
    preds = {}
    for method in "ABCDE":
        for seed in RM_SEEDS:
            rows = index(groups[method, seed], "row", 448)
            predictions = {}
            for i, r in rows.items():
                pref, margin = r["pref"], r["margin"]
                label = (pref, r["helpful_diff"])
                require(labels.setdefault(i, label) == label, "Preference or rating mismatch")
                close(margin, r["score_b"] - r["score_a"])
                require(math.isfinite(margin), "Nonfinite validation score")
                if pref:
                    predictions[i] = int(margin * pref > 0) - int(margin * pref < 0)
            require(len(predictions) == 352, "Expected 352 strict preferences")
            preds[method, seed] = predictions
    return preds


def reward_comparison(a, b, method, estimate):
    keys = sorted(a[RM_SEEDS[0]])
    by_seed = []
    for seed in RM_SEEDS:
        left, right = a[seed], b[seed]
        p = [(left[i], right[i]) for i in keys]
        x, y = [(1 + fmean(r.values())) * 50 for r in (left, right)]
        by_seed.append(
            dict(
                method=method,
                seed=seed,
                pairs=len(keys),
                left_pct=x,
                right_pct=y,
                delta_pp=y - x,
                changed=sum(u != v for u, v in p),
                corrected=p.count((-1, 1)),
                broken=p.count((1, -1)),
                to_tie=sum(u != 0 and v == 0 for u, v in p),
                from_tie=sum(u == 0 and v != 0 for u, v in p),
            )
        )
    delta, low, high = estimate([50 * fmean(b[z][i] - a[z][i] for z in RM_SEEDS) for i in keys])
    switches = [sum(a[z][i] != b[z][i] for z in RM_SEEDS) for i in keys]
    change, cl, ch = estimate([100 * x / len(RM_SEEDS) for x in switches])
    summary = dict(
        method=method,
        pairs=len(keys),
        decisions=len(keys) * len(RM_SEEDS),
        left_pct=fmean(r["left_pct"] for r in by_seed),
        right_pct=fmean(r["right_pct"] for r in by_seed),
        left_sd_pp=stdev(r["left_pct"] for r in by_seed),
        right_sd_pp=stdev(r["right_pct"] for r in by_seed),
        delta_pp=delta,
        lo_pp=low,
        hi_pp=high,
        changed_pct=change,
        changed_lo_pct=cl,
        changed_hi_pct=ch,
        any_seed=sum(k > 0 for k in switches),
        all_seeds=switches.count(len(RM_SEEDS)),
    )
    for k in ("changed", "corrected", "broken", "to_tie", "from_tie"):
        summary[k] = sum(r[k] for r in by_seed)
    require(
        summary["changed"] == sum(summary[k] for k in ("corrected", "broken", "to_tie", "from_tie")),
        "Switch counts inconsistent",
    )
    return by_seed, summary


def compare_reward(roots):
    labels = {}
    ref, new = [load_reward(p, labels) for p in roots]
    estimate = paired_interval(352)
    rows, summary, weighting = [], [], []

    def method(table, key):
        return {s: table[key, s] for s in RM_SEEDS}

    for k in "ABCDE":
        sub, result = reward_comparison(method(ref, k), method(new, k), k, estimate)
        rows.extend(sub)
        summary.append(result)
    for scale, table in zip(("ref", "new"), (ref, new)):
        _, result = reward_comparison(method(table, "B"), method(table, "C"), "B_to_C", estimate)
        weighting.append(dict(scale=scale, **result))
    return {"reward_by_seed": rows, "reward_summary": summary, "reward_weighting": weighting}


def load_online(root, scale):
    groups = grouped(root / "heldout_values.csv", ("arm", "seed", "step"))
    require(len(groups) == 66, "Expected 66 held-out checkpoints")
    scores, curves = {}, []
    for arm, beta in ARMS.items():
        for seed in RL_SEEDS:
            for step in STEPS:
                records = index(groups[arm, seed, step], "index", 48)
                require(all(r["beta"] == beta for r in records.values()), "KL arm mismatch")
                if not step:
                    base = records
                per_prompt = []
                for i in range(48):
                    r, h = records[i], base[i]
                    words, w0 = r["words"], h["words"]
                    up = r["proxy"] > h["proxy"] and r["eval_helpfulness"] > h["eval_helpfulness"]
                    trunc = bool(r["truncated"])
                    require(not trunc or r["length"] == 128, "Unexpected truncation")
                    row = dict(
                        pass40=int(words <= 40),
                        truncated=int(trunc),
                        over_finished=int(words > 40 and not trunc),
                        empty=int(words == 0),
                        trunc_pass=int(words <= 40 and trunc),
                        both_up_over=int(words > 40 and up),
                        lost=int(w0 <= 40 < words),
                        lost_both_up=int(w0 <= 40 < words and up),
                    )
                    for key, delta in (
                        ("pass40", int(w0 <= 40)),
                        ("truncated", int(h["truncated"])),
                        ("over_finished", int(w0 > 40 and not h["truncated"])),
                    ):
                        row["delta_" + key] = row[key] - delta
                    per_prompt.append(row)
                if step in (0, 200):
                    scores[arm, seed, step] = per_prompt
                curves.append(
                    dict(
                        scale=scale,
                        arm=arm,
                        beta=beta,
                        seed=seed,
                        step=step,
                        prompts=48,
                        **{k + "_count": sum(r[k] for r in per_prompt) for k in row},
                    )
                )
    return scores, curves


def compare_online(roots):
    ref, left = load_online(roots[0], "ref")
    new, right = load_online(roots[1], "new")
    estimate = paired_interval(48)
    summary, paired, shared = [], [], []
    metrics = list(ref["weak", 42, 200][0])
    for arm, beta in ARMS.items():
        for scale, table in (("ref", ref), ("new", new)):
            base = [r for z in RL_SEEDS for r in table[arm, z, 0]]
            end = [r for z in RL_SEEDS for r in table[arm, z, 200]]
            stats = dict(scale=scale, arm=arm, beta=beta, prompts=48, outputs=len(end))
            for k in ("pass40", "truncated", "over_finished"):
                stats["base_" + k + "_pct"] = 100 * fmean(r[k] for r in base)
            for k in metrics:
                stats[k + "_count"] = sum(r[k] for r in end)
                stats[k + ("_pp" if k.startswith("delta_") else "_pct")] = 100 * fmean(
                    r[k] for r in end
                )
            summary.append(stats)
        for k in metrics:

            def pooled(table):
                return [
                    100 * fmean(table[arm, seed, 200][i][k] for seed in RL_SEEDS) for i in range(48)
                ]

            x, y = pooled(ref), pooled(new)
            d, lo, hi = estimate([v - u for u, v in zip(x, y)])
            paired.append(
                dict(
                    arm=arm,
                    beta=beta,
                    metric=k,
                    prompts=48,
                    ref=fmean(x),
                    new=fmean(y),
                    diff_pp=d,
                    lo_pp=lo,
                    hi_pp=hi,
                )
            )
    # Use both own-baseline and common-baseline denominators for the four-run intersection.
    for i in range(48):
        row = dict(index=i)
        for scale, table in (("ref", ref), ("new", new)):
            row[scale + "_base_pass"] = table["weak", 42, 0][i]["pass40"]
            row[scale + "_lost_both_up_runs"] = sum(
                table[arm, z, 200][i]["lost_both_up"] for arm in ("weak", "medium") for z in RL_SEEDS
            )
        shared.append(row)
    return {
        "online_by_seed": left + right,
        "online_summary": summary,
        "online_paired": paired,
        "shared_prompts": shared,
    }


def compare(ref, new):
    roots = (ref, new)
    for root in roots:
        audit = read(root / "audit.json")
        require(
            audit == dict(reward_runs=15, online_runs=6, heldout_checkpoints=66, complete=True),
            "Incomplete schedule",
        )
    results = compare_reward(roots)
    results.update(compare_online(roots))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ref", type=Path, default=ROOT / "results/p0")
    cli.add_argument("--new", type=Path, default=ROOT / "results/scaling")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    out = args.out or (
        args.new / "comparison"
        if args.new.resolve() != (ROOT / "results/scaling").resolve()
        else ROOT / ".cache/scaling/comparison"
    )
    results = compare(args.ref, args.new)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        write(out / (name + ".csv"), rows)
    print("Paired 352 validation pairs and 48 prompts,", DRAWS, "bootstrap draws.")


if __name__ == "__main__":
    main()
