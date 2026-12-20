"""Recompute reported statistics from public numeric records using the standard library."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from export import BETAS, HELDOUT_FIELDS, RM_FIELDS

RESULTS = Path(__file__).resolve().parents[2] / "results"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, fields=None):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        if fields:
            check(rows.fieldnames == fields, f"Unexpected columns in {path.name}")
        return list(rows)


def index(rows, *keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        check(key not in result, f"Duplicate key {key}")
        result[key] = row
    return result


def group(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def compare(row, **expected):
    for name, value in expected.items():
        actual = float(row[name])
        check(
            isclose(actual, value, rel_tol=1e-11, abs_tol=1e-12),
            f"{name}: found {actual!r}, expected {value!r}",
        )


def agreement(rows):
    return mean(
        0.5 if float(r["margin"]) == 0 else float(float(r["margin"]) * int(r["pref"]) > 0) for r in rows
    )


def check_reward(root):
    labels = [r for r in read(RESULTS / "paper_reproduction/pairs.csv") if r["split"] == "val"]
    check(len(labels) == 448, "Unexpected validation labels")
    pred = group(read(root / "rm_predictions.csv", RM_FIELDS), "method", "seed")
    by_seed = index(read(root / "reward_by_seed.csv"), "method", "seed")
    summary = index(read(root / "reward_by_method.csv"), "method")
    davidson = json.loads((root / "davidson.json").read_text(encoding="utf-8"))
    check(set(davidson) == {"42", "2026", "3407"}, "Missing Davidson parameters")
    expected = {(m, s) for m in "ABCDE" for s in ("42", "2026", "3407")}
    check(set(pred) == set(by_seed) == expected, "Unexpected reward run set")
    check(set(summary) == {(m,) for m in "ABCDE"}, "Unexpected methods")
    for (method, seed), rows in pred.items():
        check(sorted(int(r["row"]) for r in rows) == list(range(448)), "Validation indices")
        for r in rows:
            label = labels[int(r["row"])]
            compare(
                r,
                pref=int(label["preference_B_minus_A"]),
                helpful_diff=int(label["helpfulness"]),
                margin=float(r["score_b"]) - float(r["score_a"]),
            )
            check(r["decision"] in (("-1", "0", "1") if method == "D" else ("",)), "Decision")
            if method == "D":
                delta = float(r["margin"])
                logits = [-delta / 2, davidson[seed]["log_tie"], delta / 2]
                compare(r, decision=logits.index(max(logits)) - 1)
            check(r["identical_tokens"] in ("0", "1"), "Token equality flag")
        report = by_seed[method, seed]
        ordered = [r for r in rows if int(r["pref"]) != 0]
        check(len(ordered) == 352, "Non-tie count")
        compare(
            report,
            n=len(ordered),
            n_human_tie=448 - len(ordered),
            agreement=agreement(ordered),
            identical_inputs=sum(int(r["identical_tokens"]) for r in rows),
            steps=212 if method in "BC" else 272,
            train_pairs=6766 if method in "BC" else 8677,
        )
        for i, key in enumerate(("weak", "medium", "strong"), 1):
            compare(report, **{key: agreement([r for r in ordered if abs(int(r["pref"])) == i])})
        if method == "D":
            correct = sum(
                int(r["decision"]) == ((int(r["pref"]) > 0) - (int(r["pref"]) < 0)) for r in rows
            )
            compare(report, davidson_three_way=correct / 448)
    for (method,), report in summary.items():
        compare(report, seeds=3)
        for key in ("agreement", "weak", "medium", "strong"):
            values = [float(row[key]) for (m, s), row in by_seed.items() if m == method]
            compare(report, **{key + "_mean": mean(values), key + "_seed_sd": stdev(values)})
    print("Reward: 15 fits, 6,720 predictions paired to published rating differences.")


def check_online(root):
    runs = index(read(root / "online_by_run.csv"), "arm", "seed")
    steps = group(read(root / "online_steps.csv"), "arm", "seed")
    checkpoints = index(read(root / "heldout_checkpoints.csv"), "arm", "seed", "step")
    values = group(read(root / "heldout_values.csv", HELDOUT_FIELDS), "arm", "seed", "step")
    expected = {(arm, seed) for arm in BETAS for seed in ("42", "2026")}
    expected_checkpoints = {(a, s, str(t)) for a, s in expected for t in range(0, 201, 20)}
    check(set(runs) == set(steps) == expected, "Unexpected online run set")
    check(set(checkpoints) == set(values) == expected_checkpoints, "Unexpected checkpoints")
    fields = dict(
        proxy="proxy",
        eval_helpfulness="eval_helpfulness",
        length="length",
        repeat_3gram="repeat_3gram",
        trunc_rate="truncated",
        empty_rate="empty",
    )
    for key, rows in values.items():
        arm, seed, step = key
        check(sorted(int(r["index"]) for r in rows) == list(range(48)), f"Prompt indices at {key}")
        for r in rows:
            compare(r, beta=BETAS[arm], empty=int(int(r["words"]) == 0))
            check(0 < int(r["length"]) <= 128 and int(r["words"]) >= 0, f"Lengths at {key}")
            check(
                r["truncated"] in ("0", "1") and (r["truncated"] == "0" or int(r["length"]) == 128),
                f"Truncation at {key}",
            )
            check(0 <= float(r["repeat_3gram"]) <= 1, f"Repetition at {key}")
        estimates = {k: mean(float(r[v]) for r in rows) for k, v in fields.items()}
        base = checkpoints[arm, seed, "0"]
        changes = {
            k + "_vs_initial": v - float(base[k]) for k, v in estimates.items() if k != "empty_rate"
        }
        compare(checkpoints[key], beta=BETAS[arm], n=48, **estimates, **changes)
    for (arm, seed), report in runs.items():
        records = sorted(steps[arm, seed], key=lambda r: int(r["step"]))
        check([int(r["step"]) for r in records] == list(range(1, 201)), "Missing training step")
        for i, r in enumerate(records, 1):
            compare(r, trajectories=i * 16, beta=BETAS[arm])
            check(all(isfinite(float(x)) for k, x in r.items() if k != "arm"), "Nonfinite step")
        last = checkpoints[arm, seed, "200"]
        changes = {
            k + "_vs_initial": float(last[k + "_vs_initial"])
            for k in ("proxy", "eval_helpfulness", "length", "trunc_rate")
        }
        compare(
            report,
            beta=BETAS[arm],
            total_steps=200,
            trajectories=3200,
            avg_kl_last20=mean(float(r["kl"]) for r in records[-20:]),
            train_s=sum(float(r["step_s"]) for r in records),
            eval_s=sum(float(checkpoints[arm, seed, str(t)]["seconds"]) for t in range(0, 201, 20)),
            **changes,
        )
    print("Online: 6 runs, 1,200 steps, 66 checkpoints and 3,168 prompt-level scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS / "p0")
    root = parser.parse_args().results
    check_reward(root)
    check_online(root)
    audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    check(
        audit == dict(reward_runs=15, online_runs=6, heldout_checkpoints=66, complete=True),
        "Incomplete audit",
    )


if __name__ == "__main__":
    main()
