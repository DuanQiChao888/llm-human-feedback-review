"""Reproduce the cross-scale tables without models or private response text."""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import subprocess
import sys

from adapt import EDITS, P0, source
from compare_scales import ARMS, ROOT, RL_SEEDS, STEPS, compare, grouped, index, read, require


def rows(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def match(actual, expected, name, atol=1e-12):
    require(list(actual) == list(expected), f"Unexpected columns in {name}")
    for key, value in expected.items():
        found = actual[key]
        if isinstance(value, str):
            require(found == value, f"{name}: {key}: {found} != {value}")
        else:
            require(
                isfinite(value) and isclose(float(found), value, abs_tol=atol, rel_tol=1e-12),
                f"{name}: {key}: {found} != {value}",
            )


def check_paired(ref, new):
    rebuilt = compare(ref, new)
    for name, calculated in rebuilt.items():
        actual = rows(new / "comparison" / (name + ".csv"))
        require(len(actual) == len(calculated), f"Missing observations in {name}")
        for i, (found, expected) in enumerate(zip(actual, calculated)):
            match(found, expected, f"{name} row {i}", atol=5.1e-10)
    print("Paired: 7 tables recomputed with 10,000 paired bootstrap samples.")


def check_fixed(ref, new):
    folder = new / "comparison"
    metadata = read(folder / "fixed_review.json")
    require(
        metadata["scorer"] == "1.5B"
        and metadata["B"] == "B_42"
        and metadata["E"] == "E_2026"
        and metadata["rows"] == 3168
        and 0 <= metadata["control_max_abs_error"] < 1e-4,
        "Incorrect fixed-scorer metadata",
    )
    keys = ("arm", "seed", "step")
    left, right = [grouped(p / "heldout_values.csv", keys) for p in (ref, new)]
    outputs = grouped(folder / "fixed_15_by_prompt.csv", keys)
    summaries = rows(folder / "fixed_15_summary.csv")
    require(len(outputs) == len(summaries) == 66, "Incorrect fixed-scorer grid")
    position = 0
    for arm, beta in ARMS.items():
        for seed in RL_SEEDS:
            for step in STEPS:
                key = (arm, seed, step)
                a, b, scores = [index(table[key], "index", 48) for table in (left, right, outputs)]
                if step == 0:
                    initial = scores
                averages = dict(arm=arm, beta=beta, seed=seed, step=step)
                for i, r in scores.items():
                    expected = dict(
                        averages,
                        index=i,
                        B15_on_05=r["B15_on_05"],
                        B15_on_15=b[i]["proxy"],
                        E15_on_05=r["E15_on_05"],
                        E15_on_15=b[i]["eval_helpfulness"],
                    )
                    for head in ("B15", "E15"):
                        for scale in ("05", "15"):
                            level = f"{head}_on_{scale}"
                            expected[f"{head}_change_{scale}"] = expected[level] - initial[i][level]
                    expected.update(pass_05=int(a[i]["words"] <= 40), pass_15=int(b[i]["words"] <= 40))
                    match(r, expected, f"fixed {key}, index {i}")
                for metric in list(scores[0])[5:]:
                    averages[metric] = mean(r[metric] for r in scores.values())
                match(summaries[position], averages, f"fixed summary {key}")
                position += 1
    print("Fixed scorers: 3,168 aligned scores, 66 summaries, changes and word limits verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, default=ROOT / "results/p0")
    parser.add_argument("--new", type=Path, default=ROOT / "results/scaling")
    args = parser.parse_args()
    for name in EDITS:
        source(name)
    for dataset in (args.ref, args.new):
        subprocess.run(
            [sys.executable, "-B", str(P0 / "verify.py"), "--results", str(dataset)], check=True
        )
    check_paired(args.ref, args.new)
    check_fixed(args.ref, args.new)


if __name__ == "__main__":
    main()
