"""Paired method/transfer/learning-budget comparisons on the exact same held-out pairs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from common import OUTPUT, PROTO, TASKS, baseline_rows, check_scores, csv_file, mark, means, read
from context_ablation import contrasts


def check_table(path, expected):
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected):
        raise ValueError(f"Incorrect row count in {path}")
    for line, (row, ref) in enumerate(zip(rows, expected), 2):
        if row != {key: str(value) for key, value in ref.items()}:
            raise ValueError(f"Recomputed values differ in {path}:{line}")


def check_membership(out, lexical):
    with (out / "train_sample.csv").open(encoding="utf8", newline="") as stream:
        training = list(csv.DictReader(stream))
    size = max(PROTO["budgets"])
    if len(training) != size * len(TASKS):
        raise ValueError("Incorrect training sample size")
    heldout = {r["prompt_hash"] for r in lexical.values()}
    for task in TASKS:
        rows = [r for r in training if r["subset"] == task]
        hashes = {r["prompt_hash"] for r in rows}
        if (
            len(hashes) != size
            or hashes & heldout
            or len({int(r["source_line"]) for r in rows}) != size
            or sorted(int(r["priority_rank"]) for r in rows) != list(range(1, size + 1))
        ):
            raise ValueError(f"Repeated, missing or test-overlapping training prompts: {task}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Read-only: recompute five tables, including the context ablation",
    )
    args = p.parse_args()
    out = args.output
    lexical = read(out / "tfidf_scores.csv")
    gpt = read(out / "gpt2_scores.csv")
    baselines = {(r["subset"], int(r["source_line"])): r for r in baseline_rows()}
    if lexical.keys() != gpt.keys() or lexical.keys() != baselines.keys():
        raise ValueError("Methods must use exactly the same test rows")
    if len({r["prompt_hash"] for r in lexical.values()}) != len(lexical):
        raise ValueError("Repeated normalized test prompt")
    lengths = read(OUTPUT.parent / "hh_length_pairs.csv")
    if args.verify:
        check_membership(out, lexical)
    metrics = []
    diffs = []
    budgets = []
    all_marks = []
    for ti, task in enumerate(TASKS):
        other = TASKS[1 - ti]
        matched = sorted(k for k in baselines if k[0] == task)
        if len(matched) != 256:
            raise ValueError(f"Expected 256 pairs for {task}")
        rng = np.random.default_rng(PROTO["seed"] + ti)
        boot = rng.integers(len(matched), size=(5000, len(matched)))
        scores = {}
        for k in matched:
            b = baselines[k]
            row = lexical[k]
            if (
                row["prompt_hash"] != gpt[k]["prompt_hash"]
                or b["prompt_sha256"] != lengths[k]["prompt_sha256"]
            ):
                raise ValueError(f"Mismatched test prompt: {k}")
            length = mark(int(lengths[k]["chosen_chars"]) - int(lengths[k]["rejected_chars"]))
            if length != float(b["length_match"]):
                raise ValueError(f"Length decision differs from character counts: {k}")
            marks = {
                "length": length,
                "deberta": check_scores(b, reward=True),
                "gpt2": check_scores(gpt[k]),
            }
            for domain in TASKS:
                for n in PROTO["budgets"]:
                    field = f"tfidf_{domain}_{n}"
                    marks[field] = mark(row[field])
            for name, value in marks.items():
                scores.setdefault(name, []).append(value)
            all_marks.append({"task": task, "source_line": k[1], **marks})
        scores = {k: np.array(v) for k, v in scores.items()}
        for label, t in [
            ("length", "length"),
            ("outside_tfidf", f"tfidf_{other}_8000"),
            ("inside_tfidf", f"tfidf_{task}_8000"),
            ("deberta", "deberta"),
            ("gpt2", "gpt2"),
        ]:
            x = scores[t]
            point, lo, hi = means(x, boot)
            metrics.append(
                dict(
                    task=task,
                    method=label,
                    pairs=len(x),
                    wins=int((x == 1).sum()),
                    ties=int((x == 0.5).sum()),
                    agreement=point,
                    lo95=lo,
                    hi95=hi,
                )
            )
        same = f"tfidf_{task}_8000"
        outside = f"tfidf_{other}_8000"
        comparisons = [
            ("in_minus_out", same, outside),
            ("gpt2_minus_deberta", "gpt2", "deberta"),
            ("gpt2_minus_length", "gpt2", "length"),
            ("in_minus_length", same, "length"),
            ("gpt2_minus_in", "gpt2", same),
        ]
        for name, left, right in comparisons:
            a, b = scores[left], scores[right]
            estimate, lo, hi = means(a - b, boot)
            diffs.append(
                dict(
                    task=task,
                    contrast=name,
                    difference=estimate,
                    lo95=lo,
                    hi95=hi,
                    left_strictly_better=int((a > b).sum()),
                    right_strictly_better=int((a < b).sum()),
                    equal=int((a == b).sum()),
                )
            )
        for train_task in TASKS:
            for n in PROTO["budgets"]:
                x = scores[f"tfidf_{train_task}_{n}"]
                rate, lo, hi = means(x, boot)
                budgets.append(
                    dict(
                        train_task=train_task,
                        test_task=task,
                        train_pairs=n,
                        test_pairs=len(x),
                        agreement=rate,
                        lo95=lo,
                        hi95=hi,
                    )
                )
    tables = [
        ("agreement", metrics),
        ("paired_differences", diffs),
        ("budget_transfer", budgets),
        ("paired_outcomes", all_marks),
    ]
    if args.verify:
        tables.append(("context_ablation", contrasts(out)))
    for file, rows in tables:
        path = out / (file + ".csv")
        if args.verify:
            check_table(path, rows)
        else:
            csv_file(path, rows)
    print(f"{'Verified' if args.verify else 'Wrote'} {len(tables)} tables for 512 fixed pairs.")


if __name__ == "__main__":
    main()
