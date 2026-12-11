"""Paired method/transfer/learning-budget comparisons on the exact same held-out pairs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from common import OUTPUT, PROTO, TASKS, baseline_rows, csv_file


def read(path):
    with path.open(encoding="utf8", newline="") as s:
        data = list(csv.DictReader(s))
    idx = {(r["subset"], int(r["source_line"])): r for r in data}
    assert len(data) == len(idx)
    return idx


def means(values, indices):
    return np.round(np.mean(values), 9), *np.round(
        np.percentile(values[indices].mean(1), [2.5, 97.5]), 9
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    out = args.output
    lexical = read(out / "tfidf_scores.csv")
    gpt = read(out / "gpt2_scores.csv")
    baselines = {(r["subset"], int(r["source_line"])): r for r in baseline_rows()}
    assert lexical.keys() == gpt.keys() == baselines.keys()
    metrics = []
    diffs = []
    budgets = []
    all_marks = []
    for ti, task in enumerate(TASKS):
        other = TASKS[1 - ti]
        matched = sorted(k for k in baselines if k[0] == task)
        assert len(matched) == 256 and len(
            {lexical[k]["prompt_hash"] for k in matched}
        ) == len(matched)
        rng = np.random.default_rng(PROTO["seed"] + ti)
        boot = rng.integers(len(matched), size=(5000, len(matched)))
        scores = {}
        for k in matched:
            b = baselines[k]
            row = lexical[k]
            assert row["prompt_hash"] == gpt[k]["prompt_hash"]
            mark = lambda v: 0.5 + 0.5 * np.sign(float(v))
            marks = {
                "length": float(b["length_match"]),
                "deberta": float(b["model_match"]),
                "gpt2": mark(gpt[k]["margin"]),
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
    for file, rows in [
        ("agreement", metrics),
        ("paired_differences", diffs),
        ("budget_transfer", budgets),
        ("paired_outcomes", all_marks),
    ]:
        csv_file(out / (file + ".csv"), rows)
    print("Compared five approaches on 512 fixed pairs.")


if __name__ == "__main__":
    main()
