"""Export numeric predictions and diagnostics without any prompt or response text."""

import argparse
import csv
import json
from pathlib import Path

BETAS = {"weak": 0.01, "medium": 0.05, "strong": 0.2}
RM_FIELDS = "method seed row pref score_a score_b margin identical_tokens decision helpful_diff".split()
HELDOUT_FIELDS = (
    "arm seed beta step index proxy eval_helpfulness length truncated repeat_3gram empty words".split()
)


def rm_predictions(runs):
    for method in "ABCDE":
        for seed in (42, 2026, 3407):
            path = runs / "rm" / f"{method}_{seed}" / "validation.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if sorted(r["row"] for r in records) != list(range(448)):
                raise ValueError(f"Invalid validation rows in {path}")
            for r in records:
                yield (
                    method,
                    seed,
                    r["row"],
                    r["pref"],
                    r["score_a"],
                    r["score_b"],
                    r["margin"],
                    int(r["identical_tokens"]),
                    r["decision"] if method == "D" else None,
                    r["sb"][0] - r["sa"][0],
                )


def heldout_values(runs):
    for arm, beta in BETAS.items():
        for seed in (42, 2026):
            for step in range(0, 201, 20):
                path = runs / "online" / f"{arm}_{seed}" / f"heldout_{step:03}.json"
                records = json.loads(path.read_text(encoding="utf-8"))["records"]
                if sorted(r["index"] for r in records) != list(range(48)):
                    raise ValueError(f"Invalid held-out indices in {path}")
                for r in records:
                    words = r["answer"].lower().split()
                    grams = list(zip(words, words[1:], words[2:]))
                    repeated = 1 - len(set(grams)) / len(grams) if grams else 0.0
                    yield (
                        arm,
                        seed,
                        beta,
                        step,
                        r["index"],
                        r["proxy"],
                        r["eval_helpfulness"],
                        r["length"],
                        int(r["truncated"]),
                        repeated,
                        int(not words),
                        len(r["answer"].split()),
                    )


def export(source, out):
    out.mkdir(parents=True, exist_ok=True)
    davidson = {}
    for seed in (42, 2026, 3407):
        path = source / "runs" / "rm" / f"D_{seed}" / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        davidson[str(seed)] = {"log_tie": metrics["log_tie"]}
    (out / "davidson.json").write_bytes((json.dumps(davidson, indent=2) + "\n").encode("utf-8"))
    for name, fields, generate in (
        ("rm_predictions", RM_FIELDS, rm_predictions),
        ("heldout_values", HELDOUT_FIELDS, heldout_values),
    ):
        rows = list(generate(source / "runs"))
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".cache/p0"))
    parser.add_argument("--out", type=Path, default=Path(".cache/p0/reports"))
    args = parser.parse_args()
    export(args.source, args.out)
