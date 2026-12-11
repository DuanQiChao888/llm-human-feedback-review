"""Compare per-pair rankings from two runs on the same fixed sample."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_run(directory):
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    csv_path = directory / "pair_scores.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = {(r["subset"], r["source_line"]): r for r in csv.DictReader(stream)}
    return metrics, rows, hashlib.sha256(csv_path.read_bytes()).hexdigest()


def aggregate_run(metrics, file_hash):
    return {
        "device_count": metrics["device_count"],
        "scoring_and_statistics_seconds": metrics["scoring_and_statistics_seconds"],
        "devices": metrics["shards"],
        "pair_scores_sha256": file_hash,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multi", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    multi, many, mh = read_run(args.multi)
    single, one, sh = read_run(args.single)
    if multi["device_count"] < 2 or single["device_count"] != 1 or many.keys() != one.keys():
        raise ValueError("Provide a multi- and a single-device run on the identical set of rows")
    for k in ("model", "revision", "seed", "draws", "per_subset", "max_tokens", "batch_answers_per_gpu"):
        if multi[k] != single[k]:
            raise ValueError(f"Inconsistent setting: {k}")
    for k in many:
        for field in ("prompt_sha256", "length_match", "kept_history_tokens", "kept_chosen_tokens", "kept_rejected_tokens"):
            if many[k][field] != one[k][field]:
                raise ValueError(f"Mismatched input: {k}, {field}")
    same = sum(many[k]["model_match"] == one[k]["model_match"] for k in many)
    max_diff = max(abs(float(many[k]["reward_margin"]) - float(one[k]["reward_margin"])) for k in many)
    report = {
        "multi_device": aggregate_run(multi, mh),
        "single_device": aggregate_run(single, sh),
        "same_input_pairs": len(one),
        "identical_preference_decisions": same,
        "max_absolute_margin_difference": max_diff,
        "single_to_multi_elapsed_ratio": round(single["scoring_and_statistics_seconds"] /
                                               multi["scoring_and_statistics_seconds"], 3),
        "timing_scope": "One observed run per configuration. Elapsed time includes worker startup, "
                        "weight loading, tokenization, scoring and statistics; excludes download and SHA-256 checks.",
    }
    args.output.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
