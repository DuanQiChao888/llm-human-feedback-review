"""Reconstruct HelpSteer2-Preference Figure 1 and compare five paired rating differences."""

import argparse
import csv
import gzip
import hashlib
import json
import io
import statistics
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results/paper_reproduction"
REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
HOST = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/" + REVISION
SOURCES = {
    "train": ("train.jsonl.gz", "c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713"),
    "validation": (
        "validation.jsonl.gz",
        "610eeb5289494d613c4c0f70aade2df8df0b499f3a24e76d232f74e6909d010a",
    ),
    "pref": (
        "preference/preference.jsonl.gz",
        "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b",
    ),
}
DIMS = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")


def source(name, cache):
    relative, wanted = SOURCES[name]
    path = cache / (name + ".jsonl.gz")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, delete=False) as output:
            temporary = Path(output.name)
        try:
            with urlopen(HOST + "/" + relative, timeout=90) as stream:
                temporary.write_bytes(stream.read())
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != wanted:
                raise ValueError("Unexpected bytes for " + relative)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in stream:
            yield json.loads(row)


def table_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf8")


def sign(x):
    return (x > 0) - (x < 0)


def match_source(cache):
    ratings = {}
    duplicates = 0
    for split in ("train", "validation"):
        for row in source(split, cache):
            record = (split, tuple(row[d] for d in DIMS))
            identifier = (row["prompt"], row["response"])
            if identifier in ratings:
                duplicates += 1
                if ratings[identifier] != record:
                    raise ValueError("Conflicting duplicate single-response rating")
            ratings[identifier] = record
    prompts = set()
    identities = set()
    identical = set()
    pairs = []
    for line, row in enumerate(source("pref", cache), 1):
        split = row["split"]
        prompts.add(row["prompt"])
        identity = (row["prompt"], frozenset((row["response_1"], row["response_2"])))
        if identity in identities:
            raise ValueError(f"Repeated comparison at source line {line}")
        identities.add(identity)
        if row["response_1"] == row["response_2"]:
            identical.add(line)
        a = ratings[(row["prompt"], row["response_1"])]
        b = ratings[(row["prompt"], row["response_2"])]
        if a[0] != b[0] or a[0] != {"train": "train", "val": "validation"}[split]:
            raise ValueError("A matched comparison crossed an official split")
        delta = {key: sb - sa for key, sa, sb in zip(DIMS, a[1], b[1])}
        pairs.append(
            {
                "source_line": line,
                "split": split,
                "preference_B_minus_A": row["preference_strength"],
                **delta,
            }
        )
    distinct = [r for r in pairs if r["source_line"] not in identical]
    same = [r for r in distinct if r["helpfulness"] == 0]
    print(
        json.dumps(
            {
                "unique_prompts": len(prompts),
                "identical_response_lines": sorted(identical),
                "distinct_response_pairs": len(distinct),
                "equal_rating_in_distinct_pairs": len(same),
                "preference_winner_in_equal_rating": sum(
                    r["preference_B_minus_A"] != 0 for r in same
                ),
                "pearson_in_distinct_pairs": statistics.correlation(
                    [r["helpfulness"] for r in distinct],
                    [r["preference_B_minus_A"] for r in distinct],
                ),
            }
        )
    )
    return pairs, len(ratings), duplicates


def read_released(directory):
    with (directory / "pairs.csv").open(encoding="utf8", newline="") as stream:
        pairs = [
            {k: v if k == "split" else int(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/paper_reproduction")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute published statistics offline from pairs.csv without writing files",
    )
    args = parser.parse_args()
    if args.verify:
        pairs = read_released(args.out)
        # These two source-level counts require the original text. Verify only
        # the statistics identifiable from the public comparison rows here.
        released = json.loads((args.out / "summary.json").read_text("utf8"))
        unique_keys = released["unique_prompt_response_keys"]
        duplicates = released["identical_duplicate_records"]
    else:
        pairs, unique_keys, duplicates = match_source(args.cache)
    if Counter(r["split"] for r in pairs) != {"train": 8677, "val": 448}:
        raise ValueError("The fixed HelpSteer2 split counts changed")
    for line, row in enumerate(pairs, 1):
        if (
            row["source_line"] != line
            or row["preference_B_minus_A"] not in range(-3, 4)
            or any(row[d] not in range(-4, 5) for d in DIMS)
        ):
            raise ValueError(f"Invalid or out-of-order pair on line {line}")
    n = len(pairs)

    counts = Counter((r["helpfulness"], r["preference_B_minus_A"]) for r in pairs)
    with (Path(__file__).with_name("figure1_published.csv")).open(encoding="utf8") as fh:
        original = {
            (int(x["delta_helpfulness"]), int(x["preference"])): float(x["paper_percent"])
            for x in csv.DictReader(fh)
        }
    cells = []
    for h in range(4, -5, -1):
        for s in range(-3, 4):
            freq = 100 * counts[h, s] / n
            cells.append(
                {
                    "delta_helpfulness": h,
                    "preference": s,
                    "pairs": counts[h, s],
                    "raw_percent": round(freq, 6),
                    "paper_percent": original[h, s],
                    "matches_1dp": round(freq, 1) == original[h, s],
                }
            )
    attributes = []
    for split in ("all", "train", "val"):
        group = [r for r in pairs if split == "all" or r["split"] == split]
        y = [r["preference_B_minus_A"] for r in group]
        for attr in DIMS:
            x = [r[attr] for r in group]
            correct = sum(sign(a) == sign(b) for a, b in zip(x, y))
            non_ties = [(a, b) for a, b in zip(x, y) if a and b]
            attributes.append(
                {
                    "split": split,
                    "attribute": attr,
                    "n": len(y),
                    "pearson": round(statistics.correlation(x, y), 8),
                    "matched_direction_or_tie": correct,
                    "direction_3way": round(correct / len(y), 8),
                    "both_non_tied": len(non_ties),
                    "agreement_both_non_tied": round(
                        sum(sign(a) == sign(b) for a, b in non_ties) / len(non_ties), 8
                    ),
                }
            )
    equal = sum(r["helpfulness"] == 0 for r in pairs)
    prefer = sum(r["helpfulness"] == 0 and r["preference_B_minus_A"] != 0 for r in pairs)
    summary = {
        "fixed_revision": REVISION,
        "pairs": n,
        "split_counts": dict(Counter(r["split"] for r in pairs)),
        "unique_prompt_response_keys": unique_keys,
        "identical_duplicate_records": duplicates,
        "pearson_published": 0.9024,
        "pearson_recomputed": attributes[0]["pearson"],
        "heatmap_rounded_matches": sum(r["matches_1dp"] for r in cells),
        "heatmap_cells": len(cells),
        "equal_rating_pairs": equal,
        "equal_rating_non_tied_preference": prefer,
        "recomputed_percent": round(100 * prefer / equal, 6),
        "paper_reported_percent": 45.5,
        "from_rounded_figure_percent": round(100 * (1 - 14.6 / 26.8), 6),
    }
    outputs = {
        name + ".csv": table_bytes(rows)
        for name, rows in (("pairs", pairs), ("heatmap", cells), ("attributes", attributes))
    }
    outputs["summary.json"] = (json.dumps(summary, indent=2) + "\n").encode("utf8")
    if args.verify:
        if summary["heatmap_rounded_matches"] != 63:
            raise ValueError("Not all 63 cells match the published table")
        for name, content in outputs.items():
            if (args.out / name).read_bytes() != content:
                raise ValueError(f"Recomputed values differ: {name}")
        print(
            f"Verified {n} comparisons, {len(cells)} cells and {len(attributes)} attribute statistics."
        )
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, content in outputs.items():
            (args.out / name).write_bytes(content)
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
