"""Shared reading and verification for the fixed HH comparisons."""

import csv
import hashlib
import json
import math
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

PROTO = json.loads((HERE / "protocol.json").read_text("utf-8"))
TASKS = PROTO["tasks"]
DEFAULT_INPUT = Path.home() / ".cache" / "reward-source-comparison"
OUTPUT = ROOT / "results" / "comparison"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify(cache, lock):
    for obj in json.loads((HERE / lock).read_text("utf-8"))["files"]:
        path = cache / obj["file"]
        if not path.is_file() or path.stat().st_size != obj["size"] or sha(path) != obj["sha256"]:
            raise ValueError(f"Missing or mismatched fixed file: {path}")


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


# Keep the downloader independent of the NumPy-based analysis module.
def records(path):
    from run import records as load_records

    return load_records(path)


def csv_file(path, rows):
    from run import csv_file as write_table

    write_table(path, rows)


def valid_records(path):
    from run import ROLE

    for line, obj in records(path):
        hist, sep, chosen = obj["chosen"].rpartition(ROLE)
        hist_b, sep_b, rejected = obj["rejected"].rpartition(ROLE)
        a, b = chosen.strip(), rejected.strip()
        if not sep or not sep_b or hist != hist_b or not a or not b or a == b:
            continue
        norm = " ".join(unicodedata.normalize("NFKC", hist).casefold().split())
        yield line, hist, a, b, text_hash(norm)


def baseline_rows():
    path = ROOT / "results/neural/pair_scores.csv"
    receipt = json.loads((ROOT / "results/neural/device_comparison.json").read_text("utf8"))
    if sha(path) != receipt["multi_device"]["pair_scores_sha256"]:
        raise ValueError("Frozen DeBERTa result file changed")
    with path.open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != 512 or len({(r["subset"], r["source_line"]) for r in rows}) != 512:
        raise ValueError("Unexpected comparison sample")
    return rows


def test_rows(cache):
    base = baseline_rows()
    tests = {}
    excluded = set()
    for task in TASKS:
        lines = {int(r["source_line"]): r for r in base if r["subset"] == task}
        for line, hist, a, b, h in valid_records(cache / f"{task}.jsonl.gz"):
            excluded.add(h)
            if line in lines:
                old = lines[line]
                if old["prompt_sha256"] != text_hash(hist):
                    raise ValueError("Prompt did not match frozen scores")
                tests[task, line] = (a, b, hist, h)
    order = [(r["subset"], int(r["source_line"])) for r in base]
    if set(order) != set(tests):
        raise ValueError("Test-pair membership differs from the frozen rows")
    return [(key, *tests[key]) for key in order], excluded


def read(path):
    with path.open(encoding="utf8", newline="") as s:
        data = list(csv.DictReader(s))
    idx = {(r["subset"], int(r["source_line"])): r for r in data}
    if not data or len(data) != len(idx):
        raise ValueError(f"Missing or duplicate pair IDs in {path}")
    return idx


def means(values, indices):
    import numpy as np

    return np.round(np.mean(values), 9), *np.round(
        np.percentile(values[indices].mean(1), [2.5, 97.5]), 9
    )


def mark(margin):
    value = float(margin)
    if not math.isfinite(value):
        raise ValueError("Nonfinite ranking margin")
    return (1.0 + (value > 0) - (value < 0)) / 2


def check_scores(row, *, reward=False):
    suffix = "reward" if reward else "score"
    a, b = (float(row[f"{side}_{suffix}"]) for side in ("chosen", "rejected"))
    margin = float(row["reward_margin" if reward else "margin"])
    if not math.isfinite(a - b) or a - b != margin:
        raise ValueError(f"Incorrect margin for {row['subset']}:{row['source_line']}")
    if reward:
        if mark(margin) != float(row["model_match"]):
            raise ValueError("DeBERTa decision conflicts with its reward margin")
    elif row["encoded_tie"] not in {"0", "1"} or (row["encoded_tie"] == "1" and a != b):
        raise ValueError("Identical GPT-2 inputs must receive equal scores")
    return mark(margin)
