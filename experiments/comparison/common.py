"""Shared reading and verification for the fixed HH comparisons."""

import csv
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from run import ROLE, records, csv_file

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
        if (
            not path.is_file()
            or path.stat().st_size != obj["size"]
            or sha(path) != obj["sha256"]
        ):
            raise ValueError(f"Missing or mismatched fixed file: {path}")


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def valid_records(path):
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
    receipt = json.loads(
        (ROOT / "results/neural/device_comparison.json").read_text("utf8")
    )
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
    assert set(order) == set(tests)
    return [(key, *tests[key]) for key in order], excluded
