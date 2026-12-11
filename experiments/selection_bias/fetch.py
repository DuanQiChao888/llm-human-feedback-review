"""Verify pinned inputs and extract the 100 CNN/DailyMail articles needed for inference."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "comparison"))
from fetch_inputs import fetch

def prepare(cache, scores):
    import pyarrow.parquet as pq
    for item in json.loads((HERE / "data-lock.json").read_text())["sources"]:
        fetch(cache, item)
    if scores:
        for item in json.loads((HERE.parent / "comparison/model-lock.json").read_text())["files"]:
            fetch(cache, item)
    doc_ids = {json.loads(line)["id"].rsplit("-", 1)[-1] for line in (cache / "annotations.jsonl").read_text("utf8").splitlines()}
    table = pq.read_table(cache / "test.parquet", columns=["id", "article"])
    stories = {row["id"]:row["article"] for row in table.to_pylist() if row["id"] in doc_ids}
    if set(stories) != doc_ids or len(doc_ids) != 100:
        raise ValueError("Incomplete join to news articles")
    (cache / "stories.json").write_bytes((json.dumps(stories, ensure_ascii=False, sort_keys=True) + "\n").encode("utf8"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/selection_bias"))
    parser.add_argument("--with-model", action="store_true", help="Also check/fetch the already published GPT-2 checkpoint lock")
    args = parser.parse_args()
    prepare(args.cache, args.with_model)
