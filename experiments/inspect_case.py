"""Open one public HelpSteer2 validation record locally, using the deposited index."""
import argparse
import csv
import json
from pathlib import Path

from fetch_data import HERE, acquire, default_cache
from run import digest, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-row", type=int, required=True, help="one-based ID in the validation subset")
    parser.add_argument("--cache-dir", type=Path, default=default_cache())
    parser.add_argument("--index", type=Path, default=HERE.parent / "results" / "helpsteer2_val_annotations.csv")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with args.index.open(encoding="utf-8", newline="") as stream:
        record = next((r for r in csv.DictReader(stream) if int(r["validation_row_1based"]) == args.val_row), None)
    if record is None:
        parser.error(f"Validation row {args.val_row} is absent from {args.index}")
    source = acquire("pref", args.cache_dir, args.offline)
    data = next(v for line,v in records(source) if line == int(record["file_line_1based"]))
    for key, csv_key in (("prompt","prompt_sha256"),("response_1","response1_sha256"),("response_2","response2_sha256")):
        if data["split"] != "val" or digest(data[key]) != record[csv_key]:
            raise ValueError("Local raw record does not match the released index")
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
