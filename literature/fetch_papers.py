"""Fetch or verify the versioned reading copies indexed in papers.csv."""

import argparse
import csv
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import tempfile
from time import sleep
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
DEFAULT_DEST = HERE.parent / ".cache" / "papers"


def valid(path, record):
    if not path.is_file() or path.stat().st_size != int(record["bytes"]):
        return False
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == record["sha256"]


def retrieve(record, target):
    request = Request(record["pdf_url"], headers={"User-Agent": "HumanPreferenceSurvey/1.0"})
    error = None
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(request, timeout=45) as response, partial.open("wb") as destination:
                for block in iter(lambda: response.read(256 * 1024), b""):
                    destination.write(block)
            if not valid(partial, record):
                raise ValueError("size or SHA-256 differs from the version in papers.csv")
            os.replace(partial, target)
            return
        except (OSError, HTTPException, ValueError, EOFError) as exc:
            error = exc
            if attempt < 2:
                sleep(2 ** attempt)
        finally:
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"could not fetch {record['pdf_url']}: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", type=int, help="paper numbers from the literature index")
    parser.add_argument("--all", action="store_true", help="select all indexed papers")
    parser.add_argument("--verify-only", action="store_true", help="check the local copies without downloading")
    parser.add_argument("--out", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    with (HERE / "papers.csv").open(encoding="utf-8-sig", newline="") as source:
        records = {int(row["id"]): row for row in csv.DictReader(source)}
    if args.all == bool(args.ids):
        parser.error("select either paper numbers or --all")
    selected = sorted(records if args.all else set(args.ids))
    if not set(selected).issubset(records):
        parser.error("unknown paper number")
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for index in selected:
        record = records[index]
        target = args.out / f"{index:02}-{record['key']}.pdf"
        if not valid(target, record):
            if args.verify_only:
                print(f"MISSING OR CHANGED  {target.name}")
                failed = True
                continue
            try:
                retrieve(record, target)
            except Exception as err:
                print(f"ERROR  {target.name}: {err}")
                failed = True
                continue
        print(f"OK  {target.name}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
