"""Download or verify the author files listed in upstream_files.csv."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import quote
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / ".cache" / "upstream"


def matches(path, row):
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]


def fetch(row, path):
    repo, commit = row["repo"], row["commit"]
    relative = quote(row["path"], safe="/")
    primary = f"https://raw.githubusercontent.com/{repo}/{commit}/{relative}"
    secondary = f"https://github.com/{repo}/raw/{commit}/{relative}"
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt, url in enumerate((primary, secondary, primary)):
        partial = None
        try:
            request = Request(url, headers={"User-Agent": "HumanPreferenceSurvey/1.0"})
            with urlopen(request, timeout=30) as response:
                with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as fh:
                    partial = Path(fh.name)
                    expected_bytes = int(row["bytes"])
                    data = response.read(expected_bytes + 1)
                    if len(data) != expected_bytes:
                        raise ValueError("unexpected response length")
                    fh.write(data)
            if not matches(partial, row):
                raise ValueError("SHA-256 mismatch")
            os.replace(partial, path)
            return
        except (OSError, HTTPException, ValueError, EOFError) as error:
            if attempt == 2:
                raise RuntimeError(f"{url} ({error})") from error
            sleep(1 + attempt)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_ids", nargs="*", type=int, help="paper numbers; default: all indexed files")
    parser.add_argument("--verify-only", action="store_true", help="verify the local contents offline")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="root for owner/repo/commit/path")
    args = parser.parse_args()
    with (HERE / "upstream_files.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    ids = {int(row["paper_id"]) for row in rows}
    selected = set(args.paper_ids) or ids
    if not selected <= ids:
        parser.error(f"paper numbers with indexed source files: {sorted(ids)}")
    rows = [row for row in rows if int(row["paper_id"]) in selected]

    def check(row):
        entry = f"{row['repo']}/{row['commit']}/{row['path']}"
        path = args.out / entry
        if matches(path, row):
            return True, f"OK      {entry}"
        if args.verify_only:
            return False, f"MISSING OR CHANGED  {entry}"
        try:
            fetch(row, path)
            return True, f"FETCHED {entry}"
        except (OSError, RuntimeError) as error:
            return False, f"ERROR   {entry}  {error}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(check, rows))
    for _, message in checks:
        print(message)
    verified = sum(ok for ok, _ in checks)
    print(f"{verified}/{len(rows)} verified")
    return int(verified != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
