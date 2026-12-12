"""Fetch train/test HH files and the optional frozen GPT-2 checkpoint by revision and hash."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from common import DEFAULT_INPUT, HERE, sha


def fetch(cache, spec):
    dest = cache / spec["file"]
    if (
        dest.is_file()
        and dest.stat().st_size == spec["size"]
        and sha(dest) == spec["sha256"]
    ):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temp = Path(out.name)
            req = Request(spec["url"], headers={"User-Agent": "hh-reward-comparison/1"})
            with urlopen(req, timeout=100) as response:
                shutil.copyfileobj(response, out, 1024 * 1024)
        if temp.stat().st_size != spec["size"] or sha(temp) != spec["sha256"]:
            raise ValueError("SHA-256 or file size mismatch: " + spec["file"])
        os.replace(temp, dest)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--with-gpt2", action="store_true")
    args = parser.parse_args()
    locks = ["data-lock.json"] + (["model-lock.json"] if args.with_gpt2 else [])
    for lock in locks:
        for spec in json.loads((HERE / lock).read_text("utf8"))["files"]:
            fetch(args.cache, spec)
            print("Verified", spec["file"])
