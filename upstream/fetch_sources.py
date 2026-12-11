"""Download and verify the exact author repository revisions used in the review."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE.parent / ".cache" / "upstream"


def content_digest(archive, prefix):
    """Hash paths and per-file contents; compression and zip timestamps can vary."""
    tree = hashlib.sha256()
    members = sorted((m for m in archive.infolist() if not m.is_dir()),
                     key=lambda m: m.filename)
    for member in members:
        if not member.filename.startswith(prefix):
            raise ValueError(f"Unexpected archive member {member.filename}")
        path_bytes = member.filename[len(prefix):].encode("utf-8")
        tree.update(len(path_bytes).to_bytes(4, "big"))
        tree.update(path_bytes)
        item = hashlib.sha256()
        with archive.open(member) as src:
            for block in iter(lambda: src.read(1 << 18), b""):
                item.update(block)
        tree.update(item.digest())
    return len(members), tree.hexdigest()


def verify(path, record):
    prefix = record["repo"].split("/")[1] + "-" + record["commit"] + "/"
    with ZipFile(path) as archive:
        if archive.comment and archive.comment.decode("ascii") != record["commit"]:
            raise ValueError("Archive comment and pinned commit differ")
        names = set(archive.namelist())
        for entry in record["entrypoints"]:
            if prefix + entry["path"] not in names:
                raise ValueError("Missing upstream file " + entry["path"])
        count, checksum = content_digest(archive, prefix)
        if count != record["file_count"] or checksum != record["content_sha256"]:
            raise ValueError("Repository contents differ from the verified snapshot")


def obtain(record, cache, verify_only):
    cache.mkdir(parents=True, exist_ok=True)
    repo, commit = record["repo"], record["commit"]
    path = cache / (repo.replace("/", "--") + "-" + commit + ".zip")
    if verify_only or path.is_file():
        verify(path, record)
        return path

    address = f"https://codeload.github.com/{repo}/zip/{commit}"
    for i in range(3):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(prefix="fetch-", suffix=".part",
                                             dir=cache, delete=False) as out:
                temporary = Path(out.name)
                request = Request(address, headers={"User-Agent": "human-feedback-course-study/1"})
                with urlopen(request, timeout=75) as response:
                    shutil.copyfileobj(response, out, 1 << 18)
            verify(temporary, record)
            os.replace(temporary, path)
            return path
        except (OSError, URLError, BadZipFile) as err:
            if i == 2:
                raise
            print(f"{repo}: {err}. Retrying.", file=sys.stderr)
            time.sleep(2 ** i)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)


def main():
    records = json.loads((HERE / "sources.lock.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in records}
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("ids", nargs="*", help="IDs from --list; default: all")
    args.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args.add_argument("--list", action="store_true", help="show available snapshots")
    args.add_argument("--verify-only", action="store_true", help="use local archives only")
    opts = args.parse_args()
    if opts.list:
        for row in records:
            print(row["id"], row["repo"], row["commit"], sep="  ")
        return
    invalid = [key for key in opts.ids if key not in by_id]
    if invalid:
        args.error("Unknown IDs: " + ", ".join(invalid))
    selected = [by_id[key] for key in opts.ids] if opts.ids else records
    for row in selected:
        path = obtain(row, opts.cache_dir, opts.verify_only)
        print(f"Verified {row['repo']} @ {row['commit'][:12]} ({row['file_count']} files): {path}")


if __name__ == "__main__":
    main()
