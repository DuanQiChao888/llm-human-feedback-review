"""Download pinned public data from the authors and verify compressed bytes."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "data-lock.json").read_text(encoding="utf-8"))


def default_cache():
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "reward-source-study"


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]


def acquire(key, cache, offline=False):
    spec = LOCK[key]
    dest = cache / spec["filename"]
    if valid(dest, spec):
        return dest
    if offline:
        raise ValueError(f"{dest} is missing or its SHA-256 differs from data-lock.json")
    cache.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{spec['path']}"
    req = Request(url, headers={"User-Agent": "reward-source-study/1.0"})
    tmp = None
    try:
        with NamedTemporaryFile(dir=cache, delete=False) as stream:
            tmp = Path(stream.name)
            with urlopen(req, timeout=90) as remote:
                while chunk := remote.read(1024 * 1024):
                    stream.write(chunk)
        if not valid(tmp, spec):
            raise ValueError(f"Downloaded file failed SHA-256 verification: {url}")
        tmp.replace(dest)
        return dest
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
