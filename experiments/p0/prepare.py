"""Restore locked HelpSteer2 inputs and Qwen files in a local work directory."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".cache/p0"
INPUTS = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))

# Model ID, Hugging Face revision, ModelScope weight and tokenizer config revisions.
MODELS = {
    "base": (
        "Qwen/Qwen2.5-0.5B",
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "0d261d89067a79d4c30040708fc0829015e1e1ba",
        "f4849f0878612fe814763988dd5df13e14e55064",
    ),
    "actor": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "13448952dbdab7a1627d0680ecd207535d889a23",
        "42b20c455bebea0819581177313a91e263bd2e04",
    ),
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch_file(path, urls, expected):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Existing file has unexpected contents: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    failures = []
    for url in urls:
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            with urlopen(url, timeout=120) as stream, temp.open("wb") as out:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    out.write(chunk)
            if digest(temp) != expected:
                raise ValueError("SHA-256 mismatch")
            temp.replace(path)
            return
        except (OSError, ValueError) as exc:
            failures.append(str(exc))
        finally:
            temp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not fetch {path.name}: {failures}")


def models(work):
    for name, expected in INPUTS.items():
        if not name.startswith("models/"):
            continue
        _, folder, filename = name.split("/")
        model, hf, ms, ms_tok = MODELS[folder]
        rev = ms_tok if filename == "tokenizer_config.json" else ms
        urls = [
            f"https://huggingface.co/{model}/resolve/{hf}/{filename}",
            f"https://www.modelscope.cn/models/{model}/resolve/{rev}/{filename}",
        ]
        fetch_file(work / name, urls, expected)
        print(f"Verified {name}", flush=True)


def verify_inputs(work, data_only=False):
    for name, expected in INPUTS.items():
        if data_only and not name.startswith("data/"):
            continue
        if digest(work / name) != expected:
            raise ValueError(f"Unexpected checksum: {name}")
    if not data_only:
        (work / "control").mkdir(exist_ok=True)
        (work / "control/verified.json").write_text(json.dumps(INPUTS, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--offline", action="store_true", help="Use cached source files and weights")
    parser.add_argument("--data-only", action="store_true", help="Skip all model files")
    args = parser.parse_args()
    work = args.work.resolve()
    if not args.offline:
        # Populate the existing HelpSteer2 cache without overwriting the published tables.
        subprocess.run(
            [
                sys.executable,
                str(HERE.parent / "paper_reproduction/run.py"),
                "--out",
                str(work / "source"),
            ],
            check=True,
        )
    subprocess.run(
        [sys.executable, str(HERE / "prepare_data.py"), "--out", str(work / "data")], check=True
    )
    if not args.data_only and not args.offline:
        models(work)
    verify_inputs(work, args.data_only)
    print("Data verified" if args.data_only else "All inputs verified")


if __name__ == "__main__":
    main()
