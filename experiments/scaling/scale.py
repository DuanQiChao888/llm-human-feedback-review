"""Prepare and run the 1.5B grid, or rescore existing trajectories."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from adapt import HERE, P0, WORK, build

sys.path.insert(0, str(P0))
from prepare import digest, fetch_file

LOCK = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
MODELS = {"base": "Qwen/Qwen2.5-1.5B", "actor": "Qwen/Qwen2.5-1.5B-Instruct"}


def prepare(work, offline, data_only):
    cmd = [sys.executable, "-B", str(P0 / "prepare.py"), "--work", str(work), "--data-only"]
    if offline:
        cmd.append("--offline")
    subprocess.run(cmd, check=True)
    for name, expected in LOCK["sha256"].items():
        if name.startswith("models/"):
            if data_only:
                continue
            _, kind, filename = name.split("/")
            revision = LOCK["modelscope_revision"][name]
            model = MODELS[kind]
            urls = [
                f"https://www.modelscope.cn/models/{model}/resolve/{revision}/{filename}",
                f"https://modelscope.cn/api/v1/models/{model}/repo?Revision={revision}&FilePath={filename}",
            ]
            if not offline:
                fetch_file(work / name, urls, expected)
        if digest(work / name) != expected:
            raise ValueError(f"Unexpected input: {name}")
    print("Four data files verified" if data_only else "All data and model files verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "plan", "train", "review"])
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--ref", type=Path, default=HERE.parents[1] / ".cache/p0")
    parser.add_argument("--devices", default="0", help="Reserved physical GPU IDs, separated by commas")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    work, ref = args.work.resolve(), args.ref.resolve()
    if work == ref or work == HERE.parents[1] / ".cache/p0":
        parser.error("Choose a separate work directory for 1.5B")
    if args.stage == "prepare":
        prepare(work, args.offline, args.data_only)
        return
    if args.stage == "plan":
        with TemporaryDirectory() as scratch:
            src = build(Path(scratch))
            subprocess.run([sys.executable, "-B", str(src / "run.py"), "--plan"], check=True)
        return
    if args.stage == "train":
        src = build(work)
        subprocess.run(
            [sys.executable, "-B", str(src / "run.py"), "--work", str(work), "--devices", args.devices],
            check=True,
        )
        return
    if not args.devices.isdecimal():
        parser.error("Review needs one GPU ID")
    if not (work / "src" / "online.py").is_file():
        build(work)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=args.devices,
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2",
    )
    subprocess.run(
        [sys.executable, "-B", str(HERE / "fixed_review.py"), "--ref", str(ref)],
        check=True,
        env=env,
        cwd=work,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(HERE / "compare_scales.py"),
            "--ref",
            str(ref / "reports"),
            "--new",
            str(work / "reports"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
