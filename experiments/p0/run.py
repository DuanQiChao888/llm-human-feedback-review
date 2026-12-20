"""Launch the fixed grid. Each job runs in one process on one GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys

from export import BETAS, export
from prepare import HERE, WORK, verify_inputs
from report import save_summary

RM = (
    "B_42 E_2026 A_42 C_42 D_42 D_2026 E_42 E_3407 A_2026 A_3407 " "B_2026 C_2026 D_3407 C_3407 B_3407"
).split()
ONLINE = [f"{arm}_{seed}" for seed in (42, 2026) for arm in BETAS]


def job(stage, tag):
    mode, seed = tag.split("_")
    reward = stage == "rm"
    script = "reward.py" if reward else "online.py"
    args = ["--out", f"runs/{stage}/{tag}", "--seed", seed]
    if reward:
        args.extend(["--method", mode, "--micro", "8", "--batch", "32"])
    else:
        args.extend(["--beta", str(BETAS[mode]), "--steps", "200", "--micro", "4"])
    return [sys.executable, "-u", str(HERE / script)] + args


def done(path, stage, tag):
    metrics = path / "metrics.json"
    if not metrics.exists():
        return False
    stats = json.loads(metrics.read_text(encoding="utf-8"))
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    mode, seed = tag.split("_")
    if stage == "rm":
        expected = dict(method=mode, seed=int(seed), micro=8, batch=32, lr=1e-4, steps=0, maxlen=512)
        steps = 212 if mode in ("B", "C") else 272
    else:
        expected = dict(
            seed=int(seed),
            beta=BETAS[mode],
            micro=4,
            lr=1e-5,
            steps=200,
            scorer="runs/rm/B_42",
            judge="runs/rm/E_2026",
        )
        steps = 200
    if (
        any(config.get(k) != v for k, v in expected.items())
        or stats["state"] != "done"
        or stats["step"] != steps
        or stats["total_steps"] != steps
        or config.get("pilot", False)
    ):
        raise ValueError(f"Existing run has an incompatible configuration: {tag}")
    return True


def run(work, devices):
    # Linux lock prevents two schedulers from writing the same checkpoint.
    import fcntl

    (work / "control").mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(exist_ok=True)
    gpu_ids = Queue()
    for device in devices:
        gpu_ids.put(device)

    def execute(stage, tag, prerequisites=()):
        for future in prerequisites:
            future.result()
        path = work / "runs" / stage / tag
        if done(path, stage, tag):
            print(f"Skip complete {stage}/{tag}", flush=True)
            return
        gpu = gpu_ids.get()
        try:
            args = job(stage, tag)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="2",
                PYTHONHASHSEED=tag.split("_")[1],
                TOKENIZERS_PARALLELISM="false",
                HF_HUB_OFFLINE="1",
            )
            log = work / "logs" / f"{stage}_{tag}.log"
            print(f"Start {stage}/{tag} on GPU {gpu}", flush=True)
            with log.open("a", encoding="utf-8") as stream:
                result = subprocess.run(
                    args, env=env, cwd=work, stdout=stream, stderr=subprocess.STDOUT
                )
            if result.returncode or not done(path, stage, tag):
                raise RuntimeError(f"Failed {stage}/{tag}, see {log}")
            print(f"Finished {stage}/{tag}", flush=True)
        finally:
            gpu_ids.put(gpu)

    with (work / "control/scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_inputs(work)
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            fits = {tag: pool.submit(execute, "rm", tag) for tag in RM}
            deps = (fits["B_42"], fits["E_2026"])
            policies = [pool.submit(execute, "online", tag, deps) for tag in ONLINE]
            for task in [*fits.values(), *policies]:
                task.result()
        if not save_summary(work, work / "reports"):
            raise RuntimeError("Incomplete results")
        export(work, work / "reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--devices", default="0", help="Comma-separated physical GPU IDs")
    parser.add_argument("--plan", action="store_true", help="List commands without touching any GPU")
    args = parser.parse_args()
    if args.plan:
        for stage, tags in (("rm", RM), ("online", ONLINE)):
            for tag in tags:
                command = job(stage, tag)
                print(Path(command[2]).name, *command[3:])
        return
    devices = [gpu.strip() for gpu in args.devices.split(",")]
    if len(set(devices)) != len(devices) or not all(g.isdecimal() for g in devices):
        parser.error("Use a list of distinct numeric GPU IDs")
    run(args.work.resolve(), devices)


if __name__ == "__main__":
    main()
