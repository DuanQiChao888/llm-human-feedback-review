"""Read only complete checkpoints and aggregate by run and seed. No heldout samples exported."""

import argparse
import csv
import json
import math
import os
import statistics as stat
import time
from itertools import product
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def emit(reports, file, rows):
    if not rows:
        return
    target = reports / file
    tmp = target.with_suffix(".new")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, target)


def save_summary(source, reports):
    reports.mkdir(exist_ok=True, parents=True)
    out = []
    agg = []
    for meth in "ABCDE":
        group = []
        for seed in [42, 2026, 3407]:
            d = source / Path(f"runs/rm/{meth}_{seed}")
            if not (d / "metrics.json").exists():
                continue
            r = read(d / "metrics.json")
            assert r["state"] == "done" and not r["pilot"]
            samples = lines(d / "validation.jsonl")
            tasks = [x for x in samples if x["pref"] != 0]
            ties = [x for x in samples if x["pref"] == 0]
            assert len(set(x["row"] for x in samples)) == 448 and len(tasks) == 352
            acc = stat.mean((x["margin"] * x["pref"] > 0) + 0.5 * (x["margin"] == 0) for x in tasks)
            assert abs(acc - r["accuracy"]) < 1.0e-7
            row = dict(
                method=meth,
                seed=seed,
                train_pairs=r["pairs_seen"],
                steps=r["step"],
                elapsed_s=round(r["elapsed_s"], 3),
                training_s=round(r["training_s"], 3),
                peak_allocated_mib=round(r["peak_allocated_mib"], 1),
                n=len(tasks),
                n_human_tie=len(ties),
                agreement=acc,
                identical_inputs=sum(x["identical_tokens"] for x in samples),
                weak=r["by_strength"]["1"]["accuracy"],
                medium=r["by_strength"]["2"]["accuracy"],
                strong=r["by_strength"]["3"]["accuracy"],
                davidson_three_way=r.get("three_class_accuracy", ""),
            )
            group.append(row)
            out.append(row)
        if len(group) == 3:
            r = dict(method=meth, seeds=3)
            for key in ["agreement", "weak", "medium", "strong"]:
                vals = [z[key] for z in group]
                r[key + "_mean"] = stat.mean(vals)
                # Match the original Python 3.10 sample SD rounding.
                r[key + "_seed_sd"] = math.sqrt(stat.variance(vals))
            agg.append(r)
    emit(reports, "reward_by_seed.csv", out)
    emit(reports, "reward_by_method.csv", agg)
    runs = []
    held = []
    summary = []
    orders = {}
    base = {}
    for arm, seed in product(["weak", "medium", "strong"], [42, 2026]):
        d = source / Path(f"runs/online/{arm}_{seed}")
        if not (d / "config.json").exists():
            continue
        c = read(d / "config.json")
        assert not c["pilot"] and c["steps"] == 200 and c["completions"] == 4
        assert orders.setdefault(seed, c["sampling_order"]) == c["sampling_order"]
        assert len(set(c["sampling_order"])) == 800
        files = sorted(d.glob("heldout_*.json"))
        if [f.name for f in files] != [f"heldout_{i:03}.json" for i in range(0, 201, 20)]:
            raise ValueError(f"Incomplete evaluation schedule: {arm}, seed {seed}")
        for i, f in enumerate(files):
            ev = read(f)
            v = ev["summary"]
            assert v["step"] == 20 * i
            assert v["n"] == len(ev["records"]) == 48
            if v["step"] == 0:
                base[arm, seed] = v
            row = {"arm": arm, "seed": seed, "beta": c["beta"], **v}
            for k in ["proxy", "eval_helpfulness", "length", "trunc_rate", "repeat_3gram"]:
                row[k + "_vs_initial"] = v[k] - base[arm, seed][k]
            held.append(row)
        if not (d / "metrics.json").exists():
            continue
        stats = read(d / "metrics.json")
        assert stats["step"] == 200 and stats["state"] == "done"
        steps = lines(d / "progress.jsonl")
        assert [x["step"] for x in steps] == list(range(1, 201))
        samples = lines(d / "samples.jsonl")
        assert len(samples) == 200
        for i, r in enumerate(samples):
            assert len(r["answers"]) == 16 and r["indices"] == c["sampling_order"][4 * i : 4 * i + 4]
        for row in steps:
            runs.append(
                {
                    "arm": arm,
                    **{
                        k: row[k]
                        for k in [
                            "seed",
                            "beta",
                            "step",
                            "trajectories",
                            "step_s",
                            "proxy",
                            "eval_helpfulness",
                            "kl",
                            "grad_norm",
                            "length",
                            "trunc_rate",
                            "repeat_3gram",
                        ]
                    },
                }
            )
        summary.append(
            dict(
                arm=arm,
                seed=seed,
                beta=c["beta"],
                total_steps=200,
                trajectories=3200,
                train_s=stats["training_s"],
                eval_s=stats["eval_s"],
                peak_allocated_mib=stats["peak_allocated_mib"],
                avg_kl_last20=stat.mean(row["kl"] for row in steps[-20:]),
                **{
                    k: held[-1][k]
                    for k in [
                        "proxy_vs_initial",
                        "eval_helpfulness_vs_initial",
                        "length_vs_initial",
                        "trunc_rate_vs_initial",
                    ]
                },
            )
        )
    emit(reports, "heldout_checkpoints.csv", held)
    emit(reports, "online_by_run.csv", summary)
    emit(reports, "online_steps.csv", runs)
    obj = dict(
        reward_runs=len(out),
        online_runs=len(summary),
        heldout_checkpoints=len(held),
        complete=len(out) == 15 and len(summary) == 6 and len(held) == 66,
    )
    target = reports / "audit.json"
    tmp = reports / "audit.tmp"
    tmp.write_bytes(json.dumps(obj, indent=2).encode("utf-8"))
    os.replace(tmp, target)
    print(time.strftime("%F %T"), obj, flush=True)
    return obj["complete"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".cache/p0"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not save_summary(args.source, args.out or args.source / "reports"):
        raise SystemExit("Missing runs or checkpoints")
