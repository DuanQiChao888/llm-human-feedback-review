"""Repeat the HH lexical transfer comparison on unused official test contexts."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "comparison"))
from common import TASKS, baseline_rows, csv_file, test_rows, text_hash, valid_records, verify
from train import fit

SEEDS = tuple(range(1101, 1109))
BUDGETS = (500, 2000, 8000)
OUT = ROOT / "results" / "training_stability"


def split_test(cache):
    anchor, all_histories = test_rows(cache)
    anchor_histories = {item[4] for item in anchor}
    raw = {task: list(valid_records(cache / f"{task}.jsonl.gz")) for task in TASKS}
    shared = {r[-1] for r in raw[TASKS[0]]} & {r[-1] for r in raw[TASKS[1]]}
    rows = []
    audit = {}
    for task in TASKS:
        counts = Counter(valid=len(raw[task]))
        seen = set()
        for line, history, preferred, other, identity in raw[task]:
            if identity in anchor_histories:
                counts["prior_context"] += 1
            elif identity in shared:
                counts["appears_in_both_tasks"] += 1
            elif identity in seen:
                counts["within_task_duplicate"] += 1
            else:
                seen.add(identity)
                rows.append(((task, line), preferred, other, history, identity))
                counts["kept"] += 1
        audit[task] = dict(counts)
    heldout = {r[-1] for r in rows}
    if len(heldout) != len(rows) or not heldout.isdisjoint(anchor_histories):
        raise ValueError("Repeated or previously evaluated test contexts")
    return rows, all_histories, audit


def train_pool(cache, task, excluded):
    # Keep the earliest valid source line of each normalized conversation so
    # that the eligible records stay identical across the eight training draws.
    by_history = {}
    for line, _, preferred, other, identity in valid_records(cache / f"{task}-train.jsonl.gz"):
        if identity not in excluded and identity not in by_history:
            by_history[identity] = (line, preferred, other, identity)
    return list(by_history.values())


def test_interval(paired, rng):
    # All methods are evaluated on these same, unique histories. Average the
    # eight seed differences first, then resample histories, retaining pairing.
    rates = paired.mean(axis=0)
    samples = []
    for _ in range(50):
        take = rng.integers(0, len(rates), size=(100, len(rates)))
        samples.extend(rates[take].mean(axis=1))
    return np.quantile(samples, [0.025, 0.975])


def outcomes_file(path, tests, predictions):
    # W/T/L records the complete item x seed x method matrix with no raw text.
    with path.open("wb") as dest:
        with gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                labels = [f"{task}_{budget}_s{seed}" for task, budget, seed in predictions]
                writer.writerow(["test_task", "source_line", "context_sha256", *labels])
                symbols = {1: "W", 0: "T", -1: "L"}
                for i, ((task, line), _, _, _, context) in enumerate(tests):
                    writer.writerow([task, line, context, *[symbols[v[i]] for v in predictions.values()]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    verify(args.cache, "data-lock.json")
    args.output.mkdir(parents=True, exist_ok=True)
    tests, heldout, audit = split_test(args.cache)
    subsets = {task: np.array([r[0][0] == task for r in tests]) for task in TASKS}
    pools = {task: train_pool(args.cache, task, heldout) for task in TASKS}
    if any(len(pool) < max(BUDGETS) for pool in pools.values()):
        raise ValueError("Not enough unique training contexts for the largest budget")
    predictions = {}
    fits = []
    for task in TASKS:
        for seed in SEEDS:
            sample = sorted(pools[task], key=lambda r: text_hash(f"lexical-transfer-v1/{task}/{seed}/{r[0]}"))
            for n in BUDGETS:
                with threadpool_limits(limits=1):
                    margins, n_features, iterations = fit(sample[:n], tests)
                # The reference comparison rounds model margins to 8 places.
                outcomes = np.sign(np.round(margins, 8)).astype(np.int8)
                predictions[task, n, seed] = outcomes
                ids = "".join(f"{r[0]}\n" for r in sample[:n]).encode()
                fits.append(dict(train_task=task, seed=seed, pairs=n, features=n_features,
                                 iterations=iterations, source_lines_sha256=hashlib.sha256(ids).hexdigest()))
            print(f"{task} / {seed} done", flush=True)
    csv_file(args.output / "fits.csv", fits)
    outcomes_file(args.output / "predictions.csv.gz", tests, predictions)
    by_seed, summary = [], []
    for i, task in enumerate(TASKS):
        other = TASKS[1-i]
        subset = subsets[task]
        for n in BUDGETS:
            diffs = []
            within_rates, across_rates = [], []
            for seed in SEEDS:
                inside = (predictions[task, n, seed][subset].astype(float) + 1) / 2
                outside = (predictions[other, n, seed][subset].astype(float) + 1) / 2
                diffs.append(inside - outside)
                within_rates.append(inside.mean())
                across_rates.append(outside.mean())
                by_seed.append(dict(test_task=task, budget=n, seed=seed, pairs=int(subset.sum()),
                                    within=float(inside.mean()), across=float(outside.mean()),
                                    difference=float((inside - outside).mean())))
            paired = np.array(diffs)
            seeds = paired.mean(axis=1)
            lo, hi = test_interval(paired, np.random.default_rng(3107))
            summary.append(dict(test_task=task, budget=n, seeds=len(SEEDS), pairs=int(subset.sum()),
                                difference=seeds.mean(), train_min=seeds.min(), train_max=seeds.max(),
                                train_sd=np.std(seeds, ddof=1), positive_draws=int((seeds > 0).sum()),
                                test_lo=lo, test_hi=hi,
                                within=np.mean(within_rates), across=np.mean(across_rates)))
    csv_file(args.output / "by_seed.csv", by_seed)
    csv_file(args.output / "summary.csv", summary)
    meta = dict(data_lock="experiments/comparison/data-lock.json", seed_ids=SEEDS, budgets=BUDGETS,
                test_selection=audit, prior_test_rows=len(baseline_rows()), all_official_test_contexts=len(heldout),
                training_pool_sizes={k:len(v) for k,v in pools.items()}, fit_count=len(fits),
                training_range="Range over eight training draws, conditional on the fixed evaluation contexts.",
                test_interval="5000 paired context bootstrap samples, conditional on the eight fitted model pairs.",
                bootstrap_seed=3107, margin_round_digits=8, outcomes="W:1 T:0.5 L:0")
    (args.output / "protocol.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
