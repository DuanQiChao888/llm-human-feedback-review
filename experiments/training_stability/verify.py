"""Reconstruct the published rates and intervals using only released item decisions."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np


TASKS = ("helpful", "harmless")


def read_table(directory, name, keys, expected):
    with (directory / name).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = {tuple(row[k] for k in keys): row for row in rows}
    if len(table) != len(rows) or set(table) != expected:
        raise ValueError(f"{name}: missing, duplicate or unexpected task/budget/seed combinations")
    return table


def check(directory):
    protocol = json.loads((directory / "protocol.json").read_text("utf8"))
    seeds = [str(i) for i in protocol["seed_ids"]]
    budgets = [str(b) for b in protocol["budgets"]]
    if len(set(seeds)) != 8 or len(seeds) != 8 or sorted(map(int, budgets)) != [500, 2000, 8000]:
        raise ValueError("Expected eight distinct draws for each of the three training budgets")
    full_grid = set(product(TASKS, budgets, seeds))
    if protocol["fit_count"] != len(full_grid):
        raise ValueError("Unexpected number of model fits")
    read_table(directory, "fits.csv", ["train_task", "pairs", "seed"], full_grid)
    details = read_table(directory, "by_seed.csv", ["test_task", "budget", "seed"], full_grid)
    summary = read_table(
        directory, "summary.csv", ["test_task", "budget"], set(product(TASKS, budgets))
    )
    with gzip.open(directory / "predictions.csv.gz", "rt", encoding="utf8", newline="") as src:
        reader = csv.DictReader(src)
        expected = {"test_task", "source_line", "context_sha256"} | {
            f"{task}_{n}_s{seed}" for task, n, seed in full_grid
        }
        if set(reader.fieldnames) != expected or len(reader.fieldnames) != len(expected):
            raise ValueError("Incomplete or duplicate prediction columns")
        items = list(reader)
    hashes = {r["context_sha256"] for r in items}
    keys = {(r["test_task"], int(r["source_line"])) for r in items}
    if (
        len(hashes) != len(items)
        or len(keys) != len(items)
        or any(not re.fullmatch("[a-f0-9]{64}", key) for key in hashes)
    ):
        raise ValueError("Repeated test pairs, duplicate contexts or invalid hashes")
    # Both result sets expose the same normalized prompt hashes. Jointly
    # check the train/test split and disjointness from the 512 benchmark rows.
    comparison = Path(__file__).resolve().parents[2] / "results/comparison"
    with (comparison / "tfidf_scores.csv").open(encoding="utf8", newline="") as stream:
        anchor = list(csv.DictReader(stream))
    prior = {r["prompt_hash"] for r in anchor}
    prior_rows = {(r["subset"], int(r["source_line"])) for r in anchor}
    if len(prior) != protocol["prior_test_rows"] or hashes & prior or keys & prior_rows:
        raise ValueError("Holdout intersects the original comparison or prior count changed")
    with (comparison / "train_sample.csv").open(encoding="utf8", newline="") as stream:
        if any(r["prompt_hash"] in hashes for r in csv.DictReader(stream)):
            raise ValueError("A held-out prompt occurs in the original comparison training set")
    sizes = Counter(r["test_task"] for r in items)
    if sizes != {t: protocol["test_selection"][t]["kept"] for t in TASKS}:
        raise ValueError("Context counts do not match the test selection log")
    score = {"W": 1.0, "T": 0.5, "L": 0.0}
    for (test, n), row in summary.items():
        other = {"helpful": "harmless", "harmless": "helpful"}[test]
        subset = [r for r in items if r["test_task"] == test]
        if len(subset) != int(row["pairs"]) or int(row["seeds"]) != len(seeds):
            raise ValueError(f"Incorrect denominators in {test}/{n}")
        differences, rates = [], []
        for seed in seeds:
            obs = details[test, n, seed]
            if int(obs["pairs"]) != len(subset):
                raise ValueError(f"Incorrect denominators in {test}/{n}/{seed}")
            same = np.array([score[r[f"{test}_{n}_s{seed}"]] for r in subset])
            across = np.array([score[r[f"{other}_{n}_s{seed}"]] for r in subset])
            delta = same - across
            np.testing.assert_allclose(
                [same.mean(), across.mean(), delta.mean()],
                [float(obs[k]) for k in ("within", "across", "difference")],
                rtol=0,
                atol=1e-12,
                equal_nan=False,
            )
            differences.append(delta)
            rates.append((same.mean(), across.mean()))
        all_seeds = np.asarray(differences)
        draw_means = all_seeds.mean(axis=1)
        per_item = all_seeds.mean(axis=0)
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        bootstrap = [
            per_item[rng.integers(len(subset), size=len(subset))].mean() for _ in range(5000)
        ]
        fields = (
            "difference",
            "train_min",
            "train_max",
            "train_sd",
            "positive_draws",
            "test_lo",
            "test_hi",
            "within",
            "across",
        )
        np.testing.assert_allclose(
            [float(row[k]) for k in fields],
            [
                draw_means.mean(),
                draw_means.min(),
                draw_means.max(),
                draw_means.std(ddof=1),
                (draw_means > 0).sum(),
                *np.percentile(bootstrap, [2.5, 97.5]),
                *np.mean(rates, axis=0),
            ],
            rtol=0,
            atol=1e-12,
            equal_nan=False,
        )
    receipt = directory / "reproduction.json"
    if receipt.exists():
        hashes = json.loads(receipt.read_text("utf8"))["sha256"]
        for name, expected in hashes.items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Digest mismatch in {name}")
    print(
        f"{len(items)} unique contexts, {len(details)} seed comparisons, {len(summary)} intervals verified"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/training_stability",
    )
    check(p.parse_args().results)
