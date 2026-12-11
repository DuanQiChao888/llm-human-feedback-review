"""Reconstruct the published rates and intervals using only released item decisions."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def check(directory):
    with gzip.open(directory/"predictions.csv.gz", "rt", encoding="utf8", newline="") as src:
        items = list(csv.DictReader(src))
    assert len({r["context_sha256"] for r in items}) == len(items)
    with (directory/"summary.csv").open(encoding="utf8", newline="") as src:
        summary = list(csv.DictReader(src))
    with (directory/"by_seed.csv").open(encoding="utf8", newline="") as src:
        details = {(r["test_task"],r["budget"],r["seed"]): r for r in csv.DictReader(src)}
    protocol = json.loads((directory/"protocol.json").read_text("utf8"))
    score = {"W":1., "T":.5, "L":0.}
    for row in summary:
        test, n = row["test_task"], row["budget"]
        other = {"helpful":"harmless", "harmless":"helpful"}[test]
        subset = [r for r in items if r["test_task"] == test]
        assert len(subset) == int(row["pairs"])
        differences = []
        for seed in protocol["seed_ids"]:
            obs = details[test,n,str(seed)]
            same = np.array([score[r[f"{test}_{n}_s{seed}"]] for r in subset])
            across = np.array([score[r[f"{other}_{n}_s{seed}"]] for r in subset])
            delta = same-across
            np.testing.assert_allclose([same.mean(), across.mean(), delta.mean()],
                                       [float(obs[k]) for k in ("within","across","difference")])
            differences.append(delta)
        all_seeds = np.asarray(differences)
        draw_means = all_seeds.mean(axis=1)
        per_item = all_seeds.mean(axis=0)
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        bootstrap = [per_item[rng.integers(len(subset),size=len(subset))].mean() for _ in range(5000)]
        np.testing.assert_allclose(
            [float(row[k]) for k in ("difference", "train_min", "train_max","test_lo","test_hi")],
            [draw_means.mean(), draw_means.min(), draw_means.max(), *np.percentile(bootstrap,[2.5,97.5])])
    receipt = directory / "reproduction.json"
    if receipt.exists():
        hashes = json.loads(receipt.read_text("utf8"))["sha256"]
        for name, expected in hashes.items():
            assert hashlib.sha256((directory/name).read_bytes()).hexdigest() == expected, name
    print(f"{len(items)} unique contexts, {len(details)} seed comparisons, {len(summary)} intervals verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[2]/"results/training_stability")
    check(p.parse_args().results)
