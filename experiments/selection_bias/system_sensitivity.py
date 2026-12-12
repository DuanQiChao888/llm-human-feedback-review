"""Fixed-budget leave-one-system-out analysis of the published SummEval pool."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from analyze import DEFAULT_OUT, PROTOCOL, data_bytes

METRICS = ("expert_mean", "consistency")
BUDGETS = (2, 4, 7)


def selection(pool, n):
    """Exact gain over uniform from the same subset, averaging reward ties."""
    sets = np.asarray(list(combinations(range(len(pool)), n)))
    items = pool[sets]
    scores = items[:, :, 0]
    win = scores == scores.max(axis=1, keepdims=True)
    weights = win / win.sum(axis=1, keepdims=True)
    chosen = (items[:, :, 1:] * weights[:, :, None]).sum(axis=1).mean(axis=0)
    random = items[:, :, 1:].mean(axis=(0, 1))
    if not np.allclose(random, pool[:, 1:].mean(axis=0), rtol=0, atol=1e-12):
        raise ValueError("The uniform control must equal the current pool mean")
    return chosen, random


def compute(rows, selector):
    articles = defaultdict(dict)
    systems = sorted({r["system_id"] for r in rows}, key=lambda s: int(s[1:]))
    for row in rows:
        pool = articles[row["article_id"]]
        key = row["system_id"]
        if key in pool:
            raise ValueError("Duplicate system within an article")
        pool[key] = [float(row[m]) for m in ("reward", *METRICS)]
    if len(systems) != 16 or len(articles) != 100 or any(len(a) != 8 for a in articles.values()):
        raise ValueError("Unexpected candidate pool")
    docs = len(articles)
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    draws = rng.integers(docs, size=(PROTOCOL["bootstrap_draws"], docs))
    weights = np.asarray([np.bincount(x, minlength=docs) / docs for x in draws])
    exposures = np.zeros(len(systems), dtype=int)
    wins = np.zeros(len(systems))
    results = np.zeros((len(BUDGETS), len(systems) + 1, docs, 2, len(METRICS)))
    for i, doc in enumerate(sorted(articles)):
        group = articles[doc]
        keys = list(group)
        values = np.asarray(list(group.values()))
        if not np.isfinite(values).all() or np.any((values[:, 1:] < 1) | (values[:, 1:] > 5)):
            raise ValueError("Invalid scores")
        top = values[:, 0] == values[:, 0].max()
        for j, system in enumerate(keys):
            exposures[systems.index(system)] += 1
            wins[systems.index(system)] += top[j] / top.sum()
        for b, n in enumerate(BUDGETS):
            result = results[b, :, i]
            result[:] = selection(values, n)
            for j, system in enumerate(keys):
                result[systems.index(system) + 1] = selection(np.delete(values, j, axis=0), n)
            # Every size-n subset survives exactly 8-n of the eight possible deletions.
            if not np.allclose(result[1:].mean(axis=0), result[0], atol=1e-12, rtol=0):
                raise ValueError("Uniform omission must reproduce the original expected outcome")
    if exposures.sum() != docs * 8 or not np.isclose(wins.sum(), docs):
        raise ValueError("Inconsistent system totals")
    output = []
    for b, n in enumerate(BUDGETS):
        for m, metric in enumerate(METRICS):
            chosen, uniform = results[b, :, :, 0, m], results[b, :, :, 1, m]
            gain = chosen - uniform
            delta = gain - gain[0]
            # Reuse exactly the same resampled articles before and after omission.
            ci = np.quantile(weights @ np.vstack((gain, delta)).T, [.025, .975], axis=0)
            # One family for each metric and budget: control simultaneous error
            # across all 16 omissions, including the most influential system.
            centered = (weights @ delta[1:].T) - delta[1:].mean(axis=1)
            radius = np.quantile(np.abs(centered).max(axis=1), .95)
            for j, system in enumerate(["none", *systems]):
                output.append(dict(
                    budget=n, metric=metric, selector=selector, removed=system, articles=docs,
                    pool_count=int(exposures[j - 1]) if j else "",
                    wins_at_8=wins[j - 1] if j else "",
                    reward_selected=chosen[j].mean(), uniform_selected=uniform[j].mean(),
                    gain=gain[j].mean(), low=ci[0, j], high=ci[1, j],
                    change=delta[j].mean(), change_low=ci[0, len(gain)+j],
                    change_high=ci[1, len(gain)+j],
                    simultaneous_low=delta[j].mean()-radius if j else "",
                    simultaneous_high=delta[j].mean()+radius if j else ""))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    source = args.out / "candidates.csv"
    expected = json.loads((args.out / "reproduction.json").read_text("utf8"))["sha256"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected[source.name]:
        raise ValueError("Candidate table differs from its release receipt")
    with source.open(encoding="utf8", newline="") as stream:
        inputs = list(csv.DictReader(stream))
    with (args.out / "scorer_transfer/scores.csv").open(encoding="utf8", newline="") as stream:
        comparison = list(csv.DictReader(stream))

    def key(row):
        return row["article_id"], row["system_id"]

    other = {key(row): row["deberta"] for row in comparison}
    if len(comparison) != len(other) or set(other) != {key(r) for r in inputs}:
        raise ValueError("The two scorers must cover exactly the same candidate set")
    alternate = [dict(row, reward=other[key(row)]) for row in inputs]
    output = data_bytes(compute(inputs, "gpt2") + compute(alternate, "deberta"))
    path = args.out / "system_sensitivity.csv"
    if args.verify:
        if output != path.read_bytes():
            raise ValueError(f"Recomputed estimates differ from {path.name}")
        print("Verified all system exclusions, two metrics and three matched budgets.")
    else:
        path.write_bytes(output)


if __name__ == "__main__":
    main()
