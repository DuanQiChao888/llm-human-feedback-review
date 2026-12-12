"""Fit response-level pairwise TF-IDF rankers on disjoint fixed HH training prompts."""

from pathlib import Path
import argparse
import json
import time
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from common import (
    DEFAULT_INPUT,
    OUTPUT,
    PROTO,
    TASKS,
    csv_file,
    test_rows,
    text_hash,
    valid_records,
    verify,
)


def training_sample(path, task, heldout):
    eligible = list(valid_records(path))
    ranked = sorted(
        eligible, key=lambda row: text_hash(f"group6-pair-rank-v1/{task}/{row[0]}")
    )
    selected = []
    seen = set()
    overlap = duplicates = 0
    for line, hist, a, b, h in ranked:
        if h in heldout:
            overlap += 1
        elif h in seen:
            duplicates += 1
        else:
            seen.add(h)
            if len(selected) < max(PROTO["budgets"]):
                selected.append((line, a, b, h))
    if len(selected) != max(PROTO["budgets"]):
        raise ValueError(f"Insufficient disjoint training contexts for {task}")
    return selected, dict(
        valid_records=len(eligible),
        test_overlap_records=overlap,
        duplicate_history_records=duplicates,
        eligible_unique=len(seen),
    )


def difference(vectorizer, a, b):
    return vectorizer.transform(a) - vectorizer.transform(b)


def fit(rows, tests):
    a = [r[1] for r in rows]
    b = [r[2] for r in rows]
    opts = PROTO["tfidf"].copy()
    opts["ngram_range"] = tuple(opts["ngram_range"])
    # The default max_features cutoff uses an unstable sort at frequency ties
    # on some NumPy versions. Make this tie policy explicit across machines.
    counts = CountVectorizer(ngram_range=opts["ngram_range"], min_df=opts["min_df"])
    x_count = counts.fit_transform(a + b)
    terms = counts.get_feature_names_out()
    freq = np.asarray(x_count.sum(axis=0)).ravel()
    keep = np.lexsort((terms, -freq))[: opts["max_features"]]
    vocabulary = {term: i for i, term in enumerate(sorted(terms[keep]))}
    opts.pop("max_features")
    opts.pop("min_df")
    tfidf = TfidfVectorizer(vocabulary=vocabulary, **opts)
    tfidf.fit(a + b)
    pairs = difference(tfidf, a, b)
    # Mirroring supplies both label classes while retaining unit weight per pair.
    x = sp.vstack([pairs, -pairs], format="csr")
    y = np.repeat([1, 0], len(a))
    opt = PROTO["logistic"].copy()
    half = opt.pop("mirrored_pair_weights")
    model = LogisticRegression(**opt, random_state=PROTO["seed"])
    model.fit(x, y, sample_weight=np.full(len(y), half))
    if model.n_iter_[0] >= opt["max_iter"]:
        raise RuntimeError("Lexical ranker did not converge")
    scores = model.decision_function(
        difference(tfidf, [r[1] for r in tests], [r[2] for r in tests])
    )
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite lexical scores")
    return scores, len(tfidf.vocabulary_), int(model.n_iter_[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    verify(args.cache, "data-lock.json")
    tests, heldout = test_rows(args.cache)
    start = time.monotonic()
    scores = [
        dict(subset=k[0], source_line=k[1], prompt_hash=h) for k, a, b, hist, h in tests
    ]
    audits = {}
    membership = []
    for task in TASKS:
        rows, audit = training_sample(
            args.cache / f"{task}-train.jsonl.gz", task, heldout
        )
        audits[task] = audit
        audit["fits"] = []
        for i, (line, a, b, h) in enumerate(rows, 1):
            membership.append(
                dict(subset=task, priority_rank=i, source_line=line, prompt_hash=h)
            )
        for n in PROTO["budgets"]:
            with threadpool_limits(limits=1):
                margins, vocab, iterations = fit(rows[:n], tests)
            for rec, value in zip(scores, margins):
                rec[f"tfidf_{task}_{n}"] = round(float(value), 8)
            audit["fits"].append(dict(budget=n, features=vocab, iterations=iterations))
    csv_file(args.output / "tfidf_scores.csv", scores)
    csv_file(args.output / "train_sample.csv", membership)
    details = dict(
        excluded_test_prompt_hashes=len(heldout),
        test_pairs=len(tests),
        tasks=audits,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        elapsed_seconds=round(time.monotonic() - start, 2),
    )
    (args.output / "fit.json").write_text(json.dumps(details, indent=2) + "\n", "utf8")
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
