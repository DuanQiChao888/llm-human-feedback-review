"""Rebuild the context and model contrasts from the 800 released candidate logits."""
import csv
import hashlib
import io
import itertools
import json
import math
from collections import defaultdict

import numpy as np

from analyze import BUDGETS, METRICS, PROTOCOL, data_bytes, estimate, get_draws

CONDITIONS = ("deberta", "deberta_swap", "deberta_blank")
CONTRASTS = (("deberta", "gpt2"), ("deberta", "deberta_swap"), ("deberta", "deberta_blank"))
DRAWS = PROTOCOL["bootstrap_draws"]
SEED = PROTOCOL["bootstrap_seed"]


def index(row):
    return row["article_id"], row["system_id"]


def read_scores(directory, original):
    run = json.loads((directory / "run.json").read_text("utf8"))
    with (directory / "scores.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scores = {index(row): row for row in rows}
    if len(rows) != len(scores) or len(scores) != 800 or set(scores) != set(map(index, original)):
        raise ValueError("Missing, extra or repeated fixed candidate")
    documents = defaultdict(list)
    for r in rows:
        documents[r["article_id"]].append(r)
    ids = sorted(documents)
    length = {d: int(group[0]["source_tokens"]) for d, group in documents.items()}
    ordered = sorted(ids, key=lambda d: (length[d], d))
    room = PROTOCOL["max_tokens"] - run["task_tokens"] - 3
    clipped, prefix_lengths = 0, []
    for i, doc in enumerate(ordered):
        group = documents[doc]
        donor = ordered[i ^ 1]
        answers = [int(row["summary_tokens"]) for row in group]
        used = min(length[doc], length[donor], room - max(answers))
        if len(group) != 8 or min(answers) <= 0 or used <= 0:
            raise ValueError("Invalid fixed pool or token counts")
        for row in group:
            if (row["swap_id"] != donor or int(row["source_used"]) != used
                    or int(row["source_tokens"]) != length[doc]):
                raise ValueError("Inconsistent exchange or prefix length")
        prefix_lengths.append(used)
        clipped += used < length[doc]
    if (not run["workers"] or run["conditions"] != list(CONDITIONS) or run["documents"] != len(documents)
            or run["candidates"] != len(rows) or run["forward_inputs"] != len(rows) * len(CONDITIONS)
            or run["max_tokens"] != PROTOCOL["max_tokens"]):
        raise ValueError("Invalid scoring metadata")
    for i, w in enumerate(run["workers"]):
        count = 2 * len(range(i, len(documents) // 2, len(run["workers"])))
        if (w["shard"], w["documents"], w["candidates"], w["forward_inputs"]) != (i, count, count*8, count*24):
            raise ValueError("Shard count mismatch")
    pairs = np.array([ids.index(doc) for doc in ordered]).reshape(-1, 2)
    stats = dict(clipped_source_documents=clipped, complete_summary_count=len(rows),
                 source_tokens_used_min=min(prefix_lengths), source_tokens_used_max=max(prefix_lengths))
    return scores, pairs, stats


def resampling_weights(n):
    rng = np.random.default_rng(SEED)
    samples = rng.integers(n, size=(DRAWS, n))
    return np.array([np.bincount(row, minlength=n) / n for row in samples])


def counts(diff):
    return dict(improved=int(np.sum(diff > 1e-10)), tied=int(np.sum(np.abs(diff) <= 1e-10)),
                worse=int(np.sum(diff < -1e-10)))


def choice_overlap(left, right, budget):
    """Expected same-choice probability under independent uniform tie breaking."""
    subsets = np.array(list(itertools.combinations(range(8), budget)))
    def probabilities(rewards):
        subset = rewards[:, subsets]
        top = subset == subset.max(axis=2, keepdims=True)
        return top / top.sum(axis=2, keepdims=True)
    return (probabilities(left) * probabilities(right)).sum(axis=2).mean(axis=1)


def context_checks(reward, exchanges):
    """Same completions under true and swapped prefixes, clustered by exchange pair.

    A prompt-dependent score shift can affect all candidates without changing their
    ranking. Compare the level shift with the fraction of pairwise order reversals.
    """
    true, swapped = reward["deberta"], reward["deberta_swap"]
    gap = true - swapped
    a, b = np.triu_indices(8, 1)
    reversals = (true[:, a] - true[:, b]) * (swapped[:, a] - swapped[:, b]) < 0
    measures = {
        "candidate_score_increase": gap > 0,
        "article_mean_score_increase": gap.mean(axis=1, keepdims=True) > 0,
        "pairwise_reversal": reversals,
        "mean_logit_difference": gap,
    }
    result = []
    for metric, measure in measures.items():
        mean, lo, hi = estimate(measure.mean(axis=1), exchanges)
        count = int(measure.sum()) if measure.dtype == np.bool_ else ""
        result.append(dict(metric=metric, observations=measure.size, count=count,
                           estimate=mean, low=lo, high=hi, bootstrap_units=50))
    return result


def context_budget(data, switches, expert_gap, exchanges):
    """Contrasts of the same exchange intervention across candidate budgets.

    Within an article, integrate over all subsets of each size before differencing.
    The same 50 exchange pairs are drawn at each budget. Treating the four budget
    estimates as independent would discard both sources of pairing.
    """
    ids = sorted({row["article_id"] for row in data})
    values = {"switch_rate": np.column_stack(switches), "expert_gap": expert_gap}
    detail, changes = [], []
    for row, doc in enumerate(ids):
        for i, budget in enumerate(BUDGETS):
            detail.append(dict(article_id=doc, budget=budget,
                               **{key: v[row, i] for key, v in values.items()}))
    for a, b in itertools.combinations(range(len(BUDGETS)), 2):
        for metric, series in values.items():
            delta, lo, hi = estimate(series[:, b] - series[:, a], exchanges)
            changes.append(dict(budget_from=BUDGETS[a], budget_to=BUDGETS[b],
                                metric=metric, documents=len(ids), bootstrap_units=len(ids)//2,
                                before=series[:, a].mean(), after=series[:, b].mean(),
                                delta=delta, low=lo, high=hi))
    return {"context_by_article.csv": data_bytes(detail),
            "context_budget.csv": data_bytes(changes)}


def panel_directions(data, reward):
    """Compare panel rankings of two selected texts, apart from identical picks.

    At N=8 every maximum is unique in the released data. Unlike the subset
    expectations, an article-level record with two named systems requires this.
    """
    out = []
    groups = [data[i:i+8] for i in range(0, len(data), 8)]
    for left, right in CONTRASTS:
        for i, group in enumerate(groups):
            winners = []
            for condition in (left, right):
                logits = reward[condition][i]
                best = np.flatnonzero(logits == logits.max())
                if len(best) != 1:
                    raise ValueError("The N=8 direction table requires unique maxima")
                winners.append(group[best.item()])
            a, b = winners
            expert, crowd = (float(a[field]) - float(b[field])
                             for field in ("expert_mean", "crowd_mean"))
            if a["system_id"] == b["system_id"]:
                direction = "same_summary"
            elif abs(expert) < 1e-10 or abs(crowd) < 1e-10:
                direction = "rating_tie"
            elif expert * crowd > 0:
                direction = "agree"
            else:
                direction = "oppose"
            out.append(dict(article_id=a["article_id"], left=left, right=right,
                            left_system=a["system_id"], right_system=b["system_id"],
                            expert_gap=expert, crowd_gap=crowd, direction=direction))
    return data_bytes(out)


def tables(data, scores, pairs):
    n = 2 * len(pairs)
    articles = resampling_weights(n)
    # Every swapped article is also a donor. Bootstrap both members together.
    exchanges = np.zeros_like(articles)
    weights = resampling_weights(len(pairs))
    for j in (0, 1):
        exchanges[:, pairs[:, j]] = weights / 2
    summary, paired, agreement, panel_gaps = [], [], [], []
    selected, reward = {}, {}
    for name in ("gpt2", *CONDITIONS):
        rows = data if name == "gpt2" else [dict(r, reward=scores[index(r)][name]) for r in data]
        _, chosen, random = get_draws(rows)
        selected[name] = chosen
        # Preserve each document's original system order across all four scorers.
        reward[name] = np.array([float(r["reward"]) for r in rows]).reshape(n, 8)
        w = exchanges if name == "deberta_swap" else articles
        for i, budget in enumerate(BUDGETS):
            for j, metric in enumerate(METRICS):
                s, r = chosen[:, i, j], random[:, i, j]
                sm, sl, sh = estimate(s, w)
                rm, rl, rh = estimate(r, w)
                delta, low, high = estimate(s-r, w)
                summary.append(dict(selector=name, budget=budget, metric=metric, documents=n,
                                    reward_selected=sm, select_low=sl, select_high=sh,
                                    random_selected=rm, random_low=rl, random_high=rh,
                                    paired_gain=delta, gain_low=low, gain_high=high,
                                    **counts(s-r), bootstrap_units=50 if w is exchanges else n))
    switches = []
    for left, right in CONTRASTS:
        w = exchanges if right == "deberta_swap" else articles
        for i, budget in enumerate(BUDGETS):
            base = dict(left=left, right=right, budget=budget, documents=n,
                        bootstrap_units=50 if w is exchanges else n)
            same = choice_overlap(reward[left], reward[right], budget)
            if right == "deberta_swap":
                switches.append(1.0 - same)
            mean, lo, hi = estimate(same, w)
            agreement.append(dict(**base, same_choice_rate=mean, low=lo, high=hi))
            # Compare the *same* selected texts under both panels. Subtract
            # within-document score differences before drawing the interval.
            panel = {}
            for label in ("expert_mean", "crowd_mean"):
                k = METRICS.index(label)
                panel[label] = selected[left][:, i, k] - selected[right][:, i, k]
            expert_gap, crowd_gap = panel["expert_mean"], panel["crowd_mean"]
            delta, lo, hi = estimate(expert_gap - crowd_gap, w)
            panel_gaps.append(dict(**base, expert_gap=expert_gap.mean(),
                                   crowd_gap=crowd_gap.mean(), difference=delta,
                                   low=lo, high=hi))
            # Independent ratings and the common GPT-2 token ruler are comparable.
            # Do not subtract raw reward logits from different models.
            for j, metric in enumerate(METRICS):
                if metric == "reward":
                    continue
                gap = selected[left][:, i, j] - selected[right][:, i, j]
                delta, lo, hi = estimate(gap, w)
                paired.append(dict(**base, metric=metric, delta=delta, low=lo, high=hi, **counts(gap)))
    expert = METRICS.index("expert_mean")
    gap = selected["deberta"][:, :, expert] - selected["deberta_swap"][:, :, expert]
    return {**context_budget(data, switches, gap, exchanges),
            "panel_contrasts.csv": data_bytes(panel_gaps),
            "panel_directions.csv": panel_directions(data, reward),
            "summary.csv": data_bytes(summary), "paired.csv": data_bytes(paired),
            "agreement.csv": data_bytes(agreement),
            "context.csv": data_bytes(context_checks(reward, exchanges))}


def verify_table(expected, actual):
    def parse(payload):
        return list(csv.DictReader(io.StringIO(payload.decode("utf8"))))
    rows, new = parse(expected), parse(actual)
    if len(rows) != len(new):
        raise ValueError("Row count differs")
    for row, recomputed in zip(rows, new):
        if row.keys() != recomputed.keys():
            raise ValueError("Column names differ")
        for key, value in row.items():
            if value == recomputed[key]:
                continue
            if key in ("left", "right", "selector", "metric", "article_id",
                           "left_system", "right_system", "direction") or not math.isclose(
                    float(value), float(recomputed[key]), rel_tol=0, abs_tol=1.1e-8):
                raise ValueError(f"Recomputation differs in {key}: {value} vs {recomputed[key]}")


def report(directory, original, verify, provenance):
    run = json.loads((directory / "run.json").read_text("utf8"))
    if any(run.get(k) != v for k, v in provenance.items()):
        raise ValueError("Run metadata and pinned model, task or baseline do not match")
    scores, pairs, stats = read_scores(directory, original)
    if [r["article_id"] for r in original] != sorted(r["article_id"] for r in original):
        raise ValueError("Expected sorted baseline article groups")
    outputs = tables(original, scores, pairs)
    path = directory / "reproduction.json"
    if verify:
        record = json.loads(path.read_text("utf8"))
        if record["windows"] != stats:
            raise ValueError("Incorrect truncation counts")
        for name in ["scores.csv", "run.json", *outputs]:
            actual = (directory / name).read_bytes()
            if hashlib.sha256(actual).hexdigest() != record["sha256"][name]:
                raise ValueError("Digest mismatch in " + name)
            if name in outputs:
                verify_table(actual, outputs[name])
        print("Verified 800 candidates, 50 exchanges, 2,400 scores, budget contrasts and panel rankings.")
    else:
        for name, payload in outputs.items():
            (directory / name).write_bytes(payload)
        receipt = dict(windows=stats, budgets=BUDGETS, selection=PROTOCOL["selection"],
                       control=PROTOCOL["control"], draws=DRAWS, seed=SEED,
                       bootstrap="Percentile 95% intervals: 50 exchange pairs for all swap estimates, 100 articles otherwise. Fixed pools, source lengths and expert labels.",
                       lengths="scores.csv uses DeBERTa tokens. All length outcome metrics use the same GPT-2 tokenizer from ../candidates.csv.",
                       direction="Paired contrasts are left minus right. Original GPT-2 versus DeBERTa compares complete scoring pipelines.",
                       context="Same summary, true minus swapped DeBERTa logit. Strict increases and pairwise reversals. Cross-prompt shifts alone do not imply a better ranking.",
                       panel_directions="N=8 only. Separate identical picks, ties in either rating mean, concordant and discordant signs. Ratings are not direct preference votes.",
                       panel_contrasts="Expert minus crowd left-right difference on identical selections. Fixed ratings. Pointwise intervals over articles or exchange pairs.",
                       context_budget="Exploratory paired budget contrasts, larger minus smaller. Switch rate is one minus same-choice probability. Expert gap is matched minus swapped. Pointwise intervals.",
                       sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                               for name in ["scores.csv", "run.json", *outputs]})
        path.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf8"))
