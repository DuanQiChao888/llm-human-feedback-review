"""Enumerate shared candidate subsets, compute paired document estimates, or verify the release."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parents[1] / "results/selection_bias"
PROTOCOL = json.loads((HERE / "protocol.json").read_text("utf8"))
BUDGETS = PROTOCOL["budgets"]
METRICS = ["reward", "expert_mean", *PROTOCOL["expert_dimensions"], "crowd_mean", "summary_tokens"]

def data_bytes(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:(f"{v:.8f}" if isinstance(v, (float, np.floating)) else v) for k,v in row.items()})
    return handle.getvalue().encode("utf8")

def check_inputs(data, inference):
    # The published token counts allow us to check that all eight candidates
    # were scored with equal prefix lengths within a document.
    prefixes = {}
    rewards = defaultdict(set)
    clipped = 0
    for row in data:
        doc = row["article_id"]
        original, prefix, summary, kept, raters = (
            int(row[k]) for k in ("article_tokens", "article_tokens_used", "summary_tokens",
                                  "summary_tokens_used", "raters")
        )
        if (not 0 < prefix <= original or not 0 < kept <= summary or raters != 3
                or prefix + kept > PROTOCOL["max_tokens"]):
            raise ValueError(f"Inconsistent input lengths or expert count: {doc}")
        if prefixes.setdefault(doc, (original, prefix)) != (original, prefix):
            raise ValueError(f"Unequal within-document article lengths: {doc}")
        for metric in PROTOCOL["expert_dimensions"]:
            total = raters * float(row[metric])
            if abs(total - round(total)) > 1e-10:
                raise ValueError(f"Expert dimension incompatible with three ratings: {doc}")
        clipped += kept < summary
        rewards[doc].add(float(row["reward"]))
    lengths = [prefix for _, prefix in prefixes.values()]
    expected = {
        "documents": len(prefixes), "fixed_candidates": len(data),
        "clipped_candidate_summaries": clipped,
        "excluded_source_suffix_documents": sum(n > p for n, p in prefixes.values()),
        "article_prefix_tokens_min": min(lengths), "article_prefix_tokens_max": max(lengths),
        "nonunique_reward_values": len(data) - sum(map(len, rewards.values())),
        "duplicate_model_inputs_within_pool": 0,
    }
    for name, value in expected.items():
        if inference[name] != value:
            raise ValueError(f"Inconsistent inference metadata: {name}")


def get_draws(data):
    grouped = defaultdict(list)
    for row in data:
        if not row["article_id"].strip() or not row["system_id"].strip():
            raise ValueError("Blank document or candidate ID")
        grouped[row["article_id"]].append(row)
    ids = sorted(grouped)
    if len(ids) != 100:
        raise ValueError("Incomplete document set")
    selected = np.empty((len(ids), len(BUDGETS), len(METRICS)))
    random = np.empty_like(selected)
    doc_rows = []
    for d, doc_id in enumerate(ids):
        group = grouped[doc_id]
        if len(group) != 8 or len({r["system_id"] for r in group}) != 8:
            raise ValueError("Each document must have eight different systems")
        vals = np.array([[float(r[m]) for m in METRICS] for r in group])
        if not np.isfinite(vals).all() or not np.allclose(vals[:, 1], vals[:, 2:6].mean(axis=1),rtol=0,atol=1e-10):
            raise ValueError("Invalid candidate scores")
        if np.any(vals[:,1:-1]<1) or np.any(vals[:,1:-1]>5) or np.any(vals[:,-1]<1):
            raise ValueError("Independent ratings outside 1–5")
        for b, n in enumerate(BUDGETS):
            # All size-n subsets are equally likely prefixes of the same uniform ordering.
            subsets = np.array(list(itertools.combinations(range(8), n)))
            items = vals[subsets]
            rm = items[:,:,0]
            top = (rm == rm.max(axis=1,keepdims=True)).astype(float)
            top /= top.sum(axis=1,keepdims=True)
            selected[d,b,:] = (items*top[:,:,None]).sum(axis=1).mean(axis=0)
            random[d,b,:] = items.mean(axis=1).mean(axis=0)
            # Independent order-statistic check, including ties at each reward level.
            analytic = np.zeros(len(METRICS))
            for score in np.unique(vals[:,0]):
                tied = vals[:,0] == score
                below = int(np.sum(vals[:,0] < score))
                at_or_below = below + int(tied.sum())
                probability = (math.comb(at_or_below,n)-math.comb(below,n))/math.comb(8,n)
                analytic += probability * vals[tied].mean(axis=0)
            if not np.allclose(analytic, selected[d,b,:],rtol=0,atol=1e-12):
                raise ValueError("Enumeration and order-statistic checks disagree")
            for j, metric in enumerate(METRICS):
                s, r = selected[d,b,j], random[d,b,j]
                doc_rows.append(dict(article_id=doc_id, budget=n, subsets=len(subsets), metric=metric,
                                     reward_selected=s, random_selected=r, paired_gain=s-r))
    if not np.allclose(random, random[:,:1,:], rtol=0, atol=1e-12) or not np.allclose(selected[:,0,:],random[:,0,:],rtol=0,atol=1e-12):
        raise ValueError("N=1 identity or marginal random-control invariance failed")
    if np.any(np.diff(selected[:,:,0],axis=1) < -1e-10):
        raise ValueError("Expected maximum reward is not monotone")
    return doc_rows, selected, random

def estimate(samples, weights):
    distribution = weights @ samples
    low,high = np.quantile(distribution,[0.025,0.975])
    return samples.mean(), low, high

def build(data):
    rows, sel, rnd = get_draws(data)
    docs = sel.shape[0]
    generator = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    indices = generator.integers(docs, size=(PROTOCOL["bootstrap_draws"],docs))
    weights = np.array([np.bincount(i,minlength=docs)/docs for i in indices])
    summary, changes = [], []
    for b,n in enumerate(BUDGETS):
        for j,m in enumerate(METRICS):
            s,r=sel[:,b,j],rnd[:,b,j]
            gap=s-r
            sm,sl,sh=estimate(s,weights)
            rm,rl,rh=estimate(r,weights)
            gm,gl,gh=estimate(gap,weights)
            summary.append(dict(budget=n,metric=m,documents=docs,reward_selected=sm,select_low=sl,select_high=sh,
                                random_selected=rm,random_low=rl,random_high=rh,paired_gain=gm,gain_low=gl,gain_high=gh,
                                improved=int(np.sum(gap>1e-10)),tied=int(np.sum(np.abs(gap)<=1e-10)),worse=int(np.sum(gap< -1e-10))))
            if b:
                md,lo,hi=estimate(gap - (sel[:,b-1,j]-rnd[:,b-1,j]),weights)
                changes.append(dict(from_budget=BUDGETS[b-1],to_budget=n,metric=m,change_in_paired_gain=md,low=lo,high=hi))
    return {"per_document.csv":data_bytes(rows),"summary.csv":data_bytes(summary),"budgets_intervals.csv":data_bytes(changes)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--verify",action="store_true",help="Read-only: recompute and verify rounded numeric tables and SHA-256")
    args=parser.parse_args()
    with (args.out/"candidates.csv").open(encoding="utf8",newline="") as f:
        data=list(csv.DictReader(f))
    outputs=build(data)
    check_inputs(data, json.loads((args.out / "inference.json").read_text("utf8")))
    paths=["candidates.csv","inference.json",*outputs]
    if args.verify:
        receipt=json.loads((args.out/"reproduction.json").read_text("utf8"))
        for name in paths:
            actual=(args.out/name).read_bytes()
            if hashlib.sha256(actual).hexdigest()!=receipt["sha256"][name]:
                raise ValueError("Digest mismatch in " + name)
            # Float tolerances permit small cross-platform BLAS rounding changes.
            if name in outputs:
                table=list(csv.DictReader(io.StringIO(actual.decode("utf8"))))
                other=list(csv.DictReader(io.StringIO(outputs[name].decode("utf8"))))
                if len(table)!=len(other) or table[0].keys()!=other[0].keys():
                    raise ValueError("Mismatched table structure in "+name)
                for left,right in zip(table,other):
                    for k,v in left.items():
                        if v==right[k]: continue
                        if k in {"article_id","metric"} or not math.isclose(float(v),float(right[k]),rel_tol=0,abs_tol=1.1e-8):
                            raise ValueError("Mismatched value "+k+" in "+name)
        print("Verified 100 fixed pools, 800 candidate scores, 3,200 paired rows and all budget intervals.")
    else:
        for name,payload in outputs.items():
            (args.out/name).write_bytes(payload)
        receipt={"scope":"Inference and exact subset evaluation on the same Linux container. verify recomputes subset selection, random control, paired gains, intervals, and document counts from the candidate table.",
                 "bootstrap":"5,000 paired article resamples, percentile interval, conditional on this fixed eight-system-output pool per article; no refitting or rater resampling.",
                 "sha256":{name:hashlib.sha256((args.out/name).read_bytes()).hexdigest() for name in paths}}
        (args.out/"reproduction.json").write_text(json.dumps(receipt,indent=2)+"\n","utf8")
if __name__=="__main__":
    main()
