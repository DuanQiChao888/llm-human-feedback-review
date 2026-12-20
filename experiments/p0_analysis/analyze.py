"""Paired diagnostics for HelpSteer2 reward fitting and online policy updates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/p0"
SEED, DRAWS = 15017, 10000


def contrasts(table, variables, comparisons, cluster, out):
    """Keep all arms and seeds of a sampled item together. Seeds are fixed."""
    x = table.groupby([cluster, "condition"])[variables].mean().unstack("condition")
    assert not x.isna().any().any()
    indices = np.random.default_rng(SEED).integers(0, len(x), (DRAWS, len(x)))
    for a, b in comparisons:
        for col in variables:
            d = (x[col][a] - x[col][b]).to_numpy()
            low, high = np.quantile(d[indices].mean(axis=1), [.025, .975])
            out.append([a, b, col, len(x), d.mean(), low, high])


def reward(ci):
    r = pd.read_csv(SRC / "rm_predictions.csv")
    assert not r.duplicated(["seed", "row", "method"]).any()
    r = r.loc[r.pref.ne(0)].copy()
    r["points"] = (1 + np.sign(r.pref * r.margin)) * 50
    wide = r.pivot(index=["seed", "row", "pref"], columns="method", values="points")
    assert wide.shape == (1056, 5) and wide.isin([0, 100]).all().all()
    switches = wide.reset_index()
    switches["gain"] = (switches.C > switches.B).astype(int)
    switches["loss"] = (switches.C < switches.B).astype(int)
    switches["strength"] = switches.pref.abs()
    switches["changed"] = switches.gain + switches.loss
    contrasts(r.assign(condition=r.method), ["points"],
              [("B", "A"), ("C", "B"), ("D", "B"), ("E", "A")], "row", ci)
    return {
        "accuracy_pp": wide.groupby(level="seed").mean().T.rename_axis("method").reset_index(),
        "switch_by_seed": switches.groupby("seed")[["gain", "loss"]].sum().reset_index(),
        "switch_by_strength": switches.groupby("strength")[["gain", "loss"]].sum().reset_index(),
        "switch_by_pair": switches.groupby("row").changed.sum().value_counts().sort_index()
                                  .rename_axis("seeds_changed").reset_index(name="n_pairs"),
    }


def policy(ci):
    x = pd.read_csv(SRC / "heldout_values.csv")
    key = ["arm", "seed", "index"]
    assert not x.duplicated(key + ["step"]).any()
    assert len(x) == 3168 and not x["empty"].any()
    x["pass40"] = x.words.le(40).astype(int)
    assert not (x.pass40 & x.truncated).any()
    x["over_finished"] = 1 - x.pass40 - x.truncated
    cols = ["proxy", "eval_helpfulness", "length", "words", "truncated", "pass40", "over_finished"]
    base = x.loc[x.step.eq(0)]
    assert base.groupby("index")[cols].nunique().eq(1).all().all()
    x = x.merge(base[key + cols], on=key, suffixes=("", "_0"), validate="many_to_one")
    x["lost"] = x.pass40_0 * (1 - x.pass40)
    x["lost_both_up"] = x.lost * (x.proxy > x.proxy_0) * (x.eval_helpfulness > x.eval_helpfulness_0)
    x["condition"] = x.arm + "_" + x.step.astype(str)
    pairs = [(a + "_200", a + "_0") for a in ["weak", "medium", "strong"]]
    pairs += [("strong_200", "weak_200"), ("medium_200", "weak_200"), ("weak_200", "weak_120")]
    contrasts(x, cols, pairs, "index", ci)
    by = ["arm", "beta", "step"]
    curves = x.groupby(by)[cols].mean().reset_index().sort_values(["beta", "step"])
    counts = ["pass40_0", "pass40", "lost", "lost_both_up", "truncated", "over_finished"]
    subset = x.loc[x.step.eq(200) & x.arm.ne("strong") & x.pass40_0.eq(1)]
    assert subset.groupby("index").size().eq(4).all() and subset["index"].nunique() == 34
    stable = subset.groupby("index")[["lost", "lost_both_up"]].sum().reset_index()
    return {
        "same_prompts": stable,
        "curves": curves,
        "paired_counts": x.groupby(by + ["seed"])[counts].sum().reset_index(),
        "endpoint": x[x.step.eq(200)].groupby(["arm", "beta"])[counts].sum().reset_index(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results/p0_analysis")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ci = []
    data = {**reward(ci), **policy(ci)}
    data["contrasts"] = pd.DataFrame(ci, columns="left right metric n estimate lower upper".split())
    digests = {}
    for name, df in data.items():
        p = args.out / (name + ".csv")
        df.to_csv(p, index=False, float_format="%.9f", lineterminator="\n")
        digests[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    receipt = {"bootstrap_seed": SEED, "draws": DRAWS, "sha256": digests}
    (args.out / "reproduction.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
