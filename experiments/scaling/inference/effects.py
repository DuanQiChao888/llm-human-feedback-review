"""Matched prompt comparisons of model scale and KL coefficient. Python 3.10+, stdlib."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean, quantiles

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results"
KEYS = {"05": DATA / "p0", "15": DATA / "scaling"}
ARMS = {"weak": .01, "medium": .05, "strong": .20}
STEPS = range(0, 201, 20)
ITEMS = [(p, s) for p in range(48) for s in (42, 2026)]
DRAWS = 10000
RNG = 15017


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def save(folder, name, rows):
    path = folder / (name + ".csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})
    return path.name, hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def samples(n):
    rng = random.Random(RNG)
    return [rng.choices(range(n), k=n) for _ in range(DRAWS)]


def interval(v):
    # An item's observations under both seeds and all arms always move together.
    pairs = [(v[2*i] + v[2*i+1])/2 for i in range(48)]
    estimates = [sum(map(pairs.__getitem__, ids))/48 for ids in samples(48)]
    q = quantiles(estimates, n=40, method="inclusive")
    return fmean(pairs), q[0], q[-1]


def load():
    fixed = {}
    for r in read(KEYS["15"] / "comparison/fixed_15_by_prompt.csv"):
        k = r["arm"], int(r["step"]), int(r["index"]), int(r["seed"])
        assert k not in fixed
        fixed[k] = r
    assert len(fixed) == 3168
    observations, divergence = {}, defaultdict(list)
    for size, root in KEYS.items():
        steps = read(root / "online_steps.csv")
        assert len(steps) == len({(r["arm"], r["step"], r["seed"]) for r in steps}) == 1200
        for r in steps:
            end = 20 * ((int(r["step"])-1)//20+1)
            divergence[size, r["arm"], end].append(float(r["kl"]))
        for r in read(root / "heldout_values.csv"):
            arm, step = r["arm"], int(r["step"])
            p, seed = int(r["index"]), int(r["seed"])
            f = fixed[arm, step, p, seed]
            ok, cut = int(int(r["words"]) <= 40), int(r["truncated"])
            assert int(r["empty"]) == 0 and not (ok and cut)
            assert ok == int(f["pass_" + size])
            u, v = (float(f[x + "15_change_" + size]) for x in "BE")
            state = "pass" if ok else ("cut" if cut else "long")
            key = size, arm, step, p, seed
            assert key not in observations
            observations[key] = dict(ok=ok, cut=cut, long=1-cut-ok, state=state,
                                     b=u, e=v, both=int(u>0 and v>0 and not ok))
    assert len(observations) == 6336
    return observations, divergence


def by_strength():
    """Post-hoc comparison of unweighted vs. weighted BT at fixed preference strength."""
    seeds = (42, 2026, 3407)
    output = []
    for scale, folder in KEYS.items():
        rows = read(folder / "rm_predictions.csv")
        preds = {(r["method"], int(r["row"]), int(r["seed"])):
                 (int(r["pref"]), int(float(r["margin"])*int(r["pref"]) > 0))
                 for r in rows if r["method"] in ("B", "C") and int(r["pref"])}
        assert len(preds) == 2*352*3
        for strength, n in [(1, 159), (2, 111), (3, 82)]:
            ids = sorted(i for (m, i, s), (p, _) in preds.items()
                         if m == "B" and s == seeds[0] and abs(p) == strength)
            assert len(ids) == n
            delta = []
            for i in ids:
                d = []
                for seed in seeds:
                    p, b = preds["B", i, seed]
                    p2, c = preds["C", i, seed]
                    assert p == p2 == preds["B", i, seeds[0]][0]
                    d.append(c-b)
                delta.append(d)
            net = [sum(x) for x in zip(*delta)]
            counts = Counter(y for x in delta for y in x)
            diffs = [sum(d) for d in delta]
            draws = [100*sum(map(diffs.__getitem__, group))/(3*n) for group in samples(n)]
            q = quantiles(draws, n=40, method="inclusive")
            output.append(dict(scale={"05":"0.5B","15":"1.5B"}[scale], strength=strength,
                               pairs=n, corrected=counts[1], lost=counts[-1], gain_pp=100*sum(net)/(3*n),
                               lo_pp=q[0], hi_pp=q[-1], seed42_net=net[0],
                               seed2026_net=net[1], seed3407_net=net[2]))
    return output



def calculate():
    obs, kl = load()

    def col(m, a, t, var):
        return [obs[m, a, t, p, s][var] for p, s in ITEMS]

    common = [all(obs[m, a, 0, p, s]["ok"] for m in KEYS for a in ARMS)
              for p, s in ITEMS]
    assert common[::2] == common[1::2]
    curves, thresholds, transitions, effects, seeds = [], [], [], [], []
    for m, a in product(KEYS, ARMS):
        prefix = dict(scale={"05":"0.5B","15":"1.5B"}[m], beta=ARMS[a])
        hits = []
        for t in STEPS:
            passes = col(m, a, t, "ok")
            hits.append(sum(passes))
            div = kl[m, a, t]
            assert len(div) == (40 if t else 0)
            curves.append(dict(**prefix, step=t, pass_n=sum(passes),
                               common_n=sum(common), common_pass=sum(x*y for x,y in zip(passes, common)),
                               truncated_n=sum(col(m,a,t,"cut")), long_n=sum(col(m,a,t,"long")),
                               kl_prev20=fmean(div) if div else "",
                               B15_change=fmean(col(m,a,t,"b")), E15_change=fmean(col(m,a,t,"e")),
                               fixed_both_up_over=sum(col(m,a,t,"both"))))
        thresholds.append(dict(**prefix,
            first_under_half=next((t for t,h in zip(STEPS,hits) if h<48), ""),
            first_zero=next((t for t,h in zip(STEPS,hits) if h==0), ""),
            mean_post_pct=100*fmean(hits[1:])/96))
        for s in [42,2026]:
            rows=[obs[m,a,200,p,s] for p in range(48)]
            seeds.append(dict(**prefix,seed=s,pass_n=sum(r["ok"] for r in rows),
                              cut_n=sum(r["cut"] for r in rows),long_n=sum(r["long"] for r in rows)))
    for m in KEYS:
        table = Counter(zip(col(m,"weak",200,"state"),col(m,"strong",200,"state")))
        for left,right in product(["pass","long","cut"],repeat=2):
            transitions.append(dict(scale={"05":"0.5B","15":"1.5B"}[m],weak=left,strong=right,
                                    count=table[left,right]))
    for var in ("ok","cut","long","both"):
        for a,z in (("weak","strong"),("medium","strong"),("weak","medium")):
            diffs = {m:[100*(y-x) for x,y in zip(col(m,a,200,var),col(m,z,200,var))] for m in KEYS}
            v = [y-x for x,y in zip(diffs["05"],diffs["15"])]
            diff,lo,hi = interval(v)
            effects.append(dict(metric=var,from_beta=ARMS[a],to_beta=ARMS[z],
                                delta_05_pp=fmean(diffs["05"]),delta_15_pp=fmean(diffs["15"]),
                                interaction_pp=diff,low_pp=lo,high_pp=hi,
                                seed42_pp=fmean(v[::2]),seed2026_pp=fmean(v[1::2])))
    # Post-hoc diagnostic on the same weak-arm 0.5B texts under two evaluators.
    orig = {(int(r["step"]),int(r["index"]),int(r["seed"])):float(r["eval_helpfulness"])
            for r in read(KEYS["05"] / "heldout_values.csv") if r["arm"] == "weak"}
    late = []
    for step in STEPS:
        est = []
        for p,seed in ITEMS:
            e0 = orig[step,p,seed] - orig[120,p,seed]
            e1 = obs["05","weak",step,p,seed]["e"] - obs["05","weak",120,p,seed]["e"]
            est.append((e0,e1,e1-e0))
        for metric, v in zip(("E05","E15","delta_E15_minus_E05"), zip(*est)):
            mu,lo,hi = interval(v)
            late.append(dict(step=step,metric=metric,mean_change=mu,low=lo,high=hi,
                             seed42=fmean(v[::2]),seed2026=fmean(v[1::2])))
    return dict(evaluator_sensitivity=late, trajectories=curves, crossings=thresholds, seed_counts=seeds,
                weak_to_strong=transitions, interactions=effects, strength=by_strength())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=KEYS["15"] / "inference")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sha=dict(save(args.out,name,rows) for name,rows in calculate().items())
    receipt=dict(draws=DRAWS,random_seed=RNG,sha256=sha)
    (args.out / "reproduction.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    print("Verified 6,336 records and 2,400 updates. Resampled 48 prompts in paired clusters.")


if __name__ == "__main__":
    main()
