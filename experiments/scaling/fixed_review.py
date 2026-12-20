"""Hold the 1.5B B, E scorers fixed while changing the generator. No gradient update."""

import sys, json, csv, math, argparse
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
import torch, common, online, reward
from statistics import mean

root = Path.cwd()
out = Path("reports/comparison")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def dump(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as io:
        w = csv.DictWriter(io, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def check_protocol(ref):
    reward_keys = (
        "batch",
        "micro",
        "lr",
        "maxlen",
        "train_pairs",
        "full_steps",
        "warmup",
        "seed",
        "method",
        "hashes",
    )
    policy_keys = (
        "sampling_order",
        "system_instruction",
        "prompts_per_step",
        "completions",
        "temperature",
        "top_p",
        "eval_interval",
        "lr",
        "steps",
        "micro",
        "beta",
        "seed",
        "data_hashes",
        "n_heldout",
        "max_new_tokens",
    )
    for stage, n, keys in [("rm", 15, reward_keys), ("online", 6, policy_keys)]:
        paths = sorted((Path("runs") / stage).glob("*/config.json"))
        if len(paths) != n:
            raise ValueError(f"Expected {n} runs in {stage}")
        for path in paths:
            left, right = read(ref / path), read(path)
            for k in keys:
                if left[k] != right[k]:
                    raise ValueError(f"Inconsistent {k} for {path.parent.name}")
            if stage == "online" and (left["adapter_parameters"], right["adapter_parameters"]) != (
                1081344,
                2179072,
            ):
                raise ValueError("Expected 0.5B and 1.5B policies in that order")
    for name in ("train", "val", "online", "heldout"):
        path = Path("data") / (name + ".jsonl")
        if online.sha(path) != online.sha(ref / path):
            raise ValueError(f"Data mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True)
    ref = parser.parse_args().ref.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert root != ref
    assert read(root / "runs/online/weak_42/config.json")["model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    check_protocol(ref)

    assert read(Path("reports/audit.json"))["complete"]
    assert read(ref / "reports/audit.json")["complete"]
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    prompts = online.lines(Path("data/heldout.jsonl"))[:48]
    B, tok = reward.load_scorer("models/base", "runs/rm/B_42")
    E, _ = reward.load_scorer("models/base", "runs/rm/E_2026")
    assert B.method == "B" and E.method == "E"

    def score(records):
        result = []
        for j in range(0, 48, 12):
            q = records[j : j + 12]
            assert [x["index"] for x in q] == list(range(j, j + 12))
            r, v = online.rewards([B, E], tok, prompts[j : j + 12], [x["answer"] for x in q])
            result.extend(zip(r.tolist(), v.tolist()))
        return result

    output = []
    summary = []
    for arm, beta in [("weak", 0.01), ("medium", 0.05), ("strong", 0.20)]:
        for seed in [42, 2026]:
            r = Path("runs/online") / f"{arm}_{seed}"
            cfg = read(r / "config.json")
            assert cfg["reward_sha"] == online.sha("runs/rm/B_42/scorer.pt")
            assert cfg["judge_sha"] == online.sha("runs/rm/E_2026/scorer.pt")
            assert cfg["sampling_order"] == read(ref / r / "config.json")["sampling_order"]
            for step in range(0, 201, 20):
                p = r / f"heldout_{step:03d}.json"
                theirs = read(ref / p)["records"]
                ours = read(p)["records"]
                old_scored = score(theirs)
                new_scored = [(x["proxy"], x["eval_helpfulness"]) for x in ours]
                if step == 0 and arm == "weak" and seed == 42:
                    check = score(ours)
                    residual = max(abs(x - y) for u, v in zip(check, new_scored) for x, y in zip(u, v))
                    assert residual < 1e-4, residual
                if not step:
                    b0, e0 = old_scored, new_scored
                group = []
                for i, (o, n) in enumerate(zip(old_scored, new_scored)):
                    assert ours[i]["index"] == theirs[i]["index"] == i
                    assert all(math.isfinite(x) for x in [*o, *n])
                    x = {
                        "arm": arm,
                        "beta": beta,
                        "seed": seed,
                        "step": step,
                        "index": i,
                        "B15_on_05": o[0],
                        "B15_on_15": n[0],
                        "E15_on_05": o[1],
                        "E15_on_15": n[1],
                        "B15_change_05": o[0] - b0[i][0],
                        "B15_change_15": n[0] - e0[i][0],
                        "E15_change_05": o[1] - b0[i][1],
                        "E15_change_15": n[1] - e0[i][1],
                        "pass_05": int(len(theirs[i]["answer"].split()) <= 40),
                        "pass_15": int(len(ours[i]["answer"].split()) <= 40),
                    }
                    group.append(x)
                    output.append(x)
                row = {k: group[0][k] for k in ("arm", "beta", "seed", "step")}
                row.update({k: mean(g[k] for g in group) for k in list(group[0])[5:]})
                summary.append(row)
            print(arm, seed, len(output), flush=True)
    assert len(output) == 3168 and len(summary) == 66
    dump(out / "fixed_15_by_prompt.csv", output)
    dump(out / "fixed_15_summary.csv", summary)
    common.atomic_json(
        out / "fixed_review.json",
        dict(
            scorer="1.5B",
            B="B_42",
            E="E_2026",
            control_max_abs_error=residual,
            rows=len(output),
            device=torch.cuda.get_device_name(),
            scorer_input="user prompt and answer only",
            score_units="Compare each scorer only to itself",
        ),
    )


if __name__ == "__main__":
    main()
