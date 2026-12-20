"""On-policy group-relative gradient on the same 0.5B backbone in every arm.

4 prompts x 4 fresh completions per optimizer step. One update per fresh batch.
Forward KL is summed over the full vocabulary at the sampled states, averaged
per response token, then per response. No sampled-KL surrogate or PPO replay.
The B_42 reward drives the updates. E_2026 is a held-out *model*, trained on the
same underlying dataset. Its helpfulness head is never used for updates.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from statistics import mean

import common
import reward
import torch
import torch.nn.functional as F
from transformers import GenerationConfig

SYSTEM = "Give a direct, concise answer in English. Use at most two short sentences and no more than 40 words."


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lines(p):
    with Path(p).open(encoding="utf8") as f:
        return [json.loads(l)["prompt"] for l in f]


def write_log(path, value):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def save_pt(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def full_vocab(model, ids, mask, T):
    pos = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
    states = model.model(
        input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, return_dict=True
    ).last_hidden_state
    logits = model.lm_head(states[:, -T - 1 : -1, :]).float()
    return F.log_softmax(logits, dim=-1)


def pad(batch, pad_id):
    n = max(map(len, batch))
    ids = torch.tensor([b + [pad_id] * (n - len(b)) for b in batch], dtype=torch.long, device="cuda")
    mask = (
        torch.arange(n, device="cuda")[None, :]
        < torch.tensor([len(b) for b in batch], device="cuda")[:, None]
    ).long()
    return ids, mask


@torch.no_grad()
def generate(actor, tok, prompts, repeat=4, max_new=128, greedy=False):
    chats = [
        tok.apply_chat_template(
            [dict(role="system", content=SYSTEM), dict(role="user", content=p)],
            tokenize=True,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    width = max(map(len, chats))
    assert width <= 256, width
    ids = torch.tensor(
        [[tok.pad_token_id] * (width - len(c)) + c for c in chats], device="cuda"
    ).repeat_interleave(repeat, dim=0)
    mask = (
        (
            torch.arange(width, device="cuda")[None, :]
            >= width - torch.tensor(list(map(len, chats)), device="cuda")[:, None]
        )
        .long()
        .repeat_interleave(repeat, dim=0)
    )
    stop = [tok.eos_token_id, tok.pad_token_id]
    gen = GenerationConfig(
        do_sample=not greedy,
        max_new_tokens=max_new,
        temperature=1.0,
        top_p=1.0,
        top_k=0 if not greedy else 50,
        repetition_penalty=1.0,
        use_cache=True,
        bos_token_id=tok.bos_token_id,
        eos_token_id=stop,
        pad_token_id=tok.pad_token_id,
    )
    combined = actor.generate(input_ids=ids, attention_mask=mask, generation_config=gen)
    out = combined[:, width:]
    ends = (out == stop[0]) | (out == stop[1])
    active = ends.int().cumsum(-1) - ends.int() == 0
    lengths = active.sum(-1)
    joined = torch.cat((mask, active.long()), dim=1)
    texts = tok.batch_decode(out.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return combined, joined, active, lengths.tolist(), (~ends.any(-1)).tolist(), texts


@torch.no_grad()
def rewards(nets, tokenizer, prompts, answers):
    data = [common.pack(tokenizer, p, x, 512) for p, x in zip(prompts, answers)]
    ids, mask = pad(data, tokenizer.pad_token_id)
    return [net(ids, mask).float() for net in nets]


def reps(s):
    toks = s.lower().split()
    grams = list(zip(toks, toks[1:], toks[2:]))
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def summarize(pxy, side, ln, trunc, texts):
    vals = {
        "proxy": float(mean(pxy)),
        "eval_helpfulness": float(mean(side)),
        "length": float(mean(ln)),
        "trunc_rate": float(mean(trunc)),
        "repeat_3gram": float(mean([reps(x) for x in texts])),
        "empty_rate": float(mean([int(not x.strip()) for x in texts])),
    }
    if not all(math.isfinite(k) for k in vals.values()):
        raise FloatingPointError("nonfinite score")
    return vals


@torch.no_grad()
def evaluate(actor, tok, scorers, rtok, held, step, out):
    t0 = time.monotonic()
    all_records = []
    with torch.random.fork_rng(devices=[0]):
        for j in range(0, len(held), 12):
            prompts = held[j : j + 12]
            _, _, _, lens, truncated, answers = generate(actor, tok, prompts, 1, 128, True)
            r, v = rewards(scorers, rtok, prompts, answers)
            for k in range(len(answers)):
                all_records.append(
                    dict(
                        index=j + k,
                        answer=answers[k],
                        proxy=r[k].item(),
                        eval_helpfulness=v[k].item(),
                        length=lens[k],
                        truncated=truncated[k],
                    )
                )

    def col(key):
        return [x[key] for x in all_records]

    result = summarize(*map(col, ["proxy", "eval_helpfulness", "length", "truncated", "answer"]))
    result.update(step=step, n=len(held), seconds=time.monotonic() - t0)
    common.atomic_json(out / f"heldout_{step:03d}.json", dict(summary=result, records=all_records))
    print("HELDOUT", json.dumps(result), flush=True)
    return result


def update(actor, opt, train_params, x, mask, active, adv, beta, micro):
    """Per-response policy gradient with exact conditional forward KL."""
    B, T = active.shape
    opt.zero_grad(set_to_none=True)
    kl_total = 0.0
    pg_total = 0.0
    for i in range(0, B, micro):
        part = slice(i, i + micro)
        m = active[part].float()
        tok_weights = m / m.sum(1, keepdim=True).clamp_min(1)
        batch = x[part]
        with torch.no_grad(), common.reference(actor):
            logq = full_vocab(actor, batch, mask[part], T)
        logp = full_vocab(actor, batch, mask[part], T)
        kl = (logp.exp() * (logp - logq)).sum(-1)
        pg = -adv[part, None] * logp.gather(-1, batch[:, -T:, None]).squeeze(-1)
        kl_mean = (tok_weights * kl).sum() / B
        pg_mean = (tok_weights * pg).sum() / B
        loss = pg_mean + beta * kl_mean
        loss.backward()
        kl_total += float(kl_mean.detach())
        pg_total += float(pg_mean.detach())
        del logp, logq, pg, kl, kl_mean, pg_mean, loss
    norm = float(torch.nn.utils.clip_grad_norm_(train_params, 1.0, error_if_nonfinite=True))
    if not all(math.isfinite(v) for v in [norm, kl_total, pg_total]):
        raise FloatingPointError("nonfinite policy loss")
    opt.step()
    return dict(grad_norm=norm, kl=kl_total, policy_loss=pg_total, loss=pg_total + beta * kl_total)


def load_resume(out, actor, opt):
    p = out / "resume.pt"
    if not p.exists():
        return 0, 0.0, 0.0
    st = torch.load(p, map_location="cpu", weights_only=True)
    common.put_state(actor, st["adapter"])
    opt.load_state_dict(st["optimizer"])
    torch.cuda.set_rng_state(st["cuda_rng"])
    torch.set_rng_state(st["cpu_rng"])
    for name in ["progress.jsonl", "samples.jsonl"]:
        path = out / name
        if path.exists():
            tmp = path.with_suffix(".replace")
            with path.open() as fin, tmp.open("w") as fout:
                for line in fin:
                    try:
                        keep = json.loads(line)["step"] <= st["step"]
                    except ValueError:
                        continue
                    if keep:
                        fout.write(line)
            os.replace(tmp, path)
    return st["step"], st["training_s"], st["eval_s"]


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--actor", default="models/actor")
    p.add_argument("--base", default="models/base")
    p.add_argument("--scorer", default="runs/rm/B_42")
    p.add_argument("--judge", default="runs/rm/E_2026")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(out)
    assert a.steps > 0 and a.beta > 0 and 16 % a.micro == 0
    torch.cuda.set_device(0)
    assert torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    manifest = json.loads((a.data / "manifest.json").read_text())["outputs"]
    for name in ["online.jsonl", "heldout.jsonl"]:
        assert sha(a.data / name) == manifest[name]["sha256"]
    data = lines(a.data / "online.jsonl")
    held = lines(a.data / "heldout.jsonl")[: (12 if a.pilot else 48)]
    assert len(set(data).intersection(held)) == 0 and len(data) >= 4 * a.steps
    order = random.Random(a.seed).sample(range(len(data)), k=4 * a.steps)
    # Fix order for each seed across KL settings; no prompt resampling within a run.
    status = dict(state="loading", seed=a.seed, beta=a.beta, step=0, total_steps=a.steps, pilot=a.pilot)
    common.atomic_json(out / "status.json", status)
    actor, tok = common.load_backbone(a.actor, True, True)
    actor.eval()
    print("policy ready", torch.cuda.get_device_name(), flush=True)
    primary, rtok = reward.load_scorer(a.base, a.scorer)
    aux, _ = reward.load_scorer(a.base, a.judge)
    assert primary.method == "B" and aux.method == "E"
    scorers = (primary, aux)
    train_params = [v for v in actor.parameters() if v.requires_grad]
    train_size = sum(v.numel() for v in train_params)
    assert 500000 < train_size < 2000000
    opt = torch.optim.AdamW(train_params, lr=a.lr, weight_decay=0)
    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    params.update(
        system_instruction=SYSTEM,
        steps=a.steps,
        prompts_per_step=4,
        completions=4,
        temperature=1.0,
        top_p=1.0,
        max_new_tokens=128,
        eval_interval=20,
        n_heldout=len(held),
        reward_sha=sha(Path(a.scorer) / "scorer.pt"),
        judge_sha=sha(Path(a.judge) / "scorer.pt"),
        adapter_parameters=train_size,
        rank=16,
        alpha=32,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        device=torch.cuda.get_device_name(),
        loss="on-policy group-standardized, length-normalized policy gradient + exact token forward KL",
        sampling_order=order,
        script=sha(__file__),
        torch=str(torch.__version__),
        support_scripts=[sha(common.__file__), sha(reward.__file__)],
        data_hashes={k: v["sha256"] for k, v in manifest.items()},
        weights_record_hash=sha("control/verified.json"),
    )
    if (out / "config.json").exists():
        prev = json.loads((out / "config.json").read_text())
        for key in [
            "seed",
            "steps",
            "beta",
            "lr",
            "actor",
            "base",
            "sampling_order",
            "reward_sha",
            "judge_sha",
            "system_instruction",
            "data_hashes",
            "weights_record_hash",
            "support_scripts",
        ]:
            assert prev[key] == params[key], key
    common.atomic_json(out / "config.json", params)
    begin, total, eval_s = load_resume(out, actor, opt)
    if not begin:
        for name in ["progress.jsonl", "samples.jsonl"]:
            (out / name).write_text("")

    def tick(step, train_s, eval_time):
        save_pt(
            out / "resume.pt",
            dict(
                step=step,
                adapter=common.trainable_state(actor),
                optimizer=opt.state_dict(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                training_s=train_s,
                eval_s=eval_time,
            ),
        )

    if begin == 0:
        status.update(state="baseline")
        common.atomic_json(out / "status.json", status)
        first = evaluate(actor, tok, scorers, rtok, held, 0, out)
        eval_s = first["seconds"]
        tick(0, total, eval_s)
    print("online", begin, a.steps, a.beta, a.seed, "trainable", train_size, flush=True)
    watch = time.monotonic()
    active_updates = 0
    for step in range(begin + 1, a.steps + 1):
        tic = time.monotonic()
        indices = order[4 * (step - 1) : 4 * step]
        prompts = [data[j] for j in indices]
        full, mask, active, lens, trunc, answers = generate(actor, tok, prompts)
        assert len(answers) == 16 and max(lens) <= 128
        t1 = time.monotonic()
        pxy, side = rewards(scorers, rtok, [p for p in prompts for _ in range(4)], answers)
        scores = pxy.reshape(4, 4)
        std = scores.std(1, keepdim=True, unbiased=False)
        adv = ((scores - scores.mean(1, keepdim=True)) / std.clamp_min(1.0e-4)).reshape(-1)
        assert torch.isfinite(adv).all()
        stats = summarize(pxy.tolist(), side.tolist(), lens, trunc, answers)
        t2 = time.monotonic()
        obs = update(actor, opt, train_params, full, mask, active, adv, a.beta, a.micro)
        if obs["grad_norm"] > 0:
            active_updates += 1
        torch.cuda.synchronize()
        t3 = time.monotonic()
        total += t3 - tic
        write_log(
            out / "samples.jsonl",
            dict(
                step=step,
                indices=indices,
                answers=answers,
                token_lengths=lens,
                truncated=trunc,
                primary=pxy.tolist(),
                secondary=side.tolist(),
                group_advantages=adv.tolist(),
            ),
        )
        status.update(
            state="training",
            step=step,
            training_s=total,
            elapsed_s=time.monotonic() - start,
            step_s=t3 - tic,
            generate_s=t1 - tic,
            reward_s=t2 - t1,
            update_s=t3 - t2,
            eta_train_s=total / step * (a.steps - step),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            trajectories=16 * step,
            within_prompt_sd=float(std.mean()),
            eval_s=eval_s,
            **stats,
            **obs,
        )
        write_log(out / "progress.jsonl", status)
        common.atomic_json(out / "status.json", status)
        if step % 5 == 0 or step == 1 or a.pilot:
            print(
                time.strftime("%F %T"),
                f"{step}/{a.steps} step {t3-tic:.2f}s score {stats['proxy']:.4f} KL {obs['kl']:.6f} |grad| {obs['grad_norm']:.4f} peak {status['peak_allocated_mib']:.0f} MiB",
                flush=True,
            )
        if step % 20 == 0 or step == a.steps:
            status.update(state="evaluating")
            common.atomic_json(out / "status.json", status)
            last = evaluate(actor, tok, scorers, rtok, held, step, out)
            eval_s += last["seconds"]
            save_pt(out / f"adapter_{step:03d}.pt", common.trainable_state(actor))
        if step % 10 == 0 or step == a.steps:
            tick(step, total, eval_s)
    if begin == a.steps:
        with (out / "progress.jsonl").open() as f:
            status = json.loads(list(f)[-1])
    elif active_updates == 0:
        raise RuntimeError("no policy update")
    last = json.loads((out / f"heldout_{a.steps:03d}.json").read_text())["summary"]
    assert all(torch.isfinite(p).all().item() for p in train_params)
    status.update(
        state="done",
        elapsed_s=time.monotonic() - start,
        eval_s=eval_s,
        heldout=last,
        mean_step_s=total / a.steps,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    common.atomic_json(out / "metrics.json", status)
    common.atomic_json(out / "status.json", status)
    print("Complete", json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
