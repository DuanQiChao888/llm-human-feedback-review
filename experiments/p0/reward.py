"""Five reward-model fits on HelpSteer2. Positive margins favor response B."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

import common

METHODS = {
    "A": "helpfulness",
    "B": "BT",
    "C": "strength_weighted_BT",
    "D": "Davidson",
    "E": "multi_attribute",
}
ATTRS = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


class Scorer(nn.Module):
    def __init__(self, backbone, method):
        super().__init__()
        self.backbone = backbone
        self.method = method
        self.head = nn.Linear(
            backbone.config.hidden_size,
            5 if method == "E" else 1,
            bias=method in "AE",
            device=next(backbone.parameters()).device,
            dtype=torch.float32,
        )
        nn.init.normal_(self.head.weight, std=0.001)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)
        if method == "D":
            self.log_tie = nn.Parameter(torch.zeros((), device=self.head.weight.device))

    def features(self, ids, mask):
        # Use last non-pad token under either left or right padding.
        states = self.backbone(
            input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True
        ).last_hidden_state
        last = (mask.long() * torch.arange(mask.size(1), device=ids.device)).amax(1)
        x = states[torch.arange(len(ids), device=ids.device), last]
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return self.head(F.layer_norm(x.float(), (x.shape[-1],)))

    def forward(self, ids, mask):
        v = self.features(ids, mask)[:, 0]
        return v + 2.0 if self.method in "AE" else v


def load_scorer(model_path, checkpoint):
    """Reconstruct a frozen reward model. Input format must match common.pack."""
    p = Path(checkpoint)
    obj = torch.load(p / "scorer.pt" if p.is_dir() else p, map_location="cpu", weights_only=True)
    backbone, tok = common.load_backbone(str(model_path), trainable=True)
    net = Scorer(backbone, obj["method"])
    names = {k for k, v in net.named_parameters() if v.requires_grad}
    if set(obj["weights"]) != names:
        raise ValueError("Adapter and checkpoint keys differ")
    net.load_state_dict(obj["weights"], strict=False)
    net.eval().requires_grad_(False)
    return net, tok


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    os.replace(tmp, path)


def read_data(path, tok, limit, method, train):
    records = []
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            p = int(r["pref"])
            if train and p == 0 and method in "BC":
                continue
            assert -3 <= p <= 3 and len(r["sa"]) == len(r["sb"]) == 5
            a, b = [common.pack(tok, r["prompt"], r[k], limit) for k in ("a", "b")]
            assert 0 < len(a) <= limit and 0 < len(b) <= limit
            records.append((i, a, b, p, r["sa"], r["sb"]))
    return records


def collate(samples, pad, device):
    seqs = [s for row in samples for s in row[1:3]]
    n = max(map(len, seqs))
    sizes = torch.tensor(list(map(len, seqs)), device=device)
    ids = torch.tensor([list(x) + [pad] * (n - len(x)) for x in seqs], dtype=torch.long, device=device)
    mask = (torch.arange(n, device=device)[None, :] < sizes[:, None]).long()
    return ids, mask


def loss_sum(net, method, samples, ids, mask, weight_scale):
    pred = net.features(ids, mask)
    if method in "AE":
        targets = torch.tensor(
            [t for row in samples for t in row[4:6]], device=ids.device, dtype=torch.float32
        )
        # Raw labels are 0..4. Both regression heads use the same midpoint shift.
        mse = (pred - (targets[:, : pred.shape[1]] - 2.0)).square()
        return mse.mean(1).sum() * 0.5
    delta = pred[1::2, 0] - pred[::2, 0]
    labels = torch.tensor([r[3] for r in samples], device=ids.device)
    if method == "D":
        # Davidson probabilities proportional to exp(r_a), nu*exp((r_a+r_b)/2), exp(r_b).
        logits = torch.stack([-delta / 2, net.log_tie.expand_as(delta), delta / 2], -1)
        return F.cross_entropy(logits, labels.sign() + 1, reduction="sum")
    losses = F.softplus(-labels.sign() * delta)
    if method == "C":
        losses = losses * labels.abs() / weight_scale
    return losses.sum()


def subset_stats(rows):
    ordered = [r for r in rows if r["pref"]]
    correct = sum(r["margin"] * r["pref"] > 0 for r in ordered)
    ties = sum(r["margin"] == 0 for r in ordered)
    return {
        "n": len(rows),
        "non_tied": len(ordered),
        "correct": correct,
        "prediction_ties_on_ordered": ties,
        "accuracy": (correct + 0.5 * ties) / len(ordered) if ordered else None,
        "mean_abs_margin": sum(abs(r["margin"]) for r in rows) / len(rows) if rows else None,
    }


@torch.inference_mode()
def evaluate(net, val, a, pad, device):
    net.eval()
    results = []
    for k in range(0, len(val), a.micro):
        samples = val[k : k + a.micro]
        ids, mask = collate(samples, pad, device)
        scores = net(ids, mask).reshape(-1, 2)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite validation reward")
        for row, (x, y) in zip(samples, scores.tolist()):
            item = dict(
                row=row[0],
                pref=row[3],
                score_a=x,
                score_b=y,
                margin=y - x,
                sa=row[4],
                sb=row[5],
                identical_tokens=row[1] == row[2],
            )
            if a.method == "D":
                logits = [(x - y) / 2, float(net.log_tie), (y - x) / 2]
                item["decision"] = logits.index(max(logits)) - 1
            results.append(item)
    with (a.out / "validation.jsonl").open("w", encoding="utf8") as f:
        for item in results:
            f.write(json.dumps(item, allow_nan=False) + "\n")
    stats = subset_stats(results)
    stats["by_strength"] = {
        str(i): subset_stats([r for r in results if abs(r["pref"]) == i]) for i in range(4)
    }
    stats["identical_tokens"] = sum(r["identical_tokens"] for r in results)
    scores = torch.tensor([[r["score_a"], r["score_b"]] for r in results])
    stats.update(score_mean=float(scores.mean()), score_std=float(scores.std(unbiased=False)))
    if a.method == "D":
        stats["log_tie"] = float(net.log_tie)
        stats["three_class_accuracy"] = sum(
            r["decision"] == ((r["pref"] > 0) - (r["pref"] < 0)) for r in results
        ) / len(results)
    return stats


def train(a):
    start = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "metrics.json").exists():
        raise FileExistsError(f"{a.out} already has a completed run")
    rng = random.Random(a.seed)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    status = {"method": a.method, "seed": a.seed, "state": "loading", "step": 0}
    atomic(a.out / "status.json", status)
    print(f"Loading {a.model} for {METHODS[a.method]} seed {a.seed}", flush=True)
    backbone, tok = common.load_backbone(str(a.model), trainable=True)
    net = Scorer(backbone, a.method)
    device = net.head.weight.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad is not None
    train_params = [p for p in net.parameters() if p.requires_grad]
    nparams = sum(p.numel() for p in train_params)
    if not any(p.requires_grad for p in backbone.parameters()) or nparams > 30_000_000:
        raise ValueError(f"Expected trainable LoRA only, got {nparams} trainables incl. head")
    ds = read_data(a.data / "train.jsonl", tok, a.maxlen, a.method, True)
    val = read_data(a.data / "val.jsonl", tok, a.maxlen, a.method, False)
    weight_scale = sum(abs(row[3]) for row in ds) / len(ds)
    if a.method == "D":
        ties = sum(row[3] == 0 for row in ds)
        with torch.no_grad():
            net.log_tie.fill_(math.log((2 * ties + 1) / (len(ds) - ties + 1)))
    if a.steps:
        val = val[:64]
    # Shuffle then length-sort locally, shuffle microbatches before accumulation.
    rng.shuffle(ds)
    micros = []
    for j in range(0, len(ds), a.batch * 16):
        block = sorted(ds[j : j + a.batch * 16], key=lambda r: max(len(r[1]), len(r[2])))
        micros.extend(block[i : i + a.micro] for i in range(0, len(block), a.micro))
    partial = micros.pop() if len(micros[-1]) < a.micro else None
    rng.shuffle(micros)
    if partial is not None:
        micros.append(partial)
    accum = a.batch // a.micro
    total_steps = math.ceil(len(micros) / accum)
    nsteps = min(a.steps, total_steps) if a.steps else total_steps
    warmup = max(1, math.ceil(0.05 * total_steps))
    opt = torch.optim.AdamW(train_params, lr=a.lr, weight_decay=0.01)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    cfg.update(
        trainable_parameters=nparams,
        train_pairs=len(ds),
        val_pairs=len(val),
        full_steps=total_steps,
        name=METHODS[a.method],
        attributes=ATTRS,
        identical_train_tokens=sum(r[1] == r[2] for r in ds),
        abs_strength_mean=weight_scale,
        warmup=warmup,
        version=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        hashes={
            p: hashlib.sha256((a.data / p).read_bytes()).hexdigest()
            for p in ("train.jsonl", "val.jsonl")
        },
    )
    atomic(a.out / "config.json", cfg)
    print(f"{len(ds)} pairs, {nsteps}/{total_steps} steps, {nparams} trainables", flush=True)
    net.train()
    seen = 0
    tokens = 0
    loss_total = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with (a.out / "progress.jsonl").open("w", encoding="utf8") as f:
        for step in range(1, nsteps + 1):
            begin = time.perf_counter()
            group = micros[(step - 1) * accum : step * accum]
            count = sum(map(len, group))
            lr = a.lr * min(
                step / warmup, max(0.1, (total_steps - step + 1) / max(1, total_steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device)
            for batch in group:
                ids, mask = collate(batch, pad, device)
                tokens += ids.numel()
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    loss = loss_sum(net, a.method, batch, ids, mask, weight_scale) / count
                step_loss += loss.detach().float()
                loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(train_params, 1.0, error_if_nonfinite=True)
            loss_value = step_loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Nonfinite train loss")
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            loss_total += loss_value * count
            seen += count
            status.update(
                state="training",
                step=step,
                total_steps=nsteps,
                full_steps=total_steps,
                elapsed_s=time.perf_counter() - start,
                training_s=elapsed,
                eta_train_s=(nsteps - step) * elapsed / step,
                full_epoch_est_s=elapsed * total_steps / step,
                step_s=time.perf_counter() - begin,
                pairs_seen=seen,
                pairs_s=seen / elapsed,
                loss=loss_value,
                mean_train_loss=loss_total / seen,
                lr=lr,
                grad_norm=float(gnorm),
                padded_tokens=tokens,
                peak_allocated_mib=(
                    torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
                ),
            )
            f.write(json.dumps(status, allow_nan=False) + "\n")
            f.flush()
            atomic(a.out / "status.json", status)
            if step == 1 or step % 10 == 0 or step == nsteps:
                print(
                    f"step {step}/{nsteps} loss={loss_value:.4f} {seen/elapsed:.2f} pairs/s "
                    f"peak={status['peak_allocated_mib']:.1f}MiB",
                    flush=True,
                )
    weights = {k: p.detach().cpu() for k, p in net.named_parameters() if p.requires_grad}
    if not all(torch.isfinite(x).all() for x in weights.values()):
        raise FloatingPointError("Nonfinite final parameter")
    torch.save({"method": a.method, "maxlen": a.maxlen, "weights": weights}, a.out / "scorer.pt.tmp")
    os.replace(a.out / "scorer.pt.tmp", a.out / "scorer.pt")
    status.update(state="evaluating")
    atomic(a.out / "status.json", status)
    t1 = time.perf_counter()
    stats = evaluate(net, val, a, pad, device)
    status.update(
        stats,
        state="done",
        pilot=bool(a.steps),
        validation_s=time.perf_counter() - t1,
        elapsed_s=time.perf_counter() - start,
    )
    atomic(a.out / "status.json", status)
    atomic(a.out / "metrics.json", status)
    print(json.dumps(status), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/base"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--maxlen", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    if not (a.steps >= 0 and a.batch >= a.micro > 0 and a.batch % a.micro == 0):
        p.error("Need a nonnegative step count and microbatch dividing batch")
    train(a)


if __name__ == "__main__":
    main()
