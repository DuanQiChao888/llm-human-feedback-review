"""Measure the effect of changing reward model and article evidence in fixed SummEval pools.

One independent worker per GPU, round-robin by exchange pair. The two articles of
each pair are matched on source length, without consulting summaries or labels.
Only identifiers, lengths, logits and aggregate runtime metadata leave the workers.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from score import HERE, PROTOCOL, ROOT, fixed_pools, sha

sys.path.insert(0, str(HERE.parent / "neural"))
from run_gpu import MANIFEST, hardware, verify_model, write_json

TASK = "Summarize the following news article."
BASE = ROOT / "results/selection_bias"
NEW = ("deberta", "deberta_swap", "deberta_blank")


def baseline():
    expected = json.loads((BASE / "reproduction.json").read_text("utf8"))["sha256"]
    if sha(BASE / "candidates.csv") != expected["candidates.csv"]:
        raise ValueError("The original fixed pool differs from its receipt")
    with (BASE / "candidates.csv").open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(cache, tokenizer):
    ann = cache / "annotations.jsonl"
    expected = json.loads((HERE / "data-lock.json").read_text("utf8"))["sources"][0]
    if sha(ann) != expected["sha256"] or sha(cache / "stories.json") != PROTOCOL["story_extract_sha256"]:
        raise ValueError("Unrecognized SummEval annotations or source articles")
    pools = fixed_pools(json.loads(line) for line in ann.read_text("utf8").splitlines())
    keys = [(doc, r["model_id"]) for doc, rows in pools.items() for r in rows]
    if keys != [(r["article_id"], r["system_id"]) for r in baseline()] or len(keys) != 800:
        raise ValueError("Fixed pools do not match the released candidates")

    def encode(text):
        return tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    stories = json.loads((cache / "stories.json").read_text("utf8"))
    articles = {doc: encode(stories[doc.rsplit("-", 1)[-1]]) for doc in pools}
    order = sorted(articles, key=lambda doc: (len(articles[doc]), doc))
    task = encode(TASK)
    room = PROTOCOL["max_tokens"] - 3 - len(task)
    for i, doc in enumerate(order):
        other = order[i ^ 1]
        candidates = pools[doc]
        answers = [encode(r["decoded"].strip()) for r in candidates]
        used = min(len(articles[doc]), len(articles[other]), room - max(map(len, answers)))
        if used < 1 or articles[doc][:used] == articles[other][:used]:
            raise ValueError("Article contrast missing or a summary exceeds the context window")
        if len(set(map(tuple, answers))) != len(answers) or not all(answers):
            raise ValueError("Duplicate or missing tokenized summary")
        prefixes = [articles[doc][:used], articles[other][:used], []]
        inputs = [[tokenizer.cls_token_id, *task, *source, tokenizer.sep_token_id,
                   *answer, tokenizer.sep_token_id] for source in prefixes for answer in answers]
        rows = [dict(article_id=doc, system_id=r["model_id"], swap_id=other,
                     source_tokens=len(articles[doc]), source_used=used, summary_tokens=len(answer))
                for r, answer in zip(candidates, answers)]
        yield i // 2, rows, inputs, len(task)


def load_model(path, device):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if cfg.max_position_embeddings != PROTOCOL["max_tokens"] or cfg.num_labels != 1 or cfg.type_vocab_size:
        raise ValueError("Expected a scalar DeBERTa classifier with a 512-token input")
    model = AutoModelForSequenceClassification.from_config(cfg)
    state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # The pinned checkpoint serializes a buffer omitted by current Transformers.
    key = "deberta.embeddings.position_ids"
    if key in state and key not in model.state_dict():
        if not torch.equal(state.pop(key), torch.arange(cfg.max_position_embeddings).view(1, -1)):
            raise ValueError("Unexpected positional index buffer")
    model.load_state_dict(state, strict=True)
    return model.eval().to(device=device, dtype=torch.float32)


def worker(args):
    import torch
    import transformers
    from transformers import AutoTokenizer
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Worker requires one visible GPU")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    if torch.cuda.mem_get_info(device)[0] < 3 * 2**30:
        raise RuntimeError("Insufficient free GPU memory for a shared run")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    model = load_model(args.model_dir, device)
    docs = [item for item in prepare(args.cache, tok) if item[0] % args.workers == args.shard]
    rows = []
    torch.cuda.synchronize(device)
    started = time.monotonic()
    with torch.inference_mode():
        for _, candidates, inputs, task_tokens in docs:
            scores = []
            for offset in range(0, len(inputs), args.batch_size):
                batch = inputs[offset:offset + args.batch_size]
                longest = max(map(len, batch))
                ids = torch.tensor([seq + [tok.pad_token_id] * (longest - len(seq)) for seq in batch],
                                   device=device)
                mask = torch.tensor([[1] * len(seq) + [0] * (longest - len(seq)) for seq in batch],
                                    device=device)
                logits = model(input_ids=ids, attention_mask=mask).logits[:, 0]
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite reward logit")
                scores.extend(logits.tolist())
            for j, row in enumerate(candidates):
                for k, condition in enumerate(NEW):
                    row[condition] = scores[k * len(candidates) + j]
                rows.append(row)
            if len(rows) % 80 == 0:
                print(f"Shard {args.shard}: {len(rows) // 8}/{len(docs)} documents", flush=True)
    torch.cuda.synchronize(device)
    end = time.monotonic()
    stats = dict(shard=args.shard, gpu=torch.cuda.get_device_name(device), documents=len(docs),
                 candidates=len(rows), forward_inputs=len(rows) * len(NEW), seconds=round(end-started, 3),
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1))
    write_json(args.out / f"{args.shard}.json",
               dict(rows=rows, stats=stats, start=started, end=end, task_tokens=task_tokens,
                    torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__))


def score(args):
    verify_model(args.model_dir)
    devices = hardware()
    ids = args.devices
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(devices) or len(ids) > 50:
        raise ValueError("Choose distinct available nvidia-smi indices, up to one GPU per pair")
    with tempfile.TemporaryDirectory() as temp:
        workers = []
        try:
            for shard, index in enumerate(ids):
                command = [sys.executable, str(Path(__file__).resolve()), "--shard", str(shard),
                           "--workers", str(len(ids)), "--model-dir", str(args.model_dir),
                           "--cache", str(args.cache), "--batch-size", str(args.batch_size), "--out", temp]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[index][0], TOKENIZERS_PARALLELISM="false",
                           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                workers.append(subprocess.Popen(command, env=env))
            if any(p.wait() for p in workers):
                raise RuntimeError("A scorer shard failed")
        finally:
            for proc in workers:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        parts = [json.loads((Path(temp) / f"{i}.json").read_text("utf8")) for i in range(len(ids))]
    rows = sorted((row for part in parts for row in part["rows"]),
                  key=lambda r: (r["article_id"], r["system_id"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scores.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    overlap = min(p["end"] for p in parts) - max(p["start"] for p in parts)
    metadata = dict(scorer=MANIFEST["repo"], revision=MANIFEST["revision"],
                    baseline_sha256=sha(BASE / "candidates.csv"), documents=len(rows) // 8,
                    candidates=len(rows), conditions=list(NEW), forward_inputs=len(rows) * len(NEW),
                    task=TASK, task_tokens=parts[0]["task_tokens"], max_tokens=PROTOCOL["max_tokens"],
                    format="[CLS] task source [SEP] complete summary [SEP]",
                    exchange="Adjacent documents sorted by (source tokens, ID). Equal prefix length per target across original and swapped sources, reserving space for all eight complete summaries. Blank retains only the task.",
                    assignment="Round-robin by exchange pair", batch_size=args.batch_size,
                    python=platform.python_version(), torch=parts[0]["torch"], cuda=parts[0]["cuda"],
                    transformers=parts[0]["transformers"], dtype="float32", tf32=False,
                    concurrent_scoring_seconds=round(max(0., overlap), 3) if len(ids) > 1 else 0.,
                    workers=[p["stats"] for p in parts])
    write_json(args.out / "run.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/selection_bias"))
    parser.add_argument("--model-dir", type=Path, default=Path(".cache/deberta"))
    parser.add_argument("--devices", type=int, nargs="+", help="nvidia-smi indices, e.g. 0 1")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--out", type=Path, default=BASE / "scorer_transfer")
    parser.add_argument("--workers", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify numeric results using only NumPy")
    mode.add_argument("--analyze", action="store_true", help="Rebuild summaries from existing scores")
    mode.add_argument("--score-only", action="store_true", help="Run inference without generating summaries")
    args = parser.parse_args()
    if args.shard is not None:
        worker(args)
    else:
        if not (args.analyze or args.verify):
            if not args.devices:
                parser.error("Specify one or more GPU indices with --devices")
            score(args)
        if not args.score_only:
            from transfer_metrics import report
            report(args.out, baseline(), args.verify,
                   dict(baseline_sha256=sha(BASE / "candidates.csv"), task=TASK,
                        scorer=MANIFEST["repo"], revision=MANIFEST["revision"]))
