"""Score both original dialogue strings with the pinned scalar GPT-2 reward checkpoint."""

import argparse
import json
import time
from pathlib import Path
from common import (
    DEFAULT_INPUT,
    OUTPUT,
    csv_file,
    records,
    test_rows,
    verify,
)


def main():
    import torch
    import transformers
    from transformers import GPT2Model, GPT2Config, GPT2Tokenizer
    from safetensors.torch import load_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--response-only",
        action="store_true",
        help="Sensitivity: score the assistant suffix without the dialogue history",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    verify(args.cache, "model-lock.json")
    verify(args.cache, "data-lock.json")
    tests, _ = test_rows(args.cache)
    raws = {
        task: dict(records(args.cache / (task + ".jsonl.gz")))
        for task in ["helpful", "harmless"]
    }
    samples = []
    counts = []
    for (task, line), a, b, hist, h in tests:
        item = raws[task][line]
        samples.extend(
            [a, b] if args.response_only else [item["chosen"], item["rejected"]]
        )
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise ValueError("Make one free GPU visible using CUDA_VISIBLE_DEVICES")
    dev = torch.device("cuda:0")
    local = args.cache / "gpt2"
    tok = GPT2Tokenizer(
        vocab_file=str(local / "vocab.json"),
        merges_file=str(local / "merges.txt"),
        add_prefix_space=False,
    )
    tok.padding_side = "right"
    tok.truncation_side = "right"
    tok.pad_token = tok.eos_token
    # Reconstruct the author's GPT2Model + scalar linear head using the pinned
    # public configuration. Strict loading checks the parameter names and shapes.
    config = json.loads((local / "config.json").read_text("utf8"))["backbone_config"]
    model = torch.nn.Module()
    model.backbone = GPT2Model(GPT2Config(**config))
    model.reward_head = torch.nn.Linear(config["n_embd"], 1)
    weights = load_file(str(local / "model.safetensors"))
    model.load_state_dict(weights, strict=True)
    del weights
    model.eval().to(dev)
    scores = []
    same = []
    previous_ids = None
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(samples), args.batch_size):
            ids = tok(
                samples[i : i + args.batch_size],
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
            counts.extend(map(len, ids))
            ids = [v[:512] for v in ids]
            for offset, token_ids in enumerate(ids):
                if (i + offset) % 2 == 0:
                    previous_ids = token_ids
                else:
                    same.append(token_ids == previous_ids)
            batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            mask = batch.attention_mask.to(dev)
            hidden = model.backbone(
                input_ids=batch.input_ids.to(dev), attention_mask=mask, use_cache=False
            ).last_hidden_state
            final_state = hidden[torch.arange(len(ids), device=dev), mask.sum(1) - 1]
            values = model.reward_head(final_state).squeeze(-1)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite scores")
            scores.extend(map(float, values.cpu()))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, ((task, line), a, b, hist, h) in enumerate(tests):
        x, y = scores[2 * n : 2 * n + 2]
        rows.append(
            dict(
                subset=task,
                source_line=line,
                prompt_hash=h,
                chosen_score=x,
                rejected_score=y,
                margin=x - y,
                chosen_tokens=counts[2 * n],
                rejected_tokens=counts[2 * n + 1],
                encoded_tie=int(same[n]),
            )
        )
    stem = "gpt2_answer_only" if args.response_only else "gpt2"
    csv_file(args.output / (stem + "_scores.csv"), rows)
    info = dict(
        gpu=torch.cuda.get_device_name(dev),
        torch=torch.__version__,
        transformers=transformers.__version__,
        forward_and_encoding_seconds=round(time.monotonic() - start, 3),
        max_tokens=512,
        answers=len(scores),
        clipped_pairs=sum(
            max(r["chosen_tokens"], r["rejected_tokens"]) > 512 for r in rows
        ),
        indistinguishable_pairs=sum(same),
        batch_answers=args.batch_size,
    )
    (args.output / (stem + "_run.json")).write_text(
        json.dumps(info, indent=2) + "\n", "utf8"
    )
    print(info)


if __name__ == "__main__":
    main()
