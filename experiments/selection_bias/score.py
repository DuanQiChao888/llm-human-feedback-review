"""Freeze eight distinct summaries per story, then run the HH-trained scalar model."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "comparison"))
from common import verify, sha

PROTOCOL = json.loads((HERE / "protocol.json").read_text("utf8"))
DIMS = PROTOCOL["expert_dimensions"]

def fixed_pools(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    pools = {}
    for doc_id, group in sorted(groups.items()):
        if len(group) != 16 or len({r["model_id"] for r in group}) != 16:
            raise ValueError("Expected one candidate from each of 16 systems")
        # The ordering and deduplication use no human or reward-model scores.
        def key(r):
            seed = PROTOCOL["pool_seed"] + "/" + doc_id + "/" + r["model_id"]
            return hashlib.sha256(seed.encode()).hexdigest()
        seen, chosen = set(), []
        for r in sorted(group, key=key):
            normalized = " ".join(unicodedata.normalize("NFKC", r["decoded"]).casefold().split())
            if normalized and normalized not in seen:
                seen.add(normalized)
                chosen.append(r)
            if len(chosen) == PROTOCOL["pool_size"]:
                break
        if len(chosen) != 8:
            raise ValueError("Less than eight distinct candidates")
        pools[doc_id] = chosen
    return pools

def main(args):
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import GPT2Model, GPT2Config, GPT2Tokenizer
    ann = args.cache / "annotations.jsonl"
    expected = json.loads((HERE / "data-lock.json").read_text())["sources"][0]
    if sha(ann) != expected["sha256"] or sha(args.cache/"stories.json") != PROTOCOL["story_extract_sha256"]:
        raise ValueError("Article or annotation input differs from pinned version")
    verify(args.model_cache, "model-lock.json")
    local = args.model_cache / "gpt2"
    stories = json.loads((args.cache / "stories.json").read_text("utf8"))
    rows = [json.loads(line) for line in ann.read_text("utf8").splitlines()]
    pools = fixed_pools(rows)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    tok = GPT2Tokenizer(vocab_file=str(local/"vocab.json"), merges_file=str(local/"merges.txt"))
    tok.pad_token = tok.eos_token
    config = json.loads((local/"config.json").read_text())["backbone_config"]
    model = torch.nn.Module()
    model.backbone = GPT2Model(GPT2Config(**config))
    model.reward_head = torch.nn.Linear(config["n_embd"], 1)
    model.load_state_dict(load_file(str(local / "model.safetensors")), strict=True)
    model.eval().to(device)
    def encode(text):
        return tok.encode(text, add_special_tokens=False, verbose=False)
    prefix = encode(PROTOCOL["input_header"])
    marker = encode(PROTOCOL["assistant_header"])
    capacity = PROTOCOL["max_tokens"] - len(prefix) - len(marker)
    scores, duplicate_inputs = [], 0
    started = time.monotonic()
    with torch.inference_mode():
        for document_number, (doc_id, candidates) in enumerate(pools.items(), 1):
            article = encode(stories[doc_id.rsplit("-", 1)[-1]])
            summaries = [encode(" " + r["decoded"].strip()) for r in candidates]
            reserved = min(max(map(len,summaries)), capacity - PROTOCOL["minimum_article_budget"])
            article_used = article[:capacity-reserved]
            inputs = [prefix + article_used + marker + s[:reserved] for s in summaries]
            duplicate_inputs += len(inputs) - len({tuple(z) for z in inputs})
            batch = tok.pad({"input_ids":inputs}, padding=True, return_tensors="pt")
            mask = batch.attention_mask.to(device)
            states = model.backbone(input_ids=batch.input_ids.to(device), attention_mask=mask, use_cache=False).last_hidden_state
            values = model.reward_head(states[torch.arange(len(inputs),device=device),mask.sum(1)-1]).flatten()
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite proxy score")
            for r, s, value in zip(candidates, summaries, values.tolist()):
                labels = r["expert_annotations"]
                if len(labels) != 3 or any(set(l)!=set(DIMS) or any(x not in (1,2,3,4,5) for x in l.values()) for l in labels):
                    raise ValueError("Incomplete expert assessment")
                expert = {dim:sum(l[dim] for l in labels)/len(labels) for dim in DIMS}
                crowd = r["turker_annotations"]
                if len(crowd) != 5 or any(set(l)!=set(DIMS) or any(x not in (1,2,3,4,5) for x in l.values()) for l in crowd):
                    raise ValueError("Incomplete crowd assessment")
                scores.append(dict(article_id=doc_id, system_id=r["model_id"], reward=value, **expert,
                                   expert_mean=sum(expert.values())/len(DIMS), crowd_mean=sum(sum(l.values()) for l in crowd)/(len(DIMS)*len(crowd)), article_tokens=len(article),
                                   article_tokens_used=len(article_used), summary_tokens=len(s),
                                   summary_tokens_used=min(reserved, len(s)), raters=len(labels)))
            if document_number % 10 == 0:
                print(f"Scored {document_number}/{len(pools)} fixed candidate pools", flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"candidates.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    info=dict(dataset_items=len(rows), documents=len(pools), fixed_candidates=len(scores),
              excluded_source_suffix_documents=sum(r["article_tokens"]>r["article_tokens_used"] for r in scores[::8]),
              clipped_candidate_summaries=sum(r["summary_tokens"]>r["summary_tokens_used"] for r in scores),
              duplicate_model_inputs_within_pool=duplicate_inputs, nonunique_reward_values=sum(
                  len(c)-len(set(r["reward"] for r in c)) for c in [scores[i:i+8] for i in range(0,len(scores),8)]),
              article_prefix_tokens_min=min(r["article_tokens_used"] for r in scores),
              article_prefix_tokens_max=max(r["article_tokens_used"] for r in scores),
              execution_platform=platform.system(), python=platform.python_version(), torch=torch.__version__,
              transformers=transformers.__version__, cuda=torch.version.cuda,
              device=(torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"),dtype="float32",
              checkpoint=json.loads((HERE.parent/"comparison/model-lock.json").read_text())["revision"],
              batch_size=8,torch_threads=args.threads,scoring_seconds=round(time.monotonic()-started,2))
    (args.out/"inference.json").write_text(json.dumps(info,indent=2)+"\n","utf8")
    print(json.dumps(info,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path(".cache/selection_bias"))
    p.add_argument("--model-cache",type=Path,default=Path(".cache/selection_bias"))
    p.add_argument("--out",type=Path,default=ROOT/"results/selection_bias")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=4)
    main(p.parse_args())
