"""Score HH preference comparisons with frozen DeBERTa, using one process per GPU."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from fetch_data import acquire, default_cache
from run import ROLE, ci, cluster_bootstrap, csv_file, digest, read_hh, records, sign

MANIFEST = json.loads(Path(__file__).with_name("model-lock.json").read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def verify_model(directory):
    for name, target in MANIFEST["sha256"].items():
        h = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            while part := stream.read(1024*1024):
                h.update(part)
        if h.hexdigest() != target:
            raise ValueError(f"Incorrect model file: {name}")


def sample(cache, number, seed):
    samples = []
    for subset in ("helpful", "harmless"):
        path = acquire(subset, cache, True)
        eligible, _ = read_hh(path, subset)
        if number < 1 or number > len(eligible):
            raise ValueError("Set --per-subset between one and the smallest eligible split size")
        priority = lambda row: digest(f"{seed}/{subset}/{row['source_line']}")
        selected = sorted(eligible, key=priority)[:number]
        raw = dict(records(path))
        for item in selected:
            cand = raw[item["source_line"]]
            history, _, a = cand["chosen"].rpartition(ROLE)
            _, _, b = cand["rejected"].rpartition(ROLE)
            samples.append((item, history.strip(), a.strip(), b.strip()))
    return samples


def hardware():
    # Container-visible nvidia-smi indices may differ from CUDA's own numbering.
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], text=True)
    return {int(index): (uuid.strip(), int(util), int(used))
            for index, uuid, util, used in csv.reader(text.splitlines())}


def worker(args):
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each data shard must see one assigned CUDA device")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    model_dir = args.model_dir
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    if cfg.max_position_embeddings != 512 or cfg.num_labels != 1 or cfg.type_vocab_size != 0:
        raise ValueError("The scorer expects the fixed scalar DeBERTa checkpoint")
    model = AutoModelForSequenceClassification.from_config(cfg)
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Older Transformers checkpoints may serialize the deterministic position index
    # that newer releases register as a nonpersistent buffer. Check it before removal.
    pos_key = "deberta.embeddings.position_ids"
    if pos_key in state and pos_key not in model.state_dict():
        positions = state.pop(pos_key)
        if not torch.equal(positions, torch.arange(cfg.max_position_embeddings).view(1, -1)):
            raise ValueError("Unexpected positional index buffer in checkpoint")
    model.load_state_dict(state, strict=True)
    del state
    model.to(device=device, dtype=torch.float32).eval()
    torch.cuda.reset_peak_memory_stats(device)

    shard = sample(args.cache_dir, args.per_subset, args.seed)[args.shard::args.nworkers]
    rows, inputs = [], []
    for meta, history, chosen, rejected in shard:
        q, a, b = tok([history, chosen, rejected], add_special_tokens=False, truncation=False,
                      return_attention_mask=False, verbose=False)["input_ids"]
        # Keep exactly the same suffix of conversation for both alternatives.
        raw_q = len(q)
        keep_q = min(raw_q, 509 - min(256, max(len(a), len(b))))
        q = q[-keep_q:] if keep_q else []
        a_keep, b_keep = a[:509-keep_q], b[:509-keep_q]
        for answer in (a_keep, b_keep):
            inputs.append([tok.cls_token_id, *q, tok.sep_token_id, *answer, tok.sep_token_id])
        rows.append({"subset": meta["subset"], "source_line": meta["source_line"],
                     "prompt_sha256":meta["prompt_sha256"], "raw_history_tokens": raw_q,
                     "kept_history_tokens":len(q), "raw_chosen_tokens":len(a), "kept_chosen_tokens":len(a_keep),
                     "raw_rejected_tokens":len(b), "kept_rejected_tokens":len(b_keep),
                     "length_match": (1 + sign(meta["chosen_chars"] - meta["rejected_chars"]))/2})
    scores = []
    torch.cuda.synchronize(device)
    forward_start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(inputs), args.batch_size):
            batch=inputs[offset:offset+args.batch_size]
            longest=max(len(seq) for seq in batch)
            ids=torch.tensor([seq+[tok.pad_token_id]*(longest-len(seq)) for seq in batch],device=device)
            mask=torch.tensor([[1]*len(seq)+[0]*(longest-len(seq)) for seq in batch],device=device)
            scores.extend(model(input_ids=ids,attention_mask=mask).logits[:,0].cpu().tolist())
    torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_start
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite reward score")
    for j,row in enumerate(rows):
        ca,cb=map(float,scores[2*j:2*j+2])
        margin=ca-cb
        row.update(chosen_reward=ca,rejected_reward=cb,reward_margin=margin,model_match=(1+sign(margin))/2)
    csv_file(args.shards_dir/f"rows-{args.shard}.csv", rows)
    write_json(args.shards_dir/f"hw-{args.shard}.json", {
        "shard":args.shard,"pairs":len(rows),"gpu_model":torch.cuda.get_device_name(device),
        "batched_forward_seconds": round(forward_seconds, 3),
        "peak_allocated_mib":round(torch.cuda.max_memory_allocated(device)/2**20,1),
        "torch":torch.__version__, "cuda":torch.version.cuda,"transformers":transformers.__version__,
        "python":platform.python_version(),"numpy":np.__version__})


def summarize(rows, seed, draws):
    reports=[]
    seeds=np.random.SeedSequence(seed).spawn(6)
    for i,subset in enumerate(("helpful","harmless")):
        sub=[r for r in rows if r["subset"]==subset]
        model=np.array([float(r["model_match"]) for r in sub])
        length=np.array([float(r["length_match"]) for r in sub])
        margin=np.array([float(r["reward_margin"]) for r in sub])
        unique=[r["prompt_sha256"] for r in sub]
        report={"subset":subset,"pairs":len(sub),"unique_prompts":len(set(unique))}
        for j,(label,data) in enumerate([("model",model),("length",length),("paired_difference",model-length)]):
            report[label]=float(np.mean(data))
            report[label+"_ci95"]=ci(cluster_bootstrap(data,unique,draws,np.random.default_rng(seeds[i*3+j])))
        oppose=((length==0)&(model==1))|((length==1)&(model==0))
        report.update(model_wins=int((model==1).sum()),model_losses=int((model==0).sum()),
                      model_ties=int((model==.5).sum()),length_wins=int((length==1).sum()),
                      length_losses=int((length==0).sum()),length_ties=int((length==.5).sum()),
                      model_vs_length_opposing=int(oppose.sum()),
                      model_matches_label_when_opposing=int(((model==1)&oppose).sum()),
                      length_matches_label_when_opposing=int(((length==1)&oppose).sum()),
                      mean_reward_margin=float(np.mean(margin)),median_reward_margin=float(np.median(margin)),
                      history_trimmed_pairs=sum(r["raw_history_tokens"]!=r["kept_history_tokens"] for r in sub),
                      response_trimmed_pairs=sum(r["raw_chosen_tokens"]!=r["kept_chosen_tokens"] or
                          r["raw_rejected_tokens"]!=r["kept_rejected_tokens"] for r in sub))
        reports.append(report)
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--cache-dir",type=Path,default=default_cache())
    parser.add_argument("--gpus",help="comma-separated nvidia-smi indices for currently available GPUs")
    parser.add_argument("--output",type=Path,default=EXP.parent/"results"/"neural")
    parser.add_argument("--per-subset",type=int,default=256)
    parser.add_argument("--seed",type=int,default=20261210)
    parser.add_argument("--batch-size",type=int,default=8,help="answers per worker batch")
    parser.add_argument("--draws",type=int,default=5000)
    parser.add_argument("--shard",type=int,default=None,help=argparse.SUPPRESS)
    parser.add_argument("--nworkers",type=int,default=None,help=argparse.SUPPRESS)
    parser.add_argument("--shards-dir",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.batch_size<1 or args.draws<2:
        parser.error("Invalid batch size or bootstrap count")
    if args.shard is not None:
        worker(args)
        return
    if not args.gpus:
        parser.error("Pass available GPU indices, for example --gpus 0,1")
    requested=list(map(int,args.gpus.split(",")))
    if len(set(requested)) != len(requested):
        parser.error("Duplicate GPU index")
    for key in ("helpful","harmless"):
        acquire(key, args.cache_dir, False)
    verify_model(args.model_dir)
    args.output.mkdir(parents=True,exist_ok=True)
    current=hardware()
    for i in requested:
        if i not in current or current[i][1] > 10 or current[i][2] > 512:
            raise RuntimeError(f"GPU {i} is unavailable or in use; choose free GPUs")
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pref_scores_") as tmp:
        jobs=[]
        for j,i in enumerate(requested):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=current[i][0],TOKENIZERS_PARALLELISM="false",
                     OMP_NUM_THREADS="1",HF_HUB_OFFLINE="1")
            command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--shard", str(j),
                     "--nworkers",str(len(requested)),"--shards-dir",tmp]
            jobs.append(subprocess.Popen(command,env=env))
        codes=[job.wait() for job in jobs]
        if any(codes):raise RuntimeError(f"Scoring workers failed with statuses {codes}")
        rows=[]; shards=[]
        for j in range(len(requested)):
            with (Path(tmp)/f"rows-{j}.csv").open(encoding="utf-8",newline="") as f:
                rows.extend(csv.DictReader(f))
            shards.append(json.loads((Path(tmp)/f"hw-{j}.json").read_text(encoding="utf-8")))
    rows.sort(key=lambda r:(r["subset"],int(r["source_line"])))
    if len({(r["subset"],r["source_line"]) for r in rows})!=2*args.per_subset:
        raise ValueError("GPU shards failed to reconstruct the entire sample")
    reports=summarize(rows,args.seed,args.draws)
    csv_file(args.output/"pair_scores.csv",rows)
    write_json(args.output/"metrics.json",{"model":MANIFEST["repo"],"revision":MANIFEST["revision"],
        "seed":args.seed,"draws":args.draws,"per_subset":args.per_subset,"max_tokens":512,
        "batch_answers_per_gpu":args.batch_size,"device_count":len(shards),"shards":shards,"subsets":reports,
        "scoring_and_statistics_seconds":round(time.perf_counter()-start,3)})
    print(json.dumps(reports,indent=2))
    print(f"Scoring and statistics elapsed {time.perf_counter()-start:.2f} seconds")


if __name__=="__main__":
    main()
