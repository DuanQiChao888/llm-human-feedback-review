"""0.5B local weights. BF16 frozen backbone and FP32 LoRA masters; no remote code."""

import contextlib
import math
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


class LowRank(nn.Module):
    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        base = self.base(x)
        if not self.enabled:
            return base
        return (
            base + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale
        )


def attach(m):
    m.requires_grad_(False)
    hits = []
    for parent in list(m.modules()):
        for name in ["q_proj", "v_proj"]:
            v = getattr(parent, name, None)
            if isinstance(v, nn.Linear):
                layer = LowRank(v)
                setattr(parent, name, layer)
                hits.append(layer)
    assert len(hits) == 48, len(hits)
    return m


def load_backbone(path, trainable=True, actor=False):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = 151643
    cls = AutoModelForCausalLM if actor else AutoModel
    model = cls.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
    )
    model.to("cuda")
    model.config.use_cache = False
    if trainable:
        attach(model)
    else:
        model.requires_grad_(False)
    return model, tok


@contextlib.contextmanager
def reference(model):
    mods = [m for m in model.modules() if isinstance(m, LowRank)]
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m in mods:
            m.enabled = True


def pack(tok, prompt, response, maxlen):
    # Preserve prompt and answer boundaries. Keep at least the last 96 prompt tokens for long responses.
    p = tok.encode("User:\n" + prompt.strip() + "\nAssistant:\n", add_special_tokens=False)
    a = tok.encode(response.strip(), add_special_tokens=False)
    n = maxlen - 1
    a = a[: max(1, n - min(len(p), 96))]
    p = p[-(n - len(a)) :]
    return p + a + [tok.eos_token_id]


def trainable_state(model):
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def put_state(model, sd):
    ps = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(ps) == set(sd)
    with torch.no_grad():
        for n, p in ps.items():
            p.copy_(sd[n])


def atomic_json(path, obj):
    import json
    from pathlib import Path

    p = Path(path)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, p)
