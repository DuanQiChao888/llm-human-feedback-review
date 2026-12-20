"""Build a separate 1.5B training tree using the shared P0 implementation.

Keep every source edit explicit. Fail before launching if the source changes at
an edit site. No files in the shared implementation or in its work tree change.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
P0 = HERE.parent / "p0"
WORK = HERE.parents[1] / ".cache/scaling"

EDITS = {
    "common.py": [
        ("0.5B local weights", "1.5B local weights"),
        ("len(hits) == 48", "len(hits) == 2 * m.config.num_hidden_layers"),
        (
            '    model.to("cuda")',
            "    assert model.config.hidden_size == 1536 and model.config.num_hidden_layers == 28\n"
            '    model.to("cuda")',
        ),
    ],
    "reward.py": [
        (
            '    p.add_argument("--batch",',
            '    p.add_argument("--chunk", type=int, default=4)\n    p.add_argument("--batch",',
        ),
        (
            "    cfg.update(",
            '    cfg["model_id"] = "Qwen/Qwen2.5-1.5B"\n'
            '    cfg["weight_record"] = hashlib.sha256(Path("control/verified.json").read_bytes()).hexdigest()\n'
            "    cfg.update(",
        ),
        # Preserve the shuffled groups of eight and the optimizer step boundaries.
        (
            "            for batch in group:",
            "            parts = [full[j:j+a.chunk] for full in group for j in range(0, len(full), a.chunk)]\n"
            "            for batch in parts:",
        ),
    ],
    "online.py": [
        ("0.5B backbone", "1.5B backbone"),
        (
            "    assert 500000 < train_size < 2000000",
            "    expected = sum(u.lora_A.numel() + u.lora_B.numel() for u in actor.modules()\n"
            "                   if isinstance(u, common.LowRank))\n"
            "    assert train_size == expected and expected > 0",
        ),
        ("    params.update(", '    params.update(\n        model_id="Qwen/Qwen2.5-1.5B-Instruct",'),
    ],
    "run.py": [
        ('"--batch", "32"', '"--batch", "32", "--chunk", "4"'),
        (
            "        expected = dict(method=mode,",
            '        expected = dict(model_id="Qwen/Qwen2.5-1.5B", chunk=4, method=mode,',
        ),
        (
            '            scorer="runs/rm/B_42",',
            '            model_id="Qwen/Qwen2.5-1.5B-Instruct",\n            scorer="runs/rm/B_42",',
        ),
        (
            '                HF_HUB_OFFLINE="1",',
            '                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",\n                HF_HUB_OFFLINE="1",',
        ),
    ],
    "report.py": [],
    "export.py": [],
}


def source(name):
    text = (P0 / name).read_text(encoding="utf-8")
    for before, after in EDITS[name]:
        if text.count(before) != 1:
            raise ValueError(f"Shared source has changed in {name}: {before!r}")
        text = text.replace(before, after)
    compile(text, name, "exec")
    return text


def build(work):
    root = work / "src"
    root.mkdir(parents=True, exist_ok=True)
    for name in EDITS:
        (root / name).write_bytes(source(name).encode("utf-8"))
    # The common launcher imports these two local path constants and its input check.
    prepare = (P0 / "prepare.py").read_text(encoding="utf-8")
    helpers = prepare[prepare.index("def digest(") : prepare.index("def fetch_file(")]
    helpers += prepare[prepare.index("def verify_inputs(") : prepare.index("def main(")]
    header = """import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
INPUTS = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))["sha256"]


"""
    (root / "prepare.py").write_bytes((header + helpers).encode("utf-8"))
    (root / "inputs.json").write_bytes((HERE / "inputs.json").read_bytes())
    return root
