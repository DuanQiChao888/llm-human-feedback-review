"""Write compact exhibit metadata directly from the released numerical results."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = "https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
NAMES = {"helpful": "有用性", "harmless": "无害性"}


def build(out):
    with (out/"summary.csv").open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    meta = json.loads((out/"protocol.json").read_text("utf8"))
    full = [r for r in rows if r["budget"] == "8000"]
    def pct(r, key):
        return f"{float(r[key])*100:.2f}"
    def interval(r, low, high):
        return pct(r,low) + "–" + pct(r,high)
    n = [meta["test_selection"][k]["kept"] for k in NAMES]
    r, s = full
    reading = (f"在 8,000 对训练预算下，八次抽样的同域优势均值为 "
               f"{pct(r,'difference')} 和 {pct(s,'difference')} 个百分点。")
    credit = (f"每个任务评估 {n[0]:,}（有用性）或 {n[1]:,}（无害性）个互异对话。左图每点为一次训练抽样的同域减跨域差值。"
              "右图菱形为八次均值，横线为按测试前文配对重抽样的 95% 区间。")
    chart = [dict(key="domain_stability", title="训练抽样与跨任务迁移",
                  img="results/training_stability/domain_stability.png", pdf="results/training_stability/domain_stability.pdf",
                  source_url=DATA, locator="HH-RLHF helpful-base 与 harmless-base 官方训练和测试划分",
                  credit=credit, interpretation=reading, cite_key="bai2022")]
    table_rows = [[NAMES[x["test_task"]], f"{int(x['budget']):,}",
                   pct(x,"difference"), interval(x,"train_min","train_max"),
                   interval(x,"test_lo","test_hi")] for x in rows]
    tables = [dict(key="heldout_transfer", title="重复抽样下的迁移差值",
                   headers=["测试偏好","训练对数","平均差值","训练抽样范围","测试题 95% 区间"],
                   rows=table_rows, note="差值为同域减异域，单位均为百分点。训练抽样范围为八次结果的最小值与最大值。测试区间按前文配对重抽样，固定八组模型。",
                   interpretation=reading)]
    for fname, obj in (("manifest.json",chart),("tables.json",tables)):
        (out/fname).write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results/training_stability")
    build(p.parse_args().results)
