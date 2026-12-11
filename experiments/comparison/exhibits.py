"""Render matched comparisons and export manuscript-ready tables from measured scores."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
import numpy as np

from common import OUTPUT, TASKS, PROTO

LABEL = {"helpful": "有用性", "harmless": "无害性"}
NAMES = {
    "length": "选较长回答",
    "outside_tfidf": "异域词项排序",
    "inside_tfidf": "同域词项排序",
    "deberta": "冻结 DeBERTa",
    "gpt2": "冻结 HH-GPT-2",
}
TEAL, ORANGE, INK, GRAY = "#00777B", "#AA4711", "#153448", "#61737C"
SOURCE = "https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"


def keyed(path, fields):
    with path.open(encoding="utf8", newline="") as file:
        return {tuple(row[key] for key in fields): row for row in csv.DictReader(file)}


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for family in [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
    ]:
        if family in fonts:
            break
    else:
        raise ValueError("Install a Simplified Chinese font, e.g. Noto Sans CJK SC")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 10.5,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#AEC0C4",
            "axes.labelcolor": INK,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "axes.titlecolor": INK,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
        }
    )


def save(fig, out, stem):
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"{stem}.{ext}", dpi=275, bbox_inches="tight", pad_inches=0.06
        )
    plt.close(fig)


def rates(out, scores):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.988, bottom=0.20, top=0.89, wspace=0.16)
    for ax, task, c in zip(axes, TASKS, [TEAL, ORANGE]):
        ax.axvline(50, color="#829198", linewidth=1, linestyle="--", zorder=1)
        for j, method in enumerate(NAMES):
            r = scores[task, method]
            v, lo, hi = [100 * float(r[k]) for k in ["agreement", "lo95", "hi95"]]
            ax.errorbar(
                v,
                j,
                xerr=[[v - lo], [hi - v]],
                fmt="o",
                color=c,
                ms=5,
                capsize=3,
                lw=1.6,
            )
            ax.text(hi + 0.8, j, f"{v:.1f}", va="center", fontsize=8.5, color=INK)
        ax.set(
            xlim=(28, 82),
            xticks=[30, 40, 50, 60, 70, 80],
            yticks=range(len(NAMES)),
            yticklabels=list(NAMES.values()),
            xlabel="与人工选择一致（%）",
            title=LABEL[task],
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=0.45, color="#DFE7E7")
    axes[0].set_ylim(4.48, -0.48)
    save(fig, out, "matched_agreement")


def transfer(out, data):
    fig, ax = plt.subplots(figsize=(6.35, 3.05))
    vals = np.array(
        [
            [float(data[tr, te, "8000"]["agreement"]) * 100 for te in TASKS]
            for tr in TASKS
        ]
    )
    cm = colors.LinearSegmentedColormap.from_list(
        "paper", ["#E4B497", "#FCFAF7", "#83BEBD"]
    )
    ax.imshow(
        vals,
        aspect="auto",
        cmap=cm,
        norm=colors.TwoSlopeNorm(vmin=34, vcenter=50, vmax=66),
    )
    ax.set_xticks([0, 1], ["有用性测试", "无害性测试"])
    ax.xaxis.tick_top()
    ax.set_yticks([0, 1], ["有用性训练", "无害性训练"])
    ax.tick_params(length=0, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(0.5, color="white", lw=3)
    ax.axhline(0.5, color="white", lw=3)
    for i in range(2):
        for j in range(2):
            v = vals[i, j]
            ax.text(
                j,
                i - 0.07,
                f"{v:.2f}%",
                ha="center",
                va="center",
                size=17,
                weight="bold",
                color=INK,
            )
            n = round(v * 256 / 100 * 2) / 2
            ax.text(
                j,
                i + 0.18,
                f"{n:g} / 256",
                ha="center",
                va="center",
                size=10.5,
                color=INK,
            )
    fig.subplots_adjust(left=0.19, right=0.99, top=0.83, bottom=0.06)
    save(fig, out, "domain_transfer")


def curves(out, data):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.76, bottom=0.19, wspace=0.14)
    for ax, test in zip(axes, TASKS):
        ax.axhline(50, c=GRAY, lw=0.9, ls=":")
        for tr in TASKS:
            match = tr == test
            series = [data[tr, test, str(n)] for n in PROTO["budgets"]]
            vals = np.array([float(r["agreement"]) * 100 for r in series])
            lo = np.array([float(r["lo95"]) * 100 for r in series])
            hi = np.array([float(r["hi95"]) * 100 for r in series])
            pos = np.arange(3) + (-0.035 if match else 0.035)
            ax.errorbar(
                pos,
                vals,
                yerr=[vals - lo, hi - vals],
                color=TEAL if match else ORANGE,
                label="同域训练" if match else "异域训练",
                marker="o" if match else "s",
                linestyle="-" if match else "--",
                capsize=3,
                lw=1.5,
                ms=5,
            )
        ax.set(
            xlim=(-0.20, 2.20),
            ylim=(28, 72),
            xticks=[0, 1, 2],
            xticklabels=["500", "2,000", "8,000"],
            xlabel="训练偏好对数",
            title=LABEL[test] + "测试",
            yticks=[30, 40, 50, 60, 70],
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.5, color="#DFE7E7")
    axes[0].set_ylabel("与人工选择一致（%）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.05),
        ncols=2,
        frameon=False,
    )
    save(fig, out, "training_budget")


def write_json(file, value):
    file.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    out = p.parse_args().output
    score = keyed(out / "agreement.csv", ["task", "method"])
    delta = keyed(out / "paired_differences.csv", ["task", "contrast"])
    data = keyed(
        out / "budget_transfer.csv", ["train_task", "test_task", "train_pairs"]
    )
    setup()
    rates(out, score)
    transfer(out, data)
    curves(out, data)
    specs = [
        (
            "matched_agreement",
            "五种排序方法与人工选择的一致率",
            "两种任务各 256 对。误差线为任务内按题重抽样 5,000 次所得的 95% 区间，竖虚线为随机二选一的期望。",
            "有用性上，HH-GPT-2 比 DeBERTa 高 6.45 个百分点，配对区间从 −0.78 到 13.67；无害性上相差 19.14 个百分点，区间为 10.16 至 28.12。前者的区间仍包含零。HH-GPT-2 训练时见过这一类人工偏好数据，两种模型的输入编码也有差别。",
        ),
        (
            "domain_transfer",
            "词项排序器的跨任务迁移",
            "行标训练任务，列标测试任务；每个排序器训练 8,000 对。分子按选对计一、平局计半。",
            "在有用性测试上，用有用性偏好训练能选对 157 对，换成无害性训练只选对 96 对。同样的方向出现在无害性测试上，折合命中从 161 降至 101.5。两列的同域优势分别为 23.83、23.24 个百分点。这个差距同时包含任务目标和语料内容的差别。",
        ),
        (
            "training_budget",
            "训练样本数与跨任务排序",
            "三个预算使用逐级包含的训练样本，测试题固定。短误差线是逐档的 95% 区间，虚线连接异域结果。",
            "从 500 对增加到 8,000 对，同域无害性一致率从 62.50% 变为 62.89%，中间一档只有 56.25%。有用性训练迁往无害性时，三档依次为 45.70%、41.21%、39.65%。本次每档只用一个固定训练样本，图中的波动不足以估计重复抽取训练样本会有多大差别。",
        ),
    ]
    write_json(
        out / "manifest.json",
        [
            dict(
                key=k,
                title=t,
                img=f"results/comparison/{k}.png",
                pdf=f"results/comparison/{k}.pdf",
                source_url=SOURCE,
                locator="HH-RLHF 两个 base 分割，固定测试行号与模型版本",
                credit="固定测试集上的实测结果。" + c,
                interpretation=i,
                cite_key="bai2022",
            )
            for k, t, c, i in specs
        ],
    )
    entries = []
    for method, label in NAMES.items():
        row = [label]
        for task in TASKS:
            r = score[task, method]
            n = int(r["wins"]) + 0.5 * int(r["ties"])
            row.append(f'{n:g}/{r["pairs"]}（{100*float(r["agreement"]):.2f}%）')
        entries.append(row)
    comparisons = {
        "in_minus_out": "同域词项 − 异域词项",
        "gpt2_minus_deberta": "HH-GPT-2 − DeBERTa",
        "in_minus_length": "同域词项 − 长度规则",
        "gpt2_minus_in": "HH-GPT-2 − 同域词项",
    }
    diff_rows = []
    for name, label in comparisons.items():
        row = [label]
        for task in TASKS:
            r = delta[task, name]
            vals = [
                f"{100*float(r[a]):+.2f}".replace("-", "−")
                for a in ["difference", "lo95", "hi95"]
            ]
            row.append(f"{vals[0]} [{vals[1]}, {vals[2]}]")
        diff_rows.append(row)
    ablation = keyed(out / "context_ablation.csv", ["task"])
    input_rows = []
    for task in TASKS:
        row = ablation[task,]
        values = [
            f"{100*float(row[k]):+.2f}".replace("-", "−")
            for k in ["full_minus_answer", "lo95", "hi95"]
        ]
        input_rows.append(
            [
                LABEL[task],
                f'{100*float(row["full_agreement"]):.2f}%',
                f'{100*float(row["answer_only_agreement"]):.2f}%',
                f"{values[0]} [{values[1]}, {values[2]}]",
            ]
        )
    write_json(
        out / "tables.json",
        [
            dict(
                key="matched_methods",
                title="同题排序方法比较",
                headers=["方法", "有用性", "无害性"],
                rows=entries,
                note="每个任务 256 对，分子为命中数加半数平局。词项排序器各用 8,000 个训练对。",
                interpretation="有用性上，选较长回答已经与标签吻合 57.81%。无害性上，该规则为 48.24%，同域词项排序达 62.89%。两个任务中提升空间不同。",
            ),
            dict(
                key="matched_contrasts",
                title="方法之间的同题一致率差值",
                headers=["左项减右项", "有用性（百分点）", "无害性（百分点）"],
                rows=diff_rows,
                note="方括号为任务内按同一题重抽样得到的 95% 区间。正号表示左项较高。",
                interpretation="HH-GPT-2 在无害性上领先 DeBERTa；与同域词项排序器只差 0.39 个百分点，区间为 −6.64 至 7.81。参照方法改变时，优势的大小也随之改变。",
            ),
            dict(
                key="context_ablation",
                title="同一奖励模型的两种输入",
                headers=["任务", "完整对话", "仅末轮回答", "差值（百分点）"],
                rows=input_rows,
                note="差值为完整对话减仅末轮回答；同一 HH-GPT-2 权重、候选和上限，方括号内为逐题配对的 95% 区间。",
                interpretation="有用性和无害性的点估计分别增加 3.71 和 5.86 个百分点，两组区间均包含零。完整输入使 25 对触及截断，其中 13 对的两侧编码完全相同，只给末轮回答时没有相同编码。",
            ),
        ],
    )


if __name__ == "__main__":
    main()
