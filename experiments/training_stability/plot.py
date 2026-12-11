"""Show training-draw variation separately from test-context bootstrap intervals."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INK = "#21343D"
MUTED = "#46575F"
GRID = "#DCE3E4"


def read_csv(path):
    with path.open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def draw(result_dir):
    summary = read_csv(result_dir / "summary.csv")
    by_seed = read_csv(result_dir / "by_seed.csv")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                  "WenQuanYi Zen Hei", "SimHei")
    font = next((family for family in candidates if family in fonts), None)
    with plt.rc_context({"font.family": [font, "DejaVu Sans"] if font else "DejaVu Sans",
                         "font.size": 8.2, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "pdf.fonttype": 42, "axes.unicode_minus": False}):
        plot_estimates(result_dir, summary, by_seed, chinese=bool(font))


def plot_estimates(result_dir, summary, by_seed, chinese):
    fig = plt.figure(figsize=(146 / 25.4, 3.04))
    raw = fig.add_axes([.184, .16, .322, .626])
    interval = fig.add_axes([.560, .16, .318, .626], sharex=raw, sharey=raw)
    for ax in (raw, interval):
        ax.set(xlim=(10, 28), ylim=(5.79, -.75), xticks=(10, 15, 20, 25), yticks=[])
        ax.grid(axis="x", lw=.55, color=GRID)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, pad=4, labelsize=8)
    for x, heading, description in [
        (.184, "A   训练抽样" if chinese else "A   Training draws",
         "每点为一次训练抽样" if chinese else "One dot per fitted seed"),
        (.560, "B   测试前文重抽样" if chinese else "B   Test-context bootstrap",
         "均值与配对 95% 区间" if chinese else "Mean and paired 95% interval"),
    ]:
        fig.text(x, .954, heading, fontsize=9.5, weight="bold", color=INK)
        fig.text(x, .875, description, fontsize=8.0, color=MUTED)
    fig.text(.976, .811, "均值" if chinese else "Mean", fontsize=7.9, ha="right", color=MUTED)
    left_labels = matplotlib.transforms.blended_transform_factory(fig.transFigure, raw.transData)
    for task, base, label, color in [
        ("helpful", 0.0, "有用性" if chinese else "Helpful", "#00676C"),
        ("harmless", 3.22, "无害性" if chinese else "Harmless", "#954F25"),
    ]:
        group = sorted((r for r in summary if r["test_task"] == task), key=lambda r: int(r["budget"]))
        n = int(group[0]["pairs"])
        raw.text(.007, base-.34, f"{label}  ·  {n:,}", ha="left", va="center",
                 fontsize=8.1, weight="bold", color=INK, transform=left_labels)
        for j, row in enumerate(group):
            budget = int(row["budget"])
            y = base + .35 + j*.87
            # An offset strip separates coincident values; the seed fixes the offset.
            seeds = sorted((int(r["seed"]), 100*float(r["difference"])) for r in by_seed
                           if r["test_task"] == task and int(r["budget"]) == budget)
            if len(seeds) != int(row["seeds"]):
                raise ValueError(f"Missing training draws for {task}, budget {budget}")
            offsets = np.linspace(-.22, .22, len(seeds))
            raw.scatter([v for _, v in seeds], y + offsets, s=12, marker="o",
                        color=color, linewidths=.4, edgecolors="white", zorder=3)
            mean, lo, hi = (100*float(row[key]) for key in ("difference", "test_lo", "test_hi"))
            interval.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="D", ms=4.4,
                              color=color, capsize=2.7, lw=1.25, zorder=3)
            raw.text(.158, y, f"{budget:,}", ha="right", va="center", fontsize=8,
                     color=INK, transform=left_labels)
            raw.text(.976, y, f"{mean:.2f}", ha="right", va="center", fontsize=8.3,
                     color=INK, transform=left_labels)
    fig.text(.008, .828, "任务 / 训练对数" if chinese else "Task / train pairs",
             ha="left", va="center", fontsize=7.6, color=MUTED)
    fig.text(.525, .025, "同域减跨域的吻合率差（百分点）" if chinese else
             "In-domain minus cross-domain agreement (percentage points)",
             ha="center", color=INK, fontsize=8.2)
    for extension in ("png", "pdf"):
        fig.savefig(result_dir / f"domain_stability.{extension}", dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/training_stability")
    draw(parser.parse_args().results)
