"""Plot training-draw variation and prompt-bootstrap intervals from two CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_csv(path):
    with path.open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def draw(result_dir):
    stats = read_csv(result_dir / "summary.csv")
    draws = read_csv(result_dir / "by_seed.csv")
    families = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "WenQuanYi Zen Hei", "SimHei") if n in families), None)
    zh = font is not None
    plt.rcParams.update({"font.family": ([font, "DejaVu Sans"] if zh else "DejaVu Sans"),
                         "font.size": 10, "pdf.fonttype":42, "axes.unicode_minus":False})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.55), sharey=True)
    colors = ["#176958", "#97502D"]
    for i, (ax, task, name) in enumerate(zip(axes, ["helpful", "harmless"],
                                              ["有用性", "无害性"] if zh else ["Helpful", "Harmless"])):
        sub = [r for r in stats if r["test_task"] == task]
        x = np.arange(len(sub))
        for seed in sorted({r["seed"] for r in draws}):
            group = [r for r in draws if r["test_task"] == task and r["seed"] == seed]
            ax.plot(x, [100*float(r["difference"]) for r in group], color="#ABB6B5", lw=.95, zorder=1)
        y = [100*float(r["difference"]) for r in sub]
        errors = [[value-100*float(r["test_lo"]) for value,r in zip(y,sub)],
                  [100*float(r["test_hi"])-value for value,r in zip(y,sub)]]
        ax.errorbar(x, y, yerr=errors, capsize=4, fmt="o-", lw=2, ms=6,
                    color=colors[i], zorder=2)
        ax.set_title(f"{name}  ·  n = {int(sub[0]['pairs']):,}", loc="left", fontweight="bold", pad=8)
        ax.set_xticks(x, [f"{int(r['budget']):,}" for r in sub])
        ax.set_xlim(-.24,len(x)-.76)
        ax.axhline(0, color="#849291", lw=.9, ls="--")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#ABB6B5")
        ax.grid(axis="y", color="#E3E8E7", lw=.6)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.set_xlabel("训练回答对数" if zh else "Training pairs", labelpad=6)
    axes[0].set_ylabel("同域减跨域（百分点）" if zh else "In-domain minus transfer (pp)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    fig.legend(handles=[
        Line2D([],[],color="#ABB6B5",label="八次训练抽样" if zh else "Eight training draws"),
        Line2D([],[],color="#334945",marker="o",label="均值与测试题 95% 区间" if zh else "Mean and 95% test-context interval")
    ],loc="upper center", ncols=2, bbox_to_anchor=(.5,1.02), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.10,right=.98,top=.79,bottom=.18,wspace=.13)
    fig.savefig(result_dir / "domain_stability.png", dpi=175, facecolor="white", bbox_inches="tight")
    fig.savefig(result_dir / "domain_stability.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results/training_stability")
    draw(parser.parse_args().results)
