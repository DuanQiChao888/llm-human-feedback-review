"""Rebuild both study figures from the aggregate JSON; no raw data needed."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator

BLUE = "#205D86"
ORANGE = "#AB572D"
INK = "#21313C"
GRAY = "#68777E"
PALE = "#DAE5E9"
HERE = Path(__file__).resolve().parent


def font_for_zh():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "DengXian", "PingFang SC"):
        if name in installed:
            return name
    raise RuntimeError("Chinese figures require Noto Sans CJK SC or another installed Chinese font")


def decorate(ax):
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(PALE)
    ax.tick_params(length=0, colors=INK, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE, linewidth=.7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))


def save(fig, path):
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=220, bbox_inches="tight", pad_inches=.12,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def length_plot(metrics, out, zh):
    fig, ax = plt.subplots(figsize=(7.0, 3.15))
    decorate(ax)
    rows = metrics["length"]["rates"]
    ypos = {("helpful","chars"): 2.8, ("helpful","words"): 2.1,
            ("harmless","chars"): 1.0, ("harmless","words"): .3}
    labels = {("helpful","chars"): "有帮助性  ·  字符" if zh else "Helpful  /  characters",
              ("helpful","words"): "有帮助性  ·  空白切词" if zh else "Helpful  /  words",
              ("harmless","chars"): "无害性  ·  字符" if zh else "Harmless  /  characters",
              ("harmless","words"): "无害性  ·  空白切词" if zh else "Harmless  /  words"}
    for r in rows:
        k = r["subset"], r["unit"]
        y = ypos[k]
        center, lo, hi = [100*r[field] for field in ("agreement","ci95_low","ci95_high")]
        color = BLUE if k[0] == "helpful" else ORANGE
        ax.plot([lo, hi], [y, y], color=color, lw=2.4, solid_capstyle="round")
        ax.plot(center, y, "o", color=color, markersize=6.5)
        ax.text(hi + .8, y, f"{center:.2f}%", va="center", color=INK, fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": .4})
    ax.axvline(50, color=GRAY, ls="--", lw=1.1)
    ax.text(50.3, 3.36, "随机选择" if zh else "random choice", color=GRAY, va="center", fontsize=9)
    ax.set_xlim(38, 69)
    ax.set_ylim(-.15,3.65)
    ax.set_yticks(list(ypos.values()), list(labels.values()))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("较长末轮回答与发布标签的一致率" if zh else "Agreement of the longer final answer with the released label", color=INK, labelpad=10)
    fig.tight_layout()
    save(fig, out / ("hh_length_zh" if zh else "hh_length_en"))


def disagreement_plot(metrics, out, zh):
    m = metrics["agreement"]
    rows = m["by_published_strength"]
    fig, ax = plt.subplots(figsize=(7.0,3.45))
    decorate(ax)
    for y,r in enumerate(rows):
        yes = r["with_opposing_votes"]
        frac = 100*yes/r["pairs"]
        ax.barh(y,100, color=PALE, height=.49)
        ax.barh(y, frac, color=ORANGE, height=.49)
        ax.text(102,y,f"{yes}/{r['pairs']}  ({frac:.1f}%)", va="center",ha="left",fontsize=9.5,color=INK)
    ax.set_yticks(range(4), ["平局  0", "略优  ±1", "较优  ±2", "明显较优  ±3"] if zh else ["Tie  0", "Slight  ±1", "Better  ±2", "Much better  ±3"])
    ax.invert_yaxis()
    ax.set_xlim(0,135)
    ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel("原始票中同时有人支持两边的题目比例" if zh else "Items with votes for both answers, by released preference strength", color=INK, labelpad=10)
    fig.tight_layout()
    save(fig, out / ("helpsteer_votes_zh" if zh else "helpsteer_votes_en"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "results")
    parser.add_argument("--language", choices=("en","zh"), default="en")
    args=parser.parse_args()
    zh = args.language == "zh"
    plt.rcParams.update({"font.family": font_for_zh() if zh else "DejaVu Sans", "font.size": 10.5,
                         "svg.fonttype": "path", "svg.hashsalt": "group6-pref", "axes.unicode_minus": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    data = json.loads((args.results / "metrics.json").read_text(encoding="utf-8"))
    length_plot(data, args.results, zh)
    disagreement_plot(data, args.results, zh)


if __name__ == "__main__":
    main()
