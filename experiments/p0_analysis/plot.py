"""Draw the three diagnostic figures from analyze.py outputs."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "results/p0_analysis"
INK, GRID, GRAY = "#1A3146", "#D8E0E7", "#50697A"
COOL, WARM, GREEN = "#335D99", "#B64422", "#007A76"
COLORS = (WARM, COOL, GREEN)


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    families = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                "PingFang SC", "WenQuanYi Micro Hei", "SimHei"]
    face = next((x for x in families if x in fonts), None)
    if not face:
        raise RuntimeError("Install Noto Sans CJK SC or another supported Chinese font.")
    mpl.rcParams.update({"font.family": face, "font.size": 10.5, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
                         "axes.edgecolor": GRID, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.spines.left": False,
                         "axes.unicode_minus": False, "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})


def label(ax, title, y=1.06):
    ax.text(0, y, title, fontsize=12.2, fontweight="bold", transform=ax.transAxes, va="bottom")


def reward(src):
    acc = pd.read_csv(src / "accuracy_pp.csv", index_col=0)
    sw = pd.read_csv(src / "switch_by_seed.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.152, right=.98, top=.82, bottom=.225, wspace=.37)
    label(a, "(a)  人工偏好吻合率（%）")
    names = ["A  有用性回归", "B  成对排序", "C  强度加权", "D  平局建模", "E  五属性回归"]
    a.set(yticks=range(5), yticklabels=names, xlim=(53.8, 70.9), ylim=(4.55, -.55),
          xticks=[54, 57, 60, 63, 66])
    a.grid(axis="x", color=GRID, lw=.75)
    for i, (_, vals) in enumerate(acc.iterrows()):
        a.hlines(i, vals.min(), vals.max(), lw=1.6, color=GRAY)
        a.scatter(vals, i + np.array([-.09, 0, .09]), s=30, facecolor="white", edgecolor=COOL, lw=1.25)
        a.scatter(vals.mean(), i, marker="D", color=GREEN, s=50, zorder=4)
        a.text(70.85, i, f"{vals.mean():.2f}", ha="right", va="center", weight="bold")
    a.set_xlabel("空心圆为各次训练，菱形为均值", labelpad=8)
    label(b, "(b)  加权后的改选（对）")
    b.set(yticks=range(3), yticklabels=[str(i) for i in sw.seed], xlim=(-31, 31),
          ylim=(2.47, -.47), xticks=[-20, -10, 0, 10, 20], xticklabels=[20, 10, 0, 10, 20])
    b.grid(axis="x", lw=.75, color=GRID)
    b.axvline(0, lw=1, color=GRAY)
    for i, row in sw.iterrows():
        for count, color, sign in ((row.loss, WARM, -1), (row.gain, GREEN, 1)):
            b.barh(i, sign * count, height=.42, color=color)
            b.text(sign * (count + 2.9), i, str(count), weight="bold", color=color,
                   va="center", ha="center")
    for x, text, color in [(.25, f"对转错  {sw.loss.sum()}", WARM),
                          (.75, f"错转对  {sw.gain.sum()}", GREEN)]:
        b.text(x, -.24, text, color=color, weight="bold", ha="center", transform=b.transAxes)
    return fig


def online(src):
    d = pd.read_csv(src / "curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4))
    fig.subplots_adjust(left=.055, right=.975, top=.82, bottom=.25, wspace=.30)
    for ax, (title, col, lim, ticks) in zip(axes, [
        ("(a)  训练奖励 B", "proxy", (-.46, .66), np.arange(-.4, .61, .2)),
        ("(b)  有用性复评 E", "eval_helpfulness", (2.64, 3.06), [2.7, 2.8, 2.9, 3.0]),
        ("(c)  40 词达标率（%）", "pass40", (-3, 80), range(0, 81, 20))]):
        label(ax, title)
        ax.set(xlim=(-3, 203), xticks=[0, 50, 100, 150, 200], ylim=lim, yticks=ticks)
        ax.grid(axis="y", color=GRID, lw=.8)
        for (beta, q), c, marker, ls in zip(d.groupby("beta"), COLORS, "os^", ["-", "--", "-."]):
            ax.plot(q.step, q[col] * (100 if col == "pass40" else 1), color=c, marker=marker,
                    lw=1.9, ms=4.6, mew=1, mfc="white", linestyle=ls, label=f"β = {beta:.2f}")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", ncol=3, frameon=False,
               bbox_to_anchor=(.035, .012), columnspacing=2.8, handlelength=2.7)
    fig.text(.98, .067, "横轴为策略更新步数", ha="right", color=GRAY)
    return fig


def budget(src):
    q = pd.read_csv(src / "curves.csv")
    d = pd.concat([q[q.step == 0].iloc[:1], q[q.step == 200].sort_values("beta")])
    fig, ax = plt.subplots(figsize=(10.2, 4))
    fig.subplots_adjust(left=.13, right=.98, top=.81, bottom=.13)
    y = np.arange(4)
    ax.set(yticks=y, yticklabels=["初始策略"] + [f"β = {b:.2f}" for b in d.beta.iloc[1:]],
           xlim=(0, 100), xticks=range(0, 101, 20), ylim=(3.5, -.5))
    ax.grid(axis="x", color=GRID, lw=.8)
    start = np.zeros(4)
    for name, col, c in [("不超过 40 词", "pass40", GREEN), ("超长且正常结束", "over_finished", "#BCCDDC"),
                         ("达到 128 词元上限", "truncated", WARM)]:
        vals = d[col].to_numpy() * 100
        ax.barh(y, vals, left=start, height=.6, label=name, color=c)
        for i, val in enumerate(vals):
            if val > 0:
                ax.text(start[i] + val / 2, i, f"{val:.1f}",
                        fontsize=10.5 if val > 5 else 6.6, color=INK if col == "over_finished" else "white",
                        ha="center", va="center", weight="bold")
        start += vals
    ax.legend(loc="lower left", bbox_to_anchor=(-.016, 1.01), ncol=3, frameon=False)
    ax.text(1, 1.085, "占比（%）", transform=ax.transAxes, ha="right")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=BASE)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    for key, draw in [("rm", reward), ("online", online), ("budget", budget)]:
        chart = draw(args.src)
        chart.savefig(args.out / (key + ".png"), dpi=260)
        if args.pdf:
            chart.savefig(args.out / (key + ".pdf"))
        plt.close(chart)
