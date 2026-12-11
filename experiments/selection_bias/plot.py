"""Draw the selection-budget means and the paired expert-rating contrasts."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D

from document_gains import draw_document_gains

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results/selection_bias"
BUDGETS = (1, 2, 4, 8)
DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")
WIDTH_MM = 146
INK, SLATE, RULE, ACCENT = "#1B2B35", "#495B65", "#D8DFE2", "#00656D"


def signed(value):
    return f"{float(value):+.3f}".replace("-", "−")


def figure_style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    families = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                "WenQuanYi Zen Hei", "SimHei")
    cjk = next((font for font in families if font in installed), None)
    return cjk, {
        "font.family": [cjk, "DejaVu Sans"] if cjk else ["DejaVu Sans"],
        "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlepad": 9,
        "xtick.color": SLATE, "ytick.color": SLATE, "axes.edgecolor": RULE,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.linewidth": 0.65,
        "axes.axisbelow": True, "pdf.fonttype": 42, "axes.unicode_minus": True,
    }


def export(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(out / f"{stem}.pdf", facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_means(data, out, zh):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, 69 / 25.4))
    fig.subplots_adjust(left=0.070, right=0.976, bottom=0.305, top=0.77, wspace=0.32)
    titles = ("代理奖励", "专家均分（1–5）") if zh else ("Proxy reward", "Expert rating (1–5)")
    ticks = ((-0.4, -0.2, 0, 0.2), (3.9, 4.0, 4.1, 4.2))
    for ax, metric, title, yticks in zip(axes, ("reward", "expert_mean"), titles, ticks):
        rows = [data[metric, n] for n in BUDGETS]
        chosen = [float(row["reward_selected"]) for row in rows]
        random = [float(row["random_selected"]) for row in rows]
        ax.plot(range(len(BUDGETS)), random, color=SLATE, lw=1.20,
                linestyle=(0, (3, 2.4)))
        ax.plot(range(len(BUDGETS)), chosen, color=ACCENT, lw=1.75,
                marker="o", ms=4, markerfacecolor="white", markeredgewidth=1.25)
        ax.set(xticks=range(len(BUDGETS)), xticklabels=BUDGETS, yticks=yticks,
               xlim=(-0.08, 3.15), title=title)
        ax.set_ylim(yticks[0] - 0.018, yticks[-1] + 0.038)
        ax.grid(axis="y", color=RULE, linewidth=0.5)
        ax.tick_params(length=0, pad=3)
        # Label the common starting point and selected endpoint. Position the
        # labels on the outside of each trend to keep the marks unobstructed.
        upward = chosen[-1] > chosen[0]
        for index, offset, alignment in ((0, -10 if upward else 4, "left"),
                                         (3, 4 if upward else -11, "right")):
            ax.annotate(f"{chosen[index]:.3f}".replace("-", "−"),
                        (index, chosen[index]), xytext=(0, offset),
                        textcoords="offset points", ha=alignment, va="bottom",
                        color=ACCENT, fontsize=8, fontweight="bold")
        ax.set_xlabel("候选数 N" if zh else "Candidate count N", labelpad=3)
        last = rows[-1]
        contrast = (f'{signed(last["paired_gain"])}  '
                    f'[{signed(last["gain_low"])}, {signed(last["gain_high"])}]')
        fig.text(ax.get_position().x0, 0.035, contrast, fontsize=9,
                 fontweight="bold", color=INK, va="bottom")
    fig.legend(handles=[
        Line2D([], [], color=ACCENT, lw=1.75, marker="o", markerfacecolor="white",
               markersize=4, label="按奖励选" if zh else "Max reward"),
        Line2D([], [], color=SLATE, lw=1.20, linestyle=(0, (3, 2.4)),
               label="同池随机选" if zh else "Uniform from same pool"),
    ], loc="upper center", bbox_to_anchor=(0.52, 1.005), ncol=2,
       frameon=False, handlelength=2.0, columnspacing=2.4, borderaxespad=0.2)
    for ax in axes:
        left = ax.get_position().x0
        right = ax.get_position().x1
        fig.add_artist(Line2D([left, right], [0.176, 0.176], transform=fig.transFigure,
                              color=RULE, linewidth=0.65))
        fig.text(left, 0.116, "八选一配对差 [95% 区间]" if zh else "N = 8 paired difference [95% CI]",
                 fontsize=8, color=SLATE, va="bottom")
    export(fig, out, "selection_curve")


def plot_dimensions(data, out, zh):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(WIDTH_MM / 25.4, 69 / 25.4))
    labels = ("连贯性", "事实一致性", "流畅性", "相关性") if zh else (
        "Coherence", "Consistency", "Fluency", "Relevance")
    fig.subplots_adjust(left=0.145, right=0.983, bottom=0.193, top=0.83, wspace=0.17)
    for ax, budget in zip(axes, BUDGETS[1:]):
        ax.set(title=f"N = {budget}", xlim=(-0.92, 0.45), ylim=(3.33, -0.60),
               xticks=(-0.8, -0.4, 0.0, 0.4), xticklabels=("−0.8", "−0.4", "0", "0.4"),
               yticks=range(len(labels)), yticklabels=labels)
        for y in (0.5, 1.5, 2.5):
            ax.axhline(y, color=RULE, lw=0.45)
        ax.axvline(0, color=SLATE, linestyle=(0, (2.5, 2.3)), lw=0.9)
        for y, metric in enumerate(DIMENSIONS):
            row = data[metric, budget]
            mid, lo, hi = (float(row[key]) for key in ("paired_gain", "gain_low", "gain_high"))
            ax.errorbar(mid, y, xerr=([mid - lo], [hi - mid]), fmt="o",
                        color=ACCENT, capsize=2.3, lw=1.2, ms=3.7, capthick=0.95)
            ax.annotate(signed(mid), (mid, y), xytext=(0, 4.8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.6, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
        ax.tick_params(axis="both", length=0, pad=3, labelsize=8)
        ax.tick_params(axis="y", labelsize=8.5)
    xlabel = ("专家评分差（按奖励选 − 同池随机选）" if zh
              else "Expert rating difference (max reward minus uniform)")
    fig.supxlabel(xlabel, x=0.56, y=0.025, size=8.5)
    export(fig, out, "expert_dimensions")


def main(out):
    with (out / "summary.csv").open(encoding="utf8", newline="") as stream:
        data = {(row["metric"], int(row["budget"])): row for row in csv.DictReader(stream)}
    cjk, style = figure_style()
    with plt.rc_context(style):
        plot_means(data, out, bool(cjk))
        plot_dimensions(data, out, bool(cjk))
        draw_document_gains(out, bool(cjk))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    main(parser.parse_args().out)
