"""Draw the HelpSteer2 measurement comparisons from their released CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/paper_reproduction"
WIDTH = 146 / 25.4
INK = "#21343D"
MUTED = "#44565E"
TEAL = "#00676C"
ORANGE = "#954F25"
GRID = "#D9E0E1"


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=360, facecolor="white")
    plt.close(fig)


def cell_ink(rgb):
    # Choose the higher-contrast text colour against the actual cell fill.
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
              for v in to_rgb(rgb)]
    luminance = np.dot(linear, (0.2126, 0.7152, 0.0722))
    return "white" if (1.05 / (luminance + 0.05)) > ((luminance + 0.05) / 0.05) else "black"


def preference_heatmap():
    cells = {(int(r["delta_helpfulness"]), int(r["preference"])): int(r["pairs"])
             for r in read("heatmap")}
    deltas = range(4, -5, -1)
    preferences = range(-3, 4)
    counts = np.array([[cells[d, p] for p in preferences] for d in deltas])
    total = counts.sum()
    percentages = 100 * counts / total
    colours = LinearSegmentedColormap.from_list("joint_share",
        ["#F2F6F4", "#C4DCD8", "#5FA09A", "#0A565B", "#073944"])
    fig = plt.figure(figsize=(WIDTH, 3.23))
    matrix = fig.add_axes([.116, .184, .475, .675])
    img = matrix.imshow(percentages, aspect="auto", cmap=colours, vmin=0, vmax=15,
                        interpolation="nearest")
    for i, j in np.ndindex(counts.shape):
        count, percent = counts[i, j], percentages[i, j]
        number = "0" if count == 0 else ("<0.05" if percent < .05 else f"{percent:.1f}")
        matrix.text(j, i, number, ha="center", va="center", fontsize=7.0,
                    color=cell_ink(img.cmap(img.norm(percent))))
    matrix.set_xticks(range(7), ["−3", "−2", "−1", "平局", "+1", "+2", "+3"])
    matrix.set_yticks(range(9), [f"{d:+d}".replace("-", "−") if d else "同分" for d in deltas])
    matrix.set_xlabel("成对偏好强度（负值选 A，正值选 B）", fontsize=8, labelpad=4)
    matrix.set_ylabel("有用性分差（B − A）", fontsize=8, labelpad=3)
    matrix.set_xticks(np.arange(.5, 6.6), minor=True)
    matrix.set_yticks(np.arange(.5, 8.6), minor=True)
    matrix.grid(which="minor", color="white", lw=.6)
    matrix.tick_params(which="both", length=0, pad=3, labelsize=7.2)
    for spine in matrix.spines.values():
        spine.set_visible(False)
    matrix.add_patch(Rectangle((-.49, 3.52), 6.98, .96, facecolor="none",
                               edgecolor=INK, linewidth=1.05))
    fig.text(.116, .94, "A   全部回答对", color=INK, weight="bold", fontsize=10)
    fig.text(.116, .882, f"占 {total:,} 对的比例（%）", color=MUTED, fontsize=8)

    equal = [cells[0, value] for value in preferences]
    outcomes = np.array([sum(equal[:3]), equal[3], sum(equal[4:])])
    subset = outcomes.sum()
    rates = 100 * outcomes / subset
    fig.text(.656, .94, "B   有用性同分", color=INK, weight="bold", fontsize=10)
    fig.text(.656, .882, f"框中 {subset:,} 对的直接偏好", color=MUTED, fontsize=8)
    detail = fig.add_axes([.658, .253, .328, .552])
    detail.set_xlim(0, 100)
    for row, (label, n, pct) in enumerate(zip(("选 A", "平局", "选 B"), outcomes, rates)):
        y = 2 - row
        detail.text(0, y+.17, label, ha="left", va="bottom", fontsize=8.1, color=INK)
        detail.text(100, y+.17, f"{n:,} 对  ·  {pct:.1f}%", ha="right", va="bottom",
                    fontsize=7.7, color=INK)
        detail.barh(y-.04, 100, height=.16, color="#E8EEEC")
        detail.barh(y-.04, pct, height=.16, color="#74868A" if row == 1 else TEAL)
    detail.set_ylim(-.35, 2.59)
    detail.set_axis_off()
    with_winner = outcomes[0] + outcomes[2]
    fig.text(.656, .174, f"分出胜负   {100*with_winner/subset:.2f}%",
             fontsize=9.0, weight="bold", color=INK)
    fig.text(.656, .103, f"{with_winner:,} / {subset:,} 对", fontsize=8, color=MUTED)
    fig.text(.116, .028, "0 表示无记录，<0.05 表示有记录且占比低于 0.05%。",
             fontsize=7.2, color=MUTED)
    save(fig, "joined_heatmap")


def attribute_correlations():
    raw = read("attributes")
    rows = {(r["split"], r["attribute"]): r for r in raw}
    attributes = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]
    labels = ["有用性", "正确性", "连贯性", "复杂程度", "详略程度"]
    fig = plt.figure(figsize=(WIDTH, 2.38))
    ax = fig.add_axes([.132, .215, .503, .633])
    ax.set(xlim=(-.025, 1.025), ylim=(4.55, -.55),
           xticks=(0, .25, .5, .75, 1), yticks=range(5), yticklabels=labels)
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("与偏好强度的 Pearson 相关系数", fontsize=8.3, labelpad=3)
    ax.grid(axis="x", lw=.6, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=8, pad=3)
    fig.text(.132, .935, "属性评分差与直接偏好", fontsize=10, weight="bold", color=INK)
    for split, symbol, word, x, offset, color in [
        ("train", "o", "训练", .754, -.14, TEAL),
        ("val", "D", "验证", .917, .14, ORANGE),
    ]:
        count = int(rows[split, attributes[0]]["n"])
        fig.text(x, .948, word, ha="center", va="center", fontsize=8.5, weight="bold", color=INK)
        fig.text(x, .889, f"{count:,} 对", ha="center", va="center", fontsize=7.4, color=MUTED)
        fig.add_artist(plt.Line2D([x-.042], [.948], transform=fig.transFigure, ls="none",
                                 marker=symbol, ms=4.3, mec=color,
                                 mfc=color if split == "train" else "white"))
        values = [float(rows[split, a]["pearson"]) for a in attributes]
        ax.scatter(values, np.arange(5) + offset, zorder=3, marker=symbol, s=23, lw=1,
                   edgecolor=color, facecolor=color if split == "train" else "white")
        for i, value in enumerate(values):
            ax.text(x, i, f"{value:.3f}", ha="center", va="center", color=INK,
                    fontsize=8.3, transform=matplotlib.transforms.blended_transform_factory(
                        fig.transFigure, ax.transData))
    save(fig, "attribute_correlations")


def main():
    available = {f.name for f in fontManager.ttflist}
    choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "WenQuanYi Zen Hei")
    font = next((f for f in choices if f in available), None)
    if font is None:
        raise SystemExit("Install a Simplified Chinese typeface, e.g. Noto Sans CJK SC.")
    with plt.rc_context({"font.family": [font, "DejaVu Sans"], "font.size": 8.5,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "pdf.fonttype": 42, "axes.unicode_minus": False}):
        preference_heatmap()
        attribute_correlations()


if __name__ == "__main__":
    main()
