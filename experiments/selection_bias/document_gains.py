"""Plot the article-level eight-way selection gains, including every article."""
import csv
from statistics import mean

from matplotlib import pyplot as plt


def draw_document_gains(out, zh):
    with (out / "per_document.csv").open(encoding="utf8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["budget"] == "8" and row["metric"] == "expert_mean"
        ]
    if len(rows) != 100 or len({row["article_id"] for row in rows}) != len(rows):
        raise ValueError("Expected one eight-way expert comparison for each of 100 articles")

    gains = sorted(float(row["paired_gain"]) for row in rows)
    losses = [v for v in gains if v < 0]
    improvements = [v for v in gains if v > 0]
    n_ties = len(gains) - len(losses) - len(improvements)
    teal, brown, ink = "#00656D", "#A54C2B", "#1B2B35"
    fig, ax = plt.subplots(figsize=(146 / 25.4, 67 / 25.4))
    fig.subplots_adjust(left=.122, right=.973, top=.845, bottom=.213)
    ax.set_xlim(.1, len(gains) + .9)
    ax.set_ylim(min(-.1, min(gains)) - .16, max(.1, max(gains)) + .23)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8DFE2", linewidth=.55)
    ranks = range(1, len(gains) + 1)
    ax.bar(ranks, gains, width=.77, color=[brown if v < 0 else teal for v in gains],
           linewidth=0, zorder=3)
    ax.axhline(0, color=ink, linewidth=.85, zorder=4)
    ties = [i for i, gain in enumerate(gains, 1) if gain == 0]
    ax.scatter(ties, [0] * len(ties), marker="D", s=18,
               facecolor="white", edgecolor=ink, linewidth=.9, zorder=5)
    ax.set_xticks([1, 25, 50, 75, 100])
    ax.set_xlabel("新闻按分差从低到高排列" if zh else "Articles ordered by paired difference")
    ax.set_ylabel("专家综合分差（分）" if zh else "Expert score difference")
    ax.tick_params(length=0, pad=4)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)

    def signed(value):
        return f"{value:+.3f}".replace("-", "−")

    for group, label, english, color, x, y, align in (
        (losses, "低于随机", "below random", brown, .015, .94, "left"),
        (improvements, "高于随机", "above random", teal, .99, .27, "right"),
    ):
        if group:
            count, gain = len(group), signed(mean(group))
            text = (f"{count} 篇{label}\n组内平均 {gain} 分" if zh
                    else f"{count} {english}\nGroup mean {gain}")
            ax.text(x, y, text, transform=ax.transAxes, ha=align, va="top",
                    color=color, fontsize=8.4, linespacing=1.35)
    title = (f"八选一相对随机    全体均差 {signed(mean(gains))} 分" if zh else
             f"Best of eight vs. random    Mean difference {signed(mean(gains))}")
    ax.set_title(title, loc="left", fontsize=10, pad=10)
    if n_ties:
        ax.text(.99, .04, f"{n_ties} 篇持平" if zh else f"{n_ties} tied",
                transform=ax.transAxes, ha="right", fontsize=8, color=ink)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"document_gains.{ext}", dpi=300, facecolor="white",
                    metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {})
    plt.close(fig)
