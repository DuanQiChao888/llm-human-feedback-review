"""Plot matched summaries under two rating panels and two article contexts."""

import argparse
import csv
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from plot import BUDGETS, DEFAULT_OUT, RULE, SLATE, WIDTH_MM, export, figure_style, plt

TEAL, RUST, BLUE, GREY = "#006D70", "#B74D29", "#305E94", "#596C77"


def records(directory, table, **match):
    path = directory / "scorer_transfer" / (table + ".csv")
    with path.open(encoding="utf-8", newline="") as file:
        return [r for r in csv.DictReader(file) if all(r[k] == v for k, v in match.items())]


def axes_pair():
    fig, pair = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, 72 / 25.4))
    fig.subplots_adjust(left=.093, right=.962, top=.818, bottom=.202, wspace=.36)
    return fig, pair


def trace(ax, series, color, marker, end, below=False, offset=0.0):
    xs = [i + offset for i in range(len(series))]
    mid, low, high = zip(*series)
    ax.axhline(0, color=SLATE, lw=.7, dashes=(3, 3))
    ax.grid(axis="y", color=RULE, lw=.55)
    ax.errorbar(xs, mid, yerr=([m-l for m, l in zip(mid, low)],
                               [h-m for m, h in zip(mid, high)]),
                fmt=marker + "-", markersize=4.2, lw=1.35, elinewidth=.98,
                capsize=2.7, color=color, zorder=3)
    ax.set_xlim(-.25, 3.28)
    ax.set_xticks(range(len(BUDGETS)), [str(n) for n in BUDGETS])
    ax.annotate(end, xy=(xs[-1], low[-1] if below else high[-1]),
                xytext=(0, -4 if below else 4), textcoords="offset points",
                ha="center", va="top" if below else "bottom",
                weight="bold", color=color, fontsize=8.2)


def panel_comparison(out, zh):
    fig, (a, b) = axes_pair()
    a.set_title("两种评分器的选答分差" if zh else "Rating gap by panel")
    a.set_xlabel("候选数 N" if zh else "Candidates N", labelpad=2.5)
    a.set_ylim(-.29, .82)
    a.set_yticks([-.2, 0, .2, .4, .6])
    for metric, color, marker, offset, flag in (
        ("expert_mean", TEAL, "o", -.034, False), ("crowd_mean", RUST, "D", .034, True)
    ):
        rows = records(out, "paired", left="deberta", right="gpt2", metric=metric)
        points = [(float(r["delta"]), float(r["low"]), float(r["high"])) for r in rows]
        last = Decimal(rows[-1]["delta"]).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
        trace(a, points, color, marker, f"{last:+.3f}", flag, offset)
    a.text(.035, .975, "● 专家" if zh else "● Experts", transform=a.transAxes,
           fontsize=8, weight="bold", color=TEAL, va="top", bbox=dict(fc="white", ec="none", pad=.5))
    a.text(.035, .832, "◆ 众包" if zh else "◆ Crowd", transform=a.transAxes,
           fontsize=8, weight="bold", color=RUST, va="top", bbox=dict(fc="white", ec="none", pad=.5))

    rows = records(out, "panel_directions", left="deberta", right="gpt2")
    pair = [r for r in rows if r["direction"] != "same_summary"]
    b.set_title(("八选一的逐篇分差" if zh else "Distinct picks at N = 8") + f"  (n = {len(pair)})")
    b.set_xlim(-2.1, 3.1)
    b.set_ylim(-2.6, 2.7)
    b.set_xticks([-2, -1, 0, 1, 2, 3])
    b.set_yticks([-2, -1, 0, 1, 2])
    b.spines["bottom"].set_visible(False)
    b.axhline(0, color=SLATE, lw=.8, zorder=1)
    b.axvline(0, color=SLATE, lw=.8, zorder=1)
    b.set_xlabel("专家分差" if zh else "Expert gap", labelpad=2.5)
    b.set_ylabel("众包分差" if zh else "Crowd gap", labelpad=1.2)
    b.grid(color=RULE, lw=.42)
    for key, color, shape in (("agree", TEAL, "o"), ("oppose", RUST, "D"), ("rating_tie", GREY, "s")):
        points = Counter((float(r["expert_gap"]), float(r["crowd_gap"]))
                         for r in pair if r["direction"] == key)
        for (x, y), n in points.items():
            b.scatter(x, y, s=15*n, marker=shape, c=color, linewidths=.37,
                      edgecolors="white", alpha=.92, zorder=3)
    for sx in (-1, 1):
        for sy in (-1, 1):
            n = sum(sx*float(r["expert_gap"]) > 0 and sy*float(r["crowd_gap"]) > 0 for r in pair)
            b.text(.055 if sx < 0 else .957, .953 if sy > 0 else .044, str(n),
                   color=TEAL if sx == sy else RUST, size=8.6, weight="bold",
                   transform=b.transAxes, ha="left" if sx < 0 else "right",
                   va="top" if sy > 0 else "bottom",
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
    for ax in (a, b):
        ax.tick_params(length=0, labelsize=8, pad=3)
    export(fig, out, "panel_comparison")


def context_budget(out, zh):
    fig, axes = axes_pair()
    for i, (key, color, marker) in enumerate((("switch_rate", BLUE, "o"), ("expert_gap", TEAL, "D"))):
        ax = axes[i]
        rows = records(out, "context_budget", metric=key, budget_from="1")
        assert [int(r["budget_to"]) for r in rows] == list(BUDGETS[1:])
        # With just one summary there is no selection and both contrasts are zero.
        points = [(0., 0., 0.)] + [(float(r["delta"]), float(r["low"]), float(r["high"])) for r in rows]
        ax.set_title((("改选率", "专家评分差") if zh else ("Choice changes", "Expert rating gap"))[i])
        ax.set_xlabel("候选数 N" if zh else "Candidates N", labelpad=2.5)
        if i == 0:
            ax.set_yticks([0, .2, .4, .6, .8], ["0", "20%", "40%", "60%", "80%"])
            ax.set_ylim(-.052, .97)
            end = f"{points[-1][0]:.1%}"
        else:
            ax.set_yticks([-.05, 0, .05, .1, .15])
            ax.set_ylim(-.065, .20)
            end = f"{points[-1][0]:+.3f}"
        trace(ax, points, color, marker, end)
        ax.tick_params(length=0, labelsize=8, pad=3)
    export(fig, out, "context_budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    output = parser.parse_args().out
    font, style = figure_style()
    with plt.rc_context(style):
        panel_comparison(output, bool(font))
        context_budget(output, bool(font))
