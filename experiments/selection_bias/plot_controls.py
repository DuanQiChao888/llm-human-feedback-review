"""Draw expert-score comparisons and the fixed-budget system exclusion analysis."""
import argparse
import csv

from pathlib import Path

from plot import DEFAULT_OUT, WIDTH_MM, ACCENT, RULE, SLATE, export, figure_style, plt, signed
from matplotlib.ticker import FuncFormatter

RUST = "#AA4827"
MODELS = (("gpt2", "GPT-2", RUST, "s"), ("deberta", "DeBERTa", ACCENT, "o"))


def read(file):
    with file.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def style(axis, orientation):
    axis.tick_params(length=0, pad=4, labelsize=8)
    axis.grid(axis=orientation, lw=.55, color=RULE)
    if orientation == "y":
        axis.axhline(0, lw=.8, color=SLATE)
    else:
        axis.axvline(0, lw=.8, color=SLATE)
        axis.spines["bottom"].set_visible(False)


def controls(out, zh):
    root = out / "scorer_transfer"
    summary = {(r["selector"], int(r["budget"])):r for r in read(root / "summary.csv")
               if r["metric"] == "expert_mean"}
    pairs = [r for r in read(root / "paired.csv") if r["metric"] == "expert_mean"
             and r["budget"] == "8" and r["left"] == "deberta"]
    labels = {"gpt2":"GPT-2", "deberta_swap":"错配正文" if zh else "Swapped article",
              "deberta_blank":"无正文" if zh else "No article"}
    if len(pairs) != 3 or {r["right"] for r in pairs} != labels.keys():
        raise ValueError("Missing paired controls")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_MM/25.4, 74/25.4))
    fig.subplots_adjust(left=.091, right=.972, top=.81, bottom=.225, wspace=.36)
    style(a, "y")
    a.set_title("相对随机的专家分差" if zh else "Gain vs. random", loc="left")
    for key, name, color, marker in MODELS:
        rows = [summary[key, n] for n in (1, 2, 4, 8)]
        y = [float(r["paired_gain"]) for r in rows]
        lo = [m - float(r["gain_low"]) for m,r in zip(y,rows)]
        hi = [float(r["gain_high"]) - m for m,r in zip(y,rows)]
        a.errorbar(range(4), y, yerr=[lo,hi], color=color, lw=1.55, capsize=2.8,
                   elinewidth=.9, marker=marker, ms=4, mfc="white", label=name)
    a.set(xticks=range(4), xticklabels=["1","2","4","8"], xlim=(-.18,3.22),
          yticks=[-.4,-.2,0,.2,.4], ylim=(-.4,.42))
    a.set_xlabel("候选数 N" if zh else "Candidates (N)", labelpad=4)
    fig.legend(loc="lower left", bbox_to_anchor=(.045,-.004), ncol=2, frameon=False,
               columnspacing=1.25, handlelength=1.45, fontsize=8)
    style(b, "x")
    b.set_title("八选一的配对差" if zh else "Paired gaps at N = 8", loc="left")
    b.set(xlim=(-.16,.71), xticks=[0,.2,.4,.6], yticks=[], ylim=(-.37,2.64))
    for r in pairs:
        y = 2 - list(labels).index(r["right"])
        value, lo, hi = (float(r[name]) for name in ("delta","low","high"))
        b.text(.012, y+.265, labels[r["right"]], fontweight="bold", fontsize=8.1,
               transform=b.get_yaxis_transform(), bbox=dict(fc="white", ec="none", pad=.25))
        b.text(.988, y+.265, signed(value), ha="right", fontsize=8.3, color=ACCENT,
               transform=b.get_yaxis_transform(), bbox=dict(fc="white", ec="none", pad=.25))
        b.errorbar(value, y, xerr=[[value-lo],[hi-value]], marker="o", ms=4,
                   color=ACCENT, elinewidth=1.3, capsize=2.5)
    b.set_xlabel("DeBERTa 原文 − 对照（分）" if zh else "DeBERTa − control", labelpad=4)
    fig.text(.97,.043,"配对 95% 区间" if zh else "Paired 95% CI", ha="right", fontsize=8, color=SLATE)
    export(fig,out,"scorer_controls")


def influence(out, zh):
    rows = {(r["selector"],r["removed"]):r for r in read(out/"system_sensitivity.csv")
            if r["budget"] == "7" and r["metric"] == "expert_mean" and r["removed"] != "none"}
    names = sorted({k[1] for k in rows}, key=lambda s: int(s[1:]))
    if len(names) != 16:
        raise ValueError("Incomplete exclusion analysis")
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(WIDTH_MM/25.4, 108/25.4))
    fig.subplots_adjust(left=.105, right=.978, top=.90, bottom=.145, wspace=.095)
    for a, (key, label, color, marker) in zip(axes,MODELS):
        style(a, "x")
        a.set_title(label, loc="center", color=color, pad=6)
        a.set(xlim=(-.18,.286), xticks=[-.1,0,.1,.2], yticks=list(range(len(names))),
              yticklabels=names, ylim=(len(names)-.47,-.64))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x)<1e-9 else f"{x:+.1f}".replace("-", "−")))
        for i,s in enumerate(names):
            row = rows[key,s]
            delta, lo, hi = [float(row[k]) for k in ("change","simultaneous_low","simultaneous_high")]
            active = lo > 0 or hi < 0
            shade = color if active else "#809098"
            a.errorbar(delta, i, xerr=[[delta-lo],[hi-delta]], lw=1.35 if active else .95,
                       color=shade, fmt=marker, ms=4 if active else 3.2,
                       mfc=shade if active else "white", mew=.95, capsize=1.9)
            if active:
                a.text(.03 if delta>0 else .96,i,signed(delta),ha="left" if delta>0 else "right",
                       transform=a.get_yaxis_transform(),va="center",color=shade,fontsize=8,weight="bold",
                       bbox=dict(fc="white", ec="none", pad=.5))
    fig.supxlabel("剔除单一系统前后的专家分差变化（分）" if zh else
                  "Change in expert gain after dropping one system",x=.53,y=.024,fontsize=8.5)
    export(fig,out,"system_influence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    output = parser.parse_args().out
    font, rc = figure_style()
    with plt.rc_context(rc):
        controls(output, bool(font))
        influence(output, bool(font))
