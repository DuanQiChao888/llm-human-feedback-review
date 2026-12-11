"""Render the three conditional analyses, in Chinese, from the published CSVs."""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BLUE, RUST, INK, GRID = "#1c637e", "#ad542e", "#1e3039", "#d4e0e3"
SUBSETS = (("helpful", "有用性", BLUE), ("harmless", "无害性", RUST))


def read(directory, name):
    with (directory / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def init_font(custom):
    if custom:
        font_manager.fontManager.addfont(custom)
        return font_manager.FontProperties(fname=custom).get_name()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "DengXian", "PingFang SC"):
        if name in installed:
            return name
    raise SystemExit("Install Noto Sans CJK SC or pass --font path/to/chinese-font.ttf")


def minimal(ax, axis):
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(GRID)
    ax.tick_params(length=0, pad=5, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.8, alpha=.85)


def save(fig, path):
    for extension in (".pdf", ".png"):
        fig.savefig(path.with_suffix(extension), dpi=300, bbox_inches="tight", pad_inches=.12,
                    metadata={"CreationDate": None, "ModDate": None} if extension == ".pdf" else None)
    plt.close(fig)


def plot_length(directory):
    rows = read(directory, "length_bands")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.15), sharey=True)
    labels = ["1 至 <1.25 倍", "1.25 至 <1.5 倍", "1.5 至 <2 倍", "≥2 倍"]
    for ax, (key, name, color) in zip(axes, SUBSETS):
        points = [r for r in rows if r["subset"] == key]
        minimal(ax, "x")
        for i,r in enumerate(points):
            y=3-i
            estimate, low, high = [float(r[field])*100 for field in ("rate","ci95_low","ci95_high")]
            ax.hlines(y, low, high, color=color, lw=2)
            ax.plot(estimate, y, "o", ms=6.5, color=color)
            ax.text(estimate, y+.14, f"{estimate:.1f}%   n={int(r['n_pairs']):,}",
                    ha="center", va="bottom", fontsize=9, color=INK)
        ax.axvline(50,color="#7f8e96",linestyle=(0,(3,3)),linewidth=1)
        ax.set(xlim=(29,76),ylim=(-.37,3.64),xticks=[30,40,50,60,70],yticks=[3,2,1,0])
        ax.set_yticklabels(labels)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title(name, color=color, fontsize=13, pad=8)
    axes[0].set_ylabel("长回答 / 短回答的字符数比")
    fig.supxlabel("按长度选择与发布标签的吻合率", fontsize=11, y=.01)
    fig.subplots_adjust(wspace=.15,bottom=.17)
    save(fig, directory/"length_ratio")


def plot_votes(directory):
    rows = read(directory, "aggregation_cells")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.45))
    colors = LinearSegmentedColormap.from_list("counts", ["#f1f5f5", "#9fc9cc", "#205c70"])
    labels = ["回答一", "平局", "回答二"]
    for ax, (key, name) in zip(axes, (("majority","按人数多数"),("intensity_sum","按强度总和"))):
        section = [r for r in rows if r["method"] == key]
        grid = np.zeros((3,3),dtype=int)
        for r in section:
            grid[int(r["published"])+1,int(r["recomputed"])+1] = int(r["pairs"])
        ax.imshow(grid,cmap=colors,vmin=0,vmax=190)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), [f"{label}  ({total})" for label,total in zip(labels, grid.sum(axis=1))])
        ax.set_title(name, pad=10, fontsize=13)
        ax.tick_params(length=0,pad=5)
        ax.set_xticks(np.arange(-.5,3),minor=True);ax.set_yticks(np.arange(-.5,3),minor=True)
        ax.grid(which="minor",color="white",linewidth=2);ax.tick_params(which="minor",length=0)
        for i in range(3):
            for j in range(3):
                count=grid[i,j]
                ax.text(j,i,str(count),ha="center",va="center",fontsize=15,
                        color="white" if count>110 else INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("发布标签（题数）")
    axes[1].tick_params(labelleft=False)
    fig.supxlabel("重算后的标签",fontsize=11,y=.015)
    fig.subplots_adjust(wspace=.13,bottom=.17)
    save(fig,directory/"aggregation_rules")


def plot_margin(directory):
    rows = read(directory,"reward_quartiles")
    fig, ax = plt.subplots(figsize=(7,3.6))
    minimal(ax,"y")
    ax.set_xlim(.64,4.35)
    ax.set_ylim(19,89)
    ax.axhline(50, color="#7f8e96", lw=1, linestyle=(0,(3,3)))
    for idx,(key,name,color) in enumerate(SUBSETS):
        subset=[r for r in rows if r["subset"]==key]
        x=np.arange(1,5)+(idx-.5)*.13
        rates,lows,highs=[[100*float(r[col]) for r in subset] for col in ("rate","ci95_low","ci95_high")]
        ax.errorbar(x,rates,yerr=[np.subtract(rates,lows),np.subtract(highs,rates)],fmt="o-",
                    color=color,elinewidth=1.05,capsize=2.8,lw=1.6,ms=5.8,label=name)
        for xx,yy,lo,hi in zip(x,rates,lows,highs):
            dy=(hi+1.2) if idx==0 else (lo-1.2)
            ax.text(xx,dy,f"{yy:.1f}%",ha="center",va="bottom" if idx==0 else "top",
                    color=color,fontsize=9)
    ax.set_xticks([1,2,3,4],["Q1（最小）","Q2","Q3","Q4（最大）"])
    ax.set_yticks([20,30,40,50,60,70,80])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_ylabel("奖励模型与发布标签的吻合率")
    ax.set_xlabel("任务内绝对分差的四分位组（每组 64 对）",labelpad=8)
    ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=10)
    save(fig,directory/"reward_margin")


def plot_coverage(directory):
    rows = read(directory,"reward_coverage")
    fig, ax = plt.subplots(figsize=(7,3.35))
    minimal(ax,"y")
    x=np.arange(len(rows))
    for key, label, color in [*SUBSETS, ("pooled","等量合并","#52636b")]:
        y=[100*float(r[key+"_rate"]) for r in rows]
        ax.plot(x,y,color=color,lw=1.6,ls="--" if key=="pooled" else "-",
                marker="s" if key=="pooled" else "o",ms=5.3,label=label)
        for pos,val in zip(x,y):
            ax.annotate(f"{val:.1f}%",(pos,val),xytext=(0,-13 if key=="harmless" else 5),
                        textcoords="offset points",ha="center",color=color,fontsize=9)
    ax.set_xlim(-.25,3.25)
    ax.set_ylim(30,80)
    ax.set_yticks([30,40,50,60,70,80])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xticks(x,["100%（256）","75%（192）","50%（128）","25%（64）"])
    ax.set_xlabel("各任务保留的回答对比例（对数）",labelpad=8)
    ax.set_ylabel("奖励模型与发布标签的吻合率")
    ax.legend(loc="upper left",ncol=3,frameon=False,fontsize=9)
    save(fig,directory/"reward_coverage")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results"/"extended")
    parser.add_argument("--font",type=Path)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":init_font(args.font),"font.size":10,"text.color":INK,
                         "axes.labelcolor":INK,"axes.titlecolor":INK,"pdf.fonttype":42,
                         "xtick.color":INK,"ytick.color":INK,"axes.unicode_minus":False})
    plot_length(args.directory)
    plot_votes(args.directory)
    plot_margin(args.directory)
    plot_coverage(args.directory)


if __name__=="__main__":
    main()
