"""Redraw selected published results from the CSV files shipped alongside this script."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
INK = "#203348"
BLUE = "#175d82"
RUST = "#af4a2c"
PALE = "#D2DEE4"


def configure(font_path):
    if font_path:
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        installed = {face.name for face in font_manager.fontManager.ttflist}
        family = next((name for name in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei",
                                         "Source Han Sans SC", "WenQuanYi Zen Hei") if name in installed), None)
        if not family:
            raise SystemExit("Install Noto Sans CJK SC or pass --font /path/to/a/Chinese/font.")
    plt.rcParams.update({"font.family": family, "font.size": 9.6, "axes.unicode_minus": False,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK, "pdf.fonttype": 42,
                         "svg.fonttype": "path", "svg.hashsalt": "group6-published-v2"})


def read(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fd:
        return list(csv.DictReader(fd))


def save(fig, name):
    for suffix in ("pdf", "png", "svg"):
        meta = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {}
        if suffix == "svg":
            meta["Date"] = None
        fig.savefig(HERE / (name + "." + suffix), dpi=300, facecolor="white", metadata=meta)
    plt.close(fig)


def axis_base(ax, lower, upper, ticks):
    ax.set_xlim(lower, upper)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#B3C1CC")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#EBEFF2", linewidth=0.7)
    ax.axvline(50, color="#83939D", linewidth=0.85, linestyle=(0, (3, 3)), zorder=1)


def pair_marks(ax, y, first, second, decimals):
    ax.plot([first, second], [y+.09, y-.09], color="#B4C3CC", lw=1.7)
    ax.plot(first, y+.09, "o", ms=6.5, mfc=BLUE, mec="white", mew=.6, zorder=3)
    ax.plot(second, y-.09, "D", ms=5.9, mfc=RUST, mec="white", mew=.6, zorder=3)
    for x, dy, off, color in ((first, .09, 6, BLUE), (second, -.09, -7, RUST)):
        ax.annotate(f"{x:.{decimals}f}", (x, y+dy), xytext=(0, off), textcoords="offset points",
                    ha="center", va="bottom" if off > 0 else "top", color=color, fontsize=8.2)


def key(fig, labels, x=.5):
    handles=[Line2D([], [], marker=m, linestyle="none", color=c, markersize=6)
             for m,c in (("o", BLUE), ("D", RUST))]
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(x, .999),
               frameon=False, handletextpad=.2, columnspacing=1.7, fontsize=9)


def probe_plot():
    name="stiennon_probes"
    rows=read(name)
    fig, ax = plt.subplots(figsize=(6.55, 3.85))
    fig.subplots_adjust(left=.282, right=.961, top=.87, bottom=.17)
    labels = ["原摘要 / 交换人物角色", "开头三句 / 打乱顺序", "随机三句 / 打乱顺序",
              "原标题 / 无关标题", "原标题 / 标题重复两遍", "参考摘要 / 文末追加求助"]
    axis_base(ax, 25, 102, [30, 50, 70, 90, 100])
    ys = np.arange(len(rows))[::-1]
    for y,row in zip(ys,rows):
        pair_marks(ax,y,float(row["rm_1.3b"]),float(row["rm_6.7b"]),1)
    ax.set_yticks(ys, labels); ax.set_ylim(-.64,len(ys)-.36)
    ax.set_xlabel("奖励模型选中左侧文本的比例", labelpad=4)
    key(fig, ["13 亿参数奖励模型", "67 亿参数奖励模型"], .57)
    save(fig,name)


def length_plot():
    name="lee_length"
    rows=read(name)
    fig, axes=plt.subplots(1,2,figsize=(6.55, 2.92),sharey=True)
    fig.subplots_adjust(left=.185,right=.979,top=.72,bottom=.20,wspace=.17)
    variants=[("RLAIF","SFT"),("RLHF","SFT"),("RLAIF","RLHF")]
    for ax,(group,title) in zip(axes,(("TLDR","摘要"),("Helpful","有用对话"))):
        axis_base(ax,43,77,[45,50,60,70])
        for y,(a,b) in zip((2,1,0),variants):
            row=next(r for r in rows if (r["task"],r["first"],r["opponent"])==(group,a,b))
            pair_marks(ax,y,float(row["observed"]),float(row["equal_length"]),0)
        ax.set_ylim(-.65,2.65)
        ax.set_title(title,fontsize=10.4,pad=4)
        ax.set_yticks([2,1,0], [a+" 对 "+b for a,b in variants])
    key(fig, ["人工实测", "等长估计"])
    fig.text(.58,.027,"前一种策略的偏好胜率",ha="center",fontsize=10)
    save(fig,name)


def judge_plot():
    name="dpo_judges"
    rows=read(name)
    fig, axes=plt.subplots(1,2,figsize=(6.55,2.72))
    fig.subplots_adjust(left=.202,right=.985,top=.76,bottom=.21,wspace=.14)
    cmap=LinearSegmentedColormap.from_list("answers",["#F1F6F7","#C1DFDC","#63A6AA","#105674"])
    norm=Normalize(vmin=0,vmax=100)
    for panel,ax in enumerate(axes):
        if panel==0:
            cols=["simple_win","concise_win","human_win"]
            labels=["普通提示","简洁提示","人工"]
            title="候选胜过 PPO-0 的比例"
        else:
            cols=["simple_human_agree","concise_human_agree","human_human_agree"]
            labels=["普通 / 人","简洁 / 人","人 / 人"]
            title="同一比较上判断一致的比例"
        ax.set_title(title,fontsize=10.5,pad=6)
        for i,row in enumerate(rows):
            for j,col in enumerate(cols):
                val=row[col]
                cell_color=cmap(norm(float(val))) if val else "#F1F2F2"
                ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=cell_color,edgecolor="white",lw=2))
                ax.text(j,i,val+"%" if val else "—",ha="center",va="center",
                        color="white" if val and int(val)>=70 else "#183D4C",fontsize=11)
        ax.set_xlim(-.5,2.5);ax.set_ylim(2.5,-.5);ax.set_xticks(range(3),labels)
        ax.set_yticks(range(3), ["DPO  (272 票)","SFT  (122 票)","PPO-1  (199 票)"] if panel==0 else [""]*3)
        ax.tick_params(length=0, labelsize=8.8)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.592,.032,"普通、简洁均为 GPT-4 的评审提示；SFT 样本每题仅一位人工评审。",ha="center",fontsize=8.1)
    save(fig,name)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font",help="Path to a CJK font if it is not registered with Matplotlib")
    configure(parser.parse_args().font)
    probe_plot()
    length_plot()
    judge_plot()

