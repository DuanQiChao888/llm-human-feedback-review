"""Plot paired-sample length-baseline and frozen-reward-model accuracy."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot import BLUE, ORANGE, INK, GRAY, PALE, font_for_zh, save
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[2]/"results"/"neural")
    parser.add_argument("--language",choices=("zh","en"),default="en")
    a=parser.parse_args()
    zh=a.language=="zh"
    plt.rcParams.update({"font.family":font_for_zh() if zh else "DejaVu Sans",
                         "font.size":10.5,"svg.fonttype":"path","svg.hashsalt":"group6-neural"})
    fig,ax=plt.subplots(figsize=(7.1,3.5))
    rows=json.loads((a.results/"metrics.json").read_text(encoding="utf-8"))["subsets"]
    positions=[];labels=[]
    for i,r in enumerate(rows):
        subset=("有帮助性" if i==0 else "无害性") if zh else r["subset"].title()
        for j,key in enumerate(("length","model")):
            y=2.8-i*1.75-j*.60
            x=100*r[key];lo,hi=[100*v for v in r[key+"_ci95"]]
            color=BLUE if key=="model" else ORANGE
            ax.plot([lo,hi],[y,y],color=color,lw=2.6,solid_capstyle="round")
            ax.plot(x,y,"o",color=color,markersize=6)
            ax.text(hi+.7,y,f"{x:.1f}%",va="center",color=INK,
                    bbox={"facecolor":"white","edgecolor":"none","pad":.3})
            signal=("奖励模型" if key=="model" else "长度规则") if zh else key.title()
            positions.append(y);labels.append(f"{subset}  ·  {signal}")
    ax.set_yticks(positions,labels)
    ax.axvline(50,lw=.9,ls="--",color=GRAY)
    lows=[100*r[k+"_ci95"][0] for r in rows for k in ("length","model")]
    highs=[100*r[k+"_ci95"][1] for r in rows for k in ("length","model")]
    ax.set_xlim(max(0,min(50,min(lows))-4),min(110,max(50,max(highs))+9))
    ax.set_ylim(-.25,3.3)
    ax.spines[["left","right","top"]].set_visible(False);ax.spines["bottom"].set_color(PALE)
    ax.tick_params(length=0,pad=7);ax.grid(axis="x",color=PALE,lw=.6);ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.0f}%"))
    ax.set_xlabel("与同题发布标签的一致率" if zh else "Agreement with the released preference on the same pairs",labelpad=8)
    fig.tight_layout();save(fig,a.results/("length_vs_reward_"+a.language))


if __name__=="__main__":main()
