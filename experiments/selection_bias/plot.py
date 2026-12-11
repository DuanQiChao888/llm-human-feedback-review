"""Plot actual absolute scores and article-paired differences from the summary table."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results/selection_bias"
TEAL, GREY, AMBER = "#006D72","#666F77","#AA5525"

def configure():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","WenQuanYi Zen Hei","SimHei") if n in fonts),None)
    plt.rcParams.update({"font.family":[family,"DejaVu Sans"] if family else "DejaVu Sans","font.size":10,"pdf.fonttype":42,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#B4C0C1","xtick.color":"#354850","ytick.color":"#354850"})
    return bool(family)

def save(fig,out,stem):
    for ext in ["png","pdf"]:
        fig.savefig(out/(stem+"."+ext),dpi=200,facecolor="white",bbox_inches="tight",pad_inches=0.09)
    plt.close(fig)

def main(out):
    zh=configure()
    with (out/"summary.csv").open(encoding="utf8") as f: data={(r["metric"],int(r["budget"])):r for r in csv.DictReader(f)}
    x=np.arange(4)
    budgets=[1,2,4,8]
    fig,axes=plt.subplots(1,2,figsize=(8.35,3.35))
    for ax,(metric,title,unit) in zip(axes,[("reward","代理奖励" if zh else "Proxy reward","奖励模型分数" if zh else "HH reward units"),("expert_mean","独立专家评价" if zh else "Expert assessment","四维均分（1–5）" if zh else "Four-dimension mean (1–5)")]):
        vals=[data[metric,n] for n in budgets]
        def field(name):return np.array([float(v[name]) for v in vals])
        ax.fill_between(x,field("select_low"),field("select_high"),color=TEAL,alpha=.14,linewidth=0)
        ax.plot(x,field("reward_selected"),color=TEAL,marker="o",linewidth=2.1,markersize=5)
        ax.plot(x,field("random_selected"),color=GREY,linestyle="--",linewidth=1.5)
        ax.scatter([0],[field("random_selected")[0]],color="white",edgecolor=GREY,s=20,zorder=4)
        ax.set(title=title,ylabel=unit,xticks=x,xticklabels=budgets,xlabel="候选数 N" if zh else "Candidate budget N")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y",color="#E6EBEC",linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.legend(handles=[Line2D([],[],color=TEAL,marker="o",label="按奖励选" if zh else "Max reward"),Line2D([],[],color=GREY,linestyle="--",label="同池随机选" if zh else "Uniform from same pool")],loc="upper center",bbox_to_anchor=(.52,1.025),ncol=2,frameon=False)
    fig.subplots_adjust(left=.10,right=.985,top=.79,bottom=.2,wspace=.46)
    save(fig,out,"selection_curve")
    fig,ax=plt.subplots(figsize=(7.9,3.8))
    metrics=["coherence","consistency","fluency","relevance"]
    dim_labels=["连贯性","事实一致性","流畅性","相关性"] if zh else ["Coherence","Consistency","Fluency","Relevance"]
    for offset,n,c,m in [(-.19,2,"#78929A","o"),(0,4,TEAL,"s"),(.19,8,AMBER,"D")]:
        for i,metric in enumerate(metrics):
            r=data[metric,n]
            mid,lo,hi=[float(r[k]) for k in ["paired_gain","gain_low","gain_high"]]
            ax.errorbar(mid,i+offset,xerr=[[mid-lo],[hi-mid]],fmt=m,color=c,capsize=2.5,ms=4.5,lw=1.3,label=f"N={n}" if i==0 else None)
    ax.axvline(0,color="#485B62",linestyle=":",lw=1)
    ax.set_yticks(range(4),dim_labels)
    ax.invert_yaxis();ax.grid(axis="x",color="#E6EBEC",lw=.7)
    ax.set_axisbelow(True);ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.set_xlabel("专家评分差（按奖励选 − 同池随机选，1–5 分量表）" if zh else "Expert score difference (max reward minus uniform, 1–5 scale)")
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.19))
    fig.subplots_adjust(top=.83,bottom=.19,left=.17,right=.97)
    save(fig,out,"expert_dimensions")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEFAULT_OUT)
    main(p.parse_args().out)
