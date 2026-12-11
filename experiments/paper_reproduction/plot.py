"""Replot Figure 1 from joined observations; draw the five-attribute diagnostic."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/paper_reproduction"
def read(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))
def save(fig,name):
    for fmt in ("png","pdf"):
        fig.savefig(OUT/(name+"."+fmt),dpi=280,bbox_inches="tight",pad_inches=.14,facecolor="white")
    plt.close(fig)
def main():
    fonts={f.name for f in fontManager.ttflist}
    font=next(s for s in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if s in fonts)
    plt.rcParams.update({"font.family":font,"axes.spines.right":False,"axes.spines.top":False,
                         "axes.unicode_minus":False,"pdf.fonttype":42,"font.size":10})
    cells=read("heatmap")
    pct=np.reshape([float(c["raw_percent"]) for c in cells],(9,7))
    fig,ax=plt.subplots(figsize=(6.5,4.8),layout="constrained")
    cmap=LinearSegmentedColormap.from_list("proportions",["#f4f7f6","#bedcd6","#3c8985","#143f51"])
    ax.imshow(pct,cmap=cmap,aspect="auto",vmin=0,vmax=15)
    for i in range(9):
        for j in range(7):
            v=pct[i,j]
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>=8 else "#1e3442",fontsize=10)
    ax.set_xticks(range(7),["−3","−2","−1","平局","1","2","3"])
    ax.set_yticks(range(9),[str(n).replace("-","−") for n in range(4,-5,-1)])
    ax.set_xlabel("成对偏好强度（负值偏好 A，正值偏好 B）")
    ax.set_ylabel("B 的有用性评分 − A 的有用性评分")
    ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,9,1),minor=True)
    ax.grid(which="minor",color="white",lw=1);ax.tick_params(which="both",length=0,pad=5)
    ax.set_title("每个格子占全部 9,125 对的比例（%）",loc="left",fontsize=10,pad=10)
    for spine in ax.spines.values():spine.set_visible(False)
    save(fig,"joined_heatmap")
    rows=read("attributes"); ordered=["helpfulness","correctness","coherence","complexity","verbosity"]
    labels=["有用性","正确性","连贯性","复杂程度","详略程度"]
    fig,ax=plt.subplots(figsize=(7.3,3.25),layout="constrained")
    for split,offset,color,marker,label in [("train",-.12,"#0a7374","o","训练划分（8,677 对）"),("val",.12,"#b15a32","D","验证划分（448 对）")]:
        sub={r["attribute"]:float(r["pearson"]) for r in rows if r["split"]==split}
        ax.scatter([sub[k] for k in ordered],np.arange(5)+offset,c=color,s=43,marker=marker,label=label,zorder=3)
        for i,k in enumerate(ordered):
            ax.text(sub[k]+.025,i+offset,f"{sub[k]:.2f}",va="center",color=color,fontsize=8.3)
    ax.set_yticks(range(5),labels);ax.invert_yaxis();ax.set_xlim(-.18,1.12)
    ax.set_xticks([0,.25,.5,.75,1]);ax.axvline(0,color="#73858e",lw=.9,ls="--")
    ax.grid(axis="x",color="#e1e6e8",lw=.8);ax.set_axisbelow(True);ax.set_xlabel("属性评分差与成对偏好强度的 Pearson 相关系数")
    ax.legend(loc="lower right",frameon=False);save(fig,"attribute_correlations")
if __name__=="__main__":main()

