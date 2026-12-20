"""Figures from the two scale comparisons, with prompt-matched evaluations."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[3] / "results/scaling"
INK, GRID, MUTED = "#1B2D42", "#D9E1E8", "#486074"
BLUE, RED, TEAL = "#305B91", "#B44725", "#027B75"
SIZES = ["0.5B", "1.5B"]


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    names = ["Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","SimHei"]
    face = next((name for name in names if name in fonts), None)
    if not face:
        raise RuntimeError("A Chinese font such as Noto Sans CJK SC is required.")
    mpl.rcParams.update({"font.family":face, "font.size":11, "axes.labelcolor":INK,
                         "text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
                         "axes.edgecolor":GRID,"axes.spines.right":False,
                         "axes.spines.top":False,"axes.spines.left":False,
                         "axes.unicode_minus":False,"axes.axisbelow":True,
                         "xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})


def header(ax, title):
    ax.text(0,1.075,title,transform=ax.transAxes,va="bottom",fontsize=12.5,weight="bold")


def reward():
    d = pd.read_csv(DATA/"comparison/reward_summary.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(10.2,4))
    fig.subplots_adjust(left=.15,right=.985,top=.815,bottom=.22,wspace=.21)
    header(a,"(a)  人工偏好吻合率（%）")
    header(b,"(b)  更换规模后的改选（次）")
    y=np.arange(5)
    a.set(yticks=y,yticklabels=["A  有用性回归","B  标准 BT","C  强度加权","D  平局建模","E  五属性回归"],
          xlim=(54,70),ylim=(4.55,-.55),xticks=[55,58,61,64,67,70])
    a.grid(axis="x",color=GRID,lw=.7)
    for i,r in d.iterrows():
        a.plot([r.left_pct,r.right_pct],[i,i],lw=2,color="#ABC1D0")
        for x,side,c,mark,align in [(r.left_pct,-1,BLUE,"o","right"),(r.right_pct,1,RED,"D","left")]:
            a.plot(x,i,color=c,marker=mark,ms=6)
            a.text(x+.43*side,i,f"{x:.2f}",ha=align,va="center",color=c,fontsize=10.3,weight="bold")
    a.scatter([],[],color=BLUE,marker="o",label=SIZES[0])
    a.scatter([],[],color=RED,marker="D",label=SIZES[1])
    b.set(xlim=(-153,190),yticks=y,yticklabels=list("ABCDE"),ylim=(4.55,-.55),
          xticks=[-100,-50,0,50,100,150],xticklabels=[100,50,0,50,100,150])
    b.grid(axis="x",color=GRID,lw=.7)
    b.axvline(0,lw=1,color=MUTED)
    for counts,sign,color,lab in [(d.broken,-1,RED,"新增错误"),(d.corrected,1,TEAL,"纠正错误")]:
        b.barh(y,counts*sign,color=color,height=.48,label=lab)
        for i,v in enumerate(counts):
            b.text(sign*(v-5),i,str(v),va="center",ha="right" if sign>0 else "left",
                   color="white",weight="bold",fontsize=10.2)
    for ax in (a,b):
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.117),frameon=False,ncol=2,handlelength=1.2)
    return fig


def curves():
    z=pd.read_csv(DATA/"inference/trajectories.csv")
    fig,axes=plt.subplots(1,3,figsize=(10.6,4),sharey=True)
    fig.subplots_adjust(left=.061,right=.975,bottom=.24,top=.818,wspace=.13)
    for i,ax in enumerate(axes):
        beta=[.01,.05,.20][i]
        header(ax,f"({'abc'[i]})  β = {beta:.2f}")
        ax.set(ylim=(-4,103),xlim=(-5,205),xticks=range(0,201,50),yticks=range(0,101,25))
        ax.grid(axis="y",color=GRID,lw=.75)
        ax.axhline(50,color="#7E909F",lw=.95,ls=(0,(2,3)))
        for size,c,ls,mark in zip(SIZES,[BLUE,RED],["--","-"],["o","D"]):
            d=z[(z.scale==size)&(z.beta==beta)]
            ax.plot(d.step,d.pass_n*100/96,color=c,ls=ls,marker=mark,mfc="white",
                    ms=4.6,mew=1.15,lw=2,label=size)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.025),
               frameon=False,ncol=2,handlelength=2.7)
    fig.text(.054,.073,"40 词达标率（%）",color=MUTED)
    fig.text(.975,.073,"策略更新步数",ha="right",color=MUTED)
    return fig


def budget():
    z=pd.read_csv(DATA/"inference/trajectories.csv")
    q=z[z.step==200].sort_values(["beta","scale"]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10.2,4))
    fig.subplots_adjust(left=.15,right=.975,bottom=.125,top=.82)
    y=np.array([0,1,2.55,3.55,5.1,6.1])
    ax.set(yticks=y,yticklabels=list(q.scale),ylim=(6.65,-.55),xlim=(0,96),xticks=range(0,97,16))
    ax.grid(axis="x",color=GRID,lw=.75)
    for i,value in enumerate([.01,.05,.20]):
        ax.text(-.080,2.55*i+.5,f"β = {value:.2f}",ha="right",va="center",
                transform=ax.get_yaxis_transform(),weight="bold")
    starts=np.zeros(6)
    for col,c,name in [("pass_n",TEAL,"≤ 40 词"),("long_n","#B7CBDA","正常结束但超长"),("truncated_n",RED,"截断")]:
        counts=q[col].values
        ax.barh(y,counts,left=starts,height=.73,color=c,label=name)
        for h,l,v in zip(y,starts,counts):
            if v:
                ax.text(l+v/2,h,str(v),va="center",ha="center",color="white" if c in [TEAL,RED] else INK,
                        weight="bold",fontsize=10 if v>2 else 8)
        starts+=counts
    assert np.all(starts==96)
    ax.legend(loc="lower left",bbox_to_anchor=(-.016,1.01),ncol=3,frameon=False)
    ax.text(1,1.071,"回答数（份）",ha="right",transform=ax.transAxes)
    return fig


def fixed():
    z=pd.read_csv(DATA/"inference/trajectories.csv")
    e=pd.read_csv(DATA/"inference/evaluator_sensitivity.csv")
    fig,axes=plt.subplots(1,3,figsize=(10.2,4),gridspec_kw={"width_ratios":[1,1,1.12]})
    fig.subplots_adjust(left=.06,right=.98,top=.82,bottom=.285,wspace=.34)
    for j,(key,ttl,top) in enumerate([("B15_change","(a)  奖励 B 增量",1.58),("E15_change","(b)  有用性 E 增量",.625)]):
        ax=axes[j]
        header(ax,ttl)
        ax.grid(axis="y",color=GRID,lw=.75)
        ax.set(ylim=(0,top),xticks=[0,1,2],xticklabels=["0.01","0.05","0.20"])
        ax.set_yticks(np.arange(0,top,.35 if j==0 else .15))
        for i,(size,c) in enumerate(zip(SIZES,[BLUE,RED])):
            v=z[(z.step==200)&(z.scale==size)][key].to_numpy()
            x=np.arange(3)+(i-.5)*.385
            ax.bar(x,v,color=c,width=.35,label=size)
            for idx,(a,b) in enumerate(zip(x,v)):
                ax.text(a,b+top*.018,f"{b:.2f}",fontsize=8.8,ha="center",va="bottom",color=c,weight="bold")
    ax=axes[2]
    header(ax,"(c)  后期复评增量")
    ax.set(ylim=(-.085,.105),xticks=[120,140,160,180,200],yticks=[-.06,-.03,0,.03,.06,.09])
    ax.tick_params(axis="x",labelsize=9.6)
    ax.grid(axis="y",color=GRID,lw=.75)
    ax.axhline(0,lw=1,color="#7C909F")
    for name,size,c,m in zip(["E05","E15"],SIZES,[BLUE,RED],["o","D"]):
        s=e[(e.metric==name)&(e.step>=120)]
        ax.plot(s.step,s.mean_change,marker=m,color=c,ms=5,lw=1.8,label=size)
        ax.fill_between(s.step,s.low,s.high,color=c,alpha=.13,lw=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.04,.015),ncol=2,
               handlelength=1.2,frameon=False,title="生成模型  ·  横轴为 β",fontsize=10.6,title_fontsize=10.5)
    fig.legend(*ax.get_legend_handles_labels(),loc="lower right",bbox_to_anchor=(.993,.015),ncol=2,
               handlelength=1.35,frameon=False,title="复评模型  ·  横轴为更新步数",fontsize=10.6,title_fontsize=10.5)
    return fig


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=DATA/"inference")
    ap.add_argument("--pdf",action="store_true")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    setup()
    for name,fn in [("rm",reward),("curves",curves),("budget",budget),("fixed",fixed)]:
        fig=fn()
        fig.savefig(args.out/f"scale_{name}.png",dpi=280)
        if args.pdf:
            fig.savefig(args.out/f"scale_{name}.pdf")
        plt.close(fig)
