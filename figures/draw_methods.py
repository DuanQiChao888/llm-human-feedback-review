"""Create the editable SVGs and print-resolution images used by the report."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).resolve().parent
INK = "#192D42"
BLUE = "#176C86"
ORANGE = "#B7502A"
GRAY = "#596877"

def setup(font_path):
    if font_path:
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        fonts = {f.name for f in font_manager.fontManager.ttflist}
        family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei") if f in fonts), None)
        if not family:
            raise SystemExit("Supply a Chinese font with --font /path/to/font.ttf.")
    plt.rcParams.update({"font.family": family, "font.size": 10, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
                         "axes.unicode_minus": False, "svg.fonttype": "none", "svg.hashsalt": "human-preferences"})

def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(BASE/f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.12,
                    facecolor="white", metadata={"Date": None} if suffix=="svg" else {})
    plt.close(fig)

def flow():
    fig, ax = plt.subplots(figsize=(7,3.05))
    ax.set(xlim=(0,10), ylim=(0,5)); ax.axis("off")
    def box(x,y,w,title,body):
        ax.add_patch(FancyBboxPatch((x,y),w,1.2,boxstyle="round,pad=.06,rounding_size=.12",
                                   facecolor="#EEF5F6",edgecolor=BLUE,lw=1.15))
        ax.text(x+w/2,y+.81,title,ha="center",va="center",fontsize=11,weight="bold")
        ax.text(x+w/2,y+.31,body,ha="center",va="center",fontsize=8.6)
    def arrow(x1,y1,x2,y2):
        ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="->",lw=1.4,color=GRAY))
    box(.15,3.1,2.3,"人写示范","给定指令的示例回答")
    box(3.65,3.1,2.6,"监督微调模型","学习按要求生成回答")
    box(7.55,3.1,2.3,"策略更新","按奖励调整生成策略")
    box(.15,.55,2.3,"同题多个候选","由模型生成不同回答")
    box(3.65,.55,2.6,"人对候选排序","留下相对偏好标签")
    box(7.55,.55,2.3,"奖励模型","拟合人更偏好哪一份")
    arrow(2.56,3.68,3.53,3.68);arrow(6.36,3.68,7.43,3.68)
    arrow(2.56,1.12,3.53,1.12);arrow(6.36,1.12,7.43,1.12)
    arrow(8.7,1.85,8.7,2.97)
    ax.text(9,2.41,"评分",color=GRAY,va="center",fontsize=9)
    ax.text(6.9,3.98,"初始化",ha="center",fontsize=8.5,color=GRAY)
    ax.plot([4.48,4.48,1.3],[3.02,2.43,2.43],color=GRAY,lw=1)
    arrow(1.3,2.44,1.3,1.88)
    save(fig,"rlhf")

def pair():
    fig,ax=plt.subplots(figsize=(6.35,2.9))
    x=np.linspace(-4,4,201); y=1/(1+np.exp(-x))
    ax.plot(x,y,color=BLUE,lw=2.6)
    ax.axhline(.5,color="#9BA6AC",ls="--",lw=.8)
    ax.axvline(0,color="#9BA6AC",ls=":",lw=.9)
    for a in [-2,0,2]:
        b=1/(1+np.exp(-a))
        ax.scatter([a],[b],color=ORANGE,s=25,zorder=3)
        ax.annotate(f"{b:.2f}",(a,b),xytext=(6,6 if a!=2 else -15),textcoords="offset points",fontsize=9)
    ax.set(xlim=(-4.1,4.1),ylim=(0,1),xlabel="两个回答的模型分数差  r(A) − r(B)",ylabel="预测选 A 的概率")
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
    save(fig,"pair")

def prism():
    fig,ax=plt.subplots(figsize=(6.2,2.65))
    yy=[1,0]; values=[35.4,5.8]
    ax.barh(yy,values,height=.42,color=[BLUE,"#8CB6BF"])
    for yy0,z in zip(yy,values): ax.text(z+.8,yy0,str(z),va="center",weight="bold")
    ax.set(yticks=yy,yticklabels=["不同人评价同一对（40 组）","同一人重复评价（44 组）"],
           xlim=(0,42),ylim=(-.55,1.55),xlabel="组内最高分与最低分之差的均值（分）")
    ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    save(fig,"prism")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--font")
    setup(parser.parse_args().font)
    flow();pair();prism()
