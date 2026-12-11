"""Draw the two source-to-result examples used in the chapter."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.font_manager import FontProperties, fontManager

out = Path(__file__).resolve().parent
installed = {f.name for f in fontManager.ttflist}
font = next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if n in installed),None)
if font is None:
    raise RuntimeError("Install a Simplified Chinese font before drawing this figure")
plt.rcParams.update({"font.family":font,"pdf.fonttype":42,"svg.fonttype":"path"})
fig, ax = plt.subplots(figsize=(9,3.0)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
for x,title in [(0.01,"原始观测"),(.342,"复核步骤"),(.678,"公开结果")]:
    ax.text(x+.01,.94,title,size=12,color="#304659",weight="bold",va="top")
rows = [
  (.56,"#146872",("HH-RLHF","两份回答，共同对话历史"),("固定 512 对","同题计算长度与模型分差"),("逐题得分","两个任务分开统计胜负")),
  (.15,"#a44c2c",("HelpSteer2-Preference","验证集第 1 题，原文件第 8,678 行"),("原始五票","−3、+1、+1、+1、−3"),("三种聚合","发布 +1，多数选乙，总强度选甲"))
]
for y,col,*cells in rows:
    for j,(a,b) in enumerate(cells):
        x=.013+j*.333
        ax.add_patch(Rectangle((x,y-.11),.297,.26,facecolor="#f6f8f7",edgecolor="#c9d6d6",lw=.85))
        ax.plot([x+.002,x+.002],[y-.105,y+.143],color=col,lw=3)
        ax.text(x+.012,y+.095,a,va="top",size=11,weight="bold",color=col)
        ax.text(x+.012,y-.015,b,va="top",size=8.1,color="#27333a")
        if j<2: ax.add_patch(FancyArrowPatch((x+.30,y+.015),(x+.328,y+.015),arrowstyle="-|>",mutation_scale=9,color="#687881",lw=.9))
fig.subplots_adjust(left=.013,right=.997,top=.975,bottom=.02)
for ext in ("pdf","png","svg"):
    fig.savefig(out/("release."+ext),dpi=260,bbox_inches="tight",pad_inches=.05)
plt.close(fig)

