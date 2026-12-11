"""Extract licensed paper figures and render the two Chinese method diagrams.

Run from any directory. Conference PDFs are cached separately from the arXiv
snapshots. Source hashes and page coordinates are recorded in manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pymupdf as fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INK = "#173244"
MUTED = "#435d69"
BLUE = "#235b81"
GREEN = "#166651"
ORANGE = "#9c4b26"
PAPERS = {r["key"]: r for r in csv.DictReader((ROOT / "literature/papers.csv").open(encoding="utf-8-sig"))}


def source_pdf(fig, cache):
    if "original_pdf" not in fig:
        record = PAPERS[fig["cite_key"]]
        path = ROOT / ".cache" / "papers" / f'{fig["id"]:02d}-{fig["cite_key"]}.pdf'
        url, digest = record["pdf_url"], record["sha256"]
    else:
        url, digest = fig["original_pdf"], fig["original_pdf_sha256"]
        path = cache / (fig["key"] + "-" + digest[:12] + ".pdf")
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "llm-human-feedback-review/1.0"})
    with urlopen(req, timeout=90) as src:
        content = src.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"The retrieved PDF differs from the recorded edition: {url}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
        temp_path = Path(tmp.name)
    os.replace(temp_path, path)
    return path


def extract(fig, cache):
    # Import only the printed figure area into a new one-page PDF. Keep its
    # original vector paths and image resources at their original resolution.
    source = source_pdf(fig, cache)
    out_pdf = ROOT / fig["pdf"]
    clip = fitz.Rect(fig["clip_pt"])
    with fitz.open(source) as doc, fitz.open() as window, fitz.open() as result:
        window.insert_pdf(doc, from_page=fig["page"] - 1, to_page=fig["page"] - 1)
        window[0].clip_to_rect(clip)
        page = result.new_page(width=clip.width, height=clip.height)
        page.show_pdf_page(page.rect, window, 0, clip=clip)
        result.set_metadata({"title": fig["title"], "author": PAPERS[fig["cite_key"]]["authors"].replace(" | ", ", "),
                             "subject": f'{fig["locator"]} | {fig["license"]} | {fig["source_url"]}'})
        result.save(out_pdf, deflate=True, garbage=4, no_new_id=True)
    with fitz.open(out_pdf) as exported:
        exported[0].get_pixmap(dpi=320, alpha=False).save(ROOT / fig["img"])


def configure_fonts(path):
    if path:
        font_manager.fontManager.addfont(path)
        font_name = font_manager.FontProperties(fname=path).get_name()
    else:
        available = {f.name for f in font_manager.fontManager.ttflist}
        font_name = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                                       "SimHei", "WenQuanYi Zen Hei") if n in available), None)
        if not font_name:
            raise RuntimeError("Install a Simplified Chinese font or pass --font /path/to/font.")
    plt.rcParams.update({"font.family": font_name, "pdf.fonttype": 42, "axes.unicode_minus": False,
                         "savefig.facecolor": "white"})


def text(ax, x, y, value, size=11, color=INK, bold=False, ha="center"):
    ax.text(x, y, value, fontsize=size, ha=ha, va="center", color=color,
            fontweight="bold" if bold else "normal", linespacing=1.42)


def panel(ax, x, y, w, h, value, fill, color=INK, size=12, strong=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.016,rounding_size=0.08",
                                facecolor=fill, edgecolor=color, linewidth=1.05))
    text(ax, x+w/2, y+h/2, value, size, color, strong)


def arrow(ax, x, y, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle="-|>",mutation_scale=12,
                                 color=color,linewidth=1.25,shrinkA=1.4,shrinkB=1.6))


def draw_instruct(ax):
    cols = [(0.32,"示范","标注者为提示撰写答案","SFT 策略",BLUE,"#edf4f8"),
            (4.12,"排序","对同题多个回答排次序","奖励模型",GREEN,"#eaf4ee"),
            (7.92,"策略更新","对当前策略的输出评分","PPO 更新策略",ORANGE,"#f9efe8")]
    for x, name, desc, result, color, fill in cols:
        text(ax,x+1.65,4.45,name,16,color,True)
        text(ax,x+1.65,3.70,desc,11.5)
        arrow(ax,x+1.65,3.35,x+1.65,2.91,color)
        panel(ax,x,2.17,3.30,.73,result,fill,color,14,True)
    arrow(ax,3.67,2.54,4.06,2.54)
    arrow(ax,7.47,2.54,7.86,2.54)
    text(ax,1.97,1.89,"监督微调的生成策略",9.7,MUTED)
    text(ax,5.77,1.89,"预测同题候选的相对次序",9.7,MUTED)
    text(ax,9.57,1.89,"与固定 SFT 策略的 KL 约束",9.7,MUTED)
    ax.plot([.35,11.20],[1.38,1.38],color="#b5c5cc",lw=.9)
    text(ax,.37,.76,"独立评价",11.5,BLUE,True,"left")
    text(ax,3.45,.76,"留出用户的提示",11)
    arrow(ax,4.69,.76,5.10,.76)
    text(ax,6.53,.76,"各模型独立作答",11)
    arrow(ax,7.78,.76,8.19,.76)
    text(ax,9.73,.76,"人工比较输出质量",11)


def draw_web(ax):
    text(ax,.31,4.60,"生成带出处的答案",13,BLUE,True,"left")
    for x,w,label in [(.35,1.39,"用户提问"),(2.12,2.00,"搜索、浏览"),(4.47,2.49,"摘录并保留来源"),(7.33,3.88,"依据摘录撰写带引文的回答")]:
        panel(ax,x,3.45,w,.74,label,"#edf4f8",BLUE,11.5)
    for a,b in [(1.75,2.10),(4.13,4.45),(6.98,7.31)]: arrow(ax,a,3.82,b,3.82)
    ax.plot([.32,11.22],[3.00,3.00],color="#b5c5cc",lw=.9)
    text(ax,.35,2.55,"ELI5 中的两组人工比较",13,GREEN,True,"left")
    text(ax,6.18,2.55,"175B · 64 选 1 · 平局计半",10.4,MUTED)
    for y,label,condition,rate,fill,col in [
        (1.38,"对手：受训示范者","保留引文，可查阅出处","56%","#eaf4ee",GREEN),
        (.30,"对手：Reddit 高票回答","移除引文，更换评审与说明","69%","#f9efe8",ORANGE)]:
        panel(ax,.36,y,3.44,.72,label,fill,col,11.4)
        arrow(ax,3.84,y+.36,4.20,y+.36)
        text(ax,6.25,y+.36,condition,11.1)
        arrow(ax,8.28,y+.36,8.75,y+.36)
        text(ax,9.80,y+.36,rate,17,col,True)
    text(ax,9.80,2.52,"模型获偏好率",10.1,MUTED)


def diagram(fig):
    canvas = plt.figure(figsize=(9.1,3.55) if fig["key"]=="webgpt" else (9.1,3.35))
    ax = canvas.add_axes([0,0,1,1])
    ax.set(xlim=(0,11.55),ylim=(0,5.0)); ax.axis("off")
    if fig["key"]=="instructgpt":
        draw_instruct(ax)
    else:
        draw_web(ax)
    canvas.savefig(ROOT/fig["pdf"], metadata={"Title":fig["title"],"Author":"DuanQiChao888"})
    canvas.savefig(ROOT/fig["img"], dpi=260)
    plt.close(canvas)


def main():
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--font",type=str)
    opts.add_argument("--conference-cache",type=Path,default=ROOT/".cache"/"paper-figures")
    opts.add_argument("keys",nargs="*",help="Optional figure keys from manifest.json")
    args=opts.parse_args()
    figures=json.loads((HERE/"manifest.json").read_text(encoding="utf8"))
    if set(args.keys)-{f["key"] for f in figures}: opts.error("unknown figure key")
    for fig in figures:
        if args.keys and fig["key"] not in args.keys: continue
        if fig["kind"]=="original-figure":
            extract(fig,args.conference_cache)
        else:
            configure_fonts(args.font)
            diagram(fig)
        print(fig["key"], fig["pdf"], fig["img"])


if __name__=="__main__":
    main()
