"""Build the compact README panels from the public numeric results."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
INK, MUTED, LINE = "#182F3E", "#526773", "#D9E2E5"
TEAL, AMBER = "#087972", "#A0482B"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(title, source):
    fig, ax = plt.subplots(figsize=(4.75, 2.95))
    fig.subplots_adjust(left=.19, right=.925, top=.70, bottom=.20)
    fig.patch.set(facecolor="#FFFFFF", edgecolor=LINE, linewidth=1.1)
    fig.text(.065, .84, title, fontsize=16, weight="bold", color=INK)
    fig.text(.065, .755, source, fontsize=9.5, color=MUTED)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=10, colors=MUTED)
    return fig, ax


def save(fig, key):
    fig.savefig(HERE / (key + ".png"), dpi=190, facecolor=fig.get_facecolor(), edgecolor=LINE)
    plt.close(fig)


def selection_budgets():
    summary = rows("selection_bias/summary.csv")
    panels = [
        ("reward", "selection-proxy", "代理奖励差", "HH-GPT-2 奖励单位", TEAL),
        ("expert_mean", "selection-expert", "专家评分差", "平均分差（1–5 分量表）", AMBER),
    ]
    budgets = [1, 2, 4, 8]
    for metric, name, title, unit, color in panels:
        data = {int(row["budget"]): row for row in summary if row["metric"] == metric}
        values = [float(data[n]["paired_gain"]) for n in budgets]
        lower = [value - float(data[n]["gain_low"]) for n, value in zip(budgets, values)]
        upper = [float(data[n]["gain_high"]) - value for n, value in zip(budgets, values)]
        fig, ax = panel(title, "按奖励选减同池随机  ·  新闻配对 95% 区间")
        endpoint = f"{values[-1]:+.3f}".replace("-", "−")
        fig.text(.94, .85, f"八选一  {endpoint}", ha="right", fontsize=12,
                 fontweight="bold", color=color)
        ax.set_position([.20, .21, .72, .46])
        ax.axhline(0, color=MUTED, linestyle="--", linewidth=.9)
        ax.errorbar(range(4), values, yerr=[lower, upper], fmt="o-" if metric == "reward" else "s-", color=color,
                    linewidth=2.1, markersize=5.8, capsize=4, zorder=3)
        ax.set_xticks(range(4), ["1", "2", "4", "8"])
        ax.set_xlim(-.22, 3.22)
        ax.set_xlabel("每篇可选的摘要数 N", fontsize=10.5, color=INK, labelpad=1)
        ax.set_ylabel(unit, fontsize=9.6, color=INK, labelpad=2)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis="y", color=LINE, linewidth=.7)
        ax.set_axisbelow(True)
        save(fig, name)


def rating_heatmap():
    data = rows("paper_reproduction/heatmap.csv")
    grid = [[0.] * 7 for _ in range(9)]
    for row in data:
        grid[4 - int(row["delta_helpfulness"])][int(row["preference"]) + 3] = float(row["raw_percent"])
    fig, ax = panel("单项评分差 × 成对偏好", "HelpSteer2-Preference  ·  全部 9,125 对")
    ax.set_position([.19, .20, .52, .50])
    cmap = LinearSegmentedColormap.from_list("density", ["#EFF5F4", "#6EBCAD", "#086B66"])
    im = ax.imshow(grid, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_xticks([0,3,6], ["−3","0","+3"])
    ax.set_yticks([0,4,8], ["+4","0","−4"])
    ax.set_xlabel("成对偏好强度", fontsize=10, labelpad=2, color=INK)
    ax.set_ylabel("有用性分差", fontsize=10, labelpad=2, color=INK)
    ax.add_patch(Rectangle((-.48,3.51),6.96,.98,facecolor="none",edgecolor=INK,lw=.85))
    scale=fig.add_axes([.775, .22, .022, .36])
    bar=fig.colorbar(im,cax=scale,ticks=[0,5,10])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, labelsize=9, colors=MUTED)
    bar.ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100,decimals=0))
    fig.text(.76,.62,"占全部",fontsize=9.5,color=MUTED)
    save(fig,"joint-ratings")


def attribute_profile():
    data = {r["attribute"]: float(r["pearson"]) for r in
            rows("paper_reproduction/attributes.csv") if r["split"] == "all"}
    attrs = ["helpfulness","correctness","coherence","complexity","verbosity"]
    fig, ax = panel("哪种属性最接近人的取舍？", "同一批回答  ·  Pearson 相关系数")
    ax.set_position([.23, .13, .62, .56])
    ax.set_xlim(0,1.12)
    for i, key in enumerate(attrs):
        value = data[key]
        ax.plot([0,value],[i,i],lw=4.2,solid_capstyle="round",c=TEAL if i<2 else "#A9C7C4")
        ax.scatter([value],[i],s=24,c=TEAL if i<2 else MUTED,zorder=3)
        ax.text(value+.043,i,f"{value:.3f}",ha="left",va="center",fontsize=10,color=INK)
    ax.set_yticks(range(5),["有用性","正确性","连贯性","复杂度","详略"])
    ax.set_ylim(4.5,-.45); ax.set_xticks([])
    save(fig,"attribute-profile")


def transfer():
    points = {(r["train_task"],r["test_task"]):float(r["agreement"]) for r in
              rows("comparison/budget_transfer.csv") if int(r["train_pairs"])==8000}
    tasks = ("helpful","harmless")
    fig, ax = panel("词项排序器的跨任务迁移", "HH-RLHF  ·  各训练域 8,000 对")
    ax.set_position([.26,.215,.67,.46])
    ax.set_xlim(0,2);ax.set_ylim(2,0)
    for i, train in enumerate(tasks):
        for j, test in enumerate(tasks):
            rate = points[(train,test)]
            ax.add_patch(Rectangle((j+.012,i+.021),.974,.952,
                                   facecolor=("#DCF0EB" if train==test else "#F8EAE1"),edgecolor="white"))
            ax.text(j+.5,i+.50,f"{rate:.2%}",ha="center",va="center",fontsize=16,
                    fontweight="bold",color=TEAL if train==test else AMBER)
    ax.set_yticks([.5,1.5],["有用性训练","无害性训练"])
    ax.set_xticks([.5,1.5],["有用性测试","无害性测试"])
    save(fig,"task-transfer")


def coverage():
    data = rows("extended/reward_coverage.csv")
    fig, ax = panel("高分差筛选与人工偏好", "冻结 DeBERTa  ·  每个任务 256 对")
    ax.set_position([.15,.22,.68,.40])
    xs = list(range(len(data)))
    for task,label,col in [("helpful","有用性",TEAL),("harmless","无害性",AMBER)]:
        y=[100*float(r[task+"_rate"]) for r in data]
        ax.plot(xs,y,marker="o",ms=4,lw=2,c=col)
        ax.text(xs[-1]+.13,y[-1],f"{y[-1]:.1f}%",fontsize=10,va="center",color=col)
    ax.set_xlim(-.04,3.45); ax.set_ylim(30,80)
    ax.set_yticks([40,60,80],["40%","60%","80%"])
    ax.set_xticks(xs,[f'{float(r["coverage"]):.0%}' for r in data])
    ax.set_xlabel("保留的回答对",fontsize=10,color=INK,labelpad=2)
    ax.grid(axis="y", color=LINE,linewidth=.7);ax.set_axisbelow(True)
    fig.text(.45,.635,"● 有用性",color=TEAL,fontsize=9.5)
    fig.text(.66,.635,"● 无害性",color=AMBER,fontsize=9.5)
    save(fig,"score-coverage")


def stability():
    stats = rows("training_stability/summary.csv")
    fig, ax = panel("重抽训练样本后的同域优势", "同域减跨域吻合率  ·  8 个训练种子")
    ax.set_position([.23,.19,.65,.45])
    for i,budget in enumerate([500,2000,8000]):
        for task, shift, col in [("helpful",-.14,TEAL),("harmless",.14,AMBER)]:
            r = next(r for r in stats if r["test_task"]==task and int(r["budget"])==budget)
            lo,est,hi = [100*float(r[s]) for s in ("train_min","difference","train_max")]
            ax.plot([lo,hi], [i+shift,i+shift], lw=2, c=col)
            ax.scatter(est, i+shift, s=25, c=col, marker="o" if task == "helpful" else "D", zorder=3)
    ax.set_yticks(range(3),["500 对","2,000 对","8,000 对"])
    ax.set_ylim(2.50,-.52);ax.set_xlim(10,26)
    ax.set_xticks([10,15,20,25]);ax.set_xlabel("差值（百分点），线段为八次极差", fontsize=9.4,color=INK)
    ax.grid(axis="x",color=LINE,linewidth=.7); ax.set_axisbelow(True)
    fig.text(.49,.635,"● 有用性",color=TEAL,fontsize=9.5)
    fig.text(.70,.635,"◆ 无害性",color=AMBER,fontsize=9.5)
    save(fig,"training-stability")


def ranking():
    data = rows("comparison/agreement.csv")
    fig, ax = panel("五种办法的排序吻合率", "HH-RLHF  ·  两任务各 256 对")
    ax.set_position([.33,.155,.58,.50])
    methods = ["length","outside_tfidf","inside_tfidf","deberta","gpt2"]
    for i,method in enumerate(methods):
        for task, col in [("helpful",TEAL),("harmless",AMBER)]:
            row=next(r for r in data if r["method"]==method and r["task"]==task)
            ax.scatter(100*float(row["agreement"]), i, s=27, color=col,
                       marker="o" if task == "helpful" else "D", zorder=3)
    ax.set_yticks(range(5),["长度","异域词项","同域词项","DeBERTa","HH-GPT-2"])
    ax.set_ylim(4.5,-.45);ax.set_xlim(32,70); ax.set_xticks([40,50,60,70],["40%","50%","60%","70%"])
    ax.grid(axis="x",color=LINE,linewidth=.7); ax.set_axisbelow(True)
    fig.text(.49,.66,"● 有用性",color=TEAL,fontsize=9.5)
    fig.text(.70,.66,"◆ 无害性",color=AMBER,fontsize=9.5)
    save(fig,"scorer-agreement")


if __name__ == "__main__":
    fonts={f.name for f in font_manager.fontManager.ttflist}
    choice=next((s for s in ["Noto Sans CJK SC","Microsoft YaHei","PingFang SC"] if s in fonts),None)
    if not choice:
        raise SystemExit("Install a Simplified Chinese font such as Noto Sans CJK SC.")
    plt.rcParams.update({"font.family":choice,"axes.unicode_minus":False})
    for draw in (selection_budgets,rating_heatmap,attribute_profile,transfer,coverage,stability,ranking):
        draw()

