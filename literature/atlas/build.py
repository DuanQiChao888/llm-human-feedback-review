"""Rebuild paper-specific illustrations and the selected, licensed source crops."""

import argparse
import csv
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAVY = "#133744"
TEAL = "#117B75"
RUST = "#A34D32"
GRAY = "#50676D"
LIGHT = "#D8E3E2"
PAPER = "#FAFBF8"
PALETTE = {
    "teal": ("#E6F3EF", TEAL),
    "clay": ("#FAEBE3", RUST),
    "blue": ("#E9EFF5", "#315C78"),
    "white": ("#FFFFFF", NAVY),
}
FONT = BOLD = None


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(str(BOLD if bold else FONT), size)


def configure(path):
    global FONT, BOLD
    paths = (
        [Path(path)]
        if path
        else [
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/System/Library/Fonts/PingFang.ttc"),
        ]
    )
    FONT = next((f for f in paths if f.is_file()), None)
    if FONT is None:
        raise ValueError("Pass a Simplified Chinese TrueType/OpenType font with --font")
    candidates = [FONT.with_name("msyhbd.ttc"), FONT.with_name("NotoSansCJK-Bold.ttc"), FONT]
    BOLD = next(f for f in candidates if f.is_file())


class Canvas:
    def __init__(self, title, tag):
        self.im = Image.new("RGB", (1280, 410), PAPER)
        self.d = ImageDraw.Draw(self.im)
        self.d.rectangle((0, 0, 9, 410), fill=TEAL)
        self.d.text((37, 19), title, font=font(35, True), fill=NAVY)
        self.d.text((1240, 34), tag, font=font(20), anchor="rm", fill=GRAY)
        self.d.line((38, 75, 1240, 75), fill=LIGHT, width=2)

    def text(self, x, y, s, size=24, c=NAVY, b=False, anchor="mm"):
        self.d.text((x, y), s, font=font(size, b), fill=c, anchor=anchor)

    def box(self, x, y, w, h, title, desc="", theme="white"):
        fill, c = PALETTE[theme]
        self.d.rounded_rectangle((x, y, x + w, y + h), radius=14, fill=fill, outline=c, width=2)
        cx = x + w / 2
        parts = desc.split("\n") if desc else []
        ts = min(26, int((w - 18) / max(len(title), 1)))
        self.text(cx, y + h * 0.39 if desc else y + h / 2, title, max(ts, 16), c, True)
        for i, line in enumerate(parts):
            size = min(21, int((w - 14) / max(len(line), 1)))
            self.text(
                cx, y + h * 0.69 + (i - (len(parts) - 1) / 2) * 24, line, max(size, 14), GRAY
            )

    def arrow(self, xy, c=GRAY):
        self.d.line(xy, fill=c, width=3, joint="curve")
        (x0, y0), (x, y) = xy[-2:]
        ang = math.atan2(y - y0, x - x0)
        tip = [(x, y)] + [
            (x - 14 * math.cos(ang + a), y - 14 * math.sin(ang + a)) for a in (-0.43, 0.43)
        ]
        self.d.polygon(tip, fill=c)

    def footer(self, s):
        self.d.line((38, 342, 1240, 342), fill=LIGHT, width=2)
        self.text(39, 374, s, 21, GRAY, anchor="lm")


def mechanic(n, c):
    box, arr, txt = c.box, c.arrow, c.text
    if n == 1:
        box(37, 151, 220, 95, "策略与环境", "采集新轨迹", "blue")
        box(345, 101, 220, 72, "轨迹片段 A")
        box(345, 222, 220, 72, "轨迹片段 B")
        for y in [136, 256]:
            arr([(257, 198), (297, 198), (297, y), (342, y)])
        box(663, 152, 208, 92, "人比较行为", "选 A、选 B 或平局", "teal")
        for y in [136, 256]:
            arr([(565, y), (616, y), (616, 198), (660, 198)])
        box(985, 152, 248, 92, "学习逐步奖励", "用片段回报之和拟合偏好", "clay")
        arr([(871, 198), (980, 198)])
        arr([(1100, 245), (1100, 319), (144, 319), (144, 248)], TEAL)
        c.footer(
            "研究同时运行采样、人工比较与奖励学习。环境的真实回报可用于核对受控任务中的表现。"
        )
    elif n == 2:
        txt(168, 107, "同一提示下生成", 22, GRAY)
        for i, t in enumerate(("续写 A", "续写 B", "续写 C", "续写 D")):
            box(
                39 + i % 2 * 135,
                138 + i // 2 * 69,
                117,
                54,
                t,
                theme="clay" if i == 2 else "white",
            )
        arr([(302, 195), (369, 195)])
        box(376, 146, 240, 99, "人从四项中选一", "用选择拟合奖励函数", "teal")
        arr([(616, 195), (696, 195)])
        box(703, 146, 213, 99, "构造训练目标", "预测奖励减去 KL 惩罚", "blue")
        arr([(917, 195), (985, 195)])
        box(990, 146, 249, 99, "PPO 策略更新", "以初始语言模型为参照", "clay")
        c.footer("作者另在摘要任务中检查 n-gram 与整句复制率，追问模型学到哪种获得偏好的写法。")
    elif n == 3:
        box(40, 136, 246, 107, "Reddit 原帖", "同一原帖的候选摘要")
        arr([(286, 191), (327, 191)])
        box(333, 136, 248, 107, "人工比较", "根据原帖判断总体质量", "teal")
        arr([(581, 191), (625, 191)])
        box(631, 136, 214, 107, "奖励模型与 PPO", "在偏好数据上学习", "blue")
        for y in [143, 248]:
            arr([(845, 191), (895, 191), (895, y), (940, y)])
        box(947, 104, 288, 78, "同分布评测", "Reddit TL;DR", "teal")
        box(947, 210, 288, 78, "跨域迁移", "CNN/Daily Mail 新闻", "clay")
        c.footer("两个评测分支的题材与参考摘要不同。横向读数时需保留任务、对手和篇幅条件。")
    elif n == 10:
        box(43, 153, 261, 90, "大规模参照奖励模型", "为偏好训练样本给出标签", "teal")
        arr([(305, 198), (374, 198)])
        box(379, 153, 247, 90, "代理奖励模型", "拟合参照模型的排序", "blue")
        for y in [143, 250]:
            arr([(626, 198), (666, 198), (666, y), (703, y)])
        box(710, 108, 212, 70, "Best-of-N", "按代理分选答")
        box(710, 215, 212, 70, "策略优化", "PPO 提高代理分")
        for y in [143, 250]:
            arr([(922, y), (959, y), (959, 198), (991, 198)])
        box(997, 149, 242, 98, "两套模型各自打分", "检查参照分与代理分", "clay")
        c.footer(
            "“参照”是作者固定的另一个学习式模型。实验控制了标签生成者，并保留独立的评价读数。"
        )
    elif n == 11:
        box(40, 141, 246, 97, "提示与一个回答", "每项使用 0–4 分量尺")
        arr([(286, 190), (333, 190)])
        txt(785, 109, "分别标注，同一回答保留五个属性分", 23, TEAL, True)
        for i, t in enumerate(["有用性", "正确性", "连贯性", "复杂度", "详略"]):
            x = 344 + i * 179
            box(x, 145, 159, 92, t, theme=("teal" if i == 0 else "white"))
        txt(791, 285, "这些值既能用于属性预测，也能作为 SteerLM 回答生成的条件。", 22, GRAY)
        c.footer("详尽程度单列为一项。评价者可以同时认为某个回答更长、却没有更好地完成请求。")
    elif n == 12:
        box(40, 134, 236, 107, "一份候选回答", "至少三位评审分别打分", "blue")
        arr([(277, 188), (325, 188)])
        box(332, 133, 247, 108, "五维评分", "核对协议与异常分歧", "teal")
        arr([(579, 188), (628, 188)])
        box(634, 133, 230, 108, "聚合属性标签", "拟合回归奖励模型")
        arr([(864, 188), (923, 188)])
        box(931, 133, 299, 108, "独立成对检验", "在 RewardBench 判别胜者", "clay")
        c.footer(
            "表 1 的加权 Cohen κ 衡量评审一致性。RewardBench 衡量的是模型对留出回答对的排序。"
        )
    elif n == 13:
        box(43, 142, 186, 96, "同一用户提问", "模型身份隐藏")
        for y in [137, 247]:
            arr([(229, 190), (264, 190), (264, y), (299, y)])
        box(304, 103, 206, 68, "匿名回答 A", theme="teal")
        box(304, 213, 206, 68, "匿名回答 B", theme="blue")
        for y in [137, 247]:
            arr([(510, y), (558, y), (558, 190), (599, 190)])
        box(606, 136, 253, 108, "用户投票", "A、B、平局或双方都差", "white")
        arr([(860, 191), (924, 191)])
        box(930, 136, 299, 108, "汇总成对对战", "估计相对排名及区间", "clay")
        c.footer(
            "原文区分对战次数、成对胜率和排名不确定性。对手与提问人群决定这一次比较的含义。"
        )
    elif n == 18:
        box(41, 144, 208, 99, "同一批回答对", "共享提示与候选", "white")
        for y in [139, 251]:
            arr([(250, 194), (292, 194), (292, y), (338, y)])
        box(345, 101, 278, 79, "分别评两个回答", "沿用 HelpSteer2 属性分", "teal")
        box(345, 212, 278, 79, "比较两个回答", "新增方向、强度与书面理由", "blue")
        arr([(624, 141), (673, 141)])
        arr([(624, 252), (673, 252)])
        box(680, 101, 236, 79, "回归式奖励", "预测属性或有用性", "teal")
        box(680, 212, 236, 79, "成对奖励", "BT 或按强度加权的 BT", "blue")
        for y in [141, 252]:
            arr([(917, y), (952, y), (952, 193), (985, 193)])
        box(991, 144, 241, 98, "同一外部评测", "RewardBench 各分项", "clay")
        c.footer(
            "两条路线使用相匹配的数据。作者还检验先作回归初始化、再进行强度加权训练的组合。"
        )
    elif n == 20:
        box(44, 140, 215, 101, "同一道调查题", "固定选项与顺序处理")
        for y in [137, 248]:
            arr([(260, 191), (295, 191), (295, y), (332, y)])
        box(339, 100, 285, 79, "Pew 受访者", "按人群统计每项作答比例", "teal")
        box(339, 210, 285, 79, "语言模型", "归一化候选选项的生成概率", "blue")
        for y in [140, 250]:
            arr([(624, y), (665, y), (665, 193), (707, 193)])
        box(714, 141, 242, 101, "比较分布距离", "顺序选项考虑距离", "clay")
        arr([(957, 191), (992, 191)])
        box(996, 141, 234, 101, "按群体和议题分析", "谁的意见更接近模型")
        c.footer("同一模型可能在不同议题上接近不同群体；只比较最常见选项会丢失其余回答的比例。")
    elif n == 21:
        box(39, 138, 218, 100, "同一数学题", "采样 N 个解答")
        for y in [138, 246]:
            arr([(258, 190), (304, 190), (304, y), (353, y)])
        box(360, 100, 366, 78, "过程监督 PRM", "人评中间步骤，组合步骤正确概率", "teal")
        box(360, 209, 366, 78, "结果监督 ORM", "按最终答案是否正确训练评分器", "blue")
        for y in [139, 248]:
            arr([(727, y), (775, y), (775, 191), (822, 191)])
        box(
            829,
            138,
            395,
            101,
            "固定候选池的 Best-of-N",
            "各评分器独立选答，核对所选答案",
            "clay",
        )
        c.footer("过程奖励依赖步骤标签。论文也给出多数投票对照，并报告候选数量改变后的解题率。")
    elif n == 22:
        txt(49, 116, "R1-Zero", 24, TEAL, True, "lm")
        box(236, 84, 407, 76, "准确性规则", "数学答案核验、代码编译与测试", "teal")
        box(699, 84, 525, 76, "格式规则", "检查推理文本是否置于指定标签内", "teal")
        txt(49, 244, "完整 R1", 24, RUST, True, "lm")
        stages = [
            ("冷启动数据", "监督微调"),
            ("推理强化学习", "保留可核验奖励"),
            ("拒绝采样与 SFT", "加入通用样本"),
            ("全场景强化学习", "结合规则与偏好奖励"),
        ]
        for j, (t, desc) in enumerate(stages):
            x = 211 + j * 260
            box(x, 202, 228, 82, t, desc, "clay" if j == 3 else "white")
            if j < 3:
                arr([(x + 229, 243), (x + 254, 243)])
        c.footer(
            "两套系统的训练阶段和反馈来源不同。R1-Zero 的规则设定不能概括完整 R1 的全场景训练。"
        )
    else:
        raise KeyError(n)


def crop(rec):
    p = ROOT / ".cache" / "papers" / f"{rec['id']:02}-{rec['key']}.pdf"
    if hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
        raise ValueError(p)
    with pymupdf.open(p) as doc:
        pg = doc[rec["page"] - 1]
        pg.get_pixmap(
            matrix=pymupdf.Matrix(4, 4), clip=pymupdf.Rect(rec["clip_pt"]), alpha=False
        ).save(ROOT / rec["img"])


def cover():
    """Plot the two observed proportions for the homepage."""
    rows = list(
        csv.DictReader(
            (ROOT / "results/extended/reward_coverage.csv").open(encoding="utf-8-sig")
        )
    )
    im = Image.new("RGB", (1440, 390), "#103643")
    d = ImageDraw.Draw(im)

    def t(x, y, s, size, color="#F9FCF7", weight=False, anchor="lm"):
        d.text((x, y), s, font=font(size, weight), fill=color, anchor=anchor)

    mint = "#84E3CB"
    clay = "#FFB494"
    muted = "#B4D0CE"
    d.rectangle((0, 0, 14, 390), fill=mint)
    t(63, 58, "大语言模型  /  人类反馈与偏好数据", 21, mint, True)
    t(60, 144, "模型分差越大，", 62, weight=True)
    t(60, 226, "人就越认同吗？", 62, weight=True)
    t(66, 331, "HH-RLHF  ·  同一奖励模型  ·  每类 256 对回答", 21, muted)
    d.line((683, 42, 683, 347), fill="#467176", width=2)
    t(746, 51, "与人工偏好标签的吻合率", 23, weight=True)
    x1, x2 = 882, 1213
    for v in (40, 50, 60, 70):
        y = 289 - (v - 35) * 5.1
        d.line((821, y, 1316, y), fill="#365A64", width=1)
        t(804, y, f"{v}%", 16, muted, anchor="rm")
    retained = {float(r["coverage"]): r for r in rows}
    for task, key, col in [("有用性", "helpful_rate", mint), ("无害性", "harmless_rate", clay)]:
        values = [float(retained[fraction][key]) * 100 for fraction in (1.0, 0.25)]
        y1, y2 = [289 - (v - 35) * 5.1 for v in values]
        d.line((x1, y1, x2, y2), fill=col, width=6)
        for x, y in [(x1, y1), (x2, y2)]:
            d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=col)
        t(x1 - 3, y1 - 24, f"{values[0]:.1f}%", 20, col, True, anchor="mm")
        t(x2 + 15, y2, task + "  " + f"{values[1]:.1f}%", 20, col, True)
    t(x1, 334, "所有回答对", 20, muted, anchor="mm")
    t(x2, 334, "各组分差前 25%", 20, muted, anchor="mm")
    im.save(HERE / "cover.png", optimize=True)


def summeval_panel():
    """Show the rating design per summary. Each mark represents one rating, not a score."""
    image = Image.new("RGB", (1320, 565), "white")
    draw = ImageDraw.Draw(image)
    ink, muted, rule = "#17333B", "#486068", "#DAE3E3"

    def label(x, y, text, size, *, heavy=False, color=ink, anchor="lm"):
        draw.text((x, y), text, fill=color, font=font(size, heavy), anchor=anchor)

    label(38, 46, "100 篇新闻  ×  16 个系统  =  1,600 份摘要", 41, heavy=True)
    draw.line((38, 91, 1278, 91), fill=rule, width=3)
    label(40, 147, "评价维度", 35, heavy=True)
    label(40, 201, "每份摘要", 27, color=muted)
    rows_y = [264, 326, 388, 450]
    for y, name in zip(rows_y, ("连贯性", "事实一致性", "流畅性", "相关性")):
        draw.line((38, y + 32, 1278, y + 32), fill=rule, width=2)
        label(40, y, name, 34)

    def rating_group(positions, group, color):
        center = (positions[0] + positions[-1]) / 2
        label(center, 148, group, 36, heavy=True, anchor="mm", color=color)
        for rater, x in enumerate(positions, start=1):
            label(x, 201, str(rater), 27, anchor="mm", color=muted)
            for y in rows_y:
                draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=color)

    rating_group([379, 470, 561], "3 位专家", "#006D72")
    rating_group([785, 876, 967, 1058, 1149], "5 位众包评审", "#3E6082")
    label(40, 524, "列为评审员；每个圆点代表一项 1–5 分的评分。", 29, color=muted)
    image.save(HERE / "summeval-panel.png", optimize=True)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--font")
    args = args.parse_args()
    configure(args.font)
    data = json.loads((HERE / "index.json").read_text("utf-8"))
    rows = {
        int(r["id"]): r
        for r in csv.DictReader((ROOT / "literature/papers.csv").open(encoding="utf-8-sig"))
    }
    for rec in data:
        if (ROOT / rec["img"]).parent != HERE:
            continue
        if rec["kind"] == "original-crop":
            crop(rec)
        else:
            author = rows[rec["id"]]["authors"].split(" | ")[0].split(",")[0].split()[-1]
            c = Canvas(rec["title"], f'{author} et al.   /   {rows[rec["id"]]["year"]}')
            mechanic(rec["id"], c)
            c.im.save(ROOT / rec["img"])
    cover()
    summeval_panel()
    print("Rebuilt local atlas images.")


if __name__ == "__main__":
    main()
