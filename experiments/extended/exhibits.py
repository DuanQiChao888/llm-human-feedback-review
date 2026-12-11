"""Assemble machine-readable figure descriptions and report tables from the released groups."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2]/"results"/"extended"
HH = "https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
HS = "https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a/preference"
RM = "https://huggingface.co/OpenAssistant/reward-model-deberta-v3-base/tree/7dab4156e63944834c3aae169c3fe83955672cff"

def rows(name):
    with (OUT/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))

def pct(value):
    return str((Decimal(str(value))*100).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))+"%"

def write(name, data):
    (OUT/name).write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode("utf8"))

def figure(key,title,source,locator,credit,interpretation,cite_key):
    prefix = "results/extended/"+key
    return dict(key=key,title=title,img=prefix+".png",pdf=prefix+".pdf",source_url=source,
                locator=locator,credit=credit,interpretation=interpretation,cite_key=cite_key)

def main():
    stats=rows("reward_coverage")
    verify=lambda r,key:f"{r[key+'_wins']}/{r[key+'_pairs']}（{pct(Decimal(r[key+'_wins'])/Decimal(r[key+'_pairs']))}）"
    coverage_rows=[[str(int(100*float(r['coverage'])))+"%",*[verify(r,k) for k in ("helpful","harmless","pooled")]] for r in stats]
    bins = rows("length_bands")
    bands=["1 至 <1.25","1.25 至 <1.5","1.5 至 <2","≥2"]
    groups={k:[r for r in bins if r["subset"]==k] for k in ("helpful","harmless")}
    length_rows=[[band,groups['helpful'][i]['n_pairs'],pct(groups['helpful'][i]['rate']),
                  groups['harmless'][i]['n_pairs'],pct(groups['harmless'][i]['rate'])] for i,band in enumerate(bands)]
    sens=rows("truncation_sensitivity")
    sens_rows=[["有用性" if r['subset']=="helpful" else "无害性","全部" if r['condition']=="all" else "两侧输入完整",
                r['n_pairs'],pct(r['model_rate']),pct(r['length_rate'])] for r in sens]
    defs=[
        figure("length_ratio","回答长度比与人工偏好",HH,"helpful-base、harmless-base 测试集",
               "按长回答与短回答的末轮字符数比预先分为四档。点为较长者与发布标签的吻合率，线为按提示重采样的逐档 95% 区间。",
               "当长回答至少为短回答两倍时，有用性标签有 66.13%（855/1,293）选了长者，无害性仅 38.71%（480/1,240）。篇幅接近时，这两个比例为 48.78% 和 56.41%。错开平均值的线索集中在大长度差题中。每档的题目来自自然收集的回答，不能把差别解释成把同一个回答写长后的效果。","bai2022"),
        figure("aggregation_rules","两种聚合规则下的偏好标签",HS,"HelpSteer2-Preference 验证集，448 对、1,521 票",
               "根据逐票数据重算。每格为题数。行表示发布标签，列分别是按投票人数或按投票强度总和重算的三分类结果。",
               "发布的 352 个非平局全部与人数多数同向。在官方打成平局的 96 题中，人数多数会给 85 题选出胜者。若把 −3 到 +3 当作等距分值相加，有 8 个原先的胜者直接翻转，另有 1 个变为平局。两种算法复用了完全相同的票，差别来自标签汇总规则。","wang2025preference"),
        figure("reward_margin","评分分差与标签吻合率",RM,"HH-RLHF 测试集，两个任务各 256 对",
               "使用冻结的 OpenAssistant DeBERTa-v3-base 给固定回答打分，按任务内绝对分差排名，各档 64 对。误差线为提示级、固定分档的 95% 区间。",
               "有用性从低分差组到高分差组由 31/64 上升为 46/64，而无害性从 36/64 降为 24/64。绝对分差相对于其他题有多大，与相应任务上预测是否正确是两件事；把不同任务的原始分差直接当作正确概率缺少依据。","bai2022"),
        figure("reward_coverage","保留高分差回答对后的吻合率",RM,"同一组 512 对冻结奖励打分",
               "每个任务内独立保留分差绝对值排名靠前的回答对。两组每一档保留相同的题数，虚线按题数合并。",
               "各任务内只保留两份回答奖励分差绝对值最大的四分之一时，合并吻合率从 51.56% 升至 54.69%。分任务看，有用性从 58.98% 升至 71.88%，无害性则从 44.14% 降至 37.50%。合并后的上升遮住了无害性子样本的反向变化。无害性和合并两项变化的条件区间均跨零。","bai2022")]
    tables=[
        dict(key="coverage",title="同一评分器在不同保留比例下的表现",headers=["保留比例","有用性","无害性","等量合并"],rows=coverage_rows,
             note="分子为与 HH 发布胜者一致的回答对，分母为保留题数。按任务内绝对分差排序，行之间为嵌套子集。",interpretation=defs[3]["interpretation"]),
        dict(key="length_bands",title="字符数比与偏好标签",headers=["长短比","有用性对数","吻合率","无害性对数","吻合率"],rows=length_rows,
             note="等长按随机择一的期望计半。区间及原始胜负计数见 length_bands.csv。",interpretation=defs[0]["interpretation"]),
        dict(key="truncation",title="保留完整输入的敏感性分析",headers=["任务","输入","对数","奖励模型","长度规则"],rows=sens_rows,
             note="两种方法使用同一批回答。若历史或任一侧回答经过截断，该题不纳入完整输入子集。",interpretation="去掉所有截断题后，有用性上两种方法均为 57.72%；无害性上模型为 43.50%，长度为 48.17%。每个任务各去掉 10 对，完整输入样本仍未给出明确的模型平均优势。")]
    write("manifest.json",defs)
    write("tables.json",tables)

if __name__=="__main__":
    main()
