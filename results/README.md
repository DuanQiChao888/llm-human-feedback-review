# 逐题数据与统计口径

[模型规模与 KL 约束](scaling/README.md)汇集 0.5B 与 1.5B 的[排序结果](scaling/comparison/reward_summary.csv)、[达标曲线](scaling/inference/trajectories.csv)、[交互差](scaling/inference/interactions.csv)与[固定复评](scaling/comparison/fixed_15_by_prompt.csv)。

[首页](../README.md) · [实验协议](../experiments/README.md) · [制图与数据来源](../figures/README.md)

三套数据分别以回答对、对话前文和新闻为统计单位。表中涉及的候选、标注和模型版本见 [HH-RLHF 与偏好标注清单](../experiments/data-lock.json)、[HelpSteer2 复算记录](paper_reproduction/reproduction.json)和 [SummEval 输入清单](../experiments/selection_bias/data-lock.json)。下面的命令均从仓库根目录运行。

## 奖励与策略训练

[逐对预测](p0/rm_predictions.csv)以方法、训练种子和回答对编号为键。[在线评测](p0/heldout_values.csv)以 KL 档位、种子、更新步和提示编号为键。[统计结果](p0_analysis/README.md)按回答对或提示配对，保留各种子间的关联。

## SummEval

每篇新闻有 8 份固定摘要。按 `article_id` 与 `system_id` 两列连接[候选与评分](selection_bias/candidates.csv)和 [DeBERTa 打分](selection_bias/scorer_transfer/scores.csv)，得到同一批 800 份摘要的奖励与人工评分。两份表内的词元数分别由各自的分词器给出。

| 字段或文件 | 行单位与含义 |
|:--|:--|
| `reward`、`deberta` | 两个冻结模型在各自输入条件下给单份摘要的原始分数。各自用于同篇排序，量尺不同 |
| `deberta_swap`、`deberta_blank` | 以 `swap_id` 指定的新闻开头替换原文，或清空正文。两者都保留指令和摘要 |
| `expert_mean`、`crowd_mean` | 每份摘要的 3 位专家、5 位众包评审分别给出四项 1–5 分的评分。各组内部等权平均 |
| [各预算结果](selection_bias/scorer_transfer/summary.csv) | 每种输入、候选数和指标一行。`paired_gain` 为最高奖励选答减同一子集内的均匀随机期望 |
| [方法间差值](selection_bias/scorer_transfer/paired.csv) · [首选重合率](selection_bias/scorer_transfer/agreement.csv) | 每篇先枚举大小为 N 的所有子集再取均值。分差方向为 `left − right` |
| [逐篇正文对照](selection_bias/scorer_transfer/context_by_article.csv) | 同一篇新闻与同一预算一行。`switch_rate` 为改变首选的子集占比，`expert_gap` 为对应正文减错配正文的专家分差 |
| [预算间对照](selection_bias/scorer_transfer/context_budget.csv) | `delta` 为同一指标在大预算与小预算间的差。改选率用 0–1 比例，乘 100 后为百分点 |
| [评审分差](selection_bias/scorer_transfer/panel_contrasts.csv) | 每篇先计算两种选法的分差。`difference` 为两组分差之差，即专家减众包 |
| [逐篇排序](selection_bias/scorer_transfer/panel_directions.csv) | 每篇新闻、每组对照一行，仅含八选一。`left_system` 与 `right_system` 为实际获选的系统编号 |
| [系统剔除](selection_bias/system_sensitivity.csv) | 每个系统、候选数、评分器和指标一行。`change` 为剔除后的择优收益减原收益，`removed=none` 为原始池 |

### 复核八选一的排序分歧

下段代码只用 Python 标准库。计数时先将选中同一份摘要的新闻单列，再对两份不同摘要比较评分。`rating_tie` 表示任一组的评分相同。`agree` 和 `oppose` 分别表示两组评分差同号和异号。

```python
import csv
from collections import Counter
from pathlib import Path

file = Path("results/selection_bias/scorer_transfer/panel_directions.csv")
with file.open(encoding="utf-8", newline="") as f:
    rows = [r for r in csv.DictReader(f)
            if (r["left"], r["right"]) == ("deberta", "gpt2")]
assert len(rows) == len({r["article_id"] for r in rows}) == 100
counts = Counter(r["direction"] for r in rows)
assert counts == {"same_summary": 17, "agree": 34, "oppose": 39, "rating_tie": 10}
print(counts)
```

在 83 篇选中不同摘要的新闻中，有 73 篇的两组评分都能区分高低。若检验排序冲突，39/83 的分母保留同分，39/73 的分母排除同分。若比较两种选法带给读者的平均分差，使用全部 100 篇，选中同一份的差值记为零。

### 从候选表还原一个散点

下例直接按候选编号取分，独立核对[首页](../README.md#摘要选答与人工评价)中排名相反的个案。两张表内的候选顺序不同，连接时使用系统编号。横坐标为两份摘要的专家均分差，纵坐标为众包均分差。

```python
import csv
from pathlib import Path

root = Path("results/selection_bias")
article = "cnn-test-e49792c337d3f4c13e22f710efa44cf6a4e59aba"

def scores(file):
    with (root / file).open(encoding="utf-8", newline="") as f:
        return {r["system_id"]: r for r in csv.DictReader(f) if r["article_id"] == article}

human = scores("candidates.csv")
model = scores("scorer_transfer/scores.csv")
assert human.keys() == model.keys() and len(human) == 8
left = max(model, key=lambda k: float(model[k]["deberta"]))
right = max(human, key=lambda k: float(human[k]["reward"]))
gap = [float(human[left][k]) - float(human[right][k]) for k in ("expert_mean", "crowd_mean")]
assert (left, right) == ("M0", "M11")
print(left, right, [round(x, 2) for x in gap])  # M0 M11 [2.67, -0.75]
```

### 抽样与区间

在 8 份摘要中不放回选取 1、2、4、8 份，分别有 8、28、70、1 个子集。10,700 个子集共享 100 篇新闻。每篇的全部子集先取平均，再对新闻等权汇总。不同预算之间也在同一篇内相减。

对应正文条件与错配正文条件共用各自目标新闻的可见长度。涉及错配的比较按 50 组新闻重抽，每组同时保留两篇。其他对照按 100 篇新闻重抽。固定候选和评分，按种子 731029 重抽 5,000 次，取 2.5% 和 97.5% 分位数。预算与评审对照给出逐项区间，系统剔除另给出 16 个系统的同时区间。

[输入窗口与打分记录](selection_bias/scorer_transfer/run.json) · [数值校验清单](selection_bias/scorer_transfer/reproduction.json) · [估计实现](../experiments/selection_bias/transfer_metrics.py) · [模型推理](../experiments/selection_bias/README.md#分片评分)

## HelpSteer2 与 HelpSteer2-Preference

| 文件 | 观察单位与连接键 |
|:--|:--|
| [五项分差](paper_reproduction/pairs.csv) | 9,125 个回答对。`source_line` 为原偏好文件的行号。评分差为 B 减 A，正偏好强度也指向 B |
| [热图计数](paper_reproduction/heatmap.csv) · [各项相关性](paper_reproduction/attributes.csv) | 热图各格分母为全部回答对。属性表按训练集、验证集和整体分别给出分母，`both_non_tied` 仅计两种判断都有胜负的回答对 |
| [验证集选票](helpsteer2_val_annotations.csv) | 448 对回答，1,521 票。`file_line_1based` 指向原文件，`validation_row_1based` 仅在验证集内编号 |
| [聚合结果](extended/aggregation_items.csv) · [列联表](extended/aggregation_cells.csv) | 用 `file_line` 对应原文件行号。原票按人数多数、按强度求和分别与发布方向比较 |

验证集第 1 对对应原文件第 8,678 行。五票为 −3、+1、+1、+1、−3。按人数计，B 得 3 票。按强度求和得 −3，指向 A。属性表里这对回答的有用性分差为 −1，直接偏好强度为 +1。[标注版本与配对方法](../experiments/paper_reproduction/README.md) · [三种聚合口径](../experiments/extended/README.md)

## HH-RLHF

| 文件 | 观察单位与连接键 |
|:--|:--|
| [末轮长度](hh_length_pairs.csv) · [有效样本](hh_length_summary.csv) | 按 `subset` 和 `source_line` 定位两个测试文件的原始行。按较长回答选，等长计半 |
| [DeBERTa](neural/pair_scores.csv) · [HH-GPT-2](comparison/gpt2_scores.csv) · [词项排序器](comparison/tfidf_scores.csv) | 两任务各 256 对。用子集和行号连接不同评分器，分差为 `chosen − rejected` |
| [逐题吻合](comparison/paired_outcomes.csv) · [方法差值](comparison/paired_differences.csv) | `task` 对应 `subset`。每题与标签相符计 1，平局计 0.5。只比较相同测试行 |
| [覆盖率](extended/reward_coverage.csv) · [变化区间](extended/coverage_change.csv) | 在每个任务内按 DeBERTa 绝对分差分档。最高四分位只保留每任务 64 对 |
| [留出预测](training_stability/predictions.csv.gz) · [种子结果](training_stability/by_seed.csv) · [汇总](training_stability/summary.csv) | 八次训练抽样、三个训练规模、两个训练域。`train_min` 和 `train_max` 给出八次结果的极值，`test_lo` 和 `test_hi` 按留出前文成对重抽 |

[训练与测试去重](../experiments/comparison/README.md) · [留出集抽样](../experiments/training_stability/README.md) · [全部离线核验命令](../README.md#复现指南)
