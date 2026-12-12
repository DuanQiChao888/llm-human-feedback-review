# 复算 HelpSteer2-Preference 原论文图 1

Wang 等先给每份回答单独评“有用性”，又让评审对同题的两个回答作成对选择。我们从作者发布的两套原始标注重新配对，核对论文图 1 的热图和相关系数，并把相同算法用于另外四项评分。[原文 §2 与图 1](https://arxiv.org/html/2410.01257v2#S2) · [固定数据版本](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a)

<a href="../../results/paper_reproduction/joined_heatmap.png"><img src="../../results/paper_reproduction/joined_heatmap.png" alt="从两份原始数据重建的9×7热图" width="410"></a>

将提示原文与候选回答原文共同作为键，只接收完全相同的文本并核对官方划分。单回答评分中有 1 条完全相同的重复记录。训练 8,677 对和验证 448 对均找到了两侧的五项评分。横轴是发布的 −3 至 +3 成对偏好，纵轴是 B 的有用性分减 A 的分。每格分母都是 9,125 对。

| 核对项 | 论文报告 | 本次重算 |
|---|---:|---:|
| 双方有用性分差与偏好强度的 Pearson 相关 | 0.9024 | 0.90239986 |
| 原图 9×7 个格子，保留一位百分数 | 63 格 | 63 格全部吻合 |
| 有用性同分的回答中仍有方向性偏好 | 45.5% | 1,119/2,450，45.67% |

原图将“有用性同分”标为总数的 26.8%，其中“有用性同分且偏好平局”标为 14.6%。用图面这两个已舍入数字反推得到 45.52%。这能解释舍入为什么足以造成上述小差值，作者未给出该句具体计算过程。[63 格逐一核对](../../results/paper_reproduction/heatmap.csv) · [汇总结果](../../results/paper_reproduction/summary.json)

## 五项评分属性

<a href="../../results/paper_reproduction/attribute_correlations.png"><img src="../../results/paper_reproduction/attribute_correlations.png" alt="两份官方划分上的五个属性相关性" width="490"></a>

每次只更换用于作差的评分属性，候选、方向和偏好标签完全相同。全数据的有用性、正确性、连贯性、复杂程度与详略程度分别为 0.902、0.878、0.587、0.170 和 0.010。后两项描述回答的写法；数值高本来就未必代表用户更喜欢。这一比较测两种人工测量的联系，训练和验证在此均只用于统计。[五属性明细及分母](../../results/paper_reproduction/attributes.csv)

## 重复记录与同分偏好

9,125 对回答来自 9,124 个不同提示。第 960 行和第 4,900 行共用提示，比较的回答不同。第 3,961 行的两份回答全文相同，发布的偏好强度却为 −1。复算图 1 时保留全部记录。另将这对相同回答剔除，有用性同分时分出胜负的比例为 1,118/2,449（45.65%），相关系数为 0.902416。

## 复现

在仓库根目录执行 `python experiments/paper_reproduction/run.py --verify`，即可从公开的逐题分差离线重算 63 个格子和五种属性在三个样本范围内的统计量。检查重复提示、回答全文和配对键时，使用下面的原始数据复算步骤。

分析部分需要 Python 3.10 及以上，只用标准库。脚本从作者数据仓库下载指定版本，并校验三个压缩文件的 SHA-256。`figure1_published.csv` 的 63 个数字来自原文公开图 1。另可用 NumPy、Matplotlib 和中文字体出图。

```bash
python experiments/paper_reproduction/run.py --out .cache/helpsteer-check
python experiments/verify_results.py --results .cache/helpsteer-check --receipt results/paper_reproduction/reproduction.json
```

已在 Linux 容器独立复跑，四份数值文件的 SHA-256 与本地逐份相同。公开的逐题表仅含原始行号、划分、评分差与偏好强度。[逐题数据](../../results/paper_reproduction/pairs.csv) · [复跑记录](../../results/paper_reproduction/reproduction.json)
