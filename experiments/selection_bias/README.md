# 固定候选池上的奖励选答

同一篇新闻有八份内容不同的机器摘要。让奖励模型从其中的一份、两份、四份或八份里选答，再查它所选摘要在既有人工评审中得了多少分。运行使用 SummEval 专家标注和在 HH 对话偏好上训练的冻结 GPT-2 奖励模型。专家分从未进入打分提示、候选抽样或选答过程。[SummEval 论文](https://aclanthology.org/2021.tacl-1.24/) · [作者数据说明](https://github.com/Yale-LILY/SummEval/tree/81b59ad53d63cb6009764240853c91235a44e238) · [奖励模型版本](https://huggingface.co/philomath-1209/gpt2-reward_model_hh-rlhf/tree/c0e0588f26668c4f95e63d5d309e9365afaeb9b8)

## 候选与评价

- **固定池。** 作者标注文件中有 100 篇新闻、16 个系统、1,600 份摘要。文章 ID 与固定版本 CNN/DailyMail 测试集逐篇匹配。每篇按“固定种子／文章 ID／系统 ID”的 SHA-256 排序，依次选八个不同系统的不同摘要。去重依据 Unicode NFKC、大小写折叠和空白归一化后的全文。每篇只选一次，四档预算共享同一组八份原始回答。
- **选择规则。** 对八个候选的均匀随机排列取前 N 份。预算 N=1、2、4、8 各有 8、28、70、1 种不同前缀集合。枚举所有集合，在同一集合上分别取代理分最高者和均匀随机选答的精确期望。最高分并列时等概率处理。每个预算的边际期望等价于对所有嵌套顺序求平均。随机曲线恒定，N=1 两种方法必然相同。
- **奖励输入。** 每篇用相同的摘要指令、同样长的文章开头和候选原文构成一批。512 词元的窗口先给该池最长摘要预留位置，且至少能容纳 32 个原文词元，再放入文章开头。模型卡声明的偏好训练数据是 HH；这项比较考察的是将对话奖励迁到新闻摘要后的表现。[数据及权重固定版本](data-lock.json) · [输入配方与种子](protocol.json)
- **独立评价。** 每份摘要有三份专家评分。分别平均连贯性、事实一致性、流畅性、相关性四个维度，再等权平均得到 1–5 分综合指标。四维等权是本分析的约定。附带的众包指标同样计算，使用每份摘要的五份众包记录。“独立”指评分来自既有的另一种评价过程；原作者说明部分争议样本在专家复评时可查看其他人第一轮的判断。三份评分不作为三个独立样本。
- **不确定性。** 100 篇文章等权。每篇先求同池两规则的差，再以文章为单位配对重抽 5,000 次。区间取 2.5% 和 97.5% 分位数。各预算共用抽样索引；区间以已经固定的候选池、权重和标注为条件。四维拆分和众包对照为次级描述，未作多重比较校正。

专家均分在某些维度接近量表上限。800 份固定摘要中，653 份的事实一致性均分已为 5，566 份的流畅性均分已为 5。这两项可上升的空间小，分数变化还需要结合连贯性、相关性与量表分布理解。结果表另外给出所选摘要的词元数，便于检查篇幅是否随预算变化。

## 数据与图

<a href="../../results/selection_bias/selection_curve.png"><img src="../../results/selection_bias/selection_curve.png" width="420" alt="奖励选答与同池随机选答的代理分及专家均分"></a>
<a href="../../results/selection_bias/expert_dimensions.png"><img src="../../results/selection_bias/expert_dimensions.png" width="352" alt="四项专家评分的同题差值与区间"></a>

主图实线和虚线分别给出奖励选答与同池随机的均值。各面板下方列出八选一相对随机选答的差值和按新闻配对重抽的 95% 区间。左轴是这一冻结模型的原始分数，取最大值本身就使其期望随预算不降。右轴是 1–5 分的人工评价，两轴斜率不能直接比较。分项图按预算使用相同的横轴。下图将八选一的 100 个逐篇专家分差从低到高排列。每根柱子对应一篇新闻，空心菱形标出持平的文章。

<a href="../../results/selection_bias/document_gains.png"><img src="../../results/selection_bias/document_gains.png" width="540" alt="八选一相对同篇随机期望的专家分差，48 篇更低、1 篇相同、51 篇更高"></a>

[各预算均值、差值和区间](../../results/selection_bias/summary.csv) · [相邻预算的增量](../../results/selection_bias/budgets_intervals.csv) · [逐文章结果](../../results/selection_bias/per_document.csv) · [800 个候选的系统 ID、分数与输入长度](../../results/selection_bias/candidates.csv)

| 候选数 | 奖励选答的代理分 | 奖励选答的专家综合分 | 专家综合分相对随机的差（95% 区间） |
| ---: | ---: | ---: | ---: |
| 1 | −0.334 | 4.123 | 0.000 [0.000, 0.000] |
| 2 | −0.147 | 4.081 | −0.041 [−0.075, −0.004] |
| 4 | 0.024 | 4.030 | −0.092 [−0.167, −0.015] |
| 8 | 0.200 | 3.940 | −0.183 [−0.336, −0.029] |

随机选的代理均分为 −0.334，专家综合分为 4.123。八选一时，按奖励选使代理分提高 0.533（95% 区间 [0.480, 0.593]），在同一批文章上的专家综合分却下降了 0.183。事实一致性的降幅最大，为 0.571 分。逐篇看，51 篇的专家综合分高于随机期望，1 篇持平，48 篇更低，平均差为负与各篇变化的幅度有关。五人众包综合分的差为 −0.046 [−0.135, 0.040]，区间包含零。

代理读取了全部 800 份候选摘要；限于输入窗口，100 篇新闻中有 70 篇只读了开头。所见分歧对应这一对话奖励模型、这批新闻和这八份候选的选答条件。

## 复跑

在仓库根目录，已有逐候选分数时，仅需 NumPy 即可复核全部数值。绘图另需 Matplotlib，安装中文字体可输出中文坐标。

```bash
python experiments/selection_bias/analyze.py --verify
python experiments/selection_bias/plot.py
```

从原始数据与权重重跑还需要 PyArrow、PyTorch、Transformers 和 safetensors。输入获取与模型权重校验复用同库的下载器。文章和摘要原文保存在本地缓存，不随结果发布。

```bash
python experiments/selection_bias/fetch.py --cache .cache/selection_bias --with-model
python experiments/selection_bias/score.py --cache .cache/selection_bias --model-cache .cache/selection_bias --device cpu --threads 4
python experiments/selection_bias/analyze.py
python experiments/selection_bias/analyze.py --verify
python experiments/selection_bias/plot.py
```

设备、模型版本、截断数量和用时见[实际推理记录](../../results/selection_bias/inference.json)。[结果校验记录](../../results/selection_bias/reproduction.json)可用于比对下载后的逐题输出。CPU 与 GPU 均可运行；跨设备浮点尾差可能改变极接近的代理分。
