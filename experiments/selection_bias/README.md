# 固定候选池上的奖励选答

同一篇新闻有八份内容不同的机器摘要。让奖励模型从其中的一份、两份、四份或八份里选答，再查它所选摘要在既有人工评审中得了多少分。第一套评分器是用 HH 对话偏好训练的 GPT-2，第二套是 OpenAssistant DeBERTa-v3-base。两套流程共用同一批新闻和摘要。专家评分只在选答结束后使用。[SummEval 论文](https://aclanthology.org/2021.tacl-1.24/) · [作者数据说明](https://github.com/Yale-LILY/SummEval/tree/81b59ad53d63cb6009764240853c91235a44e238) · [奖励模型版本](https://huggingface.co/philomath-1209/gpt2-reward_model_hh-rlhf/tree/c0e0588f26668c4f95e63d5d309e9365afaeb9b8)

## 评分器与正文对照

<p align="center"><a href="../../results/selection_bias/scorer_controls.png"><img src="../../results/selection_bias/scorer_controls.png" alt="专家分差与八选一配对对照" width="600"></a></p>

| 对照 | N = 2 | N = 4 | N = 8 | 八选一配对 95% 区间 |
|:--|--:|--:|--:|--:|
| DeBERTa − GPT-2 | +0.229 | +0.360 | +0.473 | [+0.302, +0.643] |
| 对应新闻 − 错配新闻 | +0.022 | +0.056 | +0.058 | [−0.038, +0.159] |
| 对应新闻 − 无正文 | +0.002 | +0.023 | +0.016 | [−0.088, +0.114] |

表内为同篇选中摘要的专家综合分之差。N = 1 时三行都为零。两套评分器的训练数据、分词方式与输入模板同时变化。[DeBERTa 模型卡](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-base/tree/7dab4156e63944834c3aae169c3fe83955672cff)列出的训练资料包括摘要偏好数据。两者的差值反映整套评分流程的表现。八选一的众包综合分差为 +0.039 [−0.094, +0.180]，比专家分差小。模型各自的奖励分只在本模型和同一输入条件内比较。

**正文对照**固定 DeBERTa、任务指令和八份摘要。按正文词元数和新闻编号排序，相邻新闻配成 50 组。给每篇新闻分别提供对应原文的开头、另一篇等长的开头或仅保留任务指令。前两种输入共用可见长度，取两篇正文长度和剩余窗口的最小值。每池为最长摘要预留位置。800 份摘要都完整保留，78 篇新闻仅取开头，可见正文为 122–430 个词元。涉及换文的区间按 50 对新闻共同重抽，其余按 100 篇新闻重抽，各 5,000 次。

恢复对应新闻后，699/800 份摘要的奖励上升，92/100 篇新闻的池内平均奖励上升。给同一篇的每份摘要加上相同分数，排名会保持原样。逐对检查后，同篇 2,800 对摘要里有 946 对次序翻转，八选一有 72 篇更换首选。其中 40 篇专家分升高，30 篇降低，2 篇换了摘要但得分相同。另 28 篇首选相同。四选一的专家均分增量为 +0.056 [+0.006, +0.106]，八选一的区间包含零。各候选数的区间分别计算。

[各预算均值](../../results/selection_bias/scorer_transfer/summary.csv) · [同篇配对差](../../results/selection_bias/scorer_transfer/paired.csv) · [首选重合率](../../results/selection_bias/scorer_transfer/agreement.csv) · [分数与排序](../../results/selection_bias/scorer_transfer/context.csv) · [逐候选与错配编号](../../results/selection_bias/scorer_transfer/scores.csv)

## 评审群体与选答分差

固定新闻、候选子集和两种评分器的首选，分别查三位专家和五位众包评审对这些摘要的评分。每位评审按连贯性、事实一致性、流畅性和相关性给 1–5 分，四项等权。对每篇新闻，先在两组评审内部计算 DeBERTa 所选摘要减 HH-GPT-2 所选摘要的得分，再对两组的分差做配对比较。

<p align="center"><a href="../../results/selection_bias/panel_comparison.pdf"><img src="../../results/selection_bias/panel_comparison.png" width="635" alt="两种人工评分下的选答分差和逐篇方向，右图排除选中同一份摘要的 17 篇新闻"></a></p>

| 候选数 | 专家分差 | 众包分差 | 专家减众包 | 逐项 95% 区间 |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | [0, 0] |
| 2 | +0.229 | +0.006 | +0.223 | [+0.160, +0.289] |
| 4 | +0.360 | +0.022 | +0.338 | [+0.207, +0.464] |
| 8 | +0.473 | +0.039 | +0.435 | [+0.206, +0.657] |

表内分差用未舍入值计算，始终保留 100 篇新闻。八选一时，两种评分器有 17 篇选中同一份摘要。另 83 篇中，专家和众包评分的高低顺序相同 34 篇，相反 39 篇，至少一组同分 10 篇。图中圆点、菱形、方块分别表示这三类，面积随同一坐标的篇数变化。图右上和左下的 23、11 篇对应顺序相同，右下和左上的 29、10 篇对应相反。判定依据是各组均分，原数据没有这两份摘要的直接对决票。

区间按新闻重抽，评审记录固定。这个差值衡量两组现有评分对选答效果的估计相差多少。评审经验、尺度使用习惯和样本构成均可能影响差值。[逐篇选择与方向](../../results/selection_bias/scorer_transfer/panel_directions.csv) · [评审分差与区间](../../results/selection_bias/scorer_transfer/panel_contrasts.csv) · [计数示例](../../results/README.md#复核八选一的排序分歧)

## 正文互换与候选数

<p align="center"><a href="../../results/selection_bias/context_budget.pdf"><img src="../../results/selection_bias/context_budget.png" width="590" alt="四档候选数下换回对应新闻产生的改选率和专家分差"></a></p>

对同一篇新闻的同一组候选，计算换回对应新闻时首选是否改变，以及新旧首选的专家分差。先对每篇新闻的全部等大子集取均值，得到每一档预算的改选率和专家分差。再逐篇用较大预算的结果减较小预算的结果。这样可以直接估计两档间的变化，并保留二者在同一篇上的相关性。

| 预算变化 | 改选率变化（百分点） | 专家分差变化（分） |
|:--|--:|--:|
| 1 → 2 | +33.79 [+31.43, +36.36] | +0.022 [−0.004, +0.048] |
| 2 → 4 | +24.70 [+21.34, +28.04] | +0.034 [+0.001, +0.069] |
| 4 → 8 | +13.51 [+7.14, +19.94] | +0.003 [−0.066, +0.074] |

四选一时，改选率为 58.49%，专家分差为 +0.056。八选一时分别为 72.00% 和 +0.058。两档之差按 50 组互换新闻成对重抽 5,000 次。表内为探索性比较的逐项 95% 区间。图中误差线则是各预算估计值的区间。[逐篇估计](../../results/selection_bias/scorer_transfer/context_by_article.csv) · [六种预算组合](../../results/selection_bias/scorer_transfer/context_budget.csv) · [估计代码](transfer_metrics.py)

## 逐系统剔除

<p align="center"><a href="../../results/selection_bias/system_influence.png"><img src="../../results/selection_bias/system_influence.png" width="535" alt="两个评分器的逐系统剔除结果"></a></p>

对每个系统各做一次剔除。含该系统的文章从八份候选减到七份，其余文章保留八份。剔除前后都枚举相同大小的子集，在各自子集里重新算择优与随机的专家分差。图中每一点是剔除后的分差减去剔除前的分差。七选一是所有文章共同支持的最大预算。[结果表](../../results/selection_bias/system_sensitivity.csv)还给出二选一、四选一和事实一致性。表中 pool_count 与 wins_at_8 分别为原始八份候选中该系统出现和获选的篇数。

七选一时，移除 M20 使 GPT-2 的专家分差提高 0.149 分。DeBERTa 对 M11 的变化最大，移除后分差下降 0.087 分。分差会随随机基准移动。例如 DeBERTa 移除 M11 后，获选摘要的均分变化很小，随机均分却明显提高。判断一个系统的影响需要同时看这两个数值。

每次按文章重抽时，同一批索引同时用于原始估计和 16 个剔除估计。对每个评分器、候选数和指标，各取 5,000 次重抽中 16 个变化量相对原估计的最大绝对偏差，以其 95% 分位数为共同半宽。图中为这一组 16 个系统的同时区间。各模型、预算和指标间未做联合校正。数据表另列逐项区间，供复核。

## 候选与评价

- **固定池。** 作者标注文件中有 100 篇新闻、16 个系统、1,600 份摘要。文章 ID 与固定版本 CNN/DailyMail 测试集逐篇匹配。每篇按“固定种子／文章 ID／系统 ID”的 SHA-256 排序，依次选八个不同系统的不同摘要。去重依据 Unicode NFKC、大小写折叠和空白归一化后的全文。每篇只选一次，四档预算共享同一组八份原始回答。
- **选择规则。** 对八个候选的均匀随机排列取前 N 份。预算 N=1、2、4、8 各有 8、28、70、1 种不同前缀集合。枚举所有集合，在同一集合上分别取代理分最高者和均匀随机选答的精确期望。最高分并列时等概率处理。每个预算的边际期望等价于对所有嵌套顺序求平均。随机曲线恒定，N=1 两种方法必然相同。
- **GPT-2 输入。** 每篇用相同的摘要指令、同样长的文章开头和候选原文构成一批。512 词元的窗口先给该池最长摘要预留位置，且至少能容纳 32 个原文词元，再放入文章开头。模型卡声明的偏好训练数据是 HH；这项比较考察的是将对话奖励迁到新闻摘要后的表现。[数据及权重固定版本](data-lock.json) · [输入配方与种子](protocol.json)
- **独立评价。** 每份摘要有三份专家评分。分别平均连贯性、事实一致性、流畅性、相关性四个维度，再等权平均得到 1–5 分综合指标。四维等权是本分析的约定。附带的众包指标同样计算，使用每份摘要的五份众包记录。“独立”指评分来自既有的另一种评价过程；原作者说明部分争议样本在专家复评时可查看其他人第一轮的判断。三份评分不作为三个独立样本。
- **不确定性。** 100 篇文章等权。每篇先求同池两规则的差，再以文章为单位配对重抽 5,000 次。区间取 2.5% 和 97.5% 分位数。各预算共用抽样索引；区间以已经固定的候选池、权重和标注为条件。四维拆分和众包对照为次级描述，未作多重比较校正。

专家均分在某些维度接近量表上限。800 份固定摘要中，653 份的事实一致性均分已为 5，566 份的流畅性均分已为 5。这两项可上升的空间小，分数变化还需要结合连贯性、相关性与量表分布理解。结果表另外给出所选摘要的词元数，便于检查篇幅是否随预算变化。

## GPT-2 的选答分布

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

## 离线复算

在仓库根目录运行。核验只需 Python 与 NumPy，绘图另需 Matplotlib。中文字体可用 Noto Sans CJK SC 或微软雅黑。

```bash
python experiments/selection_bias/analyze.py --verify
python experiments/selection_bias/scorer_transfer.py --verify
python experiments/selection_bias/system_sensitivity.py --verify
python experiments/selection_bias/plot.py
python experiments/selection_bias/plot_controls.py
python experiments/selection_bias/plot_panels.py
```

## 双卡评分

实际运行采用 Python 3.10、CUDA 版 PyTorch 2.11、Transformers 4.41.2 和两张 RTX 3090。已有匹配的 CUDA 版 PyTorch 时，可按以下步骤运行。模型下载、数据校验与离线核验分开执行。将 0 和 1 换成可用的 GPU 编号，单卡也可以只传一个编号。

```bash
python -m pip install numpy pyarrow transformers==4.41.2 tokenizers==0.19.1 huggingface-hub==0.23.4 safetensors==0.4.5 sentencepiece==0.2.0
python experiments/selection_bias/fetch.py
python experiments/neural/fetch_model.py --model-dir .cache/deberta
python experiments/selection_bias/scorer_transfer.py --devices 0 1 --out .cache/transfer-run
python experiments/selection_bias/scorer_transfer.py --out .cache/transfer-run --verify
```

每对互换新闻在同一张卡上处理。两张卡各处理 50 篇、400 份候选和 1,200 个输入。[运行记录](../../results/selection_bias/scorer_transfer/run.json) · [文件摘要与重抽单位](../../results/selection_bias/scorer_transfer/reproduction.json) · [权重清单](../neural/model-lock.json)

以上命令复用已发布的 GPT-2 逐候选表。单独从头构造 GPT-2 基准可运行下列命令，输出写入独立目录。原始新闻与摘要留在本地缓存。

```bash
python experiments/selection_bias/fetch.py --with-model
python experiments/selection_bias/score.py --cache .cache/selection_bias --model-cache .cache/selection_bias --device cuda:0 --out .cache/gpt2-run
python experiments/selection_bias/analyze.py --out .cache/gpt2-run
```

[GPT-2 推理配置](../../results/selection_bias/inference.json) · [GPT-2 校验清单](../../results/selection_bias/reproduction.json) · [源数据版本](data-lock.json)
