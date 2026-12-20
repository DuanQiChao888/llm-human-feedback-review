# 大语言模型的偏好学习与奖励评测

[![复算状态](https://github.com/DuanQiChao888/llm-human-feedback-review/actions/workflows/verify-results.yml/badge.svg?branch=main)](https://github.com/DuanQiChao888/llm-human-feedback-review/actions/workflows/verify-results.yml)　[论文图解](literature/README.md)　·　[作者实现](methods/README.md)　·　[逐题数据](results/README.md)　·　[复现指南](#复现指南)　·　[图表索引](figures/README.md)

奖励模型和人选得一样，继续优化它的分数，回答就会更好吗？我们在 HelpSteer2 上训练奖励模型和生成策略，再用 SummEval 的人工评分检验固定候选下的选答收益。这里提供 [24 篇论文的方法图](literature/README.md)、[15 个作者仓库的实现](methods/README.md)和逐题评测记录。

| 模型与数据 | 样本与对照 |
|:--|:--|
| [Qwen2.5 · 0.5B / 1.5B](#奖励训练) | [五种奖励目标](#奖励训练) × 3 个种子，另有 [三档 KL 约束](#在线策略优化) × 2 个种子。共 30 次奖励训练、12 次在线训练，每次在线训练 200 步 |
| [SummEval](#摘要选答与人工评价) | 100 篇新闻，每篇 8 份摘要。[候选选择](experiments/selection_bias/README.md)与[评审分歧](results/selection_bias/scorer_transfer/panel_directions.csv) |
| [HelpSteer2](#属性评分与直接偏好) | 9,125 对回答，含 448 对验证样本。[五项评分](experiments/paper_reproduction/README.md)与[逐票记录](results/helpsteer2_val_annotations.csv) |
| [HH-RLHF](#跨任务排序) | 512 对测试回答，另留出 4,126 个对话。[同题排序](experiments/comparison/README.md)与[任务迁移](experiments/training_stability/README.md) |

## 奖励训练

把 0.5B 换成 1.5B 后，五种目标的平均吻合率提高了 **1.42–3.79 个百分点**。看标准 BT，三个种子合计改选 247 次，其中 131 次改对、116 次改错。与人一致的选择净增 15 次。

<p align="center">
  <a href="results/scaling/README.md#偏好排序"><img src="results/scaling/inference/scale_rm.png" width="710" alt="HelpSteer2 上五种奖励目标的吻合率和跨规模改选方向"></a>
</p>

[训练与复现](experiments/scaling/README.md)　·　[配对区间](results/scaling/comparison/reward_summary.csv)　·　[加权与偏好强度](results/scaling/inference/strength.csv)　·　[逐对预测](results/scaling/rm_predictions.csv)

## 在线策略优化

当 β 从 0.01 增至 0.20，第 200 步的 40 词达标率在 0.5B 上从 0 升至 **25%**，在 1.5B 上从 0 升至 **75%**。弱约束下，1.5B 到第 120 步才首次跌破半数，最终仍全部超长。

<p align="center">
  <a href="results/scaling/README.md#模型规模与-kl-约束"><img src="results/scaling/inference/scale_curves.png" width="740" alt="三档 KL 约束下两种模型的 40 词达标率，虚线为 0.5B，实线为 1.5B"></a>
</p>

[交互比较](results/scaling/inference/interactions.csv)　·　[截断与超长](results/scaling/README.md#停止条件)　·　[固定评分器复核](results/scaling/README.md#同一批回答换一套评分器)　·　[0.5B 实验](results/p0_analysis/README.md)

弱约束下，每种规模各有 96 份回答。换到 1.5B 后，被截断的回答从 94 份降到 29 份，自行结束但超长的回答从 2 份增加到 67 份。两种规模都收到了最多 40 词的系统指令。两套评分器只读取问题和回答。

<p align="center">
  <a href="results/scaling/comparison/fixed_15_by_prompt.csv"><img src="results/scaling/inference/scale_fixed.png" width="710" alt="固定 1.5B 评分器复评两个生成模型，后期在相同回答上比较两种评价器"></a>
</p>

将同一批 0.5B 的弱约束回答交给不同模型复评，从第 120 步到第 200 步，0.5B 有用性评分下降 0.039，1.5B 有用性评分上升 0.055。[逐题复核](results/scaling/README.md#同一批回答换一套评分器)给出观察区间和判分条件。

## 摘要选答与人工评价

每篇新闻给定八份摘要，分别让 DeBERTa 和 HH-GPT-2 选出奖励最高的一份。按三位专家的评分，DeBERTa 选中的摘要平均高 **0.473 分**。换成五位众包评审对同一批摘要的评分，差距缩小到 **0.039 分**。两组都按连贯性、事实一致性、流畅性和相关性打分，四项等权，范围为 1–5 分。

<p align="center">
  <a href="results/selection_bias/panel_comparison.pdf"><img src="results/selection_bias/panel_comparison.png" width="660" alt="DeBERTa 减 HH-GPT-2 的人工评分差。八选一时，两套模型在 83 篇新闻中选中了不同摘要，其中 39 篇的专家与众包评分方向相反。"></a>
</p>

左图的分差均为 DeBERTa 减 HH-GPT-2，竖线表示逐项 95% 区间。右图只画八选一时首选不同的 **83 篇**。右下角的 29 篇，专家给 DeBERTa 所选摘要更高分，众包评审给 GPT-2 所选摘要更高分。左上角 10 篇恰好相反。另有 34 篇两组排序相同，10 篇至少一组同分。重合的点按篇数放大。

在全部 100 篇新闻上，先逐篇计算两种选法的分差，再用专家分差减众包分差，平均为 **+0.435 分**，配对 95% 区间为 **[+0.206, +0.657]**。区间按新闻重抽，评审记录固定。两套评分器的训练数据、分词和输入格式也有差别。

[评分差与区间](results/selection_bias/scorer_transfer/panel_contrasts.csv) · [逐篇选择](results/selection_bias/scorer_transfer/panel_directions.csv) · [原始分项](results/selection_bias/candidates.csv) · [计算方法](experiments/selection_bias/README.md#评审群体与选答分差)

<details>
<summary><b>散点图中的一篇新闻</b>　右下角的 (2.67, −0.75)</summary>

新闻 <code>cnn-test-e49792c337d3…</code> 提到被告已定罪，量刑程序尚未开始。系统 M11 把量刑写成已经完成。下表将两套模型的首选与两组评审的综合分逐一对齐。

| 评分器 | 首选系统 | 专家 | 众包 |
|:--|:--|--:|--:|
| DeBERTa | M0 | 4.333 | 3.250 |
| HH-GPT-2 | M11 | 1.667 | 4.000 |

用未舍入值按列相减，就得到这个点的两个坐标。以新闻和系统编号为键，可将[候选评分](results/selection_bias/candidates.csv)、[模型输出分数](results/selection_bias/scorer_transfer/scores.csv)与[首选记录](results/selection_bias/scorer_transfer/panel_directions.csv)连接起来。[新闻与评审数据版本](experiments/selection_bias/data-lock.json)

</details>

### 候选数与奖励

从每篇的八份摘要中随机选一份，100 篇的专家均分期望为 4.123。将可选摘要数依次设为 1、2、4、8，枚举每篇所有等大的子集。在每个子集内，比较按奖励选出的摘要与随机选择的期望得分。

| 八选一 | 专家均分 | 相对随机的分差 | 配对 95% 区间 |
|:--|--:|--:|--:|
| HH-GPT-2 | 3.940 | −0.183 | [−0.336, −0.029] |
| DeBERTa，原新闻 | 4.413 | +0.291 | [+0.210, +0.368] |
| DeBERTa，等长错配新闻 | 4.355 | +0.232 | [+0.142, +0.320] |
| DeBERTa，无新闻正文 | 4.398 | +0.275 | [+0.180, +0.365] |

<p align="center">
  <a href="results/selection_bias/selection_curve.pdf"><img src="figures/overview/selection-proxy.png" width="336" alt="HH-GPT-2 的奖励增量随候选数增加而上升，八选一时为 0.533"></a>
  <a href="results/selection_bias/selection_curve.pdf"><img src="figures/overview/selection-expert.png" width="336" alt="HH-GPT-2 所选摘要的专家评分差在八选一时为负 0.183"></a>
</p>

HH-GPT-2 在更多候选中取最大值，自己的奖励分自然会上升。八选一时，下降最多的人工评分是事实一致性（−0.571）。逐篇拆开看，51 篇高于随机期望，平均高 0.424 分。48 篇低于随机期望，平均低 0.831 分。还有 1 篇持平。

[四档预算](results/selection_bias/scorer_transfer/summary.csv) · [四项专家评分](results/selection_bias/expert_dimensions.png) · [逐篇分差](results/selection_bias/document_gains.png) · [数据划分](experiments/selection_bias/protocol.json)

### 新闻正文与改选

固定 DeBERTa 和摘要，先给它另一篇新闻的等长开头，再换回本篇开头。八选一时有 72 篇改变首选。其中 40 篇的专家分提高，30 篇下降，2 篇得分相同。

<p align="center">
  <a href="results/selection_bias/context_budget.pdf"><img src="results/selection_bias/context_budget.png" width="595" alt="从四选一到八选一，换回原新闻后的改选率由 58.49% 升至 72.00%，专家分差由 0.056 变为 0.058"></a>
</p>

从四选一到八选一，改选率增加 **13.51 个百分点**，对应的专家分差只增加 **0.003 分**（95% 区间 [−0.066, +0.074]）。两项变化都先在同一篇内相减，再按 50 组互换新闻配对重抽。扩大候选集后，正文更常改变首选，专家评分的额外收益仍不确定。

[跨预算差值](results/selection_bias/scorer_transfer/context_budget.csv) · [逐篇估计](results/selection_bias/scorer_transfer/context_by_article.csv) · [逐候选打分](results/selection_bias/scorer_transfer/scores.csv) · [运行记录](results/selection_bias/scorer_transfer/run.json)

<details>
<summary><b>候选系统的影响</b>　逐一剔除 16 个摘要系统</summary>

系统 M20 的输出进入 47 篇新闻的候选池。八选一时，HH-GPT-2 有 28 次选中它，DeBERTa 只有 1 次。剔除前后都固定为七选一，重算每篇新闻的随机基准。移除 M20 后，HH-GPT-2 相对随机的专家分差从 −0.154 变为 −0.004。按未舍入值计算，变化为 +0.149 分，16 项同时区间为 [+0.039, +0.260]。

<p align="center"><a href="results/selection_bias/system_influence.pdf"><img src="results/selection_bias/system_influence.png" width="450" alt="分别剔除每个摘要系统后，两种评分器相对随机的专家分差变化"></a></p>

DeBERTa 对 M11 最敏感。移除 M11 后，获选摘要的均分由 4.417 变为 4.410，随机基准由 4.123 升到 4.203。相对收益的缩小主要来自随机基准上升。[逐系统结果](results/selection_bias/system_sensitivity.csv) · [同时区间](experiments/selection_bias/README.md#逐系统剔除)

</details>

## 属性评分与直接偏好

[Wang 等](literature/README.md#paper-18)发布了同一批回答的单项评分和直接偏好。按提示和回答原文对齐后，有用性分差与偏好强度的 Pearson 相关系数为 **0.9024**。在有用性同分的 2,450 对中，直接比较仍有 **1,119 对**分出了胜负。

<p align="center">
  <a href="results/paper_reproduction/joined_heatmap.png"><img src="figures/overview/joint-ratings.png" width="336" alt="回答 B 减 A 的有用性分差与偏好强度，框线标出同分行"></a>
  <a href="results/paper_reproduction/attribute_correlations.png"><img src="figures/overview/attribute-profile.png" width="336" alt="五项评分差与偏好强度的相关系数，正确性为 0.878，详略程度为 0.010"></a>
</p>

按原图精度舍入，9 × 7 个格子的占比与论文图 1 全部一致。直接使用逐题计数，同分仍有胜负的比例为 45.67%。若从已舍入的图面占比倒推，则约为 45.5%。

<details>
<summary><b>逐票实例</b>　同一题的多数意见与偏好强度</summary>

验证集首题要求仿照几个例子列出一长串古怪超能力。第一份回答列了 20 项并逐项解释，第二份列了 30 个短点子。两位评审各给第一份 3 级偏好，另外三位各给第二份 1 级偏好。按人数，第二份胜出。把偏向第一份的票记负，五票强度的算术平均为 −0.6。发布标签为 +1。

448 道验证题共 1,521 票，188 题两侧都有人支持。发布为平局的 96 题中，85 题按人数可以分出胜负。[逐票记录](results/helpsteer2_val_annotations.csv) · [聚合方式](results/extended/aggregation_cells.csv) · [统计口径](experiments/extended/README.md)

</details>

[热图复算](experiments/paper_reproduction/README.md) · [逐格计数](results/paper_reproduction/heatmap.csv) · [属性相关性](results/paper_reproduction/attributes.csv) · [原始标注版本](experiments/data-lock.json)

## 跨任务排序

HH-RLHF 的有用性与无害性任务各固定 256 对回答。用同一种词项排序器、同样的 8,000 对训练预算，改变训练任务。下表报告与各任务发布标签的吻合率，平局计半。

| 测试任务 | 同任务训练 | 跨任务训练 | 同域优势 | 留出对话的平均同域优势 |
|:--|--:|--:|--:|--:|
| 有用性 | 61.33% | 37.50% | 23.83 个百分点 | 20.37 个百分点 |
| 无害性 | 62.89% | 39.65% | 23.24 个百分点 | 23.05 个百分点 |

<p align="center">
  <a href="results/comparison/domain_transfer.png"><img src="figures/overview/task-transfer.png" width="336" alt="两种训练任务与两种测试任务的交叉对照"></a>
  <a href="results/training_stability/domain_stability.png"><img src="figures/overview/training-stability.png" width="336" alt="三种样本量、八个随机种子下的同域优势，横线为训练抽样极差"></a>
</p>

最后一列另用 2,082 个有用性和 2,044 个无害性前文，取八次重抽训练集的平均值。两类任务的提示主题、写作风格和标注要求都变了，差值反映这些变化合在一起的迁移代价。

[逐题得分](results/comparison/paired_outcomes.csv) · [方法间配对差](results/comparison/paired_differences.csv) · [训练抽样](results/training_stability/by_seed.csv) · [留出集区间](results/training_stability/summary.csv)

<details>
<summary><b>冻结模型与样本筛选</b>　五种排序方法、上下文与分差</summary>

<p align="center">
  <a href="results/comparison/matched_agreement.png"><img src="figures/overview/scorer-agreement.png" width="336" alt="长度、同域与异域词项模型、DeBERTa 和 HH-GPT-2 的标签吻合率"></a>
  <a href="results/extended/reward_coverage.png"><img src="figures/overview/score-coverage.png" width="336" alt="按奖励分差筛选后，覆盖率和标签吻合率的关系"></a>
</p>

在相同的 512 对回答上，HH-GPT-2 与有用性、无害性标签的吻合率分别为 65.43% 和 63.28%。DeBERTa 只保留分差最高的四分之一后，有用性吻合率升至 71.88%，无害性降至 37.50%，每项只剩 64 对。后一个变化的配对区间跨过零。

[吻合数与分母](results/comparison/agreement.csv) · [完整对话与末轮回答](results/comparison/context_ablation.csv) · [筛选后的覆盖率](results/extended/reward_coverage.csv) · [配对变化](results/extended/coverage_change.csv)

</details>

## 论文与实现

[24 篇论文图解](literature/README.md)按论文版本列出方法图、图号、数据和实现。[15 个作者仓库](methods/README.md)的代码链接固定到具体提交和文件行。下图分别为 InstructGPT 训练流程重绘和 Rafailov 等的 DPO 原图（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。

<p align="center">
  <a href="literature/README.md#paper-05"><img src="figures/papers/instructgpt.png" width="312" alt="InstructGPT 的示范、排序与策略更新"></a>
  <a href="literature/README.md#paper-09"><img src="figures/papers/dpo.png" width="362" alt="DPO 与显式奖励建模的训练流程对照"></a>
</p>

| 研究主题 | 代表工作 |
|:--|:--|
| 人类比较与策略学习 | [轨迹偏好](literature/README.md#paper-01) · [摘要偏好](literature/README.md#paper-03) · [InstructGPT](literature/README.md#paper-05) · [DPO](literature/README.md#paper-09) |
| 评审、属性与人群差异 | [WebGPT](literature/README.md#paper-04) · [PRISM](literature/README.md#paper-15) · [HelpSteer2-Preference](literature/README.md#paper-18) |
| 评价偏差与优化 | [奖励过度优化](literature/README.md#paper-10) · [长度控制](literature/README.md#paper-14) · [RewardBench](literature/README.md#paper-16) · [奖励集成](literature/README.md#paper-24) |
| 监督来源与粒度 | [RLAIF](literature/README.md#paper-17) · [过程监督](literature/README.md#paper-21) · [DeepSeek-R1](literature/README.md#paper-22) · [证明检查](literature/README.md#paper-23) |

[论文实验表与图版](evidence/published/README.md) · [文献清单](literature/papers.csv) · [BibTeX](literature/bibliography.bib) · [源码快照](upstream/README.md)

## 复现指南

实验平台配备 6 张 RTX 3090（每张 24 GB）。[跨规模比较](results/scaling/README.md)包含 38,400 条训练轨迹对应的逐步统计、6,336 条留出评测和配对区间。

从仓库根目录运行。第一条命令用 Python 标准库核对发布文件的 SHA-256。安装 NumPy 后即可离线重算各组统计量和置信区间。

```bash
python experiments/verify_results.py --all
python experiments/p0/verify.py
python experiments/scaling/verify.py
python -m pip install numpy==2.1.3
python experiments/paper_reproduction/run.py --verify
python experiments/comparison/summarize.py --verify
python experiments/training_stability/verify.py
python experiments/selection_bias/analyze.py --verify
python experiments/selection_bias/scorer_transfer.py --verify
python experiments/selection_bias/system_sensitivity.py --verify
```

| 从头运行 | 输入和环境 |
|:--|:--|
| [0.5B](experiments/p0/README.md) · [1.5B 与固定复评](experiments/scaling/README.md) · [配对分析](results/scaling/README.md#复算) | 训练需要 CUDA。复算配对统计及作图只需 CPU |
| [重建论文图 1](experiments/paper_reproduction/README.md) · [长度与逐票统计](experiments/README.md) | Python 3.10+，首次下载固定版本的标注 |
| [训练排序器](experiments/comparison/README.md) · [更换训练样本](experiments/training_stability/README.md) | [固定依赖](experiments/comparison/requirements-cpu.txt)、HH-RLHF 两个基础子集 |
| [对话奖励打分](experiments/neural/README.md) · [摘要分片评分](experiments/selection_bias/README.md#分片评分) | CUDA、锁定的模型权重和输入版本，评分结果与汇总分开保存 |
| [绘制实验图](figures/README.md) · [首页缩略图](figures/overview/build.py) | Matplotlib 和中文字体，数据取自 [results](results/README.md) |

[持续集成](.github/workflows/verify-results.yml)在每次推送和拉取请求中核验结果。原创代码采用 [MIT 许可](LICENSE)。[论文图版](figures/papers/README.md)、[上游代码](upstream/README.md)、数据和模型的授权以各自发布页为准。
