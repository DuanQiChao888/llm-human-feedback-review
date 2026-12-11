# 大语言模型的偏好学习与奖励评测

这个项目研究大语言模型奖励分数与人的判断何时一致。HelpSteer2 用来比较属性评分与直接偏好，HH-RLHF 用来检验排序能否跨任务迁移，SummEval 用来观察增大选答预算后专家评价如何变化。资源包括 **24 篇研究的逐篇方法图**、15 个作者仓库的实现定位，以及逐题数值和复算代码。

[固定候选选答](experiments/selection_bias/README.md)　·　[同题排序](experiments/comparison/README.md)　·　[逐题结果](results/)　·　[24 篇图解](literature/README.md)　·　[复算入口](#复现)

## 增大选答预算后，奖励与专家评分怎样变化？

在 SummEval 的 100 篇新闻中，每篇从 16 个摘要系统的输出里固定 8 份不同摘要。在同一组 1、2、4、8 个候选里，分别让冻结的 HH-GPT-2 选分数最高的摘要，或均匀随机选一份。选完再查 SummEval 三位专家已经给出的连贯性、事实一致性、流畅性和相关性评分。候选越多，最高奖励按定义只会持平或上升，外部专家分则有可能朝相反的方向变化。

当 **N = 8**，奖励择优比同池随机高 **0.533 个代理分单位**，所选摘要的专家均分却从 **4.123 降至 3.940**（1–5 分）。配对差为 **−0.183 分**，按文章重抽的 95% 区间为 **[−0.336, −0.029]**。事实一致性的差值最大，为 −0.571 分。逐篇看，51 篇平均升了 0.424 分，48 篇平均降了 0.831 分，另 1 篇持平。本比较测量对话奖励模型重排既有新闻摘要的表现。

<p>
  <a href="results/selection_bias/selection_curve.png"><img src="figures/overview/selection-proxy.png" alt="四种预算下奖励择优相对随机选择的代理分增量，点击查看两种策略各自的分数" width="352"></a>
  <a href="results/selection_bias/selection_curve.png"><img src="figures/overview/selection-expert.png" alt="四种预算下奖励择优相对随机选择的专家平均分增量，点击查看两种策略各自的分数" width="352"></a>
</p>

[两种策略的得分曲线](results/selection_bias/selection_curve.png) · [四项专家分的变化](results/selection_bias/expert_dimensions.png) · [逐篇分差图](results/selection_bias/document_gains.png) · [逐篇数据](results/selection_bias/per_document.csv) · [预算间差值](results/selection_bias/budgets_intervals.csv) · [复算](experiments/selection_bias/README.md)

## 评分与偏好

同一批回答可以有两种独立记录：评审先分别给回答打分，也可以直接在两份回答中选一份。把两套标注按问题和回答原文连接后，有用性分差与偏好强度的相关系数为 **0.9024**。两份回答同分时，仍有 **1,119 / 2,450** 对在直接比较中分出了胜负。左图的方框标出同分的一行，右图在完全相同的候选上更换评分属性。

<p>
  <a href="results/paper_reproduction/joined_heatmap.png"><img src="figures/overview/joint-ratings.png" alt="9,125 对回答的有用性分差与直接偏好。点击查看全图及逐格占比。" width="352"></a>
  <a href="results/paper_reproduction/attribute_correlations.png"><img src="figures/overview/attribute-profile.png" alt="五项属性与偏好强度的相关系数概览。点击查看按数据划分的结果。" width="352"></a>
</p>

逐格舍入至百分数小数点后一位，9 × 7 热图的全部 63 个数值与发表图一致。[从原始数据重建图 1](experiments/paper_reproduction/README.md) · [63 格读数](results/paper_reproduction/heatmap.csv) · [五项属性](results/paper_reproduction/attributes.csv)

## 同题排序与跨任务迁移

在 HH-RLHF 的有用性、无害性测试中各固定 256 对回答。词项排序器只更换训练域，保持模型形式和 8,000 对训练预算相同。按测试任务分别看，同域训练的吻合率比跨域训练高 **23.83** 和 **23.24** 个百分点。

<p>
  <a href="results/comparison/domain_transfer.png"><img src="figures/overview/task-transfer.png" alt="两类训练数据在两项测试任务上的四组吻合率。点击查看命中数和分母。" width="352"></a>
  <a href="results/training_stability/domain_stability.png"><img src="figures/overview/training-stability.png" alt="三种训练规模下，成对比较八次训练重抽的同域优势。点击查看完整图与评价区间。" width="352"></a>
</p>

再用此前未评测的 2,082 个有用性前文和 2,044 个无害性前文检验这个差异。按八个种子重抽训练数据，8,000 对预算下的平均同域优势分别为 **20.37** 和 **23.05** 个百分点。右图横线表示八次训练的最小值到最大值。另按测试前文配对重采样估计评价区间。两个训练域的提示主题、回答风格与偏好目标一起变化，这个差值衡量它们的整体迁移代价。[重抽协议](experiments/training_stability/README.md) · [逐种子结果](results/training_stability/by_seed.csv) · [训练极差与测试区间](results/training_stability/summary.csv)

## 评分器与样本筛选

同样的 512 对上，HH-GPT-2 与有用性、无害性标签的吻合率分别为 65.43% 和 63.28%。对另一个冻结模型 DeBERTa，只保留分差最高的四分之一后，有用性吻合率升到 71.88%，无害性降到 37.50%。后者的配对变化区间包含零。选择评分器和选择哪些题进入统计，改变的是两种不同的量。

<p>
  <a href="results/comparison/matched_agreement.png"><img src="figures/overview/scorer-agreement.png" alt="五种排序办法在相同人工偏好对上的吻合率。点击查看逐任务置信区间。" width="352"></a>
  <a href="results/extended/reward_coverage.png"><img src="figures/overview/score-coverage.png" alt="固定评分器保留高分差后的两任务吻合率。点击查看全部条件和区间。" width="352"></a>
</p>

| 比较 | 固定条件 | 数据与实现 |
|---|---|---|
| 长度、两套词项排序器、DeBERTa、HH-GPT-2 | 同题、同候选、同发布标签，平局计半 | [逐方法得分](results/comparison/agreement.csv) · [同题差与 95% 区间](results/comparison/paired_differences.csv) |
| 500、2,000、8,000 对训练样本 | 相同测试题、嵌套训练样本、同一损失 | [学习曲线](results/comparison/training_budget.png) · [训练规模与迁移](results/comparison/budget_transfer.csv) |
| 完整对话与仅末轮回答 | 同一 GPT-2 权重、同一候选、512 词元上限 | [输入消融与截断数](results/comparison/context_ablation.csv) · [运行配置](experiments/comparison/README.md) |
| 保留全部与筛选高分差 | 同一冻结模型、每个任务内按分差分档 | [每档分子和分母](results/extended/reward_coverage.csv) · [配对变化](results/extended/coverage_change.csv) |

## 从方法图读论文

<p>
  <a href="literature/README.md#paper-05"><img src="figures/papers/instructgpt.png" alt="InstructGPT 的示范、偏好建模和策略更新，按论文图 2 重绘" width="345"></a>
  <a href="literature/README.md#paper-09"><img src="figures/papers/dpo.png" alt="DPO 与显式奖励建模，Rafailov 等原图 1，CC BY 4.0" width="345"></a>
</p>

| 阅读线索 | 代表工作 |
|---|---|
| 同一条人类偏好怎样用于训练？ | [InstructGPT](literature/README.md#paper-05) · [DPO](literature/README.md#paper-09) · [RLAIF](literature/README.md#paper-17) |
| 谁在判断，判断时能看见什么？ | [WebGPT](literature/README.md#paper-04) · [PRISM](literature/README.md#paper-15) · [HelpSteer2-Preference](literature/README.md#paper-18) |
| 评价器换了，分数还能怎样解释？ | [奖励过度优化](literature/README.md#paper-10) · [长度控制评价](literature/README.md#paper-14) · [RewardBench](literature/README.md#paper-16) |

逐篇图解附原文页码、图号和作者发布的代码或数据。上方左图据 Ouyang 等重绘，右图为 Rafailov 等原图（CC BY 4.0）。[全部 24 篇](literature/README.md) · [作者图版与许可](figures/papers/README.md) · [已发表的实验对照](evidence/published/README.md) · [BibTeX](literature/bibliography.bib)

## 复现

[![复算状态](https://github.com/DuanQiChao888/llm-human-feedback-review/actions/workflows/verify-results.yml/badge.svg?branch=main)](https://github.com/DuanQiChao888/llm-human-feedback-review/actions/workflows/verify-results.yml)

在仓库根目录运行下面一行。仅需 Python 标准库，就能离线核对各实验收据登记的逐题得分、汇总表和运行记录的 SHA-256。

```bash
python experiments/verify_results.py --all
```

要从逐题记录重新计算数值和区间，可用 NumPy 在 CPU 上运行 [选答预算核验](experiments/selection_bias/README.md) 或 [任务迁移核验](experiments/training_stability/README.md)。要从原始标注重建 HelpSteer2-Preference 热图，使用 Python 3.10 或以上，首次运行下载作者同一版本的三份文件。

```bash
python experiments/paper_reproduction/run.py
python experiments/verify_results.py --results results/paper_reproduction --receipt results/paper_reproduction/reproduction.json
```

| 入口 | 内容 |
|---|---|
| [基础统计](experiments/README.md) · [分歧与分档](experiments/extended/README.md) | 长度基线、逐票分歧、聚合规则、分差与数据覆盖率 |
| [同题方法比较](experiments/comparison/README.md) · [冻结模型](experiments/neural/README.md) | CPU 训练、GPU 推理、逐题索引、配对重采样与环境校验 |
| [文献数据](literature/papers.csv) · [实现定位](methods/README.md) · [上游快照](upstream/README.md) | 论文版本、代码行号、下载和校验方式 |
| [首页图绘制](figures/overview/build.py) · [来源与统计单位](figures/README.md) | 从 CSV 重新生成缩略图，查看全尺寸图与原始分母 |

原创代码按 [MIT](LICENSE) 发布。论文图版、第三方代码、数据与模型分别遵循[图版登记](literature/atlas/index.json)、[上游仓库](upstream/README.md)和各自发布页中的许可。
