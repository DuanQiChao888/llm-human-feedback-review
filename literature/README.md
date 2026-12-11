# 图解 24 篇奖励与偏好研究

同一个“人更喜欢 A”的标签，可以来自轨迹片段、摘要、聊天回答，甚至一段解题步骤。这里把每篇研究放回各自的任务，给出方法图、图中判断依据和作者公开的实现或数据。图版中有 11 幅取自作者原图，13 幅按论文重绘。

[24 篇文献表](papers.csv) · [BibTeX](bibliography.bib) · [15 个作者仓库的实现位置](../methods/README.md)

| 阅读线索 | 论文 |
|---|---|
| 偏好怎样进入训练 | [01 轨迹片段](#paper-01) · [02 语言模型微调](#paper-02) · [03 摘要](#paper-03) · [04 WebGPT](#paper-04) · [05 InstructGPT](#paper-05) · [06 HH-RLHF](#paper-06) · [07 Sparrow](#paper-07) · [08 OpenAssistant](#paper-08) · [09 DPO](#paper-09) |
| 分数与胜率怎样解释 | [10 奖励过度优化](#paper-10) · [11 HelpSteer](#paper-11) · [12 HelpSteer2](#paper-12) · [13 Chatbot Arena](#paper-13) · [14 长度控制](#paper-14) · [15 PRISM](#paper-15) · [16 RewardBench](#paper-16) · [17 RLAIF](#paper-17) · [18 偏好强度](#paper-18) |
| 可验证性、优化与误差 | [19 RLHF 局限](#paper-19) · [20 OpinionQA](#paper-20) · [21 过程监督](#paper-21) · [22 DeepSeek-R1](#paper-22) · [23 形式化证明](#paper-23) · [24 奖励集成](#paper-24) |

第一次接触偏好学习，可以从 [03 的摘要训练](#paper-03) 和 [05 的指令微调](#paper-05) 开始。想理解为什么多人打分后仍会有分歧，可以连读 [12 的分项评分](#paper-12)、[15 的参与者与对话](#paper-15) 和 [18 的成对偏好](#paper-18)。[10](#paper-10) 与 [24](#paper-24) 使用学习式参照奖励，两篇适合放在一起比较。

<a id="paper-01" name="paper-01"></a>

### 01　Deep reinforcement learning from human preferences

Paul Christiano 等 · NeurIPS 2017 · [论文主页](https://arxiv.org/abs/1706.03741v4)

**一段行为的好坏能否由人比较，再由逐步奖励指导探索？**

<a href="atlas/christiano2017.png"><img src="atlas/christiano2017.png" alt="轨迹比较与逐步奖励" width="590"></a>

按原文重绘，见[第4–5页，§2.2](https://arxiv.org/pdf/1706.03741v4#page=4)。

标注者比较两段行为，奖励预测器拟合相对偏好，再用预测奖励更新策略。作者在 Atari 和模拟机器人任务上与可见环境回报对照。 研究对象是行为片段。迁移到语言任务时，回答的事实、措辞和语境会进入人工判断。

作者给出行为视频和案例，未在此入口核实完整训练源码。[作者项目说明](https://openai.com/index/learning-from-human-preferences/)

<a id="paper-02" name="paper-02"></a>

### 02　Fine-Tuning Language Models from Human Preferences

Daniel M. Ziegler 等 · arXiv 2019 · [论文主页](https://arxiv.org/abs/1909.08593v2)

**在续写和摘要上，偏好学习怎样兼顾新奖励和原先的语言分布？**

<a href="atlas/ziegler2019.png"><img src="atlas/ziegler2019.png" alt="四选一偏好与KL约束" width="590"></a>

按原文重绘，见[第3–4页，§2.1–2.4；第9–10页，§3.2.1](https://arxiv.org/pdf/1909.08593v2#page=3)。

作者用比较反馈微调语言模型。摘要系统能够通过选取原文句子取得良好的人类评价，抽取行为解释了部分表现。 情感续写、描述性续写和摘要分别有自己的提示与评价标准，复制率描述写法。

训练奖励模型与策略的 TensorFlow 实现，仓库提供训练入口与旧环境依赖。[作者代码](https://github.com/openai/lm-human-preferences)

<a id="paper-03" name="paper-03"></a>

### 03　Learning to summarize from human feedback

Nisan Stiennon 等 · NeurIPS 2020 · [论文主页](https://arxiv.org/abs/2009.01325v3)

**根据读者对 Reddit 摘要的选择训练的系统，能否迁移到新闻摘要？**

<a href="atlas/stiennon2020.png"><img src="atlas/stiennon2020.png" alt="摘要训练与跨域评价" width="590"></a>

按原文重绘，见[第3–5页，§3.1–3.4、图2；第7页，§4.2](https://arxiv.org/pdf/2009.01325v3#page=4)。

发布 64,832 个 TL;DR 摘要比较。人工偏好比较、奖励模型和 PPO 构成训练链，并在 CNN/Daily Mail 上测试跨域表现。 区分同分布的 Reddit 摘要评价与跨域新闻评价，需要同时说明人工参照、回答长度和生成预算。

包括奖励模型计算、推断与评测代码和数据入口。查阅 README 中实际开放的工件。[作者代码与数据说明](https://github.com/openai/summarize-from-feedback)

<a id="paper-04" name="paper-04"></a>

### 04　WebGPT: Browser-assisted question-answering with human feedback

Reiichiro Nakano 等 · arXiv 2021 · [论文主页](https://arxiv.org/abs/2112.09332v3)

**比较带证据的回答和人工答案时，评审能看到哪些材料？**

<a href="../figures/papers/webgpt.png"><img src="../figures/papers/webgpt.png" alt="WebGPT 的浏览与人工比较" width="590"></a>

按原文重绘，见[arXiv v3，第 3–4 页第 2、3 节及第 5–6 页第 4.1 节与图 2](https://arxiv.org/pdf/2112.09332v3#page=5)。

在 ELI5 上，评审将 175B 模型从 64 个候选中选出的回答与两种答案作比较。对 WebGPT 作者招募的示范者撰写的回答，模型胜率为 56%。换成 Reddit 最高票答案，胜率为 69%。浏览所得的引用可以同时呈给评分者。 两个数对应不同对照组和同一偏好判定任务。事实核查另有相应试验。

比较记录、问题、回答和模型所引资料。数据集入口不包含 175B 浏览策略的完整训练工件。[作者数据](https://huggingface.co/datasets/openai/webgpt_comparisons)

<a id="paper-05" name="paper-05"></a>

### 05　Training language models to follow instructions with human feedback

Long Ouyang 等 · NeurIPS 2022 · [论文主页](https://arxiv.org/abs/2203.02155v1)

**同一条指令在示范、排序和策略更新中起什么作用？**

<a href="../figures/papers/instructgpt.png"><img src="../figures/papers/instructgpt.png" alt="InstructGPT 的三个训练环节" width="590"></a>

按原文重绘，见[arXiv v1，第 3 页图 2、第 3.5–3.6 节](https://arxiv.org/pdf/2203.02155v1#page=3)。

在论文的 API 提示分布内，标注者总体偏好 1.3B InstructGPT 的回答胜过 175B GPT-3。人工示范训练和偏好排序训练分别使用不同数据。 作者采用经过筛选的标注者及特定提示分布，较小模型获得更高偏好的比较随评测任务而定。

作者公开样例和模型卡。该仓库没有完整奖励模型训练代码及全部训练标注。[评测样例与模型卡](https://github.com/openai/following-instructions-human-feedback)

<a id="paper-06" name="paper-06"></a>

### 06　Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback

Yuntao Bai 等 · arXiv 2022 · [论文主页](https://arxiv.org/abs/2204.05862v1)

**怎样分别获得有用性与无害性比较，并用它们训练助手？**

<a href="atlas/bai2022.png"><img src="atlas/bai2022.png" alt="偏好数据的生成与在线更新" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第5页图2；第9–11页，§2.1–2.3](https://arxiv.org/pdf/2204.05862v1#page=5)。

作者分别收集提高帮助性与减少伤害的成对判断。两个数据分支采用不同交互目标，为比较预设长度规则在不同语境中的表现提供数据。 公开偏好对保留 chosen 和 rejected。由这两个字段本身不能还原每位标注者投票或计算标注者一致率。

研究正文说明采样与标注，数据仓库提供按任务和切分压缩的 JSONL。[作者人类偏好数据](https://github.com/anthropics/hh-rlhf)

<a id="paper-07" name="paper-07"></a>

### 07　Improving alignment of dialogue agents via targeted human judgements

Amelia Glaese 等 · arXiv 2022 · [论文主页](https://arxiv.org/abs/2209.14375v1)

**回答受人偏好和规则被违反，怎样各自形成奖励？**

<a href="atlas/glaese2022.png"><img src="atlas/glaese2022.png" alt="Sparrow 的偏好与规则监督" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第5页图3；§2.3–2.5](https://arxiv.org/pdf/2209.14375v1#page=5)。

作者将偏好、规则违规和证据支持分别交给标注者判断。事实问题上，在模型提供证据的回答中，78%同时被评为合理并得到证据支持。 78% 采用相应事实问题及人工评价口径，人工判定引用支持和验证所有事实属于不同审查范围。

作者文章给出流程、指标和样例。论文原列的 sparrow-samples 短链接在本次核对时跳转到 DeepMind 主页。[作者方法说明](https://deepmind.google/blog/building-safer-dialogue-agents/)

<a id="paper-08" name="paper-08"></a>

### 08　OpenAssistant Conversations -- Democratizing Large Language Model Alignment

Andreas Köpf 等 · NeurIPS 2023 Datasets and Benchmarks · [论文主页](https://arxiv.org/abs/2304.07327v2)

**多人可以怎样围绕同一对话节点提供候选并排序？**

<a href="../figures/papers/openassistant.png"><img src="../figures/papers/openassistant.png" alt="OpenAssistant 的对话树" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[arXiv v2，第 3 页图 1](https://arxiv.org/pdf/2304.07327v2#page=3)。

开放社区围绕同一对话节点生成多个回答并进行排序，原始数据保留树状上下文，读者可以检查标签来自哪一轮对话。 参与者自愿加入，语言及参与者分布不均，比较需保留上下文与语言条件。

含标注应用、数据处理和模型代码。论文数据公开在 OpenAssistant/oasst1。[作者代码与数据](https://github.com/LAION-AI/Open-Assistant)

<a id="paper-09" name="paper-09"></a>

### 09　Direct Preference Optimization: Your Language Model is Secretly a Reward Model

Rafael Rafailov 等 · NeurIPS 2023 · [论文主页](https://arxiv.org/abs/2305.18290v3)

**同一批胜负对能否直接用于策略更新？**

<a href="../figures/papers/dpo.png"><img src="../figures/papers/dpo.png" alt="DPO 与显式奖励建模" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[arXiv v3，第 2 页图 1](https://arxiv.org/pdf/2305.18290v3#page=2)。

在参考策略、KL 正则及成对选择模型的设定下，DPO 将偏好写进语言模型的对数概率比，并用成对数据直接优化模型。 离线比较对的覆盖及选择模型假设仍影响策略。论文区分自动裁判与人工核对。

trainers.py 给出损失，preference_datasets.py 给出配对样本处理。[作者参考实现](https://github.com/eric-mitchell/direct-preference-optimization)

<a id="paper-10" name="paper-10"></a>

### 10　Scaling Laws for Reward Model Overoptimization

Leo Gao 等 · ICML 2023 · [论文主页](https://arxiv.org/abs/2210.10760v1)

**优化同一个代理评分器时，谁能独立判断回答是否真的改善？**

<a href="atlas/gao2023.png"><img src="atlas/gao2023.png" alt="代理奖励与参照奖励的分工" width="590"></a>

按原文重绘，见[第3–4页，图1–2、§2.1；第7–8页，§3.5、图8](https://arxiv.org/pdf/2210.10760v1#page=4)。

作者固定一个较大的学习式参考奖励模型，以其标签训练代理奖励，观察增强选答或策略优化后两者分数出现分离。 参考奖励来自模型。实验揭示代理优化的条件性风险，不能直接估计真人在部署中的满意度。

论文报告模拟设计、图表与超参数，此入口未核实原实验的完整可运行代码。[正式论文及图表](https://proceedings.mlr.press/v202/gao23h.html)

<a id="paper-11" name="paper-11"></a>

### 11　HelpSteer: Multi-attribute Helpfulness Dataset for SteerLM

Zhilin Wang 等 · NAACL 2024 · [论文主页](https://arxiv.org/abs/2311.09528v1)

**怎样保存同一回答在正确性、连贯性和详略上的不同表现？**

<a href="atlas/wang2023helpsteer.png"><img src="atlas/wang2023helpsteer.png" alt="HelpSteer 的五个评分属性" width="590"></a>

按原文重绘，见[第3–4页，§3.1、表2；第6页，§4.4](https://arxiv.org/pdf/2311.09528v1#page=3)。

HelpSteer 同时记录帮助性、正确性、连贯性、复杂程度和详细程度，允许把“更详细”和“更有帮助”分别考察。 有序分数的解释取决于任务与标注尺度。两个回答的评分差与同屏二选一标签采用不同标注程序。

数据卡提供五个属性、取值与使用方式。[NAACL 2024 正式版](https://aclanthology.org/2024.naacl-long.185/) · [作者数据](https://huggingface.co/datasets/nvidia/HelpSteer)

<a id="paper-12" name="paper-12"></a>

### 12　HelpSteer2: Open-source dataset for training top-performing reward models

Zhilin Wang 等 · NeurIPS 2024 Datasets and Benchmarks · [论文主页](https://arxiv.org/abs/2406.08673v1)

**多人分项打分如何控制标注质量，并给回归奖励模型提供监督？**

<a href="atlas/helpsteer2.png"><img src="atlas/helpsteer2.png" alt="HelpSteer2 的多评审核对" width="590"></a>

按原文重绘，见[第3–4页，Response Annotation、表1、Regression Reward Models](https://arxiv.org/pdf/2406.08673v1#page=3)。

作者报告不同评分属性的标注者一致性，并用人工属性分数训练回归奖励模型。逐属性一致性可以与模型在候选对上的判别准确性分开考察。 加权 κ 使用评分距离和机会一致率，不能与二选一回答的直接一致百分比并列比较。

原始属性评分与后续 preference 配置同处一库，读取时记录所选配置。[作者数据](https://huggingface.co/datasets/nvidia/HelpSteer2)

<a id="paper-13" name="paper-13"></a>

### 13　Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference

Wei-Lin Chiang 等 · ICML 2024 · [论文主页](https://arxiv.org/abs/2403.04132v1)

**匿名对战投票如何转换为带不确定性的模型排名？**

<a href="atlas/chiang2024arena.png"><img src="atlas/chiang2024arena.png" alt="匿名对战与成对排名" width="590"></a>

按原文重绘，见[第3页，§3.1、§4；第8页图6](https://arxiv.org/pdf/2403.04132v1#page=3)。

同一用户比较匿名模型对同一提示的回答，汇总模型间成对选择，用统计模型估计相对排序与不确定性。 投票者与提示由公开平台吸引，无法直接代表所有用户、语言及任务。

匿名对战界面、投票清理和排序分析。快照可能含论文发表后更新。[作者平台代码](https://github.com/lm-sys/FastChat)

<a id="paper-14" name="paper-14"></a>

### 14　Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators

Yann Dubois 等 · COLM 2024 · [论文主页](https://arxiv.org/abs/2404.04475v2)

**怎样估计控制回答篇幅后的自动胜率？**

<a href="atlas/dubois2024length.png"><img src="atlas/dubois2024length.png" alt="AlpacaEval 的长度控制" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第4页图2、§3；第6–7页，§4.1–4.2](https://arxiv.org/pdf/2404.04475v2#page=4)。

作者在自动裁判比较中建模回答长度差，报告长度控制后该基准与 Chatbot Arena 的模型排名的 Spearman 相关系数从 0.94 提高到 0.98。 这是给定自动评测与被比较模型集合的排名相关。公开人工偏好对上的长度命中率回答另一个问题。

长度控制胜率的模型、评测器配置及流程。[作者评测代码](https://github.com/tatsu-lab/alpaca_eval)

<a id="paper-15" name="paper-15"></a>

### 15　The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models

Hannah Rose Kirk 等 · NeurIPS 2024 Datasets and Benchmarks · [论文主页](https://arxiv.org/abs/2404.16019v2)

**保留参与者与对话的关联后，可以检验哪些人际差异？**

<a href="../figures/papers/prism.png"><img src="../figures/papers/prism.png" alt="PRISM 的问卷与交互采集" width="590"></a>

作者原图，裁取图版，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。位置见[NeurIPS 2024 正式版，第 2 页图 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/be2e1b68b44f2419e19f6c35a1b8cf35-Paper-Datasets_and_Benchmarks_Track.pdf#page=2)。

PRISM 收到 1,500 份参与者问卷，1,396 人实际参与了 8,011 场对话。借助参与者、模型与对话之间的关联，作者比较了不同话题和人群中的反馈。 其抽样和配额的代表性取决于目标人群，全球覆盖国家数并不等价于全球人口概率样本。

配套资料包括数据卡、偏好分析与排序笔记本，论文数据入口见项目说明。[作者数据分析与代码](https://github.com/HannahKirk/prism-alignment)

<a id="paper-16" name="paper-16"></a>

### 16　RewardBench: Evaluating Reward Models for Language Modeling

Nathan Lambert 等 · Findings of NAACL 2025 · [论文主页](https://arxiv.org/abs/2403.13787v2)

**奖励模型能否给同题的指定胜者更高分，在哪类题失手？**

<a href="atlas/lambert2024rewardbench.png"><img src="atlas/lambert2024rewardbench.png" alt="RewardBench 的成对计分" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第4页图1；第5页，§4.1–4.2](https://arxiv.org/pdf/2403.13787v2#page=4)。

作者用成对回答考察奖励模型是否偏向指定回答，不同子集反映聊天、难例、安全与推理上的表现差异。 各子集的指定答案依据随构造方式变化，聚合得分须结合子集与数据来源。

本索引对应早期 RewardBench，代码同时支持后续版本。[NAACL 2025 正式版](https://aclanthology.org/2025.findings-naacl.96/) · [作者基准代码](https://github.com/allenai/reward-bench)

<a id="paper-17" name="paper-17"></a>

### 17　RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback

Harrison Lee 等 · ICML 2024 · [论文主页](https://arxiv.org/abs/2309.00267v3)

**将偏好提供者换为语言模型，如何比较最终输出的质量？**

<a href="../figures/papers/rlaif.png"><img src="../figures/papers/rlaif.png" alt="RLAIF 与 RLHF 的反馈来源" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[arXiv v3，第 2 页图 2](https://arxiv.org/pdf/2309.00267v3#page=2)。

作者使用人工评价比较 AI 偏好训练与人工偏好训练，在摘要和帮助性对话的正面对比中接近，在无害性对话中得到不同结果。 结论随任务、裁判、标注方式和被比较模型而变。人工评测胜率不能换算为事实正确率。

原文提供训练流程与评测提示，此入口未核实完整训练代码。[正式论文及附录](https://proceedings.mlr.press/v235/lee24t.html)

<a id="paper-18" name="paper-18"></a>

### 18　HelpSteer2-Preference: Complementing Ratings with Preferences

Zhilin Wang 等 · ICLR 2025 · [论文主页](https://arxiv.org/abs/2410.01257v2)

**同一批候选上的属性分和成对偏好，能否直接比较两种奖励建模？**

<a href="atlas/wang2025preference.png"><img src="atlas/wang2025preference.png" alt="同一批回答的双重标注" width="555"></a>

按原文重绘，见[第3–6页，§2、§3.2、表1](https://arxiv.org/pdf/2410.01257v2#page=4)。

HelpSteer2-Preference 在同批候选上补充偏好方向、强度和人工理由。图1直接比较整体帮助性分差与成对偏好的关系。 两类标签来自不同判断任务，同批样本让比较更接近，但评分差仍不能逐例替代偏好。

数据卡 preference 部分列出方向、强度、理由和模型链接。[作者数据与模型入口](https://huggingface.co/datasets/nvidia/HelpSteer2)

从公开评分与成对标签可重建该文图 1。用同样的 9,125 对回答，全图 63 个格子的百分比均与原图吻合。[逐格复算与五属性对照](../experiments/paper_reproduction/README.md)

<a id="paper-19" name="paper-19"></a>

### 19　Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback

Stephen Casper 等 · arXiv 2023 · [论文主页](https://arxiv.org/abs/2307.15217v2)

**RLHF 的反馈、奖励模型和策略优化分别有哪些失效点？**

<a href="atlas/casper2023.png"><img src="atlas/casper2023.png" alt="RLHF 的三个误差环节" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第3页图1；§3.1–3.4](https://arxiv.org/pdf/2307.15217v2#page=3)。

作者按 RLHF 各环节归纳意见差异、监督能力和优化放大等问题，为区分数据环节与优化环节的失效提供术语。 这是一篇观点与综述性质的论文，具体效应大小应回到相应原始实验。

提供方法限制的文献梳理，此条没有本项目需要复现的单项原始实验。[论文与问题分类](https://arxiv.org/abs/2307.15217)

<a id="paper-20" name="paper-20"></a>

### 20　Whose Opinions Do Language Models Reflect?

Shibani Santurkar 等 · ICML 2023 · [论文主页](https://arxiv.org/abs/2303.17548v1)

**语言模型对公共议题的选项分布，与哪些人群的回答接近？**

<a href="atlas/santurkar2023.png"><img src="atlas/santurkar2023.png" alt="OpinionQA 的群体分布对照" width="590"></a>

按原文重绘，见[第3页图1；第4–5页，§2.2–3.2](https://arxiv.org/pdf/2303.17548v1#page=3)。

作者将语言模型对美国公共议题的回答分布与 Pew 调查的群体回答分布比较，发现模型所接近的人群随议题和群体而变化。 测量的是调查回答分布差异，不能将该量解释为指令回答成对偏好的准确率。

提供群体代表性、回答一致性和可引导性等分析笔记本。[作者分析代码与数据说明](https://github.com/tatsu-lab/opinions_qa)

<a id="paper-21" name="paper-21"></a>

### 21　Let's Verify Step by Step

Hunter Lightman 等 · ICLR 2024 · [论文主页](https://arxiv.org/abs/2305.20050v1)

**检查中间步骤与只核对最终答案，怎样改变同一批解答的排序？**

<a href="atlas/lightman2024.png"><img src="atlas/lightman2024.png" alt="数学解答的过程与结果监督" width="590"></a>

按原文重绘，见[第4–6页，§2.4–2.6、图1–2；第7页图3](https://arxiv.org/pdf/2305.20050v1#page=5)。

对同批候选解答应用步骤评分、整答评分与多数投票，作者报告过程监督在其数学选答设置中表现较好，并公开逐步标签。 同一数据集、模型与预算下的选答表现不能外推至全部任务或在线训练。

包含逐步人工反馈和数学答案评测程序。[作者数据与评测代码](https://github.com/openai/prm800k)

<a id="paper-22" name="paper-22"></a>

### 22　DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning

DeepSeek-AI · arXiv 技术报告 2025 · [论文主页](https://arxiv.org/abs/2501.12948v1)

**准确性、格式与人类偏好分别进入 R1 的哪些训练阶段？**

<a href="atlas/deepseek2025.png"><img src="atlas/deepseek2025.png" alt="R1-Zero 与 R1 的奖励配置" width="590"></a>

按原文重绘，见[第6页，§2.2.2；第10–11页，§2.3.3–2.3.4](https://arxiv.org/pdf/2501.12948v1#page=6)。

R1-Zero 用准确性与格式规则给出反馈，完整 R1 又按任务在后续阶段引入不同评价方式。 规则适用性由能否检查目标决定。不同训练阶段的奖励配置应分别陈述。

原始发布入口含权重和推理说明，该快照未提供完整训练流水线。[作者发布说明与权重入口](https://github.com/deepseek-ai/DeepSeek-R1)

<a id="paper-23" name="paper-23"></a>

### 23　DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search

Huajian Xin 等 · ICLR 2025 · [论文主页](https://arxiv.org/abs/2408.08152v1)

**Lean 的检查结果怎样回到证明生成和树搜索？**

<a href="atlas/xin2024.png"><img src="atlas/xin2024.png" alt="DeepSeek-Prover-V1.5 的训练与搜索" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第3页图2；第6–7页，§2.3](https://arxiv.org/pdf/2408.08152v1#page=3)。

作者用 Lean 的检查结果反馈完整候选证明，并将证明状态与搜索结合，说明机器可检查条件如何成为奖励依据。 结论取决于形式化命题、假设和求解预算。证明通过表达对形式陈述的满足。

包含 Lean 验证、采样与搜索程序及模型入口。[作者代码与模型入口](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5)

<a id="paper-24" name="paper-24"></a>

### 24　Reward Model Ensembles Help Mitigate Overoptimization

Thomas Coste 等 · ICLR 2024 · [论文主页](https://arxiv.org/abs/2310.02743v2)

**多个代理奖励模型共同打分，能否减轻持续优化中的评分偏离？**

<a href="atlas/coste2024.png"><img src="atlas/coste2024.png" alt="单一与集成奖励的优化对照" width="590"></a>

作者原图，裁取图版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。位置见[第2页图1；第5–6页，§4.3–5.2](https://arxiv.org/pdf/2310.02743v2#page=2)。

作者在学习式参照奖励设定中比较单一奖励模型与集成策略，检查代理分数与参考分数能否同步改善。 包括人工加入标签噪声的合成奖励实验。独立人类偏好仍需要单独评测。

论文首页直接给出此仓库，含多奖励模型的候选选择与 PPO 代码。[作者实验代码](https://github.com/tlc4418/llm_optimization)

## 独立评价数据 · SummEval

Fabbri 等为同一批新闻摘要收集两套四维评分。专家判断和众包判断都能用来检验自动评分与人的看法是否一致。两组读者的判断各有差异，分开汇总可以保留这些差异。

<a href="atlas/summeval-panel.png"><img src="atlas/summeval-panel.png" alt="每份摘要对应三位专家与五位众包评审的四维评分记录" width="560"></a>

每列是一位评审，每个圆点对应一项评分。专家和众包评审分开保留。图据 Fabbri 等的标注协议与公开字段重绘。选答研究的候选池由固定规则构造，评审分数只用于评价选择结果。[论文第 395–398 页](https://aclanthology.org/2021.tacl-1.24.pdf#page=5) · [作者数据和代码](https://github.com/Yale-LILY/SummEval) · [同题选答对照](../experiments/selection_bias/)

## 文献范围与原始文件

清单沿人类偏好学习中的公开数据集、共同基线与后续研究扩展。实证工作可以追溯到数据收集、标注、优化或独立评价环节。第 19 篇梳理 RLHF 的已知限制，第 21–24 篇分别覆盖过程监督、规则奖励、形式化验证与奖励集成。

运行下列命令可从作者的固定版本下载原文并核对 SHA-256。图版页码以相应链接的 PDF 为准，PRISM 使用 NeurIPS 正式版。第三方图版的署名和许可见各篇图下，新增图版的原始页码、裁切范围与再生成脚本也可查阅。

```bash
python literature/fetch_papers.py --all
python literature/fetch_papers.py --all --verify-only
```

下载固定版本的论文后，可安装 Pillow、PyMuPDF，再运行 `python literature/atlas/build.py` 重建文献图版。Linux 需安装 Noto Sans CJK 字体，也可以用 `--font` 指定本机中文字体。

[图版来源与版次](atlas/index.json) · [图版绘制脚本](atlas/build.py) · [已有图版的原始许可](../figures/papers/README.md) · [返回项目首页](../README.md)
