# 方法与作者实现

读论文时，先把一条人工反馈沿着代码追一遍。Ziegler 等人用人的比较训练奖励模型，再用这个模型更新生成策略。DPO 可以读取相似的偏好对，却在训练时直接比较策略与参考模型给两种回答的对数概率。两篇工作的公开代码能具体回答一个问题：同一条偏好到了模型里，是变成了一个打分器，还是直接改变了下一次生成该回答的概率？

## 论文与实现定位

编号沿用[文献索引](../literature/README.md)。表中链接指向已核对的固定提交和文件行。每个文件的完整路径、提交号、字节数和 SHA-256 见[源码清单](upstream_files.csv)。

| 论文 | 所要查的问题 | 可以直接阅读的文件 |
|---|---|---|
| [02] | 从比较数据训练奖励模型、约束策略更新 | [追踪比较标签怎样进入奖励模型训练](https://github.com/openai/lm-human-preferences/blob/cbfd210bb8b08f6bc5c26878c10984b90f516c66/lm_human_preferences/train_reward.py#L99)、[检查策略训练如何读取学习到的奖励](https://github.com/openai/lm-human-preferences/blob/cbfd210bb8b08f6bc5c26878c10984b90f516c66/lm_human_preferences/train_policy.py#L128) |
| [03] | 从若干摘要中挑选候选 | [阅读摘要奖励模型的打分实现](https://github.com/openai/summarize-from-feedback/blob/700967448d10004279f138666442bf1497d0e705/summarize_from_feedback/reward_model.py#L41)、[找到原仓库奖励评测的入口](https://github.com/openai/summarize-from-feedback/blob/700967448d10004279f138666442bf1497d0e705/exps/eval_rm.py#L11) |
| [05] | 查 InstructGPT 的评测材料 | [InstructGPT 原作者模型卡与适用条件](https://github.com/openai/following-instructions-human-feedback/blob/5c0534c78136809ab0118c5c1b74d159befa2467/model-card.md#L1) |
| [06] | 区分帮助性与无害性对话 | [核对帮助性、无害性及拆分的采集解释](https://github.com/anthropics/hh-rlhf/blob/c72f5cee8eb7b4d2ea5617657f4430d5e333af07/README.md#L1) |
| [08] | 还原多人如何建立对话树 | [从作者总仓库进入标注与训练组件](https://github.com/LAION-AI/Open-Assistant/blob/f1e6ed9526f5817531f3ab85441a40b3671ddccb/README.md#L1) |
| [09] | 从偏好对更新语言模型 | [追踪 DPO 对数概率差及损失实现](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/trainers.py#L45)、[核对提示与 chosen、rejected 回答的样本构造](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/preference_datasets.py#L214) |
| [13] | 汇总公开对战投票 | [阅读竞技场投票的排序分析入口](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/serve/monitor/elo_analysis.py#L37) |
| [14] | 估计控制回答长度后的胜率 | [阅读长度控制胜率的模型与估计](https://github.com/tatsu-lab/alpaca_eval/blob/cd543a149df89434d8a54582c0151c0b945c3d20/src/alpaca_eval/metrics/glm_winrate.py#L44) |
| [15] | 查看个体评分与汇总排序 | [从参与者选择估计模型排序](https://github.com/HannahKirk/prism-alignment/blob/a9ec82149036374768f70e132a2369a750e06bbe/src/data_analysis/ranking.py#L81)、[了解参与者、问卷、对话实体和数据字段](https://github.com/HannahKirk/prism-alignment/blob/a9ec82149036374768f70e132a2369a750e06bbe/data/prism_datacard.md#L1) |
| [16] | 评价奖励模型的成对判别能力 | [运行第一代 RewardBench 奖励模型评测入口](https://github.com/allenai/reward-bench/blob/59f6ff7005a9f9484727ca27f5383420875e5dbf/scripts/run_rm.py#L1) |
| [20] | 比较模型与受访群体的意见分布 | [调查分布比较和评测辅助方法](https://github.com/tatsu-lab/opinions_qa/blob/7784efb31e8683d2f3d33d2c38909818c74c83eb/helpers.py#L110) |
| [21] | 从步骤评分中挑选数学解答 | [数学候选答案的评测入口](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/eval/eval.py#L38) |
| [22] | 还原规则奖励案例的训练背景 | [模型权重与推理配置说明](https://github.com/deepseek-ai/DeepSeek-R1/blob/0cf78561f1d51c84a21b2190626b21116d5c68bb/README.md#L1) |
| [23] | 核查形式证明 | [追踪候选证明如何提交 Lean 检查](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5/blob/2c4ba9119eef74d0d611f494261b2c5bae98c69a/prover/lean/verifier.py#L25) |
| [24] | 比较奖励模型的集成方式 | [比较不同聚合方式下的奖励模型评分](https://github.com/tlc4418/llm_optimization/blob/416b03cc2c3c8125208679acd88891584d9eefd2/src/bon/ensemble_rm.py#L4) |

## 三处值得对读的实现

**[02] 与 [09] 的训练目标。** 在 [02] 的 `train_reward.py` 里，训练器从标签文件读取人给出的选择；`train_policy.py` 里的策略训练器同时接收当前策略、参考策略和评分函数。在 [09] 的 `trainers.py` 里，`preference_loss` 接收的是四组对数概率：当前策略和参考策略分别对胜出、落选回答给出的值。查看这四个参数怎样组成损失，可以把两篇论文都用到的“偏好”与实际优化步骤对应起来。

**[13]、[14] 与 [15] 如何汇总选择。** Arena 的代码可从两两胜率读起，先看两种模型实际交手多少次。PRISM 的 `extract_battles` 暴露了保留用户编号和判定平局的参数，适合观察同一参与者的选择如何进入排名。AlpacaEval 的 `get_length_controlled_winrate` 用回归处理回答长度差，估计两份回答等长时评测器的选择。三者分别涉及平台投票、指定参与者的评分、自动评测器的判断，胜率来自不同的人或系统。

**[16] 与 [21] 的判分对象。** RewardBench 的输入已经有优胜和落选回答，可以统计奖励模型给优胜回答更高分的比例。PRM800K 同一数学题有多个候选解，评测脚本从每组候选中按分数选一个，再检查最终答案。一个是判别成对回答，一个是选出整段解答。选优的结果还取决于候选里原本有没有正确解。

## 有数据、模型卡或实验说明的工作

| 论文 | 公开材料 | 阅读时可以回答的问题 |
|---|---|---|
| [01] | [行为片段偏好实验](https://openai.com/index/learning-from-human-preferences/) | 两段行为如何呈现给人，以及训练后实际表现出什么行为。 |
| [04] | [WebGPT 比较数据](https://huggingface.co/datasets/openai/webgpt_comparisons) | 同一问题下，两份回答的引用材料和比较分数如何存放。 |
| [05] | [InstructGPT 作者仓库](https://github.com/openai/following-instructions-human-feedback) | 可查看模型卡、评测输入及所公开的样例。原论文的训练语料和端到端训练系统并未在这个仓库发布。 |
| [07] | [Sparrow 作者项目说明](https://deepmind.google/blog/building-safer-dialogue-agents/) | 规则违反与证据支持分别怎样评价。 |
| [10] | [Gao 等人的正式论文与附录](https://proceedings.mlr.press/v202/gao23h.html) | 作者如何用另一个模型作参照，并沿优化强度测量两个评分的变化。 |
| [11]、[12]、[18] | [HelpSteer](https://huggingface.co/datasets/nvidia/HelpSteer)、[HelpSteer2 与 preference 配置](https://huggingface.co/datasets/nvidia/HelpSteer2) | 单条回答的五项评分如何记录；在 preference 配置里怎样读取同题回答的相对偏好和解释。三个编号对应不同论文。 |
| [17] | [RLAIF 与 RLHF 的对照设计](https://proceedings.mlr.press/v235/lee24t.html) | 训练标签由谁产生，最终的人工对比又由谁进行。 |
| [19] | [RLHF 开放问题综述](https://arxiv.org/abs/2307.15217) | 从反馈收集、奖励建模到策略优化，各环节曾报告过哪些问题。 |

## 下载到本地

从项目根目录运行以下命令。第一条下载表中 19 份原始文件，第二条离线核对每一份的字节数和 SHA-256。文件位于 `.cache/upstream/<作者>/<仓库>/<提交号>/<原路径>`。只读其中几篇时，可以指定论文编号，例如第三条。需要 Python 3.9 或更高版本。

```bash
python methods/fetch_files.py
python methods/fetch_files.py --verify-only
python methods/fetch_files.py 2 9 15
```

五个作者仓库另提供按提交下载源码的脚本。下载完整快照后可以跨文件追踪训练入口。

```bash
python upstream/fetch_sources.py --list
python upstream/fetch_sources.py
python upstream/fetch_sources.py --verify-only
```

其余仓库可用[源码清单](upstream_files.csv)中的项目名与完整提交号按需检出。例如，读长度控制的实现：

```bash
git clone --filter=blob:none --no-checkout https://github.com/tatsu-lab/alpaca_eval.git .cache/checkouts/alpaca_eval
git -C .cache/checkouts/alpaca_eval checkout --detach cd543a149df89434d8a54582c0151c0b945c3d20
```

快照固定的是本项目阅读时的代码。论文的模型版本、训练配置、评测数据和预算仍以原文为准。代码档案与许可见[作者源码归档](../upstream/README.md)，偏好标签复算与评分器对照见[实验目录](../experiments/)。
