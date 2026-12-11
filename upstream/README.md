# 作者源码与分析笔记本

这五个作者仓库覆盖偏好训练、摘要选答、评价者分歧与奖励模型评测。每个入口均指向清单所列提交中的文件，可在 GitHub 直接阅读。

| 论文 | 作者仓库与入口 | 快照内容与许可 |
|---|---|---|
| [02] | [openai/lm-human-preferences](https://github.com/openai/lm-human-preferences/tree/cbfd210bb8b08f6bc5c26878c10984b90f516c66)<br>[下载比较标签、训练奖励模型](https://github.com/openai/lm-human-preferences/blob/cbfd210bb8b08f6bc5c26878c10984b90f516c66/lm_human_preferences/train_reward.py)、[用奖励模型进行策略更新](https://github.com/openai/lm-human-preferences/blob/cbfd210bb8b08f6bc5c26878c10984b90f516c66/lm_human_preferences/train_policy.py) | 语言偏好学习的奖励训练与策略训练。作者同时给出了训练过的模型入口，示例环境与依赖见该版本 README。<br>[MIT](https://github.com/openai/lm-human-preferences/blob/cbfd210bb8b08f6bc5c26878c10984b90f516c66/LICENSE) |
| [03] | [openai/summarize-from-feedback](https://github.com/openai/summarize-from-feedback/tree/700967448d10004279f138666442bf1497d0e705)<br>[设置摘要生成实验](https://github.com/openai/summarize-from-feedback/blob/700967448d10004279f138666442bf1497d0e705/exps/sample.py)、[对已生成摘要运行奖励模型](https://github.com/openai/summarize-from-feedback/blob/700967448d10004279f138666442bf1497d0e705/exps/eval_rm.py)、[奖励模型的推理实现](https://github.com/openai/summarize-from-feedback/blob/700967448d10004279f138666442bf1497d0e705/summarize_from_feedback/reward_model.py) | 摘要策略采样、训练好的奖励模型推理、数据格式及获取说明。可用于运行作者已训练的摘要与奖励模型。<br>[Modified MIT License（OpenAI 自定义文本）](https://github.com/openai/summarize-from-feedback/blob/700967448d10004279f138666442bf1497d0e705/LICENSE) |
| [09] | [eric-mitchell/direct-preference-optimization](https://github.com/eric-mitchell/direct-preference-optimization/tree/f8b8c0f49dc92a430bae41585f9d467d3618fe2f)<br>[读取并整理提示和候选回答](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/preference_datasets.py)、[preference_loss 函数与训练器](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/trainers.py)、[训练入口](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/train.py) | DPO 作者提供的监督微调与偏好训练代码。可追踪一对胜负样本从读取到计算训练损失的全过程。<br>[Apache-2.0](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/LICENSE) |
| [15] | [HannahKirk/prism-alignment](https://github.com/HannahKirk/prism-alignment/tree/a9ec82149036374768f70e132a2369a750e06bbe)<br>[相同或相近对话语境中的评分分析](https://github.com/HannahKirk/prism-alignment/blob/a9ec82149036374768f70e132a2369a750e06bbe/notebooks/analysis/03_local_neighbourhoods.ipynb)、[评分分布的分析](https://github.com/HannahKirk/prism-alignment/blob/a9ec82149036374768f70e132a2369a750e06bbe/notebooks/analysis/05_score_analysis.ipynb)、[群体偏好与排名计算](https://github.com/HannahKirk/prism-alignment/blob/a9ec82149036374768f70e132a2369a750e06bbe/src/data_analysis/ranking.py) | PRISM 作者的数据采集、处理、匹配与分析代码，以及参与者评分的分析笔记本。数据条款按人工文本与模型回答分别列明。<br>[作者 README 规定人类文本 CC-BY-4.0，模型回答 CC-BY-NC-4.0 且适用原模型条款。本快照未见仓库级代码许可文件。](https://github.com/HannahKirk/prism-alignment/blob/a9ec82149036374768f70e132a2369a750e06bbe/README.md) |
| [16] | [allenai/reward-bench](https://github.com/allenai/reward-bench/tree/59f6ff7005a9f9484727ca27f5383420875e5dbf)<br>[运行奖励模型并评价成对判别](https://github.com/allenai/reward-bench/blob/59f6ff7005a9f9484727ca27f5383420875e5dbf/scripts/run_rm.py)、[评测 DPO 模型的隐式奖励](https://github.com/allenai/reward-bench/blob/59f6ff7005a9f9484727ca27f5383420875e5dbf/scripts/run_dpo.py)、[评测分组等常量](https://github.com/allenai/reward-bench/blob/59f6ff7005a9f9484727ca27f5383420875e5dbf/rewardbench/constants.py) | 对成对回答运行普通奖励模型与 DPO 隐式评分的原版 RewardBench 评测入口。该仓库也包含后续版本，阅读初代论文时使用这里列出的入口。<br>[Apache-2.0](https://github.com/allenai/reward-bench/blob/59f6ff7005a9f9484727ca27f5383420875e5dbf/LICENSE) |

## 下载与核对

从项目根目录运行以下命令。仅需 Python 3.9 或更高版本。选择单个仓库时，在脚本后写出其 ID。ZIP 默认保存在本地的 `.cache/upstream/`，首次下载需要联网。

```bash
python upstream/fetch_sources.py --list
python upstream/fetch_sources.py summarize dpo
python upstream/fetch_sources.py
python upstream/fetch_sources.py --verify-only
```

[版本清单](sources.lock.json)记录完整提交号、每个文件的入口、仓库内容摘要和首次核对时的 ZIP 字节摘要。脚本以完整提交号获取 GitHub 源码归档，校验其目录、入口文件、文件总数和逐文件计算的内容摘要。相同内容即使因 ZIP 重新压缩而产生不同文件字节，也可以通过内容校验。

摘要项目开放了已有模型的生成和奖励打分代码。其代码和反馈数据依据仓库内的 Modified MIT License，原始 Reddit TL;DR 语料的许可另见作者说明。PRISM 的数据约定见其存档 README 和论文附录 C，代码与不同来源文本适用的条件请分别查看。以上仓库的环境、数据、权重和原论文训练规模由各作者说明，逐题分析的输入与运行方法见 [experiments](../experiments/)。
