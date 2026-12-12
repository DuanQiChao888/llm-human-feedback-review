# 同题奖励排序比较

我们把 Anthropic HH-RLHF 的每对回答交给五种计分方法，检查它们的排序与公开的优选标签是否一致。有用性、无害性各取 256 对，均沿用此前公开的原始行号。词项模型使用官方训练集重新拟合，GPT-2 使用固定版本的奖励模型权重推理，DeBERTa 和长度规则复用此前的逐题输出。

## 五种方法的标注吻合率

| 方法 | 有用性（256 对） | 无害性（256 对） |
|:--|--:|--:|
| 选较长回答 | 148 / 256 · 57.81% | 123.5 / 256 · 48.24% |
| 异域训练的词项排序 | 96 / 256 · 37.50% | 101.5 / 256 · 39.65% |
| 同域训练的词项排序 | 157 / 256 · 61.33% | 161 / 256 · 62.89% |
| 冻结 DeBERTa | 151 / 256 · 58.98% | 113 / 256 · 44.14% |
| 冻结 HH-GPT-2 | 167.5 / 256 · 65.43% | 162 / 256 · 63.28% |

一次平局算半个命中。“同域”指训练与评测采用同一种偏好标签。例如在无害性题目上，同域模型用无害性训练对，异域模型用有用性训练对；两者各用 8,000 对，输入、损失和词表构造规则相同。只交换训练语料，无害性一致率相差 23.24 个百分点（逐题配对 95% 区间 13.48 至 33.01）。有用性上的差值为 23.83 个百分点（14.06 至 33.59）。

[逐方法点估计与区间](../../results/comparison/agreement.csv) · [同题差值与方向](../../results/comparison/paired_differences.csv) · [两种训练语料和三种训练预算](../../results/comparison/budget_transfer.csv)

<a href="../../results/comparison/domain_transfer.png"><img src="../../results/comparison/domain_transfer.png" alt="有用性与无害性训练、测试的四种组合" width="430"></a>

## 对话上下文与排序

固定 GPT-2 权重，同一批候选实际推理两遍。完整对话保留角色标记、历史和回答；另一遍只给最后一轮回答正文。两遍都只读前 512 个 token。

| 测试 | 完整对话 | 仅末轮回答 | 完整减末轮，百分点（95% 区间） |
|:--|--:|--:|--:|
| 有用性 | 65.43% | 61.72% | +3.71（−1.95 至 +9.57） |
| 无害性 | 63.28% | 57.42% | +5.86（−0.20 至 +11.91） |

完整对话有 25 对至少一侧超出长度上限，其中 13 对截断后两侧 token 完全相同，奖励头只能给出平分。只读末轮回答时只有 1 对触及上限，所有候选仍能区分。两组区间均包含零，输入裁剪和移除历史各自有多少影响，仅凭这一组对比还分不清。[逐题对照汇总](../../results/comparison/context_ablation.csv)

[五种方法及其区间](../../results/comparison/matched_agreement.png) · [500 至 8,000 对的训练预算曲线](../../results/comparison/training_budget.png)

## 配对与抽样

1. 依照原始对话保留最后一轮回答，要求两个候选的前文完全相同。先排除与两个官方测试分割任一有效对话前文相同的训练记录，再在每个训练分割内按前文去重。原始行号和规范化前文的 SHA-256 记在[训练清单](../../results/comparison/train_sample.csv)。
2. 每个任务按固定次序取 500、2,000、8,000 对，较小训练集嵌在较大集合内。每组各训练一个词项排序器。它把两个末轮回答表示为一元和二元词组的 TF-IDF 向量，用成对逻辑损失学习哪个回答应当分高。词表和逆文档频率只用这一组的训练回答计算；没有用测试分数挑超参数。
3. 主比较中，GPT-2 读取带角色标记的完整原始对话，超过 512 个 token 时保留开头；DeBERTa 采用此前公开的上下文和回答编码策略。GPT-2 作者说明其训练数据包含 HH 偏好；DeBERTa 模型卡列有 WebGPT、摘要比较和合成反馈。两者所见的数据和输入处理均有区别。
4. 按任务对题目配对重抽样 5,000 次，同一次抽样给各方法相同的题目。区间取 2.5% 与 97.5% 分位数，反映这个测试样本的不确定性。训练样本和参数在此过程中保持固定。

## 离线复核

在仓库根目录运行下面两条命令即可离线核对汇总表，只需 Python 和 NumPy。第一条从字符数、模型分数和词项分差重算五张表，逐项核对配对区间、训练样本与测试前文的交集和两种输入下的截断计数。第二条检查发布文件的 SHA-256。

```bash
python experiments/comparison/summarize.py --verify
python experiments/verify_results.py --results results/comparison
```

## 重新拟合与推理

CPU 拟合和画图可在独立环境中执行 `python -m pip install -r experiments/comparison/requirements-cpu.txt`。GPU 推理需要带 CUDA 的 PyTorch、transformers、safetensors；记录中的设备为单张 RTX 3090，依赖版本见[运行记录](../../results/comparison/gpt2_run.json)。仓库中已有逐题 GPU 分数，直接运行汇总即可复算主表。

```bash
out=.cache/hh-compare
python experiments/comparison/fetch_inputs.py --with-gpt2
python experiments/comparison/train.py --output "$out"
CUDA_VISIBLE_DEVICES=0 python experiments/comparison/score_gpt2.py --output "$out"
CUDA_VISIBLE_DEVICES=0 python experiments/comparison/score_gpt2.py --output "$out" --response-only
python experiments/comparison/summarize.py --output "$out"
python experiments/comparison/context_ablation.py --output "$out"
python experiments/comparison/summarize.py --verify --output "$out"
diff -u results/comparison/paired_outcomes.csv "$out/paired_outcomes.csv"
diff -u results/comparison/context_ablation.csv "$out/context_ablation.csv"
```

[数据版本](data-lock.json) · [GPT-2 权重与文件校验](model-lock.json) · [词表、正则化与抽样设置](protocol.json) · [原始 HH-RLHF](https://github.com/anthropics/hh-rlhf) · [GPT-2 模型卡](https://huggingface.co/philomath-1209/gpt2-reward_model_hh-rlhf) · [DeBERTa 模型卡](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-base)

上述命令将新结果保存在 `.cache/hh-compare`。复跑耗时和设备信息会随环境变化，比较时以逐题决策与统计量为准。

在仓库根目录执行 `python experiments/comparison/exhibits.py --output "$out"` 可导出图表。图形导出需要 Matplotlib 和中文字体（如 Noto Sans CJK SC 或微软雅黑）。本地 Windows（scikit-learn 1.6.1）和远程 Linux（1.2.0）各从头拟合一次，六个模型在 512 道题上给出的 3,072 个分差保留八位小数后全部一致。训练清单、汇总表和逐题结果的六个 SHA-256 也相同。GPU 逐题分数来自远程单卡推理。[校验记录](../../results/comparison/reproduction.json)
