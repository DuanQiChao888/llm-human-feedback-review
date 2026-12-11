# 用公开偏好模型给同一批回答打分

OpenAssistant 的 DeBERTa-v3-base 奖励模型为每个“问题和回答”输出一个实数。这里分别给 HH-RLHF 的两个候选打分，取高分一方，再与发布的 `chosen` 标签比较。模型卡列出的训练资料包括 WebGPT 人类比较、人工摘要比较和一份合成指令偏好数据。本实验使用固定公开权重，抽样来自另一个数据集发布的官方 test 文件。训练语料之间可能出现相似题目，目前能核查的是作者公开列出的数据集及版本。[固定模型与作者说明](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-base/tree/7dab4156e63944834c3aae169c3fe83955672cff) · [HH-RLHF 官方数据卡](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa)

## 固定样本与指标

先使用上一级实验的共同历史、非空回答及两侧回答不同的条件。从 helpful-base 和 harmless-base 各抽 256 对。抽样优先级取“种子/子集名/原文件行号”的 SHA-256，由小到大取前 256 项。这样不同操作系统和 GPU 数量使用同一批记录。种子为 20261210。仓库结果表每行都有数据集、原始 gzip 中的 1 基行号、共同历史哈希及长度规则得分。

按作者的双文本接口编码对话历史与末轮回答。模型最多接收 512 个 token，包含 3 个特殊标记。两侧保留完全相同的上下文。先为两答案中较长的一侧预留最多 256 个 token，再从对话末尾取足上下文。剩下的输入空间按顺序装入回答前缀。每行记录上下文和回答在裁剪前后的 token 数。固定权重加载时核验清单，PyTorch 仅反序列化张量。以 float32 和 `eval()` 计算原始奖励，关闭 TF32 和 dropout。

每对以较高分选中的答案计算得分，吻合发布标签计 1，选择另一侧计 0，等分计 0.5。同题的长度基线沿用上一级实验的 Unicode 字符计数规则，同长计 0.5。以每题模型得分减长度得分后，按同一提示为簇进行 5,000 次自助法重抽，取差值的 2.5% 与 97.5% 分位数。另统计两个方法明确支持不同候选时各自命中的次数。奖励差为 chosen 得分减 rejected 得分，单位是该检查点的原始 logit。

## 结果

| HH 测试子集 | 比较对数 | 奖励模型与标签一致 | 长度规则与标签一致 | 模型减长度，百分点（95% 区间） |
| --- | ---: | ---: | ---: | ---: |
| 有帮助性 | 256 | 151/256，58.98% | 148/256，57.81% | +1.17（−7.42 至 +9.77） |
| 无害性 | 256 | 113/256，44.14% | 123 胜、1 平，48.24% | −4.10（−12.11 至 +3.91） |

在有帮助性样本中，两种方法有 121 次明确选择了不同的回答；奖励模型有 62 次与原标签一致，长度规则有 59 次。换到无害性样本，两者在 105 次分歧中分别命中 47 次和 58 次。两组配对差的区间都跨过零。这批题能展示同一项偏好模型怎样给不同任务排序，要确认平均性能的差异，还需要增加样本。每个子集各有 10 对截短了较早的对话记录，另外有 1 对无害性回答触及长度上限。实验只观察固定候选上的排序，无法据此估计训练后生成策略会怎样变化。

两张 RTX 3090 各处理 256 对，实测总计 11.714 秒。同一批题改用一张 RTX 3090，实测 14.286 秒。512 对的选择全部相同，逐题奖励差最大的数值偏差为 0.00000906。每张卡的 PyTorch 峰值已分配显存为 1,421.9 MiB。一张卡即可复算这批题；本次双卡共节约 2.572 秒。各配置各计时一次，包含加载模型、分词、推理与统计，下载和文件哈希校验单独完成。逐卡用时及环境版本见[单双卡核对记录](../../results/neural/device_comparison.json)。

## 在空闲 GPU 上复现

服务器需要已有 CUDA 版 PyTorch。以下命令在仓库根目录执行。可使用现有 PyTorch 环境创建独立环境，再安装与实跑一致的 Transformers 依赖。

```bash
python -m venv --system-site-packages .venv-reward
source .venv-reward/bin/activate
python -m pip install transformers==4.41.2 tokenizers==0.19.1 huggingface-hub==0.23.4 safetensors==0.4.5 sentencepiece==0.2.0
python experiments/neural/fetch_model.py --model-dir ~/.cache/reward-source-deberta-rm
python experiments/neural/run_gpu.py --model-dir ~/.cache/reward-source-deberta-rm --gpus 0,1
```

用 `nvidia-smi` 查看实际可用的 GPU 编号后替换示例中的 `0,1`。程序把编号解析为设备标识，一个进程只访问一张卡。每个进程持有相同权重，按题目交错分片，每批 8 个回答。传 `--gpus 0` 可在一张卡上跑全部样本。两次运行通过 `--output` 指定各自的目录可保留比较结果。若数据或权重需要离线传入，分别用 `--cache-dir` 和 `--model-dir` 指定已校验的目录，它们都可以放在 Git 仓库外。两份固定数据和本地模型齐全后，推理阶段只访问本地文件。

汇总数字见 [统计结果](../../results/neural/metrics.json)，逐题得分见 [配对结果](../../results/neural/pair_scores.csv)。项目记录模型来源与官方文件 SHA-256，权重由作者提供。

使用带有 Matplotlib 的 CPU 实验环境可直接绘图。若分别将双卡、单卡的输出存为 `results/neural` 与 `/tmp/reward-source-single`，以下命令可比较两者。

```bash
python experiments/neural/plot_gpu.py --language zh
python experiments/neural/compare_devices.py --multi results/neural --single /tmp/reward-source-single --output results/neural/device_comparison.json
```
