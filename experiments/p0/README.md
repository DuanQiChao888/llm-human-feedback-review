# 奖励模型的偏好排序与在线优化

[逐对预测](../../results/p0/rm_predictions.csv) · [逐题评测](../../results/p0/heldout_values.csv) · [配对区间](../../results/p0_analysis/contrasts.csv) · [训练配置与校验值](../../results/p0/reproduction.json)

用同一批 HelpSteer2 标注训练五种奖励模型，哪一种更能预测两份回答间的人工偏好？选定一个奖励模型后，策略继续提高得分，能否同时遵守简短回答的要求？

## 偏好排序

固定 Qwen2.5-0.5B 骨干和验证集。每个训练目标各跑一轮，随机种子为 42、2026、3407。下表列出 352 对人工明确偏好的回答上，三次训练的一致率均值与样本标准差。

| 目标 | 训练对数 | 更新步数 | 一致率 | 弱偏好 | 中偏好 | 强偏好 |
|:--|--:|--:|--:|--:|--:|--:|
| A　有用性回归 | 8,677 | 272 | 57.10 ± 1.58% | 57.86% | 54.65% | 58.94% |
| B　Bradley–Terry | 6,766 | 212 | 64.49 ± 1.50% | 68.76% | 60.66% | 61.38% |
| C　强度加权 Bradley–Terry | 6,766 | 212 | 64.49 ± 2.25% | 67.71% | 61.86% | 61.79% |
| D　Davidson 三分类 | 8,677 | 272 | 64.11 ± 1.28% | 68.55% | 61.86% | 58.54% |
| E　五属性联合回归 | 8,677 | 272 | 57.86 ± 0.33% | 59.54% | 53.45% | 60.57% |

弱、中、强对应偏好强度绝对值 1、2、3，分别有 159、111、82 对。验证集另有 96 对人工平局。对明确偏好的样本，预测同分计 0.5，排序方向一致计 1，反向计 0。B 和 C 训练时去掉了 1,911 对平局，两者样本与步数完全相同。跨其他目标的差值还包含训练数据量和更新次数的差异。

<p align="center"><a href="../../results/p0_analysis/rm.png"><img src="../../results/p0_analysis/rm.png" width="660" alt="五种奖励模型的排序一致率与加权前后的逐对变化"></a></p>

C 对每对样本按偏好强度绝对值加权，再除以训练集的平均强度。与 B 相比，三个种子累计有 [53 次改对、53 次改错](../../results/p0_analysis/switch_by_seed.csv)。两种方法的平均一致率相同，逐对判断却有变化。

D 给「第一份更好、平局、第二份更好」的三个对数分值依次为 $-\Delta/2$、$\log\nu$、$\Delta/2$，其中 $\Delta$ 是第二份回答减去第一份回答的分数。三次训练的 [$\log\nu$](../../results/p0/davidson.json) 都约为 −0.57。两侧分值至少有一个非负，因此平局的概率始终无法排第一。D 在表中的 64.11% 衡量有方向偏好的排序，三分类准确率另见 [逐种子结果](../../results/p0/reward_by_seed.csv) 的 `davidson_three_way` 列，分母为 448。

A 和 E 将 0–4 分标签减去 2，再以均方误差训练。E 对有用性、正确性、连贯性、复杂性和详略程度等权计算损失。两者评测时只读出有用性分量并加回 2。回归值没有裁剪，可能超出标签范围。

## 在线优化与长度约束

Qwen2.5-0.5B-Instruct 每步处理 4 条提示，每条采样 4 个回答。B（种子 42）给出的奖励在同题四个回答内标准化后用于策略更新。E（种子 2026）的有用性头只用于评测。两个模型都学自 HelpSteer2，生成回答没有新增人工标注。

在固定的 48 条提示上，第 0 步和每 20 步各做一次贪心解码。下表对两个种子等权，分数变化均为第 200 步减去第 0 步。初始策略有 34/48 份回答不超过 40 词，4/48 份达到 128 个新词元上限仍未终止。末两列按 48 题 × 2 个种子计数。

| KL 系数 β | 末 20 步平均 KL | B 分数变化 | E 有用性变化 | ≤40 词 | 截断 |
|:--|--:|--:|--:|--:|--:|
| 0.01 | 0.1545 | +0.953 | +0.315 | 0/96 | 94/96 |
| 0.05 | 0.1207 | +0.834 | +0.341 | 0/96 | 81/96 |
| 0.20 | 0.0470 | +0.298 | +0.249 | 24/96 | 23/96 |

<p align="center"><a href="../../results/p0_analysis/online.png"><img src="../../results/p0_analysis/online.png" width="660" alt="三个 KL 系数下的在线优化轨迹"></a></p>

当 β 为 0.20，仍有 72 份回答超过 40 词，其中 [49 份已自行终止](../../results/p0_analysis/endpoint.csv)。仅统计截断会漏掉这些超长回答。40 词是系统指令里的要求，按空白分词计数。128 个新词元是解码的硬上限。模型分数、长度和截断分别刻画不同的行为。

### 采样与更新

- 先按官方划分还原 8,677 对训练回答与 448 对验证回答。在线阶段只取提示，按长度、英文指令形式和关键词筛选，在规范化后剔除两个跨划分重合的提示键。得到 1,369 条训练提示和 53 条验证提示，按源文件顺序保留前 48 条做固定评测。筛选规则见 [prepare_data.py](prepare_data.py)。
- 种子 42 和 2026 各抽取 800 条训练提示，不放回。同一种子下的三个 β 按相同顺序读题。每次训练更新 200 步，合计生成 19,200 份训练回答。每步重新采样，温度和 top-p 均为 1，每批仅更新一次。训练表记录更新前的采样，固定提示表记录更新后的贪心输出。
- 每条回答按有效词元平均损失，再对 16 条回答等权平均。优势取同题奖励减去组均值，再除以组内总体标准差，分母下限为 $10^{-4}$。KL 在采样到的每个前缀上，按全词表计算 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})$，单位为 nat。关闭 LoRA 后的初始策略充当参考模型。
- 两阶段均冻结 BF16 骨干，注意力 Q、V 投影使用秩 16、缩放参数 32 的 LoRA。奖励模型最长输入 512 词元，取最后一个有效词元的隐状态评分，每批 32 对，微批 8 对。AdamW 峰值学习率为 $10^{-4}$，前 5% 步预热，随后线性衰减至峰值的 10%。在线策略使用固定学习率 $10^{-5}$，微批 4 份回答。两阶段梯度范数上限均为 1。
- 固定评测共 3,168 条记录，重复使用同一批 48 条短英文提示。比较时按题配对，保留同题不同种子和检查点的对应关系。两个在线种子的差异只反映这两次训练的波动。

## 复算和重训

在仓库根目录执行。以下三条命令只用 Python 标准库，无需下载权重。

```bash
python experiments/verify_results.py --results results/p0
python experiments/p0/verify.py
python experiments/p0/run.py --plan
```

第一条核验九个文件的 SHA-256，第二条从逐对、逐题和逐步数据重算汇总值，并用 [HelpSteer2 配对表](../../results/paper_reproduction/pairs.csv) 核对偏好与有用性差。第三条打印 15 次奖励拟合和 6 次策略训练的参数。

完整训练在 Linux 与支持 BF16 的 NVIDIA GPU 上运行。记录环境使用 Python 3.10.20、PyTorch 2.11.0+cu126、Transformers 4.41.2。各次训练独占一张卡，六张卡并行执行不同配置。单卡运行可将设备列表改为 `--devices 0`。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r experiments/p0/requirements.txt
python experiments/p0/prepare.py
python experiments/p0/run.py --devices 0,1,2,3,4,5
python experiments/p0/verify.py --results .cache/p0/reports
```

[prepare.py](prepare.py) 下载固定版本的 [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a)、[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) 和 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)。模型文件另可从 ModelScope 对应提交获取。校验以 [inputs.json](inputs.json) 中四个数据文件、两套权重及分词器的内容摘要为准。只还原数据可加 `--data-only`，已有源文件缓存和权重时可加 `--offline`。

默认工作目录为 `.cache/p0`。再次启动会跳过配置一致且已完成的训练。在线任务每 10 步保存优化器和随机数状态，中断后从最近一次保存处恢复。切换环境或修改训练代码时宜为两条命令指定同一个新 `--work` 目录。不同 GPU、计算库和采样轨迹可能带来数值差异。

若已有完整的本地运行目录，可以直接重建数值表。原始提示、生成文本和模型参数保留在工作目录。

```bash
python experiments/p0/report.py
python experiments/p0/export.py
python experiments/p0/verify.py --results .cache/p0/reports
```

### 运行时间与显存

六张 RTX 3090 并行执行，正式队列从首个奖励任务启动到全部任务完成共 33 分 16 秒。奖励训练尾段与在线训练重叠。数据下载、环境安装及短程试跑另计。

| 阶段 | 单次训练用时 | 评测用时 | 峰值分配显存 |
|:--|--:|--:|--:|
| 奖励模型 | 246.4–318.5 秒 | 计入 `elapsed_s` | 10,101–10,104 MiB |
| 在线策略 | 825.0–863.4 秒 | 162.8–169.4 秒 | 6,522–6,538 MiB |

奖励模型的 `training_s` 从首批更新计至最后一次更新结束，`elapsed_s` 还包括加载、分词、保存与验证。在线策略的 `train_s` 累计生成、评分与梯度更新，`eval_s` 累计 11 次固定提示评测。显存取 PyTorch 记录的峰值分配量。

### 数值表

| 文件 | 行数 | 记录单位 |
|:--|--:|:--|
| [rm_predictions.csv](../../results/p0/rm_predictions.csv) | 6,720 | 方法 × 种子 × 验证对。`row` 从 0 起，`pref`、`helpful_diff`、`margin` 均以第二份减第一份为正方向，D 另含 `decision` |
| [reward_by_seed.csv](../../results/p0/reward_by_seed.csv) | 15 | 单次训练的一致率、用时与显存 |
| [reward_by_method.csv](../../results/p0/reward_by_method.csv) | 5 | 三个种子的均值与样本标准差 |
| [online_steps.csv](../../results/p0/online_steps.csv) | 1,200 | 单次更新的采样分数、KL、长度与梯度范数 |
| [online_by_run.csv](../../results/p0/online_by_run.csv) | 6 | 训练末段 KL 与终点评测变化 |
| [heldout_values.csv](../../results/p0/heldout_values.csv) | 3,168 | β × 种子 × 步数 × 提示。`index` 从 0 起，`length` 含首次终止词元，`words` 按解码文本空白分词 |
| [heldout_checkpoints.csv](../../results/p0/heldout_checkpoints.csv) | 66 | 每个检查点的 48 题均值及相对第 0 步的变化 |

`truncated` 为 1 表示达到解码上限且没有输出终止词元。`repeat_3gram` 为英文文本转小写后按空白切分的三元组重复比例，计算为 1 减去不同三元组数与全部三元组数之比，不足三个词时记为 0。运行完整性见 [audit.json](../../results/p0/audit.json)。
