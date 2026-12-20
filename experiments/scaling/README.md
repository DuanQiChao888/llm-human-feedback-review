# Qwen2.5 的跨规模偏好评测

[0.5B 对照](../p0/README.md) · [1.5B 数值表](../../results/scaling/) · [配对比较](../../results/scaling/comparison/) · [固定评分器复核](../../results/scaling/comparison/fixed_15_summary.csv)

相同的回答对、训练种子和提示顺序下，把奖励模型和策略从 0.5B 换成 1.5B，排序判断与长度约束的达标率如何变化？另取同一套 1.5B 评分器复评两种策略的输出，观察评价标准固定后的分数差异。

β = 0.01 时，达到解码上限仍未结束的回答由 94/96 降到 29/96，两种规模均有 96/96 份回答超过 40 词。1.5B 有 67 份回答自行结束却依旧超长。β = 0.20 时，40 词达标率从 25% 提高到 75%。[逐项配对结果](../../results/scaling/comparison/online_paired.csv)保留终点值与各自相对起点的变化。

## 从数值表复算

在仓库根目录执行。以下命令只需 Python 3.10 或更新版本的标准库，无需下载权重。

```bash
python experiments/verify_results.py --results results/scaling
python experiments/scaling/verify.py
python experiments/scaling/scale.py plan
```

第一条命令核对 [19 个文件的 SHA-256](../../results/scaling/reproduction.json)。第二条依次重算两种规模的排序一致率、逐题汇总、跨规模配对区间与固定评分器的检查点均值。第三条打印 1.5B 的 15 个奖励模型拟合任务和 6 个在线策略训练任务。

只需要重新生成七份配对表时，执行以下命令。输出写入 `.cache/scaling/comparison`，可用 `--out` 指定其他目录。

```bash
python experiments/scaling/compare_scales.py
```

公开的逐题记录包含分数、词数和截断标志。复算固定评分器的均值时，程序读取已发布的逐题复评分值。若要从回答文本重新跑一遍评分器，需要完成下一节的本地训练和复评。

## 从原始数据重建

正式运行平台配备 6 张 RTX 3090，使用 Python 3.10.20、PyTorch 2.11.0+cu126 和 Transformers 4.41.2。下列 Linux 命令中，`--devices` 接受可用设备编号，多个编号用逗号分隔。每项训练独立分配设备。复评阶段指定一个设备编号。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r experiments/p0/requirements.txt

python experiments/p0/prepare.py
python experiments/p0/run.py --devices 0

python experiments/scaling/scale.py prepare
python experiments/scaling/scale.py train --devices 0
python experiments/scaling/scale.py review --devices 0

python experiments/scaling/verify.py --ref .cache/p0/reports --new .cache/scaling/reports
```

已有完整的 0.5B 本地训练目录时，可直接从 1.5B 开始。默认工作目录分别为 `.cache/p0` 和 `.cache/scaling`。自定义目录时，1.5B 的三条命令使用相同的 `--work`，复评命令另加 `--ref` 指向 0.5B 的工作目录。最后的核验命令分别指向两边的 `reports` 子目录。

| 阶段 | 读取 | 生成 |
|:--|:--|:--|
| [prepare](scale.py) | [HelpSteer2 固定版本](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a)、[Qwen2.5-1.5B](https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B)、[Qwen2.5-1.5B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct) | 四个数据划分及两套权重和分词器。按[逐文件版本与校验值](inputs.json)检查 |
| [train](adapt.py) | 共享的 [P0 训练代码](../p0/)及本地输入 | `src/` 下的 1.5B 程序、`runs/` 下的参数和评测记录、`reports/` 下的数值表 |
| [review](fixed_review.py) | 两个训练目录的留出回答、1.5B 的 B 和 E 评分器 | `reports/comparison/` 下的固定评分与[跨规模比较](compare_scales.py) |

`prepare --data-only` 只还原数据。若已缓存原始标注和模型文件，可用 `prepare --offline`。再次运行训练命令会跳过配置一致且已完成的任务，在线策略可从每 10 步保存的状态恢复。复评依赖两套本地留出回答，清理工作目录前应先完成该步骤。模型、原始提示与生成文本均留在本地。

## 两种规模共用的对照条件

**偏好排序。** 训练集含 8,677 对回答。A 学习有用性，E 联合回归五项属性并读取有用性头，D 用 Davidson 模型显式拟合平局。B 用 Bradley–Terry 目标学习，C 按偏好强度加权，两者均剔除 1,911 对人工平局。每种目标训练一轮，种子为 42、2026、3407。验证集 448 对中有 352 对明确偏好，模型预测同分计半分，另对 D 计算包含平局的三分类准确率。

**批量与模型。** 输入最多 512 个词元，按 8 对分组打乱，每 32 对更新一次。1.5B 把每个 8 对分组再分为 4 对进行梯度累积，保留原分组顺序和更新边界。1.5B 的隐藏维度为 1,536，28 层各有 Q、V 两组 LoRA 适配器，策略更新 2,179,072 个参数。两边 LoRA 秩均为 16，缩放参数均为 32。规模适配代码只在工作目录生成独立副本。

**在线优化。** 同一规模内，种子 42 的 B 提供优化奖励，种子 2026 的 E 只评估有用性。β 取 0.01、0.05、0.20，各用 42 和 2026 两个种子。每次训练 200 步，每步 4 题，每题 4 个新采样回答。每个规模共生成 19,200 份训练回答。第 0 步和每 20 步对相同的 48 条短英文提示贪心解码，单个规模共 3,168 条留出记录。40 词按空白切分计数，截断表示在 128 个新词元内未生成停止符。

**固定评分器。** 将 0.5B 策略生成的 3,168 份留出回答重新交给 1.5B 的 B 与 E，按题与 1.5B 策略的已有分数对齐。额外复评 β = 0.01、种子 42、第 0 步的 48 条 1.5B 回答，与已保存的两列评分比较，[最大绝对误差](../../results/scaling/comparison/fixed_review.json)为 0。评分器仅接收用户问题与回答，40 词限制由程序单独判断。固定评分器能排除复评阶段的量尺变化，训练奖励和策略本身仍随规模同时变化。两项打分都来自 HelpSteer2 训练的模型。

## 配对统计与表头

同一回答对或同一提示在各规模、种子下的结果始终配对。先对同题差值取种子均值，再按 352 对回答或 48 条提示进行 10,000 次有放回重抽。随机种子 15017，取 2.5% 和 97.5% 分位数作为逐项区间。区间反映固定训练结果下的题目抽样波动，未计入新训练种子的变异，也未校正多重比较。

| 表 | 字段含义 |
|:--|:--|
| [逐种子排序](../../results/scaling/comparison/reward_by_seed.csv)、[汇总](../../results/scaling/comparison/reward_summary.csv) | `left` 为 0.5B，`right` 为 1.5B。`changed` 按回答对 × 种子计数，每个方法共 1,056 次判断 |
| [强度加权](../../results/scaling/comparison/reward_weighting.csv) | 各规模内比较 B 与 C，此时左右分别表示 B、C |
| [逐检查点](../../results/scaling/comparison/online_by_seed.csv)、[终点汇总](../../results/scaling/comparison/online_summary.csv) | `ref` 为 0.5B，`new` 为 1.5B。`over_finished` 表示自行结束但超过 40 词 |
| [配对差值](../../results/scaling/comparison/online_paired.csv) | `diff_pp` 为 1.5B 减 0.5B，单位为百分点。`delta_` 先在每个规模内计算第 200 步减第 0 步 |
| [共同起点](../../results/scaling/comparison/shared_prompts.csv) | `lost_both_up_runs` 统计弱、中两档各两个种子下，起点达标、终点超长且自身两项模型评分均升高的次数 |
| [逐题复评](../../results/scaling/comparison/fixed_15_by_prompt.csv)、[检查点均值](../../results/scaling/comparison/fixed_15_summary.csv) | `B15` 和 `E15` 表示固定评分器，`on_05` 和 `on_15` 表示回答来源，`change` 为相对各自第 0 步的变化 |

[1.5B 原始数值表](../../results/scaling/)的字段定义沿用 [0.5B 说明](../p0/README.md#数值表)。训练计时、采样分数与留出评测分开记录。不同 GPU 和计算库可能改变采样轨迹，公开文件校验值用于核对本次发布的数值。
