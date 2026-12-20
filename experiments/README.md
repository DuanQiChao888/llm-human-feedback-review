# 人类偏好与选答评测

[模型规模与 KL 约束](scaling/README.md)包含 Qwen2.5-1.5B 的训练、两个规模的固定评分器复评及[逐题配对分析](../results/scaling/README.md#复算)。

[评分器与正文对照](selection_bias/README.md) · [任务迁移](comparison/README.md) · [训练稳定性](training_stability/README.md) · [属性与偏好](paper_reproduction/README.md)

## 奖励与策略训练

[Qwen2.5-0.5B 训练流程](p0/README.md)覆盖五种偏好目标和三档 KL 约束。[配对统计与绘图](../results/p0_analysis/README.md#复算)只用导出的数值表。

## 长度基准与偏好分歧

两项分析使用作者发布的人工标签。第一项检验选择较长回答能在多大程度上还原发布的偏好标签，第二项检查面对同一对回答时评分员是否选择同一边。所有输入、过滤步骤和结果均可在 CPU 上复算。

另从第一项的测试数据中抽取 512 对，在 GPU 上用同一个公开奖励模型打分，将模型与长度规则放在相同题目上比较。见[奖励模型实验与分片复核](neural/README.md)。

## 运行

在仓库根目录执行以下命令。Python 3.10–3.13 均可使用。新环境可依次安装依赖、计算结果和绘图。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python experiments/run.py
python experiments/plot.py
python experiments/verify_results.py
```

PowerShell 的激活命令是 `.venv\Scripts\Activate.ps1`。安装中文字体 Noto Sans CJK SC 或微软雅黑后，可执行 `python experiments/plot.py --language zh` 重建中文图。默认图表用英文标注。同一图分别导出为 SVG 和 PNG。

首次运行从 Hugging Face 作者仓库下载 3 份 gzip 文件，合计 16.96 MB（十进制）。脚本逐项检查固定版本、文件大小和 SHA-256。数据默认保存在用户缓存目录 `~/.cache/reward-source-study`。在不能直接访问数据站点的服务器上，将已校验的缓存文件传到目标机器的项目专属目录，再执行下面的命令。两项分析共用这三份文件。

```bash
python3 experiments/run.py --offline --cache-dir cache --output results
python3 experiments/plot.py --results results
python3 experiments/verify_results.py --results results
```

在用户指定的 Linux x86_64 容器中，以 Python 3.10.12、NumPy 1.22.2、Matplotlib 3.7.3 实际复跑。分析用时 2.839 秒，英文绘图用时 0.877 秒，均为墙钟时间，未计文件传输。与本机输出相比，1 份 JSON 和 5 份 CSV 的文件哈希全部相同。该次测量仅描述这套设备与缓存状态。环境与校验值见 [运行回执](../results/reproduction.json)。

## 较长回答与 HH-RLHF 发布标签

只使用基础模型的 `helpful-base/test` 和 `harmless-base/test`。每条记录有 `chosen` 和 `rejected` 两份对话串。分别在最后一个换行分隔的 `Assistant:` 标记处切开。标记前的历史必须逐字相同，保留历史中此前的所有轮次。对末轮回答去除前后空白，剔除空回答和两侧文本完全相等的记录。由此保留 helpful 的 2,339/2,354 对及 harmless 的 2,303/2,312 对。完整排除计数见 [metrics.json](../results/metrics.json)。

主分析以 Unicode 字符计长，包含内部空白和标点。和发布的 `chosen` 一边相同计 1，落在另一边计 0，两边等长计 0.5。无信息的公平随机选择，每题期望为 0.5。按空白字符切词重复计算，观察读数是否依赖计量单位。

| 测试集 | 有效对数 | 较长一方为 chosen | 较短一方为 chosen | 字符等长 | 字符规则吻合率及 95% 区间 | 切词规则吻合率 |
|---|---:|---:|---:|---:|---|---:|
| helpful-base | 2,339 | 1,390 | 934 | 15 | 59.75% [57.78%, 61.76%] | 59.94% |
| harmless-base | 2,303 | 1,021 | 1,271 | 11 | 44.57% [42.58%, 46.61%] | 44.01% |

字符规则在两套样本上的吻合率相差 15.18 个百分点，95% 区间为 12.33–17.97 个百分点。两套数据的目标、上下文和采集方式均有差异，长度也随内容、格式和拒答方式而变。本文用同一条规则描述两个样本中的相关性。原研究的红队采集界面要求操作者选择更有害的回答来继续对话，本文计分以发布表中的 `chosen` 字段为准。[Bai 等，2022，§2](https://arxiv.org/abs/2204.05862) · [作者数据卡及固定版本](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa)

区间使用 5,000 次百分位自助法，随机种子 20261210。每个子集按相同对话历史分簇重抽，簇中的所有候选对同时进入重采样。按抽中样本的对数重新计算比例，保留按回答对加权的原估计量。两个子集分别有 2,339 和 2,301 个不同历史，未发现跨子集的相同完整历史。差值区间由两个子集独立重抽后的比例相减得到。相关对话家族或评分员身份无法从这两列恢复，这些用现有数据算出的区间只涵盖按相同文本历史分簇可估计的样本波动。

## 同题标注分歧

采用 NVIDIA HelpSteer2-Preference 的 `split=val` 全部 448 对独立提示。使用 `all_preferences_unprocessed` 中的 1,521 票，按负数、零、正数分别表示偏向回答 1、平局、偏向回答 2。实际验证集个人票中没有零。同向但强度不同仍算方向一致，某题同时有正票与负票则计为双方都获得支持。每题得到 2–5 张个人票。

260/448 对的全部标注方向相同，比例为 58.04% [53.57%, 62.50%]。其余 188/448 对有相反方向的投票，比例为 41.96% [37.50%, 46.65%]。这些区间同样按提示重采样。另一个常用读数按同题内所有评分员的两两组合计数，1,362/2,000 个组合方向相同，占 68.10%。拥有更多票的题目在后一读数中权重更高。

| 发布的偏好强度绝对值 | 题数 | 含相反方向票的题数 |
|---|---:|---:|
| 0 平局 | 96 | 96 |
| 1 略优 | 159 | 33 |
| 2 较优 | 111 | 34 |
| 3 明显较优 | 82 | 25 |

作者发布的整体偏好使用相近标注来汇总。平局有时把两个不同方向的判断合并在一起。这里的 96 个汇总平局均有人支持两边，个别评分员却没有投过 0。原始分歧只能解释本次公布的验证数据，无法据此估算所有开放式任务的人群意见分布。[Wang 等，2024](https://arxiv.org/abs/2410.01257) · [固定版本及标签定义](https://huggingface.co/datasets/nvidia/HelpSteer2/blob/990b2711a36180dd19d9c94b8627844866f8982a/README.md)

### 开放式回答人工评价子集

[448 题索引](../results/helpsteer2_val_annotations.csv) 收录原文件行号、验证集内行号、提示和两份回答的 SHA-256、每题原始偏好强度、两侧票数、平票及发布强度。两种行号都从 1 开始。索引来自作者已有人工标注。索引保存了逐票计数和原始位置。使用以下命令在本地查看第 1 个验证样本的原始回答、票数与理由。

```bash
python experiments/inspect_case.py --val-row 1
# 服务器专用缓存
python3 experiments/inspect_case.py --val-row 1 --offline --cache-dir cache
```

原文件第 8,678 行要求按照给定例子列出古怪的超能力。回答 1 列举 20 种与手有关的点子，并逐条解释。回答 2 给出 30 条动物、天气和变形等主题的短句。5 票依次是 −3、+1、+1、+1、−3。支持回答 1 的两条理由强调贴近示例或给出解释，支持回答 2 的理由强调数量、题材变化或减少重复。作者保留的三条相近判断均为 +1，发布的 +1 表示“回答 2 略优”。同一个最终标签包含了不同的取舍。此例按其可读性选入，用于解读投票，分歧率由完整验证集计算。

## 文件与署名

- [固定数据清单](data-lock.json) 记录官方仓库、revision、相对路径、压缩文件字节数、许可和 SHA-256。
- [HH 回答对索引](../results/hh_length_pairs.csv) 记录每一保留回答对的原文件行号、历史哈希、两种长度。原始对话可由作者文件按行找回。
- [长度汇总](../results/hh_length_summary.csv)、[按票数分组](../results/helpsteer2_by_rater_count.csv)、[按发布强度分组](../results/helpsteer2_by_published_strength.csv) 支持独立制表和作图。原始指标的率在 CSV 与 JSON 中均用 0–1 表示。
- HH-RLHF 来自 Anthropic 与 Bai 等人，作者标示 MIT。HelpSteer2-Preference 来自 NVIDIA 与 Wang 等人，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本目录对后者做了验证集筛选、文本哈希、票数汇总、中文转述及作图。示例复核时请保留上述作者、版本和修改说明。
