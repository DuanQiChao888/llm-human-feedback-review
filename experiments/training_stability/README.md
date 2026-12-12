# 训练抽样与跨任务迁移

同一个词项排序器分别学习有用性和无害性偏好。固定待比较的两份回答后，训练任务改变会使优选回答的预测准确率相差多少？这里用新的训练抽样和此前五方法比较未使用的官方测试前文检验这一差值。

<a href="../../results/training_stability/domain_stability.png"><img src="../../results/training_stability/domain_stability.png" alt="三个训练预算下的同域与跨域差值：八个训练种子的逐次差值与测试前文配对区间" width="610"></a>

| 测试任务 | 测试对数 | 同域吻合率 | 异域吻合率 | 同题差值 | 八次训练的差值范围 | 测试题 95% 区间 |
|:--|--:|--:|--:|--:|--:|--:|
| 有用性 | 2,082 | 61.10% | 40.73% | +20.37 | 19.40–21.28 | 17.60–23.20 |
| 无害性 | 2,044 | 63.91% | 40.86% | +23.05 | 20.45–24.85 | 20.22–25.87 |

表中每个模型使用 8,000 对训练回答。末三列单位为百分点。每个任务与每种训练预算下，八个种子的同域减异域差值均为正。[三个预算的完整统计](../../results/training_stability/summary.csv) · [逐种子结果](../../results/training_stability/by_seed.csv) · [逐题胜、平、负](../../results/training_stability/predictions.csv.gz)

### 样本与训练

- 在 HH-RLHF 的 helpful-base 和 harmless-base 官方测试划分中，先排除五方法共同样本的 512 个对话前文。两个任务共同使用的一个前文从两侧删除，无害性任务另去掉两条重复前文，留下 4,126 个互异前文。按原始行号取各前文首条有效记录。
- 官方两个训练集各自去重，删除与任一完整测试分割有相同前文的记录，分别留下 43,522 和 41,761 个前文。前文归一化采用 Unicode NFKC、大小写归一和空白合并。
- 八次抽样分别使用 1101 到 1108 作为散列输入。每个训练域独立排列合格行号，从同一排序的前 500、2,000、8,000 对建立嵌套训练样本。单次训练样本内无放回，不同种子间允许同一条记录再次出现。每个训练域、种子和预算组合均重新拟合词表、逆文档频率和成对逻辑回归，总共拟合 48 次。[固定特征与优化参数](../comparison/protocol.json) · [每次训练的样本行号摘要](../../results/training_stability/fits.csv)
- 选中发布的胜者得 1 分，预测相同得 0.5 分，采用与五方法比较相同的八位小数分差精度。对每道题计算两个方法得分之差，先跨八次训练求均值，再在任务内按前文配对重抽样 5,000 次。图区间反映这些已拟合模型在测试前文抽样上的波动。左图每行的八个点分别对应八次训练抽样。

### 复现

从仓库根目录运行。CPU 即可完成拟合与验证。如果已有同版本的四份压缩数据文件，可直接从第三条命令开始。

```bash
python -m pip install -r experiments/comparison/requirements-cpu.txt
python experiments/comparison/fetch_inputs.py --cache .cache/hh-base
python experiments/training_stability/run.py --cache .cache/hh-base --output .cache/hh-stability
python experiments/training_stability/verify.py --results .cache/hh-stability
diff -u results/training_stability/summary.csv .cache/hh-stability/summary.csv
```

[输入文件与 SHA-256](../comparison/data-lock.json) · [筛选计数](../../results/training_stability/protocol.json) · [双环境复核](../../results/training_stability/reproduction.json)

离线核对发布结果只需运行 `python experiments/training_stability/verify.py`。脚本检查 4,126 个前文的唯一性和 48 个模型的预测是否齐全，再从 198,048 条胜、平、负记录重算两类吻合率、抽样范围、样本标准差、正差值次数和六个配对区间。

### 迁移差的解释

两套模型使用相同的特征、损失、预算与测试回答，重复训练后仍出现明显的同域优势。这里估计的是两个 HH 数据分割之间的整体迁移差。两类分割的提问主题、回答风格与标注目标一起变化，现有数据无法分解它们各自的贡献。

若要检验改变评价目标本身会怎样，需要同一批回答在两种目标下的独立判定。若要研究扩大选答预算后的优化偏差，则需要每题多份不同候选、负责选答的代理奖励，以及独立的质量评价。当前数据每条记录仅有两份固定回答，能检验成对排序与训练抽样的稳定性。
