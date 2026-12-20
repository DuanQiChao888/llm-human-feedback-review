# 方法图和评测图

| 图 | 数据来源与统计单位 | 原始材料 |
|---|---|---|
| [模型规模与 KL](../results/scaling/inference/scale_curves.png) · [停止条件](../results/scaling/inference/scale_budget.png) | 12 次在线训练，48 条提示按题配对 | [轨迹](../results/scaling/inference/trajectories.csv) · [绘图](../experiments/scaling/inference/draw.py) |
| [偏好排序](../results/scaling/inference/scale_rm.png) · [固定复评](../results/scaling/inference/scale_fixed.png) | 30 次奖励训练，两个规模共用一套 1.5B 评分器复核在线生成 | [统计](../results/scaling/README.md) · [复算](../experiments/scaling/inference/effects.py) |
| [排序与改选](../results/p0_analysis/rm.png) | HelpSteer2，352 对严格偏好，三个训练种子 | [预测](../results/p0/rm_predictions.csv) · [绘图](../experiments/p0_analysis/plot.py) |
| [在线训练](../results/p0_analysis/online.png) · [长度分解](../results/p0_analysis/budget.png) | 48 条留出提示，三档 KL 约束，每档两个训练种子 | [逐题记录](../results/p0/heldout_values.csv) · [配对分析](../results/p0_analysis/README.md) |
| [InstructGPT 训练流程](rlhf.svg) | 依据 Ouyang 等的 InstructGPT 图 2 重绘 | [绘图脚本](draw_methods.py) · [作者原文](https://arxiv.org/abs/2203.02155) |
| [分差与成对选择概率](pair.svg) | Bradley–Terry 模型在分差 −2、0、2 时的理论选择概率 | [绘图脚本](draw_methods.py) |
| [PRISM 的组内评分极差](prism.svg) | Kirk 等附录 S.5 图 29。不同参与者 40 组，同一参与者 44 组 | [绘图脚本](draw_methods.py) · [逐篇图解](../literature/README.md#paper-15) |
| [评分与直接偏好](../results/paper_reproduction/joined_heatmap.png) | HelpSteer2 的单回答评分与成对偏好。每格分母为全部 9,125 对 | [逐格计数](../results/paper_reproduction/heatmap.csv) · [逐题复算](../experiments/paper_reproduction/README.md) |
| [长度规则的吻合率](../results/hh_length_zh.svg) | HH-RLHF 两类测试集。比较末轮字数，等长计半 | [分组计数](../results/hh_length_summary.csv) · [绘图脚本](../experiments/plot.py) |
| [综合偏好强度与题内分歧](../results/helpsteer_votes_zh.svg) | HelpSteer2-Preference 验证集。分母为各强度下的回答对数 | [计数](../results/helpsteer2_by_published_strength.csv) · [绘图脚本](../experiments/plot.py) |
| [冻结模型与长度规则](../results/neural/length_vs_reward_zh.png) | 两个 HH 子集各 256 对 | [逐题得分与截断记录](../results/neural/pair_scores.csv) · [配对区间](../results/neural/metrics.json) |
| [跨训练域比较](../results/comparison/domain_transfer.png) | 同样的测试回答对，按两个任务分别训练词项排序器 | [训练预算、分母及吻合率](../results/comparison/budget_transfer.csv) · [协议](../experiments/comparison/README.md) |
| [训练样本重抽](../results/training_stability/domain_stability.png) | 8 种训练种子、3 种规模、2 个任务。分别计算训练极差和测试前文配对区间 | [按种子明细](../results/training_stability/by_seed.csv) · [重抽汇总](../results/training_stability/summary.csv) |
| [选答预算与评价](../results/selection_bias/selection_curve.png) · [四项专家分](../results/selection_bias/expert_dimensions.png) · [逐篇专家分差](../results/selection_bias/document_gains.png) | SummEval 的 100 篇新闻，每篇固定 8 个不同摘要。误差区间按新闻重抽 | [各预算数值](../results/selection_bias/summary.csv) · [选答与评分](../experiments/selection_bias/README.md) |
| [评分器与正文对照](../results/selection_bias/scorer_controls.png) | 100 篇新闻，50 组等长互换，另设无正文条件 | [配对差](../results/selection_bias/scorer_transfer/paired.csv) · [绘图代码](../experiments/selection_bias/plot_controls.py) |
| [专家与众包评价](../results/selection_bias/panel_comparison.pdf) | 左图为全部 100 篇新闻，右图为八选一时首选不同的 83 篇。散点面积表示同一坐标的篇数 | [逐篇记录](../results/selection_bias/scorer_transfer/panel_directions.csv) · [评审分差](../results/selection_bias/scorer_transfer/panel_contrasts.csv) · [绘图](../experiments/selection_bias/plot_panels.py) |
| [正文互换与候选数](../results/selection_bias/context_budget.pdf) | 50 组新闻配对，图中区间对应各档候选数。预算间差值按同一批新闻成对估计 | [逐篇估计](../results/selection_bias/scorer_transfer/context_by_article.csv) · [预算间差值](../results/selection_bias/scorer_transfer/context_budget.csv) · [绘图](../experiments/selection_bias/plot_panels.py) |
| [候选系统敏感性](../results/selection_bias/system_influence.png) | 七选一时两种评分器分别剔除 16 个系统，按新闻重抽 | [逐系统结果](../results/selection_bias/system_sensitivity.csv) · [复算方法](../experiments/selection_bias/README.md#逐系统剔除) |

[文献图版](papers/README.md) 区分作者原图和中文重绘，逐项登记署名、出处及许可。[文献图谱](../literature/README.md) 展示全部 24 篇研究的方法图。

## 重新绘制

从仓库根目录运行。首页图直接读取公开的 CSV，每幅缩略图链接到相应的全尺寸图。

```bash
python figures/draw_methods.py
python figures/overview/build.py
```

首页绘图需要 Matplotlib，以及 Noto Sans CJK SC、微软雅黑或苹方中的任意一种中文字体。统计图的原始脚本与数据单位见上表。
