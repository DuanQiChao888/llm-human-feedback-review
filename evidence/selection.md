# 文献选择与原文核对

研究问题是大语言模型后训练中，人类提供的判断怎样构成奖励，以及从这种奖励可以推断哪一种回答质量。文献追溯以 InstructGPT、奖励过度优化和 AI 反馈研究为起点，向前追到轨迹比较、语言模型偏好微调和摘要任务；再沿作者公开的数据、实验和实现，补入保留个体评分、逐票理由和跨人群比较的工作。这里采用问题导向的专题选文。

| 需要补足的证据 | 用来定位原始材料的题名与术语 | 取舍依据 |
|---|---|---|
| 人怎样提供信号 | human preferences、summarization、instruction following、pairwise comparison | 选有标注说明、候选来源或直接人工对照的原始工作 |
| 奖励怎样使用 | reward modeling、direct preference optimization、reward overoptimization | 区分有相同偏好输入、训练机制却不同的方法，保留能辨明对照对象的实验 |
| 评审能看到什么 | WebGPT、Sparrow、evidence、human evaluation | 查评审界面及可访问的材料，再解释事实性、证据支持或偏好率 |
| 谁对什么有分歧 | PRISM、OpinionQA、HelpSteer2-Preference、annotator disagreement | 优先保留公开量尺、个体票或分布；记录综合标签与原始评分的对应方式 |
| 表面特征和评价条件 | summary length、length-controlled evaluation、reward benchmark | 逐项注明是否真人判断、是否作长度控制以及用于哪一任务 |
| 其他来源的对照 | RLAIF、process supervision、rule-based reward、Lean、reward ensembles | 选能区分来源、监督粒度和使用环节的案例，用于比较不同反馈的可验证范围 |

查阅入口为论文正式发表页、作者 arXiv 全文、作者项目和数据发布页。索引 [papers.csv](../literature/papers.csv) 按篇记录定位、主要观察和适用条件。对于同一工作的预印本和会议版本，按一项工作统计。数据说明和代码仓库随对应论文登记。只给模型裁判分数的评测不能用作真人偏好的测量，但可以作为评价器发生变化的对照。涉及历史基准名次的论文以文中当时的实验条件解释。

逐题统计使用 HH-RLHF 和 HelpSteer2-Preference 的固定版本。两者的下载版本和文件散列见 [data-lock.json](../experiments/data-lock.json)，每道题的计数可分别从[长度分析](../results/hh_length_pairs.csv)和[人工评价子集](../results/helpsteer2_val_annotations.csv)聚合得到。已发表的数字保留原实验定义。理论曲线和方法图另列于[图表说明](../figures/README.md)。
