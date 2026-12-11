# 论文图集

从标注者比较哪两份回答，到哪些模型按这些比较学习，本页保留了六幅作者原图与两幅按论文重绘的中文图。每幅图均可从图下的链接打开单页 PDF。原图裁取自标出的版本，已去除图外页边和图注，保留图内的文字、数值、图例和子图。

## 方法图

### 人类示范、排序与策略更新

<a href="instructgpt.pdf"><img src="instructgpt.png" alt="人类示范、排序与策略更新" width="540"></a>

示范答案给监督微调提供目标文本。同题排序训练相对评分器；策略以该分数为奖励做 PPO 更新，并以监督微调策略为参照控制偏移。最终还要在留出提示上再做人工比较。

中文重绘。依据 Long Ouyang 等的 *Training language models to follow instructions with human feedback*，arXiv v1，第 3 页图 2、第 3.5–3.6 节。[论文](https://arxiv.org/abs/2203.02155v1) · [单页 PDF](instructgpt.pdf)

### OpenAssistant 对话树

<a href="openassistant.pdf"><img src="openassistant.png" alt="OpenAssistant 对话树" width="540"></a>

一个根提示可以分出多个回复，沿树的一条路径才是一段单独对话。要比较模型回复，应先确认它们承接的是同一条历史；同一棵树内所有节点不能都当作同题备选。

原图为 Andreas Köpf 等的 *OpenAssistant Conversations -- Democratizing Large Language Model Alignment*，arXiv v2，第 3 页图 1。[论文与许可记录](https://arxiv.org/abs/2304.07327v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [单页 PDF](openassistant.pdf)

### DPO 与显式奖励建模

<a href="dpo.pdf"><img src="dpo.png" alt="DPO 与显式奖励建模" width="540"></a>

两条路线使用的输入都是偏好对。左侧先拟合奖励模型，再由策略生成回答并更新。右侧直接比较策略相对参考模型给胜者和败者分配的概率，用偏好损失更新策略。

原图为 Rafael Rafailov 等的 *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*，arXiv v3，第 2 页图 1。[论文与许可记录](https://arxiv.org/abs/2305.18290v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [单页 PDF](dpo.pdf)

### RLAIF 与 RLHF 的反馈来源

<a href="rlaif.pdf"><img src="rlaif.png" alt="RLAIF 与 RLHF 的反馈来源" width="540"></a>

同一监督微调模型生成候选。上方的模型评价者和下方的真人分别给候选排序，各自形成奖励模型和策略。两条路径末端的策略仍需由独立评价检验。

原图为 Harrison Lee 等的 *RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback*，arXiv v3，第 2 页图 2。[论文与许可记录](https://arxiv.org/abs/2309.00267v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [单页 PDF](rlaif.pdf)

### WebGPT 的证据和人工对照

<a href="webgpt.pdf"><img src="webgpt.png" alt="WebGPT 的证据和人工对照" width="540"></a>

WebGPT 在浏览过程中收集摘录，回答可引用这些来源。与受训示范者比较时可核查引用；与 Reddit 高票答案比较时，作者去掉模型的引文，并另请一批评审。两个偏好率对应不同的评价条件。

中文重绘。依据 Reiichiro Nakano 等的 *WebGPT: Browser-assisted question-answering with human feedback*，arXiv v3，第 3–4 页第 2、3 节及第 5–6 页第 4.1 节与图 2。[论文](https://arxiv.org/abs/2112.09332v3) · [单页 PDF](webgpt.pdf)

### PRISM 的参与者与对话采集

<a href="prism.pdf"><img src="prism.png" alt="PRISM 的参与者与对话采集" width="540"></a>

1,500 人完成前置问卷，1,396 人留下对话。首轮从模型池抽取四个模型应答，参与者分别评分；后续轮次从首轮最高分模型采两个回答。问卷与评分按参与者相连，8,011 场对话来自这一采集设计。

原图为 Hannah Rose Kirk 等的 *The PRISM Alignment Dataset: What Participatory, Representative and Individualised Human Feedback Reveals About the Subjective and Multicultural Alignment of Large Language Models*，NeurIPS 2024 正式版，第 2 页图 1。[论文与许可记录](https://openreview.net/forum?id=DFr5hteojx) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [单页 PDF](prism.pdf) · [正式版原文](https://proceedings.neurips.cc/paper_files/paper/2024/file/be2e1b68b44f2419e19f6c35a1b8cf35-Paper-Datasets_and_Benchmarks_Track.pdf)

## 论文中的实验图

### DPO 的情感生成与摘要实验

<a href="dpo-results.pdf"><img src="dpo-results.png" alt="DPO 的情感生成与摘要实验" width="540"></a>

左图以情感分类器构造偏好并评价 IMDb 生成，在相近 KL 距离下比较不同策略的奖励。右图用 GPT-4 比较模型摘要与人工参考摘要，并改变采样温度。两个子图的纵轴和评价者都不同。

原图为 Rafael Rafailov 等的 *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*，arXiv v3，第 7 页图 2。[论文与许可记录](https://arxiv.org/abs/2305.18290v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [单页 PDF](dpo-results.pdf)

### 有用性评分差与成对偏好

<a href="helpsteer-results.pdf"><img src="helpsteer-results.png" alt="有用性评分差与成对偏好" width="390"></a>

横轴是比较两份回答后得到的综合偏好，纵轴是两份回答原有的有用性评分差。即使两份回答的有用性评分相同，成对判断也可能偏向一侧。图中每格是占全部回答对的比例。

原图为 Zhilin Wang 等的 *HelpSteer2-Preference: Complementing Ratings with Preferences*，ICLR 2025 正式版，第 4 页图 1。[论文与许可记录](https://openreview.net/forum?id=MnfHxPP5gs) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [单页 PDF](helpsteer-results.pdf) · [正式版原文](https://proceedings.iclr.cc/paper_files/paper/2025/file/8e237ec6d3bc86f6d4967e9c7eef37ff-Paper-Conference.pdf)

## 从原文重新导出

在仓库根目录执行下列命令。脚本读取固定论文版本，校验整份 PDF 的 SHA-256，再按清单中的页码与矩形坐标提取图版。会议定稿和 arXiv 版本各自校验。中文图使用 Matplotlib 绘制，在 Linux 上可指定 Noto Sans CJK SC 的字体文件。

```bash
python -m pip install pymupdf matplotlib
python figures/papers/build.py
# 单图示例
python figures/papers/build.py dpo
```

[版本、作者、许可及裁图坐标](manifest.json) · [重建脚本](build.py) · [文献索引](../../literature/README.md)
