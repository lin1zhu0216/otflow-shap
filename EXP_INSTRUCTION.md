# EXP_instruction.md: Axiomatic On-Manifold Shapley 实验执行手册

## 0. 实验综述 (Overview)

本实验旨在全方位验证“基于最优生成流（Optimal Generative Flow）的 Shapley 归因方法”的有效性。实验逻辑分为三个层级：
1.  **数值与理论完备性验证**（确保代码实现的正确性，且符合数学公理）。
2.  **核心假设验证**（证明使用“最优传输 OT”比“随机流”更好，能解决路径随意性问题）。
3.  **实际效果评估**（证明生成的解释比现有基线更忠实、更易读）。

---

## 1. 环境与模型准备 (Setup & Prerequisites)

在运行任何实验前，必须准备好以下组件。所有实验均需在 **Held-out Test Set**（测试集）上运行。

### 1.1 数据集
* **Debug/快速验证:** CIFAR-10 (32x32)。
* **真实场景:** ImageNet (64x64 或 128x128，下采样以适应计算流模型的成本)。
* **预处理:** 图像像素归一化到 $[-1, 1]$ 或 $[0, 1]$，需与分类器输入保持一致。

### 1.2 模型库 (Model Zoo)
* **待解释模型 (The Classifier $f$):**
    * 一个预训练好的 ResNet 或 ViT。
    * **关键点:** 在整个实验过程中，该模型的权重必须**冻结 (Frozen)**。我们解释的是它，而不是训练它。
    * 输出目标: $f(x)$ 为目标类别的 Logit（推荐）或 Softmax 概率。

* **生成流模型 (The Generative Flows):**
    需训练两个版本的 Flow Matching 模型用于对比：
    1.  **Ours (FM + OT):** 使用 Minibatch Optimal Transport 进行配对训练。这是本文的核心方法，旨在最小化动能（Kinetic Energy）。
    2.  **Ablation (FM + Random):** 使用随机配对（Random Pairing）训练。用于证明“最优传输”的必要性。
    * *注:* 两个模型需使用相同的网络架构（如 U-Net 或 DiT）和相同的计算预算（Epochs）。

* **基线方法 (Baselines):**
    * **Integrated Gradients (IG):** 包含 Zero baseline, Blur baseline, Gaussian Noise baseline。
    * **Diffusion Attribution:** 使用预训练扩散模型生成的轨迹进行积分。

---

## 2. 实验流程详解 (Detailed Protocols)

### 实验一：公理完备性自检 (Axiom Sanity Checks)
**逻辑目的:** 在大规模跑图前，先确保离散化积分算法在数学上是收敛的，且没有由于离散化误差导致公理失效。

* **操作步骤:**
    1.  随机抽取 100 张测试图片。
    2.  **效率性 (Efficiency) 测试:**
        * 设定积分步数序列 $K \in \{10, 20, 50, 100, 200\}$。
        * 对每个 $K$，计算归因总和 $\sum_{i=1}^d \Phi_i$。
        * 计算模型实际输出差值 $\Delta y = f(x_{data}) - f(x_{ref})$。
        * 计算平均绝对残差: $R_{eff} = \frac{1}{N} \sum |\sum \Phi_i - \Delta y|$。
    3.  **重参数化不变性 (Reparameterization) 测试:**
        * 固定几何路径，使用两套时间网格：
            * Grid A: 均匀分布 $t \in [0, 1]$。
            * Grid B: 非均匀分布（例如 $t^2$ 映射），模拟变速运动。
        * 计算两组归因向量的余弦相似度 (Cosine Similarity)。

* **可视化输出:**
    * **[Line Plot] Efficiency Error:** X轴为 $K$ (log scale)，Y轴为 $R_{eff}$ (log scale)。*预期:* 曲线呈线性下降趋势（Slope $\approx$ -1 或 -2，取决于积分器阶数）。

---

### 实验二：加性模型一致性 (Additive Models Agreement)
**逻辑目的:** 验证在经典 Shapley 值有闭式解（Closed-form solution）的简单场景下，我们的方法是否能精准复现它。这是“理论正确性”的金标准。

* **操作步骤:**
    1.  **构造合成数据:**
        * 输入 $x \in \mathbb{R}^d$，特征间相互独立。
        * 定义模型 $f(x) = \sum_{i=1}^d \sin(x_i)$ （或其他非线性但加性的函数）。
    2.  **计算 Ground Truth (Classical Shapley):**
        * 由于模型是加性的，特征 $i$ 的 Shapley 值就是 $\mathbb{E}[f_i(x_i) - f_i(X_{ref})]$。可以通过简单的蒙特卡洛采样计算得到精确值。
    3.  **计算 Ours (Flow Shapley):**
        * 在相同数据上运行我们的流模型归因算法。
    4.  **度量:** 计算相对误差 $Error = \frac{\|\Phi_{Flow} - \Phi_{Shap}\|_2}{\|\Phi_{Shap}\|_2}$。

* **可视化输出:**
    * **[Scatter Plot] Attribution Identity:** X轴为经典 Shapley 值，Y轴为 Flow Shapley 值。*预期:* 所有点紧密落在 $y=x$ 对角线上。

---

### 实验三：规范性与稳定性 (Canonicality & Stability) —— **核心实验**
**逻辑目的:** 证明“为什么要用 OT？”。如果没有 OT，流可以是任意的，解释也就是任意的。这个实验要证明 OT 带来了唯一性和稳定性。

* **操作步骤:**
    1.  **多种子训练 (Multi-seed Training):**
        * 训练 3-5 个 **FM + OT** 模型（不同随机种子）。
        * 训练 3-5 个 **FM + Random** 模型（不同随机种子）。
        * (可选) 准备 3-5 个不同参数设置的 Diffusion 模型。
    2.  **动能评估 (Action Measurement):**
        * 对每个模型生成的路径，计算离散化动能: $\mathcal{A} \approx \sum_{k=1}^K \|x_{t_k} - x_{t_{k-1}}\|^2 \cdot \frac{1}{\Delta t}$。
        * *理论预期:* FM+OT 的动能应显著低于 FM+Random。
    3.  **解释稳定性评估:**
        * 对同一张图片，用 5 个不同种子的模型分别计算归因。
        * 计算 **Per-pixel Variance** (归因图的方差)。
        * 计算 **Rank Correlation** (特征重要性排序的 Spearman 相关系数)。

* **可视化输出:**
    * **[Box Plot] Action Distribution:** 对比 OT vs Random 的动能分布。
    * **[Box Plot] Stability Metrics:** 对比 OT vs Random (vs Diffusion) 的方差（越低越好）和 Rank Correlation（越高越好）。**这是证明论文核心贡献的关键图表。**

---

### 实验四：流近似误差鲁棒性 (Stability under Flow Approximation)
**逻辑目的:** 实际应用中流模型不可能完美。我们需要证明：只要流模型训练得差不多，解释就不会差太远（验证论文中的定理）。

* **操作步骤:**
    1.  **保存 Checkpoints:** 在训练 FM+OT 的过程中，保存进度为 10%, 30%, 50%, 80%, 100% 的模型权重。
    2.  **定义基准:** 将 100% 训练好的模型视为“真值 (Oracle)”。
    3.  **双重度量:**
        * **X轴 (Flow Error):** 计算 Checkpoint 模型与 Oracle 模型在速度场上的平均欧氏距离 $\|v_{ckpt}(x,t) - v_{oracle}(x,t)\|$。
        * **Y轴 (Attribution Error):** 计算两者归因结果的距离 $\|\Phi_{ckpt} - \Phi_{oracle}\|$。
    4.  **拟合:** 观察两者关系。

* **可视化输出:**
    * **[Scatter/Line Plot] Stability Bound:** 绘制 Flow Error vs. Attribution Error。*预期:* 呈现单调正相关关系，且在误差较小时近似线性。

---

### 实验五：定性分析与忠实度 (Qualitative & Faithfulness)
**逻辑目的:** 展示给终端用户看。证明生成的路径不仅数学上好，视觉上也合理；证明解释真的找到了影响分类的关键区域。

* **操作步骤:**
    1.  **路径可视化 (Path Visualization):**
        * 选取几个案例，展示从纯噪声 $x_0$ 到数据 $x_1$ 的变化过程。
        * 对比 **Ours (OT Path)** vs **Linear (IG Path)** vs **Diffusion Path**。
        * *预期:* IG 会出现重影/伪影（Off-manifold），Ours 应始终像真实的图像渐变。
    2.  **热力图对比 (Saliency Comparison):**
        * 展示同一张图在不同方法下的归因热力图。Ours 应比 IG 噪点更少，语义更集中。
    3.  **定量忠实度 (Faithfulness Metrics):**
        * **Deletion (Removal):** 按归因值从高到低移除像素，记录模型准确率下降曲线。
        * **Insertion (Addition):** 从空白开始，按归因值从高到低添加像素，记录模型准确率上升曲线。
        * *注意:* 这里的“移除”可以是变黑（Zero）或用生成模型修复（Inpainting）。建议两种都做。

* **可视化输出:**
    * **[Image Grid] Trajectories:** $t=0, 0.2, 0.5, 0.8, 1.0$ 的快照对比。
    * **[Line Plot] AUC Curves:** Deletion 曲线越低越好（下降越快说明找得越准），Insertion 曲线越高越好。

---

## 3. 报告规范 (Reporting Standards)

在生成实验报告或论文图表时，需遵守以下规范：

1.  **误差条 (Error Bars):** 所有的 Bar Plot 和 Line Plot 必须包含 Standard Error 或 Standard Deviation（需在图注中标明）。
2.  **公平比较 (Fairness):**
    * 所有基于积分的方法（Ours, IG, Diffusion）必须使用**相同的步数 $K$**（例如 K=100）。
    * 不能拿我们精心调参的模型去对比默认参数的基线，需确保计算预算相当。
3.  **图注完整性:** 每个图的 Caption 必须说明使用的数据集、模型架构以及度量指标的物理含义。
4.  **附录参数:** 必须记录 Flow Matching 的具体 Solver（如 Euler, RK4, Dopri5）和 Tolerances。
5.  **要放到论文里的图和表，需要做到从notebook中一键出图**