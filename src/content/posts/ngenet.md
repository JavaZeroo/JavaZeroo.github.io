---
title: "NgeNet论文理解"
pubDate: 2022-08-25 17:09:16
description: "传统的点云配准算法（ICP：迭代最近点算法）效果不够理想，所以考虑改用深度学习方法。"
categories:
  - "📝学习"
tags:
  - "深度学习"
  - "cv"
  - "点云配准"
  - "NgeNet"
---
****
传统的点云配准算法（ICP：迭代最近点算法）效果不够理想，所以考虑改用深度学习方法。
这里采用[NgeNet](https://paperswithcode.com/paper/neighborhood-aware-geometric-encoding-network)。

> Neighborhood-aware Geometric Encoding Network
> 邻域感知几何编码网络
>
> 论文链接：[https://arxiv.org/abs/2201.12094](https://arxiv.org/abs/2201.12094)

## Introduction

### 点云配准深度学习方法的分类

作者把现有方法分成两类：

1. 端到端（end-to-end）：把特征学习（feature learning）和变换估计（transformation estimation）放到同一个模型里。
	1. 一部分方法先建立点对关系，再做后续的 Procrustes 分析；
	2. 另一部分方法更关注点云之间的全局特征。

2. 特征学习（feature-learning）：专注于学习有区分度的点特征（discriminative point feature），变换则交给位姿估计器（pose estimator）来求解。

### 提出网络

NgeNet 用多尺度结构显式提取不同邻域大小下的逐点特征，再用几何引导编码模块充分提取几何信息。此外还设计了一套投票机制，为每个点挑选合适的邻域大小，并在缺乏区分度的表面上剔除不可靠的特征。


### 主要贡献

- 把多尺度结构与几何引导编码结合起来，提取同时包含几何与语义信息的多层次特征。
- 设计多层次一致性投票，为每个点挑选合适的邻域尺度，筛掉不可靠的邻域。
- 整套做法不绑定特定模型，很容易迁移到其他骨干网络上提升效果。


## Preliminaries（预备知识）

### 点云配准问题的数学表达
:::note{type="info"}
arg 是变元（即自变量 argument）的英文缩写。
arg min 表示使后面这个式子取得最小值时的变量取值；
arg max 表示使后面这个式子取得最大值时的变量取值。
例如对于函数 F(x,y)：
arg min F(x,y) 就是指 F(x,y) 取最小值时变量 x, y 的取值；
arg max F(x,y) 就是指 F(x,y) 取最大值时变量 x, y 的取值。
:::

$$
arg\ \underset{T}{\mathrm{min}}\frac{1}{|\sigma|}\sum_{(i, j)\in \sigma}||T (x_i ) − y_j ||_2
$$



> [Cardinal Number（基数）](https://zh.wikipedia.org/wiki/%E5%9F%BA%E6%95%B0_(%E6%95%B0%E5%AD%A6))：集合论中刻画集合大小的数。

### 邻域分析

特征学习通常用 encoder-decoder 网络提取特征。
模型输入点的三维坐标 $X\in\mathbb{R}^3$，经过网络后维度从 $N\times 3$ 变成 $N \times C $，意思是给每个点输出 C 维特征。

影响邻域范围的做法有两种：一种是堆叠连续的卷积层，隐式扩大邻域范围；另一种是在 encoder-decoder 网络中用步长逐层翻倍的卷积层来模拟点云下采样（downsample）。

## 方法

### 网络

![NgeNet的网络架构](../../assets/images/ngenet/Architecture-of-NgeNet.png)

从图中可以看出，NgeNet 是一个 encoder-decoder 网络：
- **encoder 模块**：由 **residual-style [KPConv](https://arxiv.org/abs/1904.08889)** / **strided KPConv** 层、**Instance Norm** 层和 **Leaky ReLU** 层（k=0.1）组成。

  > KPConv 是一种用于三维点云的卷积方式。

- **decoder 模块**：上采样块用最近邻搜索做特征插值。**unary block** 由一个线性层（MLP）、一个 Instance Norm 层和一个 Leaky ReLU 层（k=0.1）组成；**last unary block** 只由一个线性层（MLP）组成。

### 输入是什么？

输入为源点云 $X$ 及其初始描述子 $F_X$、目标点云 $Y$ 及其初始描述子 $F_Y$：

- 其中 $F_X$ 和 $F_Y$ 都初始化为全 $1$ 矩阵。



### 组成部分

#### SIAMESE MULTI - SCALE BACKBONE

> 孪生多尺度骨干网络

**用途：**处理输入的点云。

**如何工作？**

- Shared Encoder：从图中绿色的 Encoder 部分可以看到，这里一共做了四阶段卷积，目的是逐步扩大邻域范围。四阶段共产生四个输出：最后一层得到 **Super points $X'$** 和对应的特征 $F^{en}_{X'}$（我理解上标 en 指 encoder 的最后一层输出；下文会经常提到点集 $X'$ 及其中的点 $x'_i \in X '$）。前三个阶段输出的特征记为 $F^1_{X}, F^2_{X}, F^3_{X}$，作为中间变量保存下来，供 decoder 生成多尺度特征。注意，从 $F^1_X$ 到 $F^3_{X}$，**每个点特征覆盖的邻域感知范围逐层扩大**（这一点来自 KPConv）。

  - Shared Encoder 最终输出 $X' \in \mathbb{R}^{N' \times 3}$ 和 $F^{en}_{X'} \in \mathbb{R}^{N' \times D_{en} }$，合起来应该是 $(X', F^{en}_{X'}) \in \mathbb{R}^{N' \times (3+D_en)}$（**有待考证**）。

- Parallel Decoder：解码时会用到前面保存的 $F^1_{X}, F^2_{X}, F^3_{X}$，以及下文要介绍的 $F^{inter}_{X'}$，共四个输入，最终输出关于 $X'$ 的高、中、低三个层次的特征。

- 先定义一个后面要用到的函数：
  $$
  \phi (F^1 , F^2 , g) = cat[Up(g(F^2 )), F^1 ]
  $$
  其中 $F^1$ 和 $F^2$ 是输入特征，$g$ 表示 MLP 或 Identity Layer，$cat$ 表示 concatenation（矩阵拼接），$Up$ 表示最近邻上采样（nearest upsampling）。

- 由此可以写出 $F^l_X , F^m_X$ 和 $F^h_X$ 的计算式：

$$
\begin{split}
F^l_X &= MLP_2(\phi(F^1_X, F^2_X, MLP_1), \\
F^m_X &= MLP_5(\phi(F^1_X, \phi (F^2_X, F^3_X, MLP_3), MLP_4), \\
F^h_X &= MLP_8(\phi(F^1_X, \phi (F^2_X, \phi (F^3_X, F^{inter}_X, Identity), MLP_6), MLP_7 ).
\end{split}
$$

- 同时输出 overlap（重叠度）分数 $O_X$ 和 saliency（显著性）分数 $S_X$。

#### GEOMETRIC - GUIDED ENCODING

> 几何引导编码

GGE 模块是一个单输入、单输出的模块。

![GGE模块](../../assets/images/ngenet/Architecture-of-GGE.png)

**用途：**GGE 以 super points 及其潜在特征（**也就是 Shared Encoder 输出的 $(X', F^{en}_{X'}) \in \mathbb{R}^{N' \times (3 + D_{en})}$**）作为输入，输出几何增强后的特征。

**如何工作？**

- Normal vectors smoothing（法向量平滑）：这一步用来求 super points 的法向量（normal vector），做法比较特别。它没有直接调 Open3D 库在稀疏点集上计算，而是把 super points 映射回原始完整点集，取周围原始点的法向量求平均，得到每个 super point 的法向量：

$$
N_{X_i^{'}}=\frac{1}{|J_i^N|}\sum_{x_j \in J_i^N}{N_{X_j}}
$$

公式中 $J_i^N = \{x_j| \left|| x_j-x'_i \right|| < r^N \}$，其中 $x_j\in X$，$r^N$ 是 $x'_i$ 的邻域半径。
:::note{type="info"}
稍微解释一下公式：

$N_{X'_i}$ 是要求出的 $X'$ 法向量；

$J^N_i$ 表示点 $x_i$ 邻域内的点。
:::

- Geometric encoding（几何编码）：这一步计算每个点的几何特征 $G_{x'_i}$，用的是 [PPF（Point Pair Feature）](https://campar.in.tum.de/pub/drost2010CVPR/drost2010CVPR.pdf)：

$$
\begin{equation}
\begin{split}
PPF(x'_i, x'_j) &= (\angle(x'_j-x'_i, N_{x'_i}), \angle(x'_j-x'_i, N_{x'_j}), \angle(N_{x'_i}, N_{x'_j}), \left|| x'_i - x'_j\right||_2), \\
G_{x'_j} &= f_1(x'_i, x'_j-x'_i, PPF(x'_i, x'_j)), \\
G_{x'_i} &= max\{ G_{x'_j}|x'_j \in J^G_i \}.
\end{split}
\end{equation}
$$

公式中 $\angle(\cdot, \cdot)\in(0, \pi)$ 表示两个向量之间的夹角，$f_1$ 是 PointNet 里的一个函数，$J^G_i = \{x'_j \left|| x'_j-x'_i\right||<r^G\}$，$r^G$ 是 $x'_i$ 的邻域半径，$max(\cdot)$ 表示按通道做最大池化（channel-wise max-pooling）。
:::note{type="info"}
这个公式也解释一下：

PPF 我理解就是一个四维向量，按 NgeNet 公式里的顺序依次是：第一个法向量与两点连线向量 d 的夹角、第二个法向量与向量 d 的夹角、两个法向量之间的夹角，以及两点之间的距离，对应下图中的 $(F_2, F_3, F_4, F_1)$。

![原论文的图片](../../assets/images/ngenet/PPF.png)

$f_1$ 函数：暂时不清楚具体形式。
$G_{x'_i}$：在邻域内的 $G_{x'_j}$ 上取最大值；至于 channel-wise 在点云里对应什么几何含义，暂时还不清楚。
:::

- Semantic encoding：**需要更新**

## 损失函数

损失函数分成两部分来看：特征损失，以及重叠度与显著性损失。

### 特征损失

特征损失针对前面提到的 $F^h_X, F^m_X, F^l_X, F^h_Y, F^m_Y, F^l_Y$ 计算，也就是两个点云在高、中、低三个层次上的特征。

### 重叠度与显著性损失



## 投票机制

### 为什么要投票

![不同级别的特征](../../assets/images/ngenet/vote.png)

前面讲 Parallel Decoder 时提到，除了最后输出的高层次特征 $F^h_X$，网络还保留并输出了低、中两个层次的特征 $F^l_X$ 和 $F^m_X$。

这三组特征各自都能在源点云和目标点云之间确定一组点对匹配关系，**也就是说每个特征点都有三种候选方案**，因此需要通过投票来决定采用哪一种。

### 如何投票

![投票算法](../../assets/images/ngenet/voting_algorithm.png)
