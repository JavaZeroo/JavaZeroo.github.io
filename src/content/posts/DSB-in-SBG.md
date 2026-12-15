---
title: "DSB in SBG"
pubDate: 2023-06-25 14:43:41
description: "Diffusion Schrödinger Bridge 论文理解：用熵正则最优传输在有限时间内从数据分布采样。"
categories: []
tags: []
---
# 《Diffusion Schrödinger Bridge with Applications to Score-Based Generative Modeling》论文理解

> Abstract 翻译
>
> 逐步加入高斯噪声，可以把复杂的数据分布变成近似高斯的分布；把这个过程反过来，就得到一个生成模型。当正向加噪过程由随机微分方程（SDE）给出时，Song 等人（2021）展示了如何用分数匹配（score matching）估计对应反向时间 SDE 的漂移项，这个漂移项随时间变化（时间非齐次）。这种方法的局限在于：正向 SDE 必须运行足够长的时间，最终分布才能近似高斯，同时还要控制相应的时间离散化误差。相比之下，求解薛定谔桥（Schrödinger Bridge，SB）问题，也就是路径空间上带熵正则的最优传输问题，得到的扩散过程能在有限时间内从数据分布中生成样本。我们提出了扩散薛定谔桥（Diffusion SB，DSB）。它是迭代比例拟合（IPF）算法的一种新近似，用来求解 SB 问题。我们给出了理论分析和生成建模实验。DSB 的第一次迭代就是 Song 等人（2021）提出的方法。后续迭代会不断缩小两组分布之间的差异：正向 SDE 终止时刻的边缘分布与高斯先验之间，以及反向 SDE 终止时刻的边缘分布与数据分布之间。因此 DSB 可以灵活地使用更短的时间区间。除了生成建模，DSB 还是一个计算最优传输的工具，可以看作流行的 Sinkhorn 算法在连续状态空间上的对应版本。
