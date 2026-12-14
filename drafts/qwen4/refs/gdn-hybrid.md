# GDN 混合主干：3 条线性 + 1 条全局（参考笔记）

对应 [P §2.1.1]（论文 152–259 行）、[T] `Qwen4ExpTextGatedDeltaNet`（536–722 行）。缩写见 [`sources.md`](sources.md)。

> 站内：delta rule 的递推、擦除与写入的分工、chunkwise 并行形式在 [Kimi K3 第 1 篇](/2026/09/05/kimi-k3-01-kda-recurrence/)、[第 2 篇](/2026/09/05/kimi-k3-02-kda-chunkwise/) 已经推过。本篇只记 Qwen 的参数化差别和层排布的证据。

## 0. 一句话

全注意力给每个历史 token 直接的内容寻址，但代价是 $O(n^2)$ 计算与线性增长的 KV cache；滑窗把感受野截断，窗外信息只能靠深度间接传播。Qwen 的取舍是**逐层混合**：3 层 Gated DeltaNet（把前缀压进固定大小的状态，线性代价）+ 1 层全局注意力（保留精确检索），48 / 40 层里全局层占 1/4。

## 1. 递推与参数化

状态 $S_t\in\mathbb{R}^{d_k\times d_v}$（**是原始 GDN 表述的转置**，论文明说按实现惯例）：

$$\tilde{S}_{t-1} = \alpha_t S_{t-1},\quad e_t = v_t - \tilde{S}^\top_{t-1}k_t,\quad S_t = \tilde{S}_{t-1} + \beta_t k_t e^\top_t,\quad y_t = S^\top_t q_t \tag{1–4}$$

等价形式：

$$S_t = \alpha_t\left(I - \beta_t k_t k^\top_t\right)S_{t-1} + \beta_t k_t v^\top_t \tag{5}$$

两个门分工不同：$\alpha_t$ 整体控制已有状态的寿命，delta 项先估计「$k_t$ 当前已经关联到什么值」再只写残差误差，于是重复或相似的 key 更新已有关联而不是不断累加外积。

特征投影后接一个短因果卷积：

$$q_t = \mathrm{L2Norm}(\mathrm{SiLU}(\mathrm{ShortConv}(W_q x_t))),\quad k_t = \dots,\quad v_t = \mathrm{SiLU}(\mathrm{ShortConv}(W_v x_t)) \tag{6–8}$$

$$\beta_t = \sigma(W_\beta x_t),\qquad \alpha_t = \exp[-\exp(A)\,\mathrm{softplus}(W_\alpha x_t + b_\alpha)] \tag{9–10}$$

$$o_t = W_o\left[\sigma(W_z x_t)\odot\mathrm{RMSNorm}(y_t)\right] \tag{11}$$

Qwen 相对原版 GDN 改的两处：
- **输出门用 sigmoid 而不是 SiLU**（式 11），「across our experiments 一致有改善」。config 里就是 `output_gate_type: "sigmoid"`。
- **zero-centered RMSNorm**（跟 Qwen3-Next），约束 RMSNorm 权重的增长；**全模型的 RMSNorm 都用这个形式**。

卷积核大小论文没给，config 里 `linear_conv_kernel_dim: 4`。头数见 [`arch-overview.md`](arch-overview.md)：V 48（Flash-Next）/ 32（Qwen4）头，QK 16 头，head dim 都是 128 —— 即 **value 头数是 key 头数的 3 倍 / 2 倍**，key 在头之间共享。

## 2. 层排布的三条证据

1. **比例**：1/4 是全局层。论文的说法是「这个调度在效率与质量之间取得了有利平衡，而且周期性的全注意力对长上下文特别重要」，没有给更细的消融。
2. **位置编码**：全注意力层**保留 RoPE**。RoPE 与 NoPE 在预训练期差别很小，但 **NoPE 变体 post-training 之后出现明显更高的「停不下来」比例**。这是论文列的「只看预训练会做错决定」的案例之一。
3. **架构消融（[P Tab. 1]）**：28 层 25B-A3B MoE（Qwen3.5 架构），先 400B token / 4K 上下文，再 80B token / 32K；SWA 的窗口 128；两个混合变体都是 1/4 全注意力。

| 架构 | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| 全注意力 | 62.65 | 37.59 | 21.76 | 49.40 | 75.13 | 63.78 | 47.74 | 51.01 | 39.73 | 49.87 |
| SWA 混合 | **66.30** | 40.67 | 22.45 | 45.48 | 74.22 | 65.88 | 51.33 | **52.12** | 41.93 | 51.15 |
| GDN 混合 | 66.26 | **42.82** | **23.45** | **53.98** | **77.07** | **68.72** | **54.83** | 49.71 | **47.48** | **53.81** |

GDN 混合在 9 项里赢全注意力 8 项、赢 SWA 混合 7 项，拿下 7 项最好和总平均最好；SWA 混合在 MMLU 上略高、在 EvalPlus 上更强。论文自己提醒：这组实验**不能把每项改善归因到具体组件**。

## 3. kernel

GDN 的 kernel 用 **FlashQLA**（TileLang 写的融合线性注意力库）。[P] 只说「2–3×」，仓库和论文 [FQ] 给的是准确口径：相对 **FLA 的 Triton kernel**，单张 Hopper / Blackwell 上**前向 1.7–3.1×、反向最高 4.4×**；8 卡、上下文到 1M 时，Dual CP 相对 FLA KCP **前向最高 4.8×、前反向合计 4.4×**。机制是三件事：按 GDN 门的指数衰减性质自动开卡内上下文并行、卡间/卡内两级 CP 共享 summary 计算、把前反向的代数形式改写以省 Tensor Core 与 SFU。自 v0.1.2 起它也是 `flash-linear-attention` 里 GDN 的后端。

**它是怎么测的**（[FQ] 仓库里的 `benchmark/benchmark_results_H200.txt`、`benchmark_cp_results_H200x8.txt`，已存进 `code/`）：H200，torch 2.8.0+cu128、fla 0.5.1、tilelang 0.1.12，warmup 10 / 重复 100 次 / CUDA graph，头维 $d=128$；表里的头数是**张量并行后每张卡的**头数，所以要按 TP 度数换算。离本连载最近的一行是 `Qwen3.8 Max / Qwen3.5 397B TP4`（每卡 4 个 QK 头、16 个 V 头）：

| 形状 | FlashQLA | FLA | 倍数 |
|---|---|---|---|
| 单条 32768 | 0.530 ms | 1.360 ms | 2.57× |
| 单条 8192 | 0.176 ms | 0.345 ms | 1.96× |
| 单条 4096 | 0.125 ms | 0.180 ms | 1.43× |
| 8192 × 4 条 | 0.339 ms | 1.025 ms | 3.03× |
| 4096 × 8 条 | 0.281 ms | 1.034 ms | 3.69× |

**读法**：序列越长、条数越多，省得越多；4K 以下只剩 1.4× 左右。反向抽样的几行在 2.0–2.7×（README 说最高 4.4×，那是别的形状）。8 卡 1M 上下文的那张表里，`h16/64 GQA` 一行前向从 FLA KCP 的 26.175 ms 降到 8.610 ms，3.04×。引用时要带形状，不要只说「快 3 倍」。

## 4. 代价账（补）

- **状态是每序列固定的**：每层 $n_v\times128\times128$ 个数，fp32 存（`mamba_ssm_dtype`）→ Flash-Next 113 MB / 序列、Qwen4 63 MB / 序列。并发高时这笔钱比 KV 贵，见 [`arch-overview.md`](arch-overview.md) §3。
- **decode 每步的访存**：GDN 层要把整块状态读一遍改一遍（3.1 MB / 层 / 序列，Flash-Next），36 层就是 113 MB；而 QSA 层每步只读 2048 个被选 token 的 KV（12 层 × 2 头 × 256 维 × 2 × 2 B × 2048 ≈ 50 MB）。**在 1M 上下文、batch 1 的 decode 里，线性层的状态访存和稀疏注意力的 KV 访存是同一量级**，这个对比值得单独画一张图。
- 卷积状态：GDN 短卷积 kernel 4，再加 PLE 的两种状态，见 [`ngram-ple.md`](ngram-ple.md) §3。

## 5. 存疑

- 1/4 这个比例没有消融（只有「混合 vs 全注意力 vs SWA 混合」的三选一）。Tab. 1 的两个混合变体都是 1/4。
- `linear_num_value_heads` 比 `linear_num_key_heads` 多出来的倍数（3× / 2×）论文没解释。
- FlashQLA 的加速比在 [FQ] 里有口径（基线 FLA Triton / FLA KCP、单卡 Hopper 或 Blackwell、8 卡 1M），但具体形状与 batch 要看论文正文的表，本仓库只存了 README 与摘要。
