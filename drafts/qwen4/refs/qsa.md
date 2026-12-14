# QSA：把 indexer 的 $O(n^2)$ 降成 $O(n^2/r)$（参考笔记）

对应 [P §2.1.2]（论文 259–577 行）、[T] `Qwen4ExpTextQSAIndexer`（913–980 行）、`prepare_compression_groups` / `select_compression_indices`（735–868 行）。缩写见 [`sources.md`](sources.md)。

## 0. 一句话

DSA 用一个轻量 indexer 给**每个 token** 打分，选 top-k 做稀疏注意力；但 indexer 自己还是 $O(n^2)$，上下文越长它越成为瓶颈。QSA 把 key 序列按 $r=4$ 个 token 一组平均池化成**微块**，在微块上打分，于是 indexer 的复杂度降到 $O(n^2/r)$，选块之后再展开回 token 做稀疏注意力。

> 站内：lightning indexer 与 DSA 的打分公式在 [DeepSeek-V4 第 2 篇](/2026/09/05/deepseek-v4-02-lightning-indexer/)，这里只讲 QSA 相对它改了什么。

## 1. 公式

indexer 是 MQA：$H$ 个 query 头、1 个共享 key 头。

$$\hat{q}^h_i = \mathrm{RMSNorm}(W^h_Q x_i),\qquad k_i = W_K x_i \tag{12}$$

key 按 $r$ 个一组不重叠地平均池化，块 $b$ 的起始位置 $p_b = b\cdot r$：

$$\hat{k}_b = \mathrm{RMSNorm}(\mathrm{AvgPool}(k_{p_b:p_b+r-1})),\qquad 0\le b < \lfloor n/r\rfloor \tag{13}$$

partial RoPE 只加在每个 indexer 头 128 维里的 **64 维**（和核心注意力的 rotary 维一致）。**压缩在加位置编码之前**：先把一块内容汇总，再给这一块一个块级位置。

$$q^h_i = \mathrm{PRoPE}(\hat{q}^h_i, i),\qquad \bar{k}_b = \mathrm{PRoPE}(\hat{k}_b, p_b) \tag{14}$$

论文点明了这个顺序的理由：避免把 rotary 相位不同的 token 表示平均到一起。

块级分数用 ReLU 后按头求和，块因果（只给已经完整观察到的块打分）：

$$I_{ib} = \begin{cases}\sum_{h=1}^{H}\mathrm{ReLU}(\langle q^h_i,\bar{k}_b\rangle), & p_b + r - 1 \le i\\ -\infty,&\text{otherwise}\end{cases} \tag{15}$$

给定 token 预算 $K$，块预算 $K_B = \lceil K/r\rceil$：

$$B_i = \mathrm{TopK}_{K_B}(\{I_{ib}\}_b) \tag{16}$$

选中的块展开回 token 下标、截到预算 $K$，再并上**最后一个不完整块里的 token（永远包含）**，构成核心注意力的可见集合：

$$S_i = \mathrm{Expand}(B_i)\cup\left\{r\left\lfloor\tfrac{i+1}{r}\right\rfloor,\dots,i\right\} \tag{19}$$

实现取值：4 个 query 头 + 1 个共享 key 头、$K=2048$、$r=4$，即每个 query 最多选 **512 个完整块** + 尾块。两档 config 完全一样（`indexer_n_heads 4`、`indexer_kv_heads 1`、`indexer_head_dim 128`、`indexer_budget 2048`、`indexer_compress_ratio 4`）。

## 2. 怎么训出来的（[P §2.1.2 Training Details]）

QSA 不是从头训的，是在 **CPT（continued pretraining）阶段、序列长度 256K** 时换上去的：主干里所有全注意力层（**含 MTP 模块那一层**）都换成 QSA。两阶段：

**Stage 1 稠密蒸馏**：把主干的全序列注意力分布蒸进 indexer。教师分布是所有教师头的 softmax 注意力求和后做 $L_1$ 归一；为了和块级分数对齐用 **max pooling**（不是 avg，避免显著的 token 信号被稀释）：

$$\bar{a}_{ib} = \mathrm{MaxPool}(a_{i,p_b:p_b+r-1}),\quad \hat{a}_i = \frac{\bar{a}_i}{\lVert\bar{a}_i\rVert_1} \tag{17}$$

$$\mathcal{L}_{\rm KL} = \frac{1}{N}\sum_i D_{\rm KL}\big(\hat{a}_{i,:}\,\|\,\mathrm{Softmax}(I_{i,:})\big) \tag{18}$$

只训 indexer，**1,000 步**，学习率 $1\times10^{-3}$，每步 8 条 256K 序列（约 2B token）。KL 只算完整的 key 块。

**Stage 2 稀疏训练**：按式 (16) 选块、式 (19) 展开，主干与 indexer **联合训练 8,000 步**，学习率 $2.5\times10^{-5}$，每步 96 条 256K 序列（约 200B token）。这一阶段 KL 只在 $B_i$ 里的块上算，教师概率先在 $B_i$ 内重新归一化（式 20）。

效果：Fig. 4 的两条 loss 曲线几乎重合，整体差在 $10^{-4}$ 量级。

工程：融合 kernel 一次算出稀疏注意力输出和 KL loss，不落中间结果，显存省很多；多步 MTP **复用 top-k 下标**（跟 GLM 的做法），省草稿模型的开销。

## 3. 消融与效果

**通用能力不掉（[P Tab. 2]，Flash-Next 自己的全注意力版 vs QSA 版）**

| 方法 | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Full Attn | 72.9 | 51.7 | 69.8 | 91.0 | 90.4 | 81.8 | 70.8 | 78.4 | 75.9 |
| w/ QSA | 73.7 | 52.1 | 71.6 | 92.2 | 91.6 | 81.1 | 72.3 | 79.8 | **76.8** |

八项里七项持平或更好。**稀疏注意力在短上下文上不掉分**这件事要和 V4 连载里的结论对照着写。

**长上下文检索反而更好（[P Tab. 3]，RULER 分段平均 + 8-needle MRCR）**

| 方法 | ≤128K | 128–256K | 256–512K | 512K–1M | MRCR 128K | 256K | 512K | 1M | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Full Attn | 99.84 | 99.81 | 97.65 | 90.08 | 97.14 | 94.20 | 30.66 | 20.71 | 78.76 |
| w/ QSA | 99.89 | 99.62 | 98.95 | **93.00** | 95.98 | 93.00 | **40.53** | **26.44** | **80.93** |

512K 以上 RULER 90.08→93.00，MRCR 512K 30.66→40.53、1M 20.71→26.44。短的地方略输，长的地方明显赢。

**MTP 接受长度不变（[P Tab. 4]，四步投机解码的平均接受长度）**：Full Attn 3.44 / 4.19 / 4.29 / 4.24 / 4.12（avg 4.06），w/ QSA 3.47 / 4.20 / 4.30 / 4.26 / 4.13（avg 4.07）。即「MTP 也换成 QSA + 跨步复用下标」不伤接受率。

**压缩比与头数（[P Fig. 5]，35B-A3B 规模、RULER 到 1M）**
- 对照 baseline 是 training-aware IndexShare（在混合模型里让相邻全注意力层共享 top-K 下标）。**QSA 在相对 indexer 延迟 0.25 时追平全注意力，IndexShare 在 0.5 时仍低于基线**。论文的解释：混合架构里层间相似度低，跨层共享下标受限，层内压缩更合适。
- query 头数：稠密蒸馏后直接上稀疏会明显掉分，联合训练一小段就能恢复到全注意力水平；少量 query 头就够，最终取 **4 个**。

**kernel 级延迟（[P Fig. 6]）**：chunked prefill 用 16K 块、batch 1；decode 用 batch 4、`next_n = 4`（三个 MTP 步）；稠密基线是 FlashInfer 的 paged GQA。1M 上下文时，indexer 本身 prefill 3.8×、decode 4.4×；**算上 indexer 与稀疏核心注意力，整个注意力模块 prefill 7.6×、decode 4.9×**。64K 起就有收益。

## 4. 代码里的细节（[T]）

- indexer 的 q、k 共用一个投影 `index_qk_proj`，输出维 $(4+1)\times128$，再 split。q 过 `q_layernorm` 后加 RoPE，k 先 reshape 不加。
- **压缩时把 cos / sin 一起池化**：`states = cat([k, cos, sin])` 送进 `prepare_compression_groups`，分组后取**每组第一个位置**的 cos/sin 给压缩 key 加 RoPE（`cos_groups[:, :, 0]`）。注释写的是「Retain group-start M-RoPE across decoding steps」，对应式 (14) 里 $\bar{k}_b$ 用块起始位置 $p_b$。多模态下 MRoPE 的位置不是等差的，所以必须把 cos/sin 跟着缓存。
- 打分：`einsum("bqhd,bkd->bqhk")` 后 `relu().sum(dim=-2) / sqrt(head_dim)`。**式 (15) 没写这个 $1/\sqrt{d}$**，代码里有（对 top-k 的排序没影响，但和 KL 里的 softmax 有关）。
- cache 里压缩状态单独一份：`cache.update_compressed_states(...)`、`cache.get_compression_tail(layer_idx)`，尾部不完整块的原始 key 要留着，补满 4 个后再平均。
- config 的 `indexer_head_dim` 缺省值在 [T] 里写的是 256，两档 checkpoint 都是 128，以 config 为准。
- `layer_types` 里的 `full_attention` 会被改写成 `indexed_attention`（见 [`arch-overview.md`](arch-overview.md) §1.1），MTP 层同理。
- vLLM 的 recipe 里有 `--qsa-indexer-dtype fp8_e4m3`（[HB]）：indexer 自己可以跑 FP8，这一条论文没提。

## 5. 存疑

- $K=2048$、$r=4$ 的组合是「512 块」，但 [HB] 说 "up to 2,048 selected tokens and at most three more"：尾块最多补 3 个。这与式 (19) 一致，不过论文正文说的是「truncated to the budget $K$」，截断发生在展开之后还是之前，代码里是展开后截断（`select_compression_indices`），要写进文章前再读一遍那个函数。
- Fig. 5(a) 里的「Keep 3/4/5」是 IndexShare 保留的 indexer 层数，不是 QSA 的参数。
- QSA 在视觉 token 上的行为（图像 token 在微块里被平均）论文没讨论。
