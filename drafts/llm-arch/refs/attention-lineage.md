# 注意力的谱系：MHA → MQA → GQA → MLA

> reference 笔记，不是博客正文。写作时按 §2 的推导顺序取材，数字一律带 §4 的条件。
> 姊妹篇：`drafts/llm-perf/refs/flash-attention.md`（注意力 kernel 的 IO 与 online softmax）、`activation-recompute.md`。

## 0. 一句话：这篇要解决什么问题

**训练时注意力是算力问题，decode 时注意力是带宽问题。** 从 Vaswani 到 MLA 的整条谱系，做的都是同一件事：在**不动 query 头数**（模型质量的旋钮）的前提下，把「每生成一个 token 要从 HBM 重新读一遍的 K/V 张量」变小——MQA 砍 KV 的**头数**到 1，GQA 砍到 $n_g$ 组，MLA 砍每条目的**维度**并让 $n_h$ 个 query 头共享同一条 latent。这条线的技术核心是 Shazeer 1911.02150 §2.4.1 的那个比值 $\Theta(n/d + 1/b)$：它说明 decode 每步的访存量与算力之比接近 1，而硬件的算力/带宽比是两个数量级，所以 decode 被带宽卡死；后面所有工作都是在压这个比值。MLA 多出来的一层麻烦是：**低秩压缩本身并不减少 decode 的计算**，必须靠矩阵吸收把它变成 MQA 形态才有用，而 RoPE 会挡住吸收，于是有了解耦 RoPE。

## 1. 一手资料清单（URL + 版本 + 读了哪些部分）

| 资料 | 版本 / commit | 本地路径 | 读了哪些部分 |
|---|---|---|---|
| Vaswani et al., *Attention Is All You Need* | arXiv:1706.03762v7（NIPS 2017） | `scratchpad/attn/vaswani.pdf/.txt` | §3.2.1 缩放点积、§3.2.2 多头定义与 $h=8,d_k=d_v=d_{\rm model}/h=64$ |
| Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* | arXiv:1911.02150v1（2019-11-06） | `scratchpad/attn/shazeer.pdf/.txt` | 全文（9 页）。重点 §2.2 记号、§2.3 批量 MHA、§2.3.1 性能分析、§2.4 增量 MHA、§2.4.1、§3 MQA 代码、§3.1 增量 MQA 性能分析、§4.1 实验设置、Table 1/2/3 |
| Ainslie et al., *GQA* | arXiv:2305.13245v3（2023-12-23） | `scratchpad/attn/gqa.pdf/.txt` | 全文（7 页）。§2.1 uptraining、§2.2 GQA 与分片、§3.1 设置、§3.2 主结果、§3.3 三组消融、Table 1、Fig. 3/4/5/6、附录 A 训练稳定性 |
| DeepSeek-AI, *DeepSeek-V2* | arXiv:2405.04434v5（2024-06-19） | `scratchpad/attn/dsv2.pdf/.txt` | §2.1 全节（公式 1–19）、§2.1.4 与 Table 1、§3.1.2 超参、§3.1.3 基础设施、§5.1 训练/推理效率、附录 B（V2-Lite）、附录 C 全公式（37–47）、附录 D.1/D.2 与 Table 8/9、Fig. 1(b) |
| DeepSeek-AI, *DeepSeek-V3.2-Exp* | 2025-09-29 技术报告（github.com/deepseek-ai/DeepSeek-V3.2-Exp） | `scratchpad/attn/dsv32.pdf/.txt` | §1 架构（DSA 建在「MLA 的 MQA 模式」上）、脚注 1、附录 A 与 Fig. 4（MHA 模式 vs MQA 模式示意） |
| Meng et al., *TransMLA: MLA Is All You Need* | arXiv:2502.07864v5（2025-06-12） | `scratchpad/attn/transmla.pdf/.txt` | §3.2/3.3 记号与 Absorb 公式 (7)–(10)、§4 两条动机、§4.1 合并 KV 头、§4.2 RoRoPE/FreqFold、§4.3 Balance、§5.1 Table 1、§5.4 与 Fig. 5、附录 A 全部（Prop. 1 与证明 A.2.1–A.2.3、A.3）、附录 F Table 4 |
| Brandon et al., *Cross-Layer Attention* | arXiv:2405.12981v1（2024-05-21） | `scratchpad/attn/cla.pdf/.txt` | §1、§2.2 sharing factor、§2.3 系统影响（六条）、§3.2 1B Pareto、§3.3 3B 与 Table 5 |
| Touvron et al., *Llama 2* | arXiv:2307.09288v2 | `scratchpad/attn/llama2.pdf/.txt` | §2.2 与 Table 1（34B/70B 用 GQA）、附录 A.2.1「Grouped-Query Attention」全段、Table 18、Fig. 24 |
| Dubey et al., *The Llama 3 Herd of Models* | 本地 txt | `scratchpad/llama3.txt` | Table 3（8B/70B/405B 的层数、维度、Attention Heads、Key/Value Heads） |
| DeepSeek LLM (67B) | arXiv:2401.02954v1 | `scratchpad/2401.02954.txt` | §2.2 与 Table 2（67B：95 层、$d$=8192、64 头、8 KV 头） |
| DeepSeek-V3 官方推理实现 `model.py` | `scratchpad/attn/modeling_deepseek_v3.py`（与 `scratchpad/papers/dsv3code/model.py` 逐字节相同） | 同左 | `ModelArgs`（第 55–86 行）、`class MLA`（396–498 行）全部，含 `attn_impl in {"naive","absorb"}` 两条分支 |
| DeepSeek-V2 官方 HF 权重仓库 | `scratchpad/DeepSeek-V2/`（safetensors 是 LFS 指针，未下载权重） | `config.json`、`modeling_deepseek.py` | `config.json` 全部；`DeepseekV2Attention.__init__`（682–746 行）与 `forward`（800–880 行） |
| HuggingFace transformers | commit `f62dc9bf2c90353b442a56e74391fbb8c689b55e`（2026-09-04） | `scratchpad/hf/` | `models/llama/modeling_llama.py` `repeat_kv`（179–188）、`eager_attention_forward`（191–204）、`LlamaAttention.__init__`（217–241）；`models/llama/convert_llama_weights_to_hf.py` `NUM_SHARDS`（77–92）与 196–216 行 |
| Megatron-LM | commit `b1fe7599e18a213292600177ad7ff290a1127160`（2026-09-05） | `scratchpad/Megatron-LM/` | `megatron/core/transformer/attention.py` 325–395 行（`num_query_groups_per_partition` 的两个分支）、524–534 行（`_allocate_memory`） |
| FlashMLA | commit `15f13e5030374295491c5ce31b02d7e63a7772c6`（2026-07-28） | `scratchpad/FlashMLA/` | `README.md`（support matrix 与 MLA Mode 注 [2]、性能段、FP8 布局）、`flash_mla/flash_mla_interface.py` 53–140 行、`tests/test_flash_mla_dense_decoding.py` `TestParam` 与 `scaled_dot_product_attention` |
| flash-attention | commit `ce088ab9ce0fc0434dcd8afa0a791da9fcc3a820`（2026-08-27） | `scratchpad/flash-attention/README.md` | 第 254–262、318–324 行（原生 MQA/GQA，分组约定） |
| NVIDIA A100 datasheet | `scratchpad/a100.pdf/.txt` | 同左 | BFLOAT16 312 TFLOPS、Bandwidth 1,555 / 2,039 GB/s |
| FlashAttention-3 论文（借硬件常数） | `scratchpad/papers/fa3.txt` | 同左 | §2.2 Table 1（H100 SXM5 GMEM 80 GiB @ 3.35 TB/s）、§3.1（fp16 矩阵乘 989 TFLOPs） |

没有读到的一手资料：Pope et al. 2022 *Efficiently Scaling Transformer Inference*（GQA §2.2 和 Llama-2 §A.2.1 都引它讲「MQA 在 TP 下要复制 KV 头 / 按 batch 分片」），PaLM（Chowdhery et al. 2022，最早规模化用 MQA），DeepSeek-V3 论文（本地没有），MHA2MLA（TransMLA 的对比对象）。这些只在别人转述的口径下引用，见 §8。

---

## 2. 核心机制与推导

### 2.1 记号：两套记号必须先对齐

Shazeer 和 DeepSeek 用的是两套记号，混着读会出错。全文统一如下表，引用原文时括注原记号。

| 含义 | 本文 | Shazeer 1911.02150 §2.2/2.3 | DeepSeek-V2 §2.1.1 | 代码里的名字 |
|---|---|---|---|---|
| 隐藏维（模型宽度） | $d$ | $d$ | $d$ | `hidden_size` / `dim` |
| query 头数 | $n_h$ | $h$ | $n_h$ | `num_attention_heads` |
| KV 头数 / 组数 | $n_g$ | —（MHA 时 $=h$，MQA 时 $=1$） | $n_g$ | `num_key_value_heads` / `num_query_groups` |
| 每头 key 维 | $d_k$ | $k$ | $d_h$ | `qk_nope_head_dim`（MLA） |
| 每头 value 维 | $d_v$ | $v$ | $d_h$ | `v_head_dim` |
| 已缓存的前文长度 | $t$ | $m$ | $t$ | `cache_seqlens` |
| 一次生成的总长度 | $n$ | $n$ | — | — |
| batch | $b$ | $b$ | — | `batch_size` |
| KV latent 维 | $d_c$ | — | $d_c$ | `kv_lora_rank` |
| query latent 维 | $d_c'$ | — | $d_c'$ | `q_lora_rank` |
| 解耦 RoPE 的每头维 | $d_h^R$ | — | $d_h^R$ | `qk_rope_head_dim` |
| 层数 | $L$ | — | $l$ | `num_hidden_layers` |

Shazeer 的简化假设（§2.3.1，后面每一节都沿用）：$m = n$（自注意力）、$k = v = d/h$（即 $n_h d_k = d$）、$n \le d$。

### 2.2 MHA：原始定义，以及 decode 时它退化成什么

Vaswani §3.2.2（arXiv:1706.03762v7）：

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\quad
\mathrm{head}_i = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i),
$$

$W^Q_i, W^K_i \in \mathbb{R}^{d_{\rm model}\times d_k}$，$W^V_i \in \mathbb{R}^{d_{\rm model}\times d_v}$，$W^O \in \mathbb{R}^{hd_v \times d_{\rm model}}$。原文取 $h=8$，$d_k=d_v=d_{\rm model}/h=64$，并明说「由于每个头的维度降低了，总计算量与全维单头注意力相当」——**这句话是整条谱系的起点：头数是免费的**（在训练/prefill 的口径下），所以后来没人愿意动它。

DeepSeek-V2 §2.1.1 用逐 token 的写法重述了同一件事（公式 1–8），并直接给出 decode 的代价：

$$
\mathbf o_{t,i} = \sum_{j=1}^{t}\mathrm{Softmax}_j\!\Big(\frac{\mathbf q_{t,i}^\top \mathbf k_{j,i}}{\sqrt{d_h}}\Big)\mathbf v_{j,i},
\qquad
\mathbf u_t = W^O[\mathbf o_{t,1};\dots;\mathbf o_{t,n_h}].
$$

> 原文（§2.1.1 末）：「During inference, all keys and values need to be cached to accelerate inference, so MHA needs to cache $2n_h d_h l$ elements for each token.」

### 2.3 Shazeer 的性能分析：三个比值（1911.02150 §2.3.1、§2.4.1、§3.1）

这是全篇最该原样搬过来的东西。Shazeer 用 einsum 记号写了三段代码，然后对每段数「算术运算量」和「访存量」，两者相除。**比值的单位是「访问的张量元素数 ÷ 算术运算数」**，所以它是一个无量纲的量，直接对着硬件的「算力÷带宽」比来读。

#### 2.3.1 批量 MHA（训练 / prefill）：比值 $O(1/k + 1/(bn))$

代码（§2.3，`MultiheadAttentionBatched`）：

```
Q      = tf.einsum("bnd,hdk->bhnk", X, P_q)
K      = tf.einsum("bmd,hdk->bhmk", M, P_k)
V      = tf.einsum("bmd,hdv->bhmv", M, P_v)
logits = tf.einsum("bhnk,bhmk->bhnm", Q, K)
weights= tf.softmax(logits + mask)
O      = tf.einsum("bhnm,bhmv->bhnv", weights, V)
Y      = tf.einsum("bhnv,hdv->bnd", O, P_o)
```

- **算术运算量 $\Theta(bnd^2)$。**（补：逐项数。$Q$ 是 $b\cdot n\cdot d\cdot h k = bnd\cdot(hk)=bnd^2$，$K,V,Y$ 同阶；$\text{logits}$ 是 $b\cdot h\cdot n\cdot m\cdot k = bn^2\cdot(hk)/h\cdot h=bn^2d$，$O$ 同。由 $n\le d$ 得 $bn^2d\le bnd^2$，所以总和 $\Theta(bnd^2)$。）
- **访存量 $O(bnd + bhn^2 + d^2)$。** 原文：第一项来自 $X,M,Q,K,V,O,Y$（每个都是 $bnd$ 量级），第二项来自 logits 和 weights（形状 $b\times h\times n\times m$），第三项来自 $P_q,P_k,P_v,P_o$（每个 $hdk=d^2$）。
- **比值**（补出中间步）：
  $$
  \frac{bnd + bhn^2 + d^2}{bnd^2}
  = \underbrace{\frac{1}{d}}_{\le 1/k} + \underbrace{\frac{hn}{d^2}}_{=\,n/(dk)\ \le\ 1/k} + \frac{1}{bn}
  = O\!\Big(\frac{1}{k} + \frac{1}{bn}\Big).
  $$
  （用了 $k=d/h$ 和 $n\le d$。）

> 原文对这个结果的评价：「This low ratio is necessary for good performance on modern GPU/TPU hardware, **where the computational capacity can be two orders of magnitude higher than the memory bandwidth**.」——这句话是整篇论文的物理前提，值得原样引用。

#### 2.3.2 增量 MHA（decode）：比值 $\Theta(n/d + 1/b)$

代码（§2.4，`MultiheadSelfAttentionIncremental`），关键是入参多了 `prev_K: [b,h,m,k]`、`prev_V: [b,h,m,v]`，每步 `tf.concat` 一列进去。

跨 $n$ 次调用（即生成 $n$ 个 token）：

- **算术运算量仍是 $\Theta(bnd^2)$**（每步 $\Theta(bd^2)$，$n$ 步）。
- **访存量 $\Theta(bn^2d + nd^2)$。** 原文：第一项来自 $K$ 和 $V$，第二项来自 $P_q,P_k,P_v,P_o$。
  （补：第 $t$ 步要把 `prev_K`、`prev_V` 整个读一遍，各 $b\cdot h\cdot t\cdot k = btd$ 个元素，两者合计 $2btd$；对 $t=1..n$ 求和得 $bd\cdot n(n+1)\approx bn^2d$。第二项是每步都要重读 $4d^2$ 的权重，$n$ 步就是 $4nd^2$。）
- **比值**：
  $$
  \frac{bn^2d + nd^2}{bnd^2} = \frac{n}{d} + \frac{1}{b}.
  $$

> 原文：「When $n\approx d$ or $b\approx 1$, the ratio is close to 1, causing memory bandwidth to be a major performance bottleneck... In order to make incremental generation efficient, we must reduce **both** of these terms to be $\ll 1$. The $1/b$ term is the easier one — we can just use a larger batch size, memory size permitting. Reducing the $n/d$ term is harder.」

**这就是「为什么这个比值决定 decode 速度」。** 训练/prefill 的比值是 $O(1/k+1/(bn))$（$k=128$、$bn$ 很大 ⇒ $\approx 10^{-2}$），decode 的比值是 $n/d + 1/b$（$\approx 1$）。两者差两个数量级，恰好把 §2.3.1 里「算力比带宽高两个数量级」的余量吃干净。

**Shazeer 列出的三条备选路线**（§2.4.1 末）以及他为什么都不选：限制序列长度 $n$；减少被注意到的位置数（局部注意力 / 压缩记忆，引 Liu 2018、Zhang 2018、Povey 2018）；**他自己的正交路线：去掉 $K,V$ 的「头」维度，但保留 query 的头维度**。（历史注记：第二条路线正是七年后 NSA / DSA 那一支。）

#### 2.3.3 增量 MQA：比值 $\Theta(1/d + n/(dh) + 1/b)$

代码（§3，`MultiqueryAttentionBatched` / `MultiquerySelfAttentionIncremental`）与 MHA 逐字相同，只是**把 einsum 方程里代表 $K,V,P_k,P_v$「头」维的字母 `h` 删掉**：

```
Q      = tf.einsum("bnd,hdk->bhnk", X, P_q)     # P_q: [h,d,k]  不变
K      = tf.einsum("bmd,dk->bmk",  M, P_k)      # P_k: [d,k]    少了 h
V      = tf.einsum("bmd,dv->bmv",  M, P_v)      # P_v: [d,v]    少了 h
logits = tf.einsum("bhnk,bmk->bhnm", Q, K)      # 一份 K 对 h 个 query 头
O      = tf.einsum("bhnm,bmv->bhnv", weights, V)
Y      = tf.einsum("bhnv,hdv->bnd", O, P_o)     # P_o 不变
```

- **算术运算量仍是 $\Theta(bnd^2)$**（原文明确重申「again」；补：`logits` 的 $b h n m k = bn^2d$ 一项没变，因为每个 query 头照样要和这一份 key 做全部内积。**MQA 不省注意力核心的 FLOPs**，只省 $P_k,P_v$ 的投影 FLOPs，从 $2bnd^2$ 降到 $2bndk$）。
- **访存量 $\Theta(bnd + bn^2k + nd^2)$**：第一项来自 $x,q,o,y$，第二项来自 $K,V$（现在只有 $b\times m\times k$），第三项来自权重。
- **比值**：
  $$
  \frac{bnd + bn^2k + nd^2}{bnd^2} = \frac1d + \frac{nk}{d^2} + \frac1b = \frac1d + \frac{n}{dh} + \frac1b .
  $$

> 原文：「We have reduced the offensive $n/d$ by a factor of $h$.」

#### 2.3.4 GQA 的对应比值（补，GQA 论文没写）

把 $K,V$ 的头维从 1 换成 $n_g$，上式第二项乘 $n_g$：

$$
\boxed{\ \text{ratio}_{\rm GQA} = \frac1d + \frac{n\,n_g}{d\,h} + \frac1b\ }
$$

$n_g=1$ 退化成 MQA，$n_g=h$ 时 $\frac{n h}{dh}=\frac nd$ 退化成 MHA（第一项 $1/d$ 被 $n/d$ 吸收）。**这就是「GQA 是 MHA 与 MQA 的插值」的精确含义：它在这个比值的中间那一项上做线性插值。**

#### 2.3.5 预测了多少倍，实测了多少倍

Shazeer 的实验设置（§4.1）：encoder-decoder Transformer，6 层，$d_{\rm model}=1024$，$d_{ff}=4096$，$h=8$，$d_k=d_v=128$，211M 参数；WMT14 EN-DE；推理 batch = 1024 序列 / 8 核 = **每核 128 条**，源长 128、目标长 128（§4.3 脚注 1 说明：为了固定 shape，memory 张量被 pad 到最大长度 128，所以每步耗时相同）。

代入 $n=128$、$d=1024$、$h=8$、$k=128$、$b=128$：

| | 比值 | 值 |
|---|---|---|
| MHA | $n/d + 1/b$ | $0.125 + 0.0078 = 0.1328$ |
| MQA | $1/d + n/(dh) + 1/b$ | $0.00098 + 0.01563 + 0.0078 = 0.0244$ |
| 预测加速比 | | **5.4×** |

**实测（Table 2，TPUv2 8 核，单位 μs/输出 token）**：decoder 部分 46 → 3.8，即 **12.1×**；beam-4 时 203 → 32，即 **6.3×**。encoder 部分 1.7 → 1.5，训练 13.2 → 13.0 μs/token——**训练和 prefill 几乎不变，这正是 §2.3.1 的比值预测的**。

预测 5.4× 与实测 12.1× 的差距见 §8 第 3 条（未解释）。写作时不要把「$h$ 倍」当成结论：$h=8$ 而实测 12.1×，简单模型两头都没对上。

### 2.4 一个更好用的等价说法：decode 注意力的算术强度 = $n_h / n_g$（补）

Shazeer 的比值是渐近记号，混了权重加载和 KV 加载两件事。写文章时更顺手的是**只看注意力核心那一项的算术强度**（arithmetic intensity，FLOP per byte），因为它可以直接和硬件的 ridge point 比。

固定一层、一个请求、一个已缓存 token，bf16（每元素 2 字节）：

$$
\text{读入字节} = 2\,n_g\,(d_k + d_v),\qquad
\text{FLOPs} = \underbrace{2\,n_h\,d_k}_{QK^\top} + \underbrace{2\,n_h\,d_v}_{PV} = 2\,n_h(d_k+d_v),
$$

$$
\boxed{\ I = \frac{2n_h(d_k+d_v)}{2n_g(d_k+d_v)} = \frac{n_h}{n_g}\ \ \text{FLOP/byte}\ }
$$

**头维完全约掉了。** decode 时注意力的算术强度就等于「每个 KV 头被几个 query 头共享」，别的什么都不影响。这个式子干净到可以当文章的主结论之一。

代入并和硬件对比（ridge point = 峰值算力 ÷ 峰值带宽）：

| 配置 | $I$ (FLOP/B) | 距离 A100 ridge（312 TF / 1.555 TB/s = 201） | 距离 H100 ridge（989 TF / 3.35 TB/s = 295） |
|---|---|---|---|
| MHA（$n_g=n_h$） | 1 | 带宽受限 201× | 295× |
| GQA-8（Llama-2/3-70B） | 8 | 25× | 37× |
| MQA（$n_g=1$，64 头） | 64 | 3.1× | 4.6× |
| MLA 吸收态（V2/V3，见 §2.9） | **241.8** | 0.83×（≈ 打平） | 1.22×（略偏带宽） |

（A100 数字见 `a100.txt`：BFLOAT16 312 TFLOPS，Bandwidth 1,555 GB/s（40GB SXM）/ 2,039 GB/s（80GB SXM）；H100 数字见 FA3 §2.2 Table 1 与 §3.1。）

两条推论：

1. **$I$ 与 batch 无关**（每个请求有自己的 KV，不共享），所以「加大 batch」救不了注意力核心，只能救权重加载那一项（Shazeer 的 $1/b$）。这是 Shazeer 说「$1/b$ 是容易的那一项」的另一面。
2. **$I$ 与 query 一次送几个 token 成正比。** 投机解码 / MTP 让 $s_q>1$ 时 $I \to s_q\,n_h/n_g$。FlashMLA 的 `get_mla_metadata(cache_seqlens, s_q * h_q // h_kv, h_kv, ...)` 第二个参数就是这个量（`flash_mla/flash_mla_interface.py` 与 README 用法段）。

### 2.5 每 token 每层的 KV cache：四个公式与两个真实模型

DeepSeek-V2 §2.1.4 Table 1 给了元素数（原文口径：「measured by the number of elements, regardless of the storage precision」）：

| 机制 | 每 token 的 KV cache（元素数） | 论文给的定性能力 |
|---|---|---|
| MHA | $2\,n_h d_h\,l$ | Strong |
| GQA | $2\,n_g d_h\,l$ | Moderate |
| MQA | $2\,d_h\,l$ | Weak |
| MLA | $(d_c + d_h^R)\,l \approx \tfrac92 d_h\,l$ | Stronger |

Table 1 脚注：DeepSeek-V2 取 $d_c = 4d_h$、$d_h^R = d_h/2$，所以 $(d_c+d_h^R)=4.5d_h = 2n_g d_h$ 解出 $n_g = 2.25$——**「等于 2.25 组的 GQA」这句话就是这么来的**。

字节数：乘以每层、乘以层数、乘以每元素字节数。下表是自己算的（脚本 `scratchpad/kv.py`、`scratchpad/mla.py`），超参出处见 §4。

**Llama-2-70B / Llama-3-70B（$L=80$，$n_h=64$，$d_h=128$，$n_g=8$）**

| 机制 | 元素/层/token | 字节/层/token (bf16) | 字节/token（全 80 层） | 4096 ctx 单序列 | 32768 ctx 单序列 |
|---|---|---|---|---|---|
| MHA（假想） | 16,384 | 32,768 | 2,621,440 = **2.50 MiB** | 10.0 GiB | 80.0 GiB |
| **GQA-8（实际）** | 2,048 | 4,096 | 327,680 = **320 KiB** | 1.25 GiB | 10.0 GiB |
| MQA（假想） | 256 | 512 | 40,960 = **40 KiB** | 160 MiB | 1.25 GiB |

**DeepSeek-V2（$L=60$，$n_h=128$，$d_h=d_v=128$，$d_c=512$，$d_h^R=64$）**

| 机制 | 元素/层/token | 字节/token (bf16) | 128K ctx 单序列 |
|---|---|---|---|
| **MLA（实际）** | $512+64=576$ | 69,120 = **67.5 KiB** | 8.44 GiB |
| 同形状 MHA（假想） | $2\cdot128\cdot128=32{,}768$ | 3,932,160 = 3.75 MiB | 480 GiB |
| HF 参考实现实际缓存的（见 §3.5） | $128\times(192+128)=40{,}960$ | 4.69 MiB | 600 GiB |

同形状 MHA / MLA = **56.9×（−98.24%）**。这是「MLA 相对同规格 MHA」的正确口径，和论文摘要里那个 93.3% 不是一回事（见 §5 第 3 条）。

**DeepSeek-V3（$L=61$，其余同 V2）**：$576\times61\times2 = 70{,}272$ B = 68.6 KiB/token；128K 上下文 8.58 GiB。

### 2.6 GQA：插值、组数与张量并行、uptraining

#### 2.6.1 定义与插值

GQA §2.2：「Grouped-query attention divides query heads into $G$ groups, each of which shares a single key head and value head. GQA-$G$ refers to grouped-query with $G$ groups. **GQA-1 ... is equivalent to MQA, while GQA-$H$ ... is equivalent to MHA.**」

分组的下标约定（TransMLA 附录 A.2 公式 21–22 写得最清楚，与 flash-attention README 的实现一致）：query 头 $i$ 用第 $\lceil i/(h/g)\rceil$ 组的 K、V，即**连续块分组**，等价于 `torch.repeat_interleave(kv, n_rep, dim=heads)`，**不是** `torch.repeat`。

论文给出的、非对称的动机（§2.2，值得原样搬）：

> 「larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. **GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.**」
> 「larger models suffer relatively less from memory bandwidth overhead from attention, as **the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension**.」
> 「standard sharding for large models replicates the single key and value head by the number of model partitions (Pope et al., 2022); **GQA removes the waste from such partitioning**.」

最后一句是下一小节的全部内容。另外 §2.2 末：「We note that GQA is not applied to the encoder self-attention layers; encoder representations are computed in parallel, and memory bandwidth is therefore generally not the primary bottleneck.」——**GQA 只对 decode 有意义，prefill/encoder 不需要**。

#### 2.6.2 组数与张量并行度：为什么工业界几乎都取 8

设张量并行度为 $T$。注意力的标准切法是按头切（每个 rank 拿 $n_h/T$ 个 query 头）。

- **MHA**：每个 rank 拿 $n_h/T$ 个 KV 头，KV cache 天然被切成 $T$ 份，无冗余。
- **MQA**：只有 1 个 KV 头，$T>1$ 时切不动。Llama-2 §A.2.1 把两条出路都写了：
  > 「sharding for MQA cannot be done across heads anymore, given the number of heads is lower than the number of GPUs. **Either you duplicate the KV values in all GPUs (making the KV cache size equal to GQA)**, or an alternative is to shard across the batch dimension instead (Pope et al., 2022). The latter, however, can complicate an inference service, as it works only when batch sizes are larger than the number of shards...」

  所以 MQA 在 $T$ 路 TP 下的**有效**每卡 cache 是 $2d_h$（复制），聚合 $2Td_h$ — 和 GQA-$T$ 完全一样，但质量更差。**MQA 的存储优势在 TP 下被吃掉了。**
- **GQA-$n_g$**：$n_g = T$ 时，每个 rank 恰好拿一组 KV，零复制、零浪费。

Llama-2 §A.2.1：「To optimize for latency, we host our largest models using **8 A100s in a single node** with tensor parallelism」——所以 70B 选 GQA-**8**。GQA 论文独立地也选了 8（§3.3「We selected 8 groups as a favorable middle ground」，依据是 Fig. 6 的速度曲线）。Llama-3 的 8B / 70B / 405B **全部** Key/Value Heads = 8（llama3 Table 3），无论 query 头数是 32 / 64 / 128。

**代码层面的证据**（见 §3.2、§3.3）：Megatron 的 `num_query_groups_per_partition = divide(num_query_groups, world_size)` 要求 $n_g$ 被 $T$ 整除；$n_g < T$ 时退化成每 rank 一组（即复制）。HF 的 Llama 权重转换脚本里 `NUM_SHARDS["70B"] = 8`，`num_key_value_heads_per_shard = 8 // 8 = 1`。

**一句可以直接用的结论**：$n_g$ 通常取「部署时的单节点 TP 度」，取小于它没有存储收益（会被复制），取大于它要求整除。

#### 2.6.3 GQA 顺手省的参数，以及 FFN 为什么被加宽

$n_h d_h = d$ 时，MHA 的注意力权重是 $4d^2$（$W^Q,W^K,W^V,W^O$ 各 $d^2$），GQA 是 $\big(2 + 2\frac{n_g}{n_h}\big)d^2$。Llama-70B：$2+2/8 = 2.25$，即 **56%**，省掉 44%。

Llama-2 §A.2.1 的消融为了对齐参数量把 FFN 加宽：「For the MQA variant, we increase the FFN dimension by a factor of 1.33, and for the GQA variant, we increase it by a factor of **1.3**。」

补一个交叉验证：Llama-2-7B（MHA）的 `intermediate_size/hidden_size = 11008/4096 = 2.6875`；$2.6875\times1.3 = 3.494$，$\times 8192 = 28{,}621$，向上取到 256 的整数倍 = **28,672**，正是 Llama-2-70B 与 Llama-3-8B/70B 的 `intermediate_size`（$28672/8192 = 3.5$）。**放出来的 GQA 模型确实按论文的口径补了 FFN 宽度。**

#### 2.6.4 Uptraining：mean-pooling + $\alpha$ 比例的续训

GQA §2.1 + §2.2（原文只有文字，没有公式）：

> 「The projection matrices for key and value heads are **mean pooled** into single projection matrices, which we find works better than selecting a single key and value head or randomly initializing new key and value heads from scratch.」
> 「When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by **mean-pooling all the original heads within that group**.」
> 「The converted checkpoint is then pre-trained for a small proportion $\alpha$ of its original training steps on the same pre-training recipe.」

**补出公式**（论文没写）：设组 $g$ 含 query 头集合 $G_g$（$|G_g| = n_h/n_g$），

$$
W^{K}_{(g)} = \frac{n_g}{n_h}\sum_{i\in G_g} W^{K}_i,
\qquad
W^{V}_{(g)} = \frac{n_g}{n_h}\sum_{i\in G_g} W^{V}_i .
$$

由于投影是线性的，这等价于**直接把该组内原来那些头的 K/V 向量做平均**：$\mathbf k_{(g)} = \frac{n_g}{n_h}\sum_{i\in G_g}\mathbf k_i$。这就是「mean pooling 保留信息最多」的直觉：新的 key 是旧 key 的组内质心，而组内各头的 query 仍各自与它做内积——初始时每个 query 头看到的是自己那个 key 加上组内噪声，而不是随机向量。

**代价**：$\alpha = 0.05$（原训练步数的 5%）。§3.1：「For $\alpha=0.05$, training took approximately **600 TPUv3 chip-days**」（T5-XXL）。Fig. 5：MQA 必须 uptrain 才可用，**GQA 转换完立刻就有不错的性能**；两者都在 5% 处获益，10% 后收益递减。Fig. 4（T5-Large，$\alpha=0.05$，纵轴是三个任务的平均分，横轴 54.4–55.6）：Mean > First > Random。

**训练稳定性**（附录 A，很少被引用，但很重要）：

> 「We trained multiple T5-Large models with multi-query attention **from scratch**. In each case, pre-training suffered from **frequent loss spikes** and the final models **diverged immediately when fine-tuning on long-input tasks**. Uptrained multi-query attention models are more stable but still display high variance... Uptrained grouped-query attention models, however, appear to be stable.」

DeepSeek-V2 §2.1 也说「their performance does not match MHA」并给了 Table 8（见 §4）。

### 2.7 MLA：低秩联合压缩（DeepSeek-V2 §2.1.2，公式 9–13）

$$
\mathbf c^{KV}_t = W^{DKV}\mathbf h_t \in \mathbb{R}^{d_c},\tag{9}
$$
$$
\mathbf k^C_t = W^{UK}\mathbf c^{KV}_t,\qquad \mathbf v^C_t = W^{UV}\mathbf c^{KV}_t,\tag{10,11}
$$

$W^{DKV}\in\mathbb{R}^{d_c\times d}$，$W^{UK},W^{UV}\in\mathbb{R}^{d_h n_h\times d_c}$，$d_c \ll d_h n_h$。

query 侧也做低秩，但**明确说了这不省 KV cache**：

$$
\mathbf c^{Q}_t = W^{DQ}\mathbf h_t\in\mathbb{R}^{d_c'},\qquad \mathbf q^C_t = W^{UQ}\mathbf c^Q_t.\tag{12,13}
$$

> 原文（§2.1.2 末）：「in order to **reduce the activation memory during training**, we also perform low-rank compression for the queries, even if it cannot reduce the KV cache」

**论文公式里被省略的一件事**：真实模型在 latent 后面还有 RMSNorm。§3.1.2：「we employ additional RMS Norm layers **after the compressed latent vectors**, and multiply additional scaling factors at the width bottlenecks... to ensure stable training.」代码里是 `kv_a_layernorm` / `q_a_layernorm`（HF）与 `kv_norm` / `q_norm`（官方 model.py）。**RMSNorm 除以向量自身的 RMS，是数据相关的，不能折进 $W^{UK}$**，所以缓存里存的必须是**归一化之后**的 latent（`self.kv_cache[...] = self.kv_norm(kv)`，model.py:483）。写公式时要记得补这一层，否则吸收的推导对不上代码。

### 2.8 为什么压缩本身不减少 decode 的计算（这一节是全篇的关键）

假设只做 §2.7，推理时按 (10)(11) 把 $\mathbf k^C_j, \mathbf v^C_j$ 重建出来再做普通注意力。每生成一个 token：

$$
\text{解压 FLOPs（MAC 计）} = t \cdot n_h \cdot d_c \cdot (d_h + d_v)
$$

代入 DeepSeek-V2（$n_h=128,d_c=512,d_h=d_v=128$）：**每个前文 token 每层 $16.78\times10^6$ MAC**。而注意力核心本身（MHA 模式）每个前文 token 每层只有 $n_h(d_h+d_h^R) + n_h d_v = 128\times192 + 128\times128 = 40{,}960$ MAC。

$$
\frac{16{,}777{,}216}{40{,}960} = 410 .
$$

**即：不吸收的话，为了省显存而付的解压成本，是注意力本身的 410 倍。** 论文的说法（§2.1.3 讲 RoPE 时）是「we must recompute the keys for all the prefix tokens during inference, which will significantly hinder the inference efficiency」。

另一条路是「解压一次、把展开后的 K/V 缓存下来」——那就完全没省显存（回到 §2.5 表里的 4.69 MiB/token），HF 参考实现走的正是这条（§3.5）。

**所以：低秩压缩只是把「显存」和「计算」之间的一根跷跷板换了个支点，两头选一头挨打。真正让 MLA 成立的是下面的吸收。**

### 2.9 矩阵吸收：$W^{UK}\to W^{UQ}$，$W^{UV}\to W^{O}$

DeepSeek-V2 §2.1.2 只有一句话：「since $W^{UK}$ can be absorbed into $W^{Q}$, and $W^{UV}$ can be absorbed into $W^{O}$, we even do not need to compute keys and values out for attention」。附录 C 补了一句「due to the associative law of matrix multiplication, we can absorb $W^{UK}$ into $W^{UQ}$, and $W^{UV}$ into $W^{O}$」。完整推导（补，TransMLA 公式 (10) 给出了同样的结果）：

**score 侧。** 忽略 RoPE 分量，头 $i$ 的内容部分打分

$$
(\mathbf q^C_{t,i})^\top \mathbf k^C_{j,i}
= \big(W^{UQ}_i \mathbf c^Q_t\big)^\top \big(W^{UK}_i \mathbf c^{KV}_j\big)
= \big(\underbrace{(W^{UK}_i)^\top W^{UQ}_i \mathbf c^Q_t}_{\textstyle \tilde{\mathbf q}_{t,i}\in\mathbb{R}^{d_c}}\big)^\top \mathbf c^{KV}_j .
$$

于是所有 $n_h$ 个 query 头都在和**同一个** $d_c$ 维向量 $\mathbf c^{KV}_j$ 做内积——**这就是 MQA**，只不过「头维」变成了 $d_c$。

**输出侧。** 记 $p_{t,j,i}$ 为 softmax 权重，

$$
\mathbf o_{t,i} = \sum_j p_{t,j,i}\,W^{UV}_i \mathbf c^{KV}_j
= W^{UV}_i \underbrace{\Big(\sum_j p_{t,j,i}\,\mathbf c^{KV}_j\Big)}_{\textstyle \tilde{\mathbf o}_{t,i}\in\mathbb{R}^{d_c}},
$$
$$
\mathbf u_t = W^O[\mathbf o_{t,1};\dots;\mathbf o_{t,n_h}]
= \underbrace{W^O\,\mathrm{blkdiag}(W^{UV}_1,\dots,W^{UV}_{n_h})}_{\textstyle \tilde W^{O}\in\mathbb{R}^{d\times n_h d_c}}\,[\tilde{\mathbf o}_{t,1};\dots;\tilde{\mathbf o}_{t,n_h}].
$$

**加上解耦 RoPE 后**（§2.12），TransMLA 公式 (10) 的完整形式：

$$
\hat{\mathbf q}_{t,i} = [\,(W^{UK}_i)^\top \mathbf q^C_{t,i}\ ;\ \mathbf q^R_{t,i}\,]\in\mathbb{R}^{d_c + d_h^R},
\qquad
\hat{\mathbf k}_t = [\,\mathbf c^{KV}_t\ ;\ \mathbf k^R_t\,]\in\mathbb{R}^{d_c + d_h^R},
$$
$$
\hat{\mathbf o}_{t,i} = \sum_{j\le t}\mathrm{Softmax}_j\!\Big(\frac{\hat{\mathbf q}_{t,i}^\top\hat{\mathbf k}_j}{\sqrt{d_h + d_h^R}}\Big)\,\mathbf c^{KV}_j,
\qquad
\mathbf y_t = W^O[\,W^{UV}_1\hat{\mathbf o}_{t,1};\dots;W^{UV}_{n_h}\hat{\mathbf o}_{t,n_h}\,].
$$

注意三件事：

1. **$K$ 和 $V$ 是同一个缓存条目。** key 是 $[\mathbf c^{KV}; \mathbf k^R]$（576 维），value 是它的前 512 维。FlashMLA 的 dense decode kernel 就是这么算的：`output = attn_weight @ kv[..., :dv]`（`tests/test_flash_mla_dense_decoding.py:112`），`head_dim_k=576, head_dim_v=512`。**这也是 §2.4 里 MLA 的算术强度 241.8 比「$n_h/n_g = 128$」还高的原因：V 不额外占字节。**
   $$
   I_{\rm MLA} = \frac{2n_h\big((d_c+d_h^R) + d_c\big)}{2(d_c+d_h^R)} = \frac{128\times 1088}{576} = 241.8 .
   $$
2. **缩放因子仍是 $1/\sqrt{d_h+d_h^R} = 1/\sqrt{192}$，不是 $1/\sqrt{d_c+d_h^R}=1/\sqrt{576}$。** 吸收是恒等变形，不改数学。代码：`self.softmax_scale = self.qk_head_dim ** -0.5`（model.py:434，`qk_head_dim = 128+64 = 192`）。FlashMLA 的默认值却是 `q.shape[-1] ** -0.5 = 576^{-1/2}`（`flash_mla_interface.py:114`），调用方**必须**显式传 `softmax_scale`。见 §5 第 8 条。
3. **RMSNorm 在 $\mathbf c^{KV}$ 上，吸收发生在它之后**：缓存的是 $\mathrm{RMSNorm}(\mathbf c^{KV}_t)$。

### 2.10 「吸收」不等于把两个矩阵先乘起来（补，论文和多数二手材料都没讲）

$(W^{UK}_i)^\top W^{UQ}_i$ 在数学上是一个 $d_c \times d_c'$ 的矩阵，看起来应该离线算好、省掉一次乘法。**实际上不能这么做，会更慢 3 倍。**

DeepSeek-V2 数字（$d=5120$，$n_h=128$，$d_h=d_v=128$，$d_c=512$，$d_c'=1536$），每 token 每层的 MAC：

| 做法 | 形状 | MAC |
|---|---|---|
| 顺序执行：$W^{UQ}$ 再 $(W^{UK})^\top$ | $1536\to n_h\!\times\!128$，再 $128\to512$（逐头） | $25.17\text{M} + 8.39\text{M} = \mathbf{33.6\text{M}}$ |
| 预乘 $\tilde W^{UQ} = (W^{UK})^\top W^{UQ}$ | $1536 \to n_h\!\times\!512$ | $128\times512\times1536 = \mathbf{100.7\text{M}}$ |
| 顺序执行：$W^{UV}$ 再 $W^{O}$ | 逐头 $512\to128$，再 $16384\to5120$ | $8.39\text{M} + 83.89\text{M} = \mathbf{92.3\text{M}}$ |
| 预乘 $\tilde W^{O} = W^O\,\mathrm{blkdiag}(W^{UV})$ | $n_h\!\times\!512 \to 5120$ | $5120\times128\times512 = \mathbf{335.5\text{M}}$ |

原因很简单：低秩分解的价值就在于中间那个瓶颈维（128），预乘把瓶颈填掉了，等于放弃低秩。**「吸收」是结合律的重新加括号（在运行时改变乘法顺序），不是权重的离线合并。**

官方实现正是这样写的（model.py:481, 495）：

```python
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])   # 运行时把 W^UK 作用到 q
...
x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])           # 在 latent 上加权求和
x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])                  # 运行时把 W^UV 作用到 o
x = self.wo(x.flatten(2))
```

顺带：这也解释了为什么「吸收」的额外开销（$8.39\text{M}\times2 = 16.8$M MAC/step/layer）与前文长度 $t$ 无关，而不吸收的解压开销是 $t\times16.78$M——**吸收把一个 $O(t)$ 的成本换成了 $O(1)$ 的成本**。$t=4096$ 时相差 4096 倍。

### 2.11 RoPE 为什么破坏吸收（完整推导）

DeepSeek-V2 §2.1.3 的原文只有三句：

> 「RoPE is position-sensitive for both keys and queries. If we apply RoPE for the keys $\mathbf k^C_t$, $W^{UK}$ in Equation 10 will be **coupled with a position-sensitive RoPE matrix**. In this way, $W^{UK}$ cannot be absorbed into $W^{Q}$ any more during inference, since **a RoPE matrix related to the currently generating token will lie between $W^{Q}$ and $W^{UK}$ and matrix multiplication does not obey a commutative law**.」

补出推导。记位置 $t$ 的 RoPE 旋转矩阵为 $R_t\in\mathbb{R}^{d_h\times d_h}$（块对角，第 $l$ 个 $2\times2$ 块是角度 $t\theta_l$ 的旋转），它满足 $R_t^\top R_j = R_{j-t}$（这正是 RoPE 只依赖相对位置的原因）。

若朴素地对 latent 展开后的 key 施加 RoPE：

$$
\mathbf q_{t,i} = R_t W^{UQ}_i \mathbf c^Q_t,\qquad
\mathbf k_{j,i} = R_j W^{UK}_i \mathbf c^{KV}_j,
$$
$$
\mathbf q_{t,i}^\top \mathbf k_{j,i}
= (\mathbf c^Q_t)^\top \,\underbrace{(W^{UQ}_i)^\top R_t^\top R_j W^{UK}_i}_{\textstyle =\ (W^{UQ}_i)^\top\,R_{j-t}\,W^{UK}_i}\, \mathbf c^{KV}_j .
$$

中间那个矩阵 $M_i(j-t) = (W^{UQ}_i)^\top R_{j-t} W^{UK}_i \in \mathbb{R}^{d_c'\times d_c}$ **依赖于相对位置 $j-t$**。吸收要求把 $(W^{UK}_i)^\top$ 提到 query 那一侧、且提出来的东西对所有 $j$ 都一样；这里做不到：每一对 $(t,j)$ 需要一个不同的 $M_i$。**除非把所有 $t\!\times\!j$ 对的 $M_i$ 都算出来，等价于逐 token 重建 key，也就是回到 §2.8 的 410 倍开销。**

**什么时候才能通过？（补）** 吸收要能活下来，需要存在一个只依赖 $t$ 的 $d_c\times d_c$ 矩阵 $\tilde R_t$ 使得

$$
R_t\,W^{UK}_i = W^{UK}_i\,\tilde R_t \qquad \forall t,\ \forall i .
$$

若成立，则 $\mathbf q^\top \mathbf k = (\mathbf c^Q_t)^\top (W^{UQ}_i)^\top W^{UK}_i \tilde R_{j-t}\,\mathbf c^{KV}_j$，而 $\tilde R$ 若本身也是 RoPE 形式，就可以在写缓存时把 $\mathbf c^{KV}_j$ 旋转 $j$、把吸收后的 query 旋转 $t$，吸收得以保留。

但这个交织条件（intertwining relation）非常强：它要求 $W^{UK}_i$ 把 latent 的每个频率为 $\theta_l$ 的二维子空间**只**映到 head 空间中同频率的二维子空间，并且**所有 $n_h$ 个 $W^{UK}_i$ 共用同一个 $\tilde R_t$**（因为 latent 只有一份）。这等于把 $W^{UK}$ 约束成按频率分块的稀疏结构，低秩分解的表达力基本被吃光。自由学出来的 $W^{UK}$ 不满足它。

顺带：TransMLA 的 RoRoPE（§4.2）正是**近似地**去构造这个条件——用 PCA 把位置信息集中到少数几个频率/头上（并证明了一个相关的不变性，公式 19：对每个二维频率子空间的实部和虚部施加**同一个**正交矩阵 $U_l$ 时，加了 RoPE 的内积不变），剩下的头就可以丢掉 RoPE、参与低秩压缩。可以在文章里作为「MLA 的选择不是唯一解」的对照。

### 2.12 解耦 RoPE：把旋转搬到一个没有上投影挡路的子空间（公式 14–19）

DeepSeek 的解法：**不要让任何上投影站在 $\mathbf q$ 和 $\mathbf k$ 的旋转之间**。额外造一小段专门承载位置的维度：

$$
[\mathbf q^R_{t,1};\dots;\mathbf q^R_{t,n_h}] = \mathbf q^R_t = \mathrm{RoPE}(W^{QR}\mathbf c^Q_t),\tag{14}
$$
$$
\mathbf k^R_t = \mathrm{RoPE}(W^{KR}\mathbf h_t),\tag{15}
$$
$$
\mathbf q_{t,i} = [\mathbf q^C_{t,i};\mathbf q^R_{t,i}],\qquad
\mathbf k_{t,i} = [\mathbf k^C_{t,i};\mathbf k^R_{t}],\tag{16,17}
$$
$$
\mathbf o_{t,i} = \sum_{j=1}^{t}\mathrm{Softmax}_j\!\Big(\frac{\mathbf q_{t,i}^\top\mathbf k_{j,i}}{\sqrt{d_h+d_h^R}}\Big)\mathbf v^C_{j,i},
\qquad
\mathbf u_t = W^O[\mathbf o_{t,1};\dots;\mathbf o_{t,n_h}].\tag{18,19}
$$

$W^{QR}\in\mathbb{R}^{d_h^R n_h\times d_c'}$，$W^{KR}\in\mathbb{R}^{d_h^R\times d}$。**关键的不对称**：query 的 RoPE 部分**每头一份**（$n_h$ 份），key 的 RoPE 部分**所有头共享一份**（1 份）——即位置那一段本身就是一个 MQA。

分数拆成两项：

$$
\mathbf q_{t,i}^\top\mathbf k_{j,i} = \underbrace{(\mathbf q^C_{t,i})^\top\mathbf k^C_{j,i}}_{\text{可吸收，}\to \tilde{\mathbf q}^\top\mathbf c^{KV}_j}
\;+\;\underbrace{(\mathbf q^R_{t,i})^\top\mathbf k^R_{j}}_{\text{无上投影，RoPE 正常工作}} .
$$

第二项里 $W^{QR}$、$W^{KR}$ 都在 RoPE **之前**作用，$R_t^\top R_j = R_{j-t}$ 直接生效，没有矩阵夹在中间，所以不需要吸收也不需要重算。

**缓存的代价**（§2.1.3 末）：「During inference, the decoupled key should also be cached. Therefore, DeepSeek-V2 requires a total KV cache containing $(d_c + d_h^R)l$ elements.」——注意 §2.1.2 结尾那句「its KV cache has only $d_c l$ elements」是**加 RoPE 之前**的中间结论，引用时别只引前一句。

DeepSeek-V2 取 $d_h^R = 64 = d_h/2$。论文没有解释为什么是 64 而不是 128 或 32（见 §8）。

**这个设计后来被两个方向继承**：
- **DeepSeek-V3.2**（技术报告 §1 与附录 A）：明说 DSA 建在「the **MQA mode** of MLA」之上，「each latent vector (the key-value entry of MLA) will be shared across all query heads」，并在附录 A Fig. 4 里把两种模式并排画出来，图注：「For DeepSeek-V3.1-Terminus, the **MHA mode is used for training and prefilling**, while the **MQA mode is used for decoding**」。
- **Kimi K3**（`mla_use_nope = true`）把这 64 维保留但**不旋转**，退化成一个所有头共享的、每 token 一份的额外 key 分量。见 `kimi-k3-03-gated-mla.mdx`。

### 2.13 两种计算形态：训练/prefill 用 MHA 模式，decode 用 MQA 模式

官方 `model.py` 用一个全局开关 `attn_impl: Literal["naive","absorb"]` 表达这两条路径（第 17 行），并分配**不同形状的缓存**：

| | `naive`（= MHA 模式） | `absorb`（= MQA 模式） |
|---|---|---|
| 缓存 | `k_cache [B,S,n_local_heads,192]` + `v_cache [B,S,n_local_heads,128]` | `kv_cache [B,S,512]` + `pe_cache [B,S,64]` |
| 每 token 每层元素数（$n_h=128$） | 40,960 | **576** |
| $QK^\top$ 的头维 | 192 | 576 |
| $PV$ 的头维 | 128 | 512 |

**成本对比（补，单位 MAC，每层，$s$ 个 query token、$t$ 个已缓存 token）**

$$
C_{\rm naive}(s,t) = \underbrace{t\cdot n_h d_c (d_h+d_v)}_{\text{解压全部前文}} + \underbrace{s\,t\cdot n_h\big((d_h+d_h^R)+d_v\big)}_{\text{核心}},
$$
$$
C_{\rm absorb}(s,t) = \underbrace{s\cdot n_h d_h d_c}_{\text{吸收进 q}} + \underbrace{s\cdot n_h d_v d_c}_{\text{吸收进 o}} + \underbrace{s\,t\cdot n_h\big((d_c+d_h^R)+d_c\big)}_{\text{核心}} .
$$

代入 DeepSeek-V2：解压 $16.78$M/前文 token；核心 naive $40{,}960$、absorb $139{,}264$ 每 (query, key) 对；吸收 $8.39$M×2 每 query token。

| 场景 | naive (GMAC) | absorb (GMAC) | 比值 |
|---|---|---|---|
| decode，$t=4096$，$s=1$ | 68.89 | 0.587 | **absorb 快 117×** |
| decode，$t=131072$，$s=1$ | 2204 | 18.27 | **absorb 快 121×** |
| prefill，$t=s=4096$ | 756 | 2405 | **naive 快 3.2×** |

**交叉点**（令两式相等解 $s$）：

$$
s^\star(t) = \frac{t\cdot n_h d_c(d_h+d_v)}{n_h d_c(d_h+d_v)/... }
\quad\Longrightarrow\quad
s^\star = \frac{t\cdot 16.78\text{M}}{16.78\text{M} + t\cdot(139{,}264-40{,}960)}
$$

| $t$ | 1024 | 4096 | 16384 | 131072 |
|---|---|---|---|---|
| $s^\star$（query token 数） | 146 | 164 | 169 | 170 |

**结论：吸收态在每次前向的 query token 数少于约 170 时更划算。** 所以

- $s=1$（普通 decode）、$s=2..8$（MTP / 投机解码）：吸收态，压倒性优势；
- $s=512$ 以上的 chunked prefill、以及训练：MHA 模式。

**为什么训练不用吸收形态**，三条理由（前两条是算的，第三条是论文说的）：

1. **核心 FLOPs 变贵 3.4×**：头维从 $(192,128)$ 涨到 $(576,512)$，$\frac{139{,}264}{40{,}960}=3.40$。训练时 $S^2$ 项主导，这一项贵 3.4 倍是致命的；decode 时 $s\,t$ 项只是线性，而被压缩的是**字节**。
2. **激活显存变大 4×**：吸收态要物化 $\tilde{\mathbf q}\in\mathbb{R}^{n_h\times d_c}$（$128\times512 = 65{,}536$/token）而不是 $\mathbf q^C\in\mathbb{R}^{n_h\times d_h}$（$16{,}384$/token）。训练还要为反向保存它。这与 §2.7 里「query 低秩是为了省训练激活」的动机直接冲突。
3. **训练根本不需要省 KV cache**：反向要用的 K/V 本来就是当前 micro-batch 现算的，不存在「跨步骤重读」的问题。带宽瓶颈只在 decode 出现。

DeepSeek-V3.2 附录 A 的图注是对这三条的一句话总结：MHA 模式训练和 prefill，MQA 模式 decode。

**参数量副产品（补）。** DeepSeek-V2 一层注意力的参数（由代码里 `nn.Linear` 的形状直接算）：

| 矩阵 | 形状 | 参数 |
|---|---|---|
| $W^{DQ}$ | $1536\times5120$ | 7.86 M |
| $W^{UQ}$ | $(128\cdot128)\times1536$ | 25.17 M |
| $W^{QR}$ | $(128\cdot64)\times1536$ | 12.58 M |
| $W^{DKV}$ | $512\times5120$ | 2.62 M |
| $W^{KR}$ | $64\times5120$ | 0.33 M |
| $W^{UK}$ | $(128\cdot128)\times512$ | 8.39 M |
| $W^{UV}$ | $(128\cdot128)\times512$ | 8.39 M |
| $W^{O}$ | $5120\times16384$ | 83.89 M |
| **合计** | | **149.2 M** |

同形状 MHA（$n_h d_h = 16384$，$d=5120$）：$3\times83.89 + 83.89 = 335.5$ M。**MLA 的注意力参数只有 44.5%。** 注意这是「同形状」的假想对照——真实 MHA 模型不会让 $n_h d_h = 3.2d$。

### 2.14 TransMLA：GQA 可以被写成 MLA（构造性证明）

TransMLA（arXiv:2502.07864v5）附录 A 的 Proposition 1：

> 「Given the same KV cache size and number of query heads, the expressiveness of the core attention projection mechanisms follows the order: **GQA < MLA$_{\rm Factorized}$ < MQA**.」

设定（§A.2）：隐藏维 $D$，$h$ 个 query 头，每头 $d = D/h$，GQA 分 $g$ 组，缓存 $2gd$/token。对齐口径：MLA$_{\rm Factorized}$ 取 $r_{kv} = 2gd$；MQA 把头维放大到 $2gd$。（`MLA_Factorized` 指只对 K/V 做低秩、query 不做低秩的简化版。）

**GQA $\le$ MLA 的构造（公式 21–24）。** 定义 GQA 的「每 query 头等效投影」

$$
W'^K_i = W^K_{\lceil i/(h/g)\rceil},\qquad W'^V_i = W^V_{\lceil i/(h/g)\rceil},
$$

它们的秩至多 $gd$。取

$$
W^{DKV} = \begin{bmatrix} W^K \\ W^V\end{bmatrix}\in\mathbb{R}^{2gd\times D},
$$

并把 $W^{UK}_i, W^{UV}_i \in \mathbb{R}^{d\times 2gd}$ 取成**选择矩阵**（$k = \lceil i/(h/g)\rceil$）：

$$
W^{UK}_i = [\underbrace{0,\dots,0}_{k-1\ \text{块}},\, I_{d\times d},\, \underbrace{0,\dots,0}_{2g-k\ \text{块}}],
\qquad
W^{UV}_i = [\underbrace{0,\dots,0}_{g+k-1\ \text{块}},\, I_{d\times d},\, \underbrace{0,\dots,0}_{g-k\ \text{块}}].
$$

则 $W'^K = W^{UK}W^{DKV}$、$W'^V = W^{UV}W^{DKV}$，缓存的 $\mathbf c^{KV}_j = W^{DKV}\mathbf x_j\in\mathbb{R}^{2gd}$ 大小不变。**任何 GQA 层都可以逐字改写成一个 MLA 层，缓存一样大。** 严格不等号来自：GQA 强制 $W^{UK},W^{UV}$ 是稀疏选择矩阵、只能产生 $g$ 个不同的 key 再复制 $h/g$ 份，而一般的 MLA 的 $W^{UK}$ 是稠密可学的，可以产生 $h$ 个不同的 key（§A.2.3）。

**MLA $\le$ MQA（§A.2.2）** 的推导就是 §2.9 的吸收，只是他们用来论证表达力：$q^\top_{t,i}k_{j,i} = ((W^{UK}_i)^\top W^Q_i \mathbf x_t)^\top(W^{DKV}\mathbf x_j)$，双线性型 $M_{\rm MLA,i} = (W^Q_i)^\top W^{UK}_i W^{DKV}$ 的秩被 $d$ 卡住，而 MQA 形式里 $(W'^Q_i)^\top W^{DKV}$ 的秩可达 $2gd$。

**注意这里有个反直觉的地方**：在这个「固定缓存字节」的框架里，**MQA 的表达力最强**（因为为了对齐缓存，MQA 的头维被放大到 $2gd$）。这和「MQA 质量最差」的经验完全不矛盾——经验里的 MQA 是**头维不变、头数砍到 1**，缓存小得多。写文章时必须把这两个口径分开讲，否则会读成自相矛盾（见 §5 第 5 条）。

**解耦 RoPE 的表达力（§A.3）**：分数拆成内容项（MLA$_{\rm Factorized}$ 结构）和位置项（$h$ 个 query 的 RoPE 分量对 1 个共享 key 分量 = MQA 结构），所以「MLA with decoupled RoPE 比 GQA 强」。

**工程动机（§4 第 2 条）**，很多人忽略：

> 「Inference acceleration occurs **only when MLA uses a smaller KV cache**. Although one can build an MLA-equivalent representation of a GQA model, speedups arise only if the number of stored KV vectors is actually reduced.」

即：等价改写不产生任何加速，必须真的压小。TransMLA 把 LLaMA-2-7B 的 KV 压到 7.03%（$8192\to576$ 元素/层，正好就是 DeepSeek 的 $512+64$），才拿到 vLLM 下的 10.6× 吞吐（§4）。

### 2.15 旁支对照：Cross-Layer Attention（跨层共享）

CLA（arXiv:2405.12981v1）沿**第三个维度**砍：不是砍头数、不是砍维度，而是**砍有独立 KV 的层数**。sharing factor 为 2 时（CLA2），每相邻两层共用一份 KV cache（§2.2、Fig. 2）。

它和 MQA/GQA **正交**（§2.2：「CLA is orthogonal to MQA/GQA/MHA, and can be combined with any of them」），但它和 MQA/GQA 有一个本质区别，CLA §2.3 自己写得很清楚，**这句话是本节存在的唯一理由**：

> 「**Core Attention Latency**: Unlike MQA and GQA, CLA has **no direct effect on the memory bandwidth consumed by the attention mechanism in each decoding step**, because even shared KV cache layers must be separately re-read from main memory in each attention layer. CLA therefore has no direct effect on the latency of the core attention computation during decoding.」

**即：CLA 省的是「容量」，MQA/GQA/MLA 省的是「容量 + 带宽」。** 这正好把 §2.3 那个比值的两个作用拆开了——写文章时这是区分「KV cache 大小」和「decode 每步访存量」两个概念的最好例子。

CLA 的其它系统影响（§2.3）：流水线并行下共享 KV 的层必须放在同一个 stage，否则要在 stage 之间传 KV 激活；参数量和 FLOPs 略降；训练时 KV 激活的显存略降。

3B 规模的结果（§3.3 Table 5，100B token SlimPajama，各自调过学习率）：

| 模型 | KV bytes/token (16-bit) | 最优 LR | 验证 PPL | Wikitext PPL |
|---|---|---|---|---|
| H128-MQA | 16384 | $6.75\times10^{-4}$ | 9.52 | 13.63 |
| **H128-MQA-CLA2** | **8192** | $2.25\times10^{-3}$ | **9.34** | **13.25** |
| H64-MQA | 8192 | $1.00\times10^{-3}$ | 9.48 | 13.49 |

即在 3B 规模上，「层间共享」比「把头维砍半」更划算（同为 8192 B/token，9.34 vs 9.48）。注意最优学习率差了 3.4 倍，不调 LR 会得到相反结论——论文特意强调这一点。

---

## 3. 代码落点

### 3.1 GQA 的 KV 复制：`repeat_kv` — HF transformers `models/llama/modeling_llama.py`（commit `f62dc9bf`）

```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
```
（第 179–188 行）

调用点（`eager_attention_forward`，第 201–202 行）：
```python
key_states = repeat_kv(key, module.num_key_value_groups)
value_states = repeat_kv(value, module.num_key_value_groups)
```

三点解读：

1. `expand` 不复制存储，但紧跟的 `reshape` 会**物化**一份 $n_h$ 头的 K/V。**这是 GQA 在 eager 路径下的隐藏成本：省了 cache 的字节，没省送进 matmul 的字节。** 真正的省是在 kernel 里做的（见 §3.7）。
2. 分组是 `repeat_interleave` 语义（连续块），与 GQA/TransMLA 论文的 $\lceil i/(h/g)\rceil$ 下标一致。用 `torch.repeat` 会得到错的分组。
3. `LlamaAttention.__init__`（第 225 行）`self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads` — HF 的「group」是**每组的 query 头数** $n_h/n_g$，而 GQA 论文的 $G$ 是**组数** $n_g$。同名反义，是常见 bug 来源。

### 3.2 GQA 与张量并行：Megatron-LM `megatron/core/transformer/attention.py`（commit `b1fe7599`）

```python
self.kv_projection_size = self.config.kv_channels * self.config.num_query_groups   # :333
...
if self.config.num_query_groups < world_size:
    # When num_kv_heads < tp_size, each TP rank (post AG) initially produces
    # activations for 1 kv_head and (num_q_heads / num_kv_heads) q_heads.
    self.num_query_groups_per_partition = 1                                        # :359
    self.num_attention_heads_per_partition = divide(
        self.config.num_attention_heads, self.config.num_query_groups)             # :360-362
else:
    self.num_query_groups_per_partition = divide(
        self.config.num_query_groups, world_size)                                  # :366
    self.num_attention_heads_per_partition = divide(
        self.config.num_attention_heads, world_size)
```
（第 355–369 行；`world_size = get_pg_size(pg_collection.tp)`，即 TP 度）

KV cache 的分配（第 524–534 行）：
```python
def _allocate_memory(self, inference_max_sequence_length, batch_size, dim, dtype):
    """Allocate memory to store kv cache during inference."""
    return torch.empty(inference_max_sequence_length, batch_size,
                       self.num_query_groups_per_partition, dim, ...)
```

**这就是 §2.6.2 的代码证据**：每个 TP rank 只持有 `num_query_groups_per_partition` 个 KV 头。$n_g \ge T$ 时要求 $T \mid n_g$（`divide` 会断言整除）；$n_g < T$ 时每 rank 强制 1 组（复制），并且为了绕过 TE 的断言还要临时把 config 里的 `num_query_groups` 改成 `world_size`（第 376–381 行）。

### 3.3 Llama-2-70B 的真实分片：`convert_llama_weights_to_hf.py`

```python
NUM_SHARDS = {..., "13B": 2, "34B": 4, "30B": 4, "65B": 8, "70B": 8, "70Bf": 8, "405B": 8, ...}   # :77-92
...
if params.get("n_kv_heads", None) is not None:
    num_key_value_heads = params["n_kv_heads"]           # for GQA / MQA
    num_key_value_heads_per_shard = num_key_value_heads // num_shards     # :210-212
```

70B：`num_shards = 8`，`n_kv_heads = 8` ⇒ **每个模型并行分片恰好 1 个 KV 头**。Meta 发布的 checkpoint 本身就是按 8 路切好的，与 Llama-2 §A.2.1 的「8 A100s in a single node」完全对应。

配置（`meta-llama/Llama-2-70b-hf` 的 `config.json`，通过公开镜像取得）：`hidden_size=8192`，`num_attention_heads=64`，`num_key_value_heads=8`，`num_hidden_layers=80`，`intermediate_size=28672`，`max_position_embeddings=4096`。Llama-3 的 8B/70B/405B 同为 8 个 KV 头（llama3 Table 3）。

### 3.4 MLA 的两条路径：DeepSeek-V3 官方 `model.py`（`class MLA`，第 396–498 行）

模块定义（第 424–435 行）：
```python
self.wq_a  = Linear(self.dim, self.q_lora_rank)                                  # W^DQ
self.q_norm = RMSNorm(self.q_lora_rank)
self.wq_b  = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.qk_head_dim)   # W^UQ ⊕ W^QR
self.wkv_a = Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)         # W^DKV ⊕ W^KR
self.kv_norm = RMSNorm(self.kv_lora_rank)
self.wkv_b = ColumnParallelLinear(self.kv_lora_rank,
                 self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))       # W^UK ⊕ W^UV
self.wo    = RowParallelLinear(self.n_heads * self.v_head_dim, self.dim)         # W^O
self.softmax_scale = self.qk_head_dim ** -0.5                                    # 192^{-1/2}，不是 576^{-1/2}
```

两种缓存（第 439–444 行）：
```python
if attn_impl == "naive":
    self.register_buffer("k_cache", torch.zeros(B, S, self.n_local_heads, self.qk_head_dim))   # 192/头
    self.register_buffer("v_cache", torch.zeros(B, S, self.n_local_heads, self.v_head_dim))    # 128/头
else:
    self.register_buffer("kv_cache", torch.zeros(B, S, self.kv_lora_rank))    # 512，无头维
    self.register_buffer("pe_cache", torch.zeros(B, S, self.qk_rope_head_dim))# 64，无头维
```

吸收分支（第 479–487、493–496 行）——**全文最该逐行读的 8 行**：
```python
wkv_b = self.wkv_b.weight if self.wkv_b.scale is None else weight_dequant(...)
wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)             # [h, 128+128, 512]
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])   # (W^UK_i)^T q^C  → [b,s,h,512]
self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)                 # 缓存归一化后的 latent
self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)                  # 缓存共享的 RoPE key
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
          torch.einsum("bshr,btr->bsht", q_pe,   self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
...
x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])  # 在 latent 上加权求和
x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])         # W^UV_i 作用到 õ
x = self.wo(x.flatten(2))                                                  # W^O
```

四点解读：

1. `scores` 拆成两个 einsum，正是 §2.12 的分数分解：内容项在 512 维 latent 上，位置项在 64 维共享 RoPE 上。
2. $W^{UK}$ 和 $W^{UV}$ 是**同一个** `wkv_b` 的前后两半（`[:, :128]` 与 `[:, -128:]`），代码里从来没有把它们和 $W^{UQ}$、$W^{O}$ 预乘（印证 §2.10）。
3. **TP 下 latent 是被复制的**：`wkv_a` 是普通 `Linear`（不是 `ColumnParallelLinear`），`kv_cache`/`pe_cache` 也没有按 rank 切。`wkv_b`、`wq_b`、`wo` 才是并行的。所以在 $T$ 路 TP 下每张卡都存一份完整的 576 维 latent——**这正是 Llama-2 §A.2.1 描述的 MQA-under-TP 问题**（见 §5 第 7 条、§8 第 6 条）。
4. `naive` 分支里 `k_pe.expand(-1,-1,self.n_local_heads,-1)`：共享的 RoPE key 被广播到所有头再拼接。

### 3.5 HF 参考实现不省 KV cache：`DeepSeek-V2/modeling_deepseek.py`

`DeepseekV2Attention.forward`（第 800–860 行）：
```python
compressed_kv = self.kv_a_proj_with_mqa(hidden_states)                       # [b,s,512+64]
compressed_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
kv = (self.kv_b_proj(self.kv_a_layernorm(compressed_kv))                     # 立刻展开成 128 头
        .view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2))
k_nope, value_states = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
...
key_states = k_pe.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)     # [b,128,s,192]
key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
key_states[:, :, :, self.qk_nope_head_dim :] = k_pe                          # 广播到 128 头
if past_key_value is not None:
    key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
```

**缓存的是展开后的 `key_states`（128×192）与 `value_states`（128×128），共 40,960 元素/token/层，是 576 的 71.1 倍。** 官方 HF 参考实现完全没有做吸收，也就完全没有 MLA 的显存收益。凡是拿这份代码测「MLA 省了多少显存」的，测的都是相反的结论。（`kimi-k3-03-gated-mla.mdx` 的「术语坑」一节已经点过这个坑。）

配置（`DeepSeek-V2/config.json`）：`hidden_size=5120`，`num_attention_heads=128`，`num_hidden_layers=60`，`q_lora_rank=1536`，`kv_lora_rank=512`，`qk_nope_head_dim=128`，`qk_rope_head_dim=64`，`v_head_dim=128`，`max_position_embeddings=163840`，`rope_scaling.type=yarn`（factor 40，mscale 0.707）。注意 `num_key_value_heads=128` 这一项对 MLA **没有意义**，只是为了兼容 HF 的 config schema。

### 3.6 吸收之后 decode 长什么样：FlashMLA（commit `15f13e50`）

README 的 support matrix 注 [2]：

> 「Here "MLA Mode" refers to the mode used for MLA calculation. **MQA** stands for Multi-Query Attention mode (i.e. `head_dim_k` = **576** with `head_dim_v` = **512**), while **MHA** stands for Multi-Head Attention mode (i.e. `head_dim_k` = 192 / 128 with `head_dim_v` = 128).」

| Kernel | 架构 | MLA Mode | KVCache 格式 |
|---|---|---|---|
| Dense Decoding | SM90 | **MQA** | BF16 |
| Sparse Decoding | SM90 & SM100 | **MQA** | FP8 |
| Dense Prefill | SM100 | **MHA** | — |
| Sparse Prefill | SM90 & SM100 | MQA | — |

**decode 走 MQA 模式、dense prefill 走 MHA 模式** —— §2.13 的结论直接写在 kernel 的支持矩阵里。

测试用例的形状（`tests/test_flash_mla_dense_decoding.py:21-25`）：
```python
h_q: int = 128    # Number of q heads
h_kv: int = 1     # Number of kv heads
d: int = 576      # Q/K head dim (= dv + RoPE dim)
dv: int = 512     # V head dim
```
参考实现（同文件第 101、112 行）：
```python
attn_weight = query @ kv.transpose(-2, -1)   # [h_q, s_q, s_k]，kv 只有 1 个头
...
output = attn_weight @ kv[..., :dv]          # V 就是 K 的前 512 维
```
**`kv[..., :dv]` 这一行是「K 和 V 是同一条向量」最简洁的证据**，也是 §2.4 里算术强度多出 1.89 倍的来源。

接口注释（`flash_mla/flash_mla_interface.py:92-99`）：
> 「For DeepSeek V3, DeepSeek V3.1, and DeepSeek V3.2: head_dim should be 576 while head_dim_v should be 512. In FP8+sparse mode, each token's KV cache is **656 Bytes**: 前 512 字节是量化后的 NoPE 部分（512 个 `float8_e4m3`），接着 16 字节是 4 个 `float32` 的 scale（每 128 个值一个），最后 128 字节是 RoPE 部分（64 个 bf16，**不量化**）。」

（656 B vs bf16 的 1152 B，压到 56.9%；RoPE 那 64 维保持 bf16 是精度考虑。）

`get_mla_metadata(cache_seqlens, s_q * h_q // h_kv, h_kv, h_q, is_fp8, topk)` 的第二个参数 `s_q * h_q // h_kv` 就是 §2.4 的算术强度乘子。

### 3.7 kernel 层面原生支持 GQA：flash-attention README（commit `ce088ab9`）

> 「Supports multi-query and grouped-query attention (MQA/GQA) by **passing in KV with fewer heads than Q**. Note that the number of heads in Q must be divisible by the number of heads in KV. For example, if Q has 6 heads and K, V have 2 heads, **head 0, 1, 2 of Q will attention to head 0 of K, V**, and head 3, 4, 5 of Q will attention to head 1 of K, V.」
（第 256–259 行，`flash_attn_func`；第 320–323 行 `flash_attn_with_kvcache` 同）

与 §3.1 的 `repeat_kv` 对照：走 FlashAttention 时不需要物化复制，KV 只从 HBM 读 $n_g$ 份、在片上广播给 $n_h/n_g$ 个 query 头。**GQA 的带宽收益只有在这种 kernel 里才真正兑现。** 分组约定也印证了「连续块」而非 `repeat`。
