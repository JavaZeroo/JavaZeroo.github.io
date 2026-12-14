# 归一化与残差的位置：Post-LN、Pre-LN、Sandwich、Peri-LN、QK-Norm

> 本文件是**一手资料精读笔记**，不是博客正文。结构按 `drafts/llm-arch/BRIEF.md` 规定的 8 节。
> 所有结论都标了出处（论文的节号/公式号/表号，或代码的仓库+路径+函数名）。标「（补）」的是论文省略、我自己补的推导步骤。

---

## 0. 一句话：这篇要解决什么问题

Transformer 里那几个 `Norm(·)` 到底放在残差路径的**哪一段**，决定了三件互相牵制的事：**初始化时各层梯度的量级**（要不要 warmup）、**残差流范数随深度怎么长**（会不会溢出、深层还有没有用）、以及**训练中后期哪个 softmax 会先饱和**（attention logit 还是输出 logit）。这篇要把「Post-LN → Pre-LN → DeepNorm → Sandwich → Peri-LN / reordered-norm」这条谱系，连同 QK-Norm 和 z-loss 这两个「给 softmax 上界」的补丁，从各自要解决的数值病理一路推到公式和代码位置。

一句更短的：**归一化放在残差路径外面还是里面，是在「梯度好不好传」和「激活会不会爆」之间做取舍；现代做法（Peri-LN / 双归一化）是两边都放一个，不再二选一。**

---

## 1. 一手资料清单（URL + 版本 + 读了哪些部分）

本地已下载，路径统一记作 `$NR = /tmp/claude-1000/.../scratchpad/papers/nr`，`$S = /tmp/claude-1000/.../scratchpad`。

### 论文

| 简称 | 全名 / arXiv | 本地文件 | 读了哪些部分 |
|---|---|---|---|
| **Ba 2016** | Layer Normalization, arXiv:1607.06450 | `$NR/layernorm.txt` | §2 背景（BN 的 mini-batch 依赖）、§3 公式 (2)(3)、§4 不变性分析（Table 1 前后） |
| **Zhang & Sennrich 2019** | Root Mean Square Layer Normalization, NeurIPS 2019, arXiv:1910.07467 | `$NR/rmsnorm.txt` | §3 背景公式 (1)(2)(3)、§4 RMSNorm 公式 (4)、Table 1 不变性、§4.1 公式 (5)(6)(7)、§4.2 梯度分析公式 (8)(9)(10)、§5 pRMSNorm、§6.1 Table 2/3/4、Table 6/8/10、§7 结论 |
| **Xiong 2020**（核心） | On Layer Normalization in the Transformer Architecture, ICML 2020, arXiv:2002.04745 | `$NR/xiong2020.txt` | Abstract、§3.1 warmup 公式 (1)、Table 1（Post/Pre 逐步公式）、§3.2 IWSLT14 实验、§3.3 Notations + 初始化设定 + Definition 1 + **Theorem 1** + Lemma 1/2/3、§3.4 经验验证、§4 实验（IWSLT/WMT/BERT）、§5 结论、附录 B（Lemma 1 证明）、附录 C（**Lemma 2 完整证明**，公式 (2)–(20)）、附录 D（Lemma 3/Lemma 4）、附录 E（**Theorem 1 证明**，Lemma 5 + 公式 (41)–(56)） |
| **DeepNet** | DeepNet: Scaling Transformers to 1,000 Layers, arXiv:2203.00555v1 | `$NR/deepnet.txt` | Abstract、§2 TL;DR（伪代码 + **Figure 2(b) α/β 表**）、§3 不稳定性诊断（Post-LN-init 实验、Figure 3/4）、§4.1 DEEPNORM 定义、§4.2 Lemma 4.1 + **Theorem 4.2**、Theorem 4.3 公式 (1)、**§4.3 α/β 推导（GOAL + 公式 (2)）**、§5 Table 1、§6 Table 2/3、Figure 8 深度 scaling law |
| **CogView** | CogView: Mastering Text-to-Image Generation via Transformers, NeurIPS 2021, arXiv:2105.13290 | `$NR/cogview.txt` | §2.3「Stabilization of training」全节：PB-Relax（两个瓶颈 + 公式 (4)）、**Sandwich-LN**、Toy Experiments、Shrink embedding gradient、Discussion；Figure 4(a)(b) 说明文字 |
| **ViT-22B** | Scaling Vision Transformers to 22 Billion Parameters, ICML 2023, arXiv:2302.05442 | `$NR/vit22b.txt` | §2 Model Architecture 全节（parallel layers、**QK Normalization**、omitted biases）、Figure 1/2 说明、**附录 B Scalability**（logit 50000、lr 1e-3） |
| **Henry 2020** | Query-Key Normalization for Transformers, EMNLP Findings 2020, arXiv:2010.04245 | `$NR/qknorm-henry.txt` | Abstract、§2 背景（FIXNORM/PRENORM/SCALENORM）、**QKNORM 定义公式 (2)**、§3 点积与 softmax 饱和（760/752/750 例子）、公式 (3)(4)(5)、Table 1/2 |
| **Wortsman 2024** | Small-scale proxies for large-scale Transformer training instabilities, ICLR 2024, arXiv:2309.14322 | `$NR/wortsman.txt` | §2.1 实验设置、§2.2 LR sensitivity 定义、**§3.1.1 attention logit growth**、**§3.1.2 output logit divergence + z-loss**、§3.2.1 warm-up、§3.2.5 additional interventions（per-head vs 全维 qk-layernorm）、**§3.3 用 scaling 趋势预测 logit 爆炸**（1e4 阈值、κ 移植实验）、Figure 1–11 说明 |
| **Gemma 2** | Gemma 2: Improving Open Language Models at a Practical Size, arXiv:2408.00118 | `$NR/gemma2.txt` | §2 Model Architecture 全节（Table 1 的 Pre-norm/Post-norm 行、logit soft-capping、**Post-norm and pre-norm with RMSNorm**）、§3.1 训练数据量 |
| **OLMo 2** | 2 OLMo 2 Furious, arXiv:2501.00656 | `$NR/olmo2.txt` | §2.1 Model Architecture（**Table 1** 架构演进表）、§3.2 初始化 + **spike score 定义**、**§3.3.1/3.3.2/3.3.3**（RMSNorm、reordered norm + QK-norm、z-loss）、Figure 4/7/8/10 说明 |
| **Peri-LN** | Peri-LN: Revisiting Normalization Layer in the Transformer Architecture, arXiv:2502.02732 | `$NR/perilm.txt`（arXiv HTML 转文本） | Abstract、§1、§2、**§3.1/3.2/3.3**（Post/Pre/Peri 定义、Figure 2 的 A/B/C 位置表、方差公式 (4)）、**§3.4 Proposition 3.1**（公式 (5)–(8)）、§4.1 设置、**Table 1**（400M/1.5B/3.2B × 5 seed）、§4.2–4.5、§5.1–5.4、§6.1/6.2 消融、**§7.1/7.2**（FP16 上界） |
| **σReparam** | Stabilizing Transformer Training by Preventing Attention Entropy Collapse, ICML 2023, arXiv:2303.06296 | `$NR/sigmareparam.txt` | §1、§2 相关工作（与 rank collapse 的区别）、**§3.1 attention entropy 定义 + Theorem 3.1 下界**、§3.2 σReparam 公式 (2) |
| **ST-MoE** | ST-MoE: Designing Stable and Transferable Sparse Expert Models, arXiv:2202.08906 | `$S/moe/2202.08906.txt` | §3 稳定性研究、**router z-loss 公式 (5)** + Table 4 + 总损失公式 (6) + c_z=0.001、**§3.4 精度格式与 roundoff error**（含脚注 4：attention logit z-loss） |
| **PaLM** | PaLM: Scaling Language Modeling with Pathways, arXiv:2204.02311 | `$S/palm.txt` | 训练设置一节的「Loss function」条目（z loss = 1e-4·log²Z） |
| **Vaswani 2017** | Attention Is All You Need | `$S/attn/vaswani.txt` | §3.1 `LayerNorm(x + Sublayer(x))`、§5.3 warmup 公式 (3)（warmup_steps=4000） |

### 用 WebFetch 补的（本地没有）

| 来源 | URL | 取了什么 |
|---|---|---|
| GPT-2 官方实现 | `https://raw.githubusercontent.com/openai/gpt-2/master/src/model.py` | `block()` 里 `norm(x,'ln_1')` / `norm(x,'ln_2')` 在 attn/mlp **之前**，以及最后的 `h = norm(h,'ln_f')` —— GPT-2 是 Pre-LN + final LN 的一手证据 |
| Chameleon | `https://arxiv.org/html/2405.09818v1` | §2.2 稳定性：QK-Norm 定义；Chameleon-34B 用 `h = x + attention_norm(attention(x))` / `output = h + ffn_norm(feed_forward(h))`（Swin 策略），Llama-2 对照；7B 需要 QK-Norm + dropout 0.1，34B 用 QK-Norm + norm-reordering **不用** dropout |
| Swin Transformer V2 | `https://arxiv.org/abs/2111.09883`、`https://arxiv.org/html/2111.09883v2` | res-post-norm 的出处；「最深层与最浅层激活幅度差达到 **10⁴**」；每 6 个 block 在主干上再加一个 LN；scaled cosine attention `Sim(q_i,k_j)=cos(q_i,k_j)/τ + B_ij`，τ 逐头逐层可学、下界 0.01 |
| Curse of Depth | `https://arxiv.org/abs/2502.05795` | **只读了 abstract**：Pre-LN 输出方差随深度指数增长 → 深层 block 的导数趋近单位阵；提出 LayerNorm Scaling（按 1/√l 缩放 LN 输出）；130M–7B 上有增益 |

### 代码

| 仓库 | 版本 | 文件 / 函数 |
|---|---|---|
| HuggingFace transformers | `__version__ = "5.17.0.dev0"` | `src/transformers/models/llama/modeling_llama.py`（`LlamaRMSNorm`、`LlamaDecoderLayer.forward`）；`models/gemma2/modeling_gemma2.py`（`Gemma2RMSNorm`、`Gemma2DecoderLayer.forward`、`Gemma2TextScaledWordEmbedding`）；`models/gemma3/modeling_gemma3.py`（`Gemma3Attention.__init__/forward`、`Gemma3DecoderLayer`）；`models/olmo2/modeling_olmo2.py`（`Olmo2Attention.__init__/forward`、`Olmo2DecoderLayer.forward`、`Olmo2Model.forward`） |
| NVIDIA Megatron-LM | 本地 clone | `megatron/core/transformer/attention.py`（`SelfAttentionSubmodules`、`SelfAttention.__init__` 里 `q_norm_cls/k_norm_cls` 的选择、`get_query_key_value_tensors` 里的施加点、QK-Clip 的 `qk_clip_balancing_eta`）；`megatron/core/transformer/transformer_config.py`（`qk_layernorm`/`qk_l2_norm`/`qk_clip*`/`recompute_modules`/`moe_z_loss_coeff`）；`megatron/core/models/gpt/gpt_layer_specs.py`；`megatron/core/transformer/transformer_layer.py`（`input_layernorm`/`pre_mlp_layernorm`）；`megatron/core/transformer/moe/moe_utils.py::z_loss_func`；`megatron/core/transformer/moe/router.py::apply_z_loss` |
| torchtitan | 本地 clone | `torchtitan/models/common/attention.py`（`Attention.forward` 里 QK-norm 在 RoPE 之前）；`torchtitan/models/qwen3/__init__.py`（`qk_norm=_qwen3_norm(head_dim)`） |

---

## 2. 核心机制与推导

### 2.1 LayerNorm 与 RMSNorm：公式、不变性、省下什么

#### 2.1.1 LayerNorm

Ba 2016 §3。设一层里 H 个神经元的加权和输入是 $a \in \mathbb{R}^H$：

$$
\mu = \frac{1}{H}\sum_{i=1}^{H} a_i,
\qquad
\sigma = \sqrt{\frac{1}{H}\sum_{i=1}^{H}(a_i - \mu)^2},
\qquad
\bar a_i = \frac{a_i - \mu}{\sigma}\, g_i,
\qquad
y_i = f(\bar a_i + b_i).
$$

（Ba 2016 公式 (2)(3)；$g$ 是 gain，$b$ 是 bias，初始 $g=1, b=0$。）

动机是明确的：BatchNorm 的 $\mu,\sigma$ 是**在 mini-batch 上估计**的，「This puts constraints on the size of a mini-batch and it is hard to apply to recurrent neural networks」（Ba 2016 §2 结尾）。LayerNorm 换成**在同一层的所有隐藏单元上**统计，于是「does not impose any constraint on the size of a mini-batch and it can be used in the pure online regime with batch size 1」（§3）。

一个对后面推导很关键的几何事实（Xiong 2020 附录 C 开头）：**初始化时 $\gamma=1,\beta=0$ 的 LayerNorm 把任意向量投到半径 $\sqrt{d}$ 的球面上**：

$$
\|\mathrm{LN}(v)\|_2^2 = \left\|\frac{v-\mu}{\sigma}\right\|_2^2 = \frac{\sum_k (v_k-\mu)^2}{\sigma^2} = d .
$$

所以「归一化之后尺度是常数」不是比喻，是等式。

#### 2.1.2 RMSNorm

Zhang & Sennrich 2019 §4，公式 (4)：

$$
\bar a_i = \frac{a_i}{\mathrm{RMS}(a)}\, g_i,
\qquad
\mathrm{RMS}(a) = \sqrt{\frac{1}{n}\sum_{i=1}^{n} a_i^2}.
$$

「RMSNorm simplifies LayerNorm by totally removing the mean statistic in Eq. (3) at the cost of sacrificing the invariance that mean normalization affords. **When the mean of summed inputs is zero, RMSNorm is exactly equal to LayerNorm.**」（§4）

#### 2.1.3 为什么可以省掉均值中心化：re-scaling vs re-centering

论文的核心假设写得很直白：「we **hypothesize that the re-scaling invariance is the reason for success of LayerNorm, rather than re-centering invariance**」（§4 开头）。

- **re-scaling 不变性**（RMSNorm 保留）。靠 RMS 的线性性，公式 (6)：$\mathrm{RMS}(\alpha x) = \alpha\,\mathrm{RMS}(x)$。于是权重整体缩放 $W' = \delta W$ 时（公式 (7)）：
  $$
  y' = f\!\left(\frac{W'x}{\mathrm{RMS}(a')}\odot g + b\right) = f\!\left(\frac{\delta W x}{\delta\,\mathrm{RMS}(a)}\odot g + b\right) = y .
  $$
  输入整体缩放 $x' = \delta x$ 同理。注意论文明说：**如果只缩放某一个权重向量（而不是整个矩阵），线性性被破坏，不变性不成立**（§4.1）。
- **re-centering 不变性**（RMSNorm 丢掉）。「The main difference to LayerNorm is that RMSNorm is not re-centered and thus does not show similar linearity property for variable shifting.」（§4.1 末）

Table 1 的完整对照（论文原表，“invariant / not”）：
- BatchNorm：weight-matrix re-scaling ✓，weight-vector re-scaling ✓，dataset re-scaling ✓，single-case re-scaling ✗，re-centering 见原表。
- WeightNorm：weight-matrix / weight-vector re-scaling ✓。
- LayerNorm：weight-matrix re-scaling ✓、weight-matrix **re-centering ✓**、dataset re-scaling ✓、dataset re-centering ✓、single-case re-scaling ✓。
- RMSNorm / pRMSNorm：LayerNorm 那一栏里**只有两个 re-centering 项变成 ✗**，re-scaling 全部保留。

> **注意（原表在 PDF→txt 后勾叉丢失）**：`$NR/rmsnorm.txt` 第 300–355 行的 Table 1 里，“✓/✗”符号在文本提取时全变成了空框。上面这段是按论文正文（§4.1 与 §5）的文字描述重建的。想复核勾叉要回去看 PDF `$NR/../rmsnorm.pdf` 的 Table 1。

RMSNorm 还给出一个「隐式学习率自适应」的论据（§4.2）。对权重矩阵求导（公式 (9)）：

$$
\frac{\partial L}{\partial W} = \sum_{i=1}^{n}\Big[x^{\mathsf T}\otimes\big(\mathrm{diag}(g\odot \tfrac{\partial L}{\partial v})\times R\big)\Big]_i,
\qquad
R = \frac{1}{\mathrm{RMS}(a)}\left(I - \frac{(Wx)(Wx)^{\mathsf T}}{n\,\mathrm{RMS}(a)^2}\right).
$$

公式 (10)：把 $x$ 或 $W$ 乘 $\delta$，$R' = \frac{1}{\delta}R$。结论是：$\partial L/\partial W$ **对输入缩放不变**（$x$ 的 $\delta$ 和 $R$ 的 $1/\delta$ 抵消），但**与权重缩放负相关**——「the negative correlation acts as an implicit learning rate adaptor and dynamically controls the norm of gradients which avoids large-norm weight matrix」。这条正是后面 §2.8 讲 QK-Norm 时「归一化把 $\|W\|$ 从 logit 的上界里拿掉」的同一件事。

#### 2.1.4 省下多少计算（（补））

论文只给了 wall-clock（下面 §4 的表），没给算子级的账。补一遍：

设归一化维度长度 $n$。逐元素 FLOPs（不含 rsqrt 这一次标量运算）：

| | 归约 | 逐元素 | 参数 | 每元素约算 |
|---|---|---|---|---|
| LayerNorm | 两个累加器 $\sum a_i$、$\sum a_i^2$（或两遍扫描） | $(a_i-\mu)$ 一次减、乘 $1/\sigma$ 一次乘、乘 $g_i$ 一次乘、加 $b_i$ 一次加 | $2n$（$g,b$） | ≈ 7 |
| RMSNorm | 一个累加器 $\sum a_i^2$ | 乘 $1/\mathrm{RMS}$ 一次乘、乘 $g_i$ 一次乘 | $n$（只有 $g$） | ≈ 4 |

即算术上省掉约 **40% 的逐元素 FLOPs**、一个累加器、一半的参数（bias 没了）。

但**在 GPU 上归一化是带宽瓶颈不是算力瓶颈**：两者都读一遍 $a$、写一遍 $y$，访存量完全相同。所以实测加速远小于 40%——RMSNorm 论文自己在 Transformer base 上量到的是 **6.9%**（Table 4，V100，每 1k 步 248s → 231s）。这也解释了为什么摘要里那个 7%∼64% 的区间跨度这么大（见 §5 常见误解）。

---

### 2.2 四种放置形态：先把「位置」定义清楚

Peri-LN 论文 Figure 2 给了一个很干净的坐标系。把一个 sublayer 写成

```
                     ┌────────────── 残差分支 ──────────────┐
   x ──┬─────────────┤  [A] Norm →  Module  → [B] Norm      ├──→ (+) ──→ [C] Norm ──→ y
       │             └──────────────────────────────────────┘     ↑
       └─────────────────────── 主干（identity path）─────────────┘
```

- **A**：分支入口，Module 之前。
- **B**：分支出口，Module 之后、加回主干之前。
- **C**：主干上，加法之后。

各方案用了哪几个位置（Peri-LN Figure 2 的表 + 各原论文）：

| 方案 | A | B | C | 公式 | 出处 |
|---|:-:|:-:|:-:|---|---|
| **Post-LN** | ✗ | ✗ | ✓ | $y_l = \mathrm{Norm}(x_l + \mathrm{Module}(x_l))$ | Vaswani 2017 §3.1「LayerNorm(x + Sublayer(x))」；Peri-LN 公式 (1) |
| **Pre-LN** | ✓ | ✗ | ✗ | $y_l = x_l + \mathrm{Module}(\mathrm{Norm}(x_l))$，外加最后一层 final LN | Xiong 2020 Table 1 右列；GPT-2 `model.py::block` + `ln_f`；Peri-LN 公式 (2) |
| **Sandwich-LN** | ✓ | ✓ | ✗ | $y_l = x_l + \mathrm{Norm}(\mathrm{Module}(\mathrm{Norm}(x_l)))$ | CogView §2.3「Sandwich LayerNorm ... **also adds a LayerNorm at the end of each residual branch**」 |
| **Peri-LN** | ✓ | ✓ | ✗ | 同上，另加 embedding 端与最终端的 Norm | Peri-LN §3.3 公式 (3) 及其前后两步 |
| **reordered / res-post-norm** | ✗ | ✓ | ✗ | $y_l = x_l + \mathrm{Norm}(\mathrm{Module}(x_l))$ | Swin V2 §3.1；OLMo 2 §3.3.2；Chameleon-34B |
| **DeepNorm** | ✗ | ✗ | ✓ | $x_{l+1} = \mathrm{LN}(\alpha x_l + G_l(x_l,\theta_l))$，且分支权重按 $\beta$ 缩初始化 | DeepNet §4.1 |

**这里就已经有一个必须说清楚的点：Sandwich-LN（CogView 2021）和 Peri-LN（2025）用的是同一组位置 A+B。** Peri-LN 论文全文没有引用 CogView（我在 `$NR/perilm.txt` 里 grep 过 `cogview|ding|sandwich`，零命中），它的新东西是：(i) 明确加上 embedding 端与最终端的归一化，(ii) 系统的方差/梯度分析和 Proposition 3.1，(iii) 400M/1.5B/3.2B × 5 seed 的对照实验。

**第二个必须说清楚的点：OLMo 2 不是 Peri-LN。** Peri-LN 论文 §3.3 说「Both the latest Gemma ... and OLMo ... adopt the same peri-normalization strategy」，但按 OLMo 2 §3.3.2 自己给的公式和 HF 代码，OLMo 2 **没有 A 位置的 norm**，只有 B。Gemma 2/3 才是 A+B 齐全。详见 §3 代码落点和 §5 常见误解。

---

### 2.3 Xiong 2020：初始化时输出层梯度的量级（本篇的理论骨架）

#### 2.3.1 现象：Post-LN 离不开 warmup

warmup 的定义（Xiong 2020 公式 (1)，即 Vaswani 2017 §5.3 那条）：

$$
\mathrm{lr}(t) = \frac{t}{T_{\text{warmup}}}\,\mathrm{lr}_{\max},\qquad t \le T_{\text{warmup}} .
$$

IWSLT14 De-En 上的实验（§3.2）：

- Adam，**不用 warmup**：BLEU 只有 **8.45**；用 warmup（$T_{\text{warmup}}=4000$）能到 **约 34**。
- SGD 同样成立：不用 warmup 时 15 个 epoch 后 BLEU「just above zero」。所以「warmup 是为了压住 Adam 早期方差」（Liu 2019a）这个解释不完整——「the benefit of the warm-up stage may be not for a particular optimizer」。
- 对 $T_{\text{warmup}}$ 极度敏感：设成 500 时，$\mathrm{lr}_{\max}=5\times10^{-4}$ 得 **31.16**，$\mathrm{lr}_{\max}=10^{-3}$ 只有 **2.77**。

#### 2.3.2 设定

（§3.3 Notations）为了能算，论文做了三条简化：单头注意力、所有 $W^{Q,l},W^{K,l},W^{V,l},W^{1,l},W^{2,l}$ 都是 $d\times d$；**$W^{Q,l},W^{K,l}$ 初始化为零矩阵**（于是初始注意力是均匀分布，$\mathrm{MultiHeadAtt} = \frac1n\sum_j x_{l,j}W^{V,l}$）；输入向量也来自同一高斯。Xavier 初始化下 $W$ 的元素 $\sim \mathcal N(0, 1/d)$。

集中性定义（Definition 1）：$Z\ge 0$ 是 $(\epsilon,\delta)$-bounded，若以至少 $1-\delta$ 的概率 $\frac{Z - \mathbb E Z}{\mathbb E Z} \le \epsilon$。

#### 2.3.3 Theorem 1（原文陈述）

> **Theorem 1 (Gradients of the last layer in the Transformer).** Assume that $\|x^{post,5}_{L,i}\|_2^2$ and $\|x^{pre}_{L+1,i}\|_2^2$ are $(\epsilon,\delta)$-bounded for all $i$. Then with probability at least $0.99 - \delta - \frac{\epsilon}{0.9+\epsilon}$,
> $$
> \text{Post-LN:}\quad \Big\|\frac{\partial \tilde{\mathcal L}}{\partial W^{2,L}}\Big\|_F \le O\big(d\sqrt{\ln d}\big),
> \qquad
> \text{Pre-LN:}\quad \Big\|\frac{\partial \tilde{\mathcal L}}{\partial W^{2,L}}\Big\|_F \le O\Big(d\sqrt{\tfrac{\ln d}{L}}\Big).
> $$

关键在于 **Post-LN 那个界与层数 $L$ 无关**，Pre-LN 那个多了 $1/\sqrt{L}$。

#### 2.3.4 证明的三块积木

**Lemma 1**（附录 B）：$X\sim\mathcal N(0,\sigma^2 I_d)$ 时 $\mathbb E\|\mathrm{ReLU}(X)\|_2^2 = \tfrac12\sigma^2 d$。
（（补）直观：ReLU 砍掉一半概率质量，对称高斯下正好剩一半二阶矩。）

**Lemma 2**（附录 C，前向的尺度）：初始化时
$$
\text{Post-LN:}\quad \mathbb E\|x^{post,5}_{l,i}\|_2^2 = \tfrac32 d \ \ \text{对所有 } l>0;
\qquad
\text{Pre-LN:}\quad \Big(1+\tfrac{l}{2}\Big)d \le \mathbb E\|x^{pre}_{l,i}\|_2^2 \le \Big(1+\tfrac{3l}{2}\Big)d .
$$

推导链（附录 C 公式 (2)–(20)，这里把关键几步抄清楚）：

1. Post-LN 下 $\|x^{post}_{l,i}\|_2^2 = d$（LN 的球面性质）。
2. 残差相加时交叉项为零：
   $\mathbb E\big[x^{post,1}_{l,i}(x^{post}_{l,i})^{\mathsf T}\big] = \tfrac2n \mathbb E\big[\sum_j x^{post}_{l,j} W^{V,l} (x^{post}_{l,i})^{\mathsf T}\big] = 0$，
   因为 $W^{V,l}$ 零均值且独立于 $x$（公式 (3)(4)）。**这是整个推导反复用的一条**。
3. FFN 分支的尺度：$\mathbb E\|x^{post,4}_{l,i}\|_2^2 = \mathbb E\|\mathrm{ReLU}(x^{post,3}_{l,i}W^{1,l})W^{2,l}\|_2^2 = \mathbb E\big[\tfrac12\|x^{post,3}_{l,i}\|_2^2\big] = \tfrac d2$（公式 (7)–(10)，用 Lemma 1）。
4. 于是 $\mathbb E\|x^{post,5}_{l,i}\|_2^2 = d + \tfrac d2 = \tfrac32 d$（公式 (11)–(13)）。**下一层入口又被 LN 拉回 $d$，所以 Post-LN 的尺度不随 $l$ 增长。**
5. Pre-LN 没有那个「拉回」。同样的交叉项为零 + 同样的 $\tfrac12 d$，得到递推
   $$
   \mathbb E\|x^{pre}_{l,i}\|_2^2 + \tfrac12 d \ \le\ \mathbb E\|x^{pre}_{l+1,i}\|_2^2 \ \le\ \mathbb E\|x^{pre}_{l,i}\|_2^2 + \tfrac32 d ,
   $$
   归纳即得 $(1+\tfrac l2)d \le \mathbb E\|x^{pre}_{l,i}\|_2^2 \le (1+\tfrac{3l}{2})d$（公式 (14)–(20)）。**这就是「Pre-LN 残差流范数随层数线性增长」的严格版本。**

**Lemma 3**（附录 D）：对 $x\in\mathbb R^d$，$\|J_{\mathrm{LN}}(x)\|_2 = O\!\big(\tfrac{\sqrt d}{\|x\|_2}\big)$，其中 $J_{\mathrm{LN}}(x)=\partial \mathrm{LN}(x)/\partial x$。
证明基于 Lemma 4：$\|\alpha\|_2=1$ 时 $I-\alpha^{\mathsf T}\alpha$ 的特征值只有 0 和 1。
**这是全篇的杠杆：LayerNorm 的雅可比范数与它输入的范数成反比。输入越大，反传越被压扁。**

#### 2.3.5 Theorem 1 的证法（附录 E）

用 Lemma 5（一个反向 Markov 不等式）把 $\|x_{L,i}\|^2$ 从「期望有界」升级成「以高概率不太小」：

$$
\Pr\big[\|x^{post,5}_{L,i}\|_2^2 \le \alpha_0 \mathbb E\|x^{post,5}_{L,i}\|_2^2\big] \le \frac{\epsilon}{1+\epsilon-\alpha_0} \quad\text{（公式 (41)–(44)）}.
$$

然后逐元素估计（Post-LN，公式 (46) 前一行）：

$$
\Big|\frac{\partial \mathcal L(x^{post}_{L+1,i})}{\partial W^{2,L}_{pq}}\Big|^2
= O\Big(\|J_{\mathrm{LN}}(x^{post,5}_{L,i})\|_2^2\,\big|[\mathrm{ReLU}(x^{post,3}_{L,i}W^{1,L})]_p\big|^2\Big)
\le O\Big(\frac{2d\ln 100d}{\|x^{post,5}_{L,i}\|_2^2}\Big)
\le O\Big(\frac{d\ln d}{\alpha_0\,\mathbb E\|x^{post,5}_{L,i}\|_2^2}\Big)
= O\Big(\frac{\ln d}{\alpha_0}\Big),
$$

最后一步用了 Lemma 2 的 $\mathbb E\|x^{post,5}\|^2 = \tfrac32 d$。Frobenius 是 $d^2$ 个这样的元素求和：$\|\cdot\|_F \le \sqrt{d^2\cdot O(\ln d)} = O(d\sqrt{\ln d})$。

Pre-LN 走一模一样的路，唯一的差别是分母换成 $\mathbb E\|x^{pre}_{L+1,i}\|_2^2 = \Theta(Ld)$：

$$
\Big|\frac{\partial \tilde{\mathcal L}}{\partial W^{2,L}_{pq}}\Big|^2 = O\Big(\frac{\ln d}{\alpha_0 L}\Big)
\quad\Longrightarrow\quad
\Big\|\frac{\partial \tilde{\mathcal L}}{\partial W^{2,L}}\Big\|_F \le O\Big(\sqrt{\frac{d^2\ln d}{\alpha_0 L}}\Big).
$$

取 $\alpha_0 = \tfrac1{10}$ 得到定理里那个概率 $0.99-\delta(\epsilon)-\frac{\epsilon}{0.9+\epsilon}$（附录 E 末尾）。

**一句话的因果链（论文 §3.3 末的原话）**：「the layer normalization will normalize the gradients. In the Post-LN Transformer, the scale of the inputs to the layer normalization is independent of $L$, and thus the gradients of parameters in the last layer are independent of $L$. While in the Pre-LN Transformer, the scale of the input to the final layer normalization is linear in $L$, and thus the gradients of all parameters will be normalized by $\sqrt L$.」

**注意这个定理说的是「上界」而不是「等于」**，而且只算了最后一个 FFN 子层的 $W^{2,L}$。逐层的结论只做了「preliminary analysis」（§3.3 末）：Post-LN 里靠近输出的层梯度大、越往浅层越衰减；Pre-LN 里各层大致一样。经验验证在 §3.4：6-6 模型逐层梯度（Figure 3a/3b），以及 6-6/8-8/10-10/12-12/14-14 五个尺寸下最后一个 FFN 的梯度范数（Figure 3c/3d）——**Post-LN 保持在 1.6 附近不随层数变，Pre-LN 随层数下降**。

#### 2.3.6 为什么 Post-LN 必须 warmup、Pre-LN 可以不用

把三块拼起来：

1. 初始化时 Post-LN 输出附近的梯度是 $O(d\sqrt{\ln d})$，**与深度无关地大**；
2. Adam/SGD 在第一步就用 $\mathrm{lr}_{\max}$ 乘上这个大梯度 → 一次巨大的参数更新；
3. 更新一大，LN 的输入 $\|x\|$ 变大 → 由 Lemma 3，$\|J_{\mathrm{LN}}\|=O(\sqrt d/\|x\|)$ 变小 → **梯度消失**，模型卡在坏的局部解出不来。

第 3 步的实证在 DeepNet §3（下一节）。warmup 的作用就是把第 2 步的 $\|\theta^*-\theta\|$ 压小，让系统别进入这个正反馈。Xiong 2020 §3.4 还补了一个对照实验：Post-LN 用固定小学习率 1e-4 从头训，「using a very small and fixed learning rate can mitigate the problem ... but the convergence is significantly slower」。

Pre-LN 的最后一层梯度带 $1/\sqrt L$，$L$ 越大越小，所以可以直接上大学习率。实验（§4）：

- IWSLT14 De-En：Pre-LN 去掉 warmup，初始 lr 5e-4，第 8 个 epoch 衰减 0.1 → BLEU 约 34、validation loss 约 4，和带 warmup 的 Post-LN 相当；且**第 9 个 checkpoint 就追平 Post-LN 的第 15 个**。
- 换 RAdam 的对照很有意思：「the change of the position of layer normalization **dominates** the change of the optimizer」——RAdam 能让 Post-LN 不 warmup 也训得动，但对 Pre-LN 几乎没区别。
- BERT base：Post-LN 用 10k warmup + $\mathrm{lr}_{\max}=10^{-4}$；Pre-LN 直接线性衰减、起点 3e-4、无 warmup。**「We have tried to use a larger learning rate (such as 3e-4) for the Post-LN BERT but found the optimization diverged.」**


---

### 2.4 Pre-LN 的代价：残差流方差增长与深层失效

#### 2.4.1 初始化时是线性增长（严格）

已由 Xiong 2020 Lemma 2 给出：$(1+\tfrac l2)d \le \mathbb E\|x^{pre}_{l}\|^2 \le (1+\tfrac{3l}{2})d$。

**（补）用「每层加一个常数方差」重写一遍，方便和 Peri-LN 公式 (4) 对上。** 设 $x_{l+1} = x_l + F_l(\mathrm{Norm}(x_l))$。因为 $\mathrm{Norm}(x_l)$ 的范数被钉在 $\sqrt d$（§2.1.1），$F_l$ 的输出分布**只取决于它自己的权重，不取决于 $\|x_l\|$**。再用 Xiong 附录 C 那条「交叉项为零」（初始化时 $W^{V}$、$W^{2}$ 零均值且与 $x_l$ 独立）：

$$
\mathrm{Var}(x_{l+1}) = \mathrm{Var}(x_l) + \underbrace{\mathrm{Var}\big(F_l(\mathrm{Norm}(x_l))\big)}_{=:\ \beta_l}\ \approx\ \mathrm{Var}(x_l) + \beta_0
\quad\Longrightarrow\quad
\mathrm{Var}(x_l) \approx \mathrm{Var}(x_0) + l\,\beta_0 .
$$

这正是 Peri-LN §3.3 的公式 (4)，只不过论文把它写在 Peri-LN 上（因为 Peri-LN 的 $\mathrm{Norm}(\mathrm{Module}(\mathrm{Norm}(x)))$ 保证 $\beta_l\equiv\beta_0$ 常数）。**Pre-LN 只在初始化那一刻满足 $\beta_l\equiv\beta_0$。**

#### 2.4.2 训练之后变成指数增长（经验 + 机制）

Peri-LN §3.2/§5.1 的观察（1.5B 模型，Wikitext 1000 条样本，Figure 1 与 Figure 6）：

> 「Pre-LN starts with an approximately linear variance profile at initialization but **escalates exponentially** to extremely large values as optimization proceeds.」
> 「Post-LN maintains a roughly constant variance ... For Peri-LN, which adds an Output-LN, these statistics remain comparatively well controlled.」

**（补）机制怎么从线性变指数。** 关键是 $\beta_l$ 不再是常数。深层为了维持自己的相对贡献（见下一小节：相对贡献按 $1/\sqrt l$ 衰减），必须学出越来越大的输出权重，于是经验上 $\beta_l$ 随 $l$ 增长。如果增长的形式是**正比于当前主干方差**，$\beta_l = c\cdot\mathrm{Var}(x_l)$，递推就变成

$$
\mathrm{Var}(x_{l+1}) = (1+c)\,\mathrm{Var}(x_l) \quad\Longrightarrow\quad \mathrm{Var}(x_l) = (1+c)^l\,\mathrm{Var}(x_0),
$$

指数。这一步是我按 Peri-LN §3.2 的文字描述（「allowing hidden-state variance to accumulate exponentially **once parameter updates amplify the input**」）重建的，论文本身没写这个递推。

后果 Peri-LN §7.2 量化了：3.2B 模型上跟踪全局 top-100 绝对激活值，**Pre-LN 在训练到 0.5B token 时就越过 FP16 的可表示上界**，Peri-LN 全程在下面（Figure 11）。论文顺带把 OPT（FP16 预训练）的著名不稳定归因到这里。

Swin V2 §3.1 在视觉侧给了同类证据：原始 pre-norm Swin 里「最深层与最浅层的激活幅度差达到 **10⁴**」。

CogView §2.3 给的是另一条同源的解释（值得单独抄，因为它把「为什么大」讲成了几何）：

> 「The output of LayerNorm $\frac{(x-\bar x)}{\sqrt d\sqrt{\sum_i (x_i-\bar x)^2}}\gamma+\beta$ is basically proportional to the square root of the hidden size of $x$, which is $\sqrt d=\sqrt{2560}\approx 50$ in CogView. If input values in some dimensions are obviously larger than the others — which is true for Transformers — output values in these dimensions will also be large ($10^1\sim10^2$). In the residual branch, these large values are magnified and be added back to the main branch, which aggravates this phenomenon in the next layer, and finally causes the value explosion in the deep layers.」

#### 2.4.3 深层失效 / 表征塌缩

**（补）两条量化的说法，都从 Lemma 2 + Lemma 3 直接推出来。**

(a) **相对贡献按 $1/\sqrt l$ 衰减。** 单个 sublayer 的输出范数 $\|F_l\| = \Theta(\sqrt d)$（Xiong 附录 C 的 $\mathbb E\|x^{4}\|^2=\tfrac d2$），而主干 $\|x_l\| = \Theta(\sqrt{ld})$，所以

$$
\frac{\|F_l(\mathrm{Norm}(x_l))\|}{\|x_l\|} = \Theta\!\left(\frac{\sqrt d}{\sqrt{ld}}\right) = \Theta\!\left(\frac{1}{\sqrt l}\right).
$$

第 100 层的子层想改变残差流的相对幅度，只有第 1 层的 1/10。

(b) **block 的雅可比趋近单位阵。** 对 $x_{l+1}=x_l+F_l(\mathrm{Norm}(x_l))$：

$$
\frac{\partial x_{l+1}}{\partial x_l} = I + J_{F_l}\cdot J_{\mathrm{Norm}}(x_l),
\qquad
\|J_{\mathrm{Norm}}(x_l)\|_2 = O\!\left(\frac{\sqrt d}{\|x_l\|_2}\right) = O\!\left(\frac{1}{\sqrt l}\right)
$$

（后一步用 Xiong Lemma 3 + Lemma 2）。所以深层的 block 在一阶意义上**越来越接近恒等映射**——前向传的是原样，反向传的也是原样，这个 block 学不到东西。这正是 "The Curse of Depth in LLMs"（arXiv:2502.05795）摘要里那句「its output variance exponentially grows with the model depth, which undesirably causes **the derivative of the deep Transformer blocks to be an identity matrix**」，它们的对策是 LayerNorm Scaling：把第 $l$ 层 LN 的输出按 $1/\sqrt l$ 缩放（**我只读了它的 abstract**，见 §8）。

(c) **论文里的直接证据（Peri-LN §5.4）**：用 angular distance 量层间表征的冗余度，30B token 训完后

> 「**Pre-LN produces markedly more redundant hidden states than the other variants** by the end of training. We attribute this effect to the exponential growth of the main residual path in Pre-LN, **which diminishes the relative contribution of individual sub-layers**.」（统计基于 RedPajama-Data-1T 的 256 条随机样本，Figure 9(a)）

Peri-LN 的对策是让 Output-LN 的可学 scale $\gamma$ 从 1 附近起步、随深度逐渐调整（Figure 9(b)）。

(d) **梯度分布（Peri-LN §5.2，1.5B，Figure 7）**：
- Post-LN：训练末期梯度沿反传方向**逐层衰减** → 浅层梯度消失；
- Pre-LN：初始化时梯度沿反传方向**逐层增大** → 早期爆炸；
- Peri-LN：初始化和训练结束时都保持逐层均匀、方差更小。

（注意 (d) 和 Xiong 2020 §3.4 的「Pre-LN 各层大致相同」并不矛盾：Xiong 量的是 $L$ 变化时**最后一层**的梯度，Peri-LN 量的是固定模型里**沿层号**的分布，且包含训练末期。）

#### 2.4.4 Proposition 3.1：massive activation 怎么变成梯度爆炸

Peri-LN §3.4，Appendix C 有正式版。记 $W^{(2)}$ 是 MLP 最后一个线性层的权重，$h := \mathrm{ReLU}(\tilde x W^{(1)}+b^{(1)})$。

**(1) Pre-LN（exploding gradient）**，操作序列 $\tilde x=\mathrm{Norm}(x),\ a=\mathrm{MLP}(\tilde x),\ o=x+a$（公式 (5)）：

$$
\left\|\frac{\partial \mathcal L(o)}{\partial W^{(2)}_{i,j}}\right\| \ \propto\ \|h_i\| \qquad \text{(公式 (6))}
$$

——**正比，没有上界**。一旦出现 massive activation（$\|h\|$ 很大），梯度直接跟着爆。

**(2) Peri-LN（self-regularizing gradient）**，序列 $\tilde x=\mathrm{Norm}(x),\ a=\mathrm{MLP}(\tilde x),\ \tilde a=\mathrm{Norm}(a),\ o=x+\tilde a$（公式 (7)）：

$$
\left\|\frac{\partial \mathcal L(o)}{\partial W^{(2)}_{i,j}}\right\| \ \le\ \frac{4\,\gamma\,\sqrt D\,\|h\|}{\|a\|} \qquad \text{(公式 (8))}
$$

——分母上多出来的 $\|a\|$ 就是 Output-LN 引入的**阻尼因子**。$\|h\|$ 变大时 $\|a\|$ 同步变大，比值被压住。**这条和 Lemma 3（$\|J_{\mathrm{LN}}\| = O(\sqrt d/\|x\|)$）是同一件事的两个方向：LN 的雅可比与输入范数成反比，放在主干上（Post-LN）会害你，放在分支出口（B 位置）正好救你。**

Peri-LN 用两个消融把因果坐实：
- **§6.1 权重衰减**：把 weight decay 从 0.033 提到 0.33（10×），能救活原本发散的那个 Pre-LN run（seed 4，Figure 10(b)）——但仍然打不平 Peri-LN 的性能。同样的提升对 Peri-LN 的方差曲线几乎没影响。
- **§6.2 初始化方差**：初始化方差越大 Pre-LN 的 massive activation 越严重，最大那档直接发散；Peri-LN 在同一范围内几乎不动（Figure 10(c)）。
- **§5.3 冻结 $\gamma$**：把 Output-LN 的可学 $\gamma$ 固定成 1（纯归一化，无 gain），仍然能抑制梯度尖峰、loss 也比只有 pre-norm 的低；让 $\gamma$ 可学再好一点点（Figure 8）。**说明收益主要来自「归一化」本身而不是多出来的参数。**

---

### 2.5 DeepNorm：把「模型更新量」限成常数

#### 2.5.1 诊断：真正的病因不是梯度爆炸，是 model update 爆炸

DeepNet §3 做了一个很干净的对照。造一个 **Post-LN-init**：架构和 Post-LN 完全一样，只把第 $l$ 层的权重按 $k_l = N-l+1$ 缩小（**缩浅层，不是缩深层**，和 Zhang 2019a 反着来），例如 FFN 的输出投影 $W^l_o \sim \mathcal N(0, \tfrac{1}{k_l^2 d'})$。

结果（Figure 3）：18L-18L 上 **Post-LN-init 收敛而 Post-LN 不收敛**，但 Post-LN-init 最后几层的梯度范数**反而更大**，而且从 6L-6L 到 24L-24L 都是如此。

> 「It concludes that **the exploding gradients in deep layers should not be the root cause of instability of Post-LN**, while the scale of model update tends to account for it.」

于是 DeepNet 定义 $\|\Delta F\| = \|F(x,\theta_i) - F(x,\theta_0)\|$ 并画出来（Figure 4(a)）：Post-LN 在训练最开始有一次**爆炸性更新**，之后几乎不再更新——「the model has been stuck in a spurious local optima」。

完整的因果链（§3 末，注意它把 Xiong 的 Lemma 3 直接搬来当第二环）：

> 「the instability starts from the **large model update** at the beginning of training. It renders the model **trapped in a bad local optima**, which in turn **increases the magnitude of inputs to each LN**. As training continues, [because $\|\partial\mathrm{LN}(x)/\partial x\| = O(\sqrt d/\|x\|)$] the **gradient through LN becomes increasingly small**, thus resulting in severe **gradient vanishing**. The vanishing gradients make it difficult to escape from the local optima, and further destabilize the optimization.」

Figure 4(b)(c) 给了实证：不带 warmup 或不带好初始化时，LN 的输入 $\|x\|$ 显著大于 $\sqrt d$（$d=512$）。

#### 2.5.2 DEEPNORM 的定义

§4.1：

$$
x_{l+1} = \mathrm{LN}\big(\alpha\, x_l + G_l(x_l, \theta_l)\big),
$$

$\alpha$ 是**常数**，$G_l$ 是第 $l$ 个子层（attention 或 FFN）。另外把残差分支内的权重按 $\beta$ 缩初始化。伪代码（Figure 2(a)）：

```python
def deepnorm(x):
    return LayerNorm(x * alpha + f(x))

def deepnorm_init(w):
    if w is ['ffn', 'v_proj', 'out_proj']:
        nn.init.xavier_normal_(w, gain=beta)
    elif w is ['q_proj', 'k_proj']:
        nn.init.xavier_normal_(w, gain=1)
```

**只缩 FFN、$W^V$、$W^O$，不缩 $W^Q,W^K$。** 理由是 Lemma 4.1。

#### 2.5.3 Lemma 4.1 与 Theorem 4.2

**Lemma 4.1**：给定 $X=(x_1,\dots,x_n)^{\mathsf T}\in\mathbb R^{n\times d}$，$\mathrm{var}(x_i)=1,\ \mathrm{mean}(x_i)=0$，任意 $q_i\in\mathbb R$，有

$$
\mathrm{softmax}(q_1,\dots,q_n)\,X \ \stackrel{\Theta}{=}\ x_i,
$$

其中 $\stackrel{\Theta}{=}$ 表示「量级相同」。换句话说 **$W^Q,W^K$ 只决定注意力权重的分布，不改变输出的幅度**：$\mathrm{Attn}(Q,K,V) \stackrel{\Theta}{=} VW^VW^O$。所以 $\alpha,\beta$ 的推导里只需要盯着 $v,w$（把 $W^V,W^O$ 退化成标量 $v,w$，同理 $\mathrm{FFN}(X)\stackrel{\Theta}{=} vwX$）。

**Theorem 4.2**（decoder-only / encoder-only 用的那条）：$N$ 层 DeepNet（$2N$ 个子层），

$$
\|\Delta F\| \ \le\ \sum_{i=1}^{2N} \frac{\sqrt{v_i^2 + w_i^2}}{\alpha}\,\|\theta_i^* - \theta_i\| .
$$

两个推论直接读出来：
- **vanilla Post-LN 是 $\alpha=1,\ v_l=w_l=1$ 的特例**（Xavier 初始化下），于是 $\|\Delta F\| = O(\sum_{i=1}^{2N}\|\theta_i^*-\theta_i\|)$——**每个子层的更新直接累加，随深度线性增长**。
- **warmup 和小初始化各压一半**：「Warm-ups can reduce the magnitude of the model update by decreasing $\|\theta_i^*-\theta_i\|$, while smaller initialization lowers $\sqrt{v_i^2+w_i^2}$.」这句把两条老经验统一在一个式子里。

**Theorem 4.3**（encoder-decoder，公式 (1)）多一项：

$$
\|\Delta F_{ed}\| \le \underbrace{\sum_{j=1}^{M}\frac{v_{d,3j-1}w_{d,3j-1}}{\alpha_d}}_{\text{cross-attention 把 encoder 的幅度带进 decoder}} \sum_{i=1}^{2N}\frac{\sqrt{v_{ei}^2+w_{ei}^2}}{\alpha_e}\|\theta_{ei}^*-\theta_{ei}\| \;+\; \sum_{j=1}^{3M}\frac{\sqrt{v_{dj}^2+w_{dj}^2}}{\alpha_d}\|\theta_{dj}^*-\theta_{dj}\| .
$$

vanilla 情形 $\|\Delta F_{ed}\| = O\big(M\sum_{i=1}^{2N}\|\Delta\theta_{ei}\| + \sum_{j=1}^{3M}\|\Delta\theta_{dj}\|\big)$——**前一项多了个 $M$ 因子，这解释了为什么 decoder 比 encoder 更不稳**（论文引 Liu 2020）。

#### 2.5.4 α、β 的取值表与推导

**目标（§4.3 GOAL）**：$\|\Delta F_{ed}\| = \Theta(\eta)$，即每步 SGD 之后模型输出的变化量与学习率同阶、**与深度无关**。

**decoder（encoder-decoder 架构）的推导（论文公式 (2)）**：SGD 下 $\|\theta^*_{di}-\theta_{di}\| = \eta\|\partial\mathcal L/\partial\theta_{di}\|$；用 Xiong 2020 的结论「Post-LN 会衰减反传误差信号」，所以 $\|\partial F/\partial\theta_{dj}\| \le \|\partial F/\partial\theta_{d,3M}\|$，再用 $\|\partial F/\partial\theta_{d,3M}\| \stackrel{\Theta}{=} \|\theta_{d,3M}\|/\alpha_d$ 和 $\|\partial\mathcal L/\partial F\| = O(1)$：

$$
\sum_{j=1}^{3M}\frac{\sqrt{v_{dj}^2+w_{dj}^2}}{\alpha_d}\|\theta_{dj}^*-\theta_{dj}\|
\ \le\ \eta\Big\|\frac{\partial\mathcal L}{\partial F}\Big\|\cdot\Big\|\frac{\partial F}{\partial \theta_{d,3M}}\Big\|\sum_{j=1}^{3M}\frac{\sqrt{v_{dj}^2+w_{dj}^2}}{\alpha_d}
\ \stackrel{\Theta}{=}\ 3\eta M\,\frac{v_d^2+w_d^2}{\alpha_d^2}.
$$

要让它是 $\Theta(\eta)$，只要 $\dfrac{M(v_d^2+w_d^2)}{\alpha_d^2} = \Theta(1)$。这个方程有无穷多解，论文「为了平衡残差连接和初始化两边的作用」选对称的一组：

$$
\alpha_d^2 = (3M)^{1/2},\qquad v_d^2 + w_d^2 = (3M)^{-1/2},\qquad v_d = w_d = \beta_d .
$$

**（补）从这组条件解出 β。** $\alpha_d = (3M)^{1/4}$ 显然。由 $2\beta_d^2 = (3M)^{-1/2}$：

$$
\beta_d^4 = \frac{(3M)^{-1}}{4} = \frac{1}{12M}
\quad\Longrightarrow\quad
\beta_d = (12M)^{-1/4}.
$$

对上论文的 $\alpha_d=(3M)^{1/4},\ \beta_d=(12M)^{-1/4}$。

**（补）decoder-only 与 encoder-only 同法。** decoder-only 每层 2 个子层（attn + FFN），共 $2M$ 个，把上式里的 $3M$ 换成 $2M$：

$$
\alpha = (2M)^{1/4},\qquad 2\beta^2 = (2M)^{-1/2}\ \Rightarrow\ \beta^4 = \frac{1}{8M}\ \Rightarrow\ \beta = (8M)^{-1/4}.
$$

正好是论文 Figure 2(b) 的值。encoder-only 把 $M$ 换成 $N$。

**Figure 2(b) 完整取值表**（$N$ 层 encoder，$M$ 层 decoder）：

| 架构 | encoder α | encoder β | decoder α | decoder β |
|---|---|---|---|---|
| **Encoder-only**（如 BERT） | $(2N)^{1/4}$ | $(8N)^{-1/4}$ | — | — |
| **Decoder-only**（如 GPT） | — | — | $(2M)^{1/4}$ | $(8M)^{-1/4}$ |
| **Encoder-decoder**（如 NMT、T5） | $0.81\,(N^4M)^{1/16}$ | $0.87\,(N^4M)^{-1/16}$ | $(3M)^{1/4}$ | $(12M)^{-1/4}$ |

encoder-decoder 那两个带小数系数的是论文附录 B 里为了同时压住 Theorem 4.3 第一项而解出来的，正文只给了结果。

**数量级感受（（补））**：decoder-only 100 层 → $M=100$，$\alpha = 200^{1/4}\approx 3.76$，$\beta = 800^{-1/4}\approx 0.188$。也就是主干信号被放大近 4 倍再进 LN，分支权重初始化只有 Xavier 的 1/5。

#### 2.5.5 效果

- **Figure 5**：64-128-2 的 tiny Transformer，深度 6L-6L 到 100L-100L，Post-LN 的 model update 随深度爆炸，DeepNet 几乎是常数。
- **Table 1（WMT-17 En-De）**：见 §4 数字表。核心是 100L-100L 只有 DeepNet 训得动且是最好的 28.9。**注意论文自己承认 Pre-LN 也能到 100L-100L**（27.4），只是比收敛了的 Post-LN 低 0.5–1.0 BLEU，论文推测原因是「gradients of Pre-LN at earlier layers tend to be larger than gradients at later layers (Shleifer et al., 2021)」——也就是 §2.4.3(d) 那个分布不均的问题。
- **深度 scaling law（Figure 8 + §6）**：多语言 NMT 上 BLEU 关于深度是对数增长，$L(d) = A\log(d)+B$。

---

### 2.6 Sandwich-LN 与 PB-Relax（CogView）

CogView §2.3。背景：**4B 参数的普通 Pre-LN Transformer 在 FP16 下 1000 个 iteration 之内就出 NaN**。DALL-E 的对策是「容忍」（per-resblock loss scaling + 32-bit 存 gains/biases/embeddings/unembeddings），CogView 的对策是「把值本身规整住」。

论文把不稳定分成两类：**overflow（表现为 NaN loss）** 和 **underflow（表现为 loss 发散）**。

#### 2.6.1 Sandwich-LN

放置：在 Pre-LN 的基础上，**在每个残差分支的末尾再加一个 LayerNorm**（= §2.2 里的 A+B）。原文：「We propose Sandwich LayerNorm, which also adds a LayerNorm at the end of each residual branch. Sandwich-LN ensures the scale of input values in each layer within a reasonable range」。

它防的是 §2.4.2 引用的那条「大值被残差分支放大 → 加回主干 → 下一层更大」的正反馈，也就是**主干上的数值爆炸（overflow）**。

代价：「experiments on training 500M model shows that its influence on convergence is **negligible**」——即基本不损收敛。

#### 2.6.2 PB-Relax（两个精度瓶颈）

Sandwich-LN 管主干，PB-Relax 管另外两处会 overflow 的算子：

1. **最后的 LayerNorm**：深层输出可以大到 $10^4\sim10^5$，算方差时溢出。利用 $\mathrm{LayerNorm}(x)=\mathrm{LayerNorm}(x/\max(x))$，**先除以最大值再算**。脚注 4 提醒：不能直接除一个大常数，早期会 underflow。
2. **attention 分数**：$Q^{\mathsf T}K/\sqrt d$ 可能远大于输入元素。先把计算顺序改成 $Q^{\mathsf T}(K/\sqrt d)$ 缓解；要彻底消除则用（公式 (4)）
   $$
   \mathrm{softmax}\!\left(\frac{Q^{\mathsf T}K}{\sqrt d}\right) = \mathrm{softmax}\!\left(\left(\frac{Q^{\mathsf T}}{\alpha\sqrt d}K - \max\Big(\frac{Q^{\mathsf T}}{\alpha\sqrt d}K\Big)\right)\times \alpha\right),\qquad \alpha = 32 .
   $$
   脚注 5：「The max must be at least head-wise, because the values vary greatly in different heads.」
   **（补）这就是「先缩小 $\alpha$ 倍再减最大值再乘回 $\alpha$」：减最大值那一步在缩小后的尺度上做，中间量的绝对值被压了 32 倍，不会碰 FP16 的 65504 上限；数学上因为 softmax 对平移不变、这里又把 $\alpha$ 乘回去，结果不变。**
3. **Shrink embedding gradient**：token embedding 的梯度显著大于其他参数，把它缩 $\alpha=0.1$（`emb = emb*alpha + emb.detach()*(1-alpha)`）以抬高动态 loss scale、防 underflow。

Toy 实验（Figure 4(b)）的构造值得记：**64 层、hidden 1024、大学习率（0.1 或 0.01）、小 batch（4）** 就能复现值爆炸。「Trainings without Sandwich-LN overflow in main branch; trainings without PB-relax overflow in attention; **Only the training with both can continue.**」——两个补丁堵的是不同的洞。

论文的推广证据：PB-Relax 也用在了 10B 参数的 GLM 上消除 overflow；PB-Relax + Sandwich-LN 一起稳住了 4B 的 CogView 和 8.3B 的 CogView-large。

---

### 2.7 Peri-LN 与 reordered norm：现代实践

#### 2.7.1 Peri-LN 的完整定义（Peri-LN §3.3）

三步（论文的编号）：

1. （可选）**Initial Embedding Normalization**：$y_0 = \mathrm{Norm}(x_0)$，$x_0$ 是 embedding 层输出。
2. **Input- & Output-Normalization per Layer**（公式 (3)）：
   $$
   y_l = x_l + \mathrm{Norm}\big(\mathrm{Module}(\mathrm{Norm}(x_l))\big).
   $$
3. **Final Embedding Normalization**：$y_L = \mathrm{Norm}(x_L)$。

「This design unifies pre- and output-normalization to **regulate variance from both ends**.」

#### 2.7.2 Gemma 2：真正的 A+B

论文 §2「Post-norm and pre-norm with RMSNorm」：

> 「To stabilize training, we use RMSNorm (Zhang and Sennrich, 2019) to normalize **the input and output** of each transformer sub-layer, the attention layer, and the feedforward layer.」

Table 1 里 2B/9B/27B 三档都是 `Pre-norm: yes` / `Post-norm: yes`。**注意 Gemma 2 表里的 "Post-norm" 指的是 B 位置（分支出口），不是 Post-LN 的 C 位置**——代码可以证实（§3.2）。

Gemma 2 还叠了第二层保险，**logit soft-capping**：

$$
\text{logits} \leftarrow \text{soft\_cap}\cdot\tanh(\text{logits}/\text{soft\_cap}),
$$

self-attention 层 `soft_cap = 50.0`，最后一层（输出 logit）`soft_cap = 30.0`。**这是把 §2.8 的 QK-Norm 和 §2.9 的 z-loss 换成了一个硬性的 tanh 截断**——同样是给两个 softmax 的输入设上界，只不过是确定性的而非正则化的。

embedding 端 Gemma 不是做 Norm 而是做**缩放**：`embed_scale = hidden_size ** 0.5`（见 §3.2 代码）。

#### 2.7.3 OLMo 2：只有 B（reordered norm），不是 Peri-LN

§3.3.2 给的对照表（原文）：

| OLMo-0424（Pre-LN） | OLMo 2（reordered） |
|---|---|
| $h := x + \mathrm{Attention}(\mathrm{LN}(x))$ | $h := x + \mathrm{RMSNorm}(\mathrm{Attention}(x))$ |
| $h_{\text{out}} := h + \mathrm{MLP}(\mathrm{LN}(h))$ | $h_{\text{out}} := h + \mathrm{RMSNorm}(\mathrm{MLP}(h))$ |

Table 1「Layer Norm Applied to」这一行写得更直白：OLMo 1 / OLMo-0424 是 **Inputs**，OLMo 2 是 **Outputs**。**没有 pre-norm。**

血统：「Liu et al. (2021) first introduced the idea of reordering layer norm. It was subsequently picked up by Chameleon Team (2024).」即 Swin Transformer V2 的 res-post-norm。

**Swin V2 §3.1 的原话**（WebFetch 取自 arXiv HTML v2）：「the output of each residual block is normalized before merging back into the main branch, and **the amplitude of the main branch does not accumulate when the layer goes deeper**」；对最大的模型还「an additional layer normalization layer on the main branch **every 6 Transformer blocks**」（这是一个混合方案：B 位置为主，每 6 层补一个 C 位置）。

**关键消融（OLMo 2 §3.3.2 + Figure 7）**：

> 「**In isolation, neither of these changes yield good results, but together they improve both the growth and the spikiness of the L2 norm of the gradient.**」
> 「These changes reduce the **spike score** of the gradients **from 0.108 to 0.069** when applied together.」

即 **reordered norm 和 QK-norm 必须一起上**。spike score 的定义（§3.2）：「the percentage of values in a time series that are at least **seven standard deviations** away from a rolling average of the last **1,000** values」。

#### 2.7.4 Chameleon：7B 和 34B 用了不同的药

（WebFetch `https://arxiv.org/html/2405.09818v1` §2.2）

- **Chameleon-7B**：QK-Norm **+ dropout 0.1**。
- **Chameleon-34B**：QK-Norm **+ norm-reordering，不用 dropout**（dropout 与 reordering 冲突）。34B 的公式与 OLMo 2 完全一致：
  $$
  h = x + \text{attention\_norm}(\text{attention}(x)),\qquad \text{output} = h + \text{ffn\_norm}(\text{feed\_forward}(h)).
  $$
  论文明确把它对照 Llama-2 的 $h = x + \text{attention}(\text{attention\_norm}(x))$。
- QK-Norm 的作用被一句话概括：「QK-Norm **directly controls the norm growth of input to the softmax** by applying layer norm to the query and key vectors within the attention.」


---

### 2.8 QK-Norm：attention logit growth → entropy collapse → 发散

#### 2.8.1 现象

**ViT-22B §2 + 附录 B**（这是 QK-Norm 在大模型上的经典出处）：

> 「In scaling ViT beyond prior works, we observed divergent training loss after a few thousand steps. In particular, this instability was observed for models with around **8B parameters**. It was caused by **extremely large values in attention logits**, which lead to (almost one-hot) attention weights with **near-zero entropy**.」
> 附录 B：「Initially, the loss would decrease as normal, but **within 2000 steps** the loss steadily increased. ... Without normalization, attention logits quickly grow to **over 50000 in magnitude**, resulting in one-hot attention weights after the softmax, and subsequently unstable training losses and gradients.」

ViT 原来的应付办法是**随模型变大就调小学习率**（1e-3 → ViT-H 的 4e-4）；加了 QK-Norm 之后 1e-3 一路不用降（附录 B、Figure 11）。

#### 2.8.2 机制链条（（补）把三篇拼起来）

**第一步：logit 对参数范数是二次的。**

$$
z_{ij} = \frac{\langle q_i, k_j\rangle}{\sqrt{d_h}} = \frac{x_i^{\mathsf T} W^Q (W^K)^{\mathsf T} x_j}{\sqrt{d_h}}
\quad\Longrightarrow\quad
|z_{ij}| \le \frac{\|x_i\|_2\,\|x_j\|_2\,\big\|W^Q (W^K)^{\mathsf T}\big\|_2}{\sqrt{d_h}} .
$$

Wortsman §3.1.1 的原话：「Our results in Appendix Figure E.1 suggest that attention logit growth is due to **growth in the queries and keys, not due to an increase in their alignment**. Instead, we hypothesize this instability could result from the **quadratic dependence of attention logits on parameter norms**.」

（（补）为什么参数范数会长：Adam 类优化器每步对每个元素推进约 $\eta$，$\|W\|_2$ 大致线性增长，于是 $\|W^Q(W^K)^{\mathsf T}\|_2$ 二次增长；Pre-LN 下 $\|x\|$ 又随深度线性增长（§2.4），两个因素叠乘。这也解释了为什么 Muon 更容易触发——它的更新是正交化过的，所有奇异方向等距推进，谱范数长得比 Adam 更快，见 §6 与 deepseek-v4-06-muon.mdx。）

**第二步：softmax 饱和。** Henry 2020 §3 的例子最直观：

$$
\mathrm{softmax}([760, 752, 750]) = \mathrm{softmax}([12,4,2]) = [0.99962,\ 0.00034,\ 0.00005].
$$

> 「Since the dot product is **unbounded**, differences between elements that may be insignificantly small on a relative basis can **silence all other signals** in the attention weights applied to $V$.」

**第三步：熵塌缩，且是指数快的。** σReparam §3.1 定义 $\mathrm{Ent}(A_i) = -\sum_j A_{ij}\log A_{ij}$，$\mathrm{Ent}(A)=\frac1T\sum_i \mathrm{Ent}(A_i)$，并给出 **Theorem 3.1（attention entropy lower bound）**：令 $\sigma = \|W_K W_Q^{\mathsf T}\|_2$，$\sigma_x = \|XX^{\mathsf T}\|_2$，$\boldsymbol\sigma = \sigma\sigma_x$，$\beta = \exp\big(-\boldsymbol\sigma\sqrt{\tfrac{T}{T-1}}\big)$，则

$$
\mathrm{Ent}(A_i) \ \ge\ \log\big(1+(T-1)\beta\big) + \frac{\boldsymbol\sigma\sqrt{T(T-1)}\,\beta}{1+(T-1)\beta},
$$

且存在 $X, W_K, W_Q$ 使这个下界取到（tight）。「for large $\sigma, T$, the minimum attainable entropy behaves like $\Omega(T\boldsymbol\sigma e^{-\boldsymbol\sigma})$, hence **decreasing exponentially fast** with $\boldsymbol\sigma$。」

**（补）注意这是「下界」，说的是「熵最低能低到多少」而不是「熵一定会低」**——它给出的是「一旦谱范数涨上去，熵塌缩就成为可能且几乎不可避免地被优化器找到」这层意思。σReparam 论文另有一组因果实验（§3.1 + 附录 B）：直接改 softmax 温度**强行**制造熵塌缩，warmup 期间干预会让训练失稳，warmup 之后干预则能恢复（Figure 2）。

**第四步：梯度出问题。** （（补））softmax 的雅可比是 $\mathrm{diag}(p) - pp^{\mathsf T}$；$p$ 趋近 one-hot 时它趋近 0，q/k 分支收不到梯度。σReparam §2 特别澄清这**不同于 rank collapse**：「Entropy collapse ... characterizes a different failure pattern, where the attention matrix remains **high rank**, and it tends to introduce **high gradient norms** rather than vanishing gradients」。所以两种说法（梯度消失 / 梯度爆炸）在不同论文里都出现过，取决于看哪一部分参数：q/k 那条路梯度趋零，整体 loss 曲线上看到的是尖峰和发散。

#### 2.8.3 QK-Norm 怎么修：在哪一步、对哪个维度

**ViT-22B 版（LayerNorm 版）**，§2：

$$
\mathrm{softmax}\left[\frac{1}{\sqrt d}\,\mathrm{LN}(XW^Q)\big(\mathrm{LN}(XW^K)\big)^{\mathsf T}\right].
$$

**Henry 2020 版（ℓ2 版，更早，2020-10）**，公式 (2)(5)：

$$
\hat q_i = \frac{q_i}{\|q_i\|},\qquad
\mathrm{softmax}\big(g\cdot \hat Q\hat K^{\mathsf T}\big)V,
$$

**ℓ2 归一化沿 head 维度**（论文强调：「it does so along the **head dimension** (which is the same dimension as the embedding dimension, but **after** multihead attention has split its input into separate heads)」）。这样 $\hat Q\hat K^{\mathsf T}$ 的每个元素就是**余弦相似度**，天然落在 $[-1,1]$。

但余弦有反向的问题：「cosine similarities are bounded by $[-1,1]$ which creates the opposite problem as input to softmax – the differences between values are **too small** for softmax to let the model effectively ignore connections」。所以要乘回一个可学标量 $g$，**不再除 $\sqrt d$**，初始化按（公式 (3)）

$$
g_0 = \log_2(L^2 - L),
$$

$L$ 是训练数据（源+目标）序列长度的 97.5 分位数。（（补）直觉：$L^2-L$ 是一行 attention 里的非对角元素个数，$\log_2$ 之后大约是「要把一个元素从均匀分布里区分出来所需的 logit 差」的量级。）

**（补）为什么归一化能锁死上界。** 做完 per-head RMSNorm/LayerNorm 后 $\|\hat q_i\|_2 = \sqrt{d_h}\cdot\gamma$（$\gamma$ 是 gain），于是

$$
|z_{ij}| = \frac{|\langle \hat q_i,\hat k_j\rangle|}{\sqrt{d_h}} \le \frac{\|\hat q_i\|\|\hat k_j\|}{\sqrt{d_h}} = \gamma_q\gamma_k\sqrt{d_h}.
$$

**上界里完全不含 $W^Q, W^K$。** 无论优化器把这两个矩阵推多大，logit 都不会爆。这和 §2.1.3 RMSNorm 的「梯度与权重缩放负相关，充当隐式学习率自适应」是同一件事。DeepSeek-V4 §2.4 用的正是这个论证（见 §6）。

**维度选择上有一条实测结论（Wortsman §3.2.5）**：

> 「We try applying qk-layernorm **across the whole model dimension** instead of **individually per-head with shared parameters**. As illustrated in Appendix Figure E.8, **the latter performs better**. We use per-head qk-layernorm as the default in all other experiments.」

即 **per-head（在 $d_h$ 上归一化，参数跨头共享）优于在整个 $n_h\cdot d_h$ 上归一化**。Megatron、Gemma 3、Qwen 3 都是 per-head；HF 的 OLMo 2 实现是整投影维（见 §3.3、§5）。

**施加位置**：在 qkv 投影之后、**RoPE 之前**、$QK^{\mathsf T}$ 之前。torchtitan 的注释写得最清楚：`# Optional QK normalization (before RoPE, per Qwen3)`。（（补）为什么在 RoPE 之前：RoPE 是正交变换，$\|R_t q\| = \|q\|$，所以放前放后对范数上界没影响；但放在 RoPE 之后会把「归一化」和「旋转」两个 kernel 的顺序打乱，且部分 RoPE（只旋转一部分维度）时逐头归一化会跨越 rope/nope 边界，语义变了。实现上统一放在前面。）

#### 2.8.4 Wortsman 的小规模代理实验（本节最有用的一组结论）

设置（§2.1）：GPT-2 风格 decoder-only、Flax、bf16、TPU；AdamW $\beta=(0.9,0.95)$、$\epsilon=$1e-8、grad clip 1.0；默认 warmup 5e3 步、总 1e5 步、cosine 衰减；independent weight decay 1e-4；**默认就带 z-loss 1e-4 和 qk-layernorm**；pre-norm；无 bias；RoPE；C4；batch 256 × 512 token。参数量口径排除 embedding 和 head。

**LR sensitivity 的定义（§2.2）**：$\mathbb E_{\eta\in[a,b]}\big[\min(\ell(\mathcal A(\eta)),\ \ell_0) - \ell^*\big]$，扫 $\{3e{-}4, 1e{-}3, 3e{-}3, 1e{-}2, 3e{-}2, 1e{-}1, 3e{-}1\}$ 共三个数量级。

结论：

1. **小模型也会犯这个病。**「we find that models need not be large to exhibit instability related to attention logit growth」。**Without qk-layernorm, the learning rate at which models diverge becomes smaller with increasing model size.**
2. **highlight：qk-layernorm 让 1.2B 模型在 LR = 0.3 下训得动。**（Figure 1 是跨三个数量级 LR 的对照。）
3. 无论有没有 qk-layernorm，LR sensitivity 都随规模上升——qk-layernorm 是把曲线整体压低，不是抹平。
4. **1e4 是个阈值（§3.3）**：「We first noticed that **all points with attention logits above 1e4 diverged**.」用 block 0、第 2e3 步的最大 logit 对模型规模做二次拟合，外推预测「4.8B 模型在 LR 1e-2 会不稳」，**然后真的训了一个 4.8B 验证，确实发散**，而且拟合值和实测最大 logit 也对得上。
5. **把 $\kappa$ 直接移植进去的对照（Figure 10）**：在 10M 模型里让 q、k 过 $g(z)=\sqrt\kappa\cdot z/\sqrt{\mathbb E_i[z_i^2]}$ 强行把最大 logit 定在 $\kappa$。**$\kappa\approx$ 1e3 开始 loss 变差，$\kappa=$ 1e4 时 loss 已经超过一个零层 bigram 模型。** 这条把「1e4 是坏的」从相关性推到了因果性。
6. **不是 softmax 的锅（§3.2.5）**：「the logit growth instability is **not due to the softmax** in the self-attention layer, as it still occurs with a pointwise variant of attention (Appendix Figure E.11)。」——病在 logit 的增长，不在 softmax 这个函数。
7. **warmup 仍然有用（§3.2.1）**：即使全部模型都带 qk-layernorm，更长的 warmup 仍降低 LR sensitivity，大模型在 LR 3e-1 下不长 warmup 就不稳。

---

### 2.9 output logit divergence 与 z-loss（以及它和 MoE router z-loss 的关系）

#### 2.9.1 这是另一种病，发生在训练末期

Wortsman §3.1.2：设输出 logit 为 $y$，$p_i = e^{y_i}/Z$，$Z=\sum_j e^{y_j}$。

> 「This instability occurs when the **logits diverge and become very negative**, as illustrated in Figure 4 for a **2.4M parameter model at learning rate 0.1**. **In contrast to the attention logit growth instability, this divergence occurs towards the end of training.**」
> 「we find that instability related to output logit divergence occurs in models with **no weight decay regardless of scale**, and z-loss resolves this instability. Weight decay also mitigates this instability for the larger models we test.」

注意两点对比：**attention logit 是变大、发生在早期；output logit 是整体漂向很负、发生在末期。** 两者都是「softmax 的输入没有被任何东西钉住」的后果，但方向和时机相反。

#### 2.9.2 z-loss

PaLM（训练设置一节）：

> 「We additionally use an auxiliary loss of **z loss = $10^{-4}\cdot\log^2 Z$** to encourage the softmax normalizer $\log(Z)$ to be close to 0, which we found increases the stability of training.」

OLMo 2 §3.3.3：加 $10^{-4}\cdot\log^2 Z$，$Z$ 是「the denominator in the softmax over the logits」。（**但 Table 1 写的是 $10^{-5}$，见 §8 待确认。**）

**（补）它到底做了什么。** 对 $\mathcal L_z = (\log Z)^2$ 求导：

$$
\frac{\partial \mathcal L_z}{\partial y_i} = 2\log Z\cdot\frac{e^{y_i}}{Z} = 2\,(\log Z)\,p_i .
$$

三条性质直接读出来：
1. **它只惩罚 logit 的「共同水平」，不动 logit 之间的差。** 给所有 $y_i$ 加同一个常数 $c$，$\log Z \to \log Z + c$，而 $p$ 不变。所以 z-loss 是沿着 softmax 的**平移不变方向**施加的一个二次势阱，交叉熵在这个方向上完全没有梯度——**z-loss 恰好补上了交叉熵管不到的那一个自由度。**
2. 梯度按 $p_i$ 分配，概率大的类被拉得多；不改变 argmax。
3. $\log Z \approx 0$ 意味着 $Z\approx 1$，即 logits 的量级被压在 0 附近。

**为什么「压小绝对值」本身有价值**——ST-MoE §3.4 给了最完整的论证（图 2 那张表）：

> 「Numbers in any range of two consecutive powers of 2 ... are represented by a fixed number of mantissa bits (7 for bfloat16, 23 for float32). As a result, (1) **bfloat16 will have about 65,536× as large roundoff errors as float32** and (2) **larger numbers have larger roundoff errors**.」
> 「The router z-loss encourages the absolute magnitude of numbers to be small, which doesn't hinder model performance and reduces roundoff errors. The router z-loss is **most effective into functions where larger errors can drastically change the relative output (e.g. exponential and sinusoidal functions)**.」

具体的 roundoff 表（ST-MoE Figure 2）：数在 $[2,4)$ 时 bf16 误差 0.01563 / fp32 2.34e-7；在 $[1024,2048)$ 时 bf16 8.0 / fp32 1.2e-4；在 $[2^{30},2^{31})$ 时 bf16 8.29e6 / fp32 128。

#### 2.9.3 和 MoE router z-loss 是同一个想法

**这是本篇要点明的一条连线，而且有直接的出处。** ST-MoE §3 说得很清楚：

> 「we conclude with our recommendation: a new auxiliary loss, the **router z-loss** ... **This is an adaptation of the z-loss used for final softmax logits in the Mesh Tensorflow codebase (Shazeer et al., 2018).**」

router z-loss 的形式（ST-MoE 公式 (5)）：

$$
\mathcal L_z(x) = \frac{1}{B}\sum_{i=1}^{B}\left(\log\sum_{j=1}^{N} e^{x^{(i)}_j}\right)^2,
$$

$B$ 是 token 数，$N$ 是 expert 数，$x\in\mathbb R^{B\times N}$ 是**进 router 的 logits**。总损失（公式 (6)）$\mathcal L_{tot} = \mathcal L_{CE} + c_B\mathcal L_B + c_z\mathcal L_Z$，$c_z = 0.001$。

**所以三者是同一个模具的三次浇筑：**

| 应用 | 被约束的 softmax | 系数 | 出处 |
|---|---|---|---|
| output logit z-loss | 词表上的 softmax（$Z = \sum_{\text{vocab}} e^{y_j}$） | 1e-4 | Mesh TF → PaLM → Wortsman → OLMo 2 |
| **router z-loss** | expert 上的 softmax（$Z = \sum_{\text{experts}} e^{x_j}$） | 1e-3 | ST-MoE 公式 (5)，Megatron `moe_z_loss_coeff` |
| attention logit z-loss | 序列上的 softmax | — | **ST-MoE 脚注 4**：「We also experimented with adding z-losses onto the attention logits which also improves model instability without hurting model quality.」 |

第三行是这条线索上最有意思的一格：**给 attention logit 加 z-loss，是 QK-Norm 的「软」替代品**——QK-Norm 是结构性地把上界钉死，z-loss 是用一个正则项把它拉回来。ST-MoE 只在脚注里提了一句、没给数字。

**为什么 sparse 模型对这个更敏感**（ST-MoE §3.4）：「Sparse expert models are sensitive to roundoff errors because they have **more exponential functions due to the routers**.」而且 top-2 路由的相对阈值（「a token is only routed to its second place expert if the gating probability for the second expert is 1/5 as large as that of the first」）让 roundoff 直接改变路由决策。

Table 4 的对照（FLOP-matched T5-XL、32 experts、mC4）：baseline 4/6 稳定、质量 -1.755；update clipping (0.1) 3/3 稳定但质量崩到 **-4.206**；router z-loss 3/3 稳定且质量 **-1.741**（略好于 baseline）。

---

### 2.10 谱系表：放置方案 × 采用它的模型

（位置记号沿用 §2.2 的 A/B/C。「出处」列是**能直接指到的一手证据**。）

| 方案 | 位置 | 代表模型 | 出处 |
|---|---|---|---|
| **Post-LN** | C | 原始 Transformer | Vaswani 2017 §3.1：「the output of each sub-layer is **LayerNorm(x + Sublayer(x))**」 |
| | | BERT | Xiong 2020 §4.1 把 BERT 当 Post-LN 基线，用 10k warmup + lr 1e-4 |
| **Pre-LN** | A + final LN | GPT-2 | 官方 `src/model.py::block`：`attn(norm(x,'ln_1'),...)`、`mlp(norm(x,'ln_2'),...)`，模型末尾 `h = norm(h,'ln_f')` |
| | | Llama / Llama 2 / Llama 3 及绝大多数开源 LLM | HF `modeling_llama.py::LlamaDecoderLayer.forward`（见 §3.1）；Peri-LN §3.1 直接把 Pre-LN 归给 Dubey et al. 2024（Llama 3） |
| | | 早期 Pre-LN 系统 | Xiong 2020 §3.3 列了 Vaswani 2018（tensor2tensor）、Klein 2018（OpenNMT）、Liu 2019b；Wang 2019 最早报告深度增加时 Pre-LN 更好 |
| **DeepNorm** | C + α/β | DeepNet 1000 层 NMT | DeepNet §4.1、Figure 2 |
| **Sandwich-LN** | A + B | CogView (4B)、CogView-large (8.3B) | CogView §2.3、Figure 4(a) |
| **res-post-norm / reordered** | B | Swin Transformer V2 (3B, 1536²) | Swin V2 §3.1（+ 每 6 个 block 一个主干 LN） |
| | B | Chameleon-34B | arXiv 2405.09818 §2.2 |
| | B | OLMo 2 (7B/13B/32B) | OLMo 2 §3.3.2 + Table 1「Layer Norm Applied to: Outputs」 |
| **Peri-LN** | A + B（+ embedding/final） | Gemma 2 (2B/9B/27B) | Gemma 2 §2「normalize the **input and output** of each transformer sub-layer」+ Table 1 的 Pre-norm/Post-norm 双 yes |
| | | Gemma 3 | HF `modeling_gemma3.py::Gemma3DecoderLayer` 四个 RMSNorm（见 §3.2） |
| | | Peri-LN 论文自训的 400M/1.5B/3.2B | Peri-LN §3.3 公式 (3)、§4.1 |
| **QK-Norm** | q/k 上 | ViT-22B | §2「QK Normalization」+ 附录 B |
| | | （更早）低资源 NMT | Henry 2020 公式 (2)(5) |
| | | Chameleon 7B & 34B | 2405.09818 §2.2 |
| | | OLMo 2 | §3.3.2 + Table 1「QKV Normalization: QK-Norm」（OLMo-0424 是 "Clip to 8"） |
| | | Qwen 3 / Gemma 3 / DeepSeek-V4 / Kimi K3 | torchtitan `models/qwen3/__init__.py`；HF `modeling_gemma3.py`；见 §6 的模型专栏文章 |
| **z-loss（输出 logit）** | — | PaLM、Chameleon、OLMo 2、Wortsman 的全部实验 | PaLM 训练设置；OLMo 2 §3.3.3；Wortsman §2.1 |
| **router z-loss** | — | ST-MoE-32B 及后续 MoE | ST-MoE 公式 (5)、Megatron `moe_utils.py::z_loss_func` |
| **logit soft-cap（tanh）** | — | Gemma 2（attn 50.0，final 30.0） | Gemma 2 §2「Logit soft-capping」 |
| **σReparam（谱归一化）** | 权重上 | ViT/语音/语言的对照实验 | σReparam 公式 (2) |

---

## 3. 代码落点

### 3.1 Pre-LN 的标准写法：HF `LlamaDecoderLayer`

仓库 `huggingface/transformers`，版本 `5.17.0.dev0`，文件 `src/transformers/models/llama/modeling_llama.py`。

`LlamaRMSNorm`（L53–L67）——注意 **fp32 upcast**，这是所有 norm 实现的共同点，因为 `pow(2).mean()` 在 bf16 下会丢精度：

```python
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
```

`LlamaDecoderLayer.forward`（L305–L324，删去 attention 的参数传递）：

```python
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)         # A 位置
        hidden_states, _ = self.self_attn(hidden_states=hidden_states, ...)
        hidden_states = residual + hidden_states                     # 主干裸加

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states) # 名字骗人：这是 MLP 的 A 位置
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states                     # 主干裸加
```

**命名陷阱（很重要，见 §5）**：Llama 里的 `post_attention_layernorm` 意思是「在 attention **子层之后**」，但它作用在 **MLP 的输入**上，是 MLP 的 pre-norm（A 位置）。Gemma 2 里同名的模块含义完全不同。

### 3.2 Peri-LN 的标准写法：HF `Gemma2DecoderLayer`

文件 `src/transformers/models/gemma2/modeling_gemma2.py`，`Gemma2DecoderLayer.__init__`（L298–L302）建了**四个** RMSNorm：

```python
        self.input_layernorm            = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm   = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm  = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

`forward`（L313–L334）：

```python
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)              # A（attn）
        hidden_states, _ = self.self_attn(hidden_states=hidden_states, ...)
        hidden_states = self.post_attention_layernorm(hidden_states)     # B（attn 分支出口）
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)    # A（MLP）
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)   # B（MLP 分支出口）
        hidden_states = residual + hidden_states
```

**逐字对上 Peri-LN 公式 (3)**：$y_l = x_l + \mathrm{Norm}(\mathrm{Module}(\mathrm{Norm}(x_l)))$，两个 sublayer 各一份。

两个 Gemma 特有的实现细节：

1. `Gemma2RMSNorm`（L49–L63）的 gain 是 **zero-init 的 unit-offset**：
```python
        self.weight = nn.Parameter(torch.zeros(dim))
        ...
        output = self._norm(x.float())
        # Llama does x.to(float16) * w whilst Gemma2 is (x * w).to(float16)
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)
```
   即实际增益是 $1 + w$，$w$ 初始化为 0。等价于 Llama 的 `ones` 初始化，但**权重衰减把 $w$ 往 0 拉时，增益是往 1 拉而不是往 0 拉**——这在 §2.4.4/§5.3 里 Peri-LN 讨论 $\gamma$ 时是同一个语义（$\gamma$ 从 1 起步）。
2. embedding 端不做 Norm 而是**乘 $\sqrt{d}$**（L387–L388 + `Gemma2TextScaledWordEmbedding.forward`）：
```python
        self.embed_tokens = Gemma2TextScaledWordEmbedding(
            config.vocab_size, config.hidden_size, self.padding_idx,
            embed_scale=self.config.hidden_size**0.5)
```
   这是 Peri-LN 论文「(Optional) Initial Embedding Normalization」那一步的 Gemma 变体：不是归一化，是把 embedding 的尺度校到和 LN 输出的 $\sqrt d$ 同阶。

Gemma 3 完全一样：`models/gemma3/modeling_gemma3.py::Gemma3DecoderLayer.__init__`（L394–L397）同样四个 `Gemma3RMSNorm`。

### 3.3 reordered norm + QK-Norm：HF `Olmo2*`

文件 `src/transformers/models/olmo2/modeling_olmo2.py`。

`Olmo2DecoderLayer.__init__`（L292–L293）**只有两个** norm，**没有 input_layernorm**：

```python
        self.post_attention_layernorm   = Olmo2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = Olmo2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

`forward`（L305–L322）：

```python
        residual = hidden_states
        hidden_states, _ = self.self_attn(hidden_states=hidden_states, ...)   # 直接吃裸的 x
        hidden_states = self.post_attention_layernorm(hidden_states)          # B
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(hidden_states)                               # 直接吃裸的 h
        hidden_states = self.post_feedforward_layernorm(hidden_states)        # B
        hidden_states = residual + hidden_states
```

模型末尾仍有 final norm：`Olmo2Model` L356 `self.norm = Olmo2RMSNorm(...)`，L412 `hidden_states = self.norm(hidden_states)`。

QK-Norm 在 `Olmo2Attention.__init__`（L221–L222）与 `forward`（L235–L236）：

```python
        self.q_norm = Olmo2RMSNorm(config.num_attention_heads * self.head_dim, config.rms_norm_eps)
        self.k_norm = Olmo2RMSNorm(config.num_key_value_heads * self.head_dim, config.rms_norm_eps)
        ...
        query_states = self.q_norm(self.q_proj(hidden_states))
        key_states   = self.k_norm(self.k_proj(hidden_states))
```

**注意归一化维度是 `num_heads * head_dim`，也就是整条投影、跨所有头一起归一化**，而不是 per-head。这与 Wortsman §3.2.5「per-head 更好」的结论不一致，也与 Megatron/Gemma 3/Qwen 3 的实现不同（见 §5、§8）。另外它在 `.view(hidden_shape)` 拆头**之前**做，顺序是 proj → norm → 拆头 → RoPE。

### 3.4 Megatron-LM 的 `--qk-layernorm`

仓库 `NVIDIA/Megatron-LM`（本地 clone）。

**配置**（`megatron/core/transformer/transformer_config.py` L270–L288）：

```python
    normalization: Literal['LayerNorm', 'RMSNorm'] = "LayerNorm"
    qk_layernorm: bool = False
    """Whether to apply `normalization` type of normalization to the query and key embeddings."""
    qk_l2_norm: bool = False
    """Whether to apply llama 4-style qk L2 norm."""
    qk_clip: bool = False
    """Whether to clip the query and key weights. Needed for Muon MLA Model training."""
    qk_clip_alpha: float = 0.5
    qk_clip_threshold: float = 100
```

**模块选择**（`megatron/core/transformer/attention.py`，`SelfAttention.__init__` L1750–L1758）：

```python
        # Resolve which norm class to use for Q and K.
        if self.config.qk_l2_norm:
            q_norm_cls = submodules.q_layernorm or L2Norm
            k_norm_cls = submodules.k_layernorm or L2Norm
        elif self.config.qk_layernorm:
            q_norm_cls = submodules.q_layernorm or TENorm   # TransformerEngine 的融合 norm
            k_norm_cls = submodules.k_layernorm or TENorm
```

**归一化维度**（同文件 L1777–L1794）——**per-head**：

```python
        self.q_layernorm = (
            q_norm_cls(
                hidden_size=self.hidden_size_per_attention_head,   # ← 每头 head_dim
                config=self.config,
                eps=self.config.layernorm_epsilon,
            ) if q_norm_cls is not None else None
        )
```

**施加点**（`get_query_key_value_tensors`，L1960–L1979）：在 qkv split、query reshape 成 `[sq, b, np, hn]`、TP 分片索引之后：

```python
        query = query.reshape(query.size(0), query.size(1), -1, self.hidden_size_per_attention_head)
        ...
        if self.q_layernorm is not None:
            query = apply_module(self.q_layernorm)(query)
        if self.k_layernorm is not None:
            key = apply_module(self.k_layernorm)(key)
```

RoPE 在 `Attention.forward` 里更靠后才施加，所以 **Megatron 也是 norm → RoPE**。另外 L1396–L1406 有一条工程上的坑：融合 qkv+RoPE 的 kernel（`fused_single_qkv_rope`）要求 `q_layernorm`/`k_layernorm` 是 `None` 或 `IdentityOp`，**开了 QK-Norm 就用不了这个融合 kernel**。

**QK-Clip（Muon 的事后修正，作为 QK-Norm 的对照）**，同文件 L2023–L2105：

```python
        if torch.any(grouped_max_attn_logits > self.config.qk_clip_threshold):
            self.qk_clip_balancing_eta = torch.clamp(
                self.config.qk_clip_threshold / grouped_max_attn_logits, max=1.0)
        ...
        weight_q.mul_(torch.pow(self.qk_clip_balancing_eta_extended, self.config.qk_clip_alpha))
        weight_k.mul_(torch.pow(self.qk_clip_balancing_eta, 1 - self.config.qk_clip_alpha))
```

即：每步测每头最大 logit，超过阈值（默认 100）就按 $\eta^{\alpha}$ / $\eta^{1-\alpha}$（默认 $\alpha=0.5$，两边各开方）缩 $W_Q$、$W_K$。**这是「事后压权重」，QK-Norm 是「结构上锁死上界」，两者是同一问题的两层解法。**

**Megatron core 的 TransformerLayer 只支持 Pre-LN**：`megatron/core/transformer/transformer_layer.py` 的 `TransformerLayerSubmodules` 只有 `input_layernorm`、`pre_cross_attn_layernorm`、`pre_mlp_layernorm`（L278–L288），默认 `IdentityOp`。**没有 B 位置或 C 位置的 hook**——想做 Peri-LN/OLMo 2 式的排布，要改 spec 或自定义 layer。

**顺带一条显存账**（同 config L593–L605）：`recompute_modules` 的可选项里有 `"layernorm"`——「recompute the input_layernorm and pre_mlp_layernorm」。也就是说**归一化的激活是可以选择性重算的**，这是 Peri-LN 多出来的那两个 norm 在显存上的实际代价能被抵掉的原因（见 §6 与 `drafts/llm-perf/refs/activation-recompute.md`）。

### 3.5 torchtitan：QK-Norm 的通用实现

`torchtitan/models/common/attention.py`，`Attention.__init__` L918–L923 和 `forward` L934–L940：

```python
        # Optional QK normalization (Qwen3-style)
        self.q_norm: RMSNorm | None = None
        self.k_norm: RMSNorm | None = None
        if config.qk_norm is not None:
            self.q_norm = config.qk_norm.build()
            self.k_norm = config.qk_norm.build()
        ...
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        # Optional QK normalization (before RoPE, per Qwen3)
        if self.q_norm is not None or self.k_norm is not None:
            xq_THK = self.q_norm(xq_THK)
            xk_THK = self.k_norm(xk_THK)
        xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)
```

维度在模型配置里指定，Qwen 3 是 **per-head**：`torchtitan/models/qwen3/__init__.py` L121 `qk_norm=_qwen3_norm(head_dim)`。

### 3.6 z-loss：Megatron 的 router 版

`megatron/core/transformer/moe/moe_utils.py::z_loss_func`（L153–L182）：

```python
def z_loss_func(logits, z_loss_coeff, padding_mask=None):
    """Encourages the router's logits to remain small to enhance stability.
    Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details."""
    logsum = torch.logsumexp(logits, dim=-1)
    z_loss_values = torch.square(logsum)
    ...
    z_loss = torch.mean(z_loss_values) * z_loss_coeff
    return z_loss
```

系数在 `transformer_config.py` L916：`moe_z_loss_coeff: Optional[float] = None  # 1e-3 would be a good start value for z-loss`（和 ST-MoE 的 $c_z=0.001$ 一致）。挂载点 `moe/router.py::apply_z_loss`（L646–L680），只在 `self.training and torch.is_grad_enabled()` 时生效，并且做了 TP/CP 的 `/ tp_cp_group.size()` 修正。

**OLMo 2 §3.3.3 记了一个很值钱的工程坑**：

> 「Flash Attention's implementation of z-loss does not match a manual implementation in PyTorch. While the **forward pass produces the same number**, differences in the **backwards pass** cause the curves to diverge. We suspect the root cause lies in differences in precision. ... out of an abundance of caution we **abandon the fork with custom z-loss implementation and re-train from the original point of divergence**. During a training run we cannot switch implementations safely.」

---

## 4. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| **Post-LN 最后一层梯度 $O(d\sqrt{\ln d})$；Pre-LN $O(d\sqrt{\ln d/L})$** | 初始化，Xavier，单头，$W^Q=W^K=0$，$(\epsilon,\delta)$-bounded；概率 $\ge 0.99-\delta-\frac{\epsilon}{0.9+\epsilon}$ | Xiong 2020 **Theorem 1** |
| Post-LN 前向尺度 $\mathbb E\|x^{post,5}_l\|^2 = \tfrac32 d$（与 $l$ 无关）；Pre-LN $(1+\tfrac l2)d \le \mathbb E\|x^{pre}_l\|^2 \le (1+\tfrac{3l}{2})d` | 同上 | Xiong 2020 **Lemma 2**（附录 C） |
| $\|J_{\mathrm{LN}}(x)\|_2 = O(\sqrt d/\|x\|_2)$ | 任意 $x\in\mathbb R^d$ | Xiong 2020 **Lemma 3**（附录 D） |
| 实测隐藏状态满足 (0.1, 0.125)-bounded | 6-6 Transformer，IWSLT14 配置，初始化时跨 batch 统计 | Xiong 2020 §3.4 |
| Post-LN 最后一个 FFN 的梯度范数 **≈1.6**，6-6→14-14 不随层数变；Pre-LN 随层数下降 | 初始化，10 个随机种子 | Xiong 2020 §3.4，Figure 3(c)(d) |
| Adam **无 warmup BLEU 8.45** vs 有 warmup ≈34 | Post-LN，IWSLT14 De-En，$T_{\text{warmup}}=4000$ | Xiong 2020 §3.2 |
| $T_{\text{warmup}}=500$：lr 5e-4 → **31.16**；lr 1e-3 → **2.77** | 同上，Adam | Xiong 2020 §3.2 |
| Pre-LN 第 9 个 checkpoint ≈ Post-LN 第 15 个 | IWSLT14 De-En，Pre-LN 无 warmup 初始 lr 5e-4 | Xiong 2020 §4.2 |
| BERT base：Post-LN 500k step 到 1.69 val loss，Pre-LN 700k 到同样值，「**40% 加速**」 | Wikipedia+BookCorpus 约 3.4B 词；Post-LN 10k warmup lr 1e-4，Pre-LN 无 warmup lr 3e-4 | Xiong 2020 §4.2（**这句话的标签疑似写反，见 §8**） |
| Post-LN BERT 用 lr 3e-4 **直接发散** | BERT base | Xiong 2020 §4.1 |
| WMT-17 En-De BLEU：Post-LN 6L-6L **28.1**、18L-18L 起 diverged；Pre-LN 6/18/50/100L 分别 **27.0 / 28.1 / 28.0 / 27.4**；DeepNet **27.8 / 28.8 / 29.0 / 28.9** | base size，混合精度 | DeepNet **Table 1** |
| Pre-LN 比收敛了的 Post-LN 低 **0.5–1.0 BLEU** | 同上 | DeepNet §5 |
| ReZero 在半精度下 18L-18L 就发散 | 同上 | DeepNet §5 + 脚注 3 |
| DeepNet **1000 层**（500 enc + 500 dec，hidden 512，8 头，FFN 2048），3.8B 参数，OPUS-100 avg BLEU **32.1**；48 层 254M 基线 **27.7** | OPUS-100，仅训 4 epoch | DeepNet **Table 2** |
| DeepNet 200 层 **3.2B** vs M2M-100 48 层 **12B**：WMT 33.9 vs 31.9；OPUS 23.0 vs 18.4；TED 20.1 vs 18.7；Flores **18.6 vs 13.6**（87 语言 7482 方向） | beam 5，length penalty 1 | DeepNet **Table 3** |
| 深度 scaling law $L(d) = A\log d + B$ | 多语言 NMT，深度 {12,20,100,200,1000} | DeepNet §6，Figure 8 |
| decoder-only α/β = $(2M)^{1/4}$ / $(8M)^{-1/4}$；encoder-only $(2N)^{1/4}$ / $(8N)^{-1/4}$；enc-dec 的 dec $(3M)^{1/4}$ / $(12M)^{-1/4}$，enc $0.81(N^4M)^{1/16}$ / $0.87(N^4M)^{-1/16}$ | — | DeepNet **Figure 2(b)** |
| **4B Pre-LN 在 FP16 下 1000 iteration 内出 NaN** | 文生图预训练 | CogView §2.3 |
| 深层输出可达 $10^4\sim10^5$；LN 输出「基本正比于 $\sqrt d$」，CogView 里 $\sqrt{2560}\approx 50$，个别维度 $10^1\sim10^2$ | $d=2560$ | CogView §2.3 |
| PB-Relax 的 $\alpha = 32$（attention），embedding 梯度缩 $\alpha=0.1$ | — | CogView §2.3 公式 (4) |
| toy 复现配方：**64 层、hidden 1024、lr 0.1 或 0.01、batch 4** | — | CogView §2.3 Toy Experiments |
| Sandwich-LN 对收敛的影响「negligible」 | 500M 模型 | CogView §2.3 |
| Swin V2：最深/最浅层激活幅度差 **10⁴** | 原始 pre-norm Swin | Swin V2 §3.1 |
| ViT-22B：约 **8B 参数**、Adam lr 1e-3，**2000 步内** loss 转升；attention logit 长到 **>50000** | 无 QK-Norm | ViT-22B 附录 B |
| 去掉 QKV/LN 的 bias 提升加速器利用率 **3%**，无质量损失 | ViT-22B | ViT-22B §2 |
| parallel layers 让 PaLM 最大模型训练快 **15%** | PaLM | ViT-22B §2 引 Chowdhery 2022 |
| **所有 max attention logit > 1e4 的点都发散** | Wortsman 小模型族，block 0，第 2e3 步 | Wortsman §3.3 |
| 用二次拟合外推，预测 **4.8B 模型 LR 1e-2 会发散**，实训确认 | 无 qk-layernorm | Wortsman §3.3 |
| 移植常数 $\kappa$：**$\kappa\approx$1e3 loss 开始变差，$\kappa=$1e4 时 loss 超过零层 bigram 模型** | 10M 参数模型，$g(z)=\sqrt\kappa z/\sqrt{\mathbb E[z^2]}$ | Wortsman §3.3，Figure 10 |
| qk-layernorm 让 **1.2B 模型在 LR 0.3** 下训得动 | GPT-2 风格 decoder-only，bf16，C4 | Wortsman §3.1.1 |
| per-head qk-layernorm（参数跨头共享）**优于**在整个 model dim 上做 | 同上 | Wortsman §3.2.5，Figure E.8 |
| output logit divergence：**2.4M 模型、LR 0.1、训练末期**；无 weight decay 时各尺度都出现 | z-loss 系数 1e-4 可解决 | Wortsman §3.1.2，Figure 3/4 |
| z-loss 系数 **1e-4**（PaLM / Wortsman / OLMo 2 正文）；OLMo 2 Table 1 写 **1e-5** | — | PaLM 训练设置；Wortsman §2.1；OLMo 2 §3.3.3 vs Table 1 |
| router z-loss 系数 **$c_z=0.001$** | FLOP-matched T5-XL，32 experts，每 4 个 FFN 一个 MoE，train capacity factor 1.25 | ST-MoE §3.3 公式 (6) |
| baseline 4/6 稳定、质量 −1.755；update clipping(0.1) 3/3 稳定但 **−4.206**；router z-loss 3/3 稳定、**−1.741** | 同上，质量 = 英文负对数困惑度 | ST-MoE **Table 4** |
| bf16 的 roundoff error 约为 fp32 的 **65536×**（23−7=16 位尾数差） | — | ST-MoE §3.4，Figure 2 |
| **OLMo 2：reordered norm + QK-norm 一起用，梯度 spike score 0.108 → 0.069** | spike score = 偏离前 1000 值滚动平均 7σ 以上的比例 | OLMo 2 §3.3.2，Figure 7 |
| 新初始化（全部 N(0, 0.02)）让梯度 L2 的 spike score **0.40 → 0.03**，loss 无尖峰 | 故意缩短 warmup 造出的复现 run | OLMo 2 §3.2 |
| 对 embedding 做 weight decay 会让 spike score **0.092 → 0.16** | 所以 OLMo 2 关掉 embedding 的 weight decay | OLMo 2 Figure 10 |
| **Peri-LN 全面优于 Pre-LN**（5 seed 均值）：400M avg 51.57 vs 49.69，loss 3.34 vs 3.43；1.5B 56.55 vs 53.71，3.18 vs 3.29；3.2B 58.56 vs 56.69，3.11 vs 3.20 | 各 30B token，seq len 8192，weight decay 0.033，Megatron-LM，Pre/Peri 最优 lr 2e-3；Post-LN 最优 lr 更低 | Peri-LN **Table 1** |
| Post-LN 明显更差：400M avg **42.45**，loss **7.46**；3.2B avg 46.45，loss 4.43 | 同上（发散的 checkpoint 已剔除） | Peri-LN Table 1 |
| 稳定时梯度范数排序 **Post-LN > Pre-LN > Peri-LN** | 400M，最后一层 | Peri-LN §4.4，Figure 5(a)（复现 Xiong 2020 的层级） |
| Pre-LN 在 **0.5B token** 时 top-100 绝对激活就越过 **FP16 上界**；Peri-LN 全程在下面 | 3.2B 模型 | Peri-LN §7.2，Figure 11 |
| weight decay 0.033 → **0.33（10×）** 可救活发散的 Pre-LN run，但仍打不平 Peri-LN | seed 4，400M | Peri-LN §6.1，Figure 10(b) |
| 冻结 Output-LN 的 $\gamma\equiv1$ 仍能抑制梯度尖峰、loss 优于纯 pre-norm；可学 $\gamma$ 再好一点 | 各尺度、各种子一致 | Peri-LN §5.3，Figure 8 |
| RMSNorm 相对 LayerNorm 的加速：**Transformer base 6.9%**（V100，248s → 231s/1k 步）；RNNSearch TF 24.7%；Theano 34.0%；PyTorch 11.0%；order-embedding 40.8%（pRMSNorm 63.9%）；ConvPool-CNN-C 20.5%（RTX 2080 Ti） | 各自框架/硬件，见原表 | RMSNorm **Table 4 / 2 / 3 / 8 / 10** |
| 摘要口径「**7%∼64%**」 | 跨模型跨框架的区间，上界来自 Theano 的 order-embedding + pRMSNorm | RMSNorm Abstract + §7 |
| pRMSNorm 用 **6.25%** 的元素估 RMS 即可收敛 | RNNSearch | RMSNorm §5、§6.1 |
| Gemma 2 logit soft-cap：attention **50.0**，final **30.0** | 2B/9B/27B | Gemma 2 §2 |
| Gemma 2 训练量：27B 13T token，9B 8T，2B 2T | 主要英文 | Gemma 2 §3.1 |
| σReparam：$\mathrm{Ent}(A)$ 的最小可达值 $\Omega(T\boldsymbol\sigma e^{-\boldsymbol\sigma})$，$\boldsymbol\sigma = \|W_KW_Q^{\mathsf T}\|_2\|XX^{\mathsf T}\|_2$ | 紧的下界 | σReparam **Theorem 3.1** |
| ViT 学习率翻倍（5e-4 → 1e-3）即触发熵塌缩 + 发散 | DeiT 默认超参 | σReparam Figure 1 说明 |

