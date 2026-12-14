# Qwen3.8-Flash-Next 与 Qwen4：结构总览与参数账（参考笔记）

出处缩写见 [`sources.md`](sources.md)：[P] 论文 2608.30320，[CF] Flash-Next model card，[C4] Qwen4-35B-A3B model card，[HB] HF blog，[cfg] config.json，[T] transformers 源码。标「补」的是我自己算的，不是资料原话。

## 0. 一句话：这篇要解决什么问题

Qwen3.8-Flash-Next 是 Qwen4 架构的实验预览（[CF]「This experimental preview of the architecture that will underpin Qwen4」），Qwen4-35B-A3B 是同一套结构缩小一档后的开源版。两档共用四件事：**3 : 1 的 GDN–QSA 混合主干**、**四条残差流上的 Gated Residual**、**第 2 层一张 n-gram 查表**、**Muon + 重新拟合的超参**。这篇把两档的字段、model card 的说法和论文的说法摆在一起核对，并把参数量和缓存量复算一遍。

## 1. 两档对照（字段逐项核过）

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| `model_type` [cfg] | `qwen4_exp` / `qwen4_exp_text` | `qwen4_moe` / `qwen4_moe_text` |
| 架构类名 [cfg] | `Qwen4ExpForConditionalGeneration` | `Qwen4MoeForConditionalGeneration` |
| 发布与许可 | 2026-08 发布（[P] 页眉 08-26 / arXiv 08-31），`qwen-community-1.0` | 2026-12-04（[HB]），apache-2.0 |
| 参数 [CF][C4] | 125B 总 / 6B 激活 + 51B n-gram + 4B MTP | 35B 总 / 3B 激活 + 20B n-gram + 2B MTP |
| hidden size | 2560 | 2048 |
| 层数与排布 | 48 = 12 × (3 × GDN→MoE + 1 × QSA→MoE) | 40 = 10 × (3 × GDN→MoE + 1 × QSA→MoE) |
| GDN 头 | V 48 头 / QK 16 头，head dim 128 | V 32 头 / QK 16 头，head dim 128 |
| QSA 头 | Q 24 / KV 2，head dim 256，RoPE 维 64 | Q 16 / KV 2，head dim 256，RoPE 维 64 |
| indexer | MQA，4 query 头 + 1 共享 key 头，head dim 128，预算 512 块 / 2048 token | 同左（四个数完全一样） |
| MoE | 512 专家，10 路由 + 1 共享，专家中间维 640 | 256 专家，8 路由 + 1 共享，中间维 512 |
| Gated Residual | 4 条支路，bottleneck rank 320 | 4 条支路，rank 256 |
| n-gram 表 | 20,000,000（2/3-gram，第 2 层） | 10,000,000（同上） |
| 上下文 | 原生 262,144，YaRN 外推到 1,000,000 | 原生 1,048,576 |
| 词表 | 248320（padded），embedding 与输出头不共享 | 同左 |
| MTP | 1 层，multi-step 训练 | 同左；[C4] 注明 2026/12/07 单独换过这一层 |
| 视觉 | ViT 27 层、hidden 1152、patch 16、2×2 合并、`deepstack_visual_indexes: []` | 同左，`out_hidden_size` 跟着主干变 2048 |

两档的 `rope_parameters` 完全一致：`mrope_interleaved: true`、`mrope_section [11,11,10]`、`partial_rotary_factor 0.25`、`rope_theta 1e7`。即 Qwen3.5 定下的 Interleaved-MRoPE 没动。

### 1.1 只在 config 和代码里能看到的

- `layer_types` 是逐层写死的 48 / 40 项数组，`linear_attention` ×3 + `full_attention` ×1 循环；[T] 装载时把 `full_attention` 一律改写成 `indexed_attention`（`configuration_qwen4_moe.py` 的 `__post_init__`：「The real checkpoint contains "full_attention" entries for layers that are actually using an indexer」）。**config 里的 `full_attention` 不是全注意力**。
- `full_attention_interval: 4` 是 `layer_types` 缺省时的生成规则，和写死的数组一致。
- `ple_layer_ids: [2]` 是**一基**的层号（[T] 文档串：「One-indexed decoder layer ids」），对应代码里的 `layer_idx == 1`，即第二个 decoder 层。
- `mtp.layer_types: ["full_attention"]` → MTP 那一层同样走 indexer。
- `output_gate_type: "sigmoid"`：GDN 输出门用 sigmoid，不是原版 GDN 的 SiLU（[P §2.1.1] 式 (11) 说了这是他们改的）。
- `mamba_ssm_dtype: "float32"`：GDN 的递推状态用 fp32 存。
- `split_ngram_parts`：两档都是 128，是 n-gram 表在 checkpoint 里的分片数；[T] 缺省值写的是 512。
- transformers 里 GR 的类名叫 `Qwen4ExpTextGatedResidual`，但字段名和挂载点全叫 hyper-connection（`hc_count`、`hc_lowrank`、`attn_hyper_connection`、`mlp_hyper_connection`、`hyper_connection_mixer`）。**`hc_*` 字段就是 GR 的超参**，不是 HC 原版。
- n-gram 层在代码里叫 PLE（`Qwen4ExpTextPLELayer`），沿用 Gemma 3n 的名字，但做的事是 n-gram 哈希查表，不是 Gemma 的 per-layer 一元 embedding。

## 2. 参数账（补）

按 config 字段把两档从零加一遍，核对 model card 的总数。记 $L$ 层、$d$ hidden、$E$ 专家数、$d_{\rm ff}$ 专家中间维。

**路由专家**：每个专家三个矩阵（gate、up、down），$3 d\,d_{\rm ff}$；全模型 $L\,E\cdot 3 d\,d_{\rm ff}$。
**共享专家**：每层一个，$L \cdot 3 d\,d_{\rm ff}$。
**GDN 层**：输入投影 $d(2 n_{qk} d_h + 2 n_v d_h)$（q、k 各 $n_{qk}$ 头，v 与输出门 z 各 $n_v$ 头），输出投影 $n_v d_h\,d$。$\alpha,\beta$ 的投影每头一个标量，忽略不计。
**QSA 层**：$d(n_q d_h + 2 n_{kv} d_h) + n_q d_h\,d$，加 indexer 的 $d(4+1)\cdot 128$。
**GR**：每层两个模块（attn 前、MLP 前），每个模块 $2 n_r d\,r + n_r^2 d$（降维、升维、写门）。
**embedding 与输出头**：$2 \cdot 248320 \cdot d$（不共享）。

| 分项 | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| 路由专家 | 120.80B | 32.21B |
| 共享专家 | 0.24B | 0.13B |
| GDN（36 / 30 层） | 2.08B | 1.01B |
| QSA（12 / 10 层） | 0.43B | 0.20B |
| GR | 0.63B | 0.34B |
| embedding + 输出头 | 1.27B | 1.02B |
| **合计** | **125.4B** | **34.9B** |
| model card 的说法 | 125B | 35B |

n-gram 表单算：头数 = $(\text{ngram\_size}-1)\times \text{heads\_per\_ngram} = 2\times 8 = 16$，每头维度 = `ple_embed_dim` / 16，每头一张 $\approx$ `ngram_vocab_size_base` 行的表。

- Flash-Next：$16 \times 2.0\times10^7 \times (2560/16) = 51.2$B，对上 card 的 51B。
- Qwen4：$16 \times 1.0\times10^7 \times (2048/16) = 20.5$B，对上 card 的 20B、[HB] 的 20.5B。

**激活参数**：每 token 走 $10+1$（或 $8+1$）个专家，其余稠密权重全走。
- Flash-Next：专家 2.60B + GDN 2.08B + QSA 0.43B + GR 0.63B = 5.73B ≈ card 的 6B；**再加 embedding 与输出头 1.27B 就是 7.0B**。
- Qwen4：专家 1.13B + 1.01B + 0.20B + 0.34B = 2.68B ≈ card 的 3B；加上 embedding 与输出头 1.02B 是 3.70B。

→ [C4] 的「3B activated」与 [HB] 的「~3.8B active parameters per token」不是矛盾，是**算不算 embedding 与输出头**的差别（补：按我的复算，3.70B 这个口径对得上 [HB]）。同理 [HB] 的「~56B total」= 35B + 20.5B，而 HF 页面标的 57B 是 safetensors 里的张量总数（含 MTP）。

## 3. 缓存账（补）

QSA 层才有 KV cache，GDN 层只有固定大小的状态。按 BF16 存：

| | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| QSA 的 KV（12 / 10 层 × 2 头 × 256 维 × K 和 V） | 24.0 KB/token | 20.0 KB/token |
| indexer 的压缩 key（每 4 token 一条，1 头 × 128 维） | 0.75 KB/token | 0.62 KB/token |
| 1M 上下文合计 | ≈ 25 GB | ≈ 21 GB |
| GDN 递推状态（fp32，$n_v \times 128 \times 128$ 每层） | 113 MB/序列 | 63 MB/序列 |

两点值得在文章里讲：

1. GDN 状态是**每序列**固定开销，不随长度涨；并发 64 条时 Flash-Next 要 7.2 GB，这笔钱在短上下文高并发场景反而比 KV 贵。
2. 25 GB / 1M token 这个数要和 DeepSeek-V4.1-Flash 的 890 B/token（0.89 GB/1M）比：Qwen 走的是「少数层留全维 KV」，DeepSeek 走的是「每层都压到很小」。两条路的取舍放总览篇。

## 4. 三份资料的说法差在哪

| 事实 | [P] 论文 | [CF]/[C4] model card | [HB] HF blog |
|---|---|---|---|
| indexer 粒度 | 「micro-block granularity」，压缩比 $r=4$，预算 $K=2048$，选 512 块 | 「Budget: 512 blocks or 2048 tokens」 | 「groups of four tokens and averages their keys… up to 512 groups… up to 2,048 selected tokens and at most three more」 |
| GR 支路 | $n_r = 4$，逐通道读门 + 每支路一个写标量 | 「element-wise, data-dependent read gate and a per-branch scalar write gate」 | 「four copies of its 2,048-dimensional embedding… a learned gate sets the scale separately for each stream」 |
| n-gram 查表次数 | 没给头数 | 「bigrams/trigrams at layer 2」 | 「reads just 16 rows… eight encode the last two tokens, the other eight the last three」 |
| 激活参数 | 6B（Flash-Next） | 6B / 3B | ~3.8B（Qwen4） |

三份说法互相不冲突，口径差见 §2。[HB] 对「at most three more」的解释（尾部不完整块里的 token 总是被选上）与 [P] 式 (19) 的 `Expand(B_i) ∪ {tail}` 一致。

## 5. 官方给的分数（可读的那部分）

> 补记（2026-12-14）：Qwen4-35B-A3B 的 `score.png` 已经读出来了，12 项分数转录在 `open-scores.md`，下面这节只保留 Flash-Next 的部分。

[CF] 的 model card 表（Qwen3.8-Flash-Next / Qwen3.8-27B / Qwen3.7-Plus / DeepSeek-V4-Flash-0731 / Claude-Opus-4.6）：参数 125B / 27B / 397B / 284B，激活 6B / 27B / 17B / 13B。分数：DeepSWE 1.1 58.7 / 42.2 / 16.5 / 54.4；SWE-bench Pro 62.5 / 61.7 / 55.8 / 56.0 / 53.4；SWE-bench Multilingual 81.0 / 73.8 / 75.8 / – / 77.5；CoWorkBench 73.9 / 70.7 / 65.1 / 45.1 / 68.2；JobBench 55.7 / 33.4 / 27.6 / 41.3 / 36.6；IFBench 81.3 / 79.5 / 79.1 / 79.2 / 62.5；GPQA Diamond 91.7 / 89.2 / 90.3 / 90.8 / 91.3；HLE 35.9 / 30.8 / 34.7 / 33.8 / 40.0；LiveCodeBench v6 91.9 / 90.3 / 89.6 / 90.6 / 88.8。视觉侧：ClawEval-MM pass@3 64.4、OSWorld 2.0 19.4 / 52.3、Vision2Web 64.0、LVBench 76.6、MathVision 90.6（无工具）/ 95.7（带工具）。

[P Tab. 11] 是**基座**对照（Qwen3.8-Flash-Next-Base / Qwen3.8-27B-Base / Qwen3.7-Plus-Base，125B-A6B / 27B / 397B-A17B）：MMLU 90.36 / 87.51 / 90.43；MMLU-Redux 90.68 / 87.26 / 91.47；MMLU-Pro 73.23 / 68.60 / 70.90；SuperGPQA 51.36 / 44.86 / 48.42；BBH 90.87 / 89.56 / 89.41；GPQA 51.42 / 45.01 / 51.52；GSM8K 93.29 / 93.18 / 92.95；MATH 72.78 / 60.54 / 74.38；EvalPlus 78.76 / 76.05 / 78.06；MultiPL-E 79.09 / 74.50 / 81.68；SWEBench-Pretrain 50.99 / 41.66 / 49.24；MGSM 89.33 / 86.37 / 85.42；MMMLU 84.86 / 79.74 / 84.53；INCLUDE 78.40 / 74.37 / 78.90。即 14 项里赢 8 项、输的 6 项最多差 2.6 分，而激活参数、训练 token 各是 1/3，训练 FLOPs 约 1/9。

[C4] 的 Qwen4 分数只有图片，读不出来；别在文章里编。

## 6. 还没核实的

- Qwen4-Max 的 2.4T / 71B 激活 / 328B n-gram / 1M 上下文（2026-11-16，云端）：仍然没有我亲手抓到的一手页面，但证据链已经补到四条（含上一代旗舰 `Qwen3.8-2.4T-A95B` 的公开 config 佐证 95B → 71B 的 −25%），见 `sources.md` 与 `open-scores.md` §4。
- [HB] 给的吞吐（H200 单卡 BF16 + MTP：vLLM 约 330 tok/s 单请求、2660 tok/s @64 并发；SGLang 约 260 / 2180）是 HF 自己测的，没有官方复现脚本。
- ~~MTP 的参数量没复算~~：已解决。直接读权重文件的头，MTP 模块本体是 **2.6072B / 0.8586B**；card 的 4B / 2B 多出来的部分恰好等于词表 embedding 加输出头（1.2714B / 1.0171B）。完整张量清单与推论见 `checkpoint-audit.md` §2。
- ~~视觉塔是不是同一座~~：形状层面已核。两档各 333 个 `visual.*` 张量名字一一对应，只有 `merger.linear_fc2` 的输出维不同（2048 / 2560，即各自的语言侧宽度），见 `checkpoint-audit.md` §5.5。权重**数值**仍未比对。
