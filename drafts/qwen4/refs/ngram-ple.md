# N-gram Embedding（代码里叫 PLE）：主干外的那张表（参考笔记）

对应 [P §2.3]（论文 844–928 行）、[T] `Qwen4ExpTextNGramEmbedding`（1288–1403 行）与 `Qwen4ExpTextPLELayer`（1404–1485 行）。缩写见 [`sources.md`](sources.md)。标「补」的是我自己算的。

## 0. 一句话

MoE 是 conditional computation，embedding 查表是另一条加参数的轴：**每 token 只读固定几行、几乎不加 FLOPs，而且寻址是确定的，所以表可以放在主机内存里异步预取**。Qwen 在第 2 层放**一层** n-gram 查表：以当前 token 结尾的 2-gram、3-gram 各哈希 8 次，取 16 行拼成一个向量，经过一个由残差流决定的门加回四条残差流。

> 站内：DeepSeek 的 Engram 是同一条轴上的另一套做法（压缩 tokenizer + 2/3/4-gram + 196B 表），已在 [DeepSeek-V4.1 第 5 篇](/2026/10/02/deepseek-v41-05-engram/) 讲过。[P §2.3] 直接引了 Engram 和 Gemma 3n 的 Per-Layer Embedding。

## 1. 放在哪一层（[P §2.3.1]，Tab. 7）

固定 n-gram 参数预算，比较单层放在不同深度、以及拆成两层：

| 层号 | Loss | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 不用 n-gram | 1.585 | 62.78 | 33.43 | 20.97 | 32.52 | 59.21 | 53.40 | 54.06 | 52.13 | 45.42 | 45.44 |
| 第 1 层 | 1.541 | 64.19 | 35.25 | 21.30 | 36.20 | 65.73 | 56.00 | 56.16 | 50.95 | 47.45 | 47.30 |
| **第 2 层** | 1.541 | 64.71 | 35.80 | 21.49 | 37.32 | 64.00 | 57.56 | 56.64 | 53.09 | 45.56 | **47.94** |
| 第 3 层 | 1.543 | 63.20 | 34.93 | 20.67 | 35.74 | 63.15 | 56.71 | 55.02 | 50.15 | 44.90 | 46.76 |
| 第 4 层 | 1.544 | 63.36 | 34.81 | 22.33 | 36.20 | 61.26 | 55.32 | 55.79 | 51.05 | 45.60 | 46.89 |
| 第 10 层 | 1.544 | 64.22 | 34.99 | 20.81 | 33.80 | 62.17 | 55.54 | 54.81 | 52.69 | 43.61 | 46.62 |
| 第 15 层 | 1.543 | 65.07 | 34.95 | 21.35 | 36.12 | 63.50 | 57.15 | 55.98 | 52.21 | 44.42 | 47.37 |
| 第 25 层 | 1.541 | 64.70 | 35.15 | 22.13 | 36.26 | 63.31 | 55.73 | 55.99 | 52.66 | 44.33 | 47.40 |
| 第 2 + 15 层 | 1.541 | 63.82 | 35.63 | 21.25 | 37.48 | 63.23 | 56.52 | 55.68 | 50.44 | 43.85 | 47.01 |
| 第 2 + 25 层 | 1.540 | 64.94 | 35.40 | 21.80 | 37.40 | 64.33 | 57.79 | 56.45 | 51.69 | 44.73 | 47.75 |

读法：**没有哪个深度明显占优**，浅层（1、2）强，中层深层也不差；同样的预算拆成两层没有一致收益（2+25 的 loss 低 0.001，下游没跟上）。所以「一层就够」，放第 2 层的理由是**工程**的：主机内存预取可以和第 1 层的计算重叠。放置选择对注意力机制不敏感（全注意力和 GDN 下的相对顺序相似）。全部实验 300 TPP（tokens per active parameter）。

## 2. 表多大（[P §2.3.2]，Tab. 8 / Tab. 9）

**固定总参数预算**（增 n-gram 就减专家数），词表倍数相对基础 tokenizer 的 250K：

| 词表倍数（参数占比） | Loss | Uncheatable PPL | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | C-Eval | CMMLU | MMMLU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 无（0%） | 1.202 | 5.55 | 68.25 | 44.38 | 25.22 | 46.02 | 74.79 | 65.71 | 70.78 | 73.01 | 58.32 |
| 5×（10%） | 1.200 | 5.54 | 68.15 | 44.49 | 24.25 | 45.64 | 72.86 | 65.39 | 70.93 | 73.44 | 57.49 |
| 10×（25%） | **1.197** | 5.55 | 67.71 | 44.66 | 25.64 | 46.56 | 73.65 | 65.54 | 70.71 | 73.31 | 56.22 |
| 30×（50%） | 1.201 | 5.59 | 67.75 | 42.61 | 24.18 | 44.62 | 74.45 | 65.55 | 72.49 | 73.28 | 56.66 |

loss 在 10%–25% 处最低（和前人报的 sweet spot 一致），但**域外 PPL 和下游都没有相对纯 MoE 基线的改善**。结论：n-gram 表和 MoE 专家在「加容量」上角色不同，不该互相挤占预算。于是后面改成固定 MoE 预算、只加表。

**不挤 MoE，纯加表**（Tab. 9）：

| 词表倍数 | Loss | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | C-Eval | CMMLU | MMMLU |
|---|---|---|---|---|---|---|---|---|---|---|
| 无 | 1.585 | 62.78 | 33.43 | 20.97 | 32.52 | 59.21 | 53.40 | 66.91 | 68.10 | 54.06 |
| 20× | 1.553 | 64.14 | 34.46 | 21.83 | 37.38 | 65.09 | 57.13 | 71.75 | 72.29 | 55.94 |
| 50× | 1.541 | 64.71 | 35.80 | 21.49 | 37.32 | 64.00 | 57.56 | 72.12 | 72.48 | 56.64 |
| 100× | 1.534 | 64.70 | 35.87 | 21.93 | 36.98 | 63.08 | 56.03 | 73.75 | 72.73 | 56.65 |
| 200× | **1.526** | 64.85 | 35.21 | 21.11 | 35.34 | 62.96 | 56.23 | **74.94** | **73.24** | 55.82 |

**loss 单调下降，下游饱和**（MATH、GSM8K 在 50× 之后甚至回落）。唯一一致随表变大的是中文（C-Eval 66.91→74.94、CMMLU 68.10→73.24）。这是摘要里点名的「loss 与下游不同向」的第二个例子。

论文还试过但**没有一致收益**的：token 归一化压缩词表（Engram 的做法）、按 n-gram 阶数不均匀分配、按词频切分 slot。

## 3. 哈希与查表的具体形式（只有代码里有，[T]）

[P] 只说「multi-head hashing」。实现是这样：

- **头数**：$(\text{ngram\_size}-1)\times\text{heads\_per\_ngram} = (3-1)\times 8 = 16$。前 8 头吃 2-gram $(x_{t-1},x_t)$，后 8 头吃 3-gram $(x_{t-2},x_{t-1},x_t)$。和 [HB] 的「每 token 读 16 行，8 行编码前两个 token、8 行编码前三个」一致。
- **每头一张独立的表**，行数是 `ngram_vocab_size_base` 之后的第 $k$ 个**质数**（`_find_nth_prime_after`，$k$ 按全局头号递增），各表首尾相接存进一个 `nn.Embedding`，最后按 `make_ngram_vocab_size_divisible_by`（128）补齐。用质数当模数是为了让 `remainder` 的碰撞分布均匀。
- **哈希**：把每个位置的 token id 乘上该位置的乘子后**逐位异或**，再对本头的行数取模、加本头的偏移：
  ```python
  mixed_ids = shifted_tokens[0] * layer_multipliers[0]
  for position in range(1, ngram):
      mixed_ids ^= shifted_tokens[position] * layer_multipliers[position]
  ngram_ids = mixed_ids % head_vocab_sizes + head_offsets
  ```
  乘子由 `_build_layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed=1234)` 用 splitmix64 确定性地导出，**所以换层号或换 seed 等于把整张表重新哈希**（和 Engram 里「压缩词表大小写死在 config」同一个道理）。
- **每头维度** = `ple_embed_dim` / 16：Flash-Next 160、Qwen4 128。16 头拼起来正好 `ple_embed_dim`（= hidden size）。
- **不跨 EOS**：`_shift_right_ignore_eos` 用 `cummax` 找上一个 EOS 的位置，段首不足的位置补 EOS；packed 序列再用 `seq_idx` 切一刀。即句子开头不会哈希到上一个样本的尾巴。
- **解码时怎么记住前两个 token**：把前 $n-1$ 个 token id 当成一种 conv state 存进 cache（`state_idx=2`，注释直说这是个 trick）。所以带 PLE 的模型每层有 3 种 conv 状态（GDN 的短卷积、PLE 的卷积、n-gram 的 token 上下文），`number_of_conv_states = 3`。
- **分片形状已核**（[ckpt]）：表在 checkpoint 里是 128 个 `ngram_embedding.shard_{i}.weight`，每片 `[2500012, 160]`（Flash-Next）/ `[1250028, 128]`（Qwen4），合计 51.200B / 20.480B，和 card 的 51B / 20B 对上；切的是行（dim 0），所以张量并行才要按 dim 1 切。层号在张量名里是零基的 `layers.1`，即第 2 层。详见 `checkpoint-audit.md` §3。
- **表可以不在显存里**：`forward` 里显式取 `self.ngram_embedding.weight.device`，允许这张表被 `device_map` 整个排除（主机内存甚至磁盘）；`base_model_tp_plan` 的注释写明这张表约 45B 参数 / 90 GiB，按 dim 1 切分以避开 checkpoint 在 dim 0 的分片。[HB] 还提到 oMLX 支持把 PLE offload 到 SSD。

## 4. 融合：门控 + 空洞卷积（只有代码里有）

`Qwen4ExpTextPLELayer` 的 docstring 说得很准：「PLE projects each token's concatenated n-gram embedding to a shared value and one key per residual stream. The normalized stream activations gate those values, then a dilated depthwise convolution adds local lexical context.」

逐步：

1. $e_t$ = 16 头拼起来的 n-gram 向量（`ple_embed_dim` 维）。
2. **一个 value、四个 key**：`value_proj: ple_embed_dim → d`，`key_proj: ple_embed_dim → n_r·d`，各自过分组 RMSNorm。
3. **门 = 残差流与 key 的点积**：$g_c = \dfrac{\langle \mathrm{norm}(R_c),\, k_c\rangle}{\sqrt{d}}$，再做一次**带符号的开方**压缩量纲：$\tilde{g}_c = \mathrm{sign}(g_c)\sqrt{|g_c|}$，然后 $\sigma(\tilde{g}_c)$ 乘到 value 上。每条残差流一个标量门。
4. **空洞深度可分卷积**：kernel 4、`dilation = ngram_size = 3`，作用在 $n_r d$ 维上（分组数 = 通道数），激活 SiLU；状态长度 $(4-1)\times3 = 9$。输出是 `gated_value + short_conv(norm(gated_value))`，即**门控值本身 + 它的局部卷积**。
5. 结果直接加到加宽的残差状态上：decoder 层里 `hidden_states = hidden_states + self.ple(...)`，发生在该层 GR 读之前。

补：dilation = 3 等于「每隔 3 个 token 取一个点」，kernel 4 覆盖 10 个 token 的跨度，和 3-gram 的步长对齐——卷积补的是 n-gram 之间的衔接，不是 n-gram 内部。

## 5. 参数复算（补）

$16\ \text{头}\times(\text{每头行数})\times(\text{每头维度})$：

- Flash-Next：$16\times2.0\times10^7\times160 = 51.2$B → card 的 51B ✓
- Qwen4-35B-A3B：$16\times1.0\times10^7\times128 = 20.5$B → card 的 20B、[HB] 的 20.5B ✓
- 每 token 的读取量：16 行 × 160 维 × 2 B（BF16）= 5.0 KB（Flash-Next）/ 4.0 KB（Qwen4）。补：这就是「主机内存预取」要搬的量，按 PCIe 5.0 x16 单向 ~55 GB/s 算，decode 单 token 的 5 KB 微不足道，**批量 prefill 时才是真开销**（8K token 的块要搬 40 MB）。

## 6. 存疑

- [P] 没给 n-gram 层的头数、每头维度、门的形式，这一节的 §3、§4 全部来自 [T]，写进文章要标「只有代码里能看到」。
- Tab. 8 / Tab. 9 的「词表倍数」口径是相对 Qwen3.5 的 250K 基础词表，而实际 config 的 `ngram_vocab_size_base` 是每头 2000 万行（Flash-Next）。50× 250K = 12.5M，和 20M 不是一个数：论文的倍数指的是**总 slot 数**还是**每头**，没写清，别直接把 Tab. 9 的行映射到发布模型。
- n-gram 表用 Adam（不是 Muon）且关掉 weight decay（[P §3.1]），为什么关没说。
