# 算子融合与 kernel 视角：roofline、算术强度、哪些算子 memory-bound

> reference 笔记，不是博客正文。结构按 `drafts/llm-perf/BRIEF.md` 的 8 节。
> 本次调研日期 2026-09-06；本地一手资料在 scratchpad（论文 PDF 已转 txt，仓库为 `--depth 1` clone）。

## 0. 一句话：这篇要解决什么问题

一个 transformer 层里 99.8% 的浮点运算在矩阵乘上，但只有 61% 的时间花在矩阵乘上（Ivanov et al. 2021, Tab. 1，BERT-large + V100 + PyTorch 1.6）。剩下 39% 的时间被占 0.2% FLOPs 的归一化和逐元素算子吃掉了。这篇要给出解释这件事的**唯一模型**（roofline：性能 = min(峰值算力, 带宽 × 算术强度)），把 transformer 里每一类算子的算术强度**逐个推出来**，算出 A100/H100 的 ridge point 并判断每个算子落在哪一侧，然后说明**融合到底省了什么**（HBM 往返、kernel launch、中间张量显存这三笔独立的账），以及一个 pre-norm 层里可融合的边界画在哪、为什么画在那里。附带两个推论：decode 阶段的矩阵乘为什么必然退化成 memory-bound（以及要多大 batch 才回来），以及维度不是 tile 倍数时的 tile / wave quantization 损失。

---

## 1. 一手资料清单（URL + 版本/commit + 读了哪些部分）

**论文**

| 资料 | 版本 | 本地路径 | 读了哪些部分 |
|---|---|---|---|
| Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*, UCB/EECS-2008-134（CACM 2009 版的技术报告） | 2008-10-17 | `scratchpad/roofline.txt`（原 PDF `roofline.pdf`） | §2 性能模型、§3 模型本体（operational intensity 定义、min 公式、ridge point）、§4 ceilings、§5 3Cs 与 operational intensity、§6.2–6.3 四个 kernel 与四台机器、§6.3.5 productivity vs ridge point、§6.3.6 Tab. 4、§7 全部 8 条 Fallacy、§8 结论 |
| Ivanov, Dryden, Ben-Nun, Li, Hoefler, *Data Movement Is All You Need: A Case Study on Optimizing Transformers*, arXiv 2007.00072v3（MLSys 2021） | v3, 2021-11-08 | `scratchpad/ivanov.txt`（原 `ivanov.pdf`） | §1 引言、Fig. 1（MHA 的 SDFG + 每个算子的 flop 与 flop/IO）、Fig. 2（BERT-large encoder 层前向+反向）、§3.1–3.2 三分类 + Tab. 1、§3.3 MUE 定义、§3.4 评测配置、§4 融合规则 + §4.1 结果、§5 data layout、§6.2 Tab. 2、§6.3 Tab. 3 + 22.91%、§7 related work、附录 A.2（12 个融合 kernel 的名字）、A.3 评测细节、A.4/Tab. A.1（逐算子 flop / IO / 时间 / %peak / MUE）、A.5.1（融进 tensor contraction 不划算）、A.5.2 代数融合、A.6 端到端 |
| Llama 3 herd of models（用来取一个 compute-bound 侧的实测 MFU） | — | `scratchpad/llama3.txt` | §3.3.2 Tab. 4 + GPU utilization 段 |

**厂商文档**

| 资料 | 取到的东西 | 来源 |
|---|---|---|
| NVIDIA A100 Tensor Core GPU Datasheet（JUN21） | BF16/FP16 Tensor Core 312 TFLOPS（624 with sparsity）；HBM 带宽 40GB SXM 1555 GB/s、80GB SXM 2039 GB/s、80GB PCIe 1935 GB/s、40GB PCIe 1555 GB/s | `scratchpad/a100.txt`（本地 PDF 转 txt） |
| NVIDIA H100 规格表 | H100 SXM：BFLOAT16 Tensor Core 1,979 TFLOPS**（带 sparsity）**、FP8 3,958 TFLOPS、HBM3 3.35 TB/s、TDP 700W；H100 NVL：BF16 1,671 TFLOPS（带 sparsity）、3.9 TB/s | WebFetch `https://www.nvidia.com/en-us/data-center/h100/`（本地 `h100.pdf` 抓的是网页外壳，没有规格表，见 §8） |
| NVIDIA *Matrix Multiplication Background User's Guide* | GEMM 算术强度公式 `M·N·K/(M·K+N·K+M·N)`；V100 FP16 的 FLOPS:B = 138.9；8192×128×8192 → 124.1 FLOPS/B（memory limited）；8192³ → 2730（math limited）；tile quantization 的 M=27648/K=4096/N=136 例子、256×128 tile、8/128=6.25%；wave quantization 的 A100 108 SM、M=2304/K=4096、N=1536 → 9×12=108 tile 恰好一个 wave、N=1544 → 117 tile → 尾波只用 9/108=8.33% 的 SM、GFLOPS 减半 | WebFetch `https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html` |
| NVIDIA *GPU Performance Background User's Guide* | 算术强度定义与 math-limited/memory-limited 判据的原话；A100 108 SM / 40MB L2 / 1.41 GHz / 156 TF32 / 312 FP16 TFLOPS / 2039 GB/s；V100 的 ops:byte **在 40 与 139 之间，取决于数据来自哪一级存储**（L2 3.1 TB/s vs DRAM 900 GB/s） | WebFetch `https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html` |

**代码（本地 clone，均为 `--depth 1`，commit 如下）**

| 仓库 | commit | 读了哪些文件 |
|---|---|---|
| NVIDIA/Megatron-LM | `b1fe7599e18a213292600177ad7ff290a1127160`（2026-09-05） | `megatron/core/fusions/fused_bias_gelu.py`、`fused_bias_swiglu.py`、`fused_bias_dropout.py`、`fused_softmax.py`、`fused_layer_norm.py`；`megatron/core/jit.py`；`megatron/core/transformer/mlp.py`；`megatron/core/tensor_parallel/layers.py`（`skip_bias_add`）；`megatron/core/transformer/transformer_layer.py`；`megatron/training/arguments.py`（融合开关）；`megatron/training/training.py:821 num_floating_point_operations` |
| NVIDIA/apex | `a1d527a857e8da64c4e7237ca89ec699fb4d9eaf`（2026-09-01） | `apex/normalization/fused_layer_norm.py`（`FusedLayerNormAffineFunction`、`FusedRMSNormAffineFunction`、`memory_efficient` 分支） |
| linkedin/Liger-Kernel | `64594266bbed8db2c428575f46298d77da94f7a7`（2026-09-03） | `src/liger_kernel/ops/fused_linear_cross_entropy.py`、`cross_entropy.py`、`fused_add_rms_norm.py`、`geglu.py`；`README.md`（基准表） |
| triton-lang/triton | `1665fa9a96713f0157e5436f247369d83d0a6632`（2026-09-05） | `python/tutorials/02-fused-softmax.py`（naive softmax 的 5MN+2M 读 / 3MN+2M 写账，理论 4× 上限） |
| NVIDIA/TransformerEngine | `5f6105b900778068144f1b24e25a2e84066983cb`（2026-09-05） | `transformer_engine/pytorch/module/layernorm_linear.py`、`module/_common.py:85 apply_normalization` |
| vllm-project/vllm | `7985444339e2ad7e249b88a50081e16e34637dfd`（2026-09-05） | `docs/design/fusions.md` 全文（融合表 + 每种融合的 E2E 加速与代码位置） |
| deepseek-ai/DeepGEMM | `559d79fb6994a58b8a15b4b93bf13ccc16edf247`（2026-07-15） | `README.md`（contiguous 布局的 M 对齐）、`csrc/jit_kernels/heuristics/runtime.hpp`（`kLegacyMKAlignmentForContiguousLayout = 128`） |

**已有的姊妹笔记（本文交叉引用，不重复）**：`drafts/llm-perf/refs/flash-attention.md`（IO 复杂度、online softmax、FA1→FA3）、`activation-recompute.md`（$sbh(34+5as/h)$ 的逐项来源、三种重算粒度）、`partial-speculative-decoding.md`、`partial-pd-disaggregation.md`。

---

## 2. 核心机制与推导

### 2.1 Roofline 本体：operational intensity、那条 min、ridge point

**动机（原文 §3 开头）**：「we believe that for the recent past and foreseeable future, off-chip memory bandwidth will often be the constraining resource. Hence, we want a model that relates processor performance to off-chip memory traffic.」——模型的出发点不是「算得多快」，而是「算力和片外访存哪个先撑满」。

**定义（§3）**：operational intensity = **operations per byte of DRAM traffic**。原文特别强调 total bytes accessed 是「those that go to the main memory **after they have been filtered by the cache hierarchy**」，即 cache↔DRAM 之间的流量，不是 processor↔cache 之间的流量。

**模型（§3，唯一的公式）**：

$$
\text{Attainable GFlops/sec} \;=\; \min\bigl(\text{Peak Floating Point Performance},\; \text{Peak Memory Bandwidth} \times \text{Operational Intensity}\bigr).
$$

在 log-log 坐标上，第一项是一条水平线，第二项是一条 45° 斜线（因为 Y 轴 GFlops/s ÷ X 轴 GFlops/byte = bytes/s 是常数）。原文的话：「If we think of operational intensity as a column that hits the roof, either it hits the flat part of the roof, which means performance is compute bound, or it hits the slanted part of the roof, which means performance is ultimately memory bound.」

**Ridge point（§3）**：两条线的交点，横坐标 = 峰值算力 ÷ 峰值带宽，单位 FLOP/byte。原文：「The x-coordinate of the ridge point is the **minimum operational intensity required to achieve maximum performance**.」并给出一个关于硬件的判断：ridge point 越靠右，越少的 kernel 能吃到峰值；§6.3.5 和 §8 进一步给出经验结论——ridge point 最低的 Sun T2+ 最好写，ridge point 最高的 Intel Xeon 未优化性能最差，「the ridge point proved to be a **better predictor of performance than clock rate or peak performance**」。

**Ceilings（§4）**：Roofline 只是上界。把「没做 SIMD」「没做 ILP」「没做软件预取」「没做 memory affinity」这些各自砍掉一部分峰值，画成一层层天花板，**天花板之间的高度差 = 做那项优化的潜在收益**，从下往上的顺序 = 建议的优化顺序（越靠下越容易做）。这一层结构在 GPU 上仍然成立，只是天花板的名字换了（占用率不够、非 tensor core 指令、bank conflict、L2 命中不足、wave quantization 等）。

**3Cs 与 operational intensity（§5）**：算术强度不是固定的。compulsory miss 决定最小流量、也就决定**可能达到的最高 operational intensity**；capacity/conflict miss 把它往左推。「The advice is generally to **improve operational intensity of the kernel before other optimizations**.」——这句话就是「先融合，再调 kernel」的原始出处。

**§7 的 8 条 Fallacy 里对本文最有用的两条**：

- 「*Fallacy: The Roofline model must use DRAM bandwidth.*」——如果 working set 装得进 L2，斜线可以换成 L2 带宽，X 轴换成 FLOP per L2 byte，**ridge point 一定往左移**。这就是 FlashAttention 这类工作的模型语言：不是提高了算力，是把流量从 DRAM 那条 roofline 挪到了 SRAM 那条 roofline 上。
- 「*Fallacy: The model is limited to floating-point programs.*」——3-D FFT 的 transpose 阶段一个浮点都不做，把 Y 轴换成 exchanges/s 照样能画（一次 exchange 读写 16 字节 → operational intensity = 1/32）。这允许把「每字节 KV」「每 token」当作 roofline 的计量单位，是 decode 分析的合法性依据。

### 2.2 单位陷阱：FLOP/byte、FLOP/word、FLOP per 参数元素

这三个单位在文献里混用，**差 2 倍或 4 倍**，是本主题最容易出错的地方，必须先钉死：

- **FLOP/byte**：roofline 的标准单位，本笔记默认单位。ridge point 用它。
- **FLOP/word（= FLOP per element）**：Ivanov 论文 Fig. 1/Fig. 2 标注的 `flop / IO` 用的就是这个。FP16/BF16 下 **FLOP/word = 2 × FLOP/byte**。
  验证：Fig. 1 的 Q 投影 `einsum("phi,ibj->phbj")`，参数 P=64, H=16, I=1024, B=8, J=512 ⇒ GEMM 是 M=P·H=1024, K=I=1024, N=B·J=4096。FLOPs = 2·1024·1024·4096 = 8.59e9（论文标 9G，Tab. A.1 标 25.770/3 ≈ 8.59 ✓）。IO（元素数）= MK+KN+MN = 1048576+4194304+4194304 = 9437184。8.59e9/9.44e6 = **910.2**，论文标 **910** ✓。所以论文那一栏是 FLOP/word，折成 FLOP/byte 是 455。
- **FLOP per 参数元素**：讨论 decode 时最自然的单位（「读一个权重做几次浮点运算」）。BF16 下 **FLOP/参数元素 = 2 × FLOP/byte**；FP8 下 = 1 ×；FP4 下 = 0.5 ×。**「decode 的算术强度趋近 2」这句话说的是 FLOP/参数元素，换成 FLOP/byte 在 BF16 下是 1。**

第三条延伸出一个重要事实：**同一个 kernel 换精度，算术强度会变**。FP8 权重下 batch=1 的算术强度是 2 FLOP/byte（不是 1），同时 H100 的 FP8 ridge point 是 3958/2 ÷ 3.35 = 591 FLOP/byte，是 BF16 的 2 倍——**分子分母同时翻倍，临界 batch 不变**。低精度权重省的是带宽和显存，不是把 decode 从 memory-bound 里救出来。

### 2.3 A100 / H100 的 ridge point（BF16 dense，非稀疏）

ridge point = 峰值算力 ÷ HBM 带宽。注意两件事：(a) 厂商标称的 Tensor Core 数字**默认带 2:1 结构化稀疏**，dense 要除以 2（A100 datasheet 写成 `312 TFLOPS | 624 TFLOPS*`，`*` = with sparsity，所以 A100 dense 是 312；H100 规格表的 1,979 已经是**带**稀疏的，dense 是 989.5）；(b) HBM 带宽按 SKU 差很多，A100 40GB 和 80GB 的 ridge point 差 31%。

| GPU（SKU） | BF16 dense 峰值 | HBM 带宽 | **ridge point** | 换成 FLOP/BF16 元素 |
|---|---|---|---|---|
| V100 SXM2（FP16 Tensor） | 125 TFLOPS | 0.900 TB/s | **138.9 FLOP/B** | 278 |
| A100 40GB SXM | 312 TFLOPS | 1.555 TB/s | **200.6 FLOP/B** | 401 |
| A100 80GB SXM | 312 TFLOPS | 2.039 TB/s | **153.0 FLOP/B** | 306 |
| A100 80GB PCIe | 312 TFLOPS | 1.935 TB/s | **161.2 FLOP/B** | 322 |
| H100 SXM | 989.5 TFLOPS（=1979/2） | 3.35 TB/s | **295.4 FLOP/B** | 591 |
| H100 NVL | 835.5 TFLOPS（=1671/2） | 3.9 TB/s | **214.2 FLOP/B** | 428 |
| H100 SXM，FP8 | 1979 TFLOPS（=3958/2） | 3.35 TB/s | **590.7 FLOP/B** | 591 FLOP/FP8 元素 |

V100 那一行与 NVIDIA 文档的 138.9 完全一致（交叉验证：`125e12/900e9 = 138.9` ✓）。

**趋势本身就是论点**：V100 → A100 → H100，算力涨了 7.9×，HBM 带宽只涨了 3.7×，ridge point 从 138.9 涨到 295.4。**ridge point 每一代都在右移，意味着「算术强度多少才算够」的门槛在抬高，同一个算子会随着换代从 compute-bound 掉到 memory-bound 那一侧。** Ivanov §1 的原话正是这个意思：「Improvements in compute performance have reached the point that, due to **Amdahl's Law** and the acceleration of tensor contractions, training is now memory-bound.」

还要记住 §7 那条 Fallacy：如果数据来自 L2 而不是 DRAM，斜线要换。NVIDIA 的 GPU Background 文档明说 V100 的 ops:byte「**between 40 and 139**, depending on the source of an operation's data」——40 = 125 TFLOPS ÷ 3.1 TB/s（L2），139 = ÷ 0.9 TB/s（DRAM）。**一张 roofline 图上应该画两条斜线**（HBM 和 L2/SMEM），FlashAttention 的收益在图上就是从下面那条斜线跳到上面那条。

### 2.4 矩阵乘的算术强度：公式、三种退化、以及一个惊人的上界

**FLOPs。** $C = AB$，$A\in\mathbb R^{M\times K}$，$B\in\mathbb R^{K\times N}$。每个输出元素 $C_{mn}=\sum_k A_{mk}B_{kn}$ 要 $K$ 次乘和 $K-1$ 次加，工程上按 $K$ 个 FMA = $2K$ FLOPs 记（**FMA 记作 2 FLOPs 是全行业惯例，MFU 都建立在这个惯例上**）。总 FLOPs $=2MKN$。

**字节（理想下界）。** 每个输入元素至少从 HBM 读一次、每个输出元素至少写一次，BF16 每元素 2 字节：

$$
\text{Bytes}_{\min} = 2\,(MK + KN + MN).
$$

**算术强度（BF16）：**

$$
\boxed{\;I_{\text{GEMM}} = \frac{2MKN}{2(MK+KN+MN)} = \frac{MKN}{MK+KN+MN}\;\text{FLOP/byte}\;}
$$

**（补）注意 2 和 2 的巧合**：分子的 2（FMA）和分母的 2（BF16 字节数）恰好抵消，所以在 **BF16/FP16 下**「FLOP/byte 的数值 = $MKN/(MK+KN+MN)$」。这也是 NVIDIA 文档直接写这个约掉后的形式的原因（它假定 FP16）。**FP32 下要再除以 2，FP8 下要再乘 2。** 这个巧合是很多人把公式记串的根源。

**验证（对上 NVIDIA 文档的两个例子）**：
- $M=8192, K=8192, N=128$：$I = 8192\cdot8192\cdot128/(8192^2+8192\cdot128+8192\cdot128) = 124.1$ ✓（文档："lower than V100's 138.9 FLOPS:B, thus this operation would be **memory limited**"）
- $M=N=K=8192$：$I = 8192^3/(3\cdot 8192^2) = 8192/3 = 2730.7$ ✓（文档：2730，math limited）

**三种退化，各自的极限：**

1. **方阵**：$M=N=K=n \Rightarrow I = n/3$。要在 H100 上 compute-bound 需 $n > 3\times295.4 = 886$。所以「小于 1000 的方阵在 H100 上都是 memory-bound」。
2. **瘦长（某一维很小，记作 $m\ll K,N$）**：$I = \dfrac{mKN}{mK + KN + mN} \to \dfrac{mKN}{KN} = m$（当 $K,N \gg m$，$KN$ 项主导）。**算术强度就等于那个小维度本身**。这是 §2.8 decode 分析的全部内容。
3. **attention 的两个 batched GEMM**：$QK^\top$ 是 $M=S, K=d_h, N=S$；$PV$ 是 $M=S, K=S, N=d_h$。两者算术强度相同：
   $$I_{\text{attn-GEMM}} = \frac{S\cdot d_h\cdot S}{S d_h + d_h S + S^2} = \frac{S\,d_h}{2 d_h + S} \xrightarrow[S\to\infty]{} d_h .$$
   验证：Ivanov 的 BERT（$S=512, d_h=64$）→ $512\cdot64/(128+512) = 51.2$ FLOP/byte = **102.4 FLOP/word**，论文 Fig. 1 标 **102** ✓。

   **（补）这个上界是本节最重要的结论**：无论序列多长，只要 $\mathbf S=QK^\top$ 和 $\mathbf P=\mathrm{softmax}(\mathbf S)$ 要过 HBM，attention 的核心矩阵乘算术强度就**永远不超过 head dim $d_h$**。$d_h=128$ 时上界是 128 FLOP/byte，**低于 A100 80GB 的 153，更低于 H100 的 295.4**。也就是说：**在 H100 上，物化注意力矩阵的 attention 内核在数学上不可能达到峰值算力，缺口至少 2.3×**。这正是 FlashAttention 的存在理由，用 roofline 语言说就是「把这两个 GEMM 的分母从 HBM 流量换成 SRAM 流量，斜线整体上移」。详见 `refs/flash-attention.md` §2.4 的 IO 复杂度定理，本文只负责给出「为什么必须这么做」的 roofline 判据。

**训练时的投影/MLP GEMM（BF16，本次会话脚本算）：**

| 形状 | $M$ | $K$ | $N$ | $I$ (FLOP/B) | vs H100 ridge 295.4 |
|---|---|---|---|---|---|
| QKV 投影 $d$=8192，$T=bS$=8192 | 8192 | 8192 | 24576 | **3511** | 11.9× 富余 |
| MLP up $d$=8192, $d_{ff}$=28672, $T$=8192 | 8192 | 8192 | 28672 | **3584** | 12.1× |
| MLP down（同上） | 8192 | 28672 | 8192 | **3584** | 12.1× |
| QKV 投影 $d$=4096，$T$=4096 | 4096 | 4096 | 12288 | **1755** | 5.9× |
| MoE 单 expert，$d$=7168, $d_{ff}$=2048，分到 512 token | 512 | 7168 | 2048 | **387** | 1.3× |
| 同上，只分到 128 token | 128 | 7168 | 2048 | **118** | **0.4×（memory-bound）** |

最后两行是 MoE 的特有风险：**expert 分到的 token 数就是那个「瘦长」的小维度**，负载不均或 batch 太小时单个 expert 的 GEMM 会掉到 ridge point 以下。这条留给 MoE / EP 的文章（见 §6）。

### 2.5 逐元素与归一化算子：逐个推 FLOP/byte

统一约定：BF16 存储（2 B/元素），只数 HBM 流量（片上寄存器不算），$N$ 表示元素个数。归一化的 mean/rstd 是每行一个 fp32 标量，相对 $d$ 可忽略（$4T$ vs $2Td$，$d\ge 1024$ 时 <0.2%）；weight/bias 是 $O(d)$ 也可忽略。

**(a) 残差相加** $y = a + b$。读 $a$（2 B）、读 $b$（2 B）、写 $y$（2 B）= **6 B/元素**；1 次加法。
$$I_{\text{residual}} = 1/6 \approx \mathbf{0.167}\ \text{FLOP/B}.$$
交叉验证 Ivanov Tab. A.1：`○Residual 0.004 Gflop, in 8.39e6 words, out 4.19e6 words` → $4.19\text{e}6/12.58\text{e}6 = 0.33$ FLOP/word = 0.167 FLOP/byte ✓。**这是整层里算术强度最低的算子**，比 H100 的 ridge point 低 **1769 倍**。

**(b) bias 相加** $y = x + b$，$b$ 是 $O(d)$ 的向量。读 2 B、写 2 B = 4 B；1 次加法。
$$I_{\text{bias}} = 1/4 = \mathbf{0.25}\ \text{FLOP/B}.$$
Ivanov Fig. 1 标 bias 为 `0.5` flop/word = 0.25 FLOP/byte ✓。

**(c) dropout** $y = x\cdot m/(1-p)$。前向读 $x$（2 B）、写 $y$（2 B）、**写 mask**（uint8 则 1 B）= 5 B；约 2 FLOPs（比较 + 乘）。
$$I_{\text{dropout}} = 2/5 = \mathbf{0.4}\ \text{FLOP/B}\quad(\text{不存 mask、反向用 philox 重放随机数则 } 2/4 = 0.5).$$
Ivanov Tab. A.1 的 dropout 行 `in 4.19e6 / out 8.39e6` 正是「输出 = 结果 + mask，两倍」。

**(d) RMSNorm** $y = \dfrac{x}{\sqrt{\frac1d\sum x^2+\varepsilon}}\odot\gamma$。读 2 B、写 2 B = 4 B/元素；每元素 FLOPs：$x\cdot x$（1）、累加（1）、$x\cdot\text{rstd}$（1）、$\cdot\gamma$（1）= **4**。
$$I_{\text{RMSNorm}} = 4/4 = \mathbf{1.0}\ \text{FLOP/B}.$$
（对照 Liger `ops/rms_norm.py` 的 kernel，正是这四步。）

**(e) LayerNorm** $y = \dfrac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}\odot\gamma+\beta$。读 2 B、写 2 B = 4 B/元素；FLOPs：一遍法（同时累 $\sum x$ 和 $\sum x^2$）每元素 3，仿射与归一化 4，共 **7**；两遍法（先 $\mu$ 再 $\sum(x-\mu)^2$）共 **8**。
$$I_{\text{LayerNorm}} \approx 7/4 \sim 8/4 = \mathbf{1.75\sim2.0}\ \text{FLOP/B}.$$
比 H100 ridge point 低 **148 倍**。

**(f) GeLU（tanh 近似，Megatron 用的那个）**
$$\mathrm{GeLU}(x)= 0.5\,x\bigl(1+\tanh(0.79788456\,x\,(1+0.044715x^2))\bigr).$$
按 `fused_bias_gelu.py` 的表达式逐个数：`bias+y`(1)、`x*x`(1)、`0.044715*x²`(1)、`1+`(1)、`0.79788456*x`(1)、两者相乘(1)、`tanh`(t)、`1.0+tanh`(1)、`x*0.5`(1)、最后一次乘(1) = **9 次算术 + 1 次 tanh**。读 2 B、写 2 B = 4 B。
$$I_{\text{GeLU}} = 9/4 = \mathbf{2.25}\ \text{FLOP/B}\ (\tanh\text{ 记 1});\quad = 18/4 = 4.5 \ (\tanh\text{ 记 10}).$$
**这里有个 roofline 覆盖不到的坑**：$\tanh$/$\exp$ 走 SFU（MUFU），吞吐远低于 FMA 流水线，roofline 的水平线（Tensor Core 峰值）对它完全不适用——要按「非矩阵乘峰值」另画一条更低的水平线。Ivanov §A.3 就是这么做的：tensor contraction 用 125 TFLOP/s 的 Tensor Core 峰值，其余算子用 **31.4 TFLOP/s 的半精度向量峰值**——两条水平线差 4×。更细的 SFU 吞吐讨论见 `refs/flash-attention.md` §2.6 与 §8 第 4 条，本文不重复。

**(g) SwiGLU / GeGLU（门控，读两半写一半）**。输入是 gate-up 的输出 $[T, 2d_{ff}]$，输出 $[T, d_{ff}]$。按**输出元素**计：读 $2\times2$ B、写 2 B = **6 B**；SiLU$(y_1)\cdot y_2$ 每输出元素约 5 FLOPs（sigmoid ≈ exp+加+除 3，一次乘 1，门控乘 1）。
$$I_{\text{SwiGLU}} = 5/6 \approx \mathbf{0.83}\ \text{FLOP/B};\quad I_{\text{GeGLU-tanh}} \approx 10/6 \approx 1.67 .$$
**门控激活比非门控激活的算术强度更低**（分母 6 而不是 4），这是 SwiGLU 时代融合更值钱的结构性原因。

**(h) attention 里的 softmax**（对 $S$ 维归一化，$N = b\,a\,S^2$ 个元素）。读 2 B、写 2 B = 4 B；每元素约 5 FLOPs（求最大、减、exp、求和、除——Ivanov 就是按 5 记的：$0.201\ \mathrm{Gflop}/33.55\mathrm{e}6\ \text{元素} = 5.99$，取 5～6）。
$$I_{\text{softmax}} = 5/4 = \mathbf{1.25}\ \text{FLOP/B}.$$
交叉验证 Ivanov Fig. 1 的 softmax 标 `2.5` flop/word = 1.25 FLOP/byte ✓。

**汇总表（BF16，全部低于任何一代 GPU 的 ridge point 一到三个数量级）：**

| 算子 | FLOPs/元素 | HBM 字节/元素 | $I$ (FLOP/B) | 距 H100 ridge (295.4) |
|---|---|---|---|---|
| 残差相加 | 1 | 6 | **0.167** | ÷1769 |
| bias 相加 | 1 | 4 | **0.25** | ÷1182 |
| dropout（存 mask） | 2 | 5 | **0.40** | ÷739 |
| SwiGLU（每输出元素） | 5 | 6 | **0.83** | ÷356 |
| RMSNorm | 4 | 4 | **1.0** | ÷295 |
| softmax（S 维） | 5 | 4 | **1.25** | ÷236 |
| GeGLU-tanh（每输出元素） | 10 | 6 | **1.67** | ÷177 |
| LayerNorm | 7–8 | 4 | **1.75–2.0** | ÷148 |
| GeLU-tanh | 9 | 4 | **2.25** | ÷131 |
| attention 的 $QK^\top$/$PV$（$d_h$=128, $S$=4096） | — | — | **120.5** | ÷2.45 |
| MLP GEMM（$d$=8192, $T$=8192） | — | — | **3584** | ×12.1 |

**这张表就是本文的骨架**：中间隔着两个半数量级的空白——transformer 里没有算术强度介于 3 和 100 之间的算子。要么是 GEMM（远在右侧），要么是逐元素/归一化（远在左侧）。**没有中间地带，所以优化策略也只有两种：GEMM 调 tile 和 layout，其余一律融合。**

### 2.6 一层 transformer 的分类账（Ivanov 三分类）

**分类（§3.2）。** 依据是「数据移动与运算之比 + 计算的结构」，三类：

- **△ Tensor Contractions**：矩阵乘、批量矩阵乘（transformer 里是线性层和 MHA 的四个 einsum）。「the most compute-intensive part」，关键是 data layout 和算法（tiling）选择。
- **⬜ Statistical Normalizations**：softmax、layernorm。「involve one or more **reduction** operation, the result of which is then applied via a map」。关键是 layout 和向量化。
- **○ Element-wise**：bias、dropout、激活函数、残差。「the least compute-intensive operations」。

**Tab. 1（BERT-large encoder 层，PyTorch 1.6，V100，B=8、L=512、N=1024、H=16 heads、P=64）：**

| 算子类 | % flop | % Runtime |
|---|---|---|
| △ Tensor contraction | **99.80** | **61.0** |
| ⬜ Stat. normalization | **0.17** | **25.5** |
| ○ Element-wise | **0.03** | **13.5** |

**这张表要抄全并且带条件**：BERT-large encoder 层，B=8、L=512，混合精度（FP16 数据 + FP32 累加，PyTorch 用 Apex），Lassen 超算的单张 **16 GB V100 + NVLINK2**，CUDA 10.1.243，cuDNN 7.6.5，PyTorch 1.6.0，100 次测量取均值（§3.4 + §A.3）。

**结论的两种读法**（论文 §1）：
- 占 **0.2% 的 FLOPs 吃掉 39% 的时间**（25.5 + 13.5）。
- 论文摘要/§1 的说法是「**Over a third (37%) of the runtime** in a BERT training iteration is spent in memory-bound operators」。37% 与 Tab. 1 的 39% 不完全一致，前者说的是「整个训练 iteration」，后者是「encoder 层」，口径不同（见 §8）。

**Fig. 1 / Fig. 2 的 flop/IO 标注（FLOP per word，除以 2 得 FLOP/byte）：**

| 算子（Fig. 1，MHA 前向） | flop | flop/IO (word) | FLOP/byte |
|---|---|---|---|
| $W^Q x$ / $W^K x$ / $W^V x$ / $W^O\gamma$ 四个 einsum | 各 9G | **910** | 455 |
| $QK^\top$（`phbk,phbj->hbjk`） | 4G | **102** | 51 |
| $\alpha V$（`whbk,hbjk->whbj`） | 4G | **102** | 51 |
| softmax（含 dropout） | 168M | **2.5** | 1.25 |
| bias `[ph]` / bias `[i]` / dropout | 各 4M | **0.5** / **0.5** / **0.5** | 0.25 |

Fig. 2（整个 encoder 层前向 + 反向，B=8, J=K=512）用三种边框区分 `IO > flop`、`IO ≈ flop`、`IO < flop`，并标出 34G / 86G / 17M / 38M / 4M 等 flop 数与 1/3 这样的比值——**1/3 flop/word 正是残差和 dropout 的 0.167 FLOP/byte**。

**Tab. A.1（逐算子，PyTorch vs Ivanov 实现，V100）的关键行**（Gflop / 输入 1e6 words / 输出 1e6 words / PT 时间 µs / PT %peak / 本文时间 µs / %peak / MUE / 加速比 / 融合 kernel 名）：

| 算子 | Gflop | in | out | PT µs | PT %peak | Ours µs | %peak | MUE | 加速 | kernel |
|---|---|---|---|---|---|---|---|---|---|---|
| ▲ Q,K,V | 25.770 | 7.34 | 12.58 | 333 | 56.2 | 306 | 61.2 | 12 | 1.08 | — |
| ● Input bias | 0.013 | 12.59 | 12.58 | 90 | 0.4 | 66 | 0.5 | **78** | **1.35** | AIB |
| ▲ $QK^\top$ | 4.295 | 8.39 | 33.55 | 189 | 16.5 | 143 | 21.8 | 50 | 1.32 | — |
| ⬛ Scaled softmax | 0.201 | 33.55 | 100.66 | 453 | 1.3 | 433 | 1.3 | 32 | 1.04 | SM |
| ▲ Gamma（$\alpha V$） | 4.295 | 37.75 | 4.19 | 142 | 21.9 | 160 | 19.4 | 6 | 0.88 | — |
| ▲ Out 投影 | 8.590 | 5.24 | 4.19 | 136 | 45.9 | 120 | 52 | 10 | 1.13 | — |
| ● Output bias + ○Dropout + ○Residual + ⬜LayerNorm | 0.004+0.004+0.004+0.029 | — | — | 34+37+36+63 = **170** | 各 0.3–1.3 | **102** | 0.1 | 42 | **1.68** | **BDRLN** |
| △ Linear (fc1) | 34.360 | 8.39 | 16.78 | 451 | 55.4 | 402 | 62.1 | 12 | 1.12 | — |
| ○ Bias + ○ReLU + ○Dropout | 0.017+—+0.017 | — | — | 116+112+120 = **348** | 0.4/0/0.4 | **183** | 0.3 | **76** | **1.90** | **BRD** |
| △ Linear (fc2) | 34.360 | 20.97 | 4.19 | 449 | 55.6 | 369 | 67.6 | 6 | 1.21 | — |
| ⬜ LayerNorm dW（反向） | 0.017 | 8.39 | <0.01 | 184 | 0.3 | 150 | 0.3 | 6 | 1.22 | BSB |
| ⬜ LayerNorm dX + ○Dropout dX（反向） | 0.038+0.004 | 8.40 | 4.19 | 78+34 | 1.4/0.4 | 71 | 1.5 | 37 | **1.58** | BLNRD |
| ○ Dropout dX + ○ReLU dX + ⬜Bias dW（反向） | 0.017+—+0.017 | — | — | 129+166+61 = **356** | 0.4/0/0.8 | — | — | 38 | 1.05 | BDRB |

**读法**：
- Tensor contraction 的 %peak 在 16.5–56.2 之间，**MUE（内存效率）一律低于 50**——「acceptable, since the underlying matrix multiplications are generally compute-bound」（§4.1）。
- 逐元素算子的 %peak 是 **0.1–0.5**，但 MUE 高达 **42–78**——它们已经在带宽这条 roofline 上跑得不错了，只是那条 roofline 太低。
- 论文给出的判据（§4.1 原话）：「We say that a kernel is **memory bound if its MUE is larger than the achieved peak flop/s**, and compute bound otherwise.」这是 roofline 的一种「双指标」实现形式，可以在不画图的情况下判断瓶颈。
- **$QK^\top$ 是个例外**：%peak 16.5、MUE 50，两边都不高。论文的诊断（§4.1）：「the dimensions are small, which then indicates that the **tensor cores are underutilized**. This may result from insufficient scheduled threads, or low memory throughput to compute ratio.」——这正是 §2.4 推出的「attention GEMM 算术强度上界 = $d_h$」的实测表现（这里 $d_h=64$，上界 64 FLOP/byte，V100 ridge point 138.9，所以本来就不可能 compute-bound）。
- **MUE 定义（§3.3，来自 Fuhrer et al. 2018）**：$\mathrm{MUE} = \dfrac{Q}{D}\cdot\dfrac{B}{\hat B}\cdot 100$，$D$ 是实际搬的字节，$Q$ 是 I/O 下界（Jia-Wei & Kung 1981），$B/\hat B$ 是实际带宽 / 峰值带宽。**它把「算法搬多了」和「带宽没吃满」两件事乘在一个数里**——比单看带宽利用率更适合评价融合。

### 2.7 融合到底省什么：三笔互相独立的账

融合常被笼统说成「减少访存」，实际上是三笔账，动机、量级、约束都不同：

**账一：HBM 往返次数（最大的一笔）。**
两个相邻的逐元素 kernel，中间结果必须落 HBM 再读回来。Ivanov §4 的原话：「when operators cover identical iteration spaces, **global memory writes and subsequent reads between them can be removed**」。

Triton 官方教程 `02-fused-softmax.py` 给了教科书式的账：PyTorch 版 softmax 逐行注释了每一步的读写，
```python
x_max = x.max(dim=1)[0]              # read  MN elements ; write M  elements
z = x - x_max[:, None]               # read MN + M elements ; write MN elements
numerator = torch.exp(z)             # read  MN elements ; write MN elements
denominator = numerator.sum(dim=1)   # read  MN elements ; write M  elements
ret = numerator / denominator[:, None]  # read MN + M elements ; write MN elements
# in total: read 5MN + 2M elements ; wrote 3MN + 2M elements
```
融合后只读 $MN$ 写 $MN$，教程给出的理论上限是 $(8MN+4M)/2MN \approx \mathbf{4\times}$。

**（补）一个 pre-norm 子层尾巴的账**（BF16，$N=T\cdot d$ 个元素，尾巴 = bias → dropout → residual add → 下一层的 norm）：

| 未融合 | 每元素 HBM 字节 |
|---|---|
| bias 相加：读 2 + 写 2 | 4 |
| dropout：读 2 + 写 2 + 写 mask 1 | 5 |
| residual：读 2 + 读 2 + 写 2 | 6 |
| 下一个 norm：读 2 + 写 2 | 4 |
| **合计** | **19 B/元素** |

融合成一个 kernel（Ivanov 的 `BDRLN`、Liger 的 `fused_add_rms_norm`）：读线性层输出 2 + 读残差 2 + 写新残差 2 + 写归一化结果 2 + 写 mask 1 = **9 B/元素**，**2.1×**。取 $d$=8192、$T=bS$=8192、BF16：19 B/元素 × 67.1M 元素 = **1.28 GB** → 0.60 GB，在 H100 上省 **0.20 ms**（按 3.35 TB/s），每层每次前向。乘上 100 层就是 20 ms/step。

**账二：kernel launch 与调度开销。**
Ivanov §4 明说融合的触发条件有两条，第二条才是流量：「First, if we can **perform fewer kernel launches** by merging iteration spaces. Second, if we achieve less data movement」。vLLM 的融合文档给了一个只省 launch 不省流量的纯粹例子——`fuse_mla_dual_rms_norm` 把 MLA 的 `q_a_layernorm` 和 `kv_a_layernorm` 合成一个，「reducing kernel launch overhead **from 2 launches to 1 per MLA layer**」，E2E 收益标 **1–2%**。这个量级说明：**launch 开销单独看是个位数百分比，值得做但不是主要矛盾；主要矛盾在账一。** 但在 decode（每步只算 1 个 token、kernel 时长本身就只有几十微秒）时，两者量级会反过来——这也是 CUDA Graph 在 decode 侧必需、在训练侧可选的原因。

**账三：中间张量的显存。**
不融合就必须把中间结果物化。三种表现：
1. 反向要用的中间量（GeLU 的输入、dropout mask）——这是显存账本里「激活」那一行，见 `llm-memory-ledger.mdx`。
2. **纯瞬时的中间量**：logits 是最极端的例子，见 §2.9。
3. 融合与重算是同一枚硬币：Liger 的 `geglu.py` 反向注释 `# recomputation to save memory`——它不存 `tanh_result`、`geglu_a`，而是在反向 kernel 里从 `a` 重算。**在算术强度 < 3 FLOP/B 的算子上，重算几乎白送**（重算的代价是 FLOPs，而这些算子离算力天花板有两个数量级的余量）。这个判据与 `refs/flash-attention.md` §2.5 的「FA 反向重算 $\mathbf P$ 比存便宜」是同一个判据，本文给出通用形式。

**融合不省什么（要明确说）**：不省 FLOPs（通常还多算一点，因为重算）；不省权重、梯度、优化器状态的显存；不改变 GEMM 的算术强度（融进 epilogue 的逐元素运算不影响 GEMM 本身的 $M,K,N$）。

### 2.8 pre-norm 层里可融合的边界画在哪，为什么

**规则（Ivanov §4，最一般的表述）**：先看**迭代空间（iteration space）**。每个算子有独立维（independent dimensions），统计归一化还有归约维（reduction dimensions），张量收缩另有两个输入张量各自的特殊独立维。「Two operators can be fused if their **iteration space implementations are compatible**: They are either the same, or the only difference is that one operator performs a reduction. The order and size of dimensions and the implementation for each must match.」若前者的输出是后者的输入，还可以**部分融合**：外层独立维共享，内层迭代空间顺序排列。融合策略是「maximally」，一直融到「either a reduction dimension or iteration space changes」。

用这条规则走一遍一个 pre-norm 层（$x \to \mathrm{Norm} \to \mathrm{Attn} \to +x \to \mathrm{Norm} \to \mathrm{MLP} \to +$）：

**能融的边界：**

1. **逐元素 → 逐元素**（迭代空间完全相同）。bias + dropout + residual：Megatron 的 `bias_dropout_add_fused_train`；bias + 激活：`bias_gelu_impl`、`bias_swiglu_impl`。
2. **逐元素 → 归约 → 逐元素（同一行内）**。residual add + RMSNorm：Liger 的 `_fused_add_rms_norm_forward_kernel`，一个 kernel 做三件事——「1. hidden_states = residual + hidden_states；2. residual = hidden_states；3. hidden_states = rmsnorm(hidden_states)」。归约维是 hidden 维（行内），加法的迭代空间恰好是归一化的独立维 × 归约维，兼容。
3. **归约 → 逐元素（结果广播回同一行）**。LayerNorm 内部的两趟本身就是这个模式；softmax 的 max→sub→exp→sum→div 也是（online softmax 更进一步把两趟归约合成一趟，见 `refs/flash-attention.md` §2.1）。
4. **scale + mask + softmax**：Megatron 的 `ScaledUpperTriangMaskedSoftmax` / `ScaledMaskedSoftmax`，三步一个 kernel。
5. **GEMM 的 epilogue：逐元素、不需要跨 tile 信息的运算**。bias、激活、量化、scale 都可以。CUTLASS 支持；cuBLAS 通过 `cublasLtMatmul` 的 epilogue 支持有限几种（bias、ReLU、GELU）。vLLM 的 `fuse_act_quant`、`fuse_norm_quant` 是这类的推理侧实例；TransformerEngine 的 `apply_normalization(..., output_quantizer, ...)` 是训练侧实例——**归一化 kernel 直接吐出量化后的张量**，省掉一次全精度中间张量的读写。
6. **GEMM 的 prologue：对输入做的、不跨 tile 的逐元素运算**（解量化、scale）。

**不能融的边界，以及为什么：**

1. **Norm 融不进后面那个 GEMM 的 prologue（实践中）。** 数学上，GEMM 的一个 $(m,n)$ tile 反正要读整行 $K$，行内归一化在 prologue 里做得到；但**同一行的每个 $N$ 方向 tile 都要重复算一遍这个归一化**，冗余系数 = $\lceil N/B_N\rceil$。$N$=28672、$B_N$=128 时是 224 倍冗余。所以 TransformerEngine 的 `LayerNormLinear` **仍然是两个 kernel**：先 `apply_normalization` 出 `ln_out`（顺带量化），再 `general_gemm`。融的是 norm+cast，不是 norm+GEMM。
2. **GEMM 输出上的归约融不进 epilogue。** 一个 $(m,n)$ tile 只持有输出行的 $B_N$ 列，而 LayerNorm 要沿整个 $N$ 归约——需要跨 thread block 的信息，thread block 之间没有同步原语（除非 split-k / cooperative groups / 两趟）。**这是「pre-norm 之后必然有一次 HBM 落盘」的根本原因**，也是为什么 residual+norm 只能和**上一个**逐元素链融、不能和**上一个 GEMM** 融。
3. **一般算子融进 tensor contraction 不划算（有实测）。** Ivanov §A.5.1：cuBLAS 不支持融合任意算子，于是他们试了 CUTLASS 2.1（支持融合逐元素算子），对 BERT 的第一个线性层做基准：「the batched MMM in CUTLASS is approximately **40 µs slower than cuBLAS**. The reduction in runtime by fusing the bias is less than this. Hence, we only consider cuBLAS for tensor contractions.」——**「用一个稍慢的 GEMM 换一次 bias 的融合」这笔账当年是亏的**。（注意时效：CUTLASS 2.1、cuBLAS 10.1，2020 年的结论；今天 CUTLASS 3.x/4.x 与 cuBLASLt 的差距已经小得多，见 §8。）
4. **归约维不同的算子之间不能融**。softmax 沿 $S$ 归约、LayerNorm 沿 $d$ 归约，两者中间隔着 GEMM，本来也不相邻。
5. **跨 token 的算子（attention 本身）自成一体**。它是唯一让 token 互相看的算子，融合要用 FlashAttention 那套分块 + online softmax，不是简单的迭代空间合并。

**Megatron 代码里这条边界的直接证据**：`ColumnParallelLinear`/`RowParallelLinear` 有一个 `skip_bias_add` 参数，docstring 写得非常直白——「If True, do not add the bias term, instead **return it to be added by the caller. This enables performance optimizations where bias can be fused with other elementwise operations.**」`mlp.py` 里 `linear_fc1` 和 `linear_fc2` 都是 `skip_bias_add=True`，fc1 的 bias 交给 `bias_gelu_impl`/`bias_swiglu_impl`，fc2 的 bias 交给 `bias_dropout_add_fused_train`。**bias 被故意从 GEMM 里"退出来"，就是为了让它去和逐元素链融合，而不是被 GEMM 的 epilogue 或一个单独的 kernel 吃掉。**

**融合的四种结构模式（Ivanov Fig. 3）与最终得到的 12 个融合 kernel（§A.2）**：AIB（attention input bias）、BAOB、BAIB、SM（softmax + scaling + dropout）、BRD（bias + ReLU + dropout）、**BDRLN**（bias + dropout + residual + layernorm）、BSB、**BLNRD**（反向 layernorm dX + dropout，且保存残差用的中间结果）、BDRB、EBSB、BS、BEI。**BDRLN 和 BLNRD 是最值钱的两个**（前向 1.68×、反向 1.58/1.64×，Tab. A.1）。

**代数融合（§A.5.2）是另一类，值得单列**：$Q,K,V$ 三个投影的输入是同一个 $X$，可以把 $W^Q,W^K,W^V$ 堆起来做一次 $[W^Q\,W^K\,W^V]X$。三种方案（分开 / 两两 / 全堆）实测**全堆最快**（Tab. A.2）。理由：「this stacking enables **data reuse, since X is used only once**」；反过来「cuBLAS launches kernels that utilize the entire GPU, so **task parallelism is not profitable**」——分开做换不来并发收益。这就是今天所有实现都用一个 `qkv_proj` 而不是三个 Linear 的原因，用 §2.4 的公式看就是把 $N$ 从 $d$ 扩到 $3d$、算术强度从 $\frac{Td\cdot d}{Td+d^2+Td}$ 提到 $\frac{3Td^2}{4Td+3d^2}$。

### 2.9 Liger 的 fused linear + cross entropy：为什么 logits 可以不物化

**问题规模。** 语言模型最后一层是 $[BT, H] \times [H, V] \to [BT, V]$，$V$ 是词表。**$V/H$ 就是放大倍数**：Llama-3 的 $V$=128256、$H$=4096 → **31.3×**；Gemma-2 的 $V$=256000、$H$=3584 → **71.4×**。

字节账（$BT$=8192 token，Llama-3 形状）：

| 张量 | 大小 | 字节 |
|---|---|---|
| hidden $[BT,H]$ BF16 | 8192×4096 | 0.062 GiB |
| **logits $[BT,V]$ BF16** | 8192×128256 | **1.96 GiB**（2.10 GB） |
| logits 升到 FP32（PyTorch `cross_entropy` 会 upcast） | | **3.91 GiB** |
| logits 的梯度（FP32） | | **3.91 GiB** |
| **朴素路径峰值合计** | | **≈ 9.8 GiB** |
| grad_weight $[V,H]$ BF16 | 128256×4096 | 0.98 GiB |

$BT$=16384 时朴素峰值 **19.6 GiB**；Liger README 用的 H100 形状（$BT$=32768, $H$=4096, $V$=131072）朴素峰值 **40 GiB**。**在一张 80 GB 卡上，一个 loss 函数吃掉一半显存**——这就是「长上下文 + 大词表」下最被低估的一行账。

**Liger 的做法（`ops/fused_linear_cross_entropy.py`，`fused_linear_cross_entropy_forward`）。** 代码里的注释把动机写得很清楚：

```python
# inputs have shape: BT x H
# materialized activations will have shape: BT x V
# the increase in memory = BT x V
# reduction can be achieved by partitioning the number of tokens BT into smaller chunks.
# for ex: if we were to achieve the same memory consumption as BT x H, then the chunk size should be:
# inc_factor = (V+H-1)//H, chunk_size = (BT + inc_factor - 1)//inc_factor
BT, H = _input.shape
V = weight.shape[0]
inc_factor  = triton.cdiv(V, _CHUNK_MEM_CONST * H)
chunk_size  = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
chunk_size  = min(chunk_size, BT)
num_chunks  = triton.cdiv(BT, chunk_size)
```

三个关键动作，缺一不可：

1. **沿 token 维分块。** 每次只对 `chunk_size` 行做 `logits_chunk = _input_chunk @ weight.t()`。取 `_CHUNK_MEM_CONST = 1` 时 `inc_factor = ceil(V/H)`，**瞬时 logits 的显存恰好等于 $BT\times H$**（这就是注释说的 memory FLOOR）。Llama-3 形状 + $BT$=8192：`inc_factor=32, chunk_size=256, num_chunks=32`，瞬时 logits **0.061 GiB** —— 和 hidden 一样大，比 1.96 GiB 少 **32×**。
2. **梯度就地写回 logits 缓冲区。** `liger_cross_entropy_kernel` 在 forward 里把 $\partial\mathcal L/\partial z$ **直接 store 回 `X_ptr`**（`cross_entropy.py`：`tl.store(X_ptr + X_offsets, X_block, mask=...)`，注释写「We use a Triton kernel instead of a PyTorch operation because **modifying inputs in-place**」），随后 `grad_logits_chunk = logits_chunk`。**没有第二块 $BT\times V$ 的梯度缓冲。**
3. **两个投影当场做掉、只留小张量。**
   ```python
   grad_input[start_idx:end_idx] = grad_logits_chunk @ weight       # [chunk,V]x[V,H] -> [chunk,H]
   torch.addmm(grad_weight, grad_logits_chunk.t(), input_chunk)     # 累加进 [V,H]
   ```
   `grad_input` 是 $BT\times H$，`grad_weight` 是 $V\times H$——**都与 $BT\times V$ 无关**。所以整个前向 + 反向的峰值 = $BT\!\cdot\!H$（输入）+ $\text{chunk}\!\cdot\!V$（瞬时）+ $V\!\cdot\!H$（权重梯度），$BT\times V$ 从账本上彻底消失。

**（补）这为什么算「融合」而不是「重算」？** 因为 forward 和 backward 被合并成了一个 pass：CE 的梯度只依赖 softmax(logits) 和 target，在 forward 算 logits 的那一刻就能一并算出来，所以 logits 完全没必要活到 backward。**判据是：一个中间张量能否不物化，取决于「消费它的所有算子能否与产生它的算子放进同一个 tile 循环」**——这和 FlashAttention 不物化 $\mathbf S,\mathbf P$ 是同一条判据，只是这里的 tile 沿 token 维切、FA 的 tile 沿 KV 维切。

**块大小是显存与性能的折中，而且今天的默认值不是最省显存的那个。** 代码注释记录了这个演化：
> 「The historical formula (`inc_factor = cdiv(V, H)`, i.e. budget C=1) sizes chunks to a memory FLOOR of ~BT x H transient logits, which at LLM vocab shapes forces many tiny chunks and a **launch-bound wall**. At llama_3 shapes (V=128256, H=4096) C=1 gives inc_factor=32 -> chunk_size=BT/32 (256 rows @ BT=8192) = **32 loop iterations**. Widening the transient budget to C x BT x H collapses the loop. Measured **Blackwell B200 (full fwd+bwd, bf16)**: V=128256/H=4096 BT=8192 **123.4ms (C=1) -> 24.7ms (C=16) = 5.0x**; BT=4096 119.3 -> 15.1 = 7.9x; BT=1024 116.9 -> 9.07 = **12.9x**; small V=32000 BT=8192 11.0 -> 5.4 = 2.0x (flat for C>=8). **C=16 is the knee**.」

现在 `_CHUNK_MEM_CONST = 16`，Llama-3 + $BT$=8192 下 `inc_factor=2, chunk_size=4096, num_chunks=2`，瞬时 logits **0.98 GiB**（还是比 1.96 GiB 少一半，但比 C=1 的 0.061 GiB 多 16 倍）。**这是一个漂亮的 roofline 教学案例**：切得太碎时每个 chunk 的 GEMM 变成 $M$=256 的瘦长矩阵（$I \approx 256$，勉强够 H100 的 295.4，且 wave 数不足），并且 32 次迭代的 launch 开销压过一切；把 chunk 放大到 4096 行后 GEMM 回到 compute-bound 区，5–13× 加速。**「省显存」和「跑得快」在这里是同一个旋钮的两头。**

数值等价性（注释）：「loss is **bit-identical** across C; input-grad differs only at the ~1e-5 GEMM reduction-order level; weight-grad differs only in addmm chunk-accumulation order」。

**更进一步：SM90 的 CuTe 实现「never writes logits to HBM」**（README 里 `LigerFusedLinearScaledCrossEntropySM90Function` 的描述）——不是分块摊薄，是彻底不落盘，logits 只在 SMEM/寄存器里活过一次归约。这是 FlashAttention 式做法在 CE 上的完全体。

### 2.10 decode 的矩阵乘为什么必然退化成 memory-bound

**设定。** 一步 decode，batch 里有 $b$ 条序列，每条贡献 1 个 query token。权重 $W \in \mathbb R^{d\times d}$（BF16）。GEMM 是 $M=b$、$K=d$、$N=d$。

**代入 §2.4 的公式：**
$$
I_{\text{decode}} = \frac{b\cdot d\cdot d}{b d + d^2 + b d} = \frac{b\,d}{2b + d}.
$$

**（补）两个极限：**
- $b \ll d$（真实情况，$d$ 是几千而 $b$ 是几十）：$I \to \dfrac{bd}{d} = \mathbf{b}$。**算术强度在数值上就等于 batch size**（单位 FLOP/byte，BF16）。
- $b = 1$：$I = \dfrac{d}{2+d} \approx \mathbf{1}$ FLOP/byte $= \mathbf{2}$ FLOP per 权重元素。**每从 HBM 读一个权重，只做一次乘和一次加。** 这就是「decode 是纯粹的带宽搬运」的精确表述——延迟下界 = 模型权重字节数 ÷ HBM 带宽，与算力完全无关。
- $b = 1$、FP8 权重：$I \approx 2$ FLOP/byte（每字节仍然是「一个权重两次运算」，只是一个权重现在只占 1 字节）。

**临界 batch。** 令 $I = R$（ridge point）解 $b$：
$$
\frac{bd}{2b+d} = R \;\Longrightarrow\; bd = 2Rb + Rd \;\Longrightarrow\; \boxed{\,b^\* = \frac{Rd}{d - 2R}\,}
$$
（$d > 2R$ 时才有解；$d \le 2R$ 时**任何 batch 都到不了峰值**，因为 $I$ 的上界是 $d/2$。）

| $d$ | A100 40GB（$R$=200.6） | A100 80GB（$R$=153.0） | H100 SXM（$R$=295.4） |
|---|---|---|---|
| 4096 | $b^\*$ = **222** | **165** | **345** |
| 8192 | **211** | **159** | **318** |
| 16384 | **206** | **156** | **306** |

**读法**：$d\gg 2R$ 时 $b^\* \approx R$，所以记忆口诀是「**临界 batch ≈ ridge point 的数值**」：A100 上 150–220 个并发 token，H100 上 300–350 个。这个数是**同时在飞的 token 数**，不是请求数——所以 continuous batching 要凑到 300+ 条并发序列才能让 H100 的 Tensor Core 不闲着，而这又要求 KV cache 装得下 300 条序列的上下文。**「decode 吞吐受限于 KV cache 容量」这条服务侧的铁律，根子就在这个 $b^\*$ 上。**

**推论（连到别的文章）**：
- **投机解码 / MTP** 把 $M$ 从 $b$ 提到 $b(k+1)$，是在 roofline 上把点**往右推**——它省的不是 FLOPs（反而多算），是把闲置的算力换成了带宽的摊薄。见 `refs/partial-speculative-decoding.md`。
- **prefill 天然在右侧**（$M = bS$ 是几千），**decode 天然在左侧**。同一个模型的两个阶段落在 roofline 的两侧、需要两套完全不同的最优配置——这就是 **PD 分离**的 roofline 表述。见 `refs/partial-pd-disaggregation.md`。
- **MoE 让情况更糟**：$b$ 个 token 被路由到 $E$ 个 expert，每个 expert 的 $M$ 是 $b\cdot k/E$。$b$=256、$k$=8、$E$=256 时每个 expert 只有 8 个 token，$I\approx 8$ FLOP/byte——**远在 memory-bound 区**，而且此时权重字节数还没减少（每步仍要把被激活的 expert 权重读进来）。这是 EP 要开得很大、要靠跨卡聚合 token 才能把 $M$ 抬起来的定量理由。

**decode 侧 attention 的算术强度（另一条独立的账）。** 一个 query token 对 $S$ 长的 KV cache 做 attention：读 $K$ 和 $V$ 共 $2\cdot 2 d_h S$ 字节，做 $QK^\top$ 的 $2d_hS$ + $PV$ 的 $2Sd_h$ = $4d_hS$ FLOPs：
$$I_{\text{decode-attn}} = \frac{4 d_h S}{4 d_h S} = \mathbf{1}\ \text{FLOP/byte}.$$
**而且加大 batch 完全没用**——每条序列有自己的 KV cache，$b$ 同时出现在分子和分母。唯一能提高它的是**让多个 query head 共享同一份 KV**：GQA 的组大小 $g$ 直接把它变成 $g$ FLOP/byte，MQA 是 head 数，MLA 是把 KV 压成一个所有 head 共享的低秩 latent。**GQA/MQA/MLA 的性能动机在 roofline 上是一句话：把 decode attention 的算术强度从 1 乘上一个共享因子。**（具体的 MLA 吸收与 FlashMLA 留给 DeepSeek-V4 / Kimi K3 的文章。）

### 2.11 Tile quantization 与 wave quantization

两者都是「维度不是某个粒度的整数倍」造成的效率损失，但粒度不同：**tile quantization 的粒度是 tile 形状，wave quantization 的粒度是 SM 数**。NVIDIA 的 *Matrix Multiplication Background User's Guide* 给了两个用同一台机器（**A100-SXM4-80GB，CUDA 11.2，cuBLAS 11.4**）测出来的例子。

**Tile quantization**：GEMM 按 tile 分块，$M=27648$、$K=4096$、tile 256×128，$N$ 从 136 到 256（步长 8）。
- $N=128$：每行恰好 1 个 tile，填满。
- $N=136$：每行 2 个 tile，第二个 tile 里只有 $8/128 = \mathbf{6.25\%}$ 是有用数据。
- 文档的原话：throughput「reduces significantly between N = 128 ... and N = 136」。
- **（补）效率**：算出来的输出宽度是 $2\times128=256$ 列，有用的只有 136 列 → 有效率 $136/256 = \mathbf{53.1\%}$。输出多了 6.25%，工作量翻倍。
- Fig. 7 三个子图分别画 achieved FLOPS vs N、elapsed time vs N、number of tiles vs N——**时间是阶梯状的，每跨过一个 128 的倍数就跳一级**。

**Wave quantization**：$M=2304$、$K=4096$，tile 256×128，A100 有 **108 个 SM**，一个 SM 跑一个 thread block，所以「一波（wave）」= 108 个 tile。
- $M$ 方向 $2304/256 = 9$ 个 tile。
- $N=1536$：$N$ 方向 $1536/128 = 12$，共 $9\times12 = \mathbf{108}$ 个 tile，**恰好一整波**。
- $1536 < N \le 1664$：$9\times13 = \mathbf{117}$ 个 tile = 一整波 + 一条只有 9 个 tile 的尾波，尾波期间只用到 $9/108 = \mathbf{8.33\%}$ 的 SM。
- 文档结论：「**GFLOPS roughly halve and duration roughly doubles** from N = 1536 to N = 1544」。
- 其余的坎在 $N$ = 3072、4608、6144。

**（补）两者的关系**：tile quantization 决定「算了多少无用功」，wave quantization 决定「算的时候有多少 SM 在闲着」。$\text{总时间} \propto \lceil \text{tile 总数} / \text{SM 数}\rceil$，所以**真实的效率曲线是两级取整的乘积**：
$$
\text{有效利用率} \approx \underbrace{\frac{M\,N}{\lceil M/B_M\rceil B_M \cdot \lceil N/B_N\rceil B_N}}_{\text{tile quantization}} \times \underbrace{\frac{\lceil M/B_M\rceil\lceil N/B_N\rceil}{\lceil \lceil M/B_M\rceil\lceil N/B_N\rceil / \text{SM}\rceil \cdot \text{SM}}}_{\text{wave quantization}} .
$$
注意文档的 tile-quantization 例子里 $M=27648$ 时 $M$ 方向恰好 $27648/256 = 108$ 个 tile——**所以那个例子同时也是一个 wave quantization 的例子**（1 tile/row → 108 tile = 1 波；2 tile/row → 216 tile = 2 波），性能跳崖之所以那么陡是两个效应叠在一起。

**实践含义**：hidden size、FFN 宽度、词表大小、每个 expert 的 token 数都应该对齐到 tile 的倍数（常见 128 或 256），而且 tile 总数最好落在 SM 数的整数倍附近。**DeepGEMM 把这条写进了 API**：MoE 的 contiguous 布局要求「each expert segment must be aligned to the GEMM M block size (`get_mk_alignment_for_contiguous_layout()`)」，默认值 `kLegacyMKAlignmentForContiguousLayout = 128`；SM100 上用 `block_m = 224, mma_step = 32` 并按期望的 $m$ 往下缩。**每个 expert 的 token 数要向上 pad 到 128 的倍数，pad 出来的都是白算的 FLOPs**——这是 MoE 里 tile quantization 最直接的税。

### 2.12 一个完整的 roofline 判读流程（把前面的东西串起来）

给一个 kernel，按顺序问四个问题：

1. **算的是什么 op？** Tensor Core 的矩阵乘、FMA 流水线的向量运算、还是 SFU 的超越函数？**三者对应三条不同高度的水平线**（H100 BF16：989.5 / 约 67（FP32 向量）/ 更低）。Ivanov §A.3 就是用两条线（125 与 31.4 TFLOP/s）分别算 tensor contraction 与其余算子的 %peak。
2. **数据从哪一级来？** HBM / L2 / SMEM，**对应三条不同斜率的斜线**。NVIDIA 文档给的 V100 ops:byte「40 到 139」就是 L2 与 DRAM 两条线的 ridge point。融合和 tiling 的作用是把工作点从下面那条线搬到上面那条线。
3. **算术强度是多少？** 用 §2.4/§2.5 的公式算，**注意单位是 FLOP/byte 还是 FLOP/word（§2.2）**。
4. **落在哪一侧？** 左侧（memory-bound）→ 融合、改 layout、提高数据复用、降精度；右侧（compute-bound）→ 调 tile、对齐维度、修 wave quantization、换更好的 GEMM 算法。这正是 Roofline 原文 §4 的「optimization region」思想：**算术强度决定该看哪一层天花板。**

一个反面的例子提醒模型的边界：Ivanov Tab. A.1 里 $QK^\top$ 的 %peak 只有 16.5、MUE 只有 50——**两边都不满**。这时 roofline 的两个上界都没被顶到，瓶颈在第三处（tensor core 的调度/占用率）。**Roofline 是必要条件不是充分条件**：它告诉你上界在哪、不告诉你为什么没到上界，那是 ceilings（§4）和 profiler 的事。

---

## 3. 代码落点

### 3.1 Megatron-LM：bias + GeLU 融合 —— `megatron/core/fusions/fused_bias_gelu.py`

```python
@jit_fuser
def bias_gelu(bias, y):
    x = bias + y
    return x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))

@jit_fuser
def bias_gelu_back(g, bias, y):
    x = bias + y
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) \
       + 0.5 * (1 + tanh_out)
    return ff * g

class GeLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, bias):
        ctx.save_for_backward(input, bias)
        return bias_gelu(bias, input)
    @staticmethod
    def backward(ctx, grad_output):
        input, bias = ctx.saved_tensors
        tmp = bias_gelu_back(grad_output, bias, input)
        return tmp, tmp
bias_gelu_impl = GeLUFunction.apply
```

三个可写进正文的细节：(1) `jit_fuser` 在 `megatron/core/jit.py` 里是 `torch.jit.script`，PyTorch ≥2.2 换成 **`torch.compile`**（注释：「nvFuser is deprecated in PyTorch JIT starting from 2.2」）——**融合的实现路径已经从手写/nvFuser 迁到 Inductor**；(2) 反向也是融合的，且**从 `bias` 和 `input` 重算 `tanh_out`**，不存中间量（§2.7 账三）；(3) `backward` 返回 `tmp, tmp` 两个相同的张量，因为 $\partial/\partial\text{bias}$ 与 $\partial/\partial\text{input}$ 相同（$x = \text{bias}+y$）——bias 的梯度在外面按需归约。

### 3.2 Megatron-LM：bias + dropout + residual 融合 —— `fused_bias_dropout.py`

```python
def _bias_dropout_add_func(x_with_bias, residual, prob, training):
    x, bias = x_with_bias
    inplace = (not training and not x.requires_grad and not residual.requires_grad
               and (bias is None or not bias.requires_grad))
    ...
    # The Dropout operation, Residual Addition and the tensor returning can be
    # done generically outside the if statement, but that stops fusing of Bias
    # Addition-Dropout-Residual Addition operation. So doing it together inside
    # the conditional branch to improve performance
    if bias is not None:
        x = x.add_(bias) if inplace else x + bias
        out = torch.nn.functional.dropout(x, p=prob, training=training, inplace=inplace)
        out = out.add_(residual) if inplace else residual + out
        return out
    ...
@jit_fuser
def bias_dropout_add_fused_train(x_with_bias, residual, prob): ...
@jit_fuser
def bias_dropout_add_fused_inference(x_with_bias, residual, prob): ...
```

那段注释本身就是文章素材：**为了不打断融合，代码宁可把同一段逻辑在 if 的两个分支里各写一遍**——融合 pass 对控制流很敏感，这是「自动融合」在工程上的真实代价。另外注意 `inplace` 只在推理且不需要梯度时开——**原地写是省显存的第四招，但它和 autograd 天然冲突**。

### 3.3 Megatron-LM：scale + mask + softmax 融合 —— `fused_softmax.py`

三个 autograd.Function 分别对应三种情形，docstring 已经把融合内容列清楚：
```python
class ScaledUpperTriangMaskedSoftmax(torch.autograd.Function):
    """Fused operation which performs following three operations in sequence
    1. Scale the tensor.  2. Apply upper triangular mask (typically used in gpt models).
    3. Perform softmax."""
    @staticmethod
    def forward(ctx, inputs, scale):
        import scaled_upper_triang_masked_softmax_cuda
        softmax_results = scaled_upper_triang_masked_softmax_cuda.forward(inputs, scale_t[0])
        ctx.save_for_backward(softmax_results, scale_t)   # 只存 softmax 输出，不存输入
        return softmax_results
```
**反向只需要 `softmax_results`**（因为 $\partial\mathrm{softmax}$ 只依赖输出），所以融合同时省了一份 $b\,a\,S^2$ 的激活。

`is_kernel_available` 把这个 kernel 的**适用边界**写成了代码，是「融合 kernel 不是万能的」的最好证据：
```python
if (self.scaled_masked_softmax_fusion and self.input_in_float16
    and 16 < sk <= 4096            # sk must be 16 ~ 2048   (注释与代码不一致，见 §8)
    and sq % 4 == 0 and sk % 4 == 0
    and attn_batches % 4 == 0):    # np * b must be divisor of 4
    if 0 <= sk <= 4096:
        batch_per_block = self.get_batch_per_block(sq, sk, b, np)
        if self.attn_mask_type == AttnMaskType.causal:
            if attn_batches % batch_per_block == 0: return True
        else:
            if sq % batch_per_block == 0: return True
return False
```
**必须是 fp16/bf16、序列长度在 (16, 4096] 且被 4 整除、$b\cdot a$ 被 4 整除、还要被 `batch_per_block` 整除**，否则退回 `forward_torch_softmax`。这些整除条件正是 §2.11 tile quantization 在 kernel 接口层的体现。

### 3.4 apex：LayerNorm / RMSNorm 的融合 kernel 与 `memory_efficient` —— `apex/normalization/fused_layer_norm.py`

```python
class FusedLayerNormAffineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, normalized_shape, eps, memory_efficient=False):
        output, mean, invvar = fused_layer_norm_cuda.forward_affine(
            input_, ctx.normalized_shape, weight_, bias_, ctx.eps)
        if ctx.memory_efficient:
            ctx.save_for_backward(output, weight_, bias_, None, invvar)   # 存 output，不存 input/mean
        else:
            ctx.save_for_backward(input_, weight_, bias_, mean, invvar)
        return output

class FusedRMSNormAffineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, normalized_shape, eps, memory_efficient=False):
        output, invvar = fused_layer_norm_cuda.rms_forward_affine(
            input_, ctx.normalized_shape, weight_, ctx.eps)
        ctx.save_for_backward(output if ctx.memory_efficient else input_, weight_, invvar)
        return output
```
两点：(1) 归一化的整条链（求和、求方差、归一化、仿射）在**一个 CUDA kernel** 里，只读一次写一次，正是 §2.5 算的 4 B/元素；(2) `memory_efficient=True` 时**存输出而不存输入**，反向从输出反推输入（$x = y/\gamma \cdot \sigma + \mu$ 的逆运算）——又一次「用 FLOPs 换显存」，在算术强度 ≈2 的算子上几乎白送。RMSNorm 比 LayerNorm 少存一个 `mean`。

配套的 `megatron/core/fusions/fused_layer_norm.py` 里有 **persistent kernel 的硬编码支持列表**：
```python
persist_ln_hidden_sizes = [1024, 1536, 2048, 2304, 3072, 3840, 4096, 5120, 6144,
                           8192, 10240, 12288, 12800, 15360, 16384, 18432, 20480,
                           24576, 25600, 30720, 32768, 40960, 49152, 65536]
persist_layer_norm = self.config.persist_layer_norm
if hidden_size not in persist_ln_hidden_sizes or not HAVE_PERSIST_LAYER_NORM:
    persist_layer_norm = False
```
**「hidden size 必须是这 24 个数之一才能走最快的 kernel」**——又一个 tile quantization 的现实版本，而且它解释了为什么主流模型的 hidden size 全是这些数。

### 3.5 Liger-Kernel：residual add + RMSNorm 融合 —— `ops/fused_add_rms_norm.py`

```python
@triton.jit
def _fused_add_rms_norm_forward_kernel(
    Y_ptr, Y_row_stride, S_ptr, S_row_stride,   # S = output residual
    X_ptr, X_row_stride, R_ptr, R_row_stride,   # R = input residual
    W_ptr, W_row_stride, RSTD_ptr, RSTD_row_stride,
    n_cols, eps, offset, casting_mode: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """
    This kernel computes the following:
    1. hidden_states = residual + hidden_states
    2. residual = hidden_states
    3. hidden_states = rmsnorm(hidden_states)
    This is a commonly used pattern in the decoder layers of LLMs.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    ...
    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0)
    R_row = tl.load(R_ptr + col_offsets, mask=mask, other=0)
```
一个 kernel 读 2 个张量、写 2 个张量（新残差 + 归一化结果），正是 §2.7 那张表里的「9 B/元素」。反向的注释也值得抄：「**The gradient of hidden_states and residual comes out be exactly same**」——所以反向也只需要一个 kernel、一份梯度。

### 3.6 Liger-Kernel：fused linear + cross entropy —— `ops/fused_linear_cross_entropy.py`

核心循环（已在 §2.9 逐行解释）：
```python
for chunk_id in range(num_chunks):
    start_idx, end_idx = chunk_id * chunk_size, min((chunk_id + 1) * chunk_size, BT)
    _input_chunk = _input[start_idx:end_idx]                 # chunk_size x H
    logits_chunk = _input_chunk @ weight.t()                 # chunk_size x V  ← 唯一的大张量
    if bias is not None: logits_chunk = logits_chunk + bias
    liger_cross_entropy_kernel[(end_idx - start_idx,)](
        X_ptr=logits_chunk, ..., HAS_GRADIENTS=input_requires_grad, ...)
    grad_logits_chunk = logits_chunk                          # ← 梯度就地写回，没有新缓冲
    if input_requires_grad:
        grad_input[start_idx:end_idx] = grad_logits_chunk @ weight        # -> chunk x H
    if grad_weight is not None and input_requires_grad:
        torch.addmm(grad_weight, grad_logits_chunk.t(), _input_chunk)     # 累加 -> V x H
```
以及就地写回的证据（`ops/cross_entropy.py`，`liger_cross_entropy_kernel` 内）：
```python
if HAS_GRADIENTS:
    for i in range(0, n_cols, BLOCK_SIZE):
        X_block = tl.load(X_ptr + X_offsets, ...).cast(tl.float32)
        X_block = tl.exp2((X_block - m) * LOG2_E) / d      # softmax(x_i)
        ...
        if reduction == "mean": X_block = X_block / n_non_ignore
        tl.store(X_ptr + X_offsets, X_block, mask=X_offsets < n_cols)   # ← 覆盖 logits
```
`fused_linear_cross_entropy.py` 里 `MAX_FUSED_SIZE = 65536 // 2` 的注释也可以引用：「The hard limit of `TRITON_MAX_TENSOR_NUMEL` is 1048576. However, setting limit as 65536 as in LayerNorm tutorial is faster because of **less register spilling**」——**融合的上限由寄存器压力决定，不是由数学决定。**

### 3.7 Liger-Kernel：GeGLU 反向的重算 —— `ops/geglu.py`

```python
@triton.jit
def _geglu_tanh_backward_kernel(dc, a, b, stride, n_cols, BLOCK_SIZE):
    dc_row = tl.load(dc + col_offsets, mask=mask, other=0)
    a_row  = tl.load(a  + col_offsets, mask=mask, other=0).to(tl.float32)
    b_row  = tl.load(b  + col_offsets, mask=mask, other=0)
    # recomputation to save memory
    sqrt_2_over_pi = 0.7978845608028654
    tanh_result = tanh(sqrt_2_over_pi * (a_row + 0.044715 * a_row**3))
    geglu_a = 0.5 * a_row * (1 + tanh_result)
    db_row = dc_row.cast(tl.float32) * geglu_a
    term1 = 0.5 * (1 + tanh_result)
    term2 = 0.5 * a_row * (1 - tanh_result*tanh_result) \
          * (sqrt_2_over_pi * (1 + 3 * 0.044715 * a_row * a_row))
```
注释 `# recomputation to save memory` 一句话说明「融合 + 重算」是同一个设计里的两件事：不存 `tanh_result` 和 `geglu_a`（各 $T\times d_{ff}$），反向多算约 10 FLOPs/元素。**在 1.67 FLOP/B 的算子上，这笔交易的汇率极其划算。**

### 3.8 Megatron-LM：bias 为什么被从 GEMM 里退出来 —— `tensor_parallel/layers.py` + `transformer/mlp.py`

```python
# tensor_parallel/layers.py 的 docstring（ColumnParallelLinear 与 RowParallelLinear 各一份）
skip_bias_add:
    If True, do not add the bias term, instead return it to be added by the
    caller. This enables performance optimizations where bias can be fused with other
    elementwise operations.
```
```python
# transformer/mlp.py
self.linear_fc1 = build_module(..., skip_bias_add=True, ...)   # bias 交给激活融合
self.linear_fc2 = build_module(..., skip_bias_add=True, ...)   # bias 交给 bias-dropout-add 融合
...
if self.activation_func == F.gelu:
    intermediate_parallel = bias_gelu_impl(intermediate_parallel, bias_parallel)
elif self.activation_func == F.silu and self.config.gated_linear_unit:
    intermediate_parallel = bias_swiglu_impl(intermediate_parallel, bias_parallel, ...)
```
**这是「融合边界是一个显式的架构决策」的最好例证**：框架在 Linear 的 API 上开了一个口子，让 bias 能被下游的逐元素链吃掉。

### 3.9 TransformerEngine：norm 融进量化、但融不进 GEMM —— `pytorch/module/layernorm_linear.py`

```python
# module/_common.py
def apply_normalization(inputmat, ln_out, ln_weight, ln_bias, eps,
                        output_quantizer, output_dtype, normalization,
                        fwd_ln_sm_margin, zero_centered_gamma):
    normalization_func = _get_normalization_func(normalization, True)
    return normalization_func(*inputs, eps, ln_out, output_quantizer, ..., fwd_ln_sm_margin, ...)
```
```python
# module/layernorm_linear.py，forward 里
ln_out, mu, rsigma = apply_normalization(...)      # ← kernel 1：归一化 + 量化，一次搞定
...
    ln_out = input_quantizer(ln_out)
gemm_out, *_, reduce_scatter_out = general_gemm(weight, ln_out_total, ...)   # ← kernel 2：GEMM
```
`apply_normalization` 收一个 `output_quantizer`，**归一化 kernel 直接吐出 FP8 张量**，省掉一次全精度中间张量的读写（$T\times d$ 的 2 B/元素读 + 2 B/元素写）。但 `LayerNormLinear` **仍然是两个 kernel**，印证 §2.8 的第 1 条：norm 融不进 GEMM 的 prologue。另外注意 `fwd_ln_sm_margin` 这个参数——**故意给归一化 kernel 少分几个 SM**，把 SM 留给重叠的通信 kernel，这是 SM 级别的资源划分，不在 roofline 模型里。

### 3.10 vLLM：推理侧的融合清单与各自的收益 —— `docs/design/fusions.md`

vLLM 把融合做成一组 `torch.compile` 的 Inductor pass，文档里的表可以整张搬（下面是与本文相关的行；「E2E Speedup」是文档给的 indicative 值，文档同时警告「Speedup depends heavily on the exact model, batch size, and hardware」）：

| 融合 | `PassConfig` 开关 | 融的算子 | 默认开启于 | E2E 加速 | 生效的 `num_tokens` 区间 |
|---|---|---|---|---|---|
| AllReduce + RMSNorm | `fuse_allreduce_rms` | all-reduce → RMSNorm(+residual add)(→quant) | O2（Hopper/Blackwell + TP>1） | **5–20%** | Low |
| Attention + Quant | `fuse_attn_quant` | attention 输出 → FP8/NVFP4 量化 | 默认关 | **3–7%** | Always |
| RoPE + KV-Cache Update | `fuse_rope_kvcache` | rotary → KV cache 写入 | O2（ROCm/AITER） | **2–4%** | Low |
| QK Norm + RoPE | `enable_qk_norm_rope_fusion` | Q/K RMSNorm → rotary | 默认关 | **2–3%** | Low |
| AsyncTP GEMM + collective | `fuse_gemm_comms` | GEMM → reduce-scatter / all-gather → GEMM | 默认关 | **7–10%** | High |
| RMSNorm + Quant | `fuse_norm_quant` | RMSNorm(+residual add) → FP8/FP4 量化 | O1（条件） | **1–4%** | Always |
| SiLU+Mul + Quant | `fuse_act_quant` | SiLU+Mul → FP8/FP4 量化 | O1（条件） | **1–4%** | Always |
| MLA Dual RMSNorm | `fuse_mla_dual_rms_norm` | 成对的 Q/KV RMSNorm(+FP8) → 1 个 kernel | O1（ROCm/AITER） | **1–2%** | Always |

三条可直接引用的判断：
- **量化融合的动机是流量而不是算力**：`fuse_norm_quant` 的描述——「eliminating an intermediate **read/write of the full-precision activation tensor**」；`fuse_act_quant`——「avoiding materialization of the full-precision post-activation tensor」。
- **今天最大的融合收益来自「通信 + 计算」而不是「计算 + 计算」**：AllReduce+RMSNorm 5–20%、AsyncTP 7–10%，都比逐元素融合的 1–4% 大一个量级。这是本文该指出、但要留给通信/并行文章展开的接口。
- **编译器已经比手写 kernel 更强了**：文档两次警告「on NVIDIA, **Inductor actually generates a faster fused kernel than our custom CUDA kernel**. Hence, this fusion is only enabled when either `rms_norm` or `quant_fp8` is using a custom kernel」。**这是本主题最新的事实，也是最容易被过时博客带偏的地方。**

### 3.11 Triton 教程：融合 softmax 的字节账 —— `python/tutorials/02-fused-softmax.py`

见 §2.7 引用的 `naive_softmax` 逐行注释和「theoretical speed-up of ~4x (i.e., $(8MN+4M)/2MN$)」。教程的第一句话就是本文的题眼：「you will learn about: **The benefits of kernel fusion for bandwidth-bound operations.**」

### 3.12 DeepGEMM：tile 对齐写进 API —— `README.md` + `csrc/jit_kernels/heuristics/runtime.hpp`

```cpp
static constexpr int kLegacyMKAlignmentForContiguousLayout = 128;
static int get_theoretical_mk_alignment_for_contiguous_layout(const std::optional<int>& expected_m) {
    if (device_runtime->get_arch_major() != 10) return kLegacyMKAlignmentForContiguousLayout;
    int block_m = 224, mma_step = 32;
    if (expected_m.has_value())
        for (; block_m > 32 and block_m - mma_step >= expected_m.value(); block_m -= mma_step);
    return block_m;
}
```
README：「we concatenate these tokens into a single tensor, referred to as the 'contiguous' layout. Note that **each expert segment must be aligned to the GEMM M block size**」。SM100 上还会根据期望的 $m$ 把 `block_m` 从 224 按 32 的步长往下缩——**tile 大小本身是一个跟着形状调的旋钮**，这是对 §2.11 的直接工程回应。

### 3.13 Megatron-LM：训练侧的融合开关 —— `megatron/training/arguments.py`

全部是「默认开、用 `--no-*` 关」的形式，本身说明这些融合已经是标配：
`--no-masked-softmax-fusion`（"Disable fusion of query_key_value scaling, masking, and softmax."）、`--no-bias-gelu-fusion`、`--no-bias-swiglu-fusion`、`--no-bias-dropout-fusion`、`--no-rope-fusion`、`--no-persist-layer-norm`、`--no-gradient-accumulation-fusion`（"Disable fusing gradient accumulation to weight gradient computation of linear layers"）。
最后一个是另一类融合——把 `grad += ...` 直接融进 wgrad GEMM 的 epilogue，省一次 $d\times d$ 的读改写，属于 §2.8 的「能融进 epilogue」那一类。

另外 `transformer_layer.py` 里有 `recompute_input_layernorm` / `recompute_pre_mlp_layernorm` 两个开关（配合 CUDA Graph 使用），以及注释里提到的「fused reduce-scatter + add + layer-norm + all-gather」——**norm 的重算和通信融合是当前最活跃的两个方向**。

---

## 4. 关键数字（数字 / 条件 / 出处）

### 4.1 硬件常数与 ridge point

| 数字 | 条件 | 出处 |
|---|---|---|
| A100 BF16/FP16 Tensor Core **312 TFLOPS**（624 with sparsity） | SXM4 与 PCIe 同值 | A100 Datasheet JUN21，规格表 |
| A100 HBM 带宽 **1555 / 1935 / 2039 GB/s** | 40GB SXM 与 40GB PCIe / 80GB PCIe / 80GB SXM | 同上 |
| A100 **108 SM，40 MB L2，1.41 GHz** | — | NVIDIA GPU Performance Background Guide |
| H100 SXM BF16 **1,979 TFLOPS（含稀疏）→ dense 989.5**，HBM3 **3.35 TB/s**，700 W | SXM 形态 | nvidia.com/en-us/data-center/h100 规格表 |
| H100 SXM FP8 **3,958 TFLOPS（含稀疏）→ dense 1979** | 同上 | 同上 |
| H100 NVL BF16 **1,671（含稀疏）**，**3.9 TB/s**，94 GB | NVL 形态 | 同上 |
| V100 FP16 Tensor **125 TFLOPS**，DRAM **~900 GB/s**，L2 **3.1 TB/s** | — | NVIDIA GPU Performance Background Guide |
| **ridge point：A100-40 = 200.6，A100-80 = 153.0，H100 SXM = 295.4，V100 = 138.9 FLOP/byte** | BF16/FP16 dense ÷ HBM 带宽 | 本次会话按上表算；V100 的 138.9 与 NVIDIA GEMM Guide 的 `FLOPS:B = 138.9` 完全一致 |
| V100 的 ops:byte **在 40 到 139 之间**，取决于数据来自 L2 还是 DRAM | FP16 | NVIDIA GPU Performance Background Guide 原话 |
| H100 FP8 ridge point **590.7 FLOP/byte** | dense FP8 ÷ 3.35 TB/s | 本次会话计算 |

### 4.2 算术强度

| 数字 | 条件 | 出处 |
|---|---|---|
| GEMM $I = MNK/(MK+NK+MN)$ | **FP16/BF16**（2 字节抵消了 FMA 的 2） | NVIDIA GEMM Guide 公式；本文 §2.4 补了推导 |
| $8192\times128\times8192 \Rightarrow$ **124.1 FLOPS/B（memory limited on V100）** | FP16 | NVIDIA GEMM Guide |
| $8192^3 \Rightarrow$ **2730（math limited）** | FP16 | 同上 |
| attention GEMM 上界 $= d_h$；$S$=4096, $d_h$=128 → **120.5 FLOP/B** | 物化 $\mathbf S,\mathbf P$ 时 | 本文 §2.4 推导；与 Ivanov Fig. 1 的 $S$=512,$d_h$=64 → 102 flop/word 交叉验证一致 |
| 逐元素算子：残差 **0.167**、bias **0.25**、dropout **0.4**、SwiGLU **0.83**、RMSNorm **1.0**、softmax **1.25**、LayerNorm **1.75–2.0**、GeLU **2.25** FLOP/byte | BF16，只数 HBM 流量 | 本文 §2.5 逐个推；残差/bias/dropout/softmax 四项与 Ivanov Fig. 1/Tab. A.1 的 flop/word 值一致（除以 2） |
| 训练 MLP GEMM（$d$=8192, $d_{ff}$=28672, $T$=8192）**3584 FLOP/B** | BF16 | 本次会话计算 |
| MoE 单 expert（$d$=7168, $d_{ff}$=2048），512 token → **387**，128 token → **118 FLOP/B** | BF16 | 本次会话计算 |

### 4.3 Ivanov 2021：BERT-large + V100 的分类账

**统一条件：BERT-large encoder 层，B=8、L=512、N=1024、H=16 heads、P=64；混合精度（FP16 数据 + FP32 累加）；Lassen 超算单节点 4×16GB V100 + NVLINK2；CUDA 10.1.243、cuDNN 7.6.5、PyTorch 1.6.0（内建 transformer）、TF 2.1(IBM PowerAI)+XLA、DeepSpeed 开发版；100 次测量均值。**

| 数字 | 出处 |
|---|---|
| tensor contraction **99.80% flop / 61.0% runtime** | Tab. 1 |
| stat. normalization **0.17% flop / 25.5% runtime** | Tab. 1 |
| element-wise **0.03% flop / 13.5% runtime** | Tab. 1 |
| 「Over a third (**37%**) of the runtime in a BERT training iteration is spent in memory-bound operators」 | §1（口径与 Tab. 1 的 39% 不同，见 §8） |
| 总数据移动减少 **~22.91%** | §6.3 |
| encoder 层前向+反向：比 PyTorch **1.30×**，比 TF+XLA **1.20×**，比 DeepSpeed **1.08×** | §6.3 + Tab. 3 |
| encoder 层时间（ms）：前向 TF+XLA 3.2 / PT 3.45 / DS 2.8 / **Ours 2.63**；反向 5.2 / 5.69 / 4.8 / **4.38** | Tab. 3 |
| MHA 时间（ms）：前向 TF+XLA 1.60 / PT 1.90 / cuDNN 3.86 / **Ours 1.25**；反向 2.25 / 2.77 / **cuDNN 680** / Ours 1.86 | Tab. 2（cuDNN 反向 680 ms 是 300× 的离谱值，论文说它「launches very large numbers of softmax kernels」） |
| 端到端 BERT-large 预训练（Wikipedia，32 节点 128 GPU）：phase 1 **1.18×**、phase 2 **1.22×**、总 **1.19×**；11.4 h → 9.57 h，loss 1.386 vs 1.398 | §A.6 + Fig. 7 |
| 另一配置 B=96、L=128：单层前向+反向 PyTorch **18.43 ms** / DeepSpeed **16.19** / Ours **15.42** | §6.3 |
| 融合 kernel 的单算子加速：BRD **1.90×**、EBSB/BDRLN **1.68–1.70×**、BLNRD **1.58/1.64×**、AIB **1.35×**、SM 1.04× | Tab. A.1 |
| 逐元素算子的 MUE 高达 **42–78**，而 %peak 只有 **0.1–0.5** | Tab. A.1 |
| tensor contraction 的 MUE **一律 < 50**，%peak **16.5–56.2** | Tab. A.1 + §4.1 |
| 融合进 tensor contraction 不划算：CUTLASS 2.1 的 batched MMM 比 cuBLAS **慢约 40 µs**，超过融 bias 的收益 | §A.5.1 |
| 计算 %peak 时用 **125 (T)flop/s Tensor Core 峰值**（tensor contraction）与 **31.4 (T)flop/s 半精度峰值**（其余算子） | §A.3（原文单位写成 Gflop/s，应为 Tflop/s，见 §8） |
| Megatron 报告只达到 **30% of peak flop/s** | §1 引 Shoeybi et al. 2019 |
| 融合规则找到的 12 个融合 kernel（AIB/BAOB/BAIB/SM/BRD/BDRLN/BSB/BLNRD/BDRB/EBSB/BS/BEI） | §A.2 |
| 配置选择用 SSSP，结果在「理想（不可实现）布局」的 **6%** 以内 | §6.1 |
| 成本换算：robust BERT 训练在 AWS 上省 **>$85,000**；GPT-3（$12M 训练成本）可省 **$3.6M 与 >120 MWh** | §1（作者的外推，不是实测） |

### 4.4 Liger-Kernel

| 数字 | 条件 | 出处 |
|---|---|---|
| 「increase multi-GPU **training throughput by 20%** and reduces **memory usage by 60%**」 | 整体宣称 | README |
| Fused Linear kernel「reducing memory usage by up to **80%**」 | 大词表 / 后训练 loss | README |
| Llama 3-8B「~20% faster with over **40% memory reduction**」 | Alpaca，4×A100 + FSDP，HF Trainer | README 示例表 |
| Llama3-8B「15% throughput，**40% memory**」 | MMLU，8×A100 + DeepSpeed ZeRO-3 | 同上 |
| Medusa 5 头「memory **80%↓**，throughput **40%↑**」 | 8×A100 + FSDP | 同上 |
| FSLCE 前向：M=32768 时 CuTe SM90 **49.69 ms / 708 TFLOPS** vs Verl torch fallback **180.01 ms / 195 TFLOPS**（**3.6×**） | **H100 BF16**，$H$=4096，$V$=131072，60 次交错采样中位数，有效 TFLOPS 按 $2MHV$ 计 | README 基准表 |
| FSLCE 前向+反向：M=32768 **211.30 ms / 666 TFLOPS** vs fallback **508.33 ms / 277 TFLOPS** | 同上，有效 TFLOPS 按 $8MHV$ 计 | 同上 |
| B200：cuTile 前向 2.97 / 反向 8.35 / 全程 11.36 ms，**峰值显存 2.64 GiB**；Torch 5.24 / 7.15 / 12.85 ms，**7.22 GiB**（**2.7× 显存**） | 「same shape」（$H$=4096, $V$=131072；M 未明确，见 §8） | README |
| FLCE chunk 常数从 C=1 改到 C=16：B200 全程 **123.4 ms → 24.7 ms（5.0×）**（$V$=128256, $H$=4096, $BT$=8192）；$BT$=4096 **7.9×**；$BT$=1024 **12.9×**；$V$=32000 时只有 2.0× 且 C≥8 后持平 | Blackwell B200，bf16，fwd+bwd | `ops/fused_linear_cross_entropy.py` 顶部注释 |
| logits 显存：Llama-3 形状（$BT$=8192, $H$=4096, $V$=128256）BF16 **1.96 GiB**，朴素路径（BF16 + FP32 upcast + FP32 梯度）**≈9.8 GiB**；$BT$=16384 时 **19.6 GiB**；Liger 基准形状（$BT$=32768,$V$=131072）**40 GiB** | 本次会话计算 | — |
| C=1 时瞬时 logits **0.061 GiB**（= $BT\times H$），C=16 时 **0.98 GiB** | Llama-3 形状，$BT$=8192 | 按代码公式复算 |

### 4.5 vLLM 的融合收益（E2E，文档标注为 indicative）

见 §3.10 的整表。要点：AllReduce+RMSNorm **5–20%**、AsyncTP **7–10%**、Attention+Quant **3–7%**、RoPE+KVCache **2–4%**、QKNorm+RoPE **2–3%**、RMSNorm+Quant / SiLU+Mul+Quant **1–4%**、MLA Dual RMSNorm **1–2%**。文档明确警告这些值「depends heavily on the exact model, batch size, and hardware」。

### 4.6 Tile / wave quantization

| 数字 | 条件 | 出处 |
|---|---|---|
| tile 256×128；$M$=27648、$K$=4096，$N$ 从 128 → 136 时第二个 tile 只有 **8/128 = 6.25%** 有用数据 | A100-SXM4-80GB，CUDA 11.2，cuBLAS 11.4 | NVIDIA GEMM Guide, Fig. 7 |
| 同上的有效率 **136/256 = 53.1%** | — | 本文 §2.11 补算 |
| A100 **108 SM**；$M$=2304、$K$=4096，$N$=1536 → $9\times12=108$ tile = 一整波；$1536<N\le1664$ → **117 tile**，尾波只用 **9/108 = 8.33%** 的 SM | 同上 | NVIDIA GEMM Guide, Fig. 8 |
| 「**GFLOPS roughly halve and duration roughly doubles** from N = 1536 to N = 1544」 | 同上 | 同上 |
| DeepGEMM contiguous 布局的 M 对齐 **128**（SM90 及以前）；SM100 用 `block_m = 224, mma_step = 32` 自适应 | — | `csrc/jit_kernels/heuristics/runtime.hpp` |
| Megatron persistent LayerNorm 只支持 **24 个 hidden size**（1024…65536） | apex fast layer norm | `megatron/core/fusions/fused_layer_norm.py` |
| Megatron fused softmax 要求 `16 < sk <= 4096`、`sq % 4 == 0`、`sk % 4 == 0`、`(b·np) % 4 == 0` 且能被 `batch_per_block` 整除 | fp16/bf16 | `fused_softmax.py: is_kernel_available` |

### 4.7 compute-bound 一侧的实测对照

| 数字 | 条件 | 出处 |
|---|---|---|
| **430 TFLOPs/GPU，BF16 MFU 43%** | Llama 3 405B 预训练，8192 GPU（H100），TP=8/CP=1/PP=16/DP=64，seq 8192，16M token/batch | Llama 3 论文 Tab. 4 |
| 400 TFLOPs/GPU，MFU **41%** | 16384 GPU，DP=128，seq 8192 | 同上 |
| 380 TFLOPs/GPU，MFU **38%** | 16384 GPU，CP=16，**seq 131072** | 同上 |
| 「overall BF16 Model FLOPs Utilization of **38–43%**」，41% vs 43% 的差异归因于「lower batch size per DP group」 | — | Llama 3 §3.3.2 |

**（补）把 MFU 翻译成 roofline**：43% MFU = 430/989.5。缺掉的 57% 里，通信、气泡、重算的额外 FLOPs 各占一部分，**归一化和逐元素算子的带宽墙也占一部分**——Ivanov 在 V100 上量到的是 39% 的时间，这条正是本文要连到并行/流水线文章的接口。

### 4.8 融合的字节账（本文补算）

| 数字 | 条件 |
|---|---|
| naive softmax 读 $5MN+2M$ / 写 $3MN+2M$，融合后各 $MN$，理论 **~4×** | Triton 教程 `02-fused-softmax.py` 注释 |
| pre-norm 子层尾巴（bias→dropout→residual→norm）未融合 **19 B/元素**，融合 **9 B/元素**，**2.1×** | 本文 §2.7 补算，BF16 |
| $d$=8192、$T$=8192 时该处每层每次前向 **1.28 GB → 0.60 GB**，H100 上省 **0.20 ms** | 同上，按 3.35 TB/s |

---

## 5. 常见误解与澄清

1. **「算术强度 = arithmetic intensity = operational intensity」。** Roofline 原文 §3 专门解释了为什么**不用** arithmetic intensity 这个词：「arithmetic intensity and machine balance measure traffic **between the processor and cache**, whereas we want to measure traffic **between the caches and DRAM**」，第二个理由是「the model will work with kernels where the operations are not arithmetic」。今天中文语境里「算术强度」几乎总是指 operational intensity（对 DRAM），但**写文章时应该说明是对哪一级存储算的**，否则同一个 kernel 可以有 L2 版和 HBM 版两个数（V100 的 40 vs 139 就是这么来的）。

2. **「厂商标的 TFLOPS 就是峰值算力」。** A100 datasheet 写的 `312 TFLOPS | 624 TFLOPS*`，`*` 是 with sparsity；H100 页面的 1,979 TFLOPS **已经是带稀疏的**，dense 只有 989.5。**用错这个数，ridge point 会差一倍。** 训练里基本不用 2:1 结构化稀疏，一律取 dense。

3. **「decode 的算术强度是 2」。** 这句话在 FLOP-per-weight-element 的单位下对，在 FLOP/byte 的单位下（也就是 roofline 的单位下）BF16 时是 **1**。这是本主题最常见的单位错误。同理 Ivanov 论文图里的 `flop/IO` 是 **FLOP/word**，直接拿去和 ridge point 比会差 2 倍。

4. **「用 FP8 权重能把 decode 变成 compute-bound」。** 不能。降精度让分子（FLOP/byte）翻倍，但 FP8 的峰值算力也翻倍，**ridge point 同步右移，临界 batch 不变**（§2.2 / §2.8）。FP8 省的是延迟（权重字节少一半 → 每步快一倍）和显存，不是把工作点挪到 roofline 右侧。

5. **「融合就是省显存」。** 融合有三笔独立的账（HBM 往返、kernel launch、中间张量显存，§2.7），**在训练里最大的一笔是 HBM 往返而不是显存**。反过来，Liger 的 FLCE 是显存那一笔占主导的极端例子。混为一谈会导致错误的取舍（比如为了省显存把 chunk 切得太碎，反而 5–13× 变慢，见 §2.9）。

6. **「融合越多越好，最好把整层融成一个 kernel」。** 三条硬边界：(a) GEMM 输出上的跨 tile 归约融不进 epilogue（§2.8 第 2 条）；(b) 融合受寄存器/SMEM 容量限制——Liger 的 `MAX_FUSED_SIZE = 65536 // 2` 注释明说是为了 `less register spilling`，而 Triton 硬上限是 1048576；(c) Ivanov §A.5.1 实测「用稍慢的 CUTLASS 换 bias 融合」是亏的。Ivanov §4 自己也说融合的收益判据有两条（更少的 launch、更少的数据移动），不满足就不融。

7. **「手写 CUDA kernel 总比编译器融合快」。** 已经不成立了。vLLM 文档两次警告：「on NVIDIA, **Inductor actually generates a faster fused kernel than our custom CUDA kernel**」，因此那两个融合 pass 只在用户显式启用了自定义算子时才开。Megatron 的 `jit_fuser` 也已经从 `torch.jit.script`/nvFuser 迁到 `torch.compile`。

8. **「roofline 说 memory-bound，就一定是带宽没吃满」。** 不一定。Ivanov Tab. A.1 的 $QK^\top$：%peak 16.5、MUE 50，两个上界都没顶到，真正的瓶颈是 tensor core 占用率不足（§4.1 原文诊断）。**Roofline 给上界，不给原因**；找原因要靠 ceilings（原文 §4）和 profiler。

9. **「Tab. 1 说 61% 的时间在矩阵乘，所以只有 39% 的优化空间」。** 这是 Amdahl 的错误用法。Ivanov 优化的不只是那 39%——Tab. A.1 显示他们同时通过 **data layout 选择**把 tensor contraction 也加速了（Linear 从 55.4% peak 提到 62.1–67.6%），最终 1.30× 里两部分都有贡献。而且论文自己指出 PyTorch 调的某些 cuBLAS GEMM 算法「**incorrectly perform twice as many FLOPs as necessary**」（§6.3），这不属于三分类里的任何一类。

10. **「注意力是 compute-bound 的，因为它是 $O(S^2)$」。** FLOPs 是 $O(S^2)$，但**算术强度的上界是 $d_h$**（§2.4，$S\to\infty$ 时 $I \to d_h$），$d_h$=128 时上界 128 FLOP/byte，**低于 H100 的 295.4**。序列越长只会让它越接近这个上界，不会越过。所以「长序列让注意力变成 compute-bound」是错的——除非用 FlashAttention 把中间矩阵留在 SRAM 里，换一条斜线（见 `refs/flash-attention.md`）。

11. **「A100 的 ridge point 是 200」。** 只有 40GB SXM/PCIe 版本是 200.6；80GB SXM 是 153.0，80GB PCIe 是 161.2。**差 31%，足以改变一个 borderline kernel 的归类。** 引用时必须带 SKU。

12. **「wave quantization 只在小矩阵上出现」。** NVIDIA 的例子里 $M$=2304、$K$=4096、$N$=1536 已经是相当大的 GEMM，照样在 $N$ 从 1536 涨到 1544 时 GFLOPS 减半。**是 tile 数与 SM 数的余数决定的，与绝对规模无关。**

---

## 6. 与本专栏其他文章的接口

### 6.1 已有文章里讲过、本文只需引用

- **`llm-parallel-overview.mdx:32`** 已经给出一层 dense transformer 的前向 FLOPs $24bSd^2 + 4bS^2d$（前项矩阵乘、后项注意力分数）、权重约 $12d^2$/层、$\Psi \approx 12Ld^2$，以及激活 $sbd(34 + 5as/d)$ 字节。**接口**：本文 §2.4 的 GEMM 算术强度表直接建立在这套记号上（$T=bS$、$d$、$d_{ff}$），写作时**沿用这些符号并链过去，不重新定义**。反过来，那篇的 $24bSd^2$ 与 $4bS^2d$ 两项的比值恰好解释了「为什么长序列下注意力占比上升」，本文可以补一句 roofline 视角：**两项的算术强度差一个数量级（3584 vs 120），所以 FLOPs 占比上升的同时，实际时间占比上升得更快。**
- **`llm-parallel-overview.mdx:98`** 已经指出 TP 之下「LayerNorm、dropout、残差相加在每张卡上重复算，计算量小，但输入激活每张卡一份，占每层 $10\,sbd$ 字节」。**接口**：这句话的下半句（显存）已经讲透，上半句（"计算量小"）正是本文要纠正/深化的地方——**它们计算量小但时间占比大**（Ivanov 的 39%）。本文写这一段时应明确链回去并说「那篇从显存角度看它们是 $10sbd$，本文从时间角度看它们是 25–39%，是同一批算子的两笔账」。
- **`llm-memory-ledger.mdx:51-53`** 的「三种货币」表（重算付 FLOPs、量化付精度、offload 付带宽）和「重算适合**算得快、占得大的逐元素算子（激活函数、归一化）**」。**接口**：本文 §2.5 给出了「算得快」的**定量判据**——算术强度 < 3 FLOP/B 的算子重算几乎白送，因为它们离算力天花板有两个数量级的余量。**账本文章可以引用本文的这张表把"算得快"换成一个数。** 本文则不重复三种货币的框架。
- **`llm-memory-ledger.mdx:57`** 已给出 PCIe 5 单向 ~64 GB/s、NVLink 几百 GB/s、跨机网络几十 GB/s 的量级，以及「每步激活字节数 ÷ 计算时间 = 需要的带宽」这个判据。**接口**：这是 roofline 的同构应用（把斜线换成 PCIe/网络带宽），本文 §2.1 引用 Roofline §7 的「必须用 DRAM 带宽吗」那条 Fallacy 时可以点一句「账本文章已经在 PCIe 上用过同一个模型」。
- **`llm-serving-cache.mdx:17`** 已给出「prefill 成本正比于输入长度、decode 成本正比于输出长度」。**接口**：本文 §2.8 给出这句话的机制版本——**prefill 的 $M=bS$ 落在 roofline 右侧、decode 的 $M=b$ 落在左侧**，两者是同一条 roofline 上的两个点。推理缓存那篇讲的是「怎么少做 prefill」，本文讲的是「为什么这两个阶段本质不同」。**建议在缓存文章开头链到本文的 $b^\* \approx R$ 结论**，因为「KV cache 容量决定并发数、并发数决定 decode 是否 compute-bound」这条因果链的后半段在本文。
- **`refs/flash-attention.md` §2.4** 的 IO 复杂度定理（标准 $\Theta(Nd+N^2)$ vs FA $\Theta(N^2d^2/M)$）与字节表。**接口**：本文 §2.4 给出的是**互补的另一半**——不是「FA 少搬了多少字节」，而是「不用 FA 时算术强度的上界是 $d_h$，在 H100 上数学上不可能 compute-bound」。两者应该互链：FA 那篇给 IO 下界，本文给 roofline 判据。**FA 笔记 §6 已经写了「重算的算术强度（$d$ FLOP/B）远低于 A100 的平衡点（~200 FLOP/B），所以是白送的；本文应给出这个判据」——本文 §2.5 + §2.7 账三就是那个判据，写完后应回去把 FA 笔记那一条的链接补上。**
- **`refs/activation-recompute.md` §2.2** 已经把 $sbh(34+5as/h)$ 逐项拆开。**接口**：本文不重复激活的字节账，只用它来说明「归一化和逐元素算子既是时间大头也是显存大头」。
- **`refs/partial-speculative-decoding.md` §5**（batch 退化与 draft 开销）。**接口**：本文 §2.8 提供投机解码的 roofline 解释（把 $M$ 从 $b$ 提到 $b(k+1)$，往右推），以及**它为什么在大 batch 下失效**——一旦 $b > b^\*$ 已经在右侧，多算的 draft token 就是纯浪费。这条判据本文给，具体的接受率/树结构留给那篇。
- **`refs/partial-pd-disaggregation.md`**。**接口**：PD 分离的 roofline 表述（同一模型两个阶段落在 roofline 两侧）本文给一段，具体的 KV 传输、调度、放置留给那篇。

### 6.2 本文该讲、别处没讲的

- Roofline 模型本体：operational intensity 的定义与「对哪一级存储」这个前提、那条 min 公式、ridge point 的含义、ceilings 的优化顺序含义、8 条 Fallacy 里最有用的两条（§2.1）。**整个专栏目前没有任何一篇讲过 roofline**（grep 确认：`llm-*.mdx` 里 0 处命中 "roofline"/"算术强度"/"memory-bound"）。
- 三个单位（FLOP/byte、FLOP/word、FLOP/参数元素）的换算与陷阱（§2.2）。
- A100/H100 各 SKU 的 ridge point 表，以及「ridge point 每代右移」这个趋势（§2.3）。
- 每一类算子的算术强度**逐个推导**（§2.4、§2.5），特别是 attention GEMM 的 $d_h$ 上界。
- Ivanov 的三分类与 99.8%/61% 这张表（§2.6）。
- 融合的三笔账、pre-norm 层的可融合边界与不可融合的理由（§2.7、§2.8）。
- Liger FLCE 的字节账与分块推导（§2.9）。
- tile / wave quantization（§2.11）。

### 6.3 明确留给别的文章的

- **通信与计算的融合**（AllReduce+RMSNorm、AsyncTP、sequence parallel 的 RS/AG）：vLLM 表里收益最大的两类（5–20%、7–10%），但机制属于并行/通信，**留给并行章的通信重叠那篇**，本文只在 §3.10 列表并指出「今天最大的融合收益在这里」。
- **FlashAttention 的完整推导**：`refs/flash-attention.md` 已有，本文只用它的结论。
- **MoE 的负载均衡与 EP**：本文 §2.4/§2.8 给出「expert 的 $M$ 太小会掉到 memory-bound」和「DeepGEMM 要 pad 到 128」两个定量事实，**MoE 的路由、容量因子、all-to-all 留给 MoE / EP 文章**，模型特有的部分（DeepSeek-V4 的 MoE、Kimi K3 的 MoonEP）留给 `deepseek-v4-05-moe.mdx` / `kimi-k3-08-parallel-moonep.mdx`。
- **MLA / GQA 的具体设计**：本文只给「共享 KV 把 decode attention 的算术强度从 1 乘上共享因子」这一句 roofline 结论，**MLA 的低秩分解、吸收、FlashMLA 留给 `deepseek-v4-01-kv-compression.mdx` 和 `kimi-k3-03-gated-mla.mdx`**。
- **FP8/FP4 训练与推理的数值问题**：本文只用精度换算算术强度（§2.2），量化的误差、scaling 策略、per-block 缩放留给量化那篇。
- **CUDA Graph 与 CPU 开销**：本文只在 §2.7 账二点一句 launch 开销的量级（1–2% E2E），**decode 侧的 CUDA Graph 捕获/重放、persistent batch 留给推理调度文章**。
- **具体 kernel 的编写**（Triton 语法、tile 大小选择、swizzle、TMA）：本文只到「哪些能融、为什么」，**不写 kernel 教程**。

---

## 7. 图的建议

### 图 1（必画）：一层 transformer 的 roofline 散点图

**要表达的机制：transformer 的算子在算术强度轴上不是连续分布的，而是聚成相隔两个半数量级的两团；两团之间的空白决定了优化策略只有两种。**

- log-log 坐标。X 轴 operational intensity（FLOP/byte，范围 0.1 到 10000），Y 轴 achievable TFLOP/s。
- **两条水平线**：H100 BF16 Tensor Core 989.5 TFLOP/s（实线）、非矩阵乘的 FP32 向量峰值（虚线，约 67 TFLOP/s）——**这条虚线是很多 roofline 图漏掉的，而归一化和激活函数只能顶到它**。
- **两条斜线**：HBM 3.35 TB/s（实线）、L2/SMEM（虚线，斜率更陡）——用来表达 FlashAttention 式优化「换一条斜线」的含义。
- **ridge point 用竖直虚线标出 295.4**，旁边标注「H100 SXM」；可以再叠一条 A100-80 的 153.0 做代际对比，用不同颜色。
- **散点**（每个点标算子名 + 算术强度数值，取自 §2.5 的汇总表）：
  - 左团（全部在斜线上，memory-bound）：残差 0.167、bias 0.25、dropout 0.4、SwiGLU 0.83、RMSNorm 1.0、softmax 1.25、LayerNorm 2.0、GeLU 2.25。**点的大小按 Ivanov Tab. 1 的时间占比画**（这一团合计 39%）。
  - 中间孤零零一个点：attention 的 $QK^\top$/$PV$，$S$=4096、$d_h$=128 → 120.5，**明确落在 ridge point 左边**。旁边画一条水平箭头指向 $d_h$=128 的渐近线，标注「$S\to\infty$ 的上界」。
  - 右团（compute-bound）：MLP GEMM 3584、QKV 投影 3511，标注「99.8% 的 FLOPs」。
  - 再加一个 decode 的点：$b$=1 → 1.0 FLOP/byte，和一条从 $b$=1 走到 $b$=1024 的轨迹（$I = bd/(2b+d)$），在 $b^\*$=318 处穿过 ridge point。
- **X 轴上标出 0.167 到 120 之间的空白区**，用一个浅色带子和一行字：「transformer 里没有算术强度在这个区间的算子」。

这张图一张顶三张：它同时说明了「哪些算子 memory-bound」「为什么融合」「decode 为什么慢」。建议做成交互组件放 `src/components/llm/`，让读者能拖 $b$、$S$、$d_h$、切换 A100/H100，实时看点的移动。

### 图 2（必画）：一个 pre-norm 子层尾巴的 HBM 流量图，未融合 vs 融合

**要表达的机制：融合省的不是计算，是同一份数据来回穿越 HBM↔SRAM 边界的次数；以及"能融到哪为止"由迭代空间和 GEMM tile 的边界决定。**

- 画一条粗横线代表 HBM↔片上的边界，上面是 HBM，下面是 SM/SMEM。
- **左半**（未融合，4 个 kernel）：GEMM 输出 → ↓读 → bias → ↑写 → ↓读 → dropout → ↑写（结果 + mask）→ ↓读 ×2 → residual add → ↑写 → ↓读 → RMSNorm → ↑写。每条箭头标字节（2 或 1 B/元素），总计 **19 B/元素**。
- **右半**（融合，1 个 kernel）：GEMM 输出与残差 ↓读（2+2）→ 虚线框里依次是 bias、dropout、add、RMSNorm 四步 → ↑写新残差（2）+ 归一化结果（2）+ mask（1），总计 **9 B/元素**。
- **在两半之间画一条红色的「不可融合边界」竖线**，落在 GEMM 那里，配一行注解：「GEMM 的一个 $(m,n)$ tile 只持有输出行的 $B_N$ 列，而 norm 要沿整行 $N$ 归约 —— 跨 thread block，融不进 epilogue」。同时在左边 GEMM 的入口画一条同样的红线，注解：「norm 也融不进下一个 GEMM 的 prologue —— 每个 $N$ 方向 tile 都要重算一遍，冗余 $\lceil N/B_N\rceil$ 倍」。
- 底部一行小字给具体数：$d$=8192、$T$=8192、BF16 → 1.28 GB → 0.60 GB，H100 上 0.38 ms → 0.18 ms，每层每次前向。
- 可以在旁边挂一个小方框列出 Megatron/Liger 里对应的函数名（`bias_dropout_add_fused_train`、`_fused_add_rms_norm_forward_kernel`），让读者能直接去看代码。

### 图 3（可选，若篇幅允许）：Liger FLCE 的显存条形图 + 分块循环示意

**要表达的机制：一个中间张量能否不物化，取决于消费它的算子能不能和产生它的算子放进同一个 tile 循环；$V/H$ 这个放大倍数决定了这件事在 LM head 上有多值钱。**

- 上半：**两根堆叠条形图**（同一 y 轴，GiB）。左「PyTorch 路径」：hidden 0.06 + logits(BF16) 1.96 + logits(FP32) 3.91 + grad(FP32) 3.91 ≈ **9.8 GiB**。右「Liger FLCE」：hidden 0.06 + 瞬时 logits 0.98（C=16）/0.06（C=1）+ grad_weight 0.98 ≈ **2.0 / 1.1 GiB**。条形上标 Llama-3 形状（$BT$=8192, $H$=4096, $V$=128256）。
- 下半：分块循环的示意——一条长条代表 $[BT, H]$ 的输入，切成 `num_chunks` 段；每段旁边画一个小方块 $[\text{chunk}, V]$ 表示瞬时 logits，方块里画一个「就地覆盖」的回环箭头（logits → dlogits）；两个输出箭头分别指向 $[BT,H]$ 的 grad_input 和 $[V,H]$ 的 grad_weight（后者画成累加）。
- 右侧一个小折线图：C 从 1 到 32，一条线是峰值显存（单调升），一条线是 B200 实测时间（123.4 → 24.7 ms，在 C=16 处拐弯）。**这张小图是全文「省显存和跑得快是同一个旋钮两头」这句话的证据。**

---

## 8. 待确认 / 没查到的点

1. **H100 的规格来自网页而不是 whitepaper。** 本地 `h100.pdf` 抓的是 nvidia.com 的页面外壳（68 页导航菜单，转出的 `h100.txt` 里 `grep -i "TFLOPS\|bandwidth\|HBM"` 零命中），规格表是 WebFetch `https://www.nvidia.com/en-us/data-center/h100/` 得到的。**BF16 1,979 TFLOPS 标注为「with sparsity」，dense 按除以 2 得 989.5——这个除法是我做的推断，NVIDIA 页面本身没有单独列 dense 数。** 写作前建议核对 *NVIDIA H100 Tensor Core GPU Architecture Whitepaper*（有 dense/sparse 两栏的表）。同理 H100 的 HBM3 带宽有 3.35 TB/s（80GB SXM）和 3.9 TB/s（NVL 94GB）两个数，还有 H200 的 4.8 TB/s，选哪个要看文章的叙事。

2. **Ivanov Tab. A.1 的 %peak 列与 §A.3 声明的峰值对不上。** §A.3 说 tensor contraction 按「125 Gflop/s Tensor Core peak」（单位显然是笔误，应为 **T**flop/s）计算 %peak。但反推：Q,K,V 行 25.782 Gflop / 333 µs = 77.4 TFLOP/s，除以 56.2% 得 **137.5** TFLOP/s；Linear 行 34.360/451 µs = 76.2，除以 55.4% 也得 **137.5**。**多行一致地指向 137.5 而不是 125**，我没能找到这个数的来源（V100 的 boost 时钟变体？不同的 FLOP 计数惯例？）。引用 %peak 列时应照抄论文的数并注明「按论文口径」，不要自己反推峰值。

3. **Ivanov 的 37% 与 39% 口径不一致。** §1/摘要说「Over a third (37%) of the runtime in a BERT training **iteration**」，Tab. 1 是 25.5+13.5 = 39%（BERT **encoder 层**）。前者应该包含 embedding、loss 等未优化的部分，但论文没有明写换算关系。写作时二选一并注明范围。

4. **NVIDIA GEMM Guide 的 tile quantization 段落我只拿到要点，没拿到逐字原文。** WebFetch 的第一次回答里出现了「1.5x as many arithmetic operations」这句，第二次结构化提取时没有复现，**我判断那是摘要器的产物，已从笔记里剔除**。§2.11 里的「有效率 53.1%」是我自己补算的（标了「补」）。若正文要引用具体百分比，应亲自打开该页确认 Figure 7 附近的原文。

5. **Liger README 的 B200 表「for the same shape」指哪个 M 不明确。** 上文的表格是 $H$=4096、$V$=131072，M 从 2048 到 32768 都有；B200 那张只有一行（cuTile 11.36 ms / 2.64 GiB vs Torch 12.85 ms / 7.22 GiB）没标 M。**引用 2.64 vs 7.22 GiB 时必须说明 M 未知**，或者干脆改用我自己按公式算的 Llama-3 形状数字（§4.4 最后两行）。

6. **kernel launch 开销我没有拿到一个带出处的微秒数。** 只有 vLLM 文档「2 launches → 1 launch，E2E 1–2%」这种间接量级，和 Ivanov Tab. A.1 里逐元素 kernel 34–37 µs 的下限（那是 4.19M 元素的搬运时间，不是纯 launch）。网上流传的「CUDA kernel launch 约 3–10 µs」我**没有找到一手出处**，正文里不要写具体数字，只写量级和相对占比。

7. **`fused_softmax.py` 的注释与代码不一致**：`and 16 < sk <= 4096  # sk must be 16 ~ 2048`——代码写 4096，注释写 2048。上游历史遗留，引用时以代码为准并注明。

8. **LayerNorm/GeLU 的 FLOP 计数没有权威口径。** 我按 Megatron/Liger 的 kernel 表达式逐项数（LayerNorm 7–8、GeLU 9+tanh、SwiGLU 5、softmax 5），但 tanh/exp/rsqrt 这些超越函数在不同的计数惯例下记 1 到 20 不等。**这只影响这些算子算术强度的绝对值（1 到 5 FLOP/B 之间），不影响「它们都远在 ridge point 左边」这个结论**，因为哪怕把 tanh 记 20，GeLU 也只有 6 FLOP/B，离 295.4 还差 49 倍。正文里应该说明计数惯例。

9. **「非矩阵乘峰值」我只有 Ivanov 的 V100 数（31.4 TFLOP/s FP16 向量），没有 H100 的对应数。** 图 1 里那条虚线的高度需要确认——H100 的 FP32 向量峰值是 67 TFLOP/s（规格表的「FP32」行），FP16 向量应为 134，但 SFU（exp/tanh/rsqrt）的吞吐更低，具体数字要查 *CUDA C++ Programming Guide* 的 "Arithmetic Instructions" 吞吐表（每 SM 每 clock 的 special function 指令数）。`refs/flash-attention.md` §8 第 4 条也留了同一个未解问题（A100 SFU 约 2.4 TFLOPs 是按 FA3 脚注类推的），**两篇笔记应该一起把这个数查实**。

10. **CUTLASS 「比 cuBLAS 慢 40 µs」的时效性。** Ivanov 用的是 CUTLASS 2.1 + CUDA 10.1（2020）。今天 CUTLASS 3.x/4.x 有 Hopper/Blackwell 的 warp-specialized + TMA 内核，与 cuBLASLt 的差距已大幅缩小，而且 epilogue fusion 的生态（EVT）成熟了很多。**正文引用这条结论时必须标年份和版本，并说明"今天可能已经不成立"**；理想情况应该补一个 2026 年的对照实验或找一篇更新的测量。

11. **FP4 / Blackwell 的 ridge point 没算。** B200/GB200 的规格（FP4 峰值、HBM3e 8 TB/s）我没有在本地资料里找到一手来源，只有 Liger README 里提到 B200 的实测时间。如果文章要覆盖 Blackwell，需要单独查 NVIDIA Blackwell Architecture Whitepaper。

12. **Roofline 原文是 2008 年的技术报告（UCB/EECS-2008-134），CACM 2009 的正式版本内容略有差异**（首页脚注写「Submitted to CACM April 2008. Revised August and October 2008」）。本笔记的章节号、图号、Table 号全部按技术报告版；引用 CACM 版时页码和图号可能对不上。

13. **Ivanov Fig. 2 的具体标注我只提取到零散数字**（34G、86G、17M、38M、4M、1/3），完整的每算子 flop 与 flop/IO 对应关系没有从 PDF 文本里可靠还原（图里的文字被打散了）。§2.6 表格用的是 Fig. 1（MHA）和 Tab. A.1 的数，这两处是可靠的。若正文要画「一层的 flop/IO 分布」，应该直接看 PDF 的 Fig. 2 而不是转出的 txt。

14. **本文没有做任何实测。** 所有算术强度都是理论下界（假设每个元素只从 HBM 读一次）。真实 kernel 因为 tile 重复读、L2 命中、padding 等因素，实际算术强度会偏离——Ivanov Tab. A.1 里 PyTorch 的实际 Gflop 常常高于理论值（论文归因于 cuBLAS 的 padding、通用方法的额外运算，以及「some cuBLAS GEMM algorithms **incorrectly perform twice as many FLOPs as necessary**」）。**正文应明确说这是"理想下界"，实测会更差。** 如果时间允许，用 Nsight Compute 在一张 H100 上跑一遍 §2.5 表里的算子、量出实际的 `dram__bytes.sum` 与 `sm__sass_thread_inst_executed_op_*`，把理论列和实测列并排放，会是这篇文章最有分量的一张表。
