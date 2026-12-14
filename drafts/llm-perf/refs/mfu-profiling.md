# MFU 怎么算、丢掉的那一半去哪了

## 0. 一句话：这篇要解决什么问题

一次训练迭代的 FLOPs 是可以闭式写出来的（$96Bslh^2(1+\frac{s}{6h}+\frac{V}{16lh})$），卡的峰值算力是手册上的常数，两者一除就是「利用率」——但这个除法有三种口径（MFU / HFU / TFLOP/s per GPU），分子分母各有四五处约定（重算算不算、causal 打不打对折、词表算不算、峰值取 dense 还是 sparsity、量化后拿哪个峰值），换一种约定数字能差 1.3 倍甚至 2 倍。这篇要做两件事：**把公式从每一次矩阵乘推到闭式，并把每一处约定钉死到某篇论文的公式号或某个仓库的函数名**；然后把「实测 40%、丢掉的 60%」拆成七个可指认的桶（流水线气泡、未重叠通信、kernel 间空隙、数据加载、checkpoint、重算、故障与掉队），说清每一桶在 PyTorch profiler / Kineto trace 里看哪一行、哪个指标。

---

## 1. 一手资料清单（URL + 版本/commit + 读了哪些部分）

### 论文

| 简称 | 出处 | 读了哪些部分 |
|---|---|---|
| **Narayanan 2021**（Megatron 论文） | *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, arXiv **2104.04473**, SC'21。本地 `scratchpad/megatron2104.txt` | §5.1（式 (2) 参数量、式 (3) FLOPs、Table 1 弱扩展、Training Time Estimates 式 (4)）、§5 开头的硬件描述（Selene, A100 312 TFLOP/s）、**APPENDIX: FLOATING-POINT OPERATIONS**（整节，逐项推导） |
| **PaLM** | *PaLM: Scaling Language Modeling with Pathways*, arXiv **2204.02311**。本地 `scratchpad/palm.txt` | §2.1 Table 1（模型形状）、**§4.1 Training Efficiency**（MFU 的提出与对 HFU 的批评、Table 3）、§4 跨 pod 的 1.95× 段、**Appendix B Compute Usage and Environmental Impact**（MFU 公式、逐个模型的算式、Table 22 TFLOPs/token） |
| **Korthikanti 2022**（Megatron 序列并行 + selective recompute） | *Reducing Activation Recomputation in Large Transformer Models*, arXiv **2205.05198**。本地 `scratchpad/ar5iv_2205.05198.txt`（ar5iv HTML 转文本，含公式编号） | §6.1–6.3（Table 3 配置、Table 4 单层时间、**Table 5 MFU/HFU 四行**、8-way DP 的掉点）、**Appendix A FLOPs Calculation**（式 (7) model FLOPs、式 (8) hardware FLOPs、式 (9) 比值） |
| **Llama 3** | *The Llama 3 Herd of Models*, arXiv **2407.21783v3**。本地 `scratchpad/llama3.txt` + `scratchpad/pdf/llama3.pdf` | §3.2 Table 3（8B/70B/405B 形状）、§3.2.1（3.8e25 FLOPs 预算）、**§3.3.1 Training Infrastructure**（16K H100、700W、Tectonic 存储与 checkpoint 1MB–4GB/GPU）、**§3.3.2 Parallelism**（**Table 4：三种配置的 TFLOPs/GPU 与 BF16 MFU**、4D 并行、气泡比 $\frac{PP-1}{V\cdot M}$、CP 的 all-gather 选择）、§3.3.3 NCCLX、**§3.3.4 Reliability**（>90% effective training time、Table 5 中断分类、掉队者、昼夜 1–2% 波动） |
| **DeepSeek-V3** | *DeepSeek-V3 Technical Report*, arXiv **2412.19437v1**（WebFetch 取回 PDF，本地转成 `scratchpad/dsv3.txt`） | 摘要、**Table 1 训练成本**（2664K/119K/5K/2788K H800 GPU-hours）、§1 的「每 1T token 180K H800 GPU 小时、2048 卡上 3.7 天」、§3.2.1 DualPipe + **Table 2 气泡对比**、§3.5.1（**20/132 SM 用于通信**）、§4.2 Hyper-Parameters（61 层、$h$=7168、$n_h$=128、$d_h$=128、$d_c$=512、$d_c'$=1536、$d_h^R$=64、seq 4K、MTP depth 1、671B/37B） |
| **Kaplan 2020**（Scaling Laws） | arXiv **2001.08361**。本地 `scratchpad/2001.08361.txt` | §2.1（式 (2.1) $N\approx 12n_{layer}d_{model}^2$、式 (2.2) $C_{forward}\approx 2N+2n_{layer}n_{ctx}d_{model}$、**Table 1 逐算子参数量与 FLOPs**、"$C\approx 6N$" 的那句） |
| **DeepSeek LLM** | arXiv **2401.02954**。本地 `scratchpad/2401.02954.txt` | §3.1（式 (2)：$6N_1$、$6N_2$、$M$ 三种口径；**Table 3** 七个模型形状下 $6N_1/M$、$6N_2/M$ 的比值） |
| NVIDIA A100 datasheet | 本地 `scratchpad/a100.txt`（PDF 转文本） | 规格表：BFLOAT16 Tensor Core **312 TFLOPS \| 624 TFLOPS\***，脚注 "\* With sparsity" |

### 代码

| 仓库 | 版本 | 文件 / 函数 |
|---|---|---|
| **NVIDIA/Megatron-LM** | 本地 `scratchpad/Megatron-LM`，commit `b1fe7599e18a213292600177ad7ff290a1127160`（2026-09-05），`megatron/core/package_info.py` 里 `VERSION = (0, 20, 0)` | `megatron/training/training.py`（本地副本 `scratchpad/code/megatron_training.py`，行号一致）：`num_floating_point_operations()` (L821)、内部 `transformer_flops()` (L1028)、`attn_layer_flops()` (L881)、`moe_layer_flops()` (L864)、`mlp_layer_flops()` (L859)；throughput 计算 L3648；`compute_throughputs_and_append_to_progress_log()` L3820。`README.md` L88–125 的 benchmark 段。`megatron/core/pipeline_parallel/schedules.py` 的 `forward-compute` / `backward-compute` timer |
| **pytorch/torchtitan** | 本地 `scratchpad/torchtitan`，commit `60d0f7a258611e28367401659696694c27db22c4`（2026-09-05） | `torchtitan/models/utils.py`：`quadratic_attention_flops_per_token()` (L416)、`delta_rule_flops_per_token()` (L449)、`get_nparams_and_active_nparams()` (L480)。`torchtitan/models/llama3/model.py:85 get_nparams_and_flops()`。`torchtitan/models/deepseek_v3/model.py:195 get_deepseek_v3_nparams_and_flops()`。`torchtitan/components/metrics.py:480–544`（MFU / tflops / data_loading 指标）。`torchtitan/tools/utils.py:143 get_peak_flops()`。`torchtitan/tools/profiler.py`（`torch.profiler.schedule`）。`torchtitan/trainer.py:702–714`（data loading 计时） |
| **karpathy/nanoGPT** | 本地 `scratchpad/code/nanogpt_model.py` | `GPT.estimate_mfu()` (L289–303)、`GPT.get_num_params()` (L150–160) |
| **facebookresearch/HolisticTraceAnalysis** | 本地 `scratchpad/HolisticTraceAnalysis`，commit `f9b2437180e37551a4e1aa4254dc8e7699ca046a`（2026-05-21） | `docs/source/features/`：`temporal_breakdown.rst`、`idle_time_breakdown.rst`、`kernel_breakdown.rst`、`comm_comp_overlap.rst`、`cuda_kernel_launch_stats.rst`、`augmented_counters.rst`、`cupti_counter_analysis.rst`、`lightweight_critical_path_analysis.rst`。实现：`hta/analyzers/breakdown_analysis.py`（`get_temporal_breakdown` L658、`_analyze_idle_time_for_stream` L745）、`hta/utils/utils.py`（`KernelType`/`IdleTimeType` L20–31）、`hta/common/types.py` L103–200（kernel 归类的正则）、`hta/analyzers/cupti_counter_analysis.py` L12–15（SASS 指令 → FLOPs 权重）、`hta/trace_analysis.py:586`（`consecutive_kernel_delay: int = 30`） |

### 已有的姊妹笔记（避免重复）
`drafts/llm-perf/refs/activation-recompute.md`（重算的三种粒度、$sbh(34+5as/h)$、full/selective 的 FLOPs 代价）、`flash-attention.md`、`partial-speculative-decoding.md`、`partial-pd-disaggregation.md`。

---

## 2. 核心机制与推导

### 2.1 唯一的原子：一次矩阵乘 $2mnk$

Narayanan 2021 附录第一句就把整篇的记账单位定死了：

> A $A_{m\times k}\times X_{k\times n}$ matrix multiplication requires $2\times m\times k\times n$ FLOPs (factor of 2 needed to account for multiplies and adds).

即 $C = AX$ 的每个输出元素是 $k$ 次乘 + $k$ 次加（准确说 $k$ 乘 $k-1$ 加，忽略那个 $-1$），共 $mn$ 个输出元素，$2mnk$。**这个 2 是 multiply-accumulate 的 2，后面还会出现好几个 2 和 3，别混。** PaLM 附录 B 用同一句话表述：「each matmul performs one multiplication and one addition per pair of input values」。

Megatron 代码里这个常数有名字（`training.py:1085–1086`）：

```python
# - 2x: A GEMM of a m*n tensor with a n*k tensor requires 2mnk floating-point operations.
fma_expansion_factor = 2
```

后面所有公式都只是「把模型里的矩阵乘一个个列出来，每个套 $2mnk$，加起来」。三个约定要先声明清楚，因为各家在这三处分歧：

1. **非矩阵乘算子（softmax、LayerNorm/RMSNorm、GELU/SwiGLU 的逐元素部分、dropout、残差加、RoPE）一律不计。** Narayanan 2021 §5.1：「This is a lower bound for the true FLOP count but should be close to the actual value.」Kaplan Table 1 的脚注同样说「Sub-leading terms such as nonlinearities, biases, and layer normalization are omitted」。注意这条只影响 FLOPs 计数，不影响时间——这些算子是 memory-bound 的，占的是墙钟时间不是 FLOPs，正是 MFU 掉下来的原因之一（§2.12）。
2. **精度不区分。** Narayanan 2021 §5.1：「We count a FLOP as a floating-point operation regardless of precision.」一次 FP8 乘加和一次 FP32 乘加都算 2 FLOPs。这条在分子上无害，在分母上是雷（§2.11）。
3. **embedding lookup 不计**（是 gather 不是 matmul），但 **de-embedding / lm_head 是真矩阵乘，要计**。Kaplan Table 1 里 Embed 行的 FLOPs 写的是 $4d_{model}$（只是加位置编码之类），De-embed 行是 $2d_{model}n_{vocab}$。

### 2.2 前向 $2N$、反向 $4N$：为什么反向恰好是前向的两倍

取模型里任意一个权重矩阵 $W\in\mathbb{R}^{m\times n}$，一个 token 的前向是 $y = Wx$（$x\in\mathbb{R}^n$，$y\in\mathbb{R}^m$）。

- **前向**：$m\times n$ 乘 $n\times 1$，$2mn$ FLOPs = $2\times(\text{这个矩阵的参数量})$。
- **反向 dgrad**（对输入的梯度，要往上一层传）：$\dfrac{\partial L}{\partial x} = W^\top \dfrac{\partial L}{\partial y}$，$n\times m$ 乘 $m\times1$，$2mn$。
- **反向 wgrad**（对权重的梯度，交给优化器）：$\dfrac{\partial L}{\partial W} = \dfrac{\partial L}{\partial y}\,x^\top$，外积 $m\times1$ 乘 $1\times n$，$2mn$。

所以**每个 GEMM 在一次训练迭代里被做三遍**，前向一遍、反向两遍，反向恰好是前向的 2 倍。这就是 6：$2mn + 4mn = 6mn = 6\times|W|$。对所有权重矩阵求和：

$$
C_{\text{fwd}} \approx 2N,\qquad C_{\text{bwd}} \approx 4N,\qquad C_{\text{fwd+bwd}} \approx 6N \quad \text{(FLOPs per token)}.
$$

Megatron 代码把这个 3 也命名了（`training.py:1082–1084`）：

```python
# - 3x: Each GEMM in the model needs to be performed 3 times (forward pass,
#       backward wgrad [weight gradient], backward dgrad [data gradient]).
forward_backward_expansion_factor = 3
```

三处补充【补】：

- **最底层那个矩阵的 dgrad 其实不需要算**（embedding 的输入是整数 id，没有梯度），所以严格说反向少了一个 $2mn$。相对整个模型可以忽略。
- **优化器 step 的 FLOPs 不算在内**。Adam 每参数约 10 次逐元素运算，$\sim 10N$ per **step**（不是 per token）。一步的 token 数是 $B\cdot s$（几百万），所以摊到每 token 是 $10N/(Bs)$，相对 $6N$ 是 $10/(6Bs)\sim 10^{-6}$ 量级，完全可以忽略。**但它的时间不能忽略**，因为它是纯 memory-bound 的（Megatron 有专门的 `timers('optimizer')`）。
- **梯度累积不改变这个账**：micro-batch 拆分只是把同样的 GEMM 拆小，总 FLOPs 不变。

Kaplan 2020 §2.1 的原话（这是 $6N$ 最常被引用的出处）：

> Accounting for the backwards pass (approximately twice the compute as the forwards pass), we then define the estimated non-embedding compute as $C \approx 6N$ floating point operators per training token.

配套的 $N$ 定义（式 2.1）：$N \approx 2 d_{model}n_{layer}(2d_{attn} + d_{ff}) = 12 n_{layer}d_{model}^2$（取标准的 $d_{attn}=d_{ff}/4=d_{model}$）。逐项验证：注意力 Q/K/V/O 四个 $d\times d$ 矩阵 = $4d^2$，MLP 两个 $d\times 4d$ 矩阵 = $8d^2$，合计 $12d^2$ 每层。**这也正是专栏[并行总览](/2026/09/05/llm-parallel-overview/)里写的 $\Psi\approx 12Ld^2$。**

### 2.3 逐项推 $96\,Bslh^2\left(1+\dfrac{s}{6h}+\dfrac{V}{16lh}\right)$

Narayanan 2021 附录逐项列的是**一层的前向**（记号：$B$ 训练 batch size、$s$ 序列长、$l$ 层数、$h$ hidden size、$V$ 词表）。把每一项的矩阵形状补出来【补】：

| 子模块 | 矩阵乘形状（一个 micro-batch） | 论文给的 FLOPs | 来源 |
|---|---|---|---|
| Q、K、V 投影 | 三次 $(Bs\times h)\cdot(h\times h)$ | $3\times 2Bsh^2 = 6Bsh^2$ | "key, query, and value transformation (6𝐵𝑠ℎ² operations)" |
| 注意力分数 $QK^\top$ | 每头 $(s\times d_{head})\cdot(d_{head}\times s)$，$a$ 个头 ⇒ 合起来 $(Bs\times h)\cdot(h\times s)$ 的批量形式 | $2Bs^2h$ | "attention matrix computation (2𝐵𝑠²ℎ operations)" |
| $\text{softmax}(S)\,V$ | 每头 $(s\times s)\cdot(s\times d_{head})$ | $2Bs^2h$ | "attention over values (2𝐵𝑠²ℎ operations)" |
| 输出投影 $O$ | $(Bs\times h)\cdot(h\times h)$ | $2Bsh^2$ | "post-attention linear projection (2𝐵𝑠ℎ² operations)" |
| MLP（$h\to 4h\to h$） | $(Bs\times h)(h\times 4h)$ + $(Bs\times 4h)(4h\times h)$ = $8Bsh^2 + 8Bsh^2$ | $16Bsh^2$ | "increases the hidden size to 4ℎ and then reduces it back to ℎ; this requires 16𝐵𝑠ℎ² FLOPs" |
| **一层前向合计** | | $\mathbf{24Bsh^2 + 4Bs^2h}$ | 论文原句 |

注意 $QK^\top$ 和 $PV$ 那两项**没有对 causal mask 打对折**——满矩阵计。这是 2021 年立下的约定，后面会看到 Megatron 自己在 2025 年的代码里改了（§2.8、§3.2），而 torchtitan 明确保留了原约定（§3.6）。

接下来乘倍数。论文原句：

> The backward pass requires double the number of FLOPs since we need to calculate the gradients with respect to both input and weight tensors. In addition, we are using activation recomputation, which requires an additional forward pass before the backward pass. As a result, the total number of FLOPs per transformer layer is $4\times(24Bsh^2+4Bs^2h) = 96Bsh^2\left(1+\frac{s}{6h}\right)$.

拆开这个 4：**1（前向）+ 2（反向）+ 1（重算的那次前向）= 4**。所以

$$
4\times 24Bsh^2 = 96Bsh^2,\qquad
4\times 4Bs^2h = 16Bs^2h .
$$

把第二项写成第一项的倍数，就得到括号里的第一个修正项：

$$
\boxed{\ \frac{16Bs^2h}{96Bsh^2} = \frac{s}{6h}\ }
$$

**$s/(6h)$ 的物理含义**：注意力分数那两个 $s\times s$ 矩阵乘相对于所有 $h\times h$ 投影的比重。分母的 6 = 24/4，即「一层里 token-linear 的 GEMM 是注意力二次项的 6 倍（在 $s=h$ 时）」。序列越长这项越大，hidden 越宽这项越小。$s = 6h$ 时注意力和其余部分各占一半。

再看词表项。论文：

> The other main contributor to the FLOP count is the logit layer in the language model head... The required FLOPs for this operation is $2BshV$ in the forward pass and $4BshV$ in the backward pass, resulting in $6BshV$ FLOPs in total.

注意这里是 **$2+4=6$，没有那个额外的 $\times 1$ 重算**——logit 层不在重算的段里（重算的边界通常在 transformer layer 上，lm_head 单独处理）。整个模型 $l$ 层，把 logit 项写成 transformer 项的倍数：

$$
\boxed{\ \frac{6BshV}{96Bslh^2} = \frac{V}{16lh}\ }
$$

分母 16 = 96/6。反过来验证：$96Bslh^2\cdot\frac{V}{16lh} = 6BshV$ ✓。

合起来就是 Narayanan 2021 式 (3)：

$$
F = 96\,B\,s\,l\,h^2\left(1 + \frac{s}{6h} + \frac{V}{16lh}\right)
$$

**这条公式最容易被误读的一点**：它是 **hardware FLOPs**（含全量重算），不是 model FLOPs。§5.1 说得很清楚：「equation (3) assumes activation recomputation and takes into account the floating-point operations associated with the extra forward pass」。所以论文 Table 1 里那个著名的「52% of peak」是 **HFU 52%**，不是 MFU 52%（详见 §2.7 与 §5 误解 1）。

配套的参数量公式（式 (2)，同一节）：

$$
P = 12lh^2\left(1 + \frac{13}{12h} + \frac{V+s}{12lh}\right)
$$

主项 $12lh^2$ 与 Kaplan 一致；$13/(12h)$ 是 bias、LayerNorm 之类的一阶项；$(V+s)/(12lh)$ 是词表 embedding + 位置 embedding。

### 2.4 Korthikanti 的 model / hardware 双公式（把重算从公式里拆出来）

Korthikanti 2022 附录 A 沿用同一套逐项列表（原话：「we follow the derivation from Narayanan, et.al.[13]」），但**把重算的那次前向从公式里拿掉**，于是得到不含重算的版本（式 (7)，$v$ 是词表，$L$ 是层数）：

$$
\text{model FLOPs per iteration} = 72\,B\,L\,s\,h^2\left(1 + \frac{s}{6h} + \frac{v}{12hL}\right)\tag{7}
$$

对照：$72 = 3\times 24$（前向 1 + 反向 2，不重算）。词表项也自洽：$72\cdot\frac{v}{12hL} = \frac{6v}{hL}$，乘以 $BLsh^2$ 得 $6Bshv$ —— 和 Narayanan 的 $96\cdot\frac{V}{16lh}$ 得到的 $6BshV$ **完全相同**。两篇论文的括号系数不同（$16lh$ vs $12hL$）只是因为括号外的常数不同（96 vs 72），绝对值一致。

然后**只**把 selective recompute 的额外 FLOPs 加回去（式 (8)）：

> Selective activation recomputation requires an additional forward pass attention matrix computation ($2Bs^2h$ operations) and attention over values ($2Bs^2h$ operations).

$$
\text{hardware FLOPs per iteration} = 72\,B\,L\,s\,h^2\left(1 + \frac{s}{3h} + \frac{v}{12hL}\right)\tag{8}
$$

$s/6h \to s/3h$：注意力二次项从「fwd + 2×bwd」的 3 份变成 4 份，$4/3\times$。于是（式 (9)）

$$
\frac{\text{hardware FLOPs}}{\text{model FLOPs}} \approx 1 + \frac{s}{6h}\qquad(\text{selective recompute})
$$

条件是 $3h\gg s$、$12hL\gg v$。

> ⚠️ 这里有个内部不一致，`activation-recompute.md` 第 8 节已经记过：正文说 selective 只多两个 $2Bs^2h$（每层共 $4Bs^2h$），但式 (8) 减式 (7) 是 $72BLsh^2\cdot\frac{s}{6h} = 12BLs^2h$，每层 $12Bs^2h$，是 3 倍。可能是把重算段的 fwd+bwd 都算作 hardware FLOPs 了。引用时用式 (9) 的结论（有 Table 5 实测背书，见下）比用中间步骤安全。

### 2.5 $C \approx 6ND$：什么时候能扔掉注意力项

把 §2.2 的每 token $6N$ 乘上训练 token 总数 $D$：

$$
C \approx 6ND
$$

这是所有 scaling law 和「训练成本」估算的地基。它相当于在 §2.3 的公式里**只保留主项 $72Bslh^2$、扔掉 $s/(6h)$ 和词表项、且不含重算**——因为 $72Bslh^2 = 6\cdot(12lh^2)\cdot Bs = 6N_{\text{non-emb}}\cdot(\text{token 数})$。

**误差有多大？** DeepSeek LLM（2401.02954）§3.1 专门量化了这件事，并给出三种口径（式 (2)）：

$$
6N_1 = 72\,n_{layer}d_{model}^2,\qquad
6N_2 = 72\,n_{layer}d_{model}^2 + 6\,n_{vocab}d_{model},\qquad
M = 72\,n_{layer}d_{model}^2 + 12\,n_{layer}d_{model}\,l_{seq}
$$

- $N_1$ = Kaplan 的非 embedding 参数量；$N_2$ = Hoffmann/Chinchilla 的全参数量（含 embedding）；
- $M$ = 「non-embedding FLOPs/token」，**含注意力二次项、不含词表**，DeepSeek 主张用 $C = MD$ 取代 $C=6ND$。
- 论文原话：「since both $6N_1$ and $6N_2$ do not account for the computational overhead of attention operation, and $6N_2$ also includes the vocabulary computation, which contributes less to the model's capacity, they both have significant approximation errors under certain settings.」

**$M$ 就是 $6N_1$ 乘上 $(1+\frac{s}{6h})$**【补】：$\frac{12n_{layer}d\,l_{seq}}{72 n_{layer}d^2} = \frac{l_{seq}}{6d}$。所以 $6N_1/M = 1/(1+\frac{s}{6h})$ —— 又是同一个 $s/(6h)$。

Table 3（$n_{vocab}=102400$，$l_{seq}=4096$）：

| $n_{layer}$ | $d_{model}$ | $N_1$ | $N_2$ | $M$ | $6N_1/M$ | $6N_2/M$ | $1/(1+s/6d)$【补·自算】 |
|---|---|---|---|---|---|---|---|
| 8 | 512 | 25.2M | 77.6M | 352M | 0.43 | 1.32 | 0.4286 |
| 12 | 768 | 84.9M | 164M | 963M | 0.53 | 1.02 | 0.5294 |
| 24 | 1024 | 302M | 407M | 3.02B | 0.60 | 0.81 | 0.6000 |
| 24 | 2048 | 1.21B | 1.42B | 9.66B | 0.75 | 0.88 | 0.7500 |
| 32 | 4096 | 6.44B | 6.86B | 45.1B | 0.85 | 0.91 | 0.8571 |
| 40 | 5120 | 12.6B | 13.1B | 85.6B | 0.88 | 0.92 | 0.8824 |
| 80 | 8192 | 64.4B | 65.3B | 419B | 0.92 | 0.94 | 0.9231 |

自算列和论文列逐行吻合，说明 $M/6N_1 = 1+\frac{s}{6h}$ 这个恒等式成立。

**结论（可以直接写进文章）：$6ND$ 的误差就是 $\frac{s}{6h}$。**

- $s/h \le 1$（比如 $s=2048$、$h\ge2048$）：误差 $\le 17\%$；
- $s/h = 1/6$（$h = 6s$，如 GPT-3 $h=12288,s=2048$）：误差 2.8%，可以扔；
- $s/h = 8$（8 层 512 宽、4096 上下文的小模型）：$M$ 是 $6N$ 的 2.3 倍，扔了就错一倍多。
- 长上下文时代这条越来越危险：Llama 3 长上下文阶段 $s=131072$、$h=16384$ ⇒ $s/6h = 1.33$，注意力项**比主项还大**。

### 2.6 三个口径的精确定义与换算

设一次迭代墙钟时间 $t$、参与的加速器数 $n$、单卡峰值 $P$（FLOP/s）。

$$
\textbf{MFU} = \frac{F_{\text{model}}}{t\cdot n\cdot P},\qquad
\textbf{HFU} = \frac{F_{\text{hardware}}}{t\cdot n\cdot P},\qquad
\textbf{TFLOP/s per GPU} = \frac{F_{\bullet}}{t\cdot n}
$$

三个定义的原文出处：

- **HFU**（PaLM §4.1）：「the ratio of FLOPs observed on a given device to its theoretical peak FLOPs」。PaLM 列了它的两条罪状：(1) 依赖实现——重算、编译器选择不同，同一个模型跑出的 hardware FLOPs 不同，「using additional hardware FLOPs can save memory, but the ultimate goal of a training system is to achieve a high throughput in tokens per second... not to use as many hardware FLOPs as possible」；(2) 依赖测量方法——有的用解析计数（Narayanan 2021），有的用硬件性能计数器（Xu 2021 的 GSPMD）。
- **MFU**（PaLM §4.1）：「the ratio of the observed throughput (tokens-per-second) relative to the theoretical maximum throughput of a system operating at peak FLOPs. Crucially, the "theoretical maximum" throughput **only accounts for the required operations to compute the forward+backward passes, and not rematerialization**.」附录 B 给出可算的形式：

  $$
  \text{MFU} = \frac{\text{观测 tokens/s}}{R},\qquad R = \frac{P_{\text{total}}}{6N + 12LHQT}
  $$

  其中 $L$ 层数、$H$ 头数、$Q$ 头维、$T$ 序列长，$P_{\text{total}}$ 是整个加速器组的峰值。分母 $6N + 12LHQT$ 就是**每 token 的 model FLOPs**：$6N$ 是投影+MLP，$12LHQT$ 是注意力二次项（$= 6L\cdot 2HQT$，两个 matmul 各 $2HQT$ 每 token 前向、×3 前后向）。
- **Korthikanti §6**（把两者放到一起）：「Model FLOPs are the floating point operations required to perform a single forward and backward pass (single iteration) **regardless of the implementations and hardware limitations**... the hardware FLOPs represent the floating point operations that are **actually performed on the hardware** per iteration.」
- **TFLOP/s per GPU**：Megatron 的日志口径，不除峰值。`training.py:3648`：

  ```python
  throughput = num_floating_point_operations(args, batch_size, ...) / (
      elapsed_time_per_iteration * 10**12 * llm_world_size)
  ```

  分子是当前 Megatron 的 `num_floating_point_operations`（用 $3\times$，即 **model FLOPs**），所以现在 Megatron 日志里的 `throughput per GPU (TFLOP/s/GPU)` 是 model FLOP/s。要得到 MFU 自己除以峰值。

**三者的换算**：

$$
\frac{\text{HFU}}{\text{MFU}} = \frac{F_{\text{hardware}}}{F_{\text{model}}},\qquad
\text{MFU} = \frac{\text{TFLOP/s per GPU (model)}}{P},\qquad
\text{HFU} = \frac{\text{TFLOP/s per GPU (hardware)}}{P}
$$

**MFU 永远 ≤ HFU**，因为重算只增加 hardware 那一侧。**HFU 高不是好事**：把重算全开、把 kernel 写得傻一点，HFU 会涨而 MFU 会跌。文章里可以这么说：**MFU 是「你交付了多少有用的算力」，HFU 是「你烧了多少算力」，两者的比就是「浪费系数」。**

### 2.7 $\mathrm{HFU}/\mathrm{MFU}$ 的三个具体值：$4/3$、$1+s/6h$、$1.25$

**(a) 全量重算（full recomputation）：$4/3$。** 用 §2.3 / §2.4 的两条公式相除：

$$
\frac{\text{HFU}}{\text{MFU}} = \frac{96BLsh^2(1+\frac{s}{6h}) + 6BshV}{72BLsh^2(1+\frac{s}{6h}) + 6BshV}
$$

若忽略词表项（$V \ll 12lh$）：$\dfrac{96}{72} = \dfrac{4}{3} \approx 1.333$。**来源就是 $\frac{1+2+1}{1+2}$：前向 1 份、反向 2 份、重算的前向 1 份，重算把总量从 3 份抬到 4 份。**

**词表项让这个比值略低于 4/3**【补】，因为 lm_head 不在重算段里，分子分母都是 $6BshV$，是「共同项」，把比值往 1 拉。代入 GPT-3（$l=96,h=12288,s=2048,V=51200$）：$s/6h = 0.02778$、$V/(16lh)=0.002713$，
$F_{hw} = 96(1+0.02778+0.002713) = 98.93$，$F_{model}=72(1.02778)+96(0.002713)=74.26$（单位 $Bslh^2$），比值 **1.3322**，比 4/3 低 0.08%。1T 模型（$l=128,h=25600$）是 **1.3336**。**结论：全量重算下 HFU/MFU 就是 4/3，词表项的修正在千分之一量级，可以忽略。**

**(b) selective recompute：$1+s/6h$。** Korthikanti 式 (9)。用 Table 5 的实测数据验证【补·自算】：

| 模型 | $h$ | $1+s/6h$（$s=2048$） | Table 5 的 HFU/MFU |
|---|---|---|---|
| 22B | 6144 | 1.0556 | 43.7/41.5 = **1.0530** |
| 175B | 12288 | 1.0278 | 52.8/51.4 = **1.0272** |
| 530B | 20480 | 1.0167 | 57.0/56.0 = **1.0179** |
| 1T | 25600 | 1.0133 | 57.0/56.3 = **1.0124** |

四行都在 0.5% 以内吻合。**这条比 (a) 更能说明问题：selective 让「浪费系数」从 33% 掉到 1–6%。**

**(c) PaLM 540B：$1.25$。** PaLM 附录 B：

> If we include the cost of re-materialization in the backward pass, **75% of non-attention forward pass FLOPs are recomputed while all attention forward pass FLOPs are recomputed**.

推一遍【补】：非注意力部分 model FLOPs = $6N$（$2N$ fwd + $4N$ bwd），重算 75% 的前向 = $0.75\times 2N = 1.5N$，hardware = $7.5N$，比值 $7.5/6 = 1.25$。注意力部分 model = $12LHQT$，重算全部前向 $+4LHQT$，hardware = $16LHQT$，比值 $4/3$。

用 Table 22 的实测值交叉验证（PaLM 540B：$L=118$、$H=48$、$Q=256$、$T=2048$、$N=540.35$B）：

- $6N = 6\times 540.35\text{e}9 = 3.2421$ TFLOPs/token
- $12LHQT = 12\times118\times48\times256\times2048 = 0.03563$ TFLOPs/token
- 合计 **3.2777** ⇒ Table 22 写的是 **3.28** ✓
- hardware $= 7.5N/6\cdot 6N + 16LHQT = 4.0526 + 0.04751 = 4.1001$ ⇒ Table 22 写的是 **4.10** ✓✓
- 比值 $4.100/3.278 = 1.2509$ ⇒ 论文报的 $57.8\%/46.2\% = 1.2511$ ✓✓✓

再把 MFU 本身算出来：$238.3\text{K tokens/s}\times 3.2777\text{ TFLOPs/token} / (6144\times 275\text{ TFLOP/s}) = 46.23\%$ ⇒ 论文 **46.2%** ✓。不含注意力：$3.2421$ ⇒ **45.7%** ✓（论文附录 B 的算式就写作 $(238.3\times6\times540)/(275\times6144)$）。HFU：$238.3\text{K}\times 4.1001/1.6896\text{e}18 = 57.83\%$ ⇒ **57.8%** ✓。

**这三个值放一起就是这篇文章第 4 节最好的表**：同一个「重算」，比值可以是 1.01（selective，1T）、1.25（PaLM 的 75% + 全注意力）、1.333（教科书式全量重算）。

### 2.8 GQA 怎么改公式

MHA 的注意力部分每 token 前向是 $8h^2$（QKV 三个 $6h^2$ + O 的 $2h^2$）。GQA 把 K、V 的头数从 $n$（query 头数）降到 $g$（group 数），Q 和 O 不变：

$$
C^{\text{proj}}_{\text{fwd/token}} = 2h\cdot\underbrace{h}_{Q} + 2h\cdot\underbrace{h\tfrac{g}{n}}_{K} + 2h\cdot\underbrace{h\tfrac{g}{n}}_{V} + 2h\cdot\underbrace{h}_{O}
= 4h^2\left(1 + \frac{g}{n}\right)
$$

MHA（$g=n$）回落到 $8h^2$ ✓。Llama 3 405B（$n=128$、$g=8$）：$4h^2\times 1.0625 = 4.25h^2$，**投影部分省 47%**。

**核心注意力（$QK^\top$ 和 $PV$）不受 GQA 影响**：K/V 在计算前要广播回 $n$ 个头，$s\times s$ 的分数矩阵还是 $n$ 份。GQA 省的是**权重和 KV cache 的字节数**，不是注意力二次项的 FLOPs。

Megatron 的实现（`training.py:1159–1181`）严格照这个写：

```python
query_projection_size = args.kv_channels * args.num_attention_heads
key_projection_size   = args.kv_channels * args.num_query_groups
value_projection_size = args.kv_channels * args.num_query_groups
standard_self_attn_term = (
    forward_backward_expansion_factor * fma_expansion_factor
    * (args.hidden_size * (query_projection_size + key_projection_size
                           + value_projection_size + gate_projection_size)
       + query_projection_size * args.hidden_size)
)
```

而核心注意力项用的是 `query_projection_size`（不是 kv 的），正确。

torchtitan 走另一条路：GQA 的省量自动体现在 `active_nparams` 里（K/V 权重本来就小），核心注意力单独用 `quadratic_attention_flops_per_token(num_heads=attention.n_heads, ...)` —— 也是用 query 头数。两边一致。

### 2.9 MoE 与 SwiGLU 怎么改公式

**SwiGLU 是三个矩阵不是两个**：$\text{SwiGLU}(x) = (\text{Swish}(xW_{gate})\odot xW_{up})W_{down}$，$W_{gate},W_{up}\in\mathbb{R}^{h\times d_{ff}}$、$W_{down}\in\mathbb{R}^{d_{ff}\times h}$。每 token 前向 $= 2h d_{ff}\times 3$。Megatron 用一个常数表达（`training.py:1087–1089`）：

```python
# - 3x (SwiGLU enabled): h->2*ffn_h GEMM and ffn_h->h GEMM are stacked.
# - 2x (SwiGLU disabled): h->ffn_h GEMM and ffn_h->h GEMM are stacked.
ffn_expansion_factor = 3 if args.swiglu else 2
```

**一个好用的自洽检查**【补】：普通 FFN 取 $d_{ff}=4h$ 时前向 $2h\cdot4h\cdot2 = 16h^2$；SwiGLU 要等价就得取 $d_{ff}=\frac{8}{3}h$，因为 $2h\cdot\frac83 h\cdot 3 = 16h^2$。这正是 Llama 系列 $d_{ff}$ 是 $\frac83 h$ 再向上取整到 128 倍数的原因（Llama 3 405B：$h=16384$，$\frac83 h = 43690.7$，实际 $d_{ff}=53248 = 3.25h$，比 $\frac83$ 大，所以 MLP 比「等价 4h」更重）。

**MoE：只数被激活的专家**。Megatron（`training.py:864–878` 与 `1273–1300`）：

```python
def moe_layer_flops(total_tokens, hidden_size, moe_ffn_hidden_size,
                    shared_expert_ffn_hidden_size, num_experts_routed_to,
                    moe_latent_size=None, swiglu=False):
    scale_factor = 3.0 / 2.0 if swiglu else 1.0
    if moe_latent_size is None:
        routed_flops = (4 * total_tokens * hidden_size *
                        moe_ffn_hidden_size * num_experts_routed_to * scale_factor)
    else:
        # Routed experts run on moe_latent_size.
        routed_flops = (4 * total_tokens * moe_latent_size *
                        moe_ffn_hidden_size * num_experts_routed_to * scale_factor)
        routed_flops += (4 * total_tokens * hidden_size * moe_latent_size)  # up/down proj
    shared_flops = 4 * total_tokens * hidden_size * shared_expert_ffn_hidden_size * scale_factor
    return routed_flops + shared_flops
```

每 token 前向 $= 2h\cdot E\cdot(k\cdot d_{ff}^{\text{moe}} + d_{ff}^{\text{shared}})$，$k$ = top-k，$E$ = SwiGLU 的 3 或 2。**没有被路由到的专家一次乘法都不做，所以 MoE 的 FLOPs 只和 active 参数量挂钩**——这就是「$6N$ 里的 $N$ 要用 active 参数量」的严格出处。

torchtitan 用另一种写法达到同样效果（`models/utils.py:480–540` `get_nparams_and_active_nparams`）：给每个参数一个权重，MoE 的 routed expert 权重取 $\frac{\text{top\_k}}{\text{num\_experts}}$，embedding 权重取 0（除非与 lm_head 绑权），显式排除的子树（如视觉编码器）取 0，再求加权和：

```python
for module in model.modules():
    if isinstance(module, MoE):
        active_expert_ratio = Fraction(module.router.top_k, module.router.num_experts)
        for param in module.routed_experts.parameters():
            parameter_weights[id(param)] = active_expert_ratio
```

**两者口径一致**（都只数 active），但**统计边界不同**：Megatron 是「按 config 解析式地重建每个 GEMM」，torchtitan 是「遍历真实 `nn.Module` 树数参数」。后者自动包含所有你实际建出来的权重（包括论文没写的 norm、bias），前者只包含代码里显式列出的项。

Megatron 还多算了两块 torchtitan 的 `6*active_nparams` 会自动带上但要小心的：**MTP**（`mtp_num_layers`，logit 层要乘 `(mtp_num_layers + 1)`）和 **MoE latent**（`moe_latent_size`，DeepSeek-V2 风格的低秩专家）。torchtitan 在 `get_deepseek_v3_nparams_and_flops` 里手动补 MTP 的 lm_head：

```python
lm_head = getattr(model, "lm_head", None)
if isinstance(lm_head, nn.Module):
    active_nparams += len(model_config.mtp_layers) * sum(p.numel() for p in lm_head.parameters())
```

### 2.10 MLA 怎么改公式

MLA 把 Q 和 KV 都过一层低秩瓶颈，再解压回 $n_h$ 个头。Megatron 的 MLA 分支（`training.py:1098–1157`）逐项列（这里 $d_c'$ = `q_lora_rank`、$d_c$ = `kv_lora_rank`、$d_h$ = `qk_head_dim`、$d_h^R$ = `qk_pos_emb_head_dim`、$d_v$ = `v_head_dim`）：

$$
C^{\text{MLA,proj}}_{\text{fwd+bwd/token}} = 6\Big[\underbrace{d_c'\big(h + n_h(d_h+d_h^R)+1\big)}_{\text{Q 下投影 + 上投影 + RMSNorm}} + \underbrace{d_c\big(h + n_h(d_h+d_v)+1\big)}_{\text{KV 下投影 + 上投影 + RMSNorm}} + \underbrace{h\,d_h^R}_{\text{decoupled key}} + \underbrace{n_h d_v\,h}_{O}\Big]
$$

那两个 `+1` 是 latent 后的 RMSNorm（每维 1 FLOP 的粗算），量级可忽略但代码里留着了。

**核心注意力项**（`training.py:1147–1157`）：

```python
standard_self_attn_core_term = (
    forward_backward_expansion_factor * fma_expansion_factor
    * (args.num_attention_heads * (args.qk_head_dim + args.qk_pos_emb_head_dim) / 2
       + args.num_attention_heads * args.v_head_dim / 2)
)
```

即 $3\,n_h\,(d_h + d_h^R + d_v)$ 乘 $\sum_i L_i^2$。**注意那个 `/2` 是 causal mask 的对折。**

torchtitan 走的是「$6\times$ active 参数量自动覆盖所有投影 + `quadratic_attention_flops_per_token` 单独补二次项」，二次项用 `qk_head_dim = qk_nope_head_dim + qk_rope_head_dim`、`v_head_dim`，**不打 causal 对折**：

```python
return 6 * num_heads * (qk_head_dim + v_head_dim) * attended_tokens
```

**所以 Megatron 和 torchtitan 在核心注意力项上恰好差 2 倍。**

**MLA 让注意力二次项异常重**【补】。DeepSeek-V3：$n_h=128$、$d_h+d_h^R=192$、$d_v=128$、$L=61$、$s=4096$。

- torchtitan 口径：$6\times128\times320\times4096\times61 = 6.14\times10^{10}$ FLOPs/token = **61.4 GFLOPs/token**
- Megatron 口径（对折）：**30.7 GFLOPs/token**
- 而 $6N_{\text{active}} = 6\times37\text{e}9 = $ **222 GFLOPs/token**

也就是说 **MLA 的注意力二次项占 model FLOPs 的 12%（Megatron 口径）到 22%（torchtitan 口径）**，远大于同规模 MHA 模型的 $s/6h$。原因：$n_h\cdot(d_h+d_h^R) = 128\times192 = 24576$，是 $h=7168$ 的 3.4 倍——MLA 用 KV 压缩换 cache，但 query 侧的头空间反而变宽了。这是「MLA 省显存不省 FLOPs」的定量版本。

### 2.11 分母：peak FLOPS 该取哪个数

**这是最容易被作弊、也最容易被误解的一处。**

1. **dense 还是 sparsity**。A100 datasheet（本地 `a100.txt`）：BFLOAT16 Tensor Core **312 TFLOPS | 624 TFLOPS\***，脚注 `* With sparsity`。**MFU 一律用 dense 数**（312，不是 624）。Narayanan 2021 §5：「The peak device throughput of an A100 GPU with 16-bit precision is 312 teraFLOP/s.」nanoGPT 也硬编码 312e12。torchtitan `tools/utils.py:143` 的表：

   | 设备 | 返回值 | 备注（代码注释） |
   |---|---|---|
   | A100 | `312e12` | |
   | A6000 | `154.85e12` | 「309.7 TFLOPS is with sparsity; dense value is half」 |
   | H100 NVL / PCIe / SXM | `835e12` / `756e12` / `989e12` | |
   | H200 | `989e12` | |
   | H20 | `148e12` | 来源是 Tom's Hardware，「first-hand specifications do not seem to be readily available」 |
   | GB200 / GB300 | `2.5e15` | 「BF16 dense per GPU: 2,500 TFLOPS (half of 5,000 TFLOPS with sparsity)」 |
   | B200 / B300 | `2.25e15` | |
   | MI355X | `2500e12`；MI300X/MI325X `1300e12`；MI250X `191.5e12`（per GCD） | |
   | L40S | `362e12` | |
   | PVC | `512 × max_compute_units × 1300e6` | 运行时查 `max_compute_units` |
   | Trainium/Inferentia | trn1/inf2 `90e12×1`；trn2/trn3 `79e12×2` | |

   代码里还有个细节：它先跑 `lspci` 抓真实型号，抓不到才用传入的 `device_name`。

2. **量化之后 MFU 失去意义**。torchtitan 直接拒绝报（`components/metrics.py:490–497`）：

   ```python
   # MFU is based on BF16 peak FLOPS which is misleading when quantization
   # (FP8/MX) is active, so we skip it in that case.
   tflops = self.num_flops_per_token * tps / 1e12
   if self.has_quantization:
       mfu = None
   else:
       mfu = 100 * self.num_flops_per_token * tps / self.gpu_peak_flops
   ```

   道理：H100 的 FP8 dense 峰值是 BF16 的 2 倍（1979 vs 989 TFLOP/s）。用 FP8 跑、拿 BF16 峰值当分母，MFU 可以「超过 100%」；拿 FP8 峰值当分母，和别人的 BF16 MFU 又不可比。**Llama 3 Table 4 的表头写的是 "BF16 MFU"，就是在声明这件事。**

3. **同一张卡不同 SKU 峰值不同**：H100 SXM 989 / PCIe 756 / NVL 835。报 MFU 不写 SKU 等于没写。

4. **不是所有 SM 都在算矩阵乘**。DeepSeek-V3 §3.5.1：

   > we allocate **20 out of the 132 SMs** available in the H800 GPU for this purpose [all-to-all communication], which will limit the computational throughput. Moreover, using SMs for communication results in significant inefficiencies, as tensor cores remain entirely under-utilized.

   即分母里 15% 的 SM 从一开始就不参与计算。**这是「丢掉的那一半」里最硬的一块——它不体现在任何 kernel gap 里，只体现在 GEMM 变慢。**

### 2.12 「丢掉的那一半」：七个桶

一次迭代的墙钟时间可以这么分解【补，作为文章的组织框架】：

$$
t_{\text{iter}} = \underbrace{t_{\text{GEMM}}^{\text{ideal}}}_{\text{MFU 的分子}} + \underbrace{t_{\text{recompute}}}_{\text{HFU-MFU 的差}} + \underbrace{t_{\text{memory-bound}}}_{\text{norm/softmax/逐元素/优化器}} + \underbrace{t_{\text{bubble}}}_{\text{流水线}} + \underbrace{t_{\text{comm}}^{\text{exposed}}}_{\text{未重叠通信}} + \underbrace{t_{\text{gap}}}_{\text{kernel 空隙}} + \underbrace{t_{\text{data}} + t_{\text{ckpt}}}_{\text{host 侧}}
$$

再乘一个 $\eta_{\text{goodput}} \le 1$（故障重启、掉队者、降频）。逐桶：

**(1) 流水线气泡。** 公式在 `llm-pipeline-1f1b.mdx`，本篇只引用：1F1B 是 $\frac{P-1}{m+P-1}$，interleaved 是 $\frac{P-1}{mV+P-1}$。Llama 3 §3.3.2 写的是 $\frac{PP-1}{V\cdot M}$（同一件事的近似）。DeepSeek-V3 Table 2 把 1F1B、ZB1P、DualPipe 三者的气泡放在一起：1F1B 是 $(PP-1)(F+B)$，ZB1P 是 $(PP-1)(F+B-2W)$，DualPipe 是 $(\frac{PP}{2}-1)(F\&B+B-3W)$，代价是参数要存两份、激活是 $PP+1$ 份。

**(2) 未重叠的通信。** 三个可引用的实测：

- Korthikanti §6.3：530B 从无 DP 加到 8-way DP（2240 卡），迭代时间 $37.83 \to 39.15$ s，**MFU $56.0\% \to 54.2\%$**；论文点名「we do not use any overlapping of gradient all-reduces with back-propagation and an efficient overlap can almost entirely eliminate this increase」。
- PaLM §4（跨 pod）：两个 pod 的吞吐是单 pod 的 **1.95×** 而不是 2×，「The gap in performance compared to a theoretical 2x throughput results from a lack of overlap between the backward pass and the cross-pod gradient reduction.」
- Megatron README（v0.20.0）强扩展：GPT-3 175B 从 96 张 H100 扩到 4608 张，**MFU $47\% \to 42\%$**，原因写的是「Communication becomes more exposed at larger scale」。这是最干净的「通信吃掉 5 个点」的证据。

  对应的开关（README 的 Benchmark Configuration 段）：`--overlap-grad-reduce`、`--overlap-param-gather`（DP）、`--tp-comm-overlap`（TP）、PP 默认开。

**(3) kernel 之间的空隙。** 分两类，HTA 的 idle 分类正好对应（`idle_time_breakdown.rst`）：

- **Host wait**：CPU 没来得及把 kernel 塞进队列。判据（`breakdown_analysis.py:785`）：`gpu_kernels_s["ts_runtime"] > gpu_kernels_s["prev_end_ts"]`，即**这个 kernel 的 CPU 端 launch 时刻晚于上一个 kernel 在 GPU 上的结束时刻**——GPU 空着等 CPU。文档给的解法：「examining the CPU operators that are contributing to the slow down, increasing the batch size and applying operator fusion」。
- **Kernel wait**：两个 kernel 之间的启动固定开销。判据：`idle_interval < consecutive_kernel_delay`，默认阈值 **30 纳秒**（`trace_analysis.py:586`）。解法：CUDA Graph。
- **Other wait**：「synchronization among CUDA streams using CUDA events and delays in launching kernels」，即分不清的部分。

  launch 开销的量级（`cuda_kernel_launch_stats.rst`）：「Usually, the launch time on the CPU side is between **5-20 microseconds**. In some cases the GPU execution time is lower than the launch time itself.」HTA 的 `get_cuda_kernel_launch_stats()` 输出三张分布图：**Short GPU kernels**（GPU 时长 < 对应 CPU runtime 事件时长）、**Runtime event outliers**、**Launch delay outliers**（GPU kernel 起始时刻 − CPU 算子结束时刻）。

**(4) memory-bound 算子。** §2.1 说了这些不计 FLOPs。它们在 trace 里就是一堆名字带 `elementwise` / `vectorized` / `LayerNormKernel` / `softmax` 的 kernel，占时间不占 FLOPs。HTA 的 `get_gpu_kernel_breakdown()` 按 kernel 名出饼图和 duration 分布，前 k 个非 GEMM kernel 的总时长就是这一桶。这也是 Liger-Kernel / TransformerEngine 之类做算子融合的收益来源。

**(5) 数据加载。** torchtitan 显式测（`trainer.py:702–714` 与 `metrics.py:501–502`）：

```python
data_load_start = time.perf_counter()
batch = next(data_iterator)
...
self.metrics_processor.data_loading_times.append(time.perf_counter() - data_load_start)
```

并作为 `time_metrics/data_loading(s)` 和 `time_metrics/data_loading(%)` 两个指标记出去。Megatron 的对应物是 `batch-generator` timer（在 `schedules.py` 里 `forward-compute` 之外）。Narayanan 2021 §5.1 强调它的 throughput 是端到端的：「throughput is measured for end-to-end training, i.e., includes all operations including data loading, optimizer steps, communication, and logging」——Megatron README 也重申了这一条。

**(6) checkpoint 保存。** Llama 3 §3.3.1：

> Checkpointing saves each GPU's model state, ranging from **1 MB to 4 GB per GPU**, for recovery and debugging. We aim to minimize GPU pause time during checkpointing and increase checkpoint frequency to reduce the amount of lost work after a recovery.

并且「A major challenge is supporting the highly bursty checkpoint writes that saturate the storage fabric for short durations」（存储集群 240 PB / 7500 台、持续 2 TB/s、峰值 7 TB/s）。Megatron 的 `--async-save` 就是为这个；它的 progress log 里会记 `Saving async checkpoint` / `Saved checkpoint` 加上 job / cumulative throughput（`training.py:3820–3852`）。

**(7) 故障、掉队者、降频（goodput 那一层）。** Llama 3 §3.3.4：

- **>90% effective training time**，定义为「the time spent on useful training over the elapsed time」。
- 54 天内 **466 次中断**，47 次计划内、419 次意外；Table 5 归因：Faulty GPU 148 次（30.1%）、GPU HBM3 72 次（17.2%）、Software Bug 54（12.9%）、Network Switch/Cable 35（8.4%）……「Approximately 78% of the unexpected interruptions are attributed to confirmed hardware issues」，GPU 类合计 58.7%。整段只有 3 次需要人工介入。
- **掉队者**：「Even a single straggler can slow down thousands of other GPUs, often appearing as functioning but slow communications.」
- **降频**：「we noted a **diurnal 1-2% throughput variation** based on time-of-day. This fluctuation is the result of higher mid-day temperatures impacting GPU dynamic voltage and frequency scaling.」

  值得注意的是：**这一桶通常不进 MFU**。论文报的 MFU 是稳态迭代的 MFU；乘上 effective training time 才是真正的「集群产出 / 集群账单」。**文章里应该把这两层分开：迭代内的 MFU（40%）× goodput（90%）= 实际交付 36%。**

### 2.13 每一桶在 PyTorch profiler / Kineto trace 里怎么认

Kineto trace（`prof.export_chrome_trace()` 出来的 JSON）里每个事件有 `cat`（category）、`name`、`ts`、`dur`、`args.correlation`、`args.stream`。HTA 用一组正则把它们分类（`hta/common/types.py:103–200`，可以直接当速查表）：

| 要找什么 | 看哪个 `cat` / `name` | HTA 里的正则 / 常量 |
|---|---|---|
| 一次迭代的边界 | `user_annotation`，name `ProfilerStep#<n>` | `ProfilerStepGroupingPattern = ^ProfilerStep#(\d+)` |
| GPU kernel | `cat` 匹配 `(kernel)\|(gpu_mem.+)\|(mtia_ccp_events)` | `KERNEL_CATEGORY_PATTERN` |
| **通信** kernel | kernel name 匹配 `(^nccl.*)\|(^hip)\|(^hccl)\|(.*ncclKernel.*)` | `CommunicateKernelGroupingPattern` |
| **访存** kernel | name 匹配 `(^(hip)?Memcpy)\|(^(hip)?Memset)\|(^dma)` | `MemoryKernelGroupingPattern` |
| **计算** kernel | **反向匹配**：不是 nccl / Memcpy / Memset / dma / *Sync / Stream Wait Event / cuda*LaunchKernel / runFunction 的都算 | `ComputeKernelGroupingPattern`（`inverse_match=True`） |
| kernel launch | name 匹配 `(cuda.*LaunchKernel)\|(cuLaunchKernel)\|(^runFunction)` | `KERNEL_LAUNCH_CATEGORY_PATTERN` |
| CPU 算子 | `cat` 是 `cpu_op` 或 `user_annotation` | `CPU_OP_CATEGORY_PATTERN` |
| CUDA runtime 调用 | `cat` 是 `cuda_runtime`（`mtia_runtime`） | `DEVICE_RUNTIME_CATEGORY_PATTERN` |
| 同步事件 | `cat` 含 `cuda_sync` | `CUDA_SYNC_PATTERN`（需要 pytorch#105187 / kineto#808 之后的版本才有） |
| CPU→GPU 关联 | `args.correlation` 相同的 `cuda_runtime` 事件与 `kernel` 事件 | HTA 里叫 `index_runtime` / `ts_runtime` |

配套的五个分析（对应 §2.12 的桶）：

1. **`get_temporal_breakdown()`**（`breakdown_analysis.py:658`）：把每个 rank 的时间分成 idle / compute / non-compute（通信 + 访存）。**关键注意事项**（文档原文）：「During concurrent execution of computation kernels with communication/memory kernels the time spent by communication/memory kernels is accounted for under compute time.」——**所以 non-compute 那一条就是「没被计算盖住的通信」，正是第 (2) 桶**。实现是先 merge 所有 compute kernel 的区间求并集，`non_compute_time = kernel_time - compute_time - idle_time`。
2. **`get_idle_time_breakdown(consecutive_kernel_delay=30)`**：idle 再拆成 host wait / kernel wait / other wait（第 (3) 桶）。
3. **`get_comm_comp_overlap()`**：`(time spent in computation while communicating) / (time spent in communication)`，越高越好。
4. **`get_cuda_kernel_launch_stats(runtime_cutoff, launch_delay_cutoff)`**：短 kernel、runtime 长尾、launch delay 长尾。
5. **`critical_path_analysis()` + `overlay_critical_path_analysis()`**：把 CPU 算子、GPU kernel、launch delay、kernel-kernel delay、同步边构成一张带权 DAG，求最长路。文档说这能回答「is the training iteration X% CPU bound or Y% GPU bound, or Z% communication bound」。两条关键建模假设（文档 Implementation Details）：
   - 「All PyTorch CPU operators are dependent serially on the last operator that ran on the respective CPU thread.」
   - **kernel launch delay 只在该 stream 上没有在途 kernel 时才计入关键路径**；有多个在途 kernel 时改用 kernel-kernel delay 边。
   - 真实训练 job 有流水线，**要跑两次迭代**（文档：「we should run critical path analysis over two iterations」）。
   - 文档给的真实 job 结论很典型：「The critical path is initially on the CPU in step 551... many small GPU kernels, indicating that the GPU is not being kept busy. Increasing the batch size could be one optimization. The critical path then shifts to NCCL all-to-all and all-reduce... Thus communication imbalance is likely slowing down this workflow.」
6. **`generate_trace_with_counters()`**：加两条 counter track——memcpy 带宽和 **queue length**（每条 stream 上的在途操作数）。文档：「When the queue length on a stream is **1024 or larger** new events cannot be scheduled on that stream and the CPU will stall」。**queue length 长期接近 0 = CPU bound；长期打满 = GPU bound。这是判断第 (3) 桶最直观的一条曲线。**
7. **真正数 FLOPs（不是估算）**：CUPTI Range Profiler。`torch.profiler._ExperimentalConfig(profiler_metrics=[...], profiler_measure_per_kernel=True)`，事件落在 `cuda_profiler_range` 这个 category 下，counter 值在 `args` 里。HTA 的换算表（`cupti_counter_analysis.py:12–15`）：

   ```python
   CUDA_SASS_INSTRUCTION_COUNTER_FLOPS: Dict[str, float] = {
       f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum": 2 if "fma" in op else 1
       for op in ["ffma", "fmul", "fadd", "hfma", "hmul", "hadd", "dfma", "dmul", "dadd"]
   }
   ```

   即 fma 记 2 FLOPs、mul/add 各记 1，f/h/d 分别是 fp32/fp16/fp64。**这是量出 hardware FLOPs 的唯一硬办法，也正是 PaLM §4.1 批评 HFU「依赖测量方法」时说的另一条路（analytical accounting vs hardware performance counters）。** 注意这套 SASS 计数器数的是 **CUDA core** 的指令；Tensor Core 要用 `kineto__tensor_core_insts`（`examples/cupti_profiler_demo.py:48–49` 里列了 `kineto__tensor_core_insts`、`kineto__cuda_core_flops`）。

**torchtitan 的 profiler 配置**（`tools/profiler.py:289–355`）用 `torch.profiler.schedule(wait, warmup, active)`，其中 `wait = profile_freq - (active + warmup)`，默认 `profile_freq=10`，`record_shapes=True`。**warmup 必须有**，否则第一次迭代的 cudaMalloc、autotune、NCCL 建链会污染整段 trace（HTA 的 AlexNet 例子里「Most of the critical path is on the CPU here due to large delays in running cudaMalloc」就是没热身的样子）。

**框架侧的粗粒度计时器**（比 trace 便宜，适合长期开）：

- Megatron：`timers('forward-compute')` / `timers('backward-compute')`（`megatron/core/pipeline_parallel/schedules.py:353/494/552/597`）、`timers('optimizer')`、`timers('interval-time')`、`timers('load-checkpoint')`、`timers('batch-generator')`。
- torchtitan：`throughput(tps)`、`tflops`、`mfu(%)`、`time_metrics/end_to_end(s)`、`time_metrics/data_loading(s)`、`time_metrics/data_loading(%)`、`memory/max_reserved(GiB)`、`memory/num_alloc_retries`、`memory/num_ooms`（`components/metrics.py:506–522`）。**`num_alloc_retries` 是被低估的一个指标：分配器重试意味着一次同步 + cudaFree，会在 trace 上打出一个大空洞。**

---

## 3. 代码落点

### 3.1 Megatron-LM：`num_floating_point_operations`（口径已从 4× 改成 3×）

`Megatron-LM/megatron/training/training.py:821`（commit `b1fe759`，v0.20.0）。整个函数是若干个 helper（`mlp_layer_flops` L859、`moe_layer_flops` L864、`attn_layer_flops` L881、`mamba_layer_flops` L923、`gdn_layer_flops` L956、`gated_delta_product_layer_flops` L925、`hybrid_flops` L983）加一个 `transformer_flops()` L1028。**Transformer 走 `transformer_flops()`，Mamba/GDN 混合栈走 `hybrid_flops()`。**

三个常数（L1082–1089，已在 §2.2/§2.9 引过）确立了口径：`3 × 2 × (每个 GEMM 的 m·n)`。**`forward_backward_expansion_factor = 3` 意味着当前 Megatron 报的是 model FLOPs，不含重算** —— 与 2021 年论文式 (3) 的 96（= 4×24）**不是同一个口径**。这是使用这份代码时最重要的一条。

最终的组装（L1272–1329，节选）：

```python
total_floating_point_operations = (
    total_real_tokens_in_batch
    * (
        forward_backward_expansion_factor * fma_expansion_factor * args.hidden_size
        * ( (args.ffn_hidden_size * ffn_expansion_factor) * num_dense_layers
            + (moe_ffn_hidden_size * num_experts_routed_to * ffn_expansion_factor) * num_moe_layers
            + (shared_expert_ffn_hidden_size * ffn_expansion_factor) * num_moe_layers )
        + self_attn_term
        + forward_backward_expansion_factor * fma_expansion_factor * mtp_num_layers
          * (3 * args.hidden_size + 2 * args.hidden_size * args.hidden_size)
        + forward_backward_expansion_factor * fma_expansion_factor
          * args.hidden_size * args.padded_vocab_size * (mtp_num_layers + 1)   # Logit
    )
    + seqlen_squared_sum_in_batch * self_attn_core_term
)
```

注意结构：**所有 token-linear 的项乘 $\sum_i L_i$，只有核心注意力乘 $\sum_i L_i^2$**。这个拆分是为了支持 THD（packed sequence）：

```python
if seqlen_squared_sum_in_batch is None:
    seqlen_squared_sum_in_batch = batch_size * args.seq_length * args.seq_length
if total_real_tokens_in_batch is None:
    total_real_tokens_in_batch = batch_size * args.seq_length
```

BSHD（定长 + padding）时退化成闭式；THD（把多条短序列打包成一条）时，`sum(L_i^2)` 严格小于 `batch*s^2`，**padding token 和跨样本的 mask 都不再被计入 FLOPs**。上游的 `consume_seqlen_stats_in_iteration()`（L767）用一次 2 元素 float64 all-reduce 收集这两个统计量，并除掉 `TP*CP*PP` 的重复计数。**这是一个很值得写的细节：定长 padding 会让 MFU 虚高（分子里含了 padding 的 FLOPs），Megatron 的 THD 路径把这块挤掉了。** 用 `--log-throughput` 打开日志。

### 3.2 Megatron-LM：核心注意力项与 causal 对折

`training.py:1182–1189`：

```python
# Core-attention (L^2) part: ``QK^T`` and ``(softmax(QK^T)) V``.
standard_self_attn_core_term = (
    forward_backward_expansion_factor
    * fma_expansion_factor
    * query_projection_size
    / 2  # causal mask (only half of the mask is non-zero)
    * 2  # QK^T and (QK^T)V
)
```

净结果 $= 6\times$`query_projection_size`，乘 $\sum L_i^2$。对 MHA（`query_projection_size` $=h$）就是 $6Bs^2h$ 每层，**恰好是 Narayanan 2021 式 (3) 的注意力项 $16Bs^2h$ 除以 4 再乘 3 再除以 2**：$16 \to 12$（去掉重算）$\to 6$（causal 对折）。

`attn_layer_flops`（L881，hybrid 路径用）的注释把同一件事写得更明白：

```python
# 4 * total_tokens * h * p * (h + h*(g/n)): QKV + output projections (fwd*3, with FMA*2).
# 2 * sum(L^2) * h * p: core attention (causal mask -> /2 cancels with FMA *2).
```

（这里 `attn_layer_flops` 返回的是**前向**，`hybrid_flops` 最后统一 `return flops_fwd * 3`。）

### 3.3 Megatron-LM：吞吐怎么报

`training.py:3648–3654`：

```python
throughput = num_floating_point_operations(
    args, batch_size,
    seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
    total_real_tokens_in_batch=total_real_tokens_in_batch,
) / (elapsed_time_per_iteration * 10**12 * llm_world_size)
```

日志行是 `throughput per GPU (TFLOP/s/GPU): {throughput:.1f}`（L3676）。**分母是 `elapsed_time_per_iteration`，来自 `timers('interval-time').elapsed(barrier=True)`，是真正的墙钟。**

另外还有一个更粗的口径（L3820–3852，写进 progress log，只在存 checkpoint 时更新）：

```python
job_throughput = (num_floating_point_operations_so_far - args.num_floating_point_operations_so_far) \
                 / ((time.time() - _TRAIN_START_TIME) * 10**12 * llm_world_size)
cumulative_throughput = (num_floating_point_operations_so_far - start_num_floating_point_operations) \
                        / (elapsed_time * 10**12 * llm_world_size)
```

`cumulative_throughput` 的分母是**从第一个同 world size 的 job 启动算起的日历时间**，所以它**把重启、初始化、checkpoint 全算进去了**——这正是 §2.12 第 (7) 桶的量化方式，等价于 Llama 3 的 "effective training time" 乘上稳态 MFU。**文章里应该点名这三个数的差别：`throughput`（迭代内）> `job_throughput`（含本次 job 的启动）> `cumulative_throughput`（含所有重启）。**

### 3.4 torchtitan：`6 × active_nparams + attention_op_flops`

`torchtitan/models/llama3/model.py:85`：

```python
def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
    nparams, active_nparams = get_nparams_and_active_nparams(model)
    attention_op_flops = 0
    for layer in self.layers:
        attention = layer.attention
        head_dim = (attention.head_dim if attention.head_dim is not None
                    else attention.dim // attention.n_heads)
        attention_op_flops += quadratic_attention_flops_per_token(
            num_heads=attention.n_heads, qk_head_dim=head_dim,
            v_head_dim=head_dim, seq_len=seq_len)
    return nparams, 6 * active_nparams + attention_op_flops
```

DeepSeek-V3 / Kimi-K2 走 `models/deepseek_v3/model.py:195 get_deepseek_v3_nparams_and_flops()`，结构相同，只是 `qk_head_dim = qk_nope_head_dim + qk_rope_head_dim`，并且要遍历 `model_config.mtp_layers`、给 `active_nparams` 补上 MTP 重复用的 lm_head。

`quadratic_attention_flops_per_token`（`models/utils.py:416`）的 docstring 把口径写死了（这段值得原样引用，它是「MFU 约定」最清楚的一次成文）：

```python
"""Training FLOPs per token for quadratic or windowed attention.

Reasoning behind the factor of 6 for the self-attention part of the formula:
1. each self-attention has 2 matmul in the forward and 4 (counted as 2)
   in the backward                                                      (3)
   ...
   seq_len * qk_head_dim + seq_len * v_head_dim = seq_len * (qk_head_dim + v_head_dim)
2. the flash attention does 1 more matmul recomputation in the backward
   but recomputation should not be counted in calculating MFU           (+0)
3. each matmul performs 1 multiplication and 1 addition                 (*2)
4. we follow the convention and do not account for sparsity in causal attention
"""
attended_tokens = (seq_len if sliding_window_size is None
                   else min(seq_len, sliding_window_size))
return 6 * num_heads * (qk_head_dim + v_head_dim) * attended_tokens
```

四条约定：(1) 前 2 后 4 计成 3×2；(2) **FlashAttention 反向重算的那次 $QK^\top$ 不计入 MFU**；(3) FMA ×2；(4) **不打 causal 对折**。还额外支持 sliding window（`min(seq_len, window)`）。

同一文件还有 `delta_rule_flops_per_token`（L449），线性注意力的：`return 6 * 3 * num_heads * key_head_dim * v_head_dim`，因子 3 来自「读、更新、再读」三步各 $d_k d_v$，**与 seq_len 无关**（这就是线性注意力「没有二次项」的记账体现），且明确说 gate 的线性投影已经被 `6*active_nparams` 覆盖。

### 3.5 torchtitan：MFU 的计算与量化时的处理

`torchtitan/components/metrics.py:484–497`：

```python
# tokens per second per device, abbreviated as tps
tps = self.ntokens_since_last_log / (time_delta * self.parallel_dims.non_data_parallel_size)
# model FLOPS utilization
# For its definition and calculation, please refer to the PaLM paper:
# https://arxiv.org/abs/2204.02311
# MFU is based on BF16 peak FLOPS which is misleading when quantization
# (FP8/MX) is active, so we skip it in that case.
tflops = self.num_flops_per_token * tps / 1e12
if self.has_quantization:
    mfu = None
else:
    mfu = 100 * self.num_flops_per_token * tps / self.gpu_peak_flops
```

**注意 `tps` 的分母是 `non_data_parallel_size` 而不是 world size**：因为 `ntokens_since_last_log` 是**本 rank** 数的 token，而 TP/PP/CP 组内的 rank 共享同一批 token。所以 `tps` 是「每个模型副本每秒的 token 数 ÷ 该副本占的卡数」= 每卡每秒 token 数。**这个细节很容易写错，写文章时值得画一下 mesh。**

### 3.6 nanoGPT：最简口径

`code/nanogpt_model.py:289–303`：

```python
def estimate_mfu(self, fwdbwd_per_iter, dt):
    """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
    # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
    N = self.get_num_params()
    cfg = self.config
    L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
    flops_per_token = 6*N + 12*L*H*Q*T
    flops_per_fwdbwd = flops_per_token * T
    flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
    flops_achieved = flops_per_iter * (1.0/dt) # per second
    flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
    return flops_achieved / flops_promised
```

**逐字照抄 PaLM 附录 B 的 $6N + 12LHQT$**，硬编码 A100 dense 峰值。$N$ 来自 `get_num_params(non_embedding=True)`（L150）：

```python
n_params = sum(p.numel() for p in self.parameters())
if non_embedding:
    n_params -= self.transformer.wpe.weight.numel()
```

**只减掉位置 embedding，不减 token embedding**，注释说明了原因：「The token embeddings would too, except due to the parameter sharing these params are actually used as weights in the final layer, so we include them.」——weight tying 时 `wte` 就是 lm_head，是真矩阵乘。**这和 torchtitan 的 `get_nparams_and_active_nparams` 里那段逻辑完全同构**：

```python
lm_head_parameter_ids = {id(p) for p in lm_head.parameters()} if isinstance(lm_head, nn.Module) else set()
for module in model.modules():
    if isinstance(module, nn.Embedding):
        for param in module.parameters(recurse=False):
            if id(param) not in lm_head_parameter_ids:
                parameter_weights[id(param)] = Fraction(0)
```

`fwdbwd_per_iter` 是梯度累积步数 × micro-batch 数。缺陷：**单卡口径，没有并行；也没有区分 MFU/HFU（nanoGPT 默认不开重算）。** 作为教学最小实现刚好。

### 3.7 HTA：GPU idle 的三分类实现

`hta/analyzers/breakdown_analysis.py:745–800`：

```python
gpu_kernels_s["end_ts"] = gpu_kernels_s.ts + gpu_kernels_s.dur
gpu_kernels_s["prev_end_ts"] = gpu_kernels_s.end_ts.shift(1)
gpu_kernels_s["idle_interval"] = gpu_kernels_s["ts"] - gpu_kernels_s["prev_end_ts"]
gpu_kernels_s["idle_category"] = IdleTimeType.OTHER.value

"""
Host wait:
    If the current kernel's runtime started after previous kernel's end time
    this means the Host/CPU was not enqueuing kernels fast enough.
CPU  Runtime 0             Runtime 1
GPU     |--------Kernel 0      |-----------Kernel 1
"""
is_host_wait = gpu_kernels_s["ts_runtime"] > gpu_kernels_s["prev_end_ts"]
gpu_kernels_s.loc[is_host_wait, "idle_category"] = IdleTimeType.HOST_WAIT.value

is_kernel_kernel_delay = ~is_host_wait & (gpu_kernels_s["idle_interval"] < consecutive_kernel_delay)
gpu_kernels_s.loc[is_kernel_kernel_delay, "idle_category"] = IdleTimeType.KERNEL_WAIT.value
```

`ts_runtime` 是通过 correlation id 关联到的 CPU 端 `cudaLaunchKernel` 的时间戳。**判据只有两条不等式，很好画图**：空隙的起点如果晚于 CPU 的 launch 时刻 → GPU 在等 CPU；否则如果空隙 < 30 ns → 纯启动开销；剩下的归 OTHER。

`IdleTimeType` / `KernelType` 定义在 `hta/utils/utils.py:20–31`：

```python
class KernelType(Enum):
    COMMUNICATION = 0; MEMORY = 1; COMPUTATION = 2; OTHER = 3
class IdleTimeType(Enum):
    HOST_WAIT = 0; KERNEL_WAIT = 1; OTHER = 2
```

`get_temporal_breakdown()`（L658–740）的核心三行：

```python
comp_kernels = merge_kernel_intervals(gpu_kernels[gpu_kernels["kernel_type"].eq(KernelType.COMPUTATION.name)].copy())
compute_time = comp_kernels.end.sum() - comp_kernels.ts.sum()
non_compute_time = kernel_time - compute_time - idle_time
```

`merge_kernel_intervals` 求区间并集 —— 所以**多条 stream 上并发的计算只算一次**，而与计算重叠的通信被吸收进 compute_time，`non_compute_time` 只剩「裸露的通信/访存」。

---

## 4. 关键数字（数字 / 条件 / 出处）

### 4.1 各家公开的 MFU / HFU

| 模型 | 卡型 & 规模 | 数字 | 口径与条件 | 出处 |
|---|---|---|---|---|
| GPT-3 175B | V100 | **MFU 21.3%** | 基于 24.6 「non-attention model TFLOP/s per GPU」，OpenAI 经 Patterson 2021 转述 | PaLM Table 3 + §4.1 |
| Gopher 280B | 4096 TPU v3 | **MFU 32.5%** | 基于 0.0152 steps/s（作者私下沟通，脚注 3） | PaLM Table 3 + §4.1 |
| Megatron-Turing NLG 530B | 2240 A100 | **MFU 30.2%**（含注意力）/ 29.7%（不含） | 吞吐 65.43K tokens/s = 1920×2048/60.1；算式 $(65.43\times6\times530)/(312\times2240)$。脚注 4 声明这与 Megatron 仓库和 Narayanan 2021 的数**不同** | PaLM Table 3、App. B |
| **PaLM 540B** | 6144 TPU v4（峰值 275 TFLOP/s/chip） | **MFU 46.2%**（含注意力）/ 45.7%（不含）；**HFU 57.8%** | 吞吐 238.3K tokens/s，batch 2048，seq 2048，开 rematerialization；算式 $(238.3\times6\times540)/(275\times6144)$ | PaLM Table 3、§4.1、App. B |
| PaLM 8B / 62B / 540B | — | TFLOPs/token（非注意力+注意力）**0.0550 / 0.388 / 3.28**；含 remat **0.0561 / 0.392 / 4.10** | 8B、62B 只在 self-attention 里用 remat；540B 全用 | PaLM Table 22 |
| PaLM 540B 训练总量 | 780B tokens | **2.56e24 FLOPs**，29600 PetaFLOP/s-days | | PaLM Table 22 |
| Megatron GPT 1T | **3072 A100**，TP=8、PP=64、batch 3072 | **163 TFLOP/s/GPU = 52% of peak**，聚合 **502 PFLOP/s** | **HFU**（式 (3) 含全量重算）。MFU ≈ **39.0%**【补·自算，×0.7502】 | Narayanan 2021 Table 1 |
| Megatron GPT 145.6B | 1536 A100，TP=8、PP=8 | 148 TFLOP/s/GPU = 47%（HFU） | 同上 | Narayanan 2021 Table 1 |
| Megatron GPT 1.7B | 32 A100，TP=1、PP=1 | 137 TFLOP/s/GPU = 44%（HFU），聚合 4.4 PFLOP/s | 全表最小的一行，MFU 从 44% 起 | Narayanan 2021 Table 1 |
| Megatron GPT-3 175B | 1024 A100，batch 1536 | 140 TFLOP/s/GPU（HFU 45%）；34 天训完 300B tokens | MFU ≈ **33.8%**【补·自算】 | Narayanan 2021 §5.1 |
| Korthikanti 22B | 8 A100，TP=8、无 DP、batch 4、seq 2048 | **MFU 41.5% / HFU 43.7%**，迭代 1.10 s | SP + selective recompute；对照 full recompute 1.42 s | Korthikanti Table 5 |
| Korthikanti 175B | 64 A100，TP=8、PP=8 | **MFU 51.4% / HFU 52.8%**，13.75 s（vs full recompute 18.13 s，+31.8%） | 同上 | Korthikanti Table 5 |
| Korthikanti 530B | 280 A100，TP=8、PP=35 | **MFU 56.0% / HFU 57.0%**，37.83 s（vs 49.05 s，+29.7%） | 同上 | Korthikanti Table 5 |
| Korthikanti 1T | 512 A100，TP=8、PP=64 | **MFU 56.3% / HFU 57.0%**，71.49 s（vs 94.42 s，+32.1%） | 同上 | Korthikanti Table 5 |
| Korthikanti 530B + 8-way DP | 2240 A100 | 迭代 37.83 → **39.15 s**，MFU **56.0% → 54.2%** | 梯度 all-reduce **完全没有与反向重叠** | Korthikanti §6.3 |
| **Llama 3 405B** | **8192 H100**，TP8/CP1/PP16/DP64，seq 8192，16M tokens/batch | **430 TFLOPs/GPU，BF16 MFU 43%** | 峰值取 989 TFLOP/s【补·反推：430/989=43.5%】 | Llama 3 Table 4 |
| Llama 3 405B | **16384 H100**，TP8/CP1/PP16/DP128，seq 8192 | **400 TFLOPs/GPU，MFU 41%** | 掉点原因论文写明：「lower batch size per DP group needed to keep the global tokens per batch constant」 | Llama 3 Table 4 + §3.3.2 |
| Llama 3 405B 长上下文 | 16384 H100，TP8/**CP16**/PP16/DP8，**seq 131072** | **380 TFLOPs/GPU，MFU 38%** | CP 用 all-gather 式（K/V 先 all-gather），暴露在关键路径上但因 GQA 而量小 | Llama 3 Table 4 + §3.3.2 |
| Llama 3 405B 预训练预算 | — | **3.8e25 FLOPs** | = $6\times405\text{e}9\times15.6\text{e}12 = 3.79\text{e}25$【补·自算，验证他们用的就是裸 $6ND$，不含注意力项】 | Llama 3 §3.2.1、§1 |
| Llama 3 集群可用度 | 16K H100，54 天 | **>90% effective training time**；466 次中断（47 计划内 + 419 意外），78% 归因硬件，GPU 类占意外中断 58.7%；仅 3 次需人工 | 「effective training time measures the time spent on useful training over the elapsed time」 | Llama 3 §3.3.4、Table 5 |
| Llama 3 昼夜波动 | 同上 | **1–2% 吞吐波动**（时段相关） | 中午温度高 → GPU DVFS 降频 | Llama 3 §3.3.4 |
| Megatron-LM v0.20 benchmark | **6144 H100**，2B–462B，vocab 131072，seq 4096 | **MFU 41% → 47–48%**（随模型增大超线性） | 开了 `--overlap-grad-reduce`、`--overlap-param-gather`、`--tp-comm-overlap`；「Throughputs include all operations (data loading, optimizer steps, communication, and logging)」；**未训到收敛** | Megatron-LM README（commit b1fe759） |
| Megatron-LM 强扩展 | GPT-3 175B，**96 → 4608 H100**，batch 恒定 1152 | **MFU 47% → 42%** | 「Communication becomes more exposed at larger scale」 | 同上 |
| **DeepSeek-V3** | **2048 H800**，671B/37B active，seq 4K，FP8 训练 | 每 1T tokens **180K H800 GPU-hours**（2048 卡上 3.7 天）；预训练 **2664K**，+ 长上下文 119K + 后训练 5K = **2788K** GPU-hours；按 $2/GPU-hour 合 **$5.576M** | 报告**没有给 MFU** | DeepSeek-V3 Table 1、§1 |
| DeepSeek-V3 隐含 MFU | 同上 | **1543 tokens/s/GPU**；6N 口径 **342.6 TFLOP/s/GPU = 34.6%**；+ 注意力（Megatron 对折口径）**390 TFLOP/s = 39.4%**；+ 注意力（torchtitan 不对折）**437 TFLOP/s = 44.2%**。若拿 FP8 峰值 1979 当分母则腰斩为 17.3% / 19.7% / 22.1% | 【补·自算】假设：H800 BF16 dense 峰值 989 TFLOP/s；$N_{active}=37$B；未计 MTP 模块的额外 FLOPs；未扣除 20/132 SM 的通信占用 | 自算，输入全部来自 DeepSeek-V3 §1、§4.2 |
| DeepSeek-V3 通信占 SM | H800（132 SM） | **20/132 = 15.2% 的 SM 专门用于 all-to-all** | 「tensor cores remain entirely under-utilized」 | DeepSeek-V3 §3.5.1 |

### 4.2 HFU / MFU 比值

| 场景 | 比值 | 来源 |
|---|---|---|
| 全量重算（教科书） | **4/3 ≈ 1.333** | $(1+2+1)/(1+2)$；Narayanan 式 (3) 的 96 ÷ Korthikanti 式 (7) 的 72 |
| 全量重算 + 词表修正（GPT-3 形状） | 1.3322 | 【补·自算】$l{=}96,h{=}12288,s{=}2048,V{=}51200$ |
| selective recompute | **$1+\frac{s}{6h}$** | Korthikanti 式 (9)；Table 5 四行实测 1.0530 / 1.0272 / 1.0179 / 1.0124，与理论 1.0556 / 1.0278 / 1.0167 / 1.0133 相符 |
| PaLM 540B（75% 非注意力前向 + 全部注意力前向） | **1.2509** | 【补·自算】$7.5N/6N$；与 Table 22 的 4.10/3.28 = 1.2500、报告的 57.8/46.2 = 1.2511 一致 |
| 不重算 | 1.000 | |

### 4.3 硬件峰值（BF16 dense，MFU 分母用）

| 卡 | dense BF16 | with sparsity | 来源 |
|---|---|---|---|
| A100 (40/80GB) | **312 TFLOP/s** | 624 | A100 datasheet「312 TFLOPS \| 624 TFLOPS\*」，「\* With sparsity」 |
| H100 SXM / H200 | 989 | (1979) | torchtitan `get_peak_flops` L173/176 |
| H100 NVL / PCIe | 835 / 756 | | 同上 |
| H20 | 148 | | 同上（来源是 Tom's Hardware，非一手） |
| B200 / B300 | 2250 | | 同上 |
| GB200 / GB300 | 2500 | 5000 | 同上 |
| MI300X / MI325X | 1300 | | 同上 |
| MI355X | 2500 | | 同上 |
| MI250X（per GCD） | 191.5 | | 同上 |
| L40S | 362 | | 同上 |
| A6000 | 154.85 | 309.7 | 同上 |
| TPU v4 | **275** | | PaLM App. B 的算式 $(238.3\times6\times540)/(275\times6144)$ |

### 4.4 其他量化事实

| 数字 | 条件 | 出处 |
|---|---|---|
| CUDA kernel launch 的 CPU 侧耗时 **5–20 μs** | 通常情形 | HTA `cuda_kernel_launch_stats.rst` |
| kernel-kernel 空隙判定阈值 **30 ns**（可调） | `consecutive_kernel_delay` 默认值 | HTA `trace_analysis.py:586` |
| stream queue length ≥ **1024** 时 CPU 会 stall | CUDA 每条 stream 的在途上限 | HTA `augmented_counters.rst` |
| 全量重算的时间开销 **30–40%**（理论 33%） | Megatron 实测；22B 单层 39%、530B/1T 36% | Korthikanti §1、§6.2、Fig. 8（另见 `activation-recompute.md`） |
| selective recompute 的时间开销 **2–7%** | 22B 单层 7%、530B/1T 2% | Korthikanti §6.2、Fig. 8 |
| PaLM 跨 pod 只有 **1.95×** 而不是 2× | 6144 chips = 2 pods，跨 pod 梯度归约未与反向重叠 | PaLM §4 |
| checkpoint 每卡 **1 MB – 4 GB** | Llama 3 405B | Llama 3 §3.3.1 |
| 存储集群 240 PB / 7500 台，持续 2 TB/s、峰值 7 TB/s | 同上 | Llama 3 §3.3.1 |

---

## 5. 常见误解与澄清

1. **「Megatron 论文报的 52% 是 MFU。」** 不是。Narayanan 2021 式 (3) 的系数 96 已经包含了全量重算的那次前向（§5.1 原文：「equation (3) assumes activation recomputation」），所以 Table 1 的 52% 是 **HFU**。对应的 MFU 约 **39%**【补·自算】。PaLM Table 3 里 MT-NLG 530B 报 30.2% MFU，并在脚注 4 明确说「This differs from the earlier benchmark numbers reported in GitHub repository Megatron LM and Narayanan et al. (2021b)」——就是在指这件事。

2. **「现在 Megatron 报的也是 HFU。」** 也不是了。当前代码（v0.20.0，`training.py:1084`）用的是 `forward_backward_expansion_factor = 3`，**不含重算**，日志里的 `throughput per GPU (TFLOP/s/GPU)` 是 model FLOP/s，README 里的 41–48% 叫的也是 MFU。**引用 Megatron 的数字必须先看是哪一年的。**

3. **「$C = 6ND$ 精确到几个百分点。」** 只在 $s \ll 6h$ 时成立。误差恰好是 $\frac{s}{6h}$（DeepSeek LLM Table 3 逐行验证）：GPT-3 形状 2.8%，但 8 层 512 宽 + 4K 上下文的小模型误差 **133%**，长上下文（Llama 3 的 131K / 16384）误差 **133%**。scaling law 的拟合尤其怕这个，因为小模型点位偏得最多——DeepSeek 就是为此改用 $M = 72n_{layer}d^2 + 12n_{layer}d\,l_{seq}$。

4. **「$6N$ 里的 $N$ 是模型参数量。」** 三处要小心：(a) MoE 要用 **active** 参数量（Megatron 只数 top-k 个专家，torchtitan 给 routed expert 权重 `top_k/num_experts`）；(b) **input embedding 不算**（是 gather 不是 matmul），但 **lm_head 要算**，weight tying 时这两者是同一份权重、只能算一次（nanoGPT `get_num_params` 和 torchtitan `get_nparams_and_active_nparams` 都专门处理了）；(c) 视觉编码器之类「不随文本 token 数线性增长」的子树要单独排除（torchtitan 的 `modules_excluded_from_active_params` 参数就是干这个的）。

5. **「注意力的 FLOPs 因为 causal mask 要除以 2。」** 取决于你跟谁比。**Narayanan 2021、Korthikanti 2022、PaLM、torchtitan 都不除**（torchtitan docstring：「we follow the convention and do not account for sparsity in causal attention」）；**当前 Megatron 代码除**（`training.py:1186` 的 `/ 2  # causal mask`）。两者在注意力二次项上差 2 倍。对 MHA + 短序列这没什么（那项本来就 3%），但对 **MLA + 长上下文**能差好几个百分点的 MFU（DeepSeek-V3：39.4% vs 44.2%）。**报 MFU 时必须写清用的哪一边。**

6. **「FlashAttention 反向重算的那次 $QK^\top$ 要算进去。」** 算 HFU 要，算 MFU 不要。torchtitan docstring 第 2 条写得最清楚：「the flash attention does 1 more matmul recomputation in the backward but **recomputation should not be counted in calculating MFU** (+0)」。

7. **「MFU 用手册上的峰值就行。」** 手册的头条数字通常是 **with sparsity**（2 倍虚高）。A100 datasheet 的 BF16 行是「312 TFLOPS | 624 TFLOPS\*」，星号是 with sparsity。torchtitan 在 A6000 那行专门注了「NOTE: 309.7 TFLOPS is with sparsity; dense value is half」。**MFU 一律用 dense。**

8. **「FP8 训练能把 MFU 提到 80%。」** 只是换了分母的问题。torchtitan 干脆在量化开启时把 MFU 置 `None`（`metrics.py:494`），理由是「MFU is based on BF16 peak FLOPS which is misleading when quantization (FP8/MX) is active」。Llama 3 的表头写 "BF16 MFU" 也是同一个声明。**FP8 的真实收益应该报 tokens/s 或 TFLOP/s，不要报 MFU。**

9. **「HFU 高说明系统好。」** 反了。PaLM §4.1 提出 MFU 的全部动机就是这个：「using additional hardware FLOPs can save memory, but the ultimate goal of a training system is to achieve a high throughput in tokens per second (and therefore a fast time to train), **not to use as many hardware FLOPs as possible**」。极端例子：把重算全开、算子拆得更碎，HFU 会涨、MFU 会跌。

10. **「MFU 40% 说明有 60% 的时间 GPU 是空的。」** 不对。GPU 可能一直忙，只是忙在 (a) 重算、(b) memory-bound 的 norm/softmax/逐元素、(c) 通信 kernel、(d) 精度转换和 layout 变换上。HTA 的 temporal breakdown 会明确告诉你 idle 到底占几个点——很多真实 job 的 idle 只有个位数百分比，剩下的「丢失」全在非 GEMM kernel 里。**「MFU 低 = GPU 空转」是个需要用 trace 证伪的假设，不是结论。**

11. **「MFU 40% 意味着集群交付 40%。」** 还要再乘 goodput。Llama 3 的 >90% effective training time 意味着实际交付是 $0.43\times0.9 \approx 39\%$。Megatron 的 `cumulative_throughput`（`training.py:3839`）就是把这两层乘在一起报的。

12. **「padding 不影响 MFU。」** 影响，而且是往高了虚报：定长 BSHD 下 padding token 走了完整的 GEMM，这些 FLOPs 既进了分子也进了墙钟。Megatron 的 THD 路径改用 $\sum L_i$ 和 $\sum L_i^2$ 做分子（`training.py:832–847` 的 docstring 讲得很细），把 padding 从 FLOPs 里挤掉——**同一个 job 从 BSHD 切到 THD，MFU 数字会掉，但真实效率是变好了。**

13. **「Kaplan 的 $C_{forward} = 2N + 2n_{layer}n_{ctx}d_{attn}$ 和 PaLM 的 $6N + 12LHQT$ 是一回事。」** 主项一样，注意力项**差 2 倍**。PaLM 的前向注意力项是 $4LHQT$（两个 matmul 各 $2HQT$），Kaplan Table 1 的 Mask 行只写 $2n_{layer}n_{ctx}d_{attn}$。Megatron / Korthikanti 与 PaLM 一致（每层前向 $4Bs^2h$）。**引用注意力项时以 PaLM/Megatron 为准，Kaplan 的那一项偏小一半**（见第 8 节）。

---

## 6. 与本专栏其他文章的接口

（动笔前已 grep 过 `src/content/posts/` 全部 39 篇；`MFU`/`HFU` 这两个词目前**只在 `kimi-k3-08-parallel-moonep.mdx:27` 出现过一次**，而且是「论文没给 MFU」的否定式提及。所以这篇是专栏里第一次正面讲 MFU，可以放心当作该概念的**定义篇**，其他文章以后引它。）

### 6.1 已经讲过、只需引用的（**不要重讲**）

| 概念 | 已在哪篇 | 那边是怎么写的 | 本篇怎么用 |
|---|---|---|---|
| 一层前向 FLOPs $24bSd^2 + 4bS^2d$、反向是前向 2 倍 | `llm-parallel-overview.mdx`「先把要切的东西摆出来」（L32） | 原话：「一层的前向 FLOPs 约 $24\,bSd^2 + 4\,bS^2d$，前一项是矩阵乘，后一项是注意力分数；反向是前向的两倍」 | **本篇只需说「这个式子在并行总览里已经给了，这里把它推到闭式并加上词表项」**，然后直接进 $s/(6h)$ 和 $V/(16lh)$ |
| $\Psi \approx 12Ld^2$（注意力 $4d^2$ + MLP $8d^2$） | 同上 | 已写明拆分 | 引用，用来说明 $6N$ 里的 $N$ 从哪来 |
| 六种并行、device mesh、集合通信量表 | `llm-parallel-overview.mdx` 全篇，尤其结尾的通信量表（$4\Psi$/步、$16bSd$/层 等） | 完整 | 第 (2) 桶「未重叠通信」直接引这张表说「通信量已知，问题是能不能藏进计算」 |
| all-reduce = reduce-scatter + all-gather | `llm-parallel-overview.mdx` | 已强调 | 引用 |
| 流水线气泡 $(P-1)/(m+P-1)$、interleaved $(P-1)/(mV+P-1)$ | `llm-pipeline-1f1b.mdx`「推导一」（L42–50）+ 结尾表 | 完整推导 + 可拖的时间线组件 | **第 (1) 桶只给一句话 + 链接，绝不重推**。可以补的只有 DeepSeek-V3 Table 2 的 DualPipe 那一行（1F1B / ZB1P / DualPipe 三者对比）和 Llama 3 的 $\frac{PP-1}{V\cdot M}$ 写法 |
| 在途激活 $P-r$ 份、虚拟段的显存代价 | `llm-pipeline-1f1b.mdx`「推导二」 | 完整 | 只在解释「为什么不能无脑加 $m$」时引用 |
| 每参数 16 字节、ZeRO 三级 | `llm-dp-zero.mdx` | 完整 | 本篇不碰显存账，只在「为什么要重算」时一句带过并链接 |
| 五类显存、激活公式 $a\times S\times\frac1P\times n_{在途}$、重算/量化/offload 三种货币 | `llm-memory-ledger.mdx`「激活这一行怎么算」「搬走一行，付一种货币」 | 已把重算定义为「付 FLOPs 这种货币」 | **本篇是那句话的定量版**：付的 FLOPs 具体是多少（HFU/MFU = 4/3 或 $1+s/6h$），以及这些 FLOPs 为什么不进 MFU。**互相链接，本篇不重复三种货币的分类** |
| 前缀缓存、KV 池、集群路由 | `llm-serving-cache.mdx` | 完整 | **不相干**（那是推理侧）。本篇如果要提推理的 MFU，只说「推理 decode 阶段是 memory-bound，MFU 天然极低，该看的是 MBU（memory bandwidth utilization）」并链过去，不展开 |
| 重算的三种粒度、$sbh(34+5as/h)$、full 39% / selective 7% | `drafts/llm-perf/refs/activation-recompute.md`（未发布，是姊妹 ref） | 完整，含 Korthikanti Table 4/5 的时间数据 | **分工**：那篇讲「重算省多少显存、多花多少时间」，本篇讲「多花的这些 FLOPs 记在 HFU 不记在 MFU，比值是多少」。Korthikanti Table 5 两篇都会用，但那篇取迭代时间列，本篇取 MFU/HFU 两列 |

### 6.2 本篇独占、别的文章不要碰的

- MFU / HFU / TFLOP/s-per-GPU 三个口径的**定义与换算**（这是本篇的核心资产，其他文章一律链过来）。
- $96Bslh^2(1+\frac{s}{6h}+\frac{V}{16lh})$ 的**逐项推导**，尤其 $V/(16lh)$ 的来历（并行总览只给了 transformer 层，没给词表项）。
- $C = 6ND$ 的**误差分析**（DeepSeek Table 3）。
- **分母的坑**：dense vs sparsity、FP8 峰值、SKU 差异、SM 被通信占用。
- **profiler / trace 的读法**：HTA 的六种分析、Kineto 的 category 表、queue length、critical path。
- 各家 MFU 数字的**横向表**（§4.1）。

### 6.3 留给别的文章的（本篇只提一句 + 链接）

| 主题 | 留给谁 |
|---|---|
| 张量并行的 $f$/$g$ 与通信重叠、$T$ 怎么选 | 「并行」章第 2 篇（`llm-parallel-overview.mdx` 结尾预告过） |
| FSDP 单步时序、HSDP 二维 mesh、prefetch | `llm-dp-zero.mdx` 及规划中的 DP/FSDP 子系列（`drafts/llm-parallel/PLAN-dp-fsdp.md`） |
| all-to-all 实现与 MoE 负载不均 | 「并行」章 expert 并行篇；DeepSeek-V3 的 node-limited routing 归 `deepseek-v4-*` |
| DualPipe 的具体调度 | DeepSeek 系列（`deepseek-v4-07-systems.mdx`）；本篇只引 Table 2 的气泡对比 |
| MoonEP / K3 的并行方案 | `kimi-k3-08-parallel-moonep.mdx`（那篇已声明论文没给 MFU） |
| FlashAttention 的 IO 复杂度与反向重算 | `drafts/llm-perf/refs/flash-attention.md` → 对应正文 |
| 推理侧的 MBU、roofline、continuous batching | 「性能优化」章的推理篇 + `llm-serving-cache.mdx` |
| Muon / 优化器的 FLOPs（正交化的额外矩阵乘） | `deepseek-v4-06-muon.mdx` |

---

## 7. 图的建议

**图 1（必画）：一次迭代的 FLOPs 分解条 + 三个口径的刻度尺。**
一条横向堆叠条表示「每 token 的 FLOPs」，按 §2.3 的逐项拆分着色：QKV 投影（$6h^2$）、$QK^\top$（$2sh$）、$PV$（$2sh$）、O 投影（$2h^2$）、MLP（$16h^2$）、lm_head（$2hV/l$，标注「只有一层但不容忽视」）。条子下面画三层刻度：
- 第一层「前向」= 1 份；
- 第二层「+ 反向 dgrad + wgrad」= 3 份（用两个不同深浅的重复块表示反向的两次 GEMM，配一句「$y=Wx$ 要 $W^\top dy$ 和 $dy\,x^\top$」）；
- 第三层「+ 重算」= 4 份，但**重算那一份用虚线框**，旁边标「**这一份进 HFU，不进 MFU** → HFU/MFU = 4/3」。
右侧再画一个滑块示意 $s/(6h)$ 和 $V/(16lh)$ 两项随 $s$、$h$、$V$ 变化时条子的比例（$s=6h$ 时注意力块和其余一样宽）。
**要表达的机制**：FLOPs 公式不是背来的，是「把每个矩阵乘列出来 × 做几遍」；MFU 和 HFU 的差别就是那个虚线框。

**图 2（必画）：一次迭代墙钟时间的瀑布，从「理论 GEMM 时间」跌到「实测迭代时间」。**
左边一根柱是 $t_{\text{GEMM}}^{\text{ideal}} = F_{\text{model}}/(nP)$（对应 MFU = 100%），右边一根是实测 $t_{\text{iter}}$，中间七段瀑布依次加高：重算、memory-bound 算子、流水线气泡、裸露的通信、kernel 空隙（再细分 host wait / kernel wait）、数据加载、checkpoint。**每一段旁边标两样东西**：(a) 一个真实数字与出处（重算 +33%、DP 未重叠 56.0→54.2%、强扩展 47→42%、launch 5–20 μs …）；(b) 在 trace 里怎么认（HTA 的哪个 API / 哪条曲线）。最右边再画一个乘号和一个 $\eta_{\text{goodput}}=0.9$ 的框（Llama 3 的 >90% effective training time），落到「集群实际交付」。
**要表达的机制**：「丢掉的那一半」不是一个黑洞，是七个可分别测量、可分别优化的桶；每个桶都有对应的诊断工具。

**图 3（可选）：同一个 job 的 Kineto 时间线放大图，标注三种 idle。**
上下两条泳道：CPU（`cpu_op` / `cuda_runtime`）和 GPU（`kernel`），用 correlation 的箭头连起来。画三段空隙并分别打标签：
- 空隙 A：CPU 的 launch 时刻晚于上一个 kernel 结束 → **Host wait**（判据 `ts_runtime > prev_end_ts`）；
- 空隙 B：< 30 ns 的微小缝 → **Kernel wait**（CUDA Graph 能消掉）；
- 空隙 C：等 event / stream sync → **Other wait**。
下面配一条 queue length 曲线，A 段掉到 0、B/C 段仍有在途。
**要表达的机制**：GPU 空转有三种截然不同的成因，判据是两个不等式，对应三种截然不同的修法（增大 batch / 融合算子 / CUDA Graph / 消同步）。

（**三张都不要用 mermaid**，按项目约定走 `FlowDiagram` + `SvgTex`；图 1 和图 2 的公式标注一律走 `SvgTex`，禁 `foreignObject`。图 2 如果做成交互的最好：滑 $s$、$h$、$P$、$m$、重算档位，七段瀑布跟着变。）

---

## 8. 待确认 / 没查到的点

1. **Korthikanti 附录 A 的 $B$ 到底是 micro-batch 还是 global batch。** 逐项描述里写「$B$ is the microbatch size」，但式 (7)/(8) 标的是 "per iteration"。一次 iteration 含 $m$ 个 micro-batch，两者差 $m$ 倍。Narayanan 2021 附录写的是「training batch size $B$」（global），式 (3) 也是 per iteration，自洽。**Korthikanti 那边疑似笔误，引用时建议统一按 global batch 写并注明。**

2. **Korthikanti 式 (8) 与正文的 3 倍不一致**（`activation-recompute.md` 第 8 节也记了）：正文说 selective 只多 $4Bs^2h$/层，式 (8) 减式 (7) 是 $12Bs^2h$/层。但式 (9) 的结论 $1+s/6h$ 与 Table 5 实测吻合到 0.5% 以内，所以**结论可信、中间步骤存疑**。没找到勘误。

3. **Kaplan Table 1 的注意力项比 PaLM/Megatron 小一半。** Kaplan: $C^{\text{fwd}}_{\text{attn}} = 2n_{layer}n_{ctx}d_{attn}$；PaLM/Megatron 换算过来是 $4 L\,T\,d_{attn}$。没在 Kaplan 文中找到解释（可能是只数了 $QK^\top$、或隐含了 causal 的 1/2）。**没查到官方说明，本笔记按 PaLM/Megatron 口径为准。**

4. **H100 / H800 的官方 datasheet 没拿到。** 本地 `h100.pdf` 抓下来的是 nvidia.com 的导航页不是规格页，转文本后没有任何 TFLOPS 数字。989 TFLOP/s 这个值目前的依据是 (a) torchtitan `get_peak_flops` 的硬编码 + 注释，(b) 反推 Llama 3 Table 4（430/989 = 43.5% ≈ 报告的 43%，380/989 = 38.4% ≈ 38%）。**但 16K GPU 那一行 400/989 = 40.4%，报告写 41%**，差 0.6 个点——可能是 TFLOPs 列做了四舍五入（真值 405 左右）。写文章时建议补一次官方 datasheet 的引用。另外 **H800 的 BF16 峰值是否与 H100 SXM 同为 989** 没有一手确认（业界共识是 H800 只砍 NVLink 带宽不砍算力，但没找到 NVIDIA 官方规格表）。§4.1 里 DeepSeek-V3 的隐含 MFU 依赖这个假设。

5. **DeepSeek-V3 没有报 MFU，也没有报 tokens/s。** §4.1 里那几个数是我从「180K H800 GPU-hours per 1T tokens」反推的，未计：MTP 模块的额外 FLOPs（depth=1，约多一个 layer + 一次 lm_head，粗估 +3–5%）、长上下文阶段（那 119K GPU-hours 单独列了）、FP8 与 BF16 混用的实际算力。**这几个数只能当量级参考，不能当论文数字引用。**

6. **Llama 3 405B 的总 GPU-hours 没在论文正文里找到。** 反推：$3.8\text{e}25 / 430\text{e}12 / 3600 = 2.46\times10^7$ GPU-hours（按 43% 那档）或 $2.64\times10^7$（按 41% 那档）。广为流传的 30.84M GPU-hours 出自 HuggingFace model card 而非本篇论文，且包含长上下文与后训练。**没在 arXiv 2407.21783v3 里找到该数字，用之前需另行核实。**

7. **Llama 3 的 MFU 分子用的是 $6N$ 还是 $6N + $ 注意力项，论文没说。** Table 4 只写 "TFLOPs/GPU" 和 "BF16 MFU"。405B 在 seq=8192 下的注意力项按 torchtitan 口径是 $6\times128\times256\times8192\times126 = 2.03\times10^{11}$ = 0.203 TFLOPs/token，相对 $6N = 2.43$ TFLOPs/token 是 **+8.4%**，不算小。**如果他们只用了 $6N$，真实 MFU 应该更高（43% → 46.6%）。**这一点影响与 PaLM 的横向可比性。

8. **Megatron-LM README 里那两张图（`images/model_table.png`、`weak_scaling.png`、`strong_scaling.png`）没读。** 41%→47–48% 和 47%→42% 是正文文字里的数，逐个模型的配置与 MFU 在图里，本地没解析图片。**想要逐行数据要去 [NVIDIA Megatron Bridge Performance Summary](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html)（README 给的链接），本次没抓。**

9. **PyTorch profiler 自带的 `torch.utils.flop_counter.FlopCounterMode` 没查。** 它是另一条「不靠公式、靠 dispatcher 拦截 aten 算子来数 FLOPs」的路，和 CUPTI 计数器、解析公式构成第三种口径。**本地 `torchtitan` 里没用到它，`Megatron-LM` 里也没搜到。值得单独补一次。**

10. **「MFU 的分母该不该扣掉不做 GEMM 的 SM」没有一致做法。** DeepSeek-V3 明说 20/132 SM 给了通信，但它算成本时显然没有把峰值按 112/132 折算。**没找到任何论文这么做。**这是个可以在文章里提出但不宜下结论的开放问题。

11. **HTA 的 CUPTI 例子在本地跑不通**（`examples/cupti_flops_analysis.ipynb` 的输出里有 `KeyError: ['smsp__sass_thread_inst_executed_op_ffma_pred_on.sum', ...] not in index`），说明那套 SASS 计数器名在新驱动/新 PyTorch 上可能已经变了。**引用「用 CUPTI 量 hardware FLOPs」时要注明这是 experimental feature**（HTA 文档自己也标了 `.. note:: This is an experimental feature in PyTorch and Holistic Trace Analysis.`）。

12. **Gopher 的 32.5% MFU 依据是「作者私下沟通」**（PaLM 脚注 3：「Gopher's training speed of 0.0152 steps per second is based on personal communication with the authors」），不是 Gopher 论文里的公开数字。**表格里应标注这一点。**
