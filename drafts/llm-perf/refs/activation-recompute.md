# 激活重计算的三种粒度：全量、selective、按层

## 0. 一句话：这篇要解决什么问题

反向传播要用前向的中间结果，一层 transformer 每个 micro-batch 要存 $sbh(34+5as/h)$ 字节；重计算（activation checkpointing / recomputation）是「不存、反向时重新前向算一遍」，问题是**丢哪些、按什么单位丢、多算多少**：全量（只留每层输入 $2sbh$，多算一整个前向 ≈ +33%）、selective（只丢注意力分数那 $5as^2b$，多算两个 $s^2$ 矩阵乘 ≈ 1–3%）、按层/分段（Chen 2016 的 $\sqrt{n}$ 分段和 Megatron 的 uniform/block），以及实现上如何让重算出来的 dropout 和第一次前向完全一致。

## 1. 一手资料清单

| 资料 | URL / 版本 | 读了哪些部分 |
|---|---|---|
| Chen, Xu, Zhang, Guestrin 2016, *Training Deep Nets with Sublinear Memory Cost* | arXiv 1604.06174（ar5iv HTML 全文，本地 `scratchpad/ar5iv_1604.06174.txt`） | §3 计算图内存优化、§4.1 Alg.1/Alg.2/Alg.3、§4.2 drop low-cost ops、§4.3 $O(\sqrt n)$ 推导、§4.4 递归 $O(\log n)$、§5 实验、附录 A |
| Korthikanti, Casper, Lym, McAfee, Andersch, Shoeybi, Catanzaro 2022, *Reducing Activation Recomputation in Large Transformer Models* | arXiv 2205.05198（ar5iv HTML 全文，本地 `scratchpad/ar5iv_2205.05198.txt`） | §1、§4.1–4.3（Eq.1–5）、§5（Table 2、Eq.6）、§6（Table 3/4/5、Fig.7/8）、附录 A（Eq.7–9）、附录 B（output deallocation）、附录 C（microbatch-level recompute） |
| NVIDIA Megatron-LM | github.com/NVIDIA/Megatron-LM，commit `b1fe7599e18a213292600177ad7ff290a1127160`（2026-09-05） | `megatron/core/transformer/transformer_config.py`（`recompute_*` 字段及 `__post_init__` 校验）、`megatron/core/recompute.py`（`checkpointed_forward`，即老版本 `TransformerBlock._checkpointed_forward` 拆出来的函数）、`megatron/core/transformer/transformer_block.py`、`megatron/core/transformer/attention.py`（`_checkpointed_attention_forward`）、`megatron/core/transformer/transformer_layer.py`（layernorm / mlp 的 selective 路径）、`megatron/core/transformer/moe/moe_layer.py`、`megatron/core/tensor_parallel/random.py`（`CudaRNGStatesTracker`、`CheckpointFunction`、`checkpoint`、`CheckpointWithoutOutput`）、`megatron/core/transformer/dot_product_attention.py`、`megatron/core/pipeline_parallel/schedules.py`（`deallocate_output_tensor`）、`megatron/training/arguments.py` |
| PyTorch | github.com/pytorch/pytorch `main` @ `b09b4ddcee56374f42be00c8cd33e3dff7c9c10d`（2026-09-05），raw 文件 `torch/utils/checkpoint.py`（2082 行）、`torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py`（313 行） | `CheckpointFunction`（reentrant）、`checkpoint()` 文档中的 reentrant vs non-reentrant 对比、`_checkpoint_impl`、`checkpoint_sequential`、NOTE [Nestable Checkpoint] 的 Rule 1–6、`_Holder` / `_CheckpointFrame` / `_checkpoint_hook` / `_recomputation_hook` / `_checkpoint_without_reentrant_generator_impl`；`CheckpointWrapper` / `OffloadWrapper` / `apply_activation_checkpointing` |
| DeepSpeed | github.com/deepspeedai/DeepSpeed，commit `32110a957c613aa097f4e1822aa71b1a6ef27e03`（2026-09-05） | `deepspeed/runtime/activation_checkpointing/checkpointing.py`（`CheckpointFunction`、`partition_activations`、`gather_partitioned_activations`、`non_reentrant_checkpoint`、`configure`）、`config.py`、`docs/_pages/config-json.md` 的 `activation_checkpointing` 段 |

未读但相关、留到第 8 节的：FlashAttention（arXiv 2205.14135）、TransformerEngine 的 `te_checkpoint` 与 `activation_recompute_forward`。

## 2. 核心机制与推导

### 2.1 Chen 2016：分段丢弃与 $O(\sqrt n)$ 的最优性

**动机**（§4.1）：计算图的 in-place 和 memory sharing（§3）能把推理的内存从 $O(n)$ 压到接近 $O(1)$，但训练不行——「most gradient operators will depend on the intermediate results of the forward pass, we still need $O(n)$ memory for intermediate results to train a $n$ layer network」。于是「drop some of the intermediate results, and recover them from an extra forward computation when needed」。

**算法**（§4.1 Alg. 1，线性链网络）：把 $n$ 层切成若干 segment；前向只记每个 segment 的输入 `temp[k]`，段内中间结果全丢；反向按段从后往前，先从 `temp[k]` 把该段重新前向一次放进 `localtemp`，再逐层反向。原文的结论句：「we only need to pay the memory cost to store the outputs of each segment plus the maximum memory cost to do backpropagation on each segment」。

Alg. 2 把它推广到任意计算图：用户给每个节点一个 mirror count $m(v)$（重算次数），段内节点 $m=1$、段边界 $m=0$，$m(v)=0$ 时退化为普通梯度图；$m>1$ 对应 §4.4 的递归。Alg. 3 是在给定预算 $B$ 下贪心选段边界的规划器（附录 A：先 $B=0$ 跑一次得 $x$（段间存储）和 $y$（段内峰值），再在 $B=\sqrt{xy}$ 附近 6 点网格搜索）。

**$\sqrt n$ 推导**（§4.3，Eq. 1，原文照录）：

$$
\text{cost-total}=\max_{i=1,\ldots,k}\text{cost-of-segment}(i)+O(k)=O\!\left(\frac{n}{k}\right)+O(k)
$$

第一项是「run back-propagation on each of the segment」的内存（段均分时为 $O(n/k)$），第二项是段间输出。「Setting $k=\sqrt n$, we get the cost of $O(2\sqrt n)$」。

【补】带常数的版本。设每层为反向保存的激活为 $A$ 字节、段边界（层输入）为 $B$ 字节，$k$ 段：

$$
M(k)=kB+\frac{n}{k}A,\qquad \frac{dM}{dk}=B-\frac{nA}{k^2}=0\ \Rightarrow\ k^*=\sqrt{\frac{nA}{B}},\qquad M^*=2\sqrt{nAB}.
$$

$A=B$ 时回到 $k=\sqrt n$、$M=2\sqrt n$。套到 transformer（Korthikanti 的 Eq.1 与 Table 2）：$A=sbh(34+5as/h)$、$B=2sbh$，得 $k^*=\sqrt{n\,(17+2.5as/h)}$、每段层数 $n/k^*=\sqrt{n/(17+2.5as/h)}$。对 $n=32$、$5as/h=64$ 这种大模型配置，每段层数 $\approx 0.8$，也就是说**当每层激活远大于层输入时，最优分段就是「一层一段」**，这正是 Megatron `--recompute-method uniform --recompute-num-layers 1` 的默认形态，也解释了 Korthikanti §5 为什么把「groups contain only a single layer」当基线。

**多算多少**（§4.3 与 §5.4）：「This algorithm only requires an additional forward pass during training」；「Since the backward operation is nearly twice as time consuming as the forward one, it only slows down the computation by a small amount」；实测「the sublinear allocation strategy costs 30% additional runtime compared to the normal strategy」（Titan X，ResNet 与 LSTM，Fig. 7）。【补】按 fwd : bwd = 1 : 2 算，多一次前向是 $1/(1+2)=33\%$；30% 与之相符。

**递归到 $O(\log n)$**（§4.4，Eq. 2–3）：把每段看成一个子图算子递归应用，$g(n)=k+g(n/(k+1))$，解得 $g(n)=k\log_{k+1}n$；$k=1$ 时 $g(n)=\log_2 n$，代价是「$O(\log_2 n)$ cost forward pass cost」（摘要写成总前向代价 $O(n\log n)$），「so may not be used commonly」。

**selective 的前身**（§4.2）：「drop the results of low cost operations and keep the results that are time consuming to compute」——Conv-BN-Activation 里保留卷积输出、丢 BN / 激活函数 / pooling 的输出。这就是 2022 年 selective recompute 的思想源头，也是 Megatron `CheckpointWithoutOutput`（§2.7）做的事。

### 2.2 Korthikanti 2022：每层激活 $sbh(34+5as/h)$ 的逐项来源

**约定**（§4）：「activations」指前向产生、反向需要的一切张量，包括 dropout mask，不含参数和优化器状态；忽略 $O(sb)$ 的小量（LayerNorm 的 mean/var）；激活按 16-bit 存（每元素 2 字节），**dropout mask 每元素 1 字节**；MLP 中间维 $4h$；符号 $s$ 序列长、$b$ micro-batch、$h$ 隐藏维、$a$ 头数、$t$ TP 度、$p$ PP 度、$L$ 层数、$v$ 词表（Table 1）。

**逐项清单**（§4.1，全部为字节）：

| 子块 | 张量 | 为谁的反向保存 | 字节 |
|---|---|---|---|
| 注意力 | Q/K/V 三个线性层的共享输入（LN 输出） | $W_{Q,K,V}$ 的权重梯度 | $2sbh$ |
| 注意力 | $Q$ 和 $K$ | $QK^T$ 的反向 | $4sbh$ |
| 注意力 | softmax 输出 | softmax 反向（需要输出本身） | $2as^2b$ |
| 注意力 | softmax 后的 dropout mask | dropout 反向 | $as^2b$ |
| 注意力 | dropout 输出（注意力概率） | $PV$ 对 $V$ 的梯度 | $2as^2b$ |
| 注意力 | $V$ | $PV$ 对 $P$ 的梯度 | $2sbh$ |
| 注意力 | 输出投影（linear projection）的输入 | $W_O$ 的权重梯度 | $2sbh$ |
| 注意力 | 注意力后的 dropout mask | dropout 反向 | $sbh$ |
| **注意力小计** | | | $11sbh+5as^2b$ |
| MLP | 第一线性层输入 | 权重梯度 | $2sbh$ |
| MLP | GeLU 输入 | GeLU 反向 | $8sbh$ |
| MLP | 第二线性层输入（GeLU 输出） | 权重梯度 | $8sbh$ |
| MLP | dropout mask | dropout 反向 | $sbh$ |
| **MLP 小计** | | | $19sbh$ |
| LayerNorm ×2 | 各自的输入 | LN 反向 | $4sbh$ |
| **合计** | | | $sbh(34+5as/h)$ （Eq. 1） |

$11+19+4=34$。【补】按「是不是 GEMM 的输入」再分一次：GEMM 输入 $2+4+2+2+2+8=20$，逐元素/归一化算子的输入或 mask $1+8+1+4=14$。这 14 里的 $8sbh$（GeLU 输入）和 $4sbh$（LN 输入）就是 Chen §4.2 意义上「算得便宜、占得大」的那类，Megatron 的 `layernorm` / `moe_act` selective 模块（§3.1）丢的就是它们。

**注意 $5as^2b$ 这项在 $h$ 外面**：它随 $s^2$ 增长且与 $h$ 无关，写成 $sbh\cdot 5as/h$ 只是为了和 34 放在同一个括号里比较。GPT-3（$a=96,s=2048,h=12288$）$5as/h=80$，MT-NLG（$a=128,s=2048,h=20480$）$5as/h=64$，都大于 34（§5）。

**张量并行**（§4.2.1，Eq. 2）：TP 只切 attention / MLP 块内部，「the input activations to these blocks ... are not parallelized」：

$$
sbh\left(10+\frac{24}{t}+5\frac{as}{ht}\right).
$$

【补】哪 10 个没被切：两个 LN 输入 4 + QKV 输入 2 + MLP1 输入 2 + 两个残差路 dropout mask 2 = 10；被切的 24 = $Q,K$ 4 + $V$ 2 + 投影输入 2 + GeLU 输入 8 + MLP2 输入 8。$5as^2b$ 按头切，也除以 $t$。

**序列并行**（§4.2.2，Eq. 4）：把 LN、dropout、残差这些「independent along the sequence dimension」的区域沿 $s$ 切，$f/\bar f$ 换成 $g/\bar g$（all-gather / reduce-scatter），通信量与 all-reduce 相同：

$$
sbh\left(\frac{10}{t}+\frac{24}{t}+5\frac{as}{ht}\right)=\frac{sbh}{t}\left(34+5\frac{as}{h}\right).
$$

一个实现细节（§4.2.2 末）：第一个线性层需要完整的 $Y$，但反向不存完整 $Y$，只存本 rank 的 $Y_i^s$，反向时再 all-gather 一次并与算 $Y$ 梯度的计算重叠——这本身就是一种「用一次通信换 $2sbh(1-1/t)$ 显存」的重建。这些内容在 `llm-parallel-overview.mdx` 已有，本文只引用。

**流水线并行**（§4.2.3，Eq. 5）：PP「does not uniformly divide the total memory required for activations by $p$」。1F1B 下第一 stage 要为 $p$ 个 micro-batch 保存激活，每 stage $L/p$ 层，所以第一 stage 存 $p\times L/p=L$ 层的激活，**与 $p$ 无关**：

$$
\text{Total activations memory}=\frac{sbhL}{t}\left(34+5\frac{as}{h}\right).
$$

Interleaved 调度（$m$ 个 virtual stage）要乘 $(1+\frac{p-1}{pm})$。【补】与 `llm-pipeline-1f1b.mdx` 的 warmup 公式核对：rank 0 在途 chunk 数 $2(P-1)+(V-1)P+1=VP+P-1$，每 chunk $L/(PV)$ 层，合计 $L\,(VP+P-1)/(PV)=L(1+\frac{P-1}{PV})$，与论文一致。

层外的东西（§4.3）：embedding dropout mask $sbhp/t$、最后 LN $2sbh/t$、输出层输入 $2sbh/t$、fp32 logits $4sbv/t$，合起来相对 Eq. 5 是 $\frac{p}{L}+\delta_{p=1}\frac{4}{L}(1+\frac{v}{h})$，22B 模型下 < 0.01%，忽略。

### 2.3 Selective：为什么只重算 $5as^2b$，代价为什么小

**论证**（§5）：$5as/h$ 那项「is due to the attention operations after the width of the network is increased by the linear layer calculating the Q, K, and V values; i.e., $QK^T$ matrix multiply, softmax, softmax dropout, and attention over $V$」；「These operations generally have large input sizes and thus large activations, however, the number of floating-point operations (FLOPs) per input element is very low」。Fig. 3 红框标的就是这四步。做法：把这一段包成一个 checkpoint，只存它的输入 $Q,K,V$（已经在 34 里），丢 $5as^2b$。

**FLOPs 推导**（附录 A，只数 GEMM）：每层前向 QKV 变换 $6Bsh^2$ + $QK^T$ $2Bs^2h$ + $PV$ $2Bs^2h$ + 输出投影 $2Bsh^2$ + MLP $16Bsh^2$，合计 $24Bsh^2+4Bs^2h$；反向 2 倍；加 logits $2Bshv$ 得 model FLOPs（Eq. 7）：

$$
72BLsh^2\left(1+\frac{s}{6h}+\frac{v}{12hL}\right).
$$

【补】三条比值，把「显存大、算得少」量化：

- 注意力分数部分占每层前向 FLOPs：$\dfrac{4Bs^2h}{24Bsh^2+4Bs^2h}=\dfrac{s/h}{6+s/h}$。GPT-3 $s/h=1/6$ → 2.7%；MT-NLG $s/h=0.1$ → 1.6%。
- 它占每层激活字节：$\dfrac{5as^2b}{sbh(34+5as/h)}=\dfrac{5as/h}{34+5as/h}$。GPT-3 → 70%；MT-NLG → 65%（即论文「save 70% and 65%」）。
- 「每字节激活对应多少 FLOPs」：注意力分数部分 $\dfrac{4Bs^2h}{5as^2b}=\dfrac{4h}{5a}$ = $0.8\times$ 头维；其余部分 $\dfrac{24Bsh^2}{34sbh}\approx 0.7h$。两者相差约 $a$ 倍（GPT-3 是 96 倍）。这就是「FLOPs per input element is very low」的定量版本。

**selective 多算多少**：重算这一段只需再做一次它的前向，即 $4Bs^2h$ 每层（附录 A：「an additional forward pass attention matrix computation ($2Bs^2h$ operations) and attention over values ($2Bs^2h$ operations)」）。相对 model FLOPs 的严格比值【补】：

$$
\frac{4Bs^2h}{72Bsh^2+12Bs^2h}=\frac{s/18h}{1+s/6h}\ :\quad \text{GPT-3 } 0.9\%,\ \text{MT-NLG } 0.55\%,\ 22\text{B}(s/h=1/3)\ 1.75\%.
$$

但论文 Eq. 8 写的 hardware FLOPs 是 $72BLsh^2(1+\frac{s}{3h}+\cdots)$，比 Eq. 7 多的是 $\frac{s}{6h}\cdot 72BLsh^2=12BLs^2h$，是 $4BLs^2h$ 的 3 倍；Eq. 9 的 $\text{hardware}/\text{model}\approx 1+s/6h$ 给出 GPT-3 2.78%、MT-NLG 1.67%，正是正文的「2.7% and 1.6% FLOPs overhead」。**正文的字面描述（只多两个矩阵乘）与 Eq. 8 的系数对不上**，见第 8 节。两种算法给的都是「个位数百分比」，结论不变。

**实测**（§6.2 Table 4，22B 模型单层，A100，$t=8$）：baseline fwd 7.7 ms / bwd 11.9 ms / 合计 19.6 ms；selective 的 bwd 13.2 ms，「overhead of selective recomputation is 1.3ms, or 11% of the 11.9ms baseline」，合计 overhead 7%；再加 SP 是 4%；530B 和 1T 上「the overhead is just 2%」（Fig. 8）。实测比 FLOPs 估计大，因为 softmax / dropout / mask 是访存受限的算子，FLOPs 计数不含它们。

**结果公式**（Table 2、Eq. 6）：TP + SP + selective 每层 $sbh\cdot 34/t$，总量 $34\,sbhL/t$，「scale linearly with sequence length and be independent of the number of attention heads」。只 TP 不 SP 时是 $sbh(10+24/t)$。

### 2.4 Full recompute：只存层输入，多算一次前向

**存多少**（§5、Table 2）：「storing (or "checkpointing") the input activations to a group of layers and recomputing other required activations using an extra forward pass」；一层一组时每层 $2sbh$，总量 $2sbhL$；「can be further reduced to $2sbhL/t$ if we only store a portion of activations in each tensor parallel rank. However, this approach requires an extra all-gather per layer」——论文不采用，但 Megatron 的 `--distribute-saved-activations` 和 DeepSpeed 的 `partition_activations` 做的正是这个（§3）。

【补】峰值不只是 $2sbhL$：按 Chen Eq. 1，反向到某一层时要临时重建这一层的全部激活，峰值 = $2sbh\cdot(\text{在途层数}) + sbh(34+5as/h)\cdot 1$（一层一段时）。Table 2 里的 $sbh(2)$ 是「平均每层」，不含这一项。

**多算多少**：多一次前向。用附录 A 的公式，每层前向 $24Bsh^2+4Bs^2h$，fwd+bwd 是它的 3 倍，所以理论 +33%——原文 §6.2 也说「as opposed to the expected 33%」。实测 22B 单层 39%（Table 4：bwd 从 11.9 涨到 19.5 ms，「64% overhead」于 bwd），原因是「an optimization in the backward pass where we overlap all-reduce communication with the linear weight's gradient computation」使得 bwd 本来就不到 2 倍 fwd，多出来的一次 fwd 相对占比就更大；530B / 1T 是 36%（Fig. 8）；§1 概括为「30–40% execution time overhead」。端到端（Table 5）：full recompute vs 「present work」（SP + selective）迭代时间 22B 1.42→1.10 s，175B 18.13→13.75 s，530B 49.05→37.83 s，1T 94.42→71.49 s，吞吐提升 29.0–32.1%。

### 2.5 按层：uniform 分段与 block 前几层

论文 §5 的表述：「A simple approach ... is to only checkpoint some of the transformer layers and store all the activations of other layers. This approach does not scale very well to large models; for example, when training MT-NLG there are only three layers per device, limiting the granularity」（Table 3：105 层 / 35 stage）。这是 selective 的第二个动机：按层调节的颗粒太粗。

Megatron 提供两种按层策略（`transformer_config.py` 第 576–588 行 docstring）：

- `uniform`：「uniformly divide the total number of transformer layers in a transformer block and recompute the input activation of each divided chunk」，`recompute_num_layers` = 每段层数 $N$。这就是 Chen Alg. 1 的分段，$k=L_p/N$。【补】每 rank 每 micro-batch 内存 $=\frac{L_p}{N}\cdot 2sbh+N\cdot A$（第二项是反向重建一段时的峰值），计算全程 +1 次前向。
- `block`：「recompute the input activations for only a set number of transformer layers per pipeline stage. The rest of the layers in the pipeline stage will not have any activations recomputed」，`recompute_num_layers` = 该 stage 前 $N$ 层做 checkpoint（代码上是 `layer_idx < recompute_num_layers`，从前往后数）。【补】内存 $=N\cdot 2sbh+(L_p-N)\cdot A$，计算只多 $N$ 层的前向，即 $+\frac{N}{L_p}\cdot 33\%$。这是连续可调的「重算多少层」旋钮，而 uniform 的旋钮是「一段多长」。

论文附录 C 还有第三个维度——**按 micro-batch**：第一 stage 在途 $p$ 份，「store all the activations for as many microbatches as possible given available device memory, and do full or selective recomputation of the rest」，后面 stage 在途 $\max(0,p-S)$ 份，很多后段根本不需要重算。在 SP + selective 之上，此法只再涨 MFU +0.7%（175B）/ +0.4%（530B），「because the selective recomputation overhead is as small as ~2%」。

### 2.6 重算与 dropout 随机数的一致性

问题：checkpoint 区域内的 dropout mask 没有被保存（它就是要丢的那 $as^2b$ 和 $sbh$），反向重跑前向时如果 mask 不同，重建出来的激活就与第一次前向不一致，梯度错误且无报错。三份代码的解决方式相同：**前向时快照 RNG 状态，重算前恢复，重算后再恢复现场**。

PyTorch reentrant（`torch/utils/checkpoint.py` `CheckpointFunction.forward` 第 250–260 行）：`preserve_rng_state=True` 时记 `ctx.fwd_cpu_state = torch.get_rng_state()`，并在设备已初始化时 `ctx.fwd_devices, ctx.fwd_device_states = get_device_states(*args)`（按输入张量所在的设备逐个取 generator 状态）；backward（第 303–311 行）用 `torch.random.fork_rng(devices=rng_devices, ...)` 包住重算，内部 `torch.set_rng_state(ctx.fwd_cpu_state)` + `set_device_states(...)`。non-reentrant 的 `recompute_fn`（第 1953–1985 行）逻辑相同。

Megatron 多一层：TP 组内「复制」区域（LN、残差 dropout）各 rank 必须用**相同**的随机数，「切分」区域（注意力 dropout 按头切）各 rank 必须用**不同**的随机数，所以 `model_parallel_cuda_manual_seed`（`random.py` 第 455–540 行）维护三套状态：默认（DP 用，`seed`）、`model-parallel-rng`（`seed + 2718 + tp_rank`）、`expert-parallel-rng`（`seed + 1024 + 100*ep_rank + etp_rank`）。切分区域的 dropout 用 `get_cuda_rng_tracker().fork()` 切到 TP 状态（`dot_product_attention.py` 第 216–218 行：非 SP 时 `with tensor_parallel.get_cuda_rng_tracker().fork(): attention_probs = self.attention_dropout(attention_probs)`；SP 时整个 block 的前向包在 `fork()` 里，`transformer_block.py` 第 622–625 行）。于是 Megatron 的 `CheckpointFunction.forward` 快照的是 `_get_all_rng_states()` = (CPU 状态, CUDA 默认状态, tracker 里全部命名状态的字典)（`random.py` 第 566–580 行），backward 在 `_fork_rng()` 里 `_set_all_rng_states(*ctx.rng_states)` 后重算（第 618–625 行）。类注释原话：「adapted from torch.utils.checkpoint with two main changes: 1) torch.cuda.set_rng_state is replaced with `_set_cuda_rng_state` 2) the states in the model parallel tracker are also properly tracked/set/reset」。`_set_cuda_rng_state` 的意义是直接设 generator 状态而不经过 `torch.cuda.set_rng_state` 的额外拷贝（第 135–175 行，含 CUDA graph 安全版本）。

DeepSpeed `checkpointing.py` 文件头注明「Code for rng checkpointing taken from NVIDIA Megatron-LM mpu/random.py b886b7bb972afe72bac0f5de4f42a4a7bae8ebef」，`CheckpointFunction.forward` 保存 `ctx.fwd_cpu_rng_state / fwd_cuda_rng_state / fwd_cuda_rng_state_tracker` 三样，backward 先存现场再设回前向状态、重算、再恢复（第 727–750 行）。

边界条件：只有走 torch generator 的随机性才被覆盖。TransformerEngine 的 fused attention 有自己的 RNG tracker，Megatron 提供 `use_te_rng_tracker` / `TECudaRNGStatesTracker`（`random.py` 第 375–388 行）；FP8/FP4 路径用 `te_checkpoint` 并把 `get_cuda_rng_tracker` 传进去（`recompute.py` 第 155–161 行）。`CudaRNGStatesTracker.fork()` 退出时还会检查 CPU RNG 状态是否被改动并告警（第 331–333 行）。

### 2.7 实现机制：reentrant、non-reentrant、discard-output 三种

**reentrant**（PyTorch `CheckpointFunction`，Megatron `tensor_parallel.checkpoint`，DeepSpeed `CheckpointFunction`）：一个 `autograd.Function`，forward 在 `torch.no_grad()` 下跑用户函数，只 `save_for_backward` 输入；backward 里 `detach_variable(inputs)`、`torch.enable_grad()` 下重跑前向得到局部图，再在 backward 内部调用 `torch.autograd.backward(outputs, grads)`——反向引擎里再进一次反向引擎，故名 reentrant。后果（`checkpoint()` docstring 的 note）：前向不记图，所以不能在 checkpoint 区域内做 backward；「At least one input and output must have `requires_grad=True`」；「only supports the `torch.autograd.backward` API for the backward pass without its `inputs` argument」，与 `.grad()` 不兼容（backward 第一行就检查 `torch.autograd._is_checkpoint_valid()`）；总是重算整个函数。

**non-reentrant**（`use_reentrant=False`，`_checkpoint_without_reentrant_generator_impl`）：不改 autograd 结构，靠 `torch.autograd.graph.saved_tensors_hooks`。前向在 `_checkpoint_hook(new_frame)` 上下文里正常跑、正常建图；每当 autograd 要保存一个张量，`pack_hook` 不存张量而返回一个空的 `_Holder` 占位对象并把它的弱引用追加到 `frame.weak_holders`（第 1341–1348 行）——所以区域内的中间激活都没被引用、可以立即释放；输入通过 `frame.save_inputs()` 存下。反向第一次 `unpack_hook(holder)` 时（第 1351–1395 行），若本 graph task（`gid`）尚未重算，就取 `frame.get_inputs()`，在 `_recomputation_hook` 上下文中重跑 `recompute_fn`；重算时的 `pack_hook`（第 1279–1318 行）按顺序把第 `recomp_idx` 个张量放进 `frame.recomputed[gid][holder.handles[gid]]`，当计数达到 `len(weak_holders)` 且 `early_stop` 时抛 `_StopRecomputationError` 提前退出（Rule 5：「Stop recomputation as soon as we've recomputed the saved tensors we know we need」）；然后 `check_recomputed_tensors_match` 核对两次保存的张量个数和 metadata（`determinism_check`）。返回后 `holder.handles[gid] = None`（Rule 4：重算出的张量用完即清，即使 `retain_graph=True`）。嵌套 checkpoint 的语义见 NOTE [Nestable Checkpoint] Rule 1–3：内层保存的张量只由最内层管理，内层的输入视为外层的保存张量，因此「To recompute any given saved tensor, we need to recompute all of the checkpoints wrapping it」。docstring 列出的差异：早停、前向记图（可在区域内 backward）、支持 `.grad()` 和 `inputs=`、不要求输入 `requires_grad`、支持嵌套结构和 detach 的张量。`_checkpoint_impl`（第 635–646 行）：`use_reentrant=None` 会 warn 并暂时取 `True`，「In a future release, we will raise an exception if use_reentrant is not passed」。

selective checkpoint 的 PyTorch 原生版本：`create_selective_checkpoint_contexts(policy_fn)`（第 1702 行起），用 `_CachingTorchDispatchMode` 在前向按 op 级策略决定保存还是丢弃，`_CachedTorchDispatchMode` 在重算时回放。这是 op 粒度的 selective，与 Megatron 的模块粒度 selective 是同一思想的两种切法。

**FSDP `checkpoint_wrapper`**：`CheckpointWrapper(mod, checkpoint_impl=CheckpointImpl.NO_REENTRANT)` 只是把 `torch.utils.checkpoint.checkpoint` 用 `partial(..., use_reentrant=(impl == REENTRANT))` 包成一个 `nn.Module`，forward 调 `self.checkpoint_fn(self._checkpoint_wrapped_module, *args, **kwargs)`；REENTRANT 且有 kwargs 时先 `_pack_kwargs` 摊平（reentrant 版不接受 kwargs）。默认 NO_REENTRANT。同文件的 `OffloadWrapper.forward` 是 `with save_on_cpu(pin_memory=True): return self._checkpoint_wrapped_module(...)`——同样基于 `saved_tensors_hooks`，只是 pack 时搬到 CPU 而不是丢弃；docstring 明说两种 wrapper 可以叠。`apply_activation_checkpointing(model, checkpoint_wrapper_fn, check_fn)` 按 `check_fn` 选子模块就地替换。

**discard-output**（Megatron `CheckpointWithoutOutput`，`random.py` 第 860–1025 行）：第三种形态。`checkpoint(run_function, *args)` 正常前向并**保留输出和图**，之后调用者在输出用完（例如 LN 输出已喂给下一个 GEMM）时调 `discard_output_and_register_recompute(hook_tensor)`：对每个输出 `output.untyped_storage().resize_(0)` 释放存储但保留 tensor 元数据，并在 `hook_tensor` 上 `register_hook(self._recompute)`；反向到 `hook_tensor` 时 `_recompute` 恢复 RNG、重跑函数，然后 `share_storage(output, recomputation_output)` 让原输出的 StorageImpl 指向新数据，所有 view 自动看到。这正是 Chen §4.2「drop the result of low cost operations」在 PyTorch 上的实现，用于 `layernorm`（`transformer_layer.py` 第 778–783 行 `tensor_parallel.CheckpointWithoutOutput(...).checkpoint(apply_module(self.input_layernorm), hidden_states)`）、`moe_act`、`gdn_norm_out`、`mhc`。

## 3. 代码落点

### 3.1 Megatron-LM：三个开关

`megatron/core/transformer/transformer_config.py`（commit b1fe759）第 565–612 行，docstring 摘录：

```python
recompute_granularity: Optional[Literal['full', 'selective']] = None
"""... 'selective' activation checkpointing where the submodules set in --recompute-modules is
checkpointed. The default is "core_attn" which is the memory intensive part of attention. ...
'full' will checkpoint the entire transformer layer. If None, no recompute is performed ...
'selective' always uses all layers."""

recompute_method: Optional[Literal['uniform', 'block']] = None
"""uniform will uniformly divide the total number of transformer layers in a transformer block
and recompute the input activation of each divided chunk at the specified granularity.  block
will recompute the input activations for only a set number of transformer layers per pipeline
stage.  The rest of the layers in the pipeline stage will not have any activations recomputed."""

recompute_num_layers: Optional[int] = None
"""When recompute_method is uniform, ... the number of transformer layers in each uniformly
divided recompute unit.  When recompute_method is block, ... the number of transformer layers
to recompute within each pipeline stage.  Must be None for 'selective'."""

distribute_saved_activations: Optional[bool] = False
"""If True, distribute recomputed activations across the model parallel group."""

recompute_modules: Optional[List[str]] = None
"""choices: "core_attn", "moe_act", "layernorm", "mla_up_proj", "mlp", "moe",
"shared_experts", "gdn_norm_out", "gdp_in_proj", "gdp_qkv", "mhc".  default: ["core_attn"]."""
```

`__post_init__` 校验（第 2068–2118 行）：`cpu_offloading` 与 `recompute_granularity` 互斥（「CPU offloading does not work when activation recomputation is enabled」）；`full` 必须给 `recompute_method` 和 `recompute_num_layers`；`selective` 时 `recompute_num_layers` 必须为 None；`distribute_saved_activations` 与 `sequence_parallel` 互斥；`recompute_modules` 缺省 `["core_attn"]`；`moe_act` 需要 `moe_grouped_gemm`。`megatron/training/arguments.py` 第 1425–1443 行另有：`--distribute-saved-activations` 要求 `tensor_model_parallel_size > 1` 且 `recompute_granularity == 'full'` 且 method 非 None；`selective` 时 `recompute_method` 必须为 None。第 610–617 行：旧开关 `--checkpoint-activations` 已废弃，`--recompute-activations` 等价于 `recompute_granularity = 'selective'`。

### 3.2 Megatron-LM：full 的分段循环

老版本的 `TransformerBlock._checkpointed_forward` 已拆成模块级函数 `megatron/core/recompute.py:checkpointed_forward`（`transformer_block.py` 第 24 行 `from megatron.core.recompute import checkpointed_forward`，第 670–671 行 `if self.config.recompute_granularity == 'full' and self.training: checkpointed_result = checkpointed_forward(self, ...)`）。核心是 `custom(start, end)` 返回一个把 `self.layers[start:end]` 串起来跑的闭包，`chunk_runner` 决定这段是否走 checkpoint，然后两种方法（第 146–204 行）：

```python
    def chunk_runner(start: int, end: int, use_checkpoint: bool):
        nonlocal hidden_states, context
        cf = custom(start, end)
        args = (hidden_states, attention_mask, context, context_mask, *rotary_pos_emb, padding_mask)
        if use_checkpoint:
            if self.config.fp8 or self.config.fp4:
                hidden_states, context = te_checkpoint(
                    cf, self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker, self.pg_collection.tp, *args)
            else:
                hidden_states, context = tensor_parallel.checkpoint(
                    cf, self.config.distribute_saved_activations, *args)
        else:
            hidden_states, context = cf(*args)
        ...
    if self.config.recompute_method == 'uniform':
        layer_idx = 0
        while layer_idx < self.num_layers_per_pipeline_rank:
            chunk_end = min(layer_idx + self.config.recompute_num_layers,
                            self.num_layers_per_pipeline_rank)
            chunk_runner(layer_idx, chunk_end, True)
            layer_idx += self.config.recompute_num_layers
    elif self.config.recompute_method == 'block':
        recompute_skip_num_layers = 0
        for layer_idx in range(self.num_layers_per_pipeline_rank):
            if (self.config.fp8 or self.config.fp4) and not hidden_states.requires_grad:
                recompute_skip_num_layers += 1
            use_checkpoint = (layer_idx >= recompute_skip_num_layers
                and layer_idx < self.config.recompute_num_layers + recompute_skip_num_layers)
            chunk_runner(layer_idx, layer_idx + 1, use_checkpoint)
```

解释：uniform 是 Chen Alg. 1，每段 `recompute_num_layers` 层，段边界的 `hidden_states` 是唯一被保存的张量；block 是每层单独一段，只有前 `recompute_num_layers` 层走 checkpoint。注释说明 block 在 FP8 下要跳过 `hidden_states.requires_grad` 为 False 的前几层，因为 reentrant 引擎「Need at least one input tensor with gradient computation」。

### 3.3 Megatron-LM：selective 的 `core_attn`

`megatron/core/transformer/attention.py` 第 394–396 行：`self.checkpoint_core_attention = (recompute_granularity == 'selective' and "core_attn" in recompute_modules)`；第 1598–1606 行调用点 `if self.checkpoint_core_attention and self.training: core_attn_out = self._checkpointed_attention_forward(query, key, value, attention_mask, ...)`。第 448–497 行：

```python
    def _checkpointed_attention_forward(self, query, key, value, attention_mask, rotary_pos_emb=None,
                                        attn_mask_type=None, attention_bias=None, packed_seq_params=None,
                                        core_attention_extra_kwargs=None):
        """Forward method with selective activation checkpointing."""
        ...
        checkpoint_inputs = [query, key, value, attention_mask, rotary_pos_emb, attn_mask_type]
        ...
        def custom_forward(*inputs):
            query, key, value, attention_mask, _, attn_mask_type, *tensor_kwarg_values = inputs
            attn_mask_type = AttnMaskType(attn_mask_type.item())
            ...
            output_ = self._run_core_attention(query, key, value, attention_mask,
                attn_mask_type=attn_mask_type, attention_bias=attention_bias,
                packed_seq_params=packed_seq_params, **extra_kwargs)
            return output_
        ...
        attn_mask_type = torch.tensor([attn_mask_type.value], dtype=torch.int)
        checkpoint_inputs[5] = attn_mask_type
        hidden_states = tensor_parallel.checkpoint(custom_forward, False, *checkpoint_inputs)
        return hidden_states
```

解释：checkpoint 的边界正好是 Fig. 3 红框——输入 $Q,K,V$（已在 34 里），内部 `_run_core_attention` 包含 $QK^T$、softmax、dropout、$PV$；`distribute_saved_activations` 固定为 `False`。注意 `_run_core_attention` 在 TE 或 FlashAttention 后端下是融合 kernel，这时 $5as^2b$ 本来就不会物化，见第 8 节。

其他 selective 模块的落点：`mlp` → `transformer_layer.py` 第 1093–1108 行 `tensor_parallel.checkpoint(functools.partial(apply_module(self.mlp), ...), False, pre_mlp_layernorm_output)`；`moe` → `moe_layer.py` 第 724–740 行同样包 `custom_forward`；`layernorm` / `moe_act` / `mhc` → `CheckpointWithoutOutput`（§2.7）。

### 3.4 Megatron-LM：`checkpoint` 与 `distribute_saved_activations`

`megatron/core/tensor_parallel/random.py` 第 582–660 行：

```python
class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, distribute_saved_activations, *args):
        _set_checkpointing()
        ctx.run_function = run_function
        ctx.distribute_saved_activations = distribute_saved_activations
        ctx.rng_states = _get_all_rng_states()          # (cpu, cuda, tracker dict)
        with torch.no_grad():
            outputs = run_function(*args)
        if distribute_saved_activations:
            ctx.input_0_shape = args[0].data.shape
            safely_set_viewless_tensor_data(
                args[0], split_tensor_into_1d_equal_chunks(args[0].data, new_buffer=True))
        ctx.save_for_backward(*args)
        _unset_checkpointing()
        return outputs

    @staticmethod
    def backward(ctx, *args):
        if not torch.autograd._is_checkpoint_valid() and not is_graph_capturing():
            raise RuntimeError("Checkpointing is not compatible with .grad(), ...")
        inputs = ctx.saved_tensors
        if ctx.distribute_saved_activations:
            safely_set_viewless_tensor_data(
                inputs[0], gather_split_1d_tensor(inputs[0].data).view(ctx.input_0_shape))
        with _fork_rng():
            _set_all_rng_states(*ctx.rng_states)
            detached_inputs = detach_variable(inputs)
            with torch.enable_grad():
                outputs = ctx.run_function(*detached_inputs)
        ...
        torch.autograd.backward(outputs, args)
        grads = tuple(inp.grad if isinstance(inp, torch.Tensor) else inp for inp in detached_inputs)
        return (None, None) + grads
```

解释：reentrant 结构；`distribute_saved_activations=True` 时把第一个输入（层输入 $2sbh$）按 1-D 等分只留本 TP rank 的 $1/t$，反向 all-gather 回来——即论文 §5 说的 $2sbhL/t$ 方案，代价是每层一次 all-gather。`checkpoint()`（第 663–676 行）在 CUDA graph warmup / capture 期间直接跳过 checkpoint。

### 3.5 Megatron-LM：流水线输出释放

`megatron/core/pipeline_parallel/schedules.py` 第 171–183 行 `deallocate_output_tensor(out, deallocate_pipeline_outputs)`：「Pseudo-deallocate (i.e., set to scalar) the output tensor's '.data' field. This method should be called right after the output tensor has been sent to the next pipeline stage. At this point, the output tensor is only useful for its '.grad_fn' field」。这是论文附录 B 的优化，第一 stage 省 $sbhp$（530B 配置下 2.73 GB）。它和重算无关但常被一起打开（`--deallocate-pipeline-outputs`，`arguments.py` 第 2446 行）。

### 3.6 PyTorch：两种实现的入口

`torch/utils/checkpoint.py` 第 652–663 行 `_checkpoint_impl`：`use_reentrant` 为真走 `CheckpointFunction.apply(function, preserve, *args)`，否则走 `_checkpoint_without_reentrant_generator_impl(...)` 生成器，`next(gen)` 装 hook → 跑 `function(*args, **kwargs)` → `next(gen)` 收尾。`checkpoint_sequential(functions, segments, input)`（第 701–790 行）就是 Chen Alg. 1：`segment_size = len(functions) // segments`，前 `segments-1` 段各包一个 `checkpoint(run_function(start, end, functions), input, ...)`，最后一段「has to be non-volatile」不包。non-reentrant 的 pack/unpack 已在 §2.7 摘录。

`torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py` 第 112–170 行 `CheckpointWrapper`、第 106–109 行 `OffloadWrapper`、第 196 行 `checkpoint_wrapper(module, checkpoint_impl=CheckpointImpl.NO_REENTRANT, checkpoint_fn=None, **kwargs)`、第 239 行 `apply_activation_checkpointing(model, checkpoint_wrapper_fn=checkpoint_wrapper, check_fn=...)`。

### 3.7 DeepSpeed：`partition_activations` 与 `cpu_checkpointing`

配置键（`deepspeed/runtime/activation_checkpointing/config.py` 第 27–43 行）：`partition_activations`、`number_checkpoints`、`contiguous_memory_optimization`、`synchronize_checkpoint_boundary`、`profile`、`cpu_checkpointing`，默认全 False / None。`docs/_pages/config-json.md`：`partition_activations`「Enables partition activation when used with model parallelism」；`cpu_checkpointing`「Offloads activation checkpoint inputs to CPU. With partition_activations it offloads the partitioned activations; otherwise it uses an asynchronous pinned side-stream copy that overlaps the CPU transfer with compute」，附带数字：H200 上 Qwen3-8B 全参 SFT、32K 序列、`use_reentrant=False`，异步 offload 使激活峰值降至多 ~14%，step 时间在无 offload 的 ~2% 以内，而阻塞式 offload 慢 1.4–1.9×。

`checkpointing.py` 第 387–441 行 `partition_activations(args, cpu_checkpoint, contiguous_checkpoint)`：对每个「is_activation_to_checkpoint」的输入（浮点、`numel >= mp_size`、无 `no_checkpointing` 标记），`item.detach().contiguous().view(-1).narrow(0, get_partition_start(item), partition_size).clone()` 只留本 mp rank 的 $1/t$，`cpu_checkpoint` 时放到 CPU；`contiguous_checkpoint` 时预分配 `num_layers` 个同形缓冲并写 0 预触页（注释解释是为了避免 cudaMemcpy 时才缺页）。第 276–312 行 `gather_partitioned_activations` 在 backward 里 `dist.all_gather_into_tensor(flat_tensor, part, group=mp_group)` 拼回。`CheckpointFunction.forward`（第 579–663 行）按 `PARTITION_ACTIVATIONS` / `CPU_CHECKPOINT` 三种分支决定保存什么，backward（第 668–795 行）先 gather / 搬回 GPU，再恢复 RNG、重算、`torch.autograd.backward`。`non_reentrant_checkpoint`（第 795 行起）是 torch non-reentrant 的 DeepSpeed 版：`Holder` 占位 + `weak_holder_list` + `checkpoint_pack / checkpoint_unpack / replay_pack`，docstring 列出的动机是「solve the back propagation error raised from all input requires no grad」。

对照结论：DeepSpeed 的 `partition_activations` ≡ Megatron 的 `distribute_saved_activations`（都只切 checkpoint 边界上的输入，不切段内激活）；`cpu_checkpointing` ≡ 把这份边界输入再 offload，和 FSDP `OffloadWrapper` 的 `save_on_cpu` 属于同一类；两者都不改变「段内重算」的 FLOPs 账。

## 4. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 每层激活 $sbh(34+5as/h)$ 字节 | 无并行，fp16，dropout mask 1 字节，MLP $4h$，忽略 $O(sb)$ | Korthikanti Eq. 1 |
| 注意力块 $11sbh+5as^2b$，MLP $19sbh$，LN $4sbh$ | 同上 | Korthikanti §4.1 |
| TP：$sbh(10+24/t+5as/(ht))$；TP+SP：$sbh(34+5as/h)/t$ | | Eq. 2、Eq. 4 |
| 第一 stage 总激活 $sbhL(34+5as/h)/t$，与 $p$ 无关；interleaved 乘 $(1+\frac{p-1}{pm})$ | 1F1B | Eq. 5、§4.2.3 |
| 层外激活占比 < 0.01% | 22B 配置 | §4.3 |
| $5as/h$：GPT-3 80，MT-NLG 64（22B 配置【补】107，1T【补】64） | $s=2048$ | §5、Table 3 |
| selective 省激活 70%（GPT-3）/ 65%（MT-NLG） | 相对 TP+SP 全存 | §5 |
| selective 额外 FLOPs 2.7% / 1.6% | 论文 Eq. 9 的 $s/6h$ | §5、App. A |
| selective 额外 FLOPs 0.9% / 0.55%（【补】严格按 $4Bs^2h$ 算） | $\frac{s/18h}{1+s/6h}$ | 本文 §2.3 |
| selective 每层时间 overhead 7%（bwd +1.3 ms / 11%）；+SP 4% | 22B 单层，A100，$t=8$ | Table 4 |
| selective 每层时间 overhead 2% | 530B、1T | §6.2、Fig. 8 |
| full recompute 每层 overhead 39%（理论 33%）；530B/1T 36%；一般 30–40% | 同上 | Table 4、§6.2、§1 |
| full recompute 每层存 $2sbh$（$2sbhL$ 总），可再 $/t$ 但每层多一次 all-gather | | Table 2、§5 |
| TP+SP+selective 每层 $34sbh/t$，总 $34sbhL/t$；相对 TP 基线约 5× 降低、<20%；full recompute 为基线的 10% | | Eq. 6、§6.1、Fig. 7 |
| 端到端吞吐 +29.0% / +31.8% / +29.7% / +32.1% | 22B/175B/530B/1T，full recompute → SP+selective | Table 5 |
| MFU 41.5% / 51.4% / 56.0% / 56.3% | 同上，无 DP | Table 5 |
| 530B 8-way DP：37.83→39.15 s，MFU 56.0→54.2% | 2240 A100 | §6.3 |
| microbatch-level recompute MFU +0.7%（175B）/ +0.4%（530B） | 在 SP+selective 之上 | App. C |
| 输出释放省 $sbhp$ = 2.73 GB | 530B 配置第一 stage | App. B |
| $\sqrt n$ 分段：内存 $O(n/k)+O(k)$，$k=\sqrt n$ 得 $2\sqrt n$；多一次前向 | 每层等代价 | Chen Eq. 1 |
| 递归：$g(n)=k\log_{k+1}n$，$k=1$ 得 $\log_2 n$ | 前向代价 $O(\log n)$ 倍 | Chen Eq. 2–3 |
| 1000 层 ResNet 48 GB → 7 GB；LSTM > 4× | MXNet，Titan X，batch 32 | Chen 摘要、§5.3 |
| 运行时 +30% | sublinear plan vs linear | Chen §5.4、Fig. 7 |
| DeepSpeed 异步 cpu_checkpointing：峰值 −14%，step 时间 +2% 内，阻塞式慢 1.4–1.9× | H200，Qwen3-8B SFT，32K | DeepSpeed docs |
| Megatron TP 种子：`seed+2718+tp_rank`；EP 种子 `seed+1024+100*ep_rank+etp_rank` | | `random.py` 第 522–537 行 |

## 5. 常见误解与澄清

1. **「重算让训练慢一倍」**。多的是一次前向，不是一次前向加反向。fwd : bwd ≈ 1 : 2，所以理论 +33%（Korthikanti §6.2 「expected 33%」），实测 30–40%（§1、Table 4；Chen §5.4 的 30%）。Chen 摘要的「double the forward pass computational cost」说的是前向部分翻倍，不是总时间。
2. **「selective 只是重算 softmax」**。Fig. 3 红框是四步：$QK^T$、softmax、softmax dropout、$PV$；多出来的 FLOPs 是两个 $2Bs^2h$ 的批量矩阵乘，softmax / dropout 的 FLOPs 忽略但时间不忽略（实测 7% > 理论个位数）。
3. **「2.7% 是重算注意力分数的 FLOPs 占比」**。这个数来自论文 Eq. 9 的 $s/6h$，对应每层多 $12Bs^2h$；若按正文「只多两个矩阵乘」严格数是 $4Bs^2h$、0.9%。两者不一致（第 8 节），引用时最好写「个位数百分比，实测 2–7% 时间」。
4. **「full recompute 之后激活显存≈0」**。每层每 micro-batch 还要 $2sbh$（Table 2），第一 stage 仍是 $L$ 层份（Eq. 5 的结构不变），反向重建时还要临时放下一整层的 $sbh(34+5as/h)$（Chen Eq. 1 的 $O(n/k)$ 项），另加层外的 embedding dropout / fp32 logits $4sbv/t$。
5. **「流水线把激活分成 $p$ 份」**。1F1B 下第一 stage 存 $p$ 个 micro-batch × $L/p$ 层 $=L$ 层，与 $p$ 无关（§4.2.3）；PP 只分参数和优化器状态。
6. **「34 是常数」**。它依赖 fp16、有 dropout（3 个 mask 共 $sbh(2)+as^2b$）、GeLU、MLP $4h$。无 dropout 少 2；SwiGLU 的中间维和门控张量、GQA 的 K/V 头数、MoE 的 top-$K$ 都改这个数；`llm-memory-ledger.mdx` 用的「每 token 保存量 $a$」才是通用写法，34 只是 GPT-3 式 dense 层的一个实例。
7. **「有 FlashAttention 还要 selective recompute」**。融合注意力 kernel 不物化 $as^2b$ 的 softmax 输出和 dropout 输出（反向在 kernel 内重算），$5as^2b$ 项本来就不在显存里；此时 `core_attn` 的 selective 只剩把 $Q,K,V$ 之外的少量输出（如 logsumexp）也不存。这条本笔记未读 FA 原文，标为待确认（第 8 节），但 Megatron 把 `core_attn` 留作默认应理解为历史默认，而非「必开」。
8. **「重算时 dropout 随机数会变，所以带 dropout 的层不能 checkpoint」**。三份实现都在前向快照 RNG 状态、重算前恢复（§2.6）；Megatron / DeepSpeed 还连 TP 组的命名状态一起快照。真正的坑是绕过 torch generator 的随机源（自定义 kernel、TE 的 RNG），需要用对应的 tracker（`use_te_rng_tracker`）。
9. **「`torch.utils.checkpoint` 默认就是老的 reentrant」**。当前代码 `use_reentrant=None` 仍回落到 True 但会 warn，文档明说推荐 False 且未来会报错；FSDP 的 `checkpoint_wrapper` 默认 `NO_REENTRANT`。reentrant 的硬限制：输入必须有 `requires_grad`、不能 `.grad()`、不能在区域内 backward、总是全量重算。
10. **「$\sqrt n$ 分段总是最优」**。它假设每层内存相同且只重算一次。层不等时 Chen 用 Alg. 3 按预算搜索；允许递归时可到 $\log n$；对 transformer，$A\gg B$ 使最优段长趋近 1 层（§2.1 补），这时旋钮已经不在「段长」而在「哪些层 / 哪些子模块」。
11. **「重算和 offload 可以随便叠」**。Megatron 的 config 直接禁止 `cpu_offloading` 与 `recompute_granularity` 同时设置（`transformer_config.py` 第 2068–2071 行）；FSDP 的 `OffloadWrapper` 与 `CheckpointWrapper` 可以叠，但那是 saved_tensors_hooks 层面的组合。
12. **「DeepSpeed 的 partition_activations 把所有激活切到各 TP 卡」**。它只切 checkpoint 边界上的输入（`partition_activations` 只处理 `args`），段内激活仍靠重算；等价于 Megatron `distribute_saved_activations`。

## 6. 与本专栏其他文章的接口

已有、只需引用：

- `llm-parallel-overview.mdx`：已给出每层前向 FLOPs $24bSd^2+4bS^2d$、每层激活 $sbd(34+5as/d)$、TP 后 $sbd(10+24/T+5as/(dT))$、SP 后 $sbd(34/T+5as/(dT))$，以及「10 那项不随 $T$ 缩小」的动机和 TP 组内 dropout 用同一随机状态的提法。本文不重推 TP/SP，只把 34 拆开、把 $5as/h$ 单独拎出来。
- `llm-pipeline-1f1b.mdx`：在途激活 $P-r$、interleaved 的 warmup 数 $2(P-1-r)+(V-1)P$。本文只需说明：重算不改变在途份数，只改变每份的大小（$sbh(34+5as/h)/t$ → $34sbh/t$ → $2sbh$），且重算的时间落在反向槽里，把 $t_b$ 拉长约一个 $t_f$，气泡占比 $(P-1)/m$ 不变但绝对时长变长；论文附录 C 的 microbatch-level recompute 直接利用 $\max(0,p-S)$ 的阶梯。
- `llm-memory-ledger.mdx`：激活公式 $a\times S\times\frac{1}{P}\times n_{在途}\times$ 字节数，三种策略（重算 / 量化 / offload）付什么货币的表。本文是「重算」那一行的展开：$a$ 里哪些项、哪些能便宜地重算。
- `llm-dp-zero.mdx`：静态三行的字节数，本文不碰。
- `kimi-k3-09-memory.mdx`：统一激活管理器把重算当作一种「存储策略」、按函数粒度可跨层重算；MoE 只存 dispatch 前的输入、反向重做 dispatch。这些是模型特有，本文只在「selective 的现代形态」处链接。
- `deepseek-v4-07-systems.mdx`：mHC 的重算块大小 $L_r^*\approx\sqrt{nL/(n+2)}$ 是 Chen $\sqrt n$ 权衡的一个实例（边界存 $n$ 条流、段内重建）；TorchFX 张量粒度标注找最小重算子图是 op 级 selective。本文讲通用推导时可指向这两处作为例子。

留给别的文章：offload（PCIe 带宽账、异步 side-stream；DeepSpeed 的数字只作对照）；激活量化（FP8 block-wise）；FlashAttention 内部的重算与 IO 复杂度；TransformerEngine 的 FP8 重算（amax 簿记）；CUDA graph 与 checkpoint 的互斥；PyTorch 的 op 级 `create_selective_checkpoint_contexts`。

## 7. 图的建议

1. **一层激活的堆叠条 + 四个开关**。横向堆 12 个色块，按 §2.2 表格的 $2,4,2,2,1\,|\,2,8,8,1\,|\,4$（单位 $sbh$）和一个单独的、宽度按 $5as/h$ 缩放的 $5as^2b$ 块（GPT-3 时是 80 vs 34）。四个开关分别把块变灰或缩窄：TP（24 那部分和 $5as^2b$ 缩到 $1/t$，10 不动）、SP（10 也缩到 $1/t$）、selective（$5as^2b$ 整块变灰，标「重算：$4Bs^2h$」）、full（只剩最左 $2sbh$）。要表达的机制：为什么 selective 的性价比高——灰掉的面积最大，对应的 FLOPs 最小。
2. **反向过程中的显存-时间锯齿**。横轴时间（前向 $n$ 层、反向 $n$ 层），纵轴显存。三条线：全存（前向线性涨到 $nA$，反向线性降）；uniform 分段 $k$ 段（前向只涨 $kB$，反向每进一段先跳起 $A\cdot n/k$ 再降，锯齿）；block 前 $N$ 层（前向前 $N$ 层平、后 $L_p-N$ 层斜涨）。锯齿的峰就是 Chen Eq. 1 的 $O(n/k)+O(k)$，拖 $k$ 能看到 $\sqrt n$ 处最低。可以叠一条时间轴上的红块表示重算段，长度对应「多一次前向」。
3. **non-reentrant 的 pack/unpack**。左：前向时 autograd 想保存的每个张量被 `pack_hook` 换成空的 `_Holder`（画成带编号的空盒子），真张量立即释放，只有输入被真正保存。右：反向第一次 `unpack` 触发一次重算，重算时的 `pack_hook` 按编号把张量填进盒子，填满即 `_StopRecomputationError` 早停；同时画一条「RNG 状态」的箭头：前向快照 → 重算前恢复 → 重算后放回。要表达的机制：为什么不需要 reentrant 引擎、为什么能早停、dropout 为什么一致。若篇幅只允许两张，这张可以换成「1F1B 在途份数 × 每份大小」的阶梯图，展示重算改的是柱高不是柱数。

## 8. 待确认 / 没查到的点

1. **Korthikanti 附录 A Eq. 8 的系数**：正文说 selective 只多 $2Bs^2h+2Bs^2h$，但 Eq. 8 比 Eq. 7 多 $12BLs^2h$（$s/3h-s/6h=s/6h$，乘 $72BLsh^2$），是 3 倍；正文的 2.7% / 1.6% 用的是 Eq. 9。可能是把「重算段的 fwd+bwd 都算作 hardware FLOPs」，也可能是笔误。写文章时建议用「理论 1–3%、实测 2–7%」并注明。
2. **FlashAttention / TE fused attention 下 `core_attn` selective 还省什么**：融合 kernel 不物化 $as^2b$ 的张量（FA 论文 arXiv 2205.14135，未读），Megatron `_run_core_attention` 在 TE 后端下的保存张量集合未查。需要读 TE 的 `DotProductAttention` 或 FA 的 backward 签名确认它存 `O`、`logsumexp` 还是别的。
3. **`te_checkpoint` 的实现**（TransformerEngine `transformer_engine/pytorch/distributed.py`）未读；只知道 Megatron 在 FP8/FP4 时用它并传入 `get_cuda_rng_tracker` 和 tp group。FP8 下重算涉及 amax 历史的一致性（`CheckpointWithoutOutput` 注释提到「FP8 amax bookkeeping」），机制未查。
4. **无 dropout、SwiGLU、GQA、MoE 下的「34」**：没有一手推导；本文只给了改哪些项。可以自己按 §2.2 表格重推，但要标「补」。
5. **Megatron `block` 方法为什么从前几层开始**（而不是从后几层）：代码是 `layer_idx < recompute_num_layers`，没有注释说明；一个可能的理由是段内峰值与位置无关，选前几层只是约定。
6. **Chen 摘要「$O(n\log n)$ extra cost」与 §4.4「$O(\log_2 n)$ cost forward pass cost」**：前者是总前向 FLOPs 量级、后者是相对倍数，两者一致，但原文没给推导；本文按「每层被重算 $\log n$ 次」理解。
7. **DeepSpeed `cpu_checkpointing` 的异步 side-stream 实现**（`offload_activations.py`）未读，只引用了文档数字。
8. **PyTorch reentrant 版将来是否真的移除**：文档只说「In a future release, we will raise an exception if `use_reentrant` is not passed」，未说移除 `True` 分支。
9. **Korthikanti Table 4 的 39% 与 Fig. 8 的 36%** 分别对应 22B 与 530B/1T，175B 的数字只在 Fig. 8 图里，文本未给出。
