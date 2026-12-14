# 推理服务的计算侧：continuous batching、PagedAttention、投机解码、PD 分离

> 一手资料精读笔记，供后续写作用，不是博客正文。所有结论标出处：论文用「简称 §节 / Alg. / Thm. / Eq. / Table / Fig.」，代码用「仓库 路径 函数名（commit）」。自己补的推导标「补」。
> 本地缓存：论文文本在 scratchpad `pdf/*.txt`（orca / vllm / sarathi / sarathi-serve / leviathan / distserve / splitwise / mooncake / chen / medusa / eagle / eagle3）与 `papers/fa3.txt`；GPU 规格在 `a100.txt`（NVIDIA A100 数据手册 Jun21）；代码在 scratchpad `vllm/`（commit `7985444339e2ad7e249b88a50081e16e34637dfd`，2026-09-05）。
> 姊妹笔记（不重复，交叉引用）：`refs/partial-speculative-decoding.md`（Chen 2302.01318 / Medusa / EAGLE / EAGLE-3 逐页摘录）、`refs/partial-pd-disaggregation.md`（Splitwise / DistServe / Mooncake 逐页摘录）、`refs/flash-attention.md`、`refs/activation-recompute.md`。

---

## 0. 一句话：这篇要解决什么问题

推理的 decode 一步只为每条序列算一个 token，却要把整份权重从 HBM 读一遍，所以**线性层的算术强度恰好等于「这一步喂进模型的 token 总数」**（补，§2.1），而这个数在 B=1 时是 1，在 H100 的 roofline 拐点是 295。四种主流技术做的是同一件事的四个方向：**continuous batching** 把这个数从 1 推到显存允许的上限（Orca 的 iteration-level scheduling 拆掉请求级批处理的队头阻塞，selective batching 让形状不齐的请求还能拼一个批，OSDI'22 §3）；**PagedAttention** 把「显存允许的上限」本身抬高，因为原来 60–80% 的 KV cache 是被预留和碎片浪费掉的（vLLM Fig. 2，有效率 20.4%→96.3%）；**chunked prefill** 把 prefill 的 token 切碎塞进 decode 批的空算力里，同时不让长 prefill 打断 decode（Sarathi / Sarathi-Serve）；**投机解码**把「一步喂进去的 token 数」从 B 变成 B·(γ+1)，用免费算力换串行步数，且保证输出分布不变（Leviathan Thm 3.5 / App. A.1）。**PD 分离**是承认这个 token 数在 prefill 和 decode 上差三个数量级，干脆把两阶段放到两批机器上，各自选并行度、各自守自己的 SLO（DistServe §3、Splitwise、Mooncake）。四者之间有真实的冲突（chunked prefill 与 PD 分离对同一件事的论证互相打架，§2.4），这篇要把两边的账都摊开。

---

## 1. 一手资料清单

| 资料 | URL / 版本 | 读了哪些部分 |
|---|---|---|
| Yu et al. 2022, *Orca: A Distributed Serving System for Transformer-Based Generative Models* | OSDI'22（`pdf/orca.txt`，2178 行） | §2.2 batching 动机；§3 C1（早退/晚到）、S1（iteration-level scheduling，Fig. 4）、C2（三种不能 batch 的情形）、S2（selective batching，Fig. 5）；§4.1 分布式；§4.2 Algorithm 1 + max_tokens 预留；§6 setup（Table 1、A100-40GB）、§6.1 Fig. 9 微基准、§6.2 Fig. 10/11 端到端与 36.9× 的具体条件 |
| Kwon et al. 2023, *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM) | arXiv 2309.06180v1（`pdf/vllm.txt`，2215 行） | §1 Fig. 2 三类浪费的百分比；§3 每 token 800 KB 的算式、§3.1 Fig. 3 三类浪费的定义；§4.1 Eq. (4) 分块 attention；§4.2 block table；§4.3 Fig. 6 解码流程与「每请求最多浪费一块」；§4.4 Fig. 8 CoW / Fig. 9 beam search / 共享前缀；§4.5 抢占：all-or-nothing、swap vs recompute；§4.6 分布式（单一 KV manager 广播 block table）；§5 实现规模；§6 Table 1 配置、§6.2–6.5 结果；§7.1 kernel 开销、§7.2 block size、§7.3 swap vs recompute |
| Agrawal et al. 2023, *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills* | arXiv 2308.16369（`pdf/sarathi.txt`，2173 行） | §3.1 Fig. 3/4 prefill 与 decode 的 per-token 成本与算术强度；§3.2 流水线气泡；§4.2 chunked-prefills（注意力掩码、两种开销、O(N²) 的原始表述）；§4.3 decode-maximal batching + 最大 batch 公式 + Table 2；§5.1–5.4 结果、与 Orca best/worst case 的对比、Fig. 13 chunk size 消融 |
| Agrawal et al. 2024, *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* | OSDI'24（`pdf/sarathi-serve.txt`，2095 行） | §2 TBT/TTFT 定义；§3.1 Fig. 4/5/6 算术强度与线性层执行时间 + 脚注 2（A100 上 ~200 理论 / ~500-600 实际）；§3.2 Fig. 7 generation stall 的四种调度；§4.1 chunked-prefills；§4.2 Algorithm 3 stall-free batching；§4.3 token budget 的四个约束（TBT SLO、重复读 KV、tile quantization、PP 气泡）；§5.1–5.4 capacity 结果、Fig. 14 chunk 开销、Table 4 两种技术的分解；§6 Related Work 里对 disaggregation 的正面评价 |
| Leviathan, Kalman, Matias 2023, *Fast Inference from Transformers via Speculative Decoding* | arXiv 2211.17192（`pdf/leviathan.txt`，1432 行） | §2 modified rejection sampling；Alg. 1；§3.1 Def. 3.1 + Eq. (1)；§3.2 Def. 3.2 / Lemma 3.3 / Cor. 3.4 / Thm. 3.5 / Cor. 3.6；§3.3 Def. 3.7 + Thm. 3.8 + Cor. 3.9；§3.4 Def. 3.10 + Thm. 3.11 + 访存下降的那句；§3.5 Fig. 3 最优 γ + Table 1；§3.6 negligible-cost 模型；§4 Table 2/3 实测 α 与加速；App. A.1 正确性证明、A.2 与经典拒绝采样的对比、A.3 Table 4 理论 vs 实测 |
| Zhong et al. 2024, *DistServe* | arXiv 2401.09670v3（`pdf/distserve.txt`） | §1 Fig. 1 goodput 例子；§2.3 对 chunked prefill 的三条批评（含 O(N²)）；§3.1 Eq. (1)(2)(3) M/D/1 + Fig. 4；§3.2 decode 侧；§3.3 KV 传输 1.13 GB / 512 token；§4 Algorithm 1/2；§6 Table 1 SLO、Table 3 并行选择、延迟拆解 |
| Patel et al. 2024, *Splitwise* | arXiv 2311.18677v2（`pdf/splitwise.txt`） | Table I 硬件；§III 特征化；§IV KV 传输（串行 vs 逐层、512 token 阈值、8/5 ms 固定成本）；§V 三池设计；§VI 结果 |
| Qin et al. 2024, *Mooncake* | arXiv 2407.00079v4（`pdf/mooncake.txt`） | §5 「为什么有 chunked prefill 还要分离」的三条理由 + Chunked Pipeline Parallelism + 逐层 prefill；§6–7 调度 |
| Cai et al. 2024, *Medusa* | arXiv 2401.10774v3（`pdf/medusa.txt`） | §2.1 头结构与 tree attention；§2.3.1 typical acceptance；§2.3.3 树优化；§3.3.1 Fig. 4 消融；App. G.1–G.3 roofline（A100-80GB-PCIe 1935 GB/s、312 TFLOP/s）、Fig. 18/20/22、batch > 32 的**模拟**结论 |
| Li et al. 2024/2025, *EAGLE* / *EAGLE-3* | arXiv 2401.15077v3 / 2503.01840v3（`pdf/eagle.txt`, `pdf/eagle3.txt`） | 只取本文需要的部分：EAGLE Table 7 batch 1→4 的退化；EAGLE-3 §5 SGLang H100 上 batch 2–64 的吞吐曲线。逐页摘录见 `refs/partial-speculative-decoding.md` |
| Chen et al. 2023, *Accelerating LLM Decoding with Speculative Sampling* | arXiv 2302.01318v1（`pdf/chen.txt`） | Alg. 2、Thm. 1 证明、Conditional Scoring 的三条论证。逐页摘录见 `refs/partial-speculative-decoding.md` |
| Shah et al. 2024, *FlashAttention-3* | arXiv 2407.08608（`papers/fa3.txt`） | 只取硬件常数：§2.2 Table 1「80 GiB @ 3.35 TB/s」，§3.1 脚注「H100 SXM5 有 989 TFLOPS 的 FP16 matmul」。IO 复杂度部分见 `refs/flash-attention.md` |
| NVIDIA A100 数据手册 | `a100.txt`（Jun21 版） | 规格表：BF16/FP16 Tensor Core 312 TFLOPS（稠密）；HBM 带宽 40GB PCIe 1555 / 80GB PCIe 1935 / 40GB SXM 1555 / 80GB SXM 2039 GB/s |
| 代码：vllm-project/vllm | 本地 checkout，commit `7985444339e2ad7e249b88a50081e16e34637dfd`（2026-09-05） | `vllm/v1/core/sched/scheduler.py`（`schedule`、`_preempt_request`）；`vllm/v1/core/kv_cache_manager.py`（`allocate_slots`、`get_computed_blocks`）；`vllm/v1/core/single_type_kv_cache_manager.py`（`get_num_blocks_to_allocate`、`allocate_new_blocks`、`_apply_cow`）；`vllm/v1/core/block_pool.py`（`get_new_blocks`、`_maybe_evict_cached_block`）；`vllm/config/scheduler.py`、`vllm/config/cache.py`、`vllm/engine/arg_utils.py`（默认值） |

**读法说明**：PDF 全部预转成 `.txt`（`pdf2txt.py`，pymupdf，带 `=== PAGE n ===` 标记），用 grep 定位再 sed 读区间。表格在文本流里会打散成一列数字，凡是引用表格数字的地方都回原文对齐了标签顺序（例如 vLLM Fig. 2 的 12 个数字对应 4 组×(3~4) 段，见 §4）。

---

## 2. 核心机制与推导

### 2.1 一条 roofline 把四件事串起来：一步的算术强度就是「这一步的 token 数」

这一节是全文的骨架，后面四节都是它的推论。

**记号。** 模型 dense 权重共 $\Psi$ 个参数，权重每元素 $b_w$ 字节（BF16 = 2，FP8 = 1）；一层隐藏维 $d$、$L$ 层；KV 每 token 每层的值数记 $2 d_{kv}$（MHA 下 $d_{kv}=d$；GQA 下 $d_{kv} = d\cdot n_{kv}/n_q$；$g \equiv n_q/n_{kv}$ 是 GQA 的组大小），KV 每元素 $b_{kv}$ 字节。一步调度里送进模型的 token 总数记 $T$。

**线性层。** 每个权重被每个 token 用一次乘一次加：

$$\text{FLOPs} = 2\Psi T,\qquad \text{权重字节} = \Psi b_w \ \ (\text{与 } T \text{ 无关}).$$

于是（补）

$$\boxed{\ \mathrm{AI}_{\text{linear}} = \frac{2\Psi T}{\Psi b_w} = \frac{2T}{b_w} \xrightarrow{\ \text{BF16}\ } T\ }$$

**BF16 下线性层的算术强度在数值上恰好等于这一步的 token 数。** 这个式子里没有 $\Psi$、没有 $d$、没有序列长度——模型多大都一样。它是 Sarathi-Serve Fig. 5「算术强度随 batch 中 token 数变化」那张图的解析形式（论文只画了曲线没给式子）。

**拐点。** roofline 的 ridge point 是 $I^\* = \text{峰值 FLOPS} / \text{HBM 带宽}$：

| 卡 | 峰值（稠密 BF16/FP16 Tensor Core） | HBM 带宽 | $I^\*$ | 出处 |
|---|---|---|---|---|
| H100 SXM5 | 989 TFLOPS | 3.35 TB/s | **295** | FA3 §3.1 脚注 + §2.2 Table 1 |
| A100 80GB SXM | 312 TFLOPS | 2039 GB/s | **153** | a100 数据手册 |
| A100 80GB PCIe | 312 TFLOPS | 1935 GB/s | **161** | 同上（Medusa App. G 用的这块） |
| A100 40GB (PCIe/SXM) | 312 TFLOPS | 1555 GB/s | **201** | 同上 |

BF16 下「compute-bound」的条件就是 $T \ge I^\*$。这和两处实测吻合：Sarathi-Serve 脚注 2 说「理论上 A100 在 ~200 个 token 处转 compute-bound，实测因固定开销要到 ~500–600（高 TP 度下）」——200 正是 A100-40GB 的 $I^\*$；DistServe §3.1 说「A100-80GB 上 AI > 156 即 compute-bound」，是 312/2.0 的口径。FP8 权重把阈值在 $T$ 上翻倍（$\mathrm{AI}=2T$，要 $T\ge I^\*/2$ 才够）。

**decode 与 prefill 是同一条曲线上的两个点。**
- decode：每条序列一个 token，$T = B$。要 compute-bound 需要 **$B \approx 300$（H100）或 $B \approx 200$（A100-40GB）**。
- prefill：$T$ = 这一步喂进去的 prompt token 数。单条 512-token 请求就够了（DistServe §3.1：「13B 模型单条 512 token 就能让 A100 compute-bound」；Sarathi §3.1 Fig. 4a：LLaMA-13B 在 A6000 上 $B\times L \ge 512$ 时 prefill 吞吐饱和在 ~180 tokens/ms；hidden 12288 的 GPT-3 在 A100 上 chunk 256 就到顶）。

**这就是为什么 vLLM V1 的调度器根本不区分 prefill 和 decode**——它只有一个 token 预算（§3.1 的代码注释原文：「There's no "decoding phase" nor "prefill phase" in the scheduler」）。

**注意力是另一条曲线，而且 batch 推不动它。** decode 时对一条序列、一层、上下文长 $S$：

$$\text{FLOPs} = \underbrace{2 S d_h n_q}_{QK^\top} + \underbrace{2 S d_h n_q}_{PV} = 4 S d_h n_q,\qquad \text{字节} = 2 S d_h n_{kv} b_{kv}.$$

$$\mathrm{AI}_{\text{attn,decode}} = \frac{4 S d_h n_q}{2 S d_h n_{kv} b_{kv}} = \frac{2 n_q}{n_{kv} b_{kv}} \xrightarrow{\ \text{BF16}\ } \frac{n_q}{n_{kv}} = g. \tag{补}$$

$S$ 抵消了，$B$ 根本没出现——**每条序列有自己的 KV，batch 只是把这个算式重复 $B$ 遍，算术强度一动不动**。MHA（$g=1$）的 AI 是 1，离 H100 的 295 差两个半数量级；GQA-8 是 8，还差 37 倍。

三个后果，都能在一手资料里找到对应：
1. Orca 不 batch 注意力**不吃亏**。论文自己的说法（§6.1）：「the absence of model parameters in Attention makes this decision has little impact on efficiency as there is no benefit of reusing model parameters across multiple requests」。
2. Sarathi §3.1 Fig. 3 的观察「The attention cost does not benefit from batch size as it is memory-bound」是同一件事。
3. 长上下文 + 大 batch 下，decode 的瓶颈会从「读权重」搬到「读 KV」。这时 continuous batching 的边际收益消失，要换 GQA/MLA（把 $g$ 做大）或者做 KV 压缩——这是另一篇的题目。

**推论 A：continuous batching 的收益上限。** 只算线性层，一步的时间

$$t(T) \approx \max\!\Big(\underbrace{\tfrac{\Psi b_w}{\mathrm{BW}}}_{\text{读权重}},\ \underbrace{\tfrac{2\Psi T}{\mathrm{FLOPS}}}_{\text{算}}\Big),\qquad \text{decode 吞吐} = \frac{B}{t(B)} = \begin{cases}\dfrac{B\,\mathrm{BW}}{\Psi b_w}, & B < I^\*\\[2mm] \dfrac{\mathrm{FLOPS}}{2\Psi}, & B \ge I^\*\end{cases}$$

所以**相对 $B=1$，加大 batch 的吞吐加速上限恰好是 $I^\*$**（$= \mathrm{FLOPS}/\mathrm{BW}$，H100 上 295 倍）。这条上界解释了 Orca 论文里 36.9× 那个数为什么能这么大（§4）。

**推论 B：真正的墙不是拐点，是显存。** 拿 vLLM Table 1 的实配置算：OPT-13B 单张 A100-40GB，权重 26 GB，留给 KV cache 12 GB，一个 token 的 KV 是 $2\times5120\times40\times2 = 800$ KB（vLLM §3 的算式），所以 15.7K 个 slot。ShareGPT 上平均输入 161.3 + 输出 338.0 ≈ 500 token/请求（vLLM Fig. 11a），于是

$$B_{\max} \approx \frac{15{,}700}{500} \approx 31 \quad \ll \quad I^\*(\text{A100-40GB}) = 201. \tag{补}$$

**差 6.5 倍。** Sarathi §3.1 是同一件事的另一组数：「LLaMA-13B 在 A6000 上 1K 序列最多塞 18 条」，而单层 profiling 显示 decode 要 batch 256 才饱和。

于是三条推论串成本文的主线：
1. continuous batching 的价值来自「把 $B$ 从 1 推到**显存**允许的最大值」，而不是推到 roofline 拐点；
2. 显存管理（PagedAttention）因此不是「省显存的小技巧」而是**吞吐杠杆**：它把 $B_{\max}$ 抬高；
3. 即使 $B$ 打满，decode 仍在 memory-bound 区，剩下 6 倍的算力是**免费**的——chunked prefill 的 piggyback 和投机解码就是来吃这块免费算力的；PD 分离则是索性承认 prefill（$T\sim10^3$）和 decode（$T\sim10^1$）不该待在同一台机器上。

---

### 2.2 Orca：两个贡献，各解决一个具体的阻塞

Orca（OSDI'22）之前，serving 系统（Triton + FasterTransformer）和引擎的交互粒度是**请求批**：调度器凑一批交给引擎，引擎跑到整批都结束才还回来（§2.2 Fig. 2）。

#### 2.2.1 C1 / S1：iteration-level scheduling 拆掉队头阻塞

**问题（§3 C1，Fig. 3）。** 同一批里各请求需要的迭代数不同：
- **早退**：$x_2$ 三步就出 `<EOS>`，但引擎还要陪着 $x_1$ 跑第 4 步，$x_2$ 的那一列是纯浪费的计算（Fig. 3 里用 `-` 标出）；而且它**不能提前返回给客户端**，因为引擎只在整批做完时才回。
- **晚到**：批跑到一半来了新请求，它得等整批做完。
- 论文特意点明：训练里没这个问题，teacher forcing 让整批一次算完（§3 C1 末）。

**做法（§3 S1，Fig. 4）。** 调度粒度从请求降到**迭代**：调度器每轮 (1) 从 request pool 选一组请求，(2) 让引擎跑**一次**迭代，(3) 收结果、把新 token 追加回 pool。于是完成的请求立刻返回、新到的请求最多等一次迭代。

**调度算法（§4.2 Algorithm 1）** 用的是 iteration-level FCFS：对任意一对请求 $(x_i,x_j)$，若 $x_i$ 先到，则 $x_i$ 跑过的迭代数 $\ge x_j$ 的。两个约束：
- `max_bs`：批大小的收益递减，运营者调这个旋钮平衡吞吐与延迟；
- `n_slots`：**首次调度一个请求时按它的 `max_tokens` 一次性预留 KV 槽**（Algorithm 1 行 23–26），否则会死锁（跑到一半没地方放新 token）。

```
17 def Select(pool, n_rsrv):
18   batch <- {}
19   pool <- {req in pool | req.state != RUNNING}
20   SortByArrivalTime(pool)
21   foreach req in pool:
22     if batch.size() = max_bs: break
23     if req.state = INITIATION:
24       new_n_rsrv <- n_rsrv + req.max_tokens
25       if new_n_rsrv > n_slots: break
26       n_rsrv <- new_n_rsrv
27     batch <- batch ∪ {req}
28   return batch, n_rsrv
```

**这行 24 就是 PagedAttention 要打的靶子**：Orca 按 `max_tokens` 预留，vLLM 论文因此把 Orca 拆成三个 baseline（Max / Pow2 / Oracle，§6.1）来量化这个预留有多贵。**Orca 解决的是计算的浪费，不是显存的浪费。**

#### 2.2.2 C2 / S2：selective batching —— 为什么注意力不能简单 batch，线性层可以

**问题（§3 C2）。** 一旦调度器可以任选一组请求，就有三种情形无法直接凑成一个 `[B, L, H]` 张量：
1. 两个都在 initiation（prefill）阶段但输入 token 数不同（Fig. 4 里 $x_3$ 有 2 个、$x_4$ 有 3 个）→ 长度维不齐；
2. 两个都在 increment（decode）阶段但 token 位置不同（$x_1$ 在第 4 位、$x_2$ 在第 2 位）→ **Attention 的 K/V 张量形状不同**；
3. 一个 prefill 一个 decode（$x_1$ 和 $x_3$）→ 一个吃 $L$ 个 token 一个吃 1 个。

论文的原话是：批处理要求「每个请求的执行由相同的算子组成、消费形状相同的输入张量」。所以传统做法只能在**同阶段同长度**时才 batch，「这个限制随 batch size 增大而指数地降低命中概率」。

**做法（§3 S2，Fig. 5）。** 把「批」这个概念只用在需要它的算子上：

- **非注意力算子**（Linear、LayerNorm、Add、GeLU）**不需要「请求」这个概念**——它们逐 token 独立作用。所以把所有请求的 token 拉平成一个二维张量 $[\sum L, H]$，没有 batch 维。Fig. 5 的例子：4 个请求共 7 个 token → 一个 $[7,H]$ 的张量走完 QKV Linear。
- **注意力算子需要请求的概念**（只能在同一请求的 token 之间算注意力）。所以在 attention 前插一个 **Split**，对每个请求单独算注意力（$x_1:[3,3H]$、$x_2:[1,3H]$、$x_3:[2,3H]$、$x_4:[3,3H]$），算完用 **Merge** 拼回 $[7,H]$。
- decode 阶段请求的历史 K/V 由 **Attention K/V manager** 按请求单独保管，直到调度器明确说这个请求结束。

**代价是什么。** 表面看拆开算注意力会掉性能，但两条论证说明代价很小：
- **论文的论证（§6.1）**：注意力里没有模型参数，所以「跨请求复用参数」这个 batching 的主要好处在注意力上本来就不存在。Fig. 9a（13B 单卡）实测 Orca 引擎和 FasterTransformer 打平或略差。
- **§2.1 的论证（补）**：$\mathrm{AI}_{\text{attn,decode}} = g$ 与 $B$ 无关。batch 起来也不会让注意力离开 memory-bound 区，所以拆开算不损失任何本来能拿到的复用。

**这一节的现代版本。** selective batching 在今天的引擎里演化成了「varlen / ragged 布局」：所有 token 拉平成一维、配一个 `cu_seqlens` 前缀和数组，注意力 kernel（FlashAttention 的 varlen 接口、PagedAttention kernel）自己按请求边界处理。**Split/Merge 被吸收进了 kernel**，不再是图上的两个显式算子，但分工是一模一样的：线性层看不到请求，注意力必须看到。

---

### 2.3 PagedAttention：把「预留」变成「按需分页」

#### 2.3.1 三类浪费各自是什么、各占多少

**背景（§3）。** 单卡显存里，13B 模型在 A100-40GB 上：权重占 65%（26 GB），KV cache 占「接近 30%」，其余是激活（§1 Fig. 1）。所以**服务吞吐是显存受限的**（§3 开头原话：the serving system's throughput is memory-bound）。一个 token 的 KV 有多大：OPT-13B 是 $2\times 5120 \times 40 \times 2 = 800$ KB（K 和 V × 隐藏维 × 层数 × FP16 字节）；OPT 最长 2048，所以**一条请求最坏要 1.6 GB**。

**三类浪费（§3.1 Fig. 3）。** 老系统（Orca、FasterTransformer）为了让 KV 连续，按 `max_seq_len` 一次性预分配一块：

| 类别 | 定义 | 什么时候知道它是浪费 | 会不会被用到 |
|---|---|---|---|
| **reserved（预留）** | 这条请求将来会用到、但现在还空着的槽 | 一开始就知道 | 会用到，但**在整个请求生命周期里占着位置**，别的请求进不来 |
| **internal fragmentation（内部碎片）** | 按 max 长度分配、实际生成得短，多出来的那截 | 请求结束采样后才知道 | 永远不会 |
| **external fragmentation（外部碎片）** | 每个请求预分配的块大小不同，buddy allocator 之类留下的空隙 | 服务开始前就知道 | 永远不会 |

Fig. 3 的具体例子：请求 A（max 2048）prompt 7 个 token，2 个槽是 reserved、**2038 个槽是 internal fragmentation**；请求 B（max 512）prompt 3 个，1 个 reserved、507 个 internal。

**量化（Fig. 2，§6.2 实验的平均值，OPT-13B/ShareGPT+Alpaca）**：

| 系统 | token states（有效） | reservation | internal frag. | external frag. & others |
|---|---|---|---|---|
| Orca (Max)：总按 max_seq_len 预留 | **20.4%** | 13.3% | 57.3% | 8.9% |
| Orca (Pow2)：按实际输出长度上取 2 的幂（如 25→32） | **26.8%** | 17.9% | 13.6% | 41.6% |
| Orca (Oracle)：预知输出长度 | **38.2%** | 25.2% | 0 | 36.6% |
| vLLM | **96.3%** | — | ≤1 块/请求 | 0 |

三行 Orca 的定义在 vLLM §6.1；注意 **Oracle 版本即使完全预知长度，有效率也只有 38.2%**——因为 reservation（25.2%）和外部碎片（36.6%）不是「不知道长度」造成的。这是这张表最重要的一条：**知道长度并不能解决预留问题**，只有按需分配能。

#### 2.3.2 block table：分页的三个组件

**PagedAttention 的算子形式（§4.1 Eq. (4)）**：把 KV 切成每块 $B$ 个 token 的块，$K_j = (k_{(j-1)B+1},\dots,k_{jB})$，注意力按块算再拼：

$$A_{ij} = \frac{\exp(q_i^\top K_j / \sqrt d)}{\sum_{t=1}^{\lceil i/B\rceil}\exp(q_i^\top K_t/\sqrt d)\mathbf 1},\qquad o_i = \sum_{j=1}^{\lceil i/B\rceil} V_j A_{ij}^\top.$$

（形式上就是分块 softmax，和 FlashAttention 是同一族恒等式，见 `refs/flash-attention.md` §2.2；区别是 FlashAttention 分块是为了不物化 $S,P$，PagedAttention 分块是为了物理块可以不连续。）

**三个组件（§4.2，Fig. 6）**：
1. **逻辑 KV 块**：一个请求的 KV 表示成一串逻辑块，从左往右填，最后一块的空位留给后续生成；
2. **物理 KV 块**：block engine 在 GPU DRAM（以及 CPU RAM，用于 swap）上分一大片连续内存，切成等大的物理块；
3. **block table**：每个请求一张，每个表项记 (物理块号, 已填数)。Fig. 6 的例子：prompt 7 个 token，逻辑块 0/1 映射到物理块 7/1，块 1 的 #filled 从 3 变 4 再溢出到新分配的物理块 3。

**「每请求最多浪费一块」**（§4.3 原话：vLLM limits all the memory wastes for a request within one block）：因为块从左往右填满才分下一块，任何时刻只有最后一块可能不满。这就是 96.3% 的来源。

**外部碎片被消灭是因为所有块等大**（§1）；内部碎片被压到 $\le$ 一块是因为块小且按需分配；预留被消灭是因为不再按 max 长度预留。三类浪费各由分页的一个性质解决。

#### 2.3.3 copy-on-write 用在哪

**引用计数 + CoW（§4.4，Fig. 8）。** 多个逻辑块可以映射到同一个物理块，物理块带一个 ref count。

- **parallel sampling**：一个 prompt 采多个样本，prompt 那段的物理块被所有样本共享（ref count = 采样数）。生成阶段各样本 token 不同，**当某个样本要写它的最后一个逻辑块、而对应物理块 ref count > 1 时**：分配一个新物理块、拷贝旧块内容、旧块 ref count 减 1。等最后一个样本来写时 ref count 已经是 1，直接原地写。**CoW 只作用在共享的最后一块上**，前面填满的块永远共享。
- **beam search（Fig. 9）**：共享的不只是 prompt，还有各候选之间的公共前缀，而且共享模式随解码动态变化（像 OS 里 fork 出来的进程树）。候选被淘汰时它的逻辑块释放、物理块 ref count 减，减到 0 才真的回收。老系统在这里要频繁地把一个候选的 KV 拷贝给另一个候选；vLLM 里**只有当新生成的 token 落在一个旧的共享块内时才拷贝，而且只拷贝一块**。
- **shared prefix（Fig. 10）**：服务方预先把 system prompt 的 KV 存成一组物理块，新请求的逻辑块直接映射过去（最后一块标 CoW），prompt 阶段只需要算用户自己那段。

**共享省了多少（§6.3 Fig. 15，OPT-13B / Alpaca）**：parallel sampling 6.09% / 8.53% / 9.79%（2/4/6 个样本），beam search 37.56% / 53.13% / 55.16%（宽度 2/4/6）。同实验换 ShareGPT：parallel 16.2–30.5%，beam 44.3–66.3%。**parallel sampling 省得少是因为只有 prompt 能共享，而 Alpaca 的 prompt 短（均值 19.3 token）。**

#### 2.3.4 抢占：all-or-nothing，swap 还是 recompute

**两个经典问题（§4.5）**：驱逐谁、怎么恢复。

- **驱逐谁**：因为一条序列的所有块**总是一起被访问**，所以用 **all-or-nothing**：要么全驱逐要么都不驱逐。同一请求里的多条序列（beam 的各候选）因为可能共享块，被 **gang-scheduled** 成一个 sequence group，一起抢占一起恢复。策略是 FCFS：最早到的最先服务，最晚到的最先被抢占。抢占发生后**停止接收新请求**，直到所有被抢占的序列都完成。
- **恢复方式一：swapping**。把被驱逐的块拷到 CPU 内存（vLLM 有一个 CPU block allocator）。有一个漂亮的界：**换出到 CPU 的块数永远不超过 GPU 上物理块总数**，所以 CPU 侧的 swap 空间是有界的。
- **恢复方式二：recomputation**。重新算。关键观察：**重算比原来快得多**——decode 阶段生成的 token 可以和原 prompt 拼成一个新 prompt，**所有位置的 KV 在一次 prefill 迭代里就能算出来**（原来是一个一个 decode 出来的）。

**怎么选（§7.3 Fig. 19，OPT-13B/ShareGPT）**：

- swap 的开销随块变小而**急剧上升**：小块导致大量小的 CPU-GPU 传输，吃不满 PCIe 带宽。
- recompute 的开销**与块大小无关**（它根本不碰 KV 块）。
- 结论原文：块小时 recompute 更好，块大时 swap 更好，但 **recompute 的开销从来不超过 swap 延迟的 20%**；块大小 16–64 这个中间区间两者端到端表现相当。

**实践里的走向：vLLM V1 直接删掉了 swap。** 本地 checkout 里 `grep -rn "swap_in\|swap_out" vllm/v1/` **零命中**；`Scheduler._preempt_request` 只做「free blocks + `num_computed_tokens = 0` + 塞回 waiting 队列」（§3.3 的摘录）。原因是开了自动前缀缓存之后，被抢占请求的块很可能还在前缀缓存里没被驱逐，「重算」实际上会命中缓存变成部分重算——swap 的那点优势就没了。

#### 2.3.5 block 大小与注意力 kernel

**两个方向的压力（§4.3 + §7.2）**：
- 块**大**：PagedAttention kernel 一次能并行处理更多位置，硬件利用率高、延迟低；但内部碎片变大、共享（CoW）的概率变小。
- 块**小**：碎片少、共享粒度细；但 kernel 并行度不足，swap 时传输碎。

**实测（§7.2 Fig. 18b）**：ShareGPT 上块 16–128 都是最好；Alpaca 上 16 和 32 好，更大明显变差——因为 **Alpaca 的序列比块还短**（均值输入 19.3 + 输出 58.5）。vLLM 默认 **16**，代码里是 `CacheConfig.DEFAULT_BLOCK_SIZE = 16`（§3.8）。

**kernel 的固定代价（§7.1 Fig. 18a）**：分页带来的 block table 访问、额外分支、变长处理，让**注意力 kernel 延迟比 FasterTransformer 高 20–26%**。论文的辩护是「只影响 attention 算子，不影响 Linear」——用 §2.1 的话说：注意力本来就只占 decode 时间的一小部分（Sarathi-Serve §3.1 Fig. 4：即使长序列下 linear 仍占 80% 以上），所以 20–26% 摊到端到端就很小，而换来的 $B_{\max}$ 提升是成倍的。

**一个后续演化**：哈希粒度和物理块粒度可以解耦。本地 vLLM 有 `CacheConfig.prefix_match_unit`（「前缀缓存 key 每 `prefix_match_unit` 个 token 算一次，可以比物理块细，只要每个 KV cache group 的 `block_size` 能被它整除」）。这正是 [推理服务的缓存与调度](/2026/09/05/llm-serving-cache/) 里说的「把哈希粒度和物理块粒度解耦」，也是 Kimi K3 混合架构必须做的事（`kimi-k3-07-systems.mdx`）。本文不展开。

---

### 2.4 chunked prefill：动机、chunk 怎么选，以及和 PD 分离的争论

#### 2.4.1 动机：generation stall

**decode 有多闲（Sarathi §3.1 Fig. 3，LLaMA-13B / A6000 / 序列长 1024）**：decode 的**每 token** 成本是 prefill 的 **200× / 100× / 16.7×**（batch 1 / 2 / 18）。prefill 在 batch 1 时就把 GPU 打满，每 token 成本几乎不随 batch 变。

**prefill 打断 decode 有多疼（Sarathi-Serve §3.2 Fig. 7）**：四种调度的时间线（请求 A、B 在 decode，C、D 新到）：

| 系统 | 批的组成 | 后果 |
|---|---|---|
| FasterTransformer | 请求级：A、B 全跑完才开始 C、D 的 prefill | **无 stall**，但 decode batch 小 → 吞吐低 |
| vLLM（V0） | 迭代级，**prefill 优先**，一批里全 prefill 或全 decode | C、D 的 prefill 一整轮，A、B 的 decode 被**停住** → TBT 尖峰 |
| Orca | 迭代级，**支持混批**（一整条 prefill + 若干 decode） | 混批了也没用：**带长 prompt 的批本身就执行得慢** |
| Sarathi-Serve | 迭代级，混批，**且 prefill 被切成 chunk** | 无 stall 且 batch 大 |

**数字**：Sarathi-Serve §4.2 说朴素混批（不切 chunk）相比纯 decode 批，**TBT 最高涨 28.3×**（Fig. 9，Mistral-7B token budget 256 / LLaMA2-70B 四卡 token budget 512）。Fig. 1a 直接画了一次持续几秒的 generation stall。

#### 2.4.2 stall-free batching：算法与 token budget

**算法（Sarathi-Serve §4.2 Algorithm 3）**，一句话：**先塞 decode，再塞在途的 prefill chunk，最后才在剩余预算里接新请求**。

```
1: Input: Tmax, Application TBT SLO
2: token_budget τ <- compute_token_budget(Tmax)
3: nt <- 0 ; B <- ∅
5: while True:
6:   for R in B:                       # (1) 先把所有在跑的 decode 装进来
7:     if is_prefill_complete(R): nt <- nt + 1
9:   for R in B:                       # (2) 再装在途的 prefill chunk
10:    if not is_prefill_complete(R):
11:      c <- get_next_chunk_size(R, τ, nt); nt <- nt + c
13:  Rnew <- get_next_request()         # (3) 最后才admit新请求，装进剩余预算
14:  while can_allocate_request(Rnew) and nt < τ:
15:    c <- get_next_chunk_size(Rnew, τ, nt)
16:    if c > 0: nt <- nt + c ; B <- Rnew
19:    else: break
22:  process_hybrid_batch(B)
```

顺序就是保证：**decode 永远不会因为一个 co-running 的 prefill chunk 而被推迟**。用 §2.1 的话说，这是在 roofline 上**把工作点从 $T=B$ 往右推到 $T=\tau_{\text{budget}}$，同时保证 $\tau_{\text{budget}}$ 对应的一步时间还满足 TBT SLO**。

**注意力掩码（Sarathi §4.2 Fig. 6）**：把 1K 的 prompt 切成 4 个 256 的 chunk，第 $j$ 个 chunk 的 query 要能看到前 $jc$ 个位置的 key/value 而看不到之后的。这样 chunked prefill 与整条 prefill **数学上完全等价**。

**token budget 怎么选（Sarathi-Serve §4.3）**——四个互相拉扯的因素：
1. **TBT SLO**：budget 越小，一步越快，TBT 越低。
2. **重复读 KV**：chunk $j$ 的注意力要读前面所有 chunk 的 KV。原文的计数是「切成 $N$ 块，第 1 块的 KV 被读 $N-1$ 次、第 2 块 $N-2$ 次……」（Sarathi 原版写的是 $N$ 次、$N-1$ 次，差一，见 §5）。但紧接着一句关键的话：**「we find that even at small chunk sizes attention prefill operation is compute bound operation」**——即重复读被计算盖住了。
3. **tile quantization**：GPU 按 tile 切矩阵分给 thread block，维度不整除 tile 时有些 block 做无用功。**「chunk size 257 比 256 慢 32%」**（§4.3 引 NVIDIA 的 matmul 指南）。所以 chunk 必须取 128 的倍数——Sarathi §5.4 也观察到「chunk 是 128 的倍数时加速更好，256 比 320 好」。
4. **PP 气泡**：chunk 越大，各 micro-batch 执行时间差异越大，流水线气泡越多；chunk 太小则固定开销占比升。

**实际取值**：Sarathi-Serve 全部实验用 **512（严格 SLO）/ 2048（宽松 SLO）**；LLaMA2-70B 宽松档用 1536 以压 PP 气泡（§5.1）。选值本身用 Vidur 模拟器搜。vLLM V1 的对应旋钮是 `max_num_batched_tokens`（默认 2048–16384，见 §3.8）。

**chunk 的开销实测**：
- Sarathi §5.4 Fig. 13（LLaMA-13B / A6000）：chunk 64 让注意力慢 **3×**、整体 prefill 慢 **5×**；chunk 256 / 512 把端到端 prefill 损失控制在 **20% / 10%** 以内。
- Sarathi-Serve §5.4.1 Fig. 14（Yi-34B TP-2，prompt 2K/4K/8K）：chunk **512 最多 ~25%** 开销，chunk **2048 几乎为 0**。
- Sarathi §5.4 Fig. 13c：即使 chunk 64 让 prefill 慢 5×，端到端也和 baseline 打平（piggyback 的 decode 收益补回来了）；chunk 128 端到端 **+16%**。

#### 2.4.3 争论：DistServe 的 $O(N^2)$ 批评

**DistServe §2.3 的三条批评（原文照抄要点）**：
1. **chunk 太小**：低于饱和点，则 prefill job 因为和 decode 共享同一个批而**不能独占 GPU**，执行时间变长；
2. **chunk 接近饱和点**：留给 decode token 的槽位就没了，**piggyback 的机会消失**；
3. **访存**：「if a prefill job is split into $N$ equal chunks, we need to load $N+(N-1)+\dots+1 = O(N^2)$ chunks of KV Cache in total, compared to $O(N)$ in the non-chunked case. This overhead will increase as the context length becomes longer.」

**两边的账各自都对，但说的不是一件事。** 拆开看：

**(a) 「$O(N^2)$」的单位是 chunk-load，不是字节。** 换成字节：$\frac{N(N+1)}{2}\cdot \frac{S}{N} d_{kv} b_{kv} = \frac{N+1}{2}\, S\, d_{kv} b_{kv}$，即**相对不分块多读 $(N+1)/2$ 倍**，在 $N$ 上是线性的，不是平方（补）。DistServe 的 $O(N^2)$ 是对的，但它数的是「块次」，容易被读成「字节数平方增长」。

**(b) 更重要的：不分块的因果 prefill 也不是只读一遍 KV。** FlashAttention 的因果前向按 Q tile 外层、KV tile 内层组织，**Q tile $i$ 要读位置 $\le i$ 的所有 KV tile**（FA1 Thm. 2 的 $\Theta(N^2d^2/M)$ HBM 访问就是这么来的，见 `refs/flash-attention.md` §2.4）。把 prompt 切成 chunk 后，chunk $j$ 的 Q tile 读的 KV tile 集合，和不分块时同一批 Q tile 读的**完全一样**（因果掩码本来就把它们裁到同一个三角）。所以**只要 chunk 不小于 kernel 的 Q tile（典型 64–128），tile 级的 KV 读量在分块前后是相同的**（补，我的分析，见 §8 待验证）。真正多出来的是：chunk 边界处 KV 必须先写进分页 cache 再通过页表读回来，以及每个 chunk 多一次 kernel launch。这解释了为什么 Sarathi-Serve 实测 chunk 512 只有 ≤25%、chunk 2048 几乎为 0——如果 $(N+1)/2$ 倍的额外 HBM 流量是真的，8K prompt 切成 4 个 2048 应该多读 2.5 倍 KV，不可能「几乎为 0」。

**(c) 用算术强度直接判（补）。** chunk 大小 $c$、已算过 $jc$ 个 token 时，这个 chunk 的 cross-attention 部分：

$$\text{FLOPs} \approx 4 c\,(jc)\, d_h n_q,\qquad \text{KV 字节} = 2 (jc) d_h n_{kv} b_{kv} \ \Longrightarrow\ \mathrm{AI} = \frac{2 c\, n_q}{n_{kv} b_{kv}} \xrightarrow{\text{BF16}} c\cdot g .$$

$j$ 抵消了：**chunk 的注意力算术强度只由 chunk 大小和 GQA 组大小决定，与它在 prompt 里多靠后无关**。MHA（$g=1$）下 chunk 512 给出 AI = 512 > $I^\*(\text{H100})=295$ → compute-bound；GQA-8 下 chunk 64 就够。这正是 Sarathi-Serve §4.3 那句断言的定量版本，也说明 DistServe 的第三条批评「overhead will increase as the context length becomes longer」在这个口径下**不成立**（AI 不随上下文长度变化）。

**(d) DistServe 的前两条批评 Sarathi-Serve 基本承认了。** Sarathi-Serve §6 Related Work 原话：分离「可以完全消除 prefill 和 decode 之间的干扰」、「可以用最高效率执行 prefill（因此 TTFT 更好），不像 chunked prefill 那样比整条 prefill 慢一些」；它对分离的反驳是两条工程性的：需要高带宽互联来搬 KV，以及**分离浪费了 prefill 实例的显存容量**（只有 decode 实例在存 KV）。论文明说「把 Sarathi-Serve 和分离方案的定量比较留给 future work」。

**(e) Mooncake §5 给了实践判据**：即使有 chunked prefill，仍然要分离，理由是 (i) 长上下文的 prefill 需要**不同的跨节点并行**（它用 Chunked Pipeline Parallelism），(ii) prefill 有独特的省 VRAM 机会。它的规则是：**只有当能「不分块」且不破坏 TBT SLO 时，才把 prefill 内联进 decode 批**，否则分离。

**小结**：两者不在同一个轴上竞争。chunked prefill 是**单实例内**用调度换 TBT，代价是 prefill 稍慢；PD 分离是**跨实例**用硬件换干扰隔离和独立并行度，代价是 KV 搬运和 prefill 侧显存闲置。真实系统（Mooncake）两个都用。

---

### 2.5 投机解码：正确性、期望接受长度、为什么便宜、batch 大了为什么不便宜

> 四篇论文的逐页摘录在 `refs/partial-speculative-decoding.md`。这里只做**推导的整合**，不重复摘录。

**记号警告（§5 会再说一次）**：Leviathan 2211.17192 用 $p$ = **target**、$q$ = **draft**；Chen 2302.01318 用 $q$ = **target**、$p$ = **draft**。**完全相反。** 下面统一用 Leviathan 的记号：$p$ 是 target，$q$ 是 draft。

#### 2.5.1 接受规则与正确性证明

**算法（Leviathan Alg. 1）**：
1. 用 draft $M_q$ 自回归采 $\gamma$ 个 token $x_1,\dots,x_\gamma$，记下每步分布 $q_i(x)$；
2. **一次前向**在 target $M_p$ 上并行算出 $\gamma+1$ 组 logits：$p_1(x)=M_p(\text{prefix})$、$p_2 = M_p(\text{prefix}+[x_1])$、……、$p_{\gamma+1}=M_p(\text{prefix}+[x_1..x_\gamma])$；
3. 采 $r_1..r_\gamma \sim U(0,1)$，令 $n = \min\big(\{i-1 \mid r_i > p_i(x_i)/q_i(x_i)\} \cup \{\gamma\}\big)$，即**第一个被拒的位置之前的长度**；
4. 若 $n<\gamma$，从残差分布 $p'= \mathrm{norm}(\max(0, p_{n+1}-q_{n+1}))$ 采一个；若 $n=\gamma$（全接受），直接从 $p_{\gamma+1}$ 采一个「bonus token」；
5. 返回 $n+1$ 个 token（$n$ 个来自 draft，1 个来自 target）。

**每轮至少产出 1 个 token，最多 $\gamma+1$ 个。**

**正确性（Leviathan App. A.1；Chen Thm. 1 是同一个证明）。** 要证：这样采出来的 $x$ 与直接从 $p$ 采同分布。

先看残差分布的归一化常数。$\beta \equiv \sum_x \min(p(x),q(x))$ 是接受概率（下面 Thm. 3.5 会证），于是

$$p'(x) = \frac{\max(0, p(x)-q(x))}{\sum_{x'}\max(0, p(x')-q(x'))} = \frac{p(x)-\min(q(x),p(x))}{1-\beta},$$

这里用了 $\max(0,a-b) = a - \min(a,b)$ 以及 $\sum_x [p(x)-\min(p,q)] = 1 - \beta$。

然后分两种情况：

$$P(\text{接受且}\ x{=}x') = q(x')\cdot\min\!\Big(1,\frac{p(x')}{q(x')}\Big) = \min(q(x'), p(x')),$$
$$P(\text{拒绝且}\ x{=}x') = (1-\beta)\, p'(x') = p(x') - \min(q(x'),p(x')).$$

两式相加：$P(x=x') = p(x')$。$\blacksquare$

**这里最容易被跳过的一步（补）**：为什么「拒绝的总概率」恰好等于「残差分布的归一化分母」？因为 $P(\text{拒绝}) = 1 - \sum_{x}\min(p,q) = \sum_x [p(x) - \min(p,q)] = \sum_x \max(0, p-q)$。**两个量本来就是同一个和**，这不是巧合，正是接受规则 $\min(1,p/q)$ 的设计目的。

**多 token 的情形**：Chen 2023 只用一句话带过（「By applying this sequentially, we recover the distribution of the target model」）。补：因为第 $i$ 步的接受/重采只依赖前 $i-1$ 个已确定的 token，条件在它们上做上面的单步论证即可；一旦某步拒绝就立刻退出，后面的 draft token 全部丢弃，所以不存在「用错误的前缀继续」的情形。

#### 2.5.2 接受率 $\alpha$ 的闭式

**Def. 3.1**：接受率 $\beta_{x<t}$ = 给定前缀时，从 $q$ 采的 $x_t$ 被接受的概率。$\alpha \equiv \mathbb E[\beta]$。

**Def. 3.2**：$D_{LK}(p,q) = \sum_x |p(x)-M(x)| = \sum_x|q(x)-M(x)|$，$M = (p+q)/2$。

**Lemma 3.3**：$D_{LK}(p,q) = 1 - \sum_x \min(p,q)$。证明（原文）：$\sum_x |p - \frac{p+q}{2}| = \sum_x \frac{|p-q|}{2} = 1 - \sum_x \frac{p+q-|p-q|}{2} = 1 - \sum_x \min(p,q)$。（补：中间那步用了 $\sum_x \frac{p+q}{2} = 1$，以及恒等式 $\min(a,b) = \frac{a+b-|a-b|}{2}$。）

**Thm. 3.5**：$\beta = 1 - D_{LK}(p,q)$。证明（原文）：

$$\beta = \mathbb E_{x\sim q}\begin{cases}1 & q(x)\le p(x)\\ p(x)/q(x) & q(x)>p(x)\end{cases} = \mathbb E_{x\sim q}\min\!\Big(1,\frac{p(x)}{q(x)}\Big) = \sum_x \min(p(x),q(x)).$$

**Cor. 3.6**：$\boxed{\alpha = \mathbb E[\min(p,q)]}$。

这个式子的用处：**它是可以直接当训练损失优化的**。Kimi K3 的 MTP draft 就是这么训的——[K3 第 6 篇](/2026/09/05/kimi-k3-06-vision-and-parts/)写「投机解码的加速由接受率 $\sum_x\min(p(x),q(x))$ 决定，最小化 KL 不保证最大化它，K3 直接优化 LK 损失」，那里的「LK」正是 Leviathan 的 $D_{LK}$。**这一条是本文和 K3 连载的直接接口。**

**Cor. 3.4**：$D_{LK}\in[0,1]$、对称；$=0 \iff p=q$；$=1 \iff$ 支撑集不交。

#### 2.5.3 期望接受长度 $(1-\alpha^{\gamma+1})/(1-\alpha)$ 的完整推导

Leviathan §3.1 只写了「if we make the simplifying assumption that the $\beta$s are i.i.d., ... the number of tokens produced by a single run of Algorithm 1 is a capped geometric variable, with success probability $1-\alpha$ and cap $\gamma+1$」，然后直接给 Eq. (1)。中间步骤补齐：

设各步接受事件独立、接受概率同为 $\alpha$。令 $N$ = 一轮产出的 token 数。$N = n+1$，$n$ 是第一次拒绝之前接受的个数，$n \in \{0,1,\dots,\gamma\}$。

$$P(n = k) = \alpha^k(1-\alpha)\ \ (0\le k\le \gamma-1),\qquad P(n=\gamma) = \alpha^\gamma.$$

（前 $k$ 个接受、第 $k+1$ 个拒绝；$k=\gamma$ 时没有第 $\gamma+1$ 次判定，全接受。）于是 $N \in \{1,\dots,\gamma+1\}$，$P(N > m) = P(\text{前 } m \text{ 个都接受}) = \alpha^m$（$0 \le m \le \gamma$）。用「非负整数随机变量的期望 = 尾概率之和」：

$$\mathbb E[N] = \sum_{m\ge 0} P(N>m) = \sum_{m=0}^{\gamma} \alpha^m = \frac{1-\alpha^{\gamma+1}}{1-\alpha}. \tag{Eq. 1}$$

（补：这就是等比数列求和。也可以直接算 $\mathbb E[N] = \sum_{k=0}^{\gamma-1}(k+1)\alpha^k(1-\alpha) + (\gamma+1)\alpha^\gamma$，展开后望远镜相消得同一结果，但尾概率法一行就完了。）

**极限**：$\gamma\to\infty$ 时 $\mathbb E[N]\to \frac{1}{1-\alpha}$。这是**投机解码的硬上限**：$\alpha=0.8$ 最多 5 倍，$\alpha=0.9$ 最多 10 倍，与 draft 多便宜无关。

**墙钟加速（Thm. 3.8）**。令 $c$ = 跑一次 $M_q$ 与跑一次 $M_p$ 的时间比（Def. 3.7）。一轮的代价是 $T c\gamma + T$（$\gamma$ 次 draft + 1 次 target），产出 $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ 个 token，所以每 token 代价 $\frac{(c\gamma+1)(1-\alpha)}{1-\alpha^{\gamma+1}}T$，除以基线的 $T$：

$$\boxed{\ \text{加速} = \frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}\ }$$

**有收益的条件（Cor. 3.9）**：若 $\alpha > c$，则存在使加速 > 1 的 $\gamma$，且至少能拿到 $\frac{1+\alpha}{1+c}$。证明（原文）：$\gamma$ 能带来改进则任何更小的 $\gamma^\*$ 也能，所以取 $\gamma=1$ 代入即得 $\frac{1-\alpha^2}{(1-\alpha)(c+1)} = \frac{1+\alpha}{1+c}$。

**最优 $\gamma$**（§3.5 Fig. 3）：数值最大化上式即可。$c=0.05$ 时，$\alpha=0.7$ 附近最优 $\gamma\approx 4$，$\alpha=0.9$ 时最优 $\gamma\approx 11$；$c=0.01$ 时曲线整体右移。

**FLOPs 的代价（Thm. 3.11）**：$\hat c$ = 每 token 算力比，则总算子数放大 $\frac{(1-\alpha)(\gamma\hat c+\gamma+1)}{1-\alpha^{\gamma+1}}$。Table 1（假设 $c=\hat c=0$）：$\alpha{=}0.8,\gamma{=}5$ → 算力 1.63×、速度 3.69×；$\alpha{=}0.9,\gamma{=}10$ → 1.60×、6.86×。**投机解码是拿 FLOPs 换延迟。**

**访存反而下降（§3.4 末）**：「target 模型的权重和 KV cache 在一次 Algorithm 1 执行里只读一遍，所以读它们的访存次数下降 $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ 倍」。这句话是整件事的物理基础。

#### 2.5.4 为什么「多算几个 token 几乎免费」

Chen 2302.01318 §Conditional Scoring 给了三条论证（小 $K$ 下三部分开销都不变）：
1. **线性层**：小 batch 下 memory-bound，$K$ 小时仍 memory-bound；
2. **注意力**：主导项是读 KV cache 的带宽，$K$ 增大时 **KV cache 大小不变**；
3. **all-reduce**（Megatron 式 TP）：token 数少时是 latency-bound 而非 throughput-bound。

用 §2.1 的框架把这三条写成一句话（补）：
- 第 1 条 = $\mathrm{AI}_{\text{linear}} = T$，$T$ 从 $B$ 变成 $B(\gamma+1)$，只要还 $< I^\*$，一步的时间就完全不变；
- 第 2 条 = $\mathrm{AI}_{\text{attn}} = g$ **变成** $(\gamma+1)\cdot g$：$\gamma+1$ 个 query 共享同一份 KV 读取，**注意力的算术强度被投机解码乘了 $\gamma+1$**。Medusa App. G.2 Table 6 实测：Llama-33B / A100-80GB-PCIe / batch 16 / seq 1024 / 64 个候选，注意力的 operational intensity **提高 41×**、FLOP/s 提高 44×。$41 \approx 0.64\times 64$，量级吻合。
- 第 3 条 = 集合通信的固定延迟在小消息下主导，见 [并行总览](/2026/09/05/llm-parallel-overview/) 的通信量表。

Chen 论文还有一句总纲（p.2）：「Transformer sampling is typically memory bandwidth bound」，模型大小除以总带宽是自回归采样速度的**硬上限**，而投机采样常常超过这个上限——因为它一次读权重出多个 token。

#### 2.5.5 batch 增大后加速为什么消失（补：一个交界点公式）

设一步送进 target 的每序列 token 数为 $N$（链式投机 $N=\gamma+1$，树形投机 $N$ = 树节点数），期望接受长度 $\tau \in [1, N]$。

- **基线**：一步 $T=B$，产 $B$ 个 token，用时 $t(B)$。
- **投机**：一步 $T=BN$，产 $B\tau$ 个 token，用时 $t(BN) + t_{\text{draft}}$。

$$\text{吞吐加速} = \frac{\tau\; t(B)}{t(BN) + t_{\text{draft}}}.$$

代入 $t(T)=\max(\Psi b_w/\mathrm{BW},\ 2\Psi T/\mathrm{FLOPS})$，忽略 draft 开销：

- **$BN < I^\*$（两边都 memory-bound）**：$t(BN)=t(B)$ → 加速 $=\tau$，退化成 Leviathan 的 Eq. (1)（$c\to0$）。
- **$B > I^\*$（两边都 compute-bound）**：$t \propto T$ → 加速 $= \tau/N < 1$，**净亏**。
- **交界（$B<I^\*<BN$）**：令 $2\Psi BN/\mathrm{FLOPS} = \tau\cdot \Psi b_w/\mathrm{BW}$，BF16（$b_w{=}2$）下解出

$$\boxed{\ B\cdot N = \tau\, I^\*\ }\qquad\text{（盈亏平衡线）}$$

即：**投机解码有净收益的条件是「一步送进 target 的总 token 数 $BN$ 小于 $\tau I^\*$」。** 代入 H100（$I^\*{=}295$）：Medusa 式 64 节点树、$\tau\approx3.5$ → $B \approx 16$；8 节点小树、$\tau\approx2.5$ → $B\approx 92$。

**与实测对齐**：
- Medusa App. G.3：**模拟**（Llama-7B 单个简化 block、seq 1024、A100-80GB-PCIe）显示 **batch > 32 时加速下降甚至为负**，原因明说是「线性层从 memory-bandwidth-bound 转成 compute-bound」。用上式在 A100-PCIe（$I^\*{=}161$）、$\tau{=}3.5$ 下反推 $N \approx 161\times3.5/32 \approx 18$——比 64 小，说明模拟里每个 batch 用的候选数是**按 batch 自适应调小**的（Fig. 22 的曲线族），不是固定 64。见 §8。
- EAGLE Table 7：batch 1→4，Vicuna-7B 从 2.90× 掉到 2.76×，**LLaMA2-70B 从 3.01× 掉到 2.40×**（大模型 $\Psi$ 大、每步读权重时间长，本来更 memory-bound，按上式应该更耐 batch——实测反而掉得更多，说明 70B 的 TP 通信和树验证的注意力开销也在起作用）。
- EAGLE-3 §5（SGLang v0.4.4，单 H100，LLaMA 3.1 8B，相对无投机的吞吐比）：

| batch | 2 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| EAGLE | 1.40 | 1.23 | **1.02** | **0.94** | 0.99 |
| EAGLE-3 | 1.81 | 1.62 | 1.48 | 1.32 | 1.38 |

  EAGLE 在 batch 16 就跌到 1.0、batch 32 变成净亏；EAGLE-3 到 batch 64 还有 1.38。差别来自 $\tau$（EAGLE-3 的接受长度 6.1 vs EAGLE 的 4.05，MT-bench / LLaMA 3.1 8B）——按 $BN = \tau I^\*$，$\tau$ 大 1.5 倍，能撑的 $B$ 也大 1.5 倍。

**一条实践结论**：投机解码是**低负载/低 batch 的延迟工具**，不是高负载的吞吐工具。它和 continuous batching 抢的是同一块免费算力，两者在 roofline 上争同一段横轴。

---

### 2.6 PD 分离：为什么两阶段的最优配置不同

> Splitwise / DistServe / Mooncake 的逐页摘录在 `refs/partial-pd-disaggregation.md`。这里只做推导整合与验算。

#### 2.6.1 两个 SLO 与 goodput

**定义（DistServe §1、§2.2）**：
- **TTFT**（time to first token）= prefill 阶段的时长；
- **TPOT**（time per output token，Sarathi-Serve 叫 **TBT** = time between tokens）= 除首 token 外每 token 的平均时间；
- 请求延迟 $=$ TTFT $+$ TPOT $\times$ 生成 token 数。

**goodput** = 每张 GPU 在**满足 SLO 达成率**（如 90% 的请求同时满足 TTFT 和 TPOT 目标）**下**能服务的最大请求率。

为什么需要这个指标：吞吐不看 SLO，延迟不看负载。合并部署时把 batch 加大能提吞吐，但 TBT 被 prefill 打断（§2.4.1），SLO 达成率崩掉。goodput 把两者绑在一个数上。

**Fig. 1 的例子**：13B 模型、输入 512 / 输出 64、单张 A100 —— 合并部署 goodput **1.6 rps**；单独跑 prefill 5.6 rps，单独跑 decode 10 rps；于是 **2 张 prefill + 1 张 decode → 10 rps 总 = 3.3 rps/GPU = 2.1×**。（SLO 的具体数值论文没给，见 §8。）

**干扰有多大（Fig. 2）**：往一个 decode 批里加**一个** prefill job，两者都显著变慢，prompt 越长越严重。

#### 2.6.2 prefill 侧：M/D/1 推导（补齐 DistServe §3.1 省略的步骤）

**前提**：prompt 长度均匀，一条请求就能打满 GPU（§2.1 的 prefill 侧结论），所以**不 batch**、FCFS。执行时间 $D$ 为常数，Poisson 到达率 $R$，利用率 $\rho = RD < 1$。

**Eq. (1)（单卡）**：M/D/1 排队。用 Pollaczek–Khinchine 公式，M/G/1 的排队等待 $W_q = \frac{\lambda \mathbb E[S^2]}{2(1-\rho)}$；确定性服务 $S\equiv D$ 时 $\mathbb E[S^2]=D^2$（补：这一步论文直接引文献没写）：

$$\text{Avg\_TTFT} = \underbrace{D}_{\text{执行}} + \underbrace{\frac{RD^2}{2(1-RD)}}_{\text{排队}}.$$

**Eq. (2)（2 路 inter-op / PP）**：层切成两段，层间激活通信可忽略，所以**请求级延迟不变** $D_s \approx D$，但**瓶颈 stage 每条请求只占 $D_m \approx D/2$**，队列是服务时间为 $D_m$ 的 M/D/1：

$$\text{Avg\_TTFT}_{\text{inter}} = D_s + \frac{R D_m^2}{2(1-RD_m)} = D + \frac{R(D/2)^2}{2(1-RD/2)} = D + \frac{RD^2}{4(2-RD)}.$$

（补：最后一步 $\frac{RD^2/4}{2-RD}$，把分母 $2(1-RD/2)$ 化成 $2-RD$。）

**Eq. (3)（2 路 intra-op / TP，加速系数 $1<K<2$）**：服务时间变成 $D/K$：

$$\text{Avg\_TTFT}_{\text{intra}} = \frac{D}{K} + \frac{R(D/K)^2}{2(1-RD/K)} = \frac{D}{K} + \frac{RD^2}{2K(K-RD)}.$$

**结论（补：把两式对比着读）**：
- $R\to 0$：$\text{TTFT}_{\text{inter}}\to D$，$\text{TTFT}_{\text{intra}}\to D/K < D$。**低到达率下 TP 赢**（执行时间主导）。
- $R$ 变大：intra 的排队项在 $RD\to K$ 时发散，inter 的在 $RD\to 2$ 时发散。$K<2$ 所以 **PP 能撑到更高的到达率**。**高到达率下 PP 赢**（排队主导）。
- **SLO 越严 → 越有利于 TP**（严 SLO 逼你工作在低利用率区）。
- **$K$ 从 1.9 降到 1.5（TP 通信开销大）→ TP 的优势大幅缩水**（Fig. 4b 画了 $K$ 从 1.5 到 1.9 的五条曲线）。

论文只推了 2 路情形，没给一般 $M$ 路公式（§8）。实验佐证：66B 模型两卡，低到达率 intra 更优、高到达率 inter 更优（Fig. 4a）。

#### 2.6.3 decode 侧：为什么最优并行度不同

**decode 是 bandwidth-bound，batching 是关键**（DistServe §3.2；= §2.1 推论 A）。分离之后，**多个 prefill 实例可以喂一个 decode 实例**，攒出的 batch 比合并部署大得多。batch 上限由 KV cache 显存决定（= §2.1 推论 B），所以 PagedAttention / GQA 能把 batch 推到接近 compute-bound。

并行选择：**TP 降延迟但收益递减；PP 近线性扩吞吐。TPOT SLO 严时用 TP，否则用 PP。** 模型放得下单卡时，简单复制也能把到达率从 $R$ 降到 $R/N$（Eq. (1) 里替换 $R$），代价是多份权重。

**实测选出来的配置（DistServe Table 3，(TP, PP) prefill / decode）**：13B (2,1)/(1,1)；66B (4,1)/(2,2)；175B (3,3)/(4,3)。**prefill 和 decode 的最优配置在每个模型上都不同** —— 这就是分离的直接理由。

Splitwise 的对应结论更激进（Insight VII，Table IV）：token 阶段可以用**更弱的硬件**。Llama-70B 无 batch P50：TTFT coding A100 185 ms vs H100 95 ms（0.51×），但 TBT 52 vs 31 ms（0.70×）—— H100 在 prefill 上的优势比在 decode 上大，因为 A100→H100 算力涨 3.43× 而带宽只涨 1.64×（Table I）。所以 **HA 配置（H100 做 prefill + A100 做 decode）成本更低**：等功耗下吞吐 1.18× 且成本低 10%。

#### 2.6.4 KV 传输量：公式与验算

**每 token 每层的 KV 字节** $= 2\,d_{kv}\,b_{kv}$（K 和 V 各一份）。整条请求：

$$\text{KV bytes} = 2\, d_{kv}\, b_{kv}\, L\, S.$$

**验算 DistServe 的 1.13 GB（补）**：OPT-66B 是 MHA，$d = d_{kv} = 9216$，$L = 64$ 层，FP16（$b_{kv}=2$）：

$$2 \times 9216 \times 2 \times 64 = 2{,}359{,}296\ \text{B/token} = 2.25\ \text{MiB/token},$$
$$\times\, 512\ \text{token} = 1{,}207{,}959{,}552\ \text{B} = \mathbf{1.125\ GiB}.$$

论文写「approximately 1.13GB」——**用的是 GiB 口径，验算通过**。10 rps → 11.3 GB/s → **90 Gbps**。DistServe 说现代集群常有 800 Gbps InfiniBand，不够时靠节点内 NVLink（A100 间峰值 600 GB/s）。

**对 TTFT 的影响**。串行传输（prefill 全做完再传）时 $\text{TTFT} \mathrel{+}= \text{KV bytes}/\text{BW}$，而且这段时间 decode 侧还没开始，等于纯加在关键路径上。Splitwise 的实测（§IV，2×DGX-A100 200 Gbps / 2×DGX-H100 400 Gbps，vLLM + MSCCL++ 单边 put）：

| 传输方式 | 第二个 token 的延迟增加 | E2E 增加 | 非重叠固定成本 |
|---|---|---|---|
| 串行（prompt 算完再传） | **+64%** | +3% | — |
| 逐层（每层算完异步发） | **+16.5%** | **+0.8%** | ~8 ms (A100) / ~5 ms (H100) |

Splitwise 的经验规则：**prompt < 512 token（H100）用串行，否则用逐层**——因为逐层有 5–8 ms 的固定成本，短 prompt 上不划算。整体传输开销 < prompt 计算时间的 7%。

**逐层重叠要多少带宽（补）**。第 $l$ 层算完就异步发第 $l$ 层的 KV，与第 $l+1$ 层的计算重叠。可行条件：每层 KV 字节 / 每层计算时间 $\le$ 链路带宽。dense transformer 一层约 $12d^2$ 参数，$T$ 个 token 的前向 FLOPs $\approx 24d^2T$：

$$\text{BW}_{\text{需要}} \ \ge\ \frac{2 d_{kv} b_{kv} T}{24 d^2 T/\text{FLOPS}} = \frac{d_{kv}\, b_{kv}}{12\, d^2}\cdot\text{FLOPS}.$$

$T$ 抵消了——**需要的带宽与 prompt 长度无关**。代入 OPT-66B（MHA，$d_{kv}=d=9216$，FP16）+ H100（989 TFLOPS）：

$$\frac{9216\times 2}{12\times 9216^2}\times 989\times10^{12} = 1.79\times 10^{10}\ \text{B/s} = 17.9\ \text{GB/s} = \mathbf{143\ Gbps}.$$

**GQA 把这个数直接除以组大小**：GQA-8 下只要 ~18 Gbps，MLA 更低。这解释了为什么 PD 分离在 2024 之后越来越可行——不是网络变快了，是 $d_{kv}$ 变小了。（注意这个 143 Gbps 是「瞬时重叠」口径，DistServe 的 90 Gbps 是「10 rps 平均」口径，两者不矛盾。）

**长上下文下传输占比反而下降**（DistServe §6）：传输随 prompt **线性**增长，prefill 计算随 prompt **平方**增长。实测（175B，4 节点 32×A100-80GB，跨节点 25 Gbps）：**KV 传输 < 总延迟的 0.1%，95% 的请求传输 < 30 ms**——但这个数字有前提，Algorithm 2 把 prefill 和 decode 的同一 PP stage 放在同一节点，跨实例传输走 NVLink。

#### 2.6.5 放置：为什么要按 PP stage 对齐

**Algorithm 1（高节点亲和）**：分别为 prefill / decode 枚举 (intra_op, inter_op)，用模拟器求每 GPU goodput 最优，再按 $n=\lceil R/\text{goodput}\rceil$ 复制。复杂度 $O(NM^2)$，最大设置 < 1.3 分钟。

**Algorithm 2（低节点亲和）**：175B 的一对实例放不进 8 卡节点（350 GB × 2 > 640 GB）。关键观察：**KV 传输只发生在对应的层之间**（prefill 的第 $l$ 层 KV 只发给 decode 的第 $l$ 层）。所以把 prefill 与 decode 的**同一 PP stage 放同一节点**，跨实例传输只走 NVLink。

**在线调度**：集中控制器 FCFS，派给队列最短的 prefill 实例，再派给负载最低的 decode 实例；prefill 批的总长凑近临界长度 $L_m$ 以减少 PP 气泡；**decode 实例从 prefill 实例「拉取」KV**（把 prefill 的显存当排队缓冲）。无抢占、无容错（§8）。

---

### 2.7 收束：四种技术在同一张 roofline 上的位置

用 §2.1 的横轴「一步送进模型的 token 数 $T$」把四件事排在一起：

| 技术 | 对 $T$ 做什么 | 被什么挡住 | 主要收益指标 |
|---|---|---|---|
| **continuous batching**（Orca） | $T: 1 \to B$（$B$ = 并发请求数） | **KV cache 显存**（§2.1 推论 B：OPT-13B/A100-40GB 上 $B\approx31$ vs $I^\*=201$） | 吞吐 |
| **PagedAttention** | 不直接改 $T$，把 $B_{\max}$ 抬高 4–5 倍 | 一块的内部碎片 + kernel 20–26% 开销 | 吞吐（间接） |
| **chunked prefill** | $T: B \to B + c$，$c$ 由 TBT SLO 定 | tile quantization、PP 气泡、prefill 效率损失 10–25% | **TBT 尾延迟**（换来的吞吐） |
| **投机解码** | $T: B \to B\cdot N$ | $BN < \tau I^\*$（§2.5.5） | **单请求延迟**（低 batch 下） |
| **PD 分离** | 承认 prefill 的 $T\sim10^3$ 和 decode 的 $T\sim10^1$ 不该共存，拆到两台机器上各自最优 | KV 传输带宽（§2.6.4 的 143 Gbps 或 GQA 后的 18 Gbps）、prefill 侧显存闲置 | **goodput**（两个 SLO 同时满足下的 rps/GPU） |

**它们之间的冲突**：chunked prefill 和投机解码抢同一块免费算力（都往右推 $T$）；chunked prefill 和 PD 分离对「prefill 该不该和 decode 共处」给出相反答案；PagedAttention 和 continuous batching 是纯互补的（一个抬高上限一个用满上限）。

---

## 3. 代码落点：vLLM V1 调度器与 KV cache 管理

仓库：`vllm-project/vllm`，本地 checkout commit `7985444339e2ad7e249b88a50081e16e34637dfd`（2026-09-05）。
（**版本提醒**：这个 checkout 里有一些上游正式发布里未必有的字段，例如 `prefix_match_unit`、`mamba_cache_mode`、`long_prefill_token_threshold` 的具体语义。下面引用的调度/分配主干是稳定的，但行号和字段名可能与读者手上的版本不同。见 §8。）

### 3.1 「调度器里没有 prefill 阶段也没有 decode 阶段」

`vllm/v1/core/sched/scheduler.py`，`Scheduler.schedule()` 开头的注释和预算初始化：

```python
def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
    # NOTE(woosuk) on the scheduling algorithm:
    # There's no "decoding phase" nor "prefill phase" in the scheduler.
    # Each request just has the num_computed_tokens and
    # num_tokens_with_spec. num_tokens_with_spec =
    # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
    # At each step, the scheduler tries to assign tokens to the requests
    # so that each request's num_computed_tokens can catch up its
    # num_tokens_with_spec. This is general enough to cover
    # chunked prefills, prefix caching, speculative decoding,
    # and the "jump decoding" optimization in the future.
    ...
    token_budget = self.max_num_scheduled_tokens
    spec = self.vllm_config.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
    input_budget = self.scheduler_config.max_num_batched_tokens
```

**解释**：这一段就是 §2.1 那条公式的工程表述。调度器的状态只有两个数：`num_computed_tokens`（已经算过的 token 数）和 `num_tokens_with_spec`（prompt + 已生成 + draft token）。每一步的工作就是让前者追后者。一条刚到的请求差 1000 就是 prefill，差 1 就是 decode，差 $\gamma+1$ 就是投机解码的验证——**在预算面前它们是同一件事**。注意这里有**两个**预算：`token_budget`（真正调度出去的 token）和 `input_budget`（模型输入的 token，投机解码时要为 draft 预留 `draft_slots`）。

### 3.2 running 队列：chunked prefill 和混批发生在这三行 min 里

同文件，先调度 RUNNING 请求：

```python
    # First, schedule the RUNNING requests.
    req_index = 0
    while req_index < len(self.running) and token_budget > 0:
        request = self.running[req_index]
        if input_budget <= draft_slots:
            break
        ...
        num_new_tokens = (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = self.scheduler_config.long_prefill_token_threshold
        num_new_tokens = min(
            num_new_tokens, token_budget, input_budget - draft_slots
        )
        # Make sure the input position does not exceed the max model len.
        # This is necessary when using spec decoding.
        num_new_tokens = min(
            num_new_tokens,
            self.max_model_len
            - request.num_computed_tokens
            - self.num_sampled_tokens_per_step,
        )
```

**解释**：这就是 Sarathi-Serve Algorithm 3 的第 6–12 行。`num_new_tokens` 先取「这条请求还差多少」，然后被三个上界依次砍：
- `long_prefill_token_threshold`：单条请求单步的硬上限（默认 0 = 不限），对应 Sarathi 的 chunk size 上限；
- `token_budget`：**这一步的全局 token 预算**，剩多少给多少 —— 这一行就是 chunked prefill：一条 8K 的 prompt 在预算 2048 下自动被切成 4 个 chunk，不需要任何显式的「切块」代码；
- `input_budget - draft_slots`：给 draft 留位置。

**混批也在这里**：循环走的是 `self.running` 列表，里面既有正在 decode 的（差 1）也有正在 chunked-prefill 的（差几百）。每条从同一个 `token_budget` 里扣（`token_budget -= num_new_tokens`），扣完为止。**顺序就是 Sarathi-Serve 的顺序**：先 running（decode + 在途 chunk），后 waiting（新请求，§3.4）。

### 3.3 分配不下就抢占：V1 只有 recompute，没有 swap

同文件，`allocate_slots` 返回 `None` 时进入抢占循环（FCFS 策略下）：

```python
            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request, num_new_tokens,
                    num_lookahead_tokens=self.num_lookahead_tokens,
                )
                if new_blocks is not None:
                    break                       # 分配成功
                if self.policy == SchedulingPolicy.PRIORITY:
                    preempted_req = max(self.running,
                                        key=lambda r: (r.priority, r.arrival_time))
                    ...
                else:
                    preempted_req = self.running.pop()   # FCFS：最晚到的先抢占
                self._preempt_request(preempted_req, scheduled_timestamp, ...)
                preempted_reqs.append(preempted_req)
                if preempted_req == request:
                    break                       # 没得抢了，这条请求这轮排不上
```

`_preempt_request` 的核心：

```python
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0            # <- 整条从头重算
        if request.spec_token_ids:
            request.spec_token_ids = []
        ...
        request.num_preemptions += 1
        self.waiting.prepend_request(request)      # 插回等待队列的队头
```

**解释**：
- FCFS 下抢占受害者是 `self.running.pop()`，即**最晚到的**——与 vLLM 论文 §4.5「latest requests are preempted first」一致。
- **`num_computed_tokens = 0` 是整个 recompute 路径的全部**：块释放、进度清零、塞回 waiting。全 checkout 的 `vllm/v1/` 里 grep `swap_in` / `swap_out` **零命中**——论文 §4.5 的 swap 路径在 V1 引擎里不存在了。
- 但这**不等于真的从头算**：请求重新调度时会走 `get_computed_blocks()` 查前缀缓存（§3.4），刚才释放的块只要还没被别的请求抢走就还在 free queue 里带着 hash（§3.6），于是命中、`num_computed_tokens` 被恢复。**「recompute + 前缀缓存」在实践中吃掉了 swap 的大部分好处**，这是论文 §7.3 那张图之后的演化。

### 3.4 waiting 队列：前缀缓存命中先算，然后走同一套预算

同文件，新请求的分支（节选）：

```python
                # Total computed tokens (local + external).
                num_computed_tokens = (
                    num_new_local_computed_tokens + num_external_computed_tokens
                )
                assert num_computed_tokens <= request.num_tokens
                ...
                request_token_budget = min(token_budget, input_budget - draft_slots)
                # We use `request.num_tokens` instead of
                # `request.num_prompt_tokens` to consider the resumed
                # requests, which have output tokens.
                num_new_tokens = request.num_tokens - num_computed_tokens
                ...
                threshold = self.scheduler_config.long_prefill_token_threshold
                if 0 < threshold < num_new_tokens:
                    num_new_tokens = threshold
                # chunked prefill has to be enabled explicitly to allow
                # pooling requests to be chunked
                if (not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget):
                    break
                num_new_tokens = min(num_new_tokens, request_token_budget)
                assert num_new_tokens > 0
```

**解释**：
- `num_new_local_computed_tokens` 来自 `kv_cache_manager.get_computed_blocks(request)`（块哈希查前缀缓存），`num_external_computed_tokens` 来自 KV connector（PD 分离 / 远端 KV 池）。**两者相加就是「不用重算的前缀长度」**，正是 [推理服务的缓存与调度](/2026/09/05/llm-serving-cache/) 讲的那件事在调度器里的落点。
- 注释里那句 `We use request.num_tokens instead of request.num_prompt_tokens to consider the resumed requests` —— **被抢占后恢复的请求，已生成的 output token 会和 prompt 拼成一个新的更长的 prompt 一次算完**，这正是 vLLM 论文 §4.5 说「recomputation latency can be significantly lower than the original latency」的实现。
- **关掉 chunked prefill 时是 `break` 不是 `continue`**：装不下就整个停止调度新请求，不允许把一条 prompt 拆开。

### 3.5 block 分配：watermark、预留与「够不够」

`vllm/v1/core/kv_cache_manager.py` `KVCacheManager.allocate_slots()`（节选）：

```python
        watermark_blocks = 0
        # The watermark is applied to waiting/preempted requests only, and only
        # when there's at least one request already scheduled.
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING, RequestStatus.PREEMPTED,
        ):
            watermark_blocks = self.watermark_blocks

        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )
        ...
        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            ...
        )
        available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
        required_blocks = num_blocks_to_allocate + watermark_blocks
        if required_blocks > available_blocks:
            return None                # Cannot allocate new blocks -> 上层抢占
```

而 `get_num_blocks_to_allocate` 的核心一行（`vllm/v1/core/single_type_kv_cache_manager.py`）：

```python
        num_required_blocks = cdiv(num_tokens, self.block_size)
```

**解释**：
- **和 Orca 的对比看这里最清楚**：Orca Algorithm 1 行 24 是 `n_rsrv + req.max_tokens`（按最大长度预留）；vLLM 是 `cdiv(已算 + 这一步要算 + lookahead, block_size)` —— **只为「到这一步为止」的 token 分配**。这就是 §2.3.1 那张表里 20.4% → 96.3% 的全部差别。
- `num_lookahead_tokens` 是投机解码要多留的槽位（EAGLE 系 draft 会往前读一步）。
- **watermark 只对 waiting/preempted 请求生效**：留一点余量，避免刚 admit 的新请求马上又把在跑的请求挤掉，形成抖动。

### 3.6 物理块池：free queue + 惰性 LRU 驱逐

`vllm/v1/core/block_pool.py`：

```python
    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)
        if self.enable_caching:
            for block in ret:
                self._maybe_evict_cached_block(block)   # 复用前才把它从前缀缓存里摘掉
                assert block.ref_cnt == 0
                block.ref_cnt += 1
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
        return ret
```

**解释**：free queue 是一个 LRU 顺序的双端队列，ref_cnt 归零的块**不立刻清哈希**，而是留在队里继续给前缀缓存用；只有真的被拿去复用时才 `_maybe_evict_cached_block`。**这就是 §3.3 说的「抢占后重算大概率命中缓存」的机制**：被抢占请求的块进了 free queue 队尾，只要队列没转一圈回来，它的哈希还在。

### 3.7 CoW 在 V1 的位置：部分前缀命中，不是 parallel sampling

`vllm/v1/core/single_type_kv_cache_manager.py`：

```python
        cow_blocks: list[KVCacheBlock] = []
        if request_id in self._partial_hit_reqs:
            # Partial hit: redirect the shared tail to a private CoW block.
            # Replacing in place keeps the length-based allocation below
            # correct; the extra block was reserved by
            # get_num_blocks_to_allocate.
            block_idx, source_block = self._partial_hit_reqs.pop(request_id)
            cow_block = self.block_pool.get_new_blocks(1)[0]
            self._apply_cow(request_id, block_idx, source_block, cow_block)
```

**解释**：论文 §4.4 的 CoW 用于 parallel sampling / beam search 的**共享 prompt 尾块**；V1 里 CoW 的触发点变了——**前缀缓存的部分命中**（`prefix_match_unit` 比物理块细，一个块只有前半截命中）时，把这个共享的尾块重定向到一份私有拷贝。机制完全一样（ref_cnt > 1 → 分新块 → 拷 → 改页表），用途换了。V1 不再在引擎层做 beam search，`n>1` 由上层 fork 成多条请求 + 前缀缓存来实现，所以论文里那套 CoW 的原始用法在 V1 主路径上退场了。

### 3.8 默认值：token 预算与 block 大小

`vllm/config/cache.py`：
```python
class CacheConfig:
    DEFAULT_BLOCK_SIZE: ClassVar[int] = 16
```
`vllm/config/scheduler.py`：
```python
    DEFAULT_MAX_NUM_BATCHED_TOKENS: ClassVar[int] = 2048
    DEFAULT_MAX_NUM_SEQS: ClassVar[int] = 128
    enable_chunked_prefill: bool = True
    long_prefill_token_threshold: int = Field(default=0, ge=0)
```
`vllm/engine/arg_utils.py` 里按显存/型号选的实际默认（节选逻辑）：

| 设备条件 | `max_num_batched_tokens`（LLM_CLASS / OPENAI_API_SERVER） | `max_num_seqs` |
|---|---|---|
| 显存 ≥ 160 GB（B200/B300） | 16384 / 16384 | 1024 |
| 显存 ≥ 70 GB 且非 A100（H100/H200） | 16384 / 8192 | 1024 |
| 其余（含 A100） | 8192 / 2048 | 256 |

代码里那条注释值得抄下来：

```python
        # NOTE(Kuntai): Setting large `max_num_batched_tokens` for A100 reduces
        # throughput, see PR #17885 for more details.
        # So here we do an extra device name check to prevent such regression.
```

**解释**：**A100 被单独挑出来不给大预算**。用 §2.1 的话解释：A100 的 $I^\*$ 只有 153–201，token 预算 16384 远超拐点，多出来的 token 只是把一步做长（TBT 变差），不再换来任何吞吐；H100 的 $I^\*=295$ 且绝对算力高得多，大预算才划算。**这是 roofline 直接写进默认配置的一个例子。**

`chunked_prefill` **默认开**，`long_prefill_token_threshold` 默认 0（不额外限制单请求 chunk）——也就是说：**今天的 vLLM 默认就是 Sarathi-Serve 的 stall-free batching**（先 running 后 waiting、统一 token 预算），只是没有按 TBT SLO 自动搜 budget。

---

## 4. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| **roofline 拐点 $I^\*$ = 295 FLOP/byte** | H100 SXM5，989 TFLOPS FP16 稠密 matmul ÷ 3.35 TB/s HBM | FA3 §3.1 脚注 + §2.2 Table 1（`papers/fa3.txt`） |
| $I^\*$ = 153 / 161 / 201 | A100 80GB SXM / 80GB PCIe / 40GB，312 TFLOPS ÷ 2039 / 1935 / 1555 GB/s | NVIDIA A100 数据手册（`a100.txt`）；比值为我算（补） |
| decode 线性层「~200 tokens 理论转 compute-bound，实测 ~500–600」 | A100，LLaMA2-70B 四卡，高 TP 度下固定开销 | Sarathi-Serve §3.2 脚注 2 |
| 「A100-80GB 上 AI > 156 即 compute-bound」 | — | DistServe App. A |
| decode per-token 成本是 prefill 的 **200× / 100× / 16.7×** | LLaMA-13B，A6000，序列长 1024，batch 1 / 2 / 18 | Sarathi §3.1 Fig. 3 |
| prefill 吞吐饱和于 **~180 tokens/ms，当 $B\times L \ge 512$** | LLaMA-13B 单层，A6000 | Sarathi §3.1 Fig. 4a |
| decode 单层饱和于 **batch 256**（序列 1024）；整模型最多塞 **18 条** | LLaMA-13B，A6000 | Sarathi §3.1 |
| **KV 有效利用率 20.4% / 26.8% / 38.2% / 96.3%** | Orca(Max) / Orca(Pow2) / Orca(Oracle) / vLLM，OPT-13B，§6.2 实验平均 | vLLM Fig. 2 |
| 三类浪费拆分：Orca(Max) 预留 13.3% / 内碎 57.3% / 外碎+其他 8.9% | 同上 | vLLM Fig. 2 |
| **OPT-13B 一个 token 的 KV = 800 KB** | $2\times5120\times40\times2$ B（K/V × hidden × 层 × FP16） | vLLM §3 |
| OPT-13B 单 A100-40GB：权重 26 GB，KV 12 GB，**15.7K 个 slot** | vLLM Table 1 | vLLM Table 1 |
| **$B_{\max}\approx 31$ vs $I^\*=201$（差 6.5×）** | 上两行 + ShareGPT 均长 161.3+338.0 | 补（我算） |
| vLLM 吞吐 **1.7–2.7× 于 Orca(Oracle)、2.7–8× 于 Orca(Max)、最高 22× 于 FasterTransformer** | ShareGPT，OPT-13B/66B/175B，同延迟下的最大请求率 | vLLM §6.2 |
| **共享省显存：parallel sampling 6.09/8.53/9.79%（2/4/6 样本），beam search 37.56/53.13/55.16%（宽 2/4/6）** | OPT-13B，Alpaca | vLLM §6.3 Fig. 15 |
| 同实验 ShareGPT：parallel 16.2–30.5%，beam 44.3–66.3% | | vLLM §6.3 |
| 共享前缀：**1.67×（1-shot，80 token 前缀）/ 3.58×（5-shot，341 token）** 于 Orca(Oracle) | LLaMA-13B，WMT16 En→De | vLLM §6.4 Fig. 16 |
| **注意力 kernel 比 FasterTransformer 慢 20–26%** | 分页的 block table 访问 + 分支 + 变长 | vLLM §7.1 Fig. 18a |
| **block 16 是默认**；ShareGPT 上 16–128 都好，Alpaca 上 >32 明显变差 | OPT-13B，固定请求率 | vLLM §7.2 Fig. 18b + `CacheConfig.DEFAULT_BLOCK_SIZE` |
| **recompute 开销从不超过 swap 延迟的 20%**；块 16–64 时两者端到端相当 | OPT-13B / ShareGPT，同请求率 | vLLM §7.3 Fig. 19 |
| **Orca 36.9×** | **175B 模型、16×A100-40GB、合成 trace（输入 $U(32,512)$、生成 $U(1,128)$、Poisson 到达）、在中位归一化延迟 190 ms/token 这一点上：FT 0.185 req/s vs Orca 6.81 req/s** | Orca §6.2 |
| Orca 引擎（不含调度器）在 175B 上比 FT 快最多 **47%**（关掉流水线） | 归因于控制/数据平面分离 | Orca §6.1 Fig. 9c |
| **朴素混批的 TBT 最高涨 28.3×** | Mistral-7B 单 A100 token budget 256；LLaMA2-70B 四卡 budget 512 | Sarathi-Serve §4.2 Fig. 9 |
| **chunk 257 比 256 慢 32%**（tile quantization） | — | Sarathi-Serve §4.3 |
| chunked prefill 的 prefill 开销：**chunk 512 ≤ ~25%，chunk 2048 ≈ 0** | Yi-34B TP-2，prompt 2K/4K/8K | Sarathi-Serve §5.4.1 Fig. 14 |
| chunk 64 → attention 慢 3×、整体 prefill 慢 5×；chunk 256/512 → 端到端 prefill 损失 ≤20% / ≤10% | LLaMA-13B，A6000 | Sarathi §5.4 Fig. 13 |
| prefill-only batch 里 **linear 224.8 ms vs attention 10 ms**（attention 占 4.3%） | LLaMA-13B，A6000，batch 4，prompt 1024 | Sarathi Table 2 |
| decode-maximal batching 把 decode per-token 从 12.49 ms 降到 **1.2 ms**（10×） | 同上，混批 = 1021 prefill token + 3 decode | Sarathi Table 2 |
| **Sarathi-Serve capacity：严格 SLO 下 4.0× 于 Orca、3.7× 于 vLLM**（Yi-34B, openchat_sharegpt4） | 两张 A100 | Sarathi-Serve §5.1 |
| PP 部署下 **6.3× 于 Orca、4.3× 于 vLLM**（LLaMA2-70B）；Falcon-180B 5.6× | 两节点各 4×A100，100 Gbps 以太 | Sarathi-Serve §5.1 Fig. 11 |
| token budget 取值：**严格 SLO 512，宽松 SLO 2048**（LLaMA2-70B 宽松档 1536） | 全部实验 | Sarathi-Serve §5.1 |
| Sarathi 把 PP 的中位气泡时间降 **6.29×**，端到端 1.91×（vs 基线 TP-PP） | GPT-3，模拟 10K 请求，chunk 256 | Sarathi §5.3 |
| **DistServe goodput 例子：合并 1.6 rps/GPU → 2P+1D 得 3.3 rps/GPU（2.1×）** | 13B，输入 512 / 输出 64，A100 | DistServe §1 Fig. 1 |
| **OPT-66B 512-token 请求的 KV ≈ 1.13 GB**（= 1.125 GiB，验算通过）；10 rps 需 90 Gbps | FP16，$L=64$，$d=9216$ MHA | DistServe §3.3 + 补（我验算） |
| 逐层重叠所需带宽 **143 Gbps**（OPT-66B + H100，MHA）；GQA-8 下 ~18 Gbps | 与 prompt 长度无关 | 补（我推，公式见 §2.6.4） |
| KV 传输 **< 总延迟 0.1%，95% 请求 < 30 ms** | 175B，32×A100-80GB，跨节点 25 Gbps，**且按 PP stage 亲和放置** | DistServe §6 |
| 串行传输 → 第二 token 延迟 +64%、E2E +3%；逐层 → +16.5% / +0.8%；逐层固定成本 8 ms(A100) / 5 ms(H100) | 2×DGX-A100 200 Gbps / 2×DGX-H100 400 Gbps，vLLM+MSCCL++ | Splitwise §IV |
| **prompt < 512 token（H100）用串行传输，否则用逐层** | 经验规则 | Splitwise §IV |
| prefill/decode 最优并行度不同：13B (2,1)/(1,1)，66B (4,1)/(2,2)，175B (3,3)/(4,3) | (TP, PP)，A100-80GB 集群 | DistServe Table 3 |
| A100→H100：算力 3.43×，带宽仅 1.64×，容量不变 | Table I（**算力那一列是 FP64 Tensor Core 口径**，见 §8） | Splitwise Table I |
| Splitwise-AA 等功耗等成本下吞吐 **2.15×**；HA 1.18× 且成本低 10% | conversation trace，vs Baseline-A100 | Splitwise §VI |
| Mooncake trace：平均输入 **7590**、输出 **182**（比 ≈ 720:1）；LRU 命中率 0.30→0.51 | 1 小时 23,608 条真实请求 | Mooncake §2 |
| **$\alpha = \mathbb E[\min(p,q)]$**（接受率的闭式） | — | Leviathan Cor. 3.6 |
| **$\mathbb E[\text{tokens}] = (1-\alpha^{\gamma+1})/(1-\alpha)$**，$\gamma\to\infty$ 上限 $1/(1-\alpha)$ | i.i.d. 假设 | Leviathan Eq. (1) |
| 加速 $=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$，有收益当 $\alpha>c$，下界 $\frac{1+\alpha}{1+c}$ | — | Leviathan Thm. 3.8 + Cor. 3.9 |
| 实测 $\alpha$：T5-XXL / T5-small **0.75(T=0) / 0.62(T=1)**；T5-large 0.82 / 0.71；bigram 0.20 / 0.19；unigram 0.08 / 0.07 | EnDe 翻译，10K token 上估计 | Leviathan Table 3 |
| 实测加速：EnDe **3.4×**（T5-small, γ=7, T=0）/ 2.6×（T=1）；CNNDM 3.1× / 2.3× | T5-XXL 11B，batch 1，单 TPU-v4 | Leviathan Table 2 |
| 理论 vs 实测：EnDe/T5-small/T=0，$c=0.02$，预测 3.2× 实测 3.4×；T5-large $c=0.11$ 预测 2.5× 实测 1.7× | — | Leviathan App. A.3 Table 4 |
| Chinchilla 70B：SpS **1.92–2.46×**，draft 1.8 ms/token vs target 14.1 ms/token（$c\approx0.13$） | batch 1，K=4，16 TPU v4 | Chen 2302.01318 Table 1 |
| **投机解码盈亏平衡线 $B\cdot N = \tau I^\*$** | BF16 权重，只算线性层，忽略 draft 开销 | 补（我推，§2.5.5） |
| Medusa：**batch > 32 加速下降甚至为负**（**模拟**，非实测） | Llama-7B 单简化 block，seq 1024，A100-80GB-PCIe（1935 GB/s, 312 TFLOP/s） | Medusa App. G.3 Fig. 22 |
| Medusa 树把注意力的 operational intensity 提高 **41×**、FLOP/s 提高 44× | Llama-33B，A100-80GB-PCIe，batch 16，seq 1024，64 候选 | Medusa App. G.2 Table 6 |
| EAGLE-3 吞吐比（相对无投机，H100 单卡 LLaMA 3.1 8B，SGLang v0.4.4）：batch 2/8/16/32/64 → EAGLE 1.40/1.23/1.02/0.94/0.99；EAGLE-3 1.81/1.62/1.48/1.32/1.38 | | EAGLE-3 §5 |
| EAGLE batch 1→4：Vicuna-7B 2.90→2.76×，LLaMA2-70B **3.01→2.40×** | MT-bench, T=0 | EAGLE Table 7 |

---

## 5. 常见误解与澄清

1. **「Orca 提出了 continuous batching」** —— Orca 论文里**没有出现过 "continuous batching" 这个词**，它自己叫 **iteration-level scheduling**。"continuous batching" 是后来（主要是 Anyscale 的博客）流行起来的叫法。写作时可以说「即现在通称的 continuous batching」，但不要把这个词安到论文里。

2. **「continuous batching 解决了 KV cache 碎片」** —— 没有。Orca Algorithm 1 行 23–26 仍然**按 `max_tokens` 一次性预留 KV 槽**。vLLM 论文正因此把 Orca 拆成 Max/Pow2/Oracle 三个 baseline 来量化这个预留的代价（有效率 20.4%/26.8%/38.2%）。**Orca 解决计算浪费，PagedAttention 解决显存浪费，两件不同的事。**

3. **「即使预知输出长度也能避免大部分浪费」** —— Orca(Oracle) 完全预知长度，有效率仍只有 **38.2%**，因为 reservation（25.2%）和外部碎片（36.6%）跟「知不知道长度」无关。**只有按需分配能解决预留。**

4. **「PagedAttention 省显存」** —— 它不让 KV cache 少一个字节，它把**浪费**从 60–80% 压到 <4%，从而把 batch 撑大。收益指标是**吞吐**，不是显存占用。

5. **「block 越小越好」** —— 太小则 kernel 并行度不足（vLLM §4.3）、swap 传输碎（§7.3）；太大则内部碎片和共享概率变差。默认 16 是折中；Alpaca 那种短序列上 >32 就明显变差，因为**序列比块还短**。

6. **「vLLM 抢占用 swap」** —— 论文 §4.5 写了 swap 和 recompute 两种，但**本地 V1 checkout 的 `vllm/v1/` 里根本没有 swap 路径**（grep `swap_in`/`swap_out` 零命中），`_preempt_request` 只做 free + `num_computed_tokens = 0`。论文自己也说 recompute 开销从不超过 swap 的 20%；加上前缀缓存之后重算大概率部分命中，swap 的优势就没了。

7. **「chunked prefill 因为要 $O(N^2)$ 地重读 KV 所以很贵」** —— 三层澄清：(a) $O(N^2)$ 数的是**块次**不是字节，字节上是 $(N+1)/2$ 倍，线性；(b) **因果 FlashAttention 的整条 prefill 本来就按 Q tile 重读 KV tile**，chunk 不小于 kernel tile 时，tile 级的读量在分块前后相同（补，见 §8 待验证）；(c) 用算术强度直接判：chunk 的注意力 $\mathrm{AI} = c\cdot g$，**与它在 prompt 里多靠后无关**，chunk 512 在 MHA 下就已经 compute-bound。Sarathi-Serve §4.3 的原话是「even at small chunk sizes attention prefill operation is compute bound operation」，实测 chunk 2048 时开销≈0——如果 2.5 倍的额外 HBM 流量是真的，这不可能。

8. **两篇奠基论文的 $p$/$q$ 记号完全相反** —— Leviathan 2211.17192：$p$ = **target**、$q$ = **draft**；Chen 2302.01318：$q$ = **target**、$p$ = **draft**。接受规则分别写成 $\min(1, p/q)$ 和 $\min(1, q/p)$，看起来相反其实是同一条。抄公式前先确认记号。

9. **「投机解码就是拒绝采样」** —— 不是。Leviathan App. A.2 明确对比：经典拒绝采样要 $M=\max_x p/q$，期望接受概率 $\mathbb E_{x\sim q}\frac{p(x)}{Mq(x)} = \sum_x p(x)\min_{x'}\frac{q(x')}{p(x')} \le \sum_x\min(p,q) = \alpha$，**可能低得多**。投机采样是「modified rejection sampling」，专门为了让接受率取到 $\sum\min(p,q)$ 这个上界。

10. **「投机解码是无损的」** —— 用**精确接受规则**时是无损的（Leviathan App. A.1 / Chen Thm. 1，对任意 draft 模型都成立，不需要 draft 有多好）。但 **Medusa 的 typical acceptance 明确放弃了精确拒绝采样**（§2.3.1：温度高时拒绝采样效率下降；draft 和 target 独立采样，即使分布一致也可能拒绝），接受准则改成 $p_{\text{orig}}(x) > \min(\epsilon,\ \delta e^{-H(p_{\text{orig}})})$，**分布不再保证一致**（$\epsilon$ 越大质量越好、加速越低）。说「无损」时要说清是哪种接受规则。

11. **「投机解码提高吞吐」** —— 它提高的是**低 batch 下的单请求延迟**。$BN > \tau I^\*$ 之后就是净亏（§2.5.5），EAGLE 在 H100 上 batch 32 时吞吐比只有 0.94。**它和 continuous batching 抢同一块免费算力。**

12. **「decode 是 memory-bound」要分层说** —— 线性层的 $\mathrm{AI} = T$，**可以靠 batch 推高**；注意力的 $\mathrm{AI} = g$（GQA 组大小），**batch 推不动**。长上下文 + 大 batch 时瓶颈会从「读权重」搬到「读 KV」，这时 continuous batching 的边际收益消失。DeepSeek 的 MLA、Kimi 的 KDA 做的都是把这一项压下去（见 `deepseek-v4-01-kv-compression.mdx`、`kimi-k3-01-kda-recurrence.mdx`）。Mooncake §7 也把「decode 阶段把注意力和线性算子分离」列为 future work，理由正是「注意力的 AI 只与头数/KV 头数之比成正比」。

13. **「36.9×」是普遍结论** —— 它的全部条件是：**175B 模型、16×A100-40GB、2 段 PP × 8 路 TP、合成 trace（输入 $U(32,512)$、生成 $U(1,128)$、Poisson 到达、模型永不吐 `<EOS>`）、与 FasterTransformer 比、在中位归一化延迟 190 ms/token 这一个点上**（FT 0.185 req/s vs Orca 6.81 req/s）。Orca 自己的对照实验（Fig. 11，同构请求 trace）里，FT 的表现好很多——**这个 36.9× 里有很大一部分来自「请求异构」这个前提**。

14. **「PD 分离总是更好」** —— DistServe 的「KV 传输 < 0.1% 总延迟」有前提：Algorithm 2 把 prefill 和 decode 的同一 PP stage 放同一节点、跨实例走 NVLink。Sarathi-Serve §6 指出分离**浪费了 prefill 实例的显存容量**（只有 decode 侧存 KV）。Mooncake §5 的实践判据是：**能不分块且不破坏 TBT SLO 时才内联，否则分离。**

15. **Splitwise Table I 的「TFLOPs 19.5 vs 66.9」不是 BF16** —— 那是 **FP64 Tensor Core** 口径（A100 19.5、H100 ~67）。论文没说明。用它算出的「compute grew 3.43×」在 BF16 口径下是 989/312 = **3.17×**，结论方向一样但数不同。

16. **推理里的 "recompute" 和训练里的「激活重算」不是一回事** —— 训练的重算（`refs/activation-recompute.md`）是**前向不存中间激活、反向时重算**，换的是显存；推理的 recompute 是**抢占后把 KV 重新 prefill 一遍**，换的是「不必往 CPU 搬」。同名不同物。

---

## 6. 与本专栏其他文章的接口

### 6.1 已经讲过、本文只需引用（不重复推导）

| 概念 | 在哪篇 | 本文在哪里用到、怎么引 |
|---|---|---|
| 前缀缓存按**块哈希**（哈希覆盖本块 + 前面所有块）、粒度与物理块的关系 | [推理服务的缓存与调度](/2026/09/05/llm-serving-cache/) | §2.3.5 提 `prefix_match_unit`、§3.4 提 `get_computed_blocks` 时链过去，**不重讲块哈希机制** |
| KV 池的三层存储、write-through vs write-back、驱逐与预取 | 同上 | §2.3.4 讲 swap vs recompute 时点一句「往 CPU 搬的另一条路是把它做成 KV 池，见那篇」，不展开 |
| 集群缓存亲和、一致性哈希主备、按类别分预算的准入 | 同上 | §2.6.5 讲 DistServe 的集中控制器时，说明「集群层的路由是另一篇的题目」 |
| **miss 比 hit 贵两个数量级**（400K 前缀 + 4K 增量） | 同上 | §2.6.4 说明为什么长上下文下 KV 传输占比反而下降时可以对照 |
| 每参数 16 字节、ZeRO 三级 | [数据并行与 ZeRO](/2026/09/05/llm-dp-zero/) | 本文不用（推理没有优化器状态和梯度），但 §2.1 推论 B 里可以点一句「推理的账本只有权重 + KV cache + 激活三行」 |
| 五类显存、激活公式 $a\cdot S\cdot \frac1P\cdot n_{\text{在途}}$、重算/量化/offload 三种货币 | [显存账本](/2026/09/05/llm-memory-ledger/) | **本文是它的推理版**：训练账本的「激活」那一行在推理里换成「KV cache」，同样是唯一随长度增长的一项，同样有「搬走一行付一种货币」的结构（swap→PCIe、recompute→FLOPs、量化→精度）。写作时应该显式做这个对照并链回去 |
| 六种并行、五个集合操作的通信量、device mesh | [并行策略总览](/2026/09/05/llm-parallel-overview/) | §2.6.2 讲 TP vs PP 的 M/D/1 时直接引用它的通信量表；§2.5.4 讲 all-reduce latency-bound 时引用 |
| 气泡占比 $(P-1)/(m+P-1)$、1F1B 在途激活 $P-r$ | [流水线并行](/2026/09/05/llm-pipeline-1f1b/) | §2.4.2 讲「chunk 让 micro-batch 等长从而减少推理流水线气泡」时引用，**但必须说明推理的气泡来源不同**：训练的气泡来自灌满/排空，推理（Orca 式迭代级 PP）的气泡来自**各批执行时间不均**（Sarathi §3.2 Fig. 5、Sarathi-Serve Fig. 8），所以解法也不同（等长的 chunk 而不是更多 micro-batch） |
| FlashAttention 的 IO 复杂度 $\Theta(N^2d^2/M)$、tile 大小由 SRAM 决定、按 Q tile 外循环 | `refs/flash-attention.md` §2.3–2.4 | §2.4.3(b) 反驳 $O(N^2)$ 批评时的**核心依据** |
| 训练的激活重算 | `refs/activation-recompute.md` | §5 第 16 条的对照 |
| 投机解码四篇的逐页摘录 | `refs/partial-speculative-decoding.md` | §2.5 只做推导整合，摘录不搬 |
| PD 三篇的逐页摘录 | `refs/partial-pd-disaggregation.md` | §2.6 只做推导整合与验算，摘录不搬 |

### 6.2 属于具体模型、留给模型连载（本文只做通用部分并链过去）

| 内容 | 归属 |
|---|---|
| K3 的统一分页布局（KDA 状态与 MLA KV 同一个页池）、混合架构下 512-token 的哈希粒度、KDA 状态在投机解码下的**回放式回滚** | [K3 第 7 篇](/2026/09/05/kimi-k3-07-systems/)（已发）。本文 §2.3.5 讲 block 大小时点一句「混合架构会把这个参数拉到 1024–6144，见那篇」 |
| K3 的 MTP draft 用 **LK 损失**（= 接受率 $\sum\min(p,q)$ 的负对数）训练 | [K3 第 6 篇](/2026/09/05/kimi-k3-06-vision-and-parts/)（已发）。**本文 §2.5.2 的 Cor. 3.6 正是那句话的出处**，两边应该互指 |
| K3 的 RL rollout 显存三态、缓存亲和的一致性哈希 | [K3 第 10 篇](/2026/09/05/kimi-k3-10-rl-serving/)（已发） |
| V4 的「状态 cache + 经典 cache」两类条目、块大小必须是 $\mathrm{lcm}(m,m')$ 的倍数、磁盘前缀缓存里压缩条目好存滑窗 KV 难存 | [V4 第 7 篇](/2026/09/05/deepseek-v4-07-systems/)（已发）。本文 §2.3.2 讲「PagedAttention 假设所有层的 KV 长一样」时链过去做反例 |
| MLA / GQA / KDA 怎么把 $d_{kv}$ 压下来 | `deepseek-v4-01-kv-compression.mdx`、`kimi-k3-01/03`。本文只用结论 $\mathrm{AI}_{\text{attn}} = g$ |

### 6.3 本文明确**不**讲、留给后续文章

- **KV cache 量化/压缩**（KIVI、KV 低秩、H2O 一类的淘汰）：是 §2.1 里「把 $\mathrm{AI}_{\text{attn}}$ 抬高 / 把 $B_{\max}$ 抬高」的第三条路，独立成篇。
- **权重量化**（GPTQ / AWQ / SmoothQuant / FP8）：它改的是 $b_w$，直接把 $\mathrm{AI}_{\text{linear}} = 2T/b_w$ 里的分母减半，属于「roofline 的另一个坐标」，独立成篇。scratchpad 里有 `gptq/`、`llm-awq/`、`smoothquant/`、`KIVI/` 的代码。
- **集群调度与准入**（Mooncake 的 KVCache-centric 调度、early rejection、Splitwise 的三池 + JSQ）：归 [推理服务的缓存与调度](/2026/09/05/llm-serving-cache/) 的续篇。本文只取 Mooncake §5 里「为什么有 chunked prefill 还要分离」那一段。
- **draft 模型怎么训**（Medusa 的两阶段 + 自蒸馏、EAGLE 的特征级自回归、EAGLE-3 的 training-time test）：`refs/partial-speculative-decoding.md` 里有全部摘录，但那是「模型侧」的题目，本文只用它们的**接受长度和 batch 曲线**。
- **PD 分离的容错与弹性**（DistServe 明说没做抢占和容错）。

---

## 7. 图的建议

### 图 1（主图）：一条 roofline，四种技术都是「把工作点沿横轴推」

- **横轴**：这一步送进模型的 token 总数 $T$（对数轴，1 到 16384）。**纵轴**：达到的 FLOP/s（对数轴）。
- 画出 roofline 的两段：斜线段（$\text{FLOP/s} = T\times\mathrm{BW}/b_w$）和水平段（峰值 FLOPS），拐点竖一条虚线标 **$T = 295$（H100）**，旁边淡一点标 A100 的 153/201。
- 在斜线段上打点：
  - $T=1$：decode，batch 1；
  - $T=31$：decode，OPT-13B 单 A100-40GB 显存打满时的实际 batch（标注「显存墙」，这是全图最重要的一个标注）；
  - $T=512$、$T=2048$：vLLM 的典型 token budget，落在水平段上。
- 用**四个箭头**表示四种技术，都从某个点出发沿横轴向右：
  1. **continuous batching**：$1\to31$ 的箭头，箭头被一堵墙挡住，墙上写「KV cache 显存」；
  2. **PagedAttention**：把这堵墙**往右推**（画成墙的位移，从 Orca(Max) 的位置推到 vLLM 的位置，比例 96.3/20.4 ≈ 4.7×）；
  3. **chunked prefill**：从 $T=B$ 出发，加一段长度 $c$ 的箭头（$B + c$），标「piggyback，$c$ 由 TBT SLO 定」；
  4. **投机解码**：从 $T=B$ 出发拉长到 $B\cdot N$，标盈亏平衡线 $BN=\tau I^\*$（在图上就是拐点右侧 $\tau$ 倍的位置）。
- 右下角一个小插图：**PD 分离**画成把 prefill 的点（$T\sim10^3$，在水平段）和 decode 的点（$T\sim10^1$，在斜线段）拆到两台机器上。
- **这张图要表达的机制**：四种技术是同一个自由度上的四种操作，它们的收益上界都由同一条 roofline 决定，它们之间的冲突（chunked prefill vs 投机解码抢同一段横轴）在图上是直观的。

### 图 2：PagedAttention 的三类浪费 → 块表

分左右两半，**同样的两个请求**（A：max 2048、prompt 7；B：max 512、prompt 3，抄 vLLM Fig. 3 的设定）。

- **左半（老办法）**：两条按 max 长度预分配的长条。A 的条子上分段染色并标注：7 格「有效」、2 格「reserved」、**2038 格「internal fragmentation」**；B：3 / 1 / 507。两条之间留一段不规则空隙标「external fragmentation」。左下角配一个 100% 的堆叠条，写上 Fig. 2 的四个数（20.4 / 13.3 / 57.3 / 8.9）。
- **右半（分页）**：同样两个请求，逻辑块（每块 4 格，为了画得下；真实是 16）→ block table（物理块号 + #filled）→ 物理块池（乱序、交错）。用箭头显示 A 的逻辑块 0/1 指向物理块 7/1。标注「每请求最多浪费 1 块」，右下角配 96.3% 的条。
- **可选第三层**：在物理块池下面画 CoW：两个采样共享物理块 7/1（ref_cnt=2），其中一个要写最后一块时分出物理块 3。
- **要表达的机制**：三类浪费**各由分页的一个性质消灭**——外部碎片被「所有块等大」消灭，内部碎片被「小块 + 按需」压到 ≤1 块，预留被「不再按 max 分配」消灭。

### 图 3：四种调度的时间线（抄 Sarathi-Serve Fig. 7 的结构，加一行 PD 分离）

四条（或五条）横向泳道，同一组请求 A、B 在 decode，C、D 中途到达：

1. **FasterTransformer（请求级）**：`Ad,Bd` 重复到 A、B 都退出，然后才 `Cp,Dp`。右侧标：TBT 平坦 ✓，吞吐低 ✗，C/D 的 TTFT 极长 ✗。
2. **vLLM V0（迭代级，prefill 优先）**：`Ad,Bd` → **`Cp,Dp`（一个长块）** → `Ad,Bd,Cd,Dd`。在那个长块下面画一条粗的红色「generation stall」标注，标 28.3×。
3. **Orca（迭代级 + 混批）**：`Ad,Bd` → `Cp,Dp,Ad,Bd`（还是一个长块，因为整条 prefill 在里面）。标：混批了也没用。
4. **Sarathi-Serve（stall-free）**：`Ad,Bd` → `Ad,Bd,Cp1` → `Ad,Bd,Cp2` → `Bd,Cd,Dp1` → …。每个格子高度画成正比于 token 数，视觉上**每格等高**——这就是「uniform compute batch」。右侧标 TBT 平坦 ✓ 且 batch 大 ✓。
5. **PD 分离（两条泳道）**：上排 prefill 机只有 `Cp`、`Dp`；下排 decode 机只有 `Ad,Bd,Cd,Dd`；中间画**逐层的 KV 传输箭头**（第 $l$ 层算完就发，与第 $l+1$ 层计算重叠），标 143 Gbps（MHA）/ 18 Gbps（GQA-8）。
- 每行右侧统一放两个小条形图：TTFT 分布和 TBT 分布的形状（长尾 vs 平坦）。
- **要表达的机制**：TBT 尖峰的来源是「一步的执行时间」，而一步的执行时间由这一步的 token 数决定（回到图 1 的横轴）。四种调度是对「怎么控制每一步的 token 数」的四种回答。

---

## 8. 待确认 / 没查到的点

**我自己推的、需要验证的：**

1. **「因果 FlashAttention 下 chunked prefill 不额外增加 tile 级 KV 读量」**（§2.4.3(b)）是我的分析，**没有在任何一手资料里找到对应的论证**。Sarathi-Serve §4.3 只断言「even at small chunk sizes attention prefill operation is compute bound」，没给理由。验证方法：用 Nsight Compute 数「8K prompt 整条 prefill」和「切成 4×2048」两种情况下 attention kernel 的 `dram__bytes_read` 总和。如果我的分析对，两者应该接近；如果 DistServe 对，后者应该多 2.5 倍。**动笔前应该做一次这个实测**，因为这是全文唯一一处我直接反驳一手资料的地方。
2. **投机解码盈亏平衡线 $BN=\tau I^\*$**（§2.5.5）只考虑线性层、忽略 draft 开销和注意力（注意力的 AI 会随 $N$ 变好，所以真实的平衡点应该比这个公式更靠右）。用它反推 Medusa 的 batch>32 得到 $N\approx18$ 而不是 64，说明 Medusa Fig. 22 的模拟里每个 batch 用的候选数不是固定 64——**论文没写清楚每条曲线用了多少候选**。
3. **逐层重叠所需带宽 143 Gbps**（§2.6.4）假设了 dense transformer 每层 $12d^2$ 参数、纯 FLOPs 上界、无通信。MoE 模型的每层激活参数少得多而 KV 一样，所以需要的带宽会**高得多**（$\Psi_{\text{active}}$ 变小，分母变小）。没算 MoE 的情形。
4. **$B_{\max}\approx31$ 的算法**（§2.1 推论 B）用的是「平均序列长度」，实际调度器是按当前实际长度动态分配的，所以真实的并发数会随时间波动、且比这个数大（短请求多时）。这个数应该当数量级用。

**一手资料里确实没有的：**

5. **DistServe Fig. 1 那个 goodput 例子的 SLO 数值**没给（正文只说「满足 SLO」）。
6. **DistServe 的 M/D/1 只推了 2 路**（Eq. 2、Eq. 3），没有一般 $M$ 路 PP / $K$ 路 TP 的公式。补一般式需要 M/D/1 的服务时间变成 $D/M$（PP）或 $D/K(M)$（TP，且 $K$ 是 $M$ 的非线性函数），论文没做。
7. **DistServe 明说没有实现抢占和容错。**
8. **Splitwise 没给每 token 的 KV 大小**（只说与 prompt 长度成正比）、没给带宽利用率百分比、摘要里的 **2.35×** 在 §VI 正文里找不到对应图（正文是 2.15×）。
9. **Mooncake 的 Chunked Pipeline Parallelism 里每组的节点数 $X$ 论文没给**；每 token KVCache 大小、VRAM 节省百分比、绝对吞吐、decode batch 大小都没给。
10. **Orca 没给 selective batching 里 Split/Merge 本身的开销数字**（只给了引擎整体和 FT 的对比）。
11. **Chen 2302.01318 没给接受率的数值**（只有 Figure 1 的曲线）。
12. **EAGLE-3 的 vLLM 实验里 GPU 型号在论文里自相矛盾**（一处 A100 一处 3090）。
13. **Medusa 没给评测用的 GPU 型号**（只有 App. G 的 roofline 分析说 A100-80GB-PCIe）。

**硬件常数的口径问题：**

14. **H100 SXM5 的 989 TFLOPS / 3.35 TB/s 来自 FA3 论文正文与 Table 1，不是 NVIDIA 数据手册**。本地的 `h100.pdf` 抓成了 NVIDIA 官网的导航页，没有规格表（`h100.txt` 里全是菜单）。A100 的数来自本地的官方数据手册 `a100.pdf`（Jun21 版）。写作时如果要引 H100 规格，最好补一份官方数据手册。
15. **Splitwise Table I 的算力列是 FP64 Tensor Core 口径**（A100 19.5 / H100 66.9），论文没说明。它的「compute grew 3.43×」在 BF16 口径下是 3.17×。
16. **没有 A6000 的官方规格表**，所以没有算 Sarathi 那批实验（A6000）的 ridge point，只引用了他们自己测的饱和点。

**代码版本：**

17. **本地 vLLM checkout（commit `7985444`，2026-09-05）包含一些上游正式发布里未必有的东西**：`CacheConfig.prefix_match_unit`、`mamba_cache_mode`、`SchedulerConfig.max_num_scheduled_tokens`（与 `max_num_batched_tokens` 分离）、HY V4 的 Triton kernel。§3 引用的调度主干（token 预算、`num_new_tokens` 的三重 min、`allocate_slots` → 抢占）是稳定的，但**字段名和行为可能与读者手上的版本不同**，写作时应该注明 commit。
18. **vLLM V1 是从哪个版本开始移除 swap 抢占的没查**（只确认了当前 checkout 里 `vllm/v1/` 无 swap 路径，而 V0 的 `vllm/core/` 里可能还有）。
19. **`long_prefill_token_threshold` 的默认是 0（不限）**，也就是说 vLLM 默认不限制单条请求单步的 chunk 大小，只受全局 `max_num_batched_tokens` 约束——这和 Sarathi-Serve「每个 chunk 近似等大」的描述有细微差别（vLLM 里第一个 chunk 可能吃掉几乎整个预算）。没查清这个差别对 TBT 的实际影响。
