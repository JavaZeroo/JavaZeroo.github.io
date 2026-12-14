# FlashAttention 的推导：online softmax、分块 IO 复杂度、反向重算 P、FA1→FA2→FA3

> 一手资料精读笔记，供后续写作用。所有公式/结论都标出处：论文用「论文简称 §节 / Alg. / Thm. / Eq.」，代码用「仓库 路径:行号 函数名」。自己补的推导标「补」。
> 本地缓存：论文 ar5iv 渲染文本在 scratchpad `papers/*.txt`，代码在 scratchpad `flash-attention/`（commit ce088ab9）和 `triton/`（commit 1665fa9a）。

## 0. 一句话：这篇要解决什么问题

标准 attention 把 $N\times N$ 的 $\mathbf S=\mathbf Q\mathbf K^\top$ 和 $\mathbf P=\mathrm{softmax}(\mathbf S)$ 写进 HBM 再读回来，而 softmax 这类逐行归约算子是访存受限的，所以 attention 的墙钟时间由 $O(N^2)$ 的 HBM 读写决定，而不是由 $O(N^2 d)$ 的 FLOPs 决定（FA1 §2.1–2.2）。FlashAttention 用 online softmax 把 softmax 拆成可以按 KV 块累加的三元组 $(m,\ell,\mathbf O)$，于是 $\mathbf S,\mathbf P$ 永远只以 $B_r\times B_c$ 的 tile 存在于 SRAM/寄存器，HBM 访问从 $\Theta(Nd+N^2)$ 降到 $\Theta(N^2d^2/M)$（FA1 Thm. 2），反向不存 $\mathbf P$ 而是从保存的 $\mathbf O$ 和 logsumexp $L$ 重算（FA1 §3.1, App. B.4；FA2 §3.1.1）。FA2 和 FA3 不改 IO 复杂度，改的是「同样的 HBM 流量下如何把 Tensor Core 喂满」：FA2 减非矩阵乘 FLOPs、换并行维度、换 warp 划分（FA2 §3）；FA3 用 Hopper 的异步（TMA、WGMMA、warp specialization、pingpong）把 softmax 藏在 GEMM 后面，并加 FP8 的块量化（FA3 §3）。

## 1. 一手资料清单

| 资料 | URL / 版本 | 读了哪些部分 |
|---|---|---|
| Milakov & Gimelshein 2018, *Online normalizer calculation for softmax* | arXiv 1805.02867（ar5iv HTML 渲染全文） | 全文：§2 Alg. 1–2，§3 Alg. 3 + Thm. 1 归纳证明 + 有界性，§3.1 Eq. (3)(4) 并行归约算子，§4 Alg. 4 与 top-k 融合，§5 V100 基准 |
| Rabe & Staats 2021, *Self-attention Does Not Need $O(n^2)$ Memory* | arXiv 2112.05682（ar5iv 全文） | 全文：§2 Eq. (1) lazy softmax + $O(1)$ 内存，§3 数值稳定的 $(v^*,s^*,m^*)$ 递推，§4 Fig. 1 JAX 代码（`_query_chunk_attention`, `jax.checkpoint`），§5 Table 2/3 TPUv3 数字，§6 与 Jang 2019、Dao 2022 的关系 |
| Dao, Fu, Ermon, Rudra, Ré 2022, *FlashAttention* (FA1) | arXiv 2205.14135（ar5iv 全文，5202 行） | §2.1 硬件数字，§2.2 Alg. 0，§3.1 Alg. 1 + softmax 分解式，Thm. 1，§3.2 Thm. 2 / Prop. 3 / Fig. 2 表，§3.3 Prop. 4，§4.3，§5，App. B.1–B.5（Alg. 2/3/4，Thm. 5，与 Rabe & Staats 的比较），App. C 全部证明，App. E.5 |
| Dao 2023, *FlashAttention-2* (FA2) | arXiv 2307.08691（ar5iv 全文，1185 行） | 全文：§2.1 312 vs 19.5 TFLOPs，§2.3 online softmax 两块推导，§3.1.1 两处 tweak + Alg. 1 + causal，§3.1.2 Alg. 2，§3.2 并行，§3.3 warp 划分 + block size，§4 数字，Table 1 |
| Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao 2024, *FlashAttention-3* (FA3) | arXiv 2407.08608（ar5iv 全文，1997 行） | 全文：§2.2 Table 1 + WGMMA/TMA/setmaxnreg/FP8 k-major，§3.1 Alg. 1 + pingpong（含 989 vs 3.9 TFLOPs 脚注），§3.2 Alg. 2 两级流水 + 寄存器代价，§3.3 FP8 布局/块量化/incoherent processing，§4 Fig. 5–7 结论 + Table 2 消融 + Table 3 误差，App. B.1 Alg. 3 反向 warp specialization，B.2 SASS，B.3 三级流水，App. C |
| 代码：Dao-AILab/flash-attention | commit `ce088ab9ce0fc0434dcd8afa0a791da9fcc3a820`（2026-08-27，`git clone --depth 1`） | `flash_attn/flash_attn_triton.py`（`_fwd_kernel`, `_bwd_preprocess_do_o_dot`, `_bwd_kernel_one_col_block`）；`flash_attn/flash_attn_interface.py`（`FlashAttnQKVPackedFunc` 等 `save_for_backward`）；`hopper/flash_attn_interface.py`；`csrc/flash_attn/src/softmax.h`（`Softmax::softmax_rescale_o`, `normalize_softmax_lse`）；`csrc/flash_attn/src/flash_fwd_kernel.h`（causal 的 `n_block_max`）；`csrc/flash_attn/src/flash_bwd_kernel.h`、`flash_bwd_launch_template.h`（grid、`dq_accum`、`convert_dQ`）；`csrc/flash_attn/src/flash_fwd_launch_template.h`、`kernel_traits.h`（tile/warp 配置）；`csrc/flash_attn/flash_api.cpp`（`softmax_lse` 形状/dtype）；`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`、`hopper/named_barrier.hpp`、`hopper/flash_fwd_kernel_sm90.h`、`hopper/tile_size.h`、`hopper/softmax.h`（FA3） |
| 代码：triton-lang/triton | commit `1665fa9a96713f0157e5436f247369d83d0a6632`（2026-09-05） | `python/tutorials/06-fused-attention.py`（`_attn_fwd_inner`, `_attn_fwd`, `_attn_bwd_preprocess`, `_attn_bwd_dkdv`, `_attn_bwd_dq`, `_attn_bwd`, `_attention.forward/backward`） |

注：WebFetch 直接读 arXiv PDF 会拿到二进制流，本次改用 `curl https://ar5iv.labs.arxiv.org/html/<id>` 拿 LaTeXML 渲染的 HTML，再用 stdlib 的 `html.parser` 抽出正文与 `<annotation encoding="application/x-tex">` 里的 LaTeX，公式因此是原文 LaTeX 源，不是 OCR。

## 2. 核心机制与推导

### 2.1 softmax 为什么天然要三遍，以及 online normalizer 怎么变成一遍（Milakov & Gimelshein 2018）

**动机。** softmax $y_i = e^{x_i}/\sum_j e^{x_j}$（Eq. 1）的朴素实现是两遍扫描（先求和 $d_V$ 再算 $y_i$，每元素 2 次 load 1 次 store，§2 Alg. 1），但 $e^{x_j}$ 在有限精度里会溢出，所以所有框架都用 safe softmax（Eq. 2）：

$$y_i = \frac{e^{x_i - \max_k x_k}}{\sum_j e^{x_j - \max_k x_k}}$$

代价是三遍：第一遍求 $m_V=\max_k x_k$，第二遍求 $d_V=\sum_j e^{x_j-m_V}$，第三遍算 $y_i$；每元素 4 次访存（§2 Alg. 2）。麻烦在于 $d$ 依赖 $m$，而 $m$ 要看完全部元素才知道。

**做法（§3 Alg. 3）。** 同时维护运行最大值 $m_j$ 和「相对于当前最大值归一化的」部分和 $d_j$，每来一个新元素先把旧的 $d$ 换到新基准，再加新项：

$$m_j \leftarrow \max(m_{j-1}, x_j),\qquad d_j \leftarrow d_{j-1}\, e^{m_{j-1}-m_j} + e^{x_j - m_j}$$

**为什么对（§3 Thm. 1，归纳法，原文逐步）。** 归纳假设 $d_{S-1}=\sum_{j=1}^{S-1} e^{x_j - m_{S-1}}$。则

$$d_S = \Big(\sum_{j=1}^{S-1} e^{x_j-m_{S-1}}\Big) e^{m_{S-1}-m_S} + e^{x_S-m_S} = \sum_{j=1}^{S-1} e^{x_j-m_S} + e^{x_S-m_S} = \sum_{j=1}^{S} e^{x_j - m_S}.$$

关键一步是 $e^{x_j-m_{S-1}}\cdot e^{m_{S-1}-m_S} = e^{x_j-m_S}$：换基准就是乘一个因子。这就把「先看完全部再减最大值」变成「随时可以把旧基准换成新基准」。

**数值安全（§3 Thm. 1 后的两条）。** $m_j$ 是运行最大值，不会上下溢；$1\le d_j\le j$（可归纳证明），fp32 存 $d$ 可处理 $1.7\times10^{37}$ 个元素不溢出。注意 $m_{j-1}-m_j\le 0$、$x_j-m_j\le 0$，所以所有指数的参数都 $\le 0$，只可能下溢成 0，不会上溢——这是整个 FlashAttention 系列数值稳定性的根。

**并行版本（§3.1 Eq. (3)(4)）。** 把每个元素看成二元组 $[x_i, 1]^\top$，定义二元算子

$$\begin{bmatrix} m_i \\ d_i\end{bmatrix}\oplus\begin{bmatrix} m_j \\ d_j\end{bmatrix} = \begin{bmatrix}\max(m_i,m_j)\\ d_i\,e^{m_i-\max(m_i,m_j)} + d_j\,e^{m_j-\max(m_i,m_j)}\end{bmatrix}$$

论文断言（§3.1，「为简洁省略证明」）$\oplus$ 满足结合律和交换律，所以可以任意分块、任意顺序归约。Alg. 3 是从左到右顺序应用 $\oplus$ 的特例。

补：结合律的证明一句话——两边都等于 $\big(\max(m_i,m_j,m_k),\ \sum_{t\in\{i,j,k\}} d_t\, e^{m_t-\max(\cdot)}\big)$，因为 $(m_t, d_t)$ 对表示的「真值」是 $D_t = d_t e^{m_t}$（去掉基准后的绝对和），$\oplus$ 就是 $D_i + D_j$ 换到新基准 $\max(m_i,m_j)$ 下表示。任何一种把 $\sum_t D_t$ 加起来的顺序结果都一样，只是中间表示的基准不同。

**数字。** 单独 softmax 访存 4→3 次/元素（1.33x），V100 fp32、batch 4000、$V\ge 4000$ 时实测 ~1.3x（§5.1 Fig. 1）；小 batch（10 条）~1.15x（§5.2）。softmax+top-k 融合后每元素 1 次访存，$V=25000$ 时接近 5x（§5.2 Fig. 3；其中 2.5x 来自融合、2x 来自 online）。§7 结尾已经指出下一步是「与前一层融合避免 HBM 往返」——这正是 FlashAttention 做的事。

### 2.2 从 normalizer 到 attention：三元组 $(m,\ell,\mathbf o)$（Rabe & Staats 2021；FA1 §3.1）

**动机。** attention 对单个 query 是 $\mathrm{attention}(q,k,v)=\sum_i v_i\, e^{s_i}/\sum_j e^{s_j}$，$s_i=q^\top k_i$。Rabe & Staats §2 Eq. (1) 的观察：除法可以用分配律推到最后，

$$\mathrm{attention}(q,k,v) = \frac{\sum_i v_i e^{s_i}}{\sum_j e^{s_j}},$$

于是只需累加一个向量 $v^*\in\mathbb R^d$ 和一个标量 $s^*$，$O(1)$ 额外内存（相对 $n$）。§2 注明这是 Jang et al. 2019「lazy softmax」的重新发现。

**数值稳定版（§3）。** 加一个运行最大值 $m^*$（初值 $-\infty$），每个 key：

$$m_i=\max(m^*,s_i),\quad v^*\leftarrow v^* e^{m^*-m_i} + v_i e^{s_i-m_i},\quad s^*\leftarrow s^* e^{m^*-m_i} + e^{s_i-m_i},\quad m^*\leftarrow m_i.$$

这就是 Milakov 的 Alg. 3 加了第三个分量 $v^*$，它和 $s^*$ 用同一个换基因子。

**分块版（§4 Fig. 1 代码）。** `_query_chunk_attention` 对每个 key chunk 独立算 `(exp_values, exp_weights.sum, max_score)`，然后 `global_max = max(chunk_max)`，`max_diffs = exp(chunk_max - global_max)`，把各 chunk 的 values 和 weights 乘 `max_diffs` 后求和再相除。这是「先各自算完再一次合并」的写法（每个 chunk 一份 summary，$O(\sqrt n)$ 内存，取 key chunk $=\sqrt n$）。反向靠 `@jax.checkpoint` 重算每个 chunk 的 summary（§5.2）。

**FA1 的写法（§3.1 softmax 分解式）。** 对向量 $x\in\mathbb R^B$ 定义 $m(x)=\max_i x_i$，$f(x)=[e^{x_1-m(x)},\dots]$，$\ell(x)=\sum_i f(x)_i$，$\mathrm{softmax}(x)=f(x)/\ell(x)$。拼接 $x=[x^{(1)}\ x^{(2)}]$ 时

$$m(x)=\max(m(x^{(1)}),m(x^{(2)})),\quad f(x)=\big[e^{m(x^{(1)})-m(x)}f(x^{(1)})\ \ e^{m(x^{(2)})-m(x)}f(x^{(2)})\big],\quad \ell(x)=e^{m(x^{(1)})-m(x)}\ell(x^{(1)})+e^{m(x^{(2)})-m(x)}\ell(x^{(2)}).$$

FA1 脚注 2 称之为 algebraic aggregation，正文说「只要维护额外统计量 $(m,\ell)$，就可以一块一块算 softmax」。

**补：三元组合并算子的完整推导。** 对一行 query，把 key 集合分成任意两部分 $A,B$，定义每部分的三元组 $T_A=(m_A,\ell_A,\mathbf o_A)$：

$$m_A=\max_{j\in A}s_j,\quad \ell_A=\sum_{j\in A}e^{s_j-m_A},\quad \mathbf o_A=\sum_{j\in A}e^{s_j-m_A}v_j .$$

合并规则（这是 FA1 Alg. 1 line 11–12 去掉 $\mathrm{diag}(\ell)^{-1}$ 后的形式，也是 llm-parallel-overview CP 一节写的那三行）：

$$m=\max(m_A,m_B),\quad \ell=\ell_A e^{m_A-m}+\ell_B e^{m_B-m},\quad \mathbf o=\mathbf o_A e^{m_A-m}+\mathbf o_B e^{m_B-m}.$$

正确性：$\mathbf o_A e^{m_A-m}=\sum_{j\in A}e^{s_j-m}v_j$，同理 $B$，相加就是 $\sum_{j\in A\cup B}e^{s_j-m}v_j$；$\ell$ 同理；最终 $\mathbf o/\ell=\sum_j e^{s_j}v_j/\sum_j e^{s_j}$ 与基准 $m$ 无关。$\oplus$ 的结合律与交换律同 §2.1 的「补」：三元组表示的真值是 $(\sum_j e^{s_j},\ \sum_j e^{s_j}v_j)$，$\oplus$ 只是在不同基准下做加法。**推论：** 合并顺序任意，所以同一个算子既可以在 SRAM 里按 tile 顺序做（FlashAttention 前向），也可以在多个 thread block 之间做（split-KV / flash-decoding 的 `combine` kernel，`csrc/flash_attn/src/flash_fwd_launch_template.h:49` `flash_fwd_splitkv_combine_kernel`），也可以在多张 GPU 之间做（ring attention）。

**补：为什么只存 logsumexp 就够了（FA2 §3.1.1 第 2 条）。** 定义 $L=m+\log\ell$。则 $\mathbf P_{ij}=\dfrac{e^{S_{ij}-m_i}}{\ell_i}=e^{S_{ij}-m_i-\log\ell_i}=e^{S_{ij}-L_i}$。反向只需要 $\mathbf P$，不需要单独的 $m$ 和 $\ell$，所以一个 fp32 标量/行就够（FA2 Alg. 1 line 13、Alg. 2 line 11）。数值上 $L\ge m$ 且 $L\le m+\log N$，$S_{ij}-L_i\le S_{ij}-m_i\le 0$，指数参数仍然非正，不会上溢。合并两个 $L$ 也很方便：$L=\log(e^{L_A}+e^{L_B})$，即 $L=\max(L_A,L_B)+\log(1+e^{-|L_A-L_B|})$（补），这是 split-KV combine 里用的形式（`softmax_lse_accum` 见 `hopper/flash_attn_interface.py:107,246`）。

### 2.3 FlashAttention-1 的前向：分块、循环顺序与块大小怎么由 SRAM 决定（FA1 §3.1 Alg. 1，App. C）

**记号。** $\mathbf Q,\mathbf K,\mathbf V\in\mathbb R^{N\times d}$ 在 HBM，SRAM 大小 $M$（以元素计）。Alg. 1：

- line 1：$B_c=\lceil M/4d\rceil$，$B_r=\min(\lceil M/4d\rceil, d)$。
- line 2：在 HBM 初始化 $\mathbf O=0_{N\times d}$，$\ell=0_N$，$m=(-\infty)_N$。
- line 3–4：$\mathbf Q$ 切成 $T_r=\lceil N/B_r\rceil$ 块 $B_r\times d$；$\mathbf K,\mathbf V$ 切成 $T_c=\lceil N/B_c\rceil$ 块 $B_c\times d$；$\mathbf O,\ell,m$ 随 $\mathbf Q$ 切。
- line 5–6：**外层** $j=1..T_c$，把 $\mathbf K_j,\mathbf V_j$ 载入 SRAM。
- line 7–8：**内层** $i=1..T_r$，从 HBM 载入 $\mathbf Q_i,\mathbf O_i,\ell_i,m_i$。
- line 9：$\mathbf S_{ij}=\mathbf Q_i\mathbf K_j^\top\in\mathbb R^{B_r\times B_c}$。
- line 10：$\tilde m_{ij}=\mathrm{rowmax}(\mathbf S_{ij})$，$\tilde{\mathbf P}_{ij}=\exp(\mathbf S_{ij}-\tilde m_{ij})$，$\tilde\ell_{ij}=\mathrm{rowsum}(\tilde{\mathbf P}_{ij})$。
- line 11：$m_i^{\rm new}=\max(m_i,\tilde m_{ij})$，$\ell_i^{\rm new}=e^{m_i-m_i^{\rm new}}\ell_i+e^{\tilde m_{ij}-m_i^{\rm new}}\tilde\ell_{ij}$。
- line 12：**写回 HBM** $\mathbf O_i\leftarrow \mathrm{diag}(\ell_i^{\rm new})^{-1}\big(\mathrm{diag}(\ell_i)e^{m_i-m_i^{\rm new}}\mathbf O_i+e^{\tilde m_{ij}-m_i^{\rm new}}\tilde{\mathbf P}_{ij}\mathbf V_j\big)$。
- line 13：写回 $\ell_i,m_i$。

注意三件事，后面 FA2 全改了：(a) 外层是 KV、内层是 Q，所以 $\mathbf O_i,\ell_i,m_i$ 每个外层迭代都要从 HBM 读一次写一次；(b) $\mathbf O_i$ 在 HBM 里存的是**已归一化**的值（乘了 $\mathrm{diag}(\ell)^{-1}$），所以每步要先乘 $\mathrm{diag}(\ell_i)$ 去归一化再除新的 $\ell$；(c) 反向要用 $m$ 和 $\ell$ 两个向量（Alg. 2 line 19 返回 $\mathbf O,\ell,m,\mathcal R$）。

**块大小从哪来（App. C, Proof of Thm. 2）。** 三个约束：$\mathbf K_j,\mathbf V_j$ 要进 SRAM，$B_c d=O(M)$；$\mathbf Q_i,\mathbf O_i$ 要进 SRAM，$B_r d=O(M)$；$\mathbf S_{ij}$ 要进 SRAM，$B_rB_c=O(M)$。于是

$$B_c=\Theta(M/d),\qquad B_r=\Theta\big(\min(M/d,\ M/B_c)\big)=\Theta(\min(M/d,\ d)).$$

Alg. 1 里的 4 是常数：同时驻留 $\mathbf Q_i,\mathbf K_j,\mathbf V_j,\mathbf O_i$ 四个 $B\times d$ 块，所以每块分 $M/4$。$B_r\le d$ 这一条来自 $B_rB_c\le M$：当 $B_c=M/d$ 时 $B_r\le M/B_c=d$。

补：代入 A100 的 $M=192\,\mathrm{KB}=98304$ 个 fp16 元素（FA1 §2.1 的数字是 per-SM 192 KB）：$d=64$ 时 $M/4d=384$... 注意如果 $M$ 以字节计，$M/4d=192\cdot1024/256=768$，$B_r=\min(768,64)=64$；$d=128$ 时 $B_c=384$，$B_r=128$。这是理论公式，实际 kernel 用的是固定的调优 tile（见 §2.10、§3），因为真实约束不只是 smem 容量，还有寄存器（$\mathbf S_{ij}$ 的 fp32 累加器在寄存器里，$128\times128\times4=64$ KB）和 occupancy。

**正确性（Thm. 1，App. C 归纳，原文关键链）。** 对外层 $j$ 归纳，断言：第 $j$ 轮后 HBM 里 $m^{(j)}=\mathrm{rowmax}(\mathbf S_{:,:j})$，$\ell^{(j)}=\mathrm{rowsum}(\exp(\mathbf S_{:,:j}-m^{(j)}))$，$\mathbf O^{(j)}=\mathbf P_{:,:j}\mathbf V_{:j}$（前 $jB_c$ 列的精确 softmax 输出）。归纳步：

$$\mathbf O^{(j+1)}=\mathrm{diag}(\ell^{(j+1)})^{-1}\Big(\mathrm{diag}(\ell^{(j)})e^{m^{(j)}-m^{(j+1)}}\mathbf O^{(j)}+e^{\tilde m-m^{(j+1)}}\exp(\mathbf S_{j:j+1}-\tilde m)\mathbf V_{j:j+1}\Big)$$

代入 $\mathbf O^{(j)}=\mathrm{diag}(\ell^{(j)})^{-1}\exp(\mathbf S_{:,:j}-m^{(j)})\mathbf V_{:j}$，$\mathrm{diag}(\ell^{(j)})$ 抵消，两项都变成 $e^{-m^{(j+1)}}\exp(\mathbf S_\cdot)\mathbf V_\cdot$，合并为 $\mathrm{diag}(\ell^{(j+1)})^{-1}\exp([\mathbf S_{:,:j}\ \mathbf S_{j:j+1}]-m^{(j+1)})[\mathbf V_{:j};\mathbf V_{j:j+1}]=\mathrm{softmax}(\mathbf S_{:,:j+1})\mathbf V_{:j+1}$。FLOPs：内层每次两个 $B_r\times B_c\times d$ 矩阵乘，$T_cT_r=N^2/(B_cB_r)$ 次，总 $O(N^2d)$；额外内存 $O(N)$ 存 $(\ell,m)$。

### 2.4 IO 复杂度：标准 attention 与 FlashAttention 各读写多少 HBM（FA1 §3.2 Thm. 2，Prop. 3，App. C，Thm. 5）

**标准 attention（Alg. 0 + App. C）。** line 1 读 $\mathbf Q,\mathbf K$ 写 $\mathbf S$：$\Theta(Nd+N^2)$；line 2 读 $\mathbf S$ 写 $\mathbf P$：$\Theta(N^2)$；line 3 读 $\mathbf P,\mathbf V$ 写 $\mathbf O$：$\Theta(N^2+Nd)$。总 $\Theta(Nd+N^2)$。

**FlashAttention（Alg. 1 + App. C）。** $\mathbf K,\mathbf V$ 每个元素只从 HBM 载入一次（line 6）；对 $\mathbf Q$ 和 $\mathbf O$ 做 $T_c$ 遍，每遍读全部 $\mathbf Q$、读写全部 $\mathbf O$（line 8/12）。总 $\Theta(Nd+NdT_c)=\Theta(NdT_c)$，代入 $T_c=N/B_c=\Theta(Nd/M)$：

$$\Theta\!\left(\frac{N^2d^2}{M}\right).$$

**比值（补）。** $N\gg d$ 时 $\dfrac{Nd+N^2}{N^2d^2/M}\to\dfrac{M}{d^2}$。FA1 §3.2 原话：「典型 $d$（64–128）和 $M$（约 100KB）下 $d^2$ 比 $M$ 小很多倍」。以元素计 $M=98304$（192 KB fp16）：$d=64$ 时 $M/d^2=24$，$d=128$ 时 $=6$。所以 FlashAttention 对 $d=64$ 的渐近 HBM 节省约 24 倍，对 $d=128$ 约 6 倍——这也解释了 App. E.5「head dim 128 加速更少」和 FA1 Fig. 6。

**下界（Prop. 3）。** 不存在对所有 $M\in[d,Nd]$ 都只用 $o(N^2d^2/M)$ 次 HBM 访问的精确 attention 算法。证明：取 $M=\Theta(Nd)$，$o(N^2d^2/M)=o(Nd)$，但输入输出本身就有 $\Theta(Nd)$ 个元素在 HBM，矛盾。§3.2 坦白这是「子区间上的下界」，参数化的下界留作未来工作。

**反向（Thm. 5，App. C）。** 标准反向（Alg. 3）每步读写 $N^2$ 或 $Nd$ 的矩阵，$\Theta(Nd+N^2)$；FlashAttention 反向（Alg. 4）$\mathbf K,\mathbf V$ 读一次、$\mathbf{dK},\mathbf{dV}$ 写一次，对 $\mathbf Q,\mathbf O,\mathbf{dO}$ 做 $T_c$ 遍读、对 $\mathbf{dQ}$ 做 $T_c$ 遍读写，总 $\Theta(NdT_c)=\Theta(N^2d^2/M)$。

**代入字节（补，fp16 存储，单个 head，忽略 mask/dropout）。** 标准前向 $=(4N^2+4Nd)\cdot 2$ B（读 Q,K；写 S；读 S；写 P；读 P,V；写 O）；FlashAttention 前向（FA2 循环序，Q,K,V 各读一次、O 写一次、$L$ fp32 写一次）$=8Nd+4N$ B；FA1 循环序还要乘 $T_c$ 遍 Q 读、O 读写、$\ell,m$ 读写。

| $d$ | $N$ | 标准前向 | FA 前向最小流量 | 比值 | FA1 Alg.1 序（$M$=192KB，$B_c$，$T_c$） | 标准反向 |
|---|---|---|---|---|---|---|
| 64 | 1024 | 8.9 MB | 0.53 MB | 17 | 1.08 MB（768, 2） | 15.7 MB |
| 64 | 4096 | 136 MB | 2.1 MB | 65 | 10.9 MB（768, 6） | 239 MB |
| 64 | 16384 | 2.16 GB | 8.5 MB | 255 | 148 MB（768, 22） | 3.77 GB |
| 128 | 1024 | 9.4 MB | 1.05 MB | 9 | 2.9 MB（384, 3） | 16.8 MB |
| 128 | 4096 | 138 MB | 4.2 MB | 33 | 37 MB（384, 11） | 243 MB |
| 128 | 16384 | 2.16 GB | 16.8 MB | 129 | 561 MB（384, 43） | 3.79 GB |

（脚本在本次会话 Bash 输出中；FA1 序的列按 Alg. 1 line 6/8/12/13 逐项计：$2Nd\cdot2 + T_c(Nd\cdot2 + 2Nd\cdot2 + 4N\cdot4)$。「最小流量」列的比值随 $N$ 线性增长，因为标准是 $O(N^2)$ 而 FA 是 $O(N)$；FA1 序的比值饱和在 $\approx M/d^2$ 附近，与 Thm. 2 一致。）

**实测（FA1 Fig. 2 左表，GPT-2 medium，$N$=1024，$d$=64，16 heads，batch 64，A100，前向+反向）：** 标准 GFLOPs 66.6 / HBM R/W 40.3 GB / 41.7 ms；FlashAttention 75.2 GFLOPs / 4.4 GB / 7.3 ms。FLOPs 多 13%（重算），HBM 少 9.2 倍，时间少 5.7 倍。补：按上面的裸公式算这个配置是标准 25 GB vs FA 1.6 GB，实测的 40.3 GB 多出的部分应是 dropout mask、padding mask 与 dropout 后的 $\mathbf P$ 副本（FA1 实验带 dropout 和 mask，§4.3），未核实拆分。Fig. 2 中图：$B_c$ 增大 HBM 访问减少、时间下降，超过 256 后被别的因素（算术）限制。

### 2.5 反向：为什么可以不存 $\mathbf P$，以及重算为什么比存便宜（FA1 §3.1 Recomputation，App. B.2/B.4 Alg. 4；FA2 §3.1.2 Alg. 2）

**反向公式的推导（FA1 App. B.2，原文）。** 记 $L_i=\sum_j e^{q_i^\top k_j}$（App. B 的 $L$ 是分母，不是 logsumexp；FA2 的 $L$ 才是 logsumexp）。

1. $\mathbf{dV}=\mathbf P^\top\mathbf{dO}$，即 $dv_j=\sum_i P_{ij}\,do_i$（Eq. 3）。
2. $\mathbf{dP}=\mathbf{dO}\mathbf V^\top$，$dP_{ij}=do_i^\top v_j$。
3. softmax 的 Jacobian 是 $\mathrm{diag}(y)-yy^\top$，所以 $dS_{i:}=P_{i:}\circ dP_{i:}-(P_{i:}^\top dP_{i:})P_{i:}$。
4. **关键替换（Eq. 4）：** $D_i:=P_{i:}^\top dP_{i:}=\sum_j\frac{e^{q_i^\top k_j}}{L_i}do_i^\top v_j=do_i^\top\sum_j\frac{e^{q_i^\top k_j}}{L_i}v_j=do_i^\top o_i$。于是 $dS_{ij}=P_{ij}(dP_{ij}-D_i)$，而 $D_i$ 只需要 $\mathbf O$ 和 $\mathbf{dO}$ 的行内点积（长度 $d$），不需要对长度 $N$ 的行归约。App. B.4 观察 2 明说这是为了避免「$P_{i:}$ 和 $dP_{i:}$ 可能放不进 SRAM」。
5. $dq_i=\sum_j dS_{ij}k_j$（Eq. 5），$dk_j=\sum_i dS_{ij}q_i$（Eq. 6）。带缩放 $\tau$ 时 $\mathbf{dQ}=\tau\,\mathbf{dS}\mathbf K$，$\mathbf{dK}=\tau\,\mathbf{dS}^\top\mathbf Q$（Alg. 4 line 21–22）。

**分块反向（FA1 Alg. 4）。** 外层 $j$（KV 块），载入 $\mathbf K_j,\mathbf V_j$，在 SRAM 里初始化 $\tilde{\mathbf{dK}}_j,\tilde{\mathbf{dV}}_j=0$；内层 $i$，载入 $\mathbf Q_i,\mathbf O_i,\mathbf{dO}_i,\mathbf{dQ}_i,\ell_i,m_i$：
- line 11–13：重算 $\mathbf S_{ij}=\tau\mathbf Q_i\mathbf K_j^\top$，$\mathbf P_{ij}=\mathrm{diag}(\ell_i)^{-1}\exp(\mathbf S_{ij}^{\rm masked}-m_i)$；
- line 14–15：用保存的 RNG 状态 $\mathcal R$ 重新生成 dropout mask $\mathbf Z_{ij}$（App. B.4 观察 1：不存 $O(N^2)$ 的 mask）；
- line 16：$\tilde{\mathbf{dV}}_j\mathrel{+}=(\mathbf P^{\rm dropped}_{ij})^\top\mathbf{dO}_i$；
- line 17–18：$\mathbf{dP}_{ij}=\mathbf{dO}_i\mathbf V_j^\top$（再乘 $\mathbf Z_{ij}$）；
- line 19–20：$D_i=\mathrm{rowsum}(\mathbf{dO}_i\circ\mathbf O_i)$，$\mathbf{dS}_{ij}=\mathbf P_{ij}\circ(\mathbf{dP}_{ij}-D_i)$；
- line 21：$\mathbf{dQ}_i\leftarrow\mathbf{dQ}_i+\tau\mathbf{dS}_{ij}\mathbf K_j$ **写回 HBM**；
- line 22：$\tilde{\mathbf{dK}}_j\mathrel{+}=\tau\mathbf{dS}_{ij}^\top\mathbf Q_i$；
- line 24：外层结束写 $\mathbf{dK}_j,\mathbf{dV}_j$。

FA2 Alg. 2 与此几乎相同，差别是：line 4 把 $D=\mathrm{rowsum}(\mathbf{dO}\circ\mathbf O)$ 提到循环外一次算好写 HBM；line 11 用 $\mathbf P_i^{(j)}=\exp(\mathbf S_{ij}-L_i)$ 只用 logsumexp；反向的外层仍是 KV 列块（这样 $\mathbf{dK}_j,\mathbf{dV}_j$ 留在片上累加），$\mathbf{dQ}$ 是跨列块共享的累加量，FA2 §3.2 用 atomic add 跨 thread block 累加。

**五个矩阵乘 vs 两个。** 前向 2 个 GEMM（$\mathbf Q\mathbf K^\top$、$\mathbf P\mathbf V$），反向 5 个（重算 $\mathbf Q\mathbf K^\top$、$\mathbf P^\top\mathbf{dO}$、$\mathbf{dO}\mathbf V^\top$、$\mathbf{dS}\mathbf K$、$\mathbf{dS}^\top\mathbf Q$），FA2 §4.1、FA3 §4.1 都按「反向 FLOPs = 前向 × 2.5」计。标准反向是 4 个（不重算 $\mathbf S$），所以重算多出的 FLOPs 是 $2N^2d$，占前向+反向 $14N^2d$ 的 1/7≈14%，与 Fig. 2 的 66.6→75.2（+13%）一致。

**重算为什么比存便宜（补，用字节和 FLOPs 算）。** 存 $\mathbf P$：每个 head 前向写 $N^2\cdot2$ B，反向读 $N^2\cdot 2$ B（fp16）；还需要存 $\mathbf S$ 或再算一次 softmax 反向，Alg. 3 实际上 $\mathbf P,\mathbf{dP},\mathbf{dS}$ 都要落 HBM。重算 $\mathbf S=\mathbf Q\mathbf K^\top$：$2N^2d$ FLOPs，操作数 $\mathbf Q_i,\mathbf K_j$ 本来就在 SRAM 里（它们是算 $\mathbf{dQ},\mathbf{dK}$ 必需的），HBM 流量增量为零。算术强度：重算相对于「省下的 $\mathbf P$ 字节」是 $2N^2d/(2\cdot2N^2)=d/2$ FLOP/B；只算写或只算读是 $d$ FLOP/B。A100 的平衡点是 $312\,\mathrm{TFLOPs}/1.555\,\mathrm{TB/s}\approx 200$ FLOP/B，$d=64\ldots128$ 都远低于平衡点，说明**为省这些字节付出的 FLOPs 在 Tensor Core 上是「白送」的**：
- $d=64$，$N=8192$：$\mathbf P$ 每 head 134 MB，写+读 173 µs（1.555 TB/s）；重算 $\mathbf Q\mathbf K^\top$ 27.5 µs（312 TFLOPs 峰值）→ 6.3 倍。
- $d=128$，$N=8192$：写+读 173 µs；重算 55 µs → 3.1 倍。
- 更关键的是显存：$\mathbf P$ fp16 在 GPT-2 medium 配置（$b$=64，$h$=16，$N$=1024）下每层 2 GB，加 dropout 后的副本和 mask 就是 4–6 GB/层；FA 每层多存的只有 $L$：$b\cdot h\cdot N\cdot 4$ B = 4 MB。

FA1 §3.1 的措辞：「这可以看作一种选择性的 gradient checkpointing……所有我们知道的实现都要用速度换内存，而我们的重算因为减少 HBM 访问反而加速了反向（Fig. 2）」。对照 Rabe & Staats Table 3：TPUv3 上带 checkpoint 的反向比标准慢 30–35%（$n=2^{12},2^{14}$），因为它 checkpoint 的是整个 chunk summary（重算 $\mathbf P$ 和临时输出），而 FA 只重算 $\mathbf P$、用解析式算梯度（FA1 App. B.5 第三点）。

### 2.6 FA2 的第一处改动：减少非矩阵乘 FLOPs（FA2 §2.1，§3.1.1 Alg. 1）

**动机的数字（FA2 §3.1 原文）。** A100 fp16/bf16 矩阵乘峰值 312 TFLOPs/s，非矩阵乘 fp32 只有 19.5 TFLOPs/s，「每个非矩阵乘 FLOP 比矩阵乘 FLOP 贵 16 倍」。要保持 >50% 利用率就要把时间尽量花在矩阵乘上。

补：为什么「一点点」非矩阵乘会成为瓶颈。每个 $\mathbf S$ 元素对应 $4d$ 个矩阵乘 FLOPs（$\mathbf Q\mathbf K^\top$ 和 $\mathbf P\mathbf V$ 各 $2d$），而每个元素的 softmax 至少要 1 次 max、1 次减、1 次 exp、1 次加，FA1 还有每块对 $\mathbf O_i$ 的两次 diag 缩放和一次除法（按元素摊到 $\mathbf S$ 上是 $\sim 3d/B_c$）。以 $d=64$、每元素 4 个非矩阵乘 op 计：$4\times16/256=25\%$ 的矩阵乘时间；$d=128$ 时约 12%。FA2 把这里能省的都省了：

1. **不每步归一化。** FA1 每步 $\mathbf O^{(2)}=\mathrm{diag}(\ell^{(1)}/\ell^{(2)})^{-1}\mathbf O^{(1)}+\mathrm{diag}(\ell^{(2)})^{-1}e^{\mathbf S^{(2)}-m^{(2)}}\mathbf V^{(2)}$。FA2 维护未归一化的 $\tilde{\mathbf O}$：$\tilde{\mathbf O}^{(2)}=\mathrm{diag}(e^{m^{(1)}-m^{(2)}})^{-1}\tilde{\mathbf O}^{(1)}+e^{\mathbf S^{(2)}-m^{(2)}}\mathbf V^{(2)}$，循环结束才 $\mathbf O=\mathrm{diag}(\ell^{(\rm last)})^{-1}\tilde{\mathbf O}^{(\rm last)}$（Alg. 1 line 10、12）。补：注意原文 $\mathrm{diag}(e^{m^{(1)}-m^{(2)}})^{-1}$ 的 $-1$ 次方在写法上有歧义，按 Alg. 1 line 9 的 $\ell$ 更新 $\ell^{(j)}=e^{m^{(j-1)}-m^{(j)}}\ell^{(j-1)}+\dots$ 和代码（`acc_o_scale = exp(m_i - m_ij)`）看，缩放因子是 $e^{m^{\rm old}-m^{\rm new}}\le1$ 直接乘，不是取逆。每行每块省掉一次除法和一次 $d$ 维向量的乘。
2. **只存 logsumexp** $L^{(j)}=m^{(j)}+\log\ell^{(j)}$（Alg. 1 line 13），反向 $\mathbf P=\exp(\mathbf S-L)$（Alg. 2 line 11），省一半的统计量读写，也省反向里每元素一次除法（FA1 Alg. 4 line 13 的 $\mathrm{diag}(\ell)^{-1}$）。
3. 实现层面（代码，非论文）：用 `exp2f` 配合把 $\log_2 e$ 折进 softmax 缩放（`csrc/flash_attn/src/softmax.h:86` `exp2f(tensor*scale - max_scaled)`，`params.scale_softmax_log2`），乘加可融合为一条 FFMA（`flash_attn_triton.py:208-210` 注释也说明了这点）。

FA2 Alg. 1 完整循环（loop 顺序已翻转）：外层 $i$（Q 块），载 $\mathbf Q_i$，片上初始化 $\mathbf O_i^{(0)}=0,\ell_i^{(0)}=0,m_i^{(0)}=-\infty$；内层 $j$，载 $\mathbf K_j,\mathbf V_j$，$\mathbf S_i^{(j)}=\mathbf Q_i\mathbf K_j^\top$，$m_i^{(j)}=\max(m_i^{(j-1)},\mathrm{rowmax}\,\mathbf S_i^{(j)})$，$\tilde{\mathbf P}_i^{(j)}=\exp(\mathbf S_i^{(j)}-m_i^{(j)})$，$\ell_i^{(j)}=e^{m_i^{(j-1)}-m_i^{(j)}}\ell_i^{(j-1)}+\mathrm{rowsum}(\tilde{\mathbf P}_i^{(j)})$，$\mathbf O_i^{(j)}=\mathrm{diag}(e^{m_i^{(j-1)}-m_i^{(j)}})\mathbf O_i^{(j-1)}+\tilde{\mathbf P}_i^{(j)}\mathbf V_j$；结束 $\mathbf O_i=\mathrm{diag}(\ell_i^{(T_c)})^{-1}\mathbf O_i^{(T_c)}$，$L_i=m_i^{(T_c)}+\log\ell_i^{(T_c)}$，写 $\mathbf O_i,L_i$。因为 $\mathbf O_i,\ell_i,m_i$ 全程在片上，HBM 流量从 $\Theta(NdT_c)$ 的「$T_c$ 遍 Q/O」变成「Q 一遍 + K,V 各 $T_r$ 遍」——渐近仍是 $\Theta(N^2d^2/M)$（$T_r$ 遍 KV），但常数更好，且省掉了 $\mathbf O$ 的中间写回。

### 2.7 FA2 的第二处改动：并行维度加上序列（FA2 §3.2）

FA1：一个 thread block 处理一个 (batch, head)，grid 大小 $=\text{batch}\times\text{heads}$，A100 有 108 个 SM，「当这个数 ≥80 时调度是高效的」。长序列意味着小 batch/少 head，占用率低。

FA2 前向：外层（Q 的行块）循环是 embarrassingly parallel，每个行块一个 thread block，grid $=(\lceil N/B_r\rceil,\ b,\ h)$。代码：`csrc/flash_attn/src/flash_fwd_launch_template.h:63-64` `num_m_block = ceil(seqlen_q / kBlockM); dim3 grid(num_m_block, params.b, params.h)`。FA2 脚注 3 明说「交换循环顺序 + 沿序列并行最先由 Phil Tillet 在 Triton 教程 06-fused-attention.py 里提出并实现」。

FA2 反向：不同列块之间唯一共享的是 $\mathbf{dQ}_i$ 的累加，于是每个 KV 列块一个 thread block，用 atomic add 累加 $\mathbf{dQ}$。代码：`flash_bwd_launch_template.h:76-82` `num_n_block = ceil(seqlen_k / kBlockN); dim3 grid_n(gridDimx, params.b, params.h)`；`flash_bwd_kernel.h:678` `atomicAdd(&tdQgdQaccum(i), acc_dq(i))`，累加到 fp32 的 `dq_accum`（`flash_api.cpp:251` `params.dq_accum_ptr`），最后一个 `convert_dQ` kernel（`flash_bwd_launch_template.h:64,124`）把 fp32 累加器转成输出 dtype。`params.deterministic` 时每个列块 thread block 写自己的 `dq_accum` 切片再归约（`flash_bwd_kernel.h:124-125` 注释），避免 atomic 顺序不确定。

### 2.8 FA2 的第三处改动：warp 之间的工作划分（FA2 §3.3 Fig. 3）

FA1 前向（「split-K」）：一个 thread block 4 个 warp，把 $\mathbf K,\mathbf V$ 沿列切给 4 个 warp、$\mathbf Q$ 共享。每个 warp 算出 $\mathbf Q\mathbf K^\top$ 的一个列切片，再乘 $\mathbf V$ 的对应行切片得到**部分**输出，4 个 warp 的部分输出必须写共享内存、同步、相加——这些 smem 读写拖慢前向。

FA2 前向：把 $\mathbf Q$ 沿行切给 4 个 warp、$\mathbf K,\mathbf V$ 共享。每个 warp 算 $\mathbf Q\mathbf K^\top$ 的一个行切片，乘共享的 $\mathbf V$ 就直接得到自己那几行的输出，warp 之间不通信。（补：softmax 是逐行的，行切片使每个 warp 拥有完整的行，max/sum 也不需要跨 warp。）代码佐证：`csrc/flash_attn/src/kernel_traits.h:76-77` 的 `TiledMma` 布局 `Layout<Shape<Int<kNWarps>,_1,_1>>, Tile<Int<16 * kNWarps>, _16, _16>`——warp 沿 M（Q 行）方向堆叠。

FA2 反向：同样避免 split-K，但因为 $\mathbf Q,\mathbf K,\mathbf V,\mathbf O,\mathbf{dO},\mathbf{dQ},\mathbf{dK},\mathbf{dV}$ 之间依赖复杂仍需一些同步。

**块大小（FA2 §3.3「Tuning block sizes」）。** 「通常选 $\{64,128\}\times\{64,128\}$，取决于 $d$ 和设备 smem」；增大块减少 smem 读写但增加寄存器和 smem 用量，寄存器溢出会显著变慢。当前代码（sm80 路径）：前向 `flash_fwd_launch_template.h:198,210` hdim32/64 用 `<Headdim,128,128,4>`（$B_r$=128，$B_c$=128，4 warps）；hdim96/128 主要 `<128,64,4>`（line 231, 262），hdim128 某些卡（sm86/89）`<128,32,4>` 或 `<64,64,4>`；hdim192/256 `<128,64,8>` 或 `<64,64,4>`。反向 `flash_bwd_launch_template.h:149,179,185,248,256,297`：hdim32/64 `<128,128,8,...>`，hdim64/96 `<64,128,8,...>`，hdim128 `<64,128,8,2,4,2>`，hdim192/256 `<64,64,8,4,2,2>`（8 warps）。这些都远小于 Alg. 1 的 $M/4d$，说明真实约束是寄存器（fp32 累加器 $\mathbf S$ 一块 $128\times128\times4$ B = 64 KB 分摊到 128 线程 = 128 个寄存器/线程）而不是 smem 容量。

### 2.9 因果掩码下的块跳过（FA2 §3.1.1「Causal masking」；代码）

FA2 原文两条：(1) 对列索引全部大于行索引的块（长序列下约一半）直接跳过，「相比无 causal 约 1.7–1.8× 加速」；(2) 对行索引保证严格小于列索引的块不需要施加 mask，方块时每行只需对 1 个对角块 mask。

补：为什么不是 2×：对角块只能算一半但要整块算；行块的工作量从 1 到 $T_c$ 不等，最后一波 thread block 的负载不均（tail effect）；mask 本身是非矩阵乘 op。FA3 代码里 causal 用 LPT（longest-processing-time first）调度缓解不均：`hopper/flash_fwd_launch_template.h:61` `LPT = Is_causal || Is_local`。这和上下文并行里 zigzag 切分解决的是同一个不均问题，只是粒度不同。

代码落点：
- FA2 CUDA 前向 `csrc/flash_attn/src/flash_fwd_kernel.h:91-94`：`n_block_max = min(ceil(seqlen_k/kBlockN), ceil(((m_block+1)*kBlockM + seqlen_k - seqlen_q + window_size_right) / kBlockN))`；`:305-307` `n_masking_steps = Is_causal ? ceil(kBlockM/kBlockN) (+1 if uneven) : 1`，主循环从 `n_block_max-1` 倒着走，只有前 `n_masking_steps` 个块调 `mask.apply_mask`（`:335`）。
- FA2 CUDA 反向 `flash_bwd_kernel.h:318` `m_block_min = (!Is_causal && !Is_local) ? 0 : ...`：固定列块只遍历行索引 ≥ 列起点的行块。
- Triton `flash_attn_triton.py:160` `end_n = seqlen_k if not IS_CAUSAL else min((start_m + 1) * BLOCK_M, seqlen_k)`；反向 `:400` `begin_m = 0 if not IS_CAUSAL else ((start_n * BLOCK_N) // BLOCK_M) * BLOCK_M`。
- Triton 教程 `06-fused-attention.py:55-62`：`STAGE==1` 处理 `[0, start_m*BLOCK_M)` 不带 mask，`STAGE==2` 处理对角块 `[start_m*BLOCK_M, (start_m+1)*BLOCK_M)` 带 mask（`:74-76` `qk * qk_scale + tl.where(mask, 0, -1.0e6)`）。

### 2.10 FA3：把 softmax 藏到 GEMM 后面（FA3 §2.2，§3.1，§3.2，§4.2，App. B）

**硬件动机（FA3 §2.2 Table 1；§3.1 脚注 5）。** H100 SXM5：GMEM 80 GiB @ 3.35 TB/s；L2 50 MiB @ ~12 TB/s；SMEM 228 KiB/SM，全 GPU ~31 TB/s；每线程最多 256 寄存器。FP16 矩阵乘 989 TFLOPs，FP8 翻倍；特殊函数（exp）3.9 TFLOPs（16 op/SM/clk × 132 SM × 1830 MHz）。「$d=128$ 的 fp16 前向里矩阵乘 FLOPs 是 exp 次数的 512 倍，但 exp 吞吐低 256 倍，所以 exp 可能占矩阵乘 50% 的周期；FP8 更糟，矩阵乘翻倍而 exp 不变」（§3.1）。FA2 在 H100 上只有 35% 利用率（§1）。补：同样的算术在 A100 上是 $16/256\approx6\%$（$d=64$）——这就是为什么 FA2 在 A100 上「减非矩阵乘」够用，到 H100 必须靠**重叠**而不是靠减少。

**改动 1：warp specialization + 环形 smem 缓冲（§3.1 Alg. 1）。** 一个 CTA 处理一个 $\mathbf Q_i$ tile。producer warpgroup 用 `setmaxnreg` 释放寄存器，发 TMA 装 $\mathbf Q_i$，然后循环：等第 $j\%s$ 级缓冲被消费，发 TMA 装 $\mathbf K_j,\mathbf V_j$ 到该级，完成后 commit 通知（line 2–10）。consumer warpgroup 重新分配更多寄存器，循环：等 $\mathbf K_j$ → $\mathbf S=\mathbf Q_i\mathbf K_j^\top$（SS-GEMM）→ 更新 $m,\tilde{\mathbf P},\ell$ → 等 $\mathbf V_j$ → $\mathbf O=\mathrm{diag}(e^{m^{\rm old}-m})\mathbf O+\tilde{\mathbf P}\mathbf V_j$（RS-GEMM：第一操作数来自寄存器）→ 释放该级（line 12–23）；结尾归一化、$L_i=m_i+\log\ell_i$（line 24–25）。代码：`hopper/flash_fwd_kernel_sm90.h:82-83` `LoadRegisterRequirement = 24/32/56`、`MmaRegisterRequirement = 240/160/256`，`:309` `warpgroup_reg_dealloc`、`:361` `warpgroup_reg_alloc`；`hopper/flash_fwd_launch_template.h:47` `kStages = 2`（Hopper）。

**改动 2：pingpong（§3.1「Pingpong scheduling」Fig. 1）。** 两个 consumer warpgroup，用 `bar.sync` 强制 WG1 的两个 GEMM（本轮的 $\mathbf P\mathbf V$ 和下一轮的 $\mathbf Q\mathbf K^\top$）排在 WG2 的 GEMM 之前，于是 WG1 做 softmax 时 WG2 在做 GEMM，然后互换。实测 fp16 前向 $d=128$、$N=8192$：570 → 620–640 TFLOPs。代码：`hopper/named_barrier.hpp:50-59` `FwdNamedBarriers::WarpSchedulerWG1/2/3`；`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:352-355` `UseSchedulerBarrier = IntraWGOverlap ? (NumMmaWarpGroups>=2 && (!Is_FP8 ? kHeadDim<=128 : kHeadDim>=128)) : NumMmaWarpGroups==2`；`:914-928` `warp_scheduler_barrier_sync()` 等自己的 barrier，`warp_scheduler_barrier_arrive()` 唤醒下一个 WG（`next_WG = 1 - cur_WG` 或环形）。

**改动 3：warpgroup 内 GEMM 与 softmax 的两级流水（§3.2 Alg. 2，Fig. 2）。** Alg. 1 的 line 17/21 的「commit and wait」把 softmax 和两个 GEMM 串行化。Alg. 2 用额外寄存器缓冲 $\mathbf S_{\rm next}$ 跨迭代流水：
- line 9：发 $\mathbf S_{\rm next}=\mathbf Q_i\mathbf K_j^\top$（WGMMA，commit 不等）；
- line 11：发 $\mathbf O_i\mathrel{+}=\tilde{\mathbf P}_{\rm cur}\mathbf V_{j-1}$（commit 不等）；
- line 12–13：等 $\mathbf Q_i\mathbf K_j^\top$ 完成，对 $\mathbf S_{\rm next}$ 做 softmax（此时 $\tilde{\mathbf P}_{\rm cur}\mathbf V_{j-1}$ 仍在 Tensor Core 上跑）；
- line 14：等 $\mathbf P\mathbf V$ 完成再 rescale $\mathbf O_i$。
「第 $j$ 轮的第二个 WGMMA（line 11）与第 $j+1$ 轮的 softmax（line 13）重叠」。代价：多 $B_r\times B_c\times4$ B 寄存器/CTA 存 $\mathbf S_{\rm next}$，与大 tile 争寄存器。代码：`mainloop_fwd_sm90_tma_gmma_ws.hpp:1171` 注释「Each step does gemm0 for iter n_block, gemm1 for iter n_block + 1, and softmax for iter n_block」；`fwd_step` lambda 里 `flash::gemm<..., wg_wait=-1>(tiled_mma_qk, ...)` → `flash::gemm<..., wg_wait=-1>(tiled_mma_pv, ...)` → `warpgroup_wait<1>()`（只等第一个）→ `softmax.max_get_scale / online_softmax` → `warpgroup_wait<0>()` → `softmax.rescale_o`。`:356` `RescaleOBeforeGemm = kHeadDim > 128 && ... && IntraWGOverlap`：$d>128$ 时把 rescale 挪到 GEMM 前以省寄存器。

**消融（§4.2 Table 2，非 causal fp16，batch 4，$N$=8448，16 头，$d$=128）：** 完整 FA3 3.538 ms / 661 TFLOPs；无 GEMM-softmax 流水但有 warp specialization 4.021 ms / 582；有流水无 warp specialization 4.105 ms / 570。**三级流水（App. B.3 Alg. 4）** 想再把第二个 WGMMA 也重叠，但 SASS 显示编译器只重叠了第一个 WGMMA，且多占 $B_r\times B_c\times\mathrm{sizeof}(\text{input})+B_r\times4$ B 寄存器，实际更差。**SASS（App. B.2）**：softmax 被编译器重排到第一个 WGMMA 之前并与其 8 条 HGMMA 交错，第二个 WGMMA 的 12 条 HGMMA 打包在一起不与其他指令交错。

**FA3 的 tile（代码，论文正文没给）：** `hopper/tile_size.h:10-50` `tile_size_fwd_sm90`：fp16 $d\le64$ → $192\times192$（causal/local/paged 时 $192\times128$）；$d\le96$ → $192\times144$；$d\le128$ → $128\times176$（causal 时 $128\times128$）；$d\le192$ → $128\times112$（「hits the limit of smem」）；$d=256$ → $128\times80$。FP8：$d\le64$ → $192\times160$，$d\le128$ → $128\times224$，$d\le192$ → $128\times160$。返回值的第 3、4 项是 `MmaPV_is_RS`（$\mathbf P$ 走寄存器还是 smem）和 `IntraWGOverlap`。

### 2.11 FA3 的 FP8：布局与精度（FA3 §2.2，§3.3，§4.3 Table 3）

**布局（效率）。** FP8 WGMMA 要求两个操作数在 smem 里都是 k-major（内维连续），fp16 则 mn-major 也可（§2.2）。第二个 GEMM $\mathbf P\mathbf V$ 的 $\mathbf V$ tile 因此必须沿序列维连续，而输入 $\mathbf V$ 是沿 head 维连续的，TMA 不能换连续维。三个选项（§3.3）：(1a) 融合进前一步（如 RoPE）的 epilogue 做转置——难以做成库；(1b) 单独转置 kernel——推理这类访存受限场景太浪费；(2) **in-kernel 转置**：用 LDSM/STSM（`ldmatrix`/`stmatrix`，一个 warp 以 128 B 粒度 smem↔寄存器搬运并可转置；FP8 要把两个 8-bit 打包成 16-bit 再加寄存器移动）在 producer warpgroup 里做，且从第二轮起可以藏在两个 WGMMA 的阴影下。代码：`mainloop_fwd_sm90_tma_gmma_ws.hpp:121` `NumProducerThreads = !Transpose_V && Use_TMA_KV && Use_TMA_Q ? NumThreadsPerWarp : NumThreadsPerWarpGroup`（要转置时整个 producer warpgroup参与），`:763-790` `pipeline_vt`（转置前）→ `pipeline_v`（转置后）；`hopper/flash_fwd_launch_template.h:36` `FP8_TransposeV = Is_FP8 && !V_colmajor`。第二个问题：FP8 WGMMA 的 fp32 累加器布局（Fig. 3）与其 A 操作数寄存器布局（Fig. 4）不同，用 byte permute 把每 8 字节内顺序改为 `{d0 d1 d4 d5 d2 d3 d6 d7}`，等价于对 $\mathbf P$ tile 做列置换，再让 in-kernel 转置写出对应行置换的 $\mathbf V$ tile。代码：`flash::permute_Cregs_fp8(tSrS)`（`mainloop_fwd_sm90_tma_gmma_ws.hpp:1157,1201`）。

**精度。** e4m3 只有 3 位尾数；LLM 有 outlier 特征。两招（§3.3）：
1. **块量化**：每个 $B_r\times d$（$\mathbf Q$）或 $B_c\times d$（$\mathbf K,\mathbf V$）块一个缩放标量，而非每张量一个；FA3 本来按块算，所以把块缩放乘进 $\mathbf S$ 的对应块「零计算代价」；量化可融合进 attention 前面的访存受限算子（如 RoPE）。
2. **incoherent processing**：$\mathbf Q,\mathbf K$ 各乘同一随机正交矩阵 $\mathbf M$，$\mathbf M\mathbf M^\top=I\Rightarrow(\mathbf Q\mathbf M)(\mathbf K\mathbf M)^\top=\mathbf Q\mathbf K^\top$，输出不变但 outlier 被「摊开」。取 $\mathbf M=$ 随机 $\pm1$ 对角阵 × Hadamard 矩阵，$O(d\log d)$，可融合进 RoPE。

**Table 3（$\mathbf Q,\mathbf K,\mathbf V\sim\mathcal N(0,1)+\mathcal N(0,100)\cdot\mathrm{Bernoulli}(0.001)$，对 FP64 参考的 RMSE）：** fp16：标准 3.2e-4，FA2 1.9e-4，FA3 1.9e-4（FA 用 fp32 中间量所以更准，1.7×）。FP8：per-tensor 基线 2.4e-2；FA3 9.1e-3；去掉块量化 9.3e-3；去掉 incoherent processing 2.4e-2（即 incoherent processing 是主要贡献，块量化贡献小）。「2.6× 更准」= 2.4e-2/9.1e-3。

### 2.12 FA3 的反向（FA3 App. B.1 Alg. 3）

同前向的 producer/consumer，再加一个 **dQ-writer warp**：consumer 算出 $\mathbf{dQ}_i^{(\rm local)}=\mathbf{dS}_i^{(j)}\mathbf K_j$ 写 smem 后通知，dQ-writer 用 semaphore 把它 atomic add 到全局 $\mathbf{dQ}_i$（line 28, 30–34）。动机：多个 thread block 写同一 $\mathbf{dQ}_i$ 有内存竞争，单独一个 warp 异步做这件事避免阻塞其余 warp 的下一次 matmul。其他和 FA2 Alg. 2 一致：预处理 kernel 算 $D$（line 1）；每 CTA 固定 $\mathbf K_j,\mathbf V_j$，遍历 $i$；$\mathbf S$ 与 $\mathbf{dP}$ 两个 SS-GEMM 先发再等；$\mathbf P=\exp(\mathbf S-L_i)$；$\mathbf{dS}=\mathbf P\circ(\mathbf{dP}-D_i)$；$\mathbf{dV},\mathbf{dK}$ 用 RS-GEMM 片上累加。代码：`hopper/flash_bwd_kernel_sm90.h:58-65` `NumMmaWarpGroups` 2 或 3，`MmaRegisterRequirement = 240/160`；`hopper/named_barrier.hpp:61-70` `BwdNamedBarriers::{KVEmpty, PdS, dQEmptyWG*, dQFullWG*}`。

## 3. 代码落点

### 3.1 前向内循环里 m、l、acc 的更新 — `flash_attn/flash_attn_triton.py` `_fwd_kernel`（commit ce088ab9）

文件头注释（:25-45）声明：Triton 版无 dropout、不支持变长、支持 bias；只在 A100 上测过。初始化 `:141-143`：`lse_i = -inf`, `m_i = -inf`, `acc_o = 0`。内循环 `:159-252`（节选）：

```python
end_n = seqlen_k if not IS_CAUSAL else tl.minimum((start_m + 1) * BLOCK_M, seqlen_k)   # :160 causal 块跳过
for start_n in range(0, end_n, BLOCK_N):
    ...
    qk += tl.dot(q, k, trans_b=True)                                                    # S_ij = Q_i K_j^T（fp32 累加）
    ...
    else:
        m_ij = tl.maximum(tl.max(qk, 1) * softmax_scale, lse_i)                         # :215 新最大值（注意和 lse_i 比）
        p = tl.exp(qk * softmax_scale - m_ij[:, None])                                  # :216 P~_ij = exp(S - m_new)
    l_ij = tl.sum(p, 1)                                                                 # :217 l~_ij = rowsum
    # scale acc_o
    acc_o_scale = tl.exp(m_i - m_ij)                                                    # :220 e^{m_old - m_new}
    ...
    acc_o = acc_o * acc_o_scale[:, None]                                                # :226 未归一化 O 换基准
    ... v = tl.load(...)
    p = p.to(v.dtype)
    acc_o += tl.dot(p, v)                                                               # :247 O += P~ V
    # -- update statistics
    m_i = m_ij                                                                          # :250
    l_i_new = tl.exp(lse_i - m_ij) + l_ij                                               # :251 l_new = e^{L_old - m_new} + l~
    lse_i = m_ij + tl.log(l_i_new)                                                      # :252 L = m + log l

o_scale = tl.exp(m_i - lse_i)                                                           # :254 = 1/l，最后归一化一次
acc_o = acc_o * o_scale[:, None]                                                        # :258
lse_ptrs = Lse + off_hb * seqlen_q_rounded + offs_m
tl.store(lse_ptrs, lse_i)                                                               # :263-264 只写 LSE
```

解释：这个实现**不维护 $\ell$，直接维护运行的 $L=m+\log\ell$**：$e^{L_{\rm old}-m_{\rm new}}=\ell_{\rm old}e^{m_{\rm old}-m_{\rm new}}$，所以 `:251` 就是 FA2 Alg. 1 line 9；`:215` 用 `lse_i` 代替 `m_i` 做 max 的下界是等价的（$L\ge m$，且任何 $\ge$ 真最大值的基准都可以）。最后 `exp(m_i - lse_i) = 1/l`（`:254`），和 FA2 Alg. 1 line 12 一样只归一化一次。`:208-210` 注释：不带 bias 时把 `softmax_scale` 乘进 `tl.exp` 参数，编译器能把乘加融成一条 FMA。`:222-225` 有一条「store 后立刻 load」的 Triton bug workaround。

### 3.2 同一循环的 Triton 官方教程写法 — `triton/python/tutorials/06-fused-attention.py` `_attn_fwd_inner`（commit 1665fa9a）

```python
m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")                              # :216
l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0                                        # :217（初值 1 而不是 0，见下）
acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)                                    # :218
qk_scale = sm_scale * 1.44269504  # 1/log(2)                                             # :220-221 把 log2(e) 折进缩放
...
for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):              # :69
    qk = tl.dot(q, k)
    if STAGE == 2:                                                                       # 对角块才施加 mask
        mask = offs_m[:, None] >= (start_n + offs_n[None, :])
        qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]
    else:
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        qk = qk * qk_scale - m_ij[:, None]
    p = tl.math.exp2(qk)                                                                 # :82 exp2 而非 exp
    alpha = tl.math.exp2(m_i - m_ij)                                                     # :84 换基因子
    l_ij = tl.sum(p, 1)
    acc = acc * alpha[:, None]                                                           # :95
    acc = tl.dot(p, v, acc)                                                              # :103
    l_i = l_i * alpha + l_ij                                                             # :106
    m_i = m_ij                                                                           # :107
...
m_i += tl.math.log2(l_i)                                                                 # :243 L（以 2 为底）
acc = acc / l_i[:, None]                                                                 # :244 最后归一化一次
tl.store(m_ptrs, m_i)                                                                    # :246 存 LSE 到 M
```

`_attention.forward` `:571` `ctx.save_for_backward(q, k, v, o, M)`——只存 $\mathbf O$ 和以 2 为底的 LSE。补：`l_i` 初值 1.0 与第一轮 `alpha = exp2(-inf - m) = 0` 相乘归零，是为了避免 `-inf` 相关的 NaN；`m_i` 里包含 $\log_2 e$ 缩放，所以反向里 $\mathbf P=2^{\,qk\cdot\text{scale}\cdot\log_2 e-M}$（`:296` `pT = tl.math.exp2(qkT - m[None, :])`，`arg_k` 预乘了 `sm_scale * RCP_LN2`，`:590-591`），`dq *= LN2`（`:501`）把底数换回来。

### 3.3 反向重算 P 的几行 — `flash_attn_triton.py` `_bwd_preprocess_do_o_dot` 与 `_bwd_kernel_one_col_block`

预处理（`:287-330`）算 $D_i=\mathrm{rowsum}(\mathbf{dO}_i\circ\mathbf O_i)$：

```python
o  = tl.load(Out + ..., mask=..., other=0.0).to(tl.float32)
do = tl.load(DO + ...,  mask=..., other=0.0).to(tl.float32)
delta = tl.sum(o * do, axis=1)                                                           # :328 D_i = do_i · o_i
tl.store(Delta + off_hb * seqlen_q_rounded + offs_m, delta)
```

主反向（固定一个 KV 列块 `start_n`，遍历 Q 行块；`:396-600` 节选）：

```python
begin_m = 0 if not IS_CAUSAL else ((start_n * BLOCK_N) // BLOCK_M) * BLOCK_M            # :400 causal：只看行 >= 列起点
dv = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)                                # :417 片上累加 dK, dV
dk = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)
for start_m in range(begin_m, num_block_m * BLOCK_M, BLOCK_M):
    q = tl.load(q_ptrs)
    qk = tl.dot(q, k, trans_b=True)                                                      # 重算 S_ij
    lse_i = tl.load(LSE + offs_m_curr)                                                   # :508 读保存的 logsumexp
    p = tl.exp(qk * softmax_scale - lse_i[:, None])                                      # :510 P_ij = exp(S_ij - L_i)  ← 重算 P
    do = tl.load(do_ptrs)
    dv += tl.dot(p.to(do.dtype), do, trans_a=True)                                       # :538 dV_j += P^T dO
    dp = tl.dot(do, v, trans_b=True)                                                     # :545 dP = dO V^T
    Di = tl.load(D + offs_m_curr)                                                        # :551
    ds = (p * (dp - Di[:, None]) * softmax_scale).to(q.dtype)                            # :554 dS = P ∘ (dP − D) · τ
    dk += tl.dot(ds, q, trans_a=True)                                                    # :556 dK_j += dS^T Q
    if not ATOMIC_ADD:
        dq = tl.load(dq_ptrs, eviction_policy="evict_last")                              # :565 顺序版：读-加-写 dQ_i
        dq += tl.dot(ds, k)
        tl.store(dq_ptrs, dq, eviction_policy="evict_last")
    else:  # If we're parallelizing across the seqlen_k dimension
        dq = tl.dot(ds, k)
        tl.atomic_add(dq_ptrs, dq)                                                       # :598 并行版：atomic add
```

解释：`:510` 就是 FA2 Alg. 2 line 11；`:551-554` 是 Alg. 2 line 14（$D_i$ 来自预处理 kernel，Alg. 2 line 4）；`:565-598` 两条路径对应 FA2 §3.2 「用 atomic add 在 thread block 之间累加 $\mathbf{dQ}$」。注释 `:550` 说「把减法放在 dp matmul 之后（而不是之前）略快」，`:552-553` 说 ds 先转成 q 的 dtype 能显著降低 hdim=128 时的寄存器压力。教程版 `06-fused-attention.py` 把 dK/dV（`_attn_bwd_dkdv` `:269-317`：`pT = exp2(qkT - m)`, `dv += pT·do`, `dsT = pT * (dpT - Di)`, `dk += dsT·q`）和 dQ（`_attn_bwd_dq` `:322-368`：同一 thread block 换一个行块再算一遍 `p = exp2(qk - m)`, `dq += ds·kT`）分成两段，各自重算 $\mathbf P$，用两次重算换掉 atomic。

### 3.4 保存了哪些张量给反向 — `flash_attn/flash_attn_interface.py`、`hopper/flash_attn_interface.py`、`csrc/flash_attn/flash_api.cpp`

```python
class FlashAttnQKVPackedFunc(torch.autograd.Function):                                  # flash_attn_interface.py:461
    def forward(ctx, qkv, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, deterministic, return_softmax, is_grad_enabled):
        ...
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_flash_attn_forward(q, k, v, dropout_p, softmax_scale, causal=causal, ...,
            return_softmax=return_softmax and dropout_p > 0)                              # :485-497
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state)           # :499  ← 只有 O 和 LSE，没有 S/P
            ctx.dropout_p = dropout_p; ctx.softmax_scale = softmax_scale; ctx.causal = causal; ...
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state = ctx.saved_tensors                          # :512
        _wrapped_flash_attn_backward(dout_padded, q, k, v, out, softmax_lse, dqkv[:, :, 0], dqkv[:, :, 1], dqkv[:, :, 2], ..., rng_state=rng_state)
```

其他四个 Func（Varlen/KVPacked/...）同样：`:588` `(q, k, v, out_padded, softmax_lse, cu_seqlens, rng_state)`，`:678`、`:774-776`。`softmax_lse` 的形状与 dtype：`flash_api.cpp:464` `torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat))`——每 (batch, head, query) 一个 fp32；varlen 版 `flash_attn_interface.py:235` `(num_heads, total_q)`。`rng_state` 是 2 个 int64（`:142`），用来在反向重新生成 dropout mask（FA1 App. B.4 观察 1）。FA3：`hopper/flash_attn_interface.py:413` `ctx.save_for_backward(q, k, v, out, softmax_lse)`（无 dropout 所以无 rng_state）；split-KV 时还有 `softmax_lse_accum`、`out_accum`（`:107,246`）供 combine。`return_softmax` 只在 `dropout_p > 0` 且显式要求时返回 `S_dmask`（`:497`），且形状是 `seqlen_q_rounded × seqlen_k_rounded`（`flash_api.cpp:469`），这是调试用途，不是反向依赖。

### 3.5 FA2 CUDA 的 online softmax — `csrc/flash_attn/src/softmax.h` `struct Softmax`

```cpp
template<bool Is_first, bool Check_inf=false, typename Tensor0, typename Tensor1>
__forceinline__ __device__ void softmax_rescale_o(Tensor0 &acc_s, Tensor1 &acc_o, float softmax_scale_log2) {   // :136-137
    Tensor scores = make_tensor(acc_s.data(), convert_layout_acc_rowcol(acc_s.layout()));
    if (Is_first) {
        reduce_max</*zero_init=*/true>(scores, row_max);
        scale_apply_exp2(scores, row_max, softmax_scale_log2);          // P~ = exp2(S*scale*log2e - m*scale*log2e)
        reduce_sum</*zero_init=*/true>(scores, row_sum);
    } else {
        Tensor scores_max_prev = make_fragment_like(row_max);
        cute::copy(row_max, scores_max_prev);
        reduce_max</*zero_init=*/false>(scores, row_max);               // m_new = max(m_old, rowmax S)
        for (int mi = 0; mi < size(row_max); ++mi) {
            float scores_max_cur = !Check_inf ? row_max(mi) : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
            float scores_scale = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);   // :157 e^{m_old - m_new}
            row_sum(mi) *= scores_scale;                                                               // :158 l *= scale
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= scores_scale; }   // :159 O *= scale
        }
        scale_apply_exp2(scores, row_max, softmax_scale_log2);
        reduce_sum</*zero_init=*/false>(scores, row_sum);               // l += rowsum(P~)（不跨线程归约，最后再做）
    }
};
template<bool Is_dropout=false, bool Split=false, typename Tensor0>
__forceinline__ __device__ TensorT normalize_softmax_lse(Tensor0 &acc_o, float softmax_scale, float rp_dropout=1.0) {   // :169-170
    quad_allreduce_(row_sum, row_sum, sum_op);
    for (mi...) {
        float sum = row_sum(mi);
        float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
        lse(mi) = (sum == 0.f || sum != sum) ? (Split ? -INFINITY : INFINITY) : row_max(mi) * softmax_scale + __logf(sum);   // :180 L = m·τ + log l
        float scale = !Is_dropout ? inv_sum : inv_sum * rp_dropout;
        for (ni...) { acc_o_rowcol(mi, ni) *= scale; }                  // 最后归一化一次
    }
    return lse;
};
```

`Check_inf`（causal/local 时开）处理整行被 mask 成 $-\infty$ 的情况把基准置 0，避免 $-\infty-(-\infty)$。调用处 `flash_fwd_kernel.h:350-351,414` 与 `:440`。FA3 的 `hopper/softmax.h:100-165` 把同一逻辑拆成 `max_get_scale`（返回 `scores_scale`）、`online_softmax`（exp2 + 累加 row_sum）、`rescale_o`、`finalize`（`:151` `row_sum = row_max * (softmax_scale_log2 * M_LN2) + logf(sum)` 即 LSE），拆开是为了 §2.10 的流水能把 rescale 放到 GEMM 前后不同位置。

## 4. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| A100：HBM 40–80 GB @ 1.5–2.0 TB/s；SRAM 192 KB/SM × 108 SM，带宽估计 ~19 TB/s | — | FA1 §2.1（引 [44,45]）；FA2 §2.1 同 |
| A100：fp16/bf16 矩阵乘 312 TFLOPs/s；非矩阵乘 fp32 19.5 TFLOPs/s；比 16× | 理论峰值 | FA2 §3.1 |
| H100 SXM5：GMEM 80 GiB @ 3.35 TB/s；L2 50 MiB @ ~12 TB/s；SMEM 228 KiB/SM，31 TB/s（全 GPU）；256 KiB 寄存器/SM | — | FA3 §2.2 Table 1（脚注 4：128 B/clk/SM × 132 SM × 1830 MHz） |
| H100：fp16 矩阵乘 989 TFLOPs；FP8 翻倍；特殊函数（exp）3.9 TFLOPs；$d$=128 时矩阵乘 FLOPs 是 exp 的 512×，exp 吞吐低 256×，exp 可占 50% 周期 | 16 op/SM/clk × 132 × 1830 MHz | FA3 §3.1 及脚注 5 |
| 标准 attention HBM 访问 $\Theta(Nd+N^2)$；FlashAttention $\Theta(N^2d^2/M)$，$d\le M\le Nd$ | 前向；反向同（Thm. 5） | FA1 Thm. 2, Thm. 5 |
| 块大小 $B_c=\lceil M/4d\rceil$，$B_r=\min(\lceil M/4d\rceil,d)$ | 分析用 | FA1 Alg. 1 line 1；App. C |
| GPT-2 medium attention 前向+反向：标准 66.6 GFLOPs / 40.3 GB / 41.7 ms；FA 75.2 GFLOPs / 4.4 GB / 7.3 ms | $N$=1024，$d$=64，16 头，batch 64，A100 | FA1 Fig. 2 左 |
| 块大小 >256 后前向时间不再随 HBM 访问减少 | 同上配置，前向 | FA1 Fig. 2 中（文字描述，无表） |
| BERT-large 训练比 MLPerf 1.1 记录快 15%；GPT-2 比 HuggingFace 快 3×、比 Megatron 快 1.8×；LRA 2.4× | 8×A100 等 | FA1 §4 / Table 1 |
| 内存占用比精确 attention 基线省最多 20×；线性于 $N$ | A100 40GB，8 头 $d$=64 batch 16，前向+反向 | FA1 §4.3, App. E.6 |
| A100 加速 2–4×（$d$=64）；$d$=128 加速更少，causal 下最多 3×；RTX 3090 2.5–4.5×；T4 更少（SRAM 小） | 对 PyTorch 标准实现 | FA1 App. E.5 |
| FA1 前向达峰值 30–50%，反向 25–35%；GEMM 可达 80–90% | A100 | FA2 §1 |
| FA2 比 FA1 快 1.7–3.0×，比 Triton 版快 1.3–2.5×，比 PyTorch 快 3–10×；最高 230 TFLOPs/s（73%） | A100 80GB SXM4；$N$=512…16k，总 token 16k，hidden 2048，$d$=64/128 | FA2 §4 / §4.1 |
| FA2 反向达 63% 峰值 | A100 | FA2 §1 |
| 端到端训练 GPT-3 1.3B/2.7B，2k/8k 上下文：无 FA 142/72/149/80，FA1 189/170/189/175，FA2 196/220/205/225 TFLOPs/s/GPU；225 = 72% MFU | 8×A100 80GB SXM；FLOPs 按 $6\cdot$ seqlen $\cdot$ params $+ 12\cdot L\cdot d\cdot$ seqlen$^2$，causal 不减半 | FA2 Table 1, §4.2 |
| FA2 在 H100 上不用新指令达 335 TFLOPs/s | H100 | FA2 §4.1 Fig. 7 |
| causal 块跳过带来 ~1.7–1.8× | 相对无 causal | FA2 §3.1.1 |
| FA2 在 H100 只有 35% 利用率 | 相对 GEMM 80–90% | FA3 §1 |
| FA3 fp16 前向比 FA2 快 1.5–2.0×，反向 1.5–1.75×；前向最高 740 TFLOPs/s（75%）；FP8 接近 1.2 PFLOPs/s；比标准快 3–16× | H100 80GB SXM5 700W，1830 MHz 锁频；$N$=512…16k，总 token 16k；CUDA 12.3，cuDNN 9.1.1，CUTLASS 3.5，FA 2.5.8 | FA3 §4.1，App. C.1 |
| pingpong：570 → 620–640 TFLOPs | fp16 前向，$d$=128，$N$=8192 | FA3 §3.1 |
| 消融：FA3 661；无 GEMM-softmax 流水 582；无 warp specialization 570 TFLOPs/s | 非 causal fp16，batch 4，$N$=8448，16 头，$d$=128 | FA3 Table 2 |
| RMSE 对 FP64：fp16 标准 3.2e-4，FA2 1.9e-4，FA3 1.9e-4；FP8 per-tensor 基线 2.4e-2，FA3 9.1e-3，无块量化 9.3e-3，无 incoherent 2.4e-2 | $\mathcal N(0,1)+\mathcal N(0,100)\cdot\mathrm{Bern}(0.001)$ | FA3 Table 3 |
| 两级流水额外寄存器 $B_r\times B_c\times 4$ B / CTA | — | FA3 §3.2 |
| online softmax 单独：访存 4→3 次/元素；V100 fp32 batch 4000 $V\ge$4000 ~1.3×；batch 10 ~1.15×；+top-k 融合最高 5× | V100 PCIe 16GB，CUDA 9.1 | Milakov §5 |
| $1\le d_j\le j$，fp32 可累加 $1.7\times10^{37}$ 个元素 | — | Milakov §3 |
| Rabe & Staats：$n=2^{14}$ 推理内存开销 1 GB → 17 MB（59×），微分 2.0 GB → 64 MB（32×）；推理慢 8–13%，微分慢 30–35%；$n=2^{20}$ 可算（45 s 推理） | TPUv3 单芯片，1 头，bf16 输入 | Rabe & Staats Table 2, 3 |
| Rabe & Staats 与标准实现输出差 $\le1.8\times10^{-7}$ | $n=2^{14}$，$\mathcal N(0,1)$ 输入 | Rabe & Staats §5.1 |
| 补：$N\gg d$ 时 HBM 访问比值 →$M/d^2$：$M$=192 KB fp16 时 $d$=64 → 24，$d$=128 → 6 | 计算 | 本文 §2.4 |
| 补：重算 $\mathbf Q\mathbf K^\top$ vs 写+读 fp16 $\mathbf P$：$d$=64 快 6.3×，$d$=128 快 3.1× | A100 312 TFLOPs、1.555 TB/s 峰值 | 本文 §2.5 |
| 补：非矩阵乘占比 ≈ (非矩阵乘 op 数/元素) × 吞吐比 / $4d$：A100 $d$=64 每 op ~6%；H100 $d$=128 每 op ~50% | 计算 | 本文 §2.6/§2.10 |
| FA2 CUDA tile：前向 hdim≤64 $128\times128$/4 warps，hdim 96–128 多为 $128\times64$/4 warps，hdim 192/256 $128\times64$/8 warps 或 $64\times64$；反向 hdim32/64 $128\times128$/8 warps，hdim 64–128 $64\times128$/8 warps，hdim 192/256 $64\times64$/8 warps | sm80 代码 | `flash_fwd_launch_template.h:195-318`，`flash_bwd_launch_template.h:136-297` |
| FA3 tile：fp16 $d\le64$ $192\times192$（causal $192\times128$），$d\le128$ $128\times176$（causal $128\times128$），$d\le192$ $128\times112$，$d$=256 $128\times80$；FP8 $d\le128$ $128\times224$ | sm90 代码 | `hopper/tile_size.h:10-50` |
| FA3 寄存器分配：producer 24/32/56，consumer 240/160/256（按 1/2/3 个 MMA warpgroup） | — | `hopper/flash_fwd_kernel_sm90.h:82-83` |

## 5. 常见误解与澄清

1. **「FlashAttention 减少了计算量 / 是近似 attention」。** 相反：它是精确算法（FA1 Thm. 1），FLOPs 还多了（反向重算 $\mathbf S$，Fig. 2 中 66.6→75.2 GFLOPs）。加速全部来自减少 HBM 读写（FA1 §3.2 Fig. 2：「HBM 访问是决定运行时间的主要因素」）。block-sparse FlashAttention 才是近似（§3.3）。
2. **「online softmax 是 FlashAttention 发明的」。** 单遍 normalizer 是 Milakov & Gimelshein 2018（Alg. 3），它又引 Welford 1962 的在线方差算法作为灵感；把除法推到最后是 Jang et al. 2019 的 lazy softmax，Rabe & Staats 2021 §2 明说自己是「重新发现」；FA1 §3.1 引 [60,51,66] 称 tiling/softmax scaling 是「established technique」。FlashAttention 的贡献是 IO-aware 的分析（Thm. 2、Prop. 3）、单 kernel 融合、以及解析式的反向（App. B.2）而非 checkpoint 式重算（FA1 App. B.5 三点差异）。
3. **「反向需要存 $m$ 和 $\ell$ 两个向量」。** FA1 确实存两个（Alg. 2 line 19），FA2 起只存 $L=m+\log\ell$（FA2 §3.1.1 第 2 条），代码 `save_for_backward` 里只有 `softmax_lse`（§3.4）。
4. **「FlashAttention 存了 $\mathbf P$ 的一部分 / 存了 $\mathbf S$」。** 任何 $O(N^2)$ 的东西都不存，包括 dropout mask（用 RNG 状态重生成，FA1 App. B.4 观察 1）。`return_softmax` 返回的 `S_dmask` 是调试输出，不进 `saved_tensors`。
5. **「FlashAttention 的循环是外层 Q 内层 KV」。** FA1 论文 Alg. 1 是**外层 KV、内层 Q**，$\mathbf O_i,\ell_i,m_i$ 每轮读写 HBM；外层 Q 的顺序来自 Triton 教程（Tillet）并被 FA2 采用（FA2 §3.2 脚注 3）。FA1 的实际 CUDA kernel 用的是哪种顺序，论文没说，当前仓库也已没有 v1 代码（见 §8）。
6. **「非矩阵乘 FLOPs 很少所以无所谓」。** A100 上每个非矩阵乘 FLOP 贵 16×（FA2 §3.1），H100 上 exp 贵 256×，$d$=128 时 exp 可占矩阵乘 50% 的周期（FA3 §3.1）。这正是 FA2/FA3 的主线。
7. **「causal 把计算减半所以快 2×」。** 实测 1.7–1.8×（FA2 §3.1.1）：对角块要整块算、mask 是逐元素 op、行块负载不均。
8. **「FlashAttention 数值上和标准 attention 一样」。** 舍入路径不同。fp16 输入时 FA2/FA3 的 RMSE（1.9e-4）**低于**标准实现（3.2e-4），因为 softmax 中间量在 fp32（FA3 Table 3）。反过来，Golden et al. 2024「Is flash attention stable?」（FA3 引 [21]）和 Kimi K3 提到的「flash attention 里有偏的舍入误差」讨论的是另一个层面（bf16 输出的舍入偏差），见 §6。
9. **「块大小就是 $M/4d$」。** 那是渐近分析用的公式（FA1 Alg. 1 line 1，App. C）。实际 kernel 用手工调的固定 tile（FA2 §3.3：$\{64,128\}\times\{64,128\}$；FA3 代码里到 $192\times192$），限制因素主要是寄存器与 occupancy，不只是 smem 容量。
10. **「重算 = gradient checkpointing，所以反向一定变慢」。** Rabe & Staats 的 checkpoint 版在 TPU 上确实慢 30–35%（Table 3），但 FA1 的反向比标准更快（Fig. 2），因为只重算 $\mathbf P$（$2N^2d$ 个白送的 Tensor Core FLOPs）并省掉 $O(N^2)$ 的 HBM 往返（本文 §2.5 的字节账）。
11. **「logsumexp 可能溢出」。** $L=m+\log\ell$，$1\le\ell\le N$（Milakov §3），$L\in[m, m+\log N]$，且 $\mathbf S-L\le0$ 使 $\exp$ 参数非正。反向 `exp(qk*scale - lse)` 不需要再减最大值。
12. **「FA3 的 FP8 精度主要靠块量化」。** Table 3 消融：去掉块量化 9.3e-3 vs 完整 9.1e-3，去掉 incoherent processing 直接退回 2.4e-2。在这个 outlier 分布下起作用的主要是 Hadamard 旋转。
13. **「A100 SRAM 带宽 19 TB/s」是精确数字。** FA1 §2.1 原文是「estimated around 19TB/s」，并引 [44,45]。
14. **「FlashAttention 前向 HBM 流量是 $O(N)$」。** 只有在 $\mathbf K,\mathbf V$ 整体能放进 SRAM（$T_c=1$）时才是；一般是 $\Theta(N^2d^2/M)$，仍然是 $N$ 的平方——只是系数 $d^2/M$ 比标准的 1 小很多倍（FA1 Thm. 2；本文 §2.4 表里 FA1 序那列的比值饱和在 ~$M/d^2$）。

## 6. 与本专栏其他文章的接口

**已有文章里讲过、本文只需引用：**

- `src/content/posts/llm-parallel-overview.mdx` 上下文并行一节（:154-166）已经写出单 query 的 attention 公式、online softmax 的动机（「数值稳定要减最大值而最大值要看完全部 $j$」）、三元组 $(m,l,O)$ 和合并公式 $m'=\max(m,m_j),\ l'=le^{m-m'}+l_je^{m_j-m'},\ O'=Oe^{m-m'}+O_je^{m_j-m'}$，并说「合并顺序任意」、「也是 FlashAttention 的核心」。**接口：** 那里写的正是 FA2 形式（$O$ 未归一化）的合并算子；本文（性能篇）应把它当作已知，只补三件那篇没讲的事：(a) 为什么这个算子是结合、交换的（真值是 $\sum e^{s_j}$ 与 $\sum e^{s_j}v_j$，$\oplus$ 只是换基准的加法，本文 §2.2 的「补」）；(b) 同一个算子在三个尺度上出现——tile 内（FA 前向）、thread block 间（split-KV `combine_attn_seqk_parallel` / flash-decoding）、GPU 间（ring attention）；(c) 只存 $L$ 而不存 $(m,l)$ 的等价性。建议在 CP 文章里链到本文的这一小节，本文链回 CP 文章拿公式，不重复推。
- `llm-parallel-overview.mdx:32` 用 Megatron 激活重计算论文（arXiv 2205.05198）的公式：每层激活约 $sbd(34+5as/d)$ 字节；`:152` 说 CP 的动机是「$5as^2b/d$ 那一项随 $S$ 平方增长」。**接口/需要注意：** 那 $5as/d$ 项是 $\mathbf S$（fp16, $2as^2b$）、dropout mask（$as^2b$）、$\mathbf P$（$2as^2b$）之和，即**假设 attention 矩阵被物化**。用 FlashAttention 后这一项消失（只剩每头每 query 4 B 的 $L$，即 $4abs$），CP 文章的那句动机严格说应改为「即使用了 FlashAttention，$Q,K,V$、注意力输出等 $O(sbd)$ 的激活仍随 $S$ 线性增长」或明确说「不用 FA 时」。本文写完后应回去核一下那句话。
- `llm-memory-ledger.mdx:35` 的账本按「每 token 多少个值」数，注意力层列的是「输入、Q、K、V、注意力输出、门」，没有 $N^2$ 项——**隐含假设了 FlashAttention**。本文可以给账本提供一行脚注：FA 每层多存 $b\cdot h\cdot S\cdot 4$ B 的 LSE，可忽略；如果不用 FA 则要加 $(2+1+2)\,a s^2 b$ 字节。
- `llm-memory-ledger.mdx`、`kimi-k3-09-memory.mdx:64-68`「重算、量化、offload 都是存储策略」。FlashAttention 的反向重算是这个框架里最干净的例子：重算的算术强度（$d$ FLOP/B）远低于 A100 的平衡点（~200 FLOP/B），所以是「白送」的（本文 §2.5）。本文应给出这个判据，账本文章可引用。
- `kimi-k3-04-attnres.mdx:173-186` 推理两阶段用了同一个合并公式（写成 $h_l=\frac{e^{m^{(1)}-m}o^{(1)}+e^{m^{(2)}-m}o^{(2)}}{e^{m^{(1)}-m}\ell^{(1)}+e^{m^{(2)}-m}\ell^{(2)}}$）。**接口：** 那是 K3 特有应用，本文只需在「同一算子的多个尺度」处加一句链接。
- `kimi-k3-03-gated-mla.mdx:93`：K3 提到「flash attention 里存在有偏的舍入误差」，采用 Qiu & Yao 的方法训练时把 attention 输出保持 FP32，并重新设计训练 kernel 让输出 tile 和 KV 暂存重叠。**接口：** 本文讲 FA3 Table 3 的误差数字（fp32 中间量使 FA 比标准更准）时，应注明「另一类问题——bf16 输出的舍入偏差——见 K3 第 3 篇」，不在本文展开。`:145` 的「v 补零到 192 再切回」是 FA 对 $d_q\ne d_v$ 的限制（FA3 `hopper` 已支持 `headdim_v` 不同，`tile_size.h:18-21` 有 `headdim_v == 512/256` 分支），可作一句注。
- `deepseek-v4-03-hybrid-attention.mdx:101`：attention sink 是「online softmax 结束后的一行 `sum_exp[i] += exp(attn_sink[i] - scores_max[i])`」。**接口：** 这正是把 sink 当成一个 value 为零的虚拟 key 加进 $\ell$，用本文 §2.2 的三元组语言一句话就能解释（$\ell\leftarrow\ell+e^{z-m}$，$\mathbf o$ 不变）。留给 V4 文章，本文只在合并算子处点一下。
- `llm-serving-cache.mdx`：解码阶段的 split-KV / flash-decoding（`flash_fwd_splitkv_combine_kernel`，`softmax_lse_accum/out_accum`）用的是同一个合并算子，但动机是 occupancy 而不是 HBM 流量；FA3 §5 也说「optimizing for LLM inference」是未来工作。**留给推理文章**，本文只指出接口：合并算子 + 存 $L$ 使得任何按 KV 切分的部分结果都可以事后合并。
- FA2 §3.2 的 causal 负载不均与 CP 文章 `:174` 的 zigzag 切分是同一个问题（对角线下三角）在两个粒度上的表现；FA3 代码用 LPT 调度（`LPT = Is_causal || Is_local`）。本文讲块跳过时链过去。

**本文该讲、别处没讲的：** IO 复杂度定理与字节账（§2.4）；反向的解析推导与 $D_i=do_i^\top o_i$ 技巧（§2.5）；重算 vs 存的算术强度判据（§2.5）；非矩阵乘瓶颈的数字（§2.6, §2.10）；FA1→FA2→FA3 各改了什么（§2.6–2.12）；代码里 LSE 的保存与重算 $\mathbf P$ 的具体行（§3）。

**留给别的文章的：** ring attention 的反向与 zigzag（CP 文章第 5 篇预告 `llm-parallel-overview.mdx:240`）；flash-decoding / paged KV（推理缓存）；FP8 训练的一般问题（可能单独一篇）；MLA 的吸收与 FlashMLA、$d_q\ne d_v$（K3/V4 模型篇）；block-sparse FlashAttention（FA1 §3.3 Prop. 4，本文一句话带过）。

## 7. 图的建议

1. **「两条 HBM 流量账」的数据流图。** 左：标准 attention（FA1 Alg. 0）三个 kernel，HBM↔SRAM 之间画出每一笔读写并标字节：$\mathbf Q,\mathbf K$（$2Nd\cdot2$）→ $\mathbf S$ 写（$N^2\cdot2$）→ $\mathbf S$ 读、$\mathbf P$ 写（$2N^2\cdot2$）→ $\mathbf P,\mathbf V$ 读、$\mathbf O$ 写。右：FlashAttention（FA2 循环序）一个 kernel，$\mathbf Q_i$ 读一次驻留，$\mathbf K_j,\mathbf V_j$ 流过 SRAM，$\mathbf S_{ij},\tilde{\mathbf P}_{ij}$ 只在片上（画成虚线框），出口只有 $\mathbf O_i$ 和 $L_i$。下方一条小表用 $N$=4096、$d$=64 的实际字节（136 MB vs 2.1 MB）。要表达的机制：加速不是因为算得少，而是因为 $N^2$ 的东西从没过 HBM；顺便标出 FA1 序里 $\mathbf O_i,\ell_i,m_i$ 的 $T_c$ 次往返（用灰色箭头），解释 $\Theta(N^2d^2/M)$ 的来源。
2. **「一个算子、三个尺度」。** 中心画三元组合并算子 $\oplus$：两个 $(m,\ell,\mathbf o)$ 进、一个出，三行公式。三条支路：(a) FA 前向 tile 循环——$\oplus$ 沿 $j$ 顺序作用于 $\mathbf Q_i$ 行的部分结果（本文）；(b) split-KV / flash-decoding——多个 thread block 各算一段 KV，combine kernel 用 $\oplus$ 合并（推理文章）；(c) ring attention——$C$ 张卡轮转 KV，每步 $\oplus$（CP 文章）。旁边标注「反向只需 $L=m+\log\ell$」。要表达的机制：结合律/交换律使分块、并行、跨卡三件事共用同一数学；这张图可以在三篇文章里复用（放 `src/components/llm/`）。
3. **FA3 的时间线（Gantt）。** 横轴迭代 $j$，三条泳道：producer warpgroup（TMA 装 $\mathbf K_j,\mathbf V_j$ 进 $s$=2 级环形缓冲）、consumer WG1、consumer WG2。每个 consumer 泳道内用两种颜色区分 Tensor Core（GEMM0 $\mathbf Q\mathbf K^\top$、GEMM1 $\mathbf P\mathbf V$）和 MUFU/FMA（softmax）。画出：pingpong——WG1 的 softmax 与 WG2 的 GEMM 对齐；两级流水——WG 内第 $j$ 轮 GEMM1 与第 $j+1$ 轮 softmax 重叠（FA3 Alg. 2 line 11 与 13）。左侧一个小条形图：H100 上 $d$=128 时 exp 的周期占矩阵乘的 50%（FA3 §3.1）——这是为什么必须重叠而不是像 FA2 那样只「减少」。要表达的机制：FA2 到 FA3 的加速来自把低吞吐单元的工作藏进高吞吐单元的阴影里。

（备选：反向的数据流图——存什么（$\mathbf O$, $L$, RNG 状态）、重算什么（$\mathbf S,\mathbf P$, dropout mask）、五个 GEMM 的顺序与 $D_i=do_i^\top o_i$ 的位置，标出 $\mathbf{dK}_j,\mathbf{dV}_j$ 片上累加与 $\mathbf{dQ}_i$ 跨 block atomic add。若篇幅够可作第 4 张。）

## 8. 待确认 / 没查到的点

1. **FA1 实际 CUDA kernel 的循环顺序。** 论文 Alg. 1 外层 KV；FA2 脚注 3 说交换顺序「最先由 Tillet 在 Triton 里实现」。FA1 的 v1 kernel（基于 Apex FMHA，FA1 App. E.4 有对比）不在当前仓库，未能核实实现是否与 Alg. 1 一致。
2. **FA1 Fig. 2 中图的具体数值**（块大小 vs HBM 访问 vs 时间）只有文字描述，图数据未提取。
3. **Fig. 2 左表 40.3 GB 的构成。** 本文 §2.4 用裸公式算同一配置得 25 GB（标准）/1.6 GB（FA），差额推测来自 dropout mask、padding mask 与 dropout 后 $\mathbf P$ 副本，未核实。
4. **A100「非矩阵乘 19.5 TFLOPs」是 fp32 FMA 峰值**，exp 走 MUFU 的吞吐更低。补算：A100 SFU 16 op/SM/clk × 108 SM × 1.41 GHz ≈ 2.4 TFLOPs（按 FA3 脚注 5 对 H100 的算法类推），FA2 论文没有用这个口径，本文 §2.6 的「每 op ~6%」用的是 16× 这一保守口径。若要精确应查 CUDA C Programming Guide 的 throughput 表。
5. **FA2「1.7–1.8× causal 加速」的实验条件**（$N$、$d$）论文未给。
6. **FA3 FP8 的具体 TFLOPs**：正文只有「close to 1.2 PFLOPs/s」，数字在 Fig. 7/Fig. 9 里；哪个 $d$、$N$ 达到未提取。FA3 §1 脚注 2：$d$=64 FP8 FA3 领先 cuDNN，$d$=128/256 非 causal 持平、causal 落后。
7. **FA3 论文正文没有给 tile 大小**；本文 §2.10 的 tile 数字来自当前代码 `hopper/tile_size.h`，比论文（2024-07）新了两年多，含 persistent scheduler、LPT、`headdim_v ≠ headdim`、paged KV 等论文没有的东西。写作时要区分「论文的 FA3」和「今天仓库里的 FA3」。
8. **FA2 论文 §3.1.1 的 $\mathrm{diag}(e^{m^{(1)}-m^{(2)}})^{-1}$ 记号。** 按 Alg. 1 line 9/10 和代码，缩放因子是 $e^{m_{\rm old}-m_{\rm new}}$ 直接相乘；原文的 $^{-1}$ 疑为记号笔误或 $\mathrm{diag}(\cdot)^{-1}$ 与前一式 $\mathrm{diag}(\ell^{(1)}/\ell^{(2)})^{-1}$ 平行的写法。本文按代码语义。
9. **Milakov 的 $\oplus$ 结合律/交换律证明**论文省略（§3.1「for brevity」），本文 §2.1/2.2 的「补」是自己写的。
10. **`flash_attn_triton.py` 已是旧实现**（文件头：只在 A100 测过，反向不确定无竟态），且不是 FA2 CUDA 的逐行对应；Triton 教程则是随 Triton 演进的（带 `warp_specialize`、Blackwell 分支）。两者都只当「可读的参考」，CUDA 的 tile/warp 数字以 `csrc/`、`hopper/` 为准。
11. **FA1 §3.2 说「$M$ around 100KB」而 §2.1 说 192KB/SM**——前者可能指单个 thread block 可用的 smem（A100 每 block 最大 164 KB，可配置），后者是 SM 的物理容量。未在论文里找到解释。
12. **Rabe & Staats 与 FA 的速度比较**（FA1 App. B.5「FA 快 2–4×，Rabe & Staats 与标准相当或略慢」）是在不同硬件上（GPU vs TPU）的定性比较，Rabe & Staats §6 自己也说 TPU 上标准 attention 已平衡 FLOPs 与带宽。不宜写成同一硬件上的对比。
