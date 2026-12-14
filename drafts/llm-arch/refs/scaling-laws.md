# scaling law 与训练配比：从 Kaplan 到 Chinchilla，再到重复数据、推理成本与 MoE

> 一手资料精读笔记，供后续写作用，不是博客正文。
> 所有结论标出处：论文用「简称 §节 / Eq. / Table / Fig.」，代码用「仓库 路径 函数名」。自己补的推导标「（补）」，并给出可复核的算式。
> 本地缓存：PDF→txt 在 scratchpad `2001.08361.txt` 等；代码在 scratchpad `code/analyzing-chinchilla/`（commit 9225883）、`code/datablations/`（commit 1370131）、`code/resolving-scaling-law-discrepancies/`（commit 0dc60d9）。

## 0. 一句话：这篇要解决什么问题

给定一笔训练算力 $C$，把它切成「模型多大 $N$」和「训练多少 token $D$」两份，怎么切损失最低——这是 scaling law 要回答的**唯一**一个工程问题。围绕它有五件事必须讲清楚：$C \approx 6ND$ 这个换算的逐项来源和失效条件；从 $L = E + A/N^\alpha + B/D^\beta$ 加约束推出 $N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$ 的完整过程；Kaplan 的 $C^{0.73}$ 与 Chinchilla 的 $C^{0.5}$ 为什么差这么多（答案不是「学习率 schedule」，而是三件互相独立的事）；数据不够时重复训练的折价公式；以及把推理成本和 MoE 稀疏度放进目标函数之后最优点往哪偏。

## 1. 一手资料清单（URL + 版本 + 读了哪些部分）

| 编号 | 论文 / 仓库 | 版本 | 读了哪些部分 |
|---|---|---|---|
| **K20** | Kaplan et al., *Scaling Laws for Neural Language Models*, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | v1, 2020-01-23 | §1.2 三条幂律与 Eq.(1.1)–(1.8)；§2.1 Table 1 参数/FLOPs 逐项；§3.2–3.3；§4.1 Eq.(4.1)；§5.1 临界 batch；§6.1–6.3 Eq.(6.1)–(6.8)；Appendix A Table 4/5/6；Appendix B Eq.(B.1)–(B.16)；Appendix D.6 学习率 schedule |
| **CC22** | Hoffmann et al., *Training Compute-Optimal LLMs*（Chinchilla）, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | v1, 2022-03-29 | §2 相关工作里对 K20 的三点批评；§3.1/3.2/3.3 三种方法；§3.4 Table 2/3；§4 Chinchilla 配置；Appendix D.1–D.4（含 Eq.(10) 拟合值、Eq.(11) LSE 目标、与 K20 的 head-to-head）；Appendix F Table A4（精确 FLOPs vs $6ND$） |
| **EP24** | Besiroglu et al. (Epoch AI), *Chinchilla Scaling: A replication attempt*, [arXiv:2404.10102](https://arxiv.org/abs/2404.10102) | v2, 2024-05-15 | 全文：§2 数据重建；§3 Eq.(3)(4) 与 Table 1；§3.1 两个原因（四舍五入 + 优化器早停）；§3.2 置信区间；§3.3 70 vs 20 tokens/param；Appendix A.1 Table 3、A.2 似然比检验 |
| **PW24** | Porian, Wortsman, Jitsev, Schmidt, Carmon, *Resolving Discrepancies in Compute-Optimal Scaling of LMs*, [arXiv:2406.19146](https://arxiv.org/abs/2406.19146) | v4, 2025-01-19（NeurIPS 2024） | §1 三因子；§2 记号与 Eq.(1)–(4)；§3.1–3.5 逐步修正 + Table 1；§4.1–4.2；§5.1–5.2；Appendix B Eq.(5)(6)(7) 与 Table 2（$N$/$N_{\text{eff}}$/$N_{\text{Kaplan}}$） |
| **MU23** | Muennighoff et al., *Scaling Data-Constrained Language Models*, [arXiv:2305.16264](https://arxiv.org/abs/2305.16264) | v4（NeurIPS 2023） | 摘要；§3 Eq.(4)(5)(6)；§4 实验设置；§5 分配；§6 回报（4 epoch / 16 epoch / 40 epoch 三个数）；Appendix A Eq.(16)(17) 与拟合值；Appendix B Eq.(19)(20)(21) C4 系数 |
| **SF24** | Sardana, Portes, Doubov, Frankle, *Beyond Chinchilla-Optimal: Accounting for Inference*, [arXiv:2401.00448](https://arxiv.org/abs/2401.00448) | v3, 2025-04-14（ICML 2024） | §2 Eq.(1)(2)(3)；§3 实验；§5 Table 1 极端配比重拟合；§6 Eq.(5)(6) 成本模型；Appendix A Theorem A.1 与 Eq.(7)–(12)；Appendix B.1 Table 2、B.2 Table 3 |
| **CL22** | Clark et al., *Unified Scaling Laws for Routed Language Models*, [arXiv:2202.01169](https://arxiv.org/abs/2202.01169) | v2, 2022-02-09 | §2 记号（$N$ vs $P$ vs $F$）；§4.1–4.4 Eq.(4)–(10) 与 Eq.(1)(2)；§5.1 Eq.(11)(12) EPC；§5.2 Eq.(13) $N_{\text{cutoff}}$；Table 1、Table 3 |
| **KR24** | Krajewski, Ludziejewski et al., *Scaling Laws for Fine-Grained Mixture of Experts*, [arXiv:2402.07871](https://arxiv.org/abs/2402.07871) | v1, 2024-02-12 | §3.2；§4 granularity/expansion rate 定义 Eq.(3)；§5.1–5.4 Eq.(4)–(9) 与 Table 1；§6.1–6.3 Eq.(10) 与 Table 2；§7 讨论 |
| **LU25** | Ludziejewski, Pióro, Krajewski et al., *Joint MoE Scaling Laws*, [arXiv:2502.05172](https://arxiv.org/abs/2502.05172) | v2, 2025-02-19 | §1 Eq.(1)；§3 Eq.(2)–(6)；§4.1 Eq.(7) 与 Table 1；§4.2–4.5 Finding 1/2/3、Table 2、rule of thumb；§5 拟合设置；Appendix B Table 3/4 |
| **DS24** | DeepSeek-AI, *DeepSeek LLM: Scaling Open-Source LMs with Longtermism*, [arXiv:2401.02954](https://arxiv.org/abs/2401.02954) | v1, 2024-01-05 | §3.1 Eq.(1) 超参 scaling；§3.2 Eq.(2)(3)(4) 与 Table 3（$6N_1$/$6N_2$/$M$）；§3.3 Table 4（数据质量改变指数） |
| **L3** | Grattafiori et al., *The Llama 3 Herd of Models*（本地 `llama3.txt`） | 2024 | §3.2.1 scaling law 实验：IsoFLOP + $N^\star(C) = AC^\alpha$，$(\alpha, A) = (0.537, 0.299)$，外推到 $3.8\times10^{25}$ FLOPs |
| 代码 A | `epoch-research/analyzing-chinchilla`（EP24 复现） | 9225883 | `data_analysis.ipynb` cell 16/18：Huber-as-likelihood、未四舍五入的 Hoffmann 参数 |
| 代码 B | `huggingface/datablations`（MU23 复现） | 1370131 | `utils/flops-params_py.py`；`utils/parametric_fit.ipynb`；`plotstables/return_alloc.ipynb` `scaling_law()` |
| 代码 C | `formll/resolving-scaling-law-discrepancies`（PW24） | 0dc60d9 | `data.py` `process_big_df` / `precise_flops_per_token_chinchilla`；`configs.py` 三种 FLOPs 口径；`analysis.py` `power_law_fit` |

---

## 2. 核心机制与推导

### 2.1 先把记号和「口径」钉死：$N$ 有四种数法，$C$ 有两种

整个领域的混乱有一半来自 $N$ 到底数什么。至少四种口径在流通（PW24 §2、Appendix B、Table 2；DS24 §3.2 Eq.(2)）：

| 记号 | 含义 | 谁在用 |
|---|---|---|
| $N_{\text{Kaplan}}$ | 所有线性层参数，**不含 embedding，也不含 LM head（de-embedding）** | K20 §2.1 Eq.(2.1)：$N \approx 2 d\, n_{\text{layer}} (2 d_{\text{attn}} + d_{\text{ff}}) = 12\, n_{\text{layer}} d^2$ |
| $N$ | 所有线性层参数，**不含 embedding，含 head** | PW24 §2 Eq.(5)；MU23、Gadre 等 |
| $N_2$ / $N'$ | 全部参数（含 embedding 与 head） | CC22 的方法 3（PW24 Appendix B 指出：$N' = N + dv$）；DS24 的 $N_2$ |
| $N_{\text{eff}}$ | $N + n_{\text{ctx}} d\, n_{\text{layer}}$，把注意力那部分算力折算成「等效参数」 | PW24 Eq.(6)；CC22 的方法 1、2 实质上用的是这个 |

以及 DeepSeek 干脆放弃参数量，直接用**每 token 非 embedding FLOPs** $M$（DS24 §3.2 Eq.(2)）：

$$
6N_1 = 72\, n_{\text{layer}} d^2,\qquad
6N_2 = 72\, n_{\text{layer}} d^2 + 6\, n_{\text{vocab}} d,\qquad
M = 72\, n_{\text{layer}} d^2 + 12\, n_{\text{layer}} d\, l_{\text{seq}}
$$

于是算力约束从 $C = 6ND$ 变成 $C = MD$。DS24 Table 3 给出三者的比值：$n_{\text{layer}}=8, d=512, n_{\text{vocab}}=102400, l_{\text{seq}}=4096$ 时 $6N_1/M = 0.43$、$6N_2/M = 1.32$；到 $n_{\text{layer}}=80, d=8192$ 才收敛到 $0.92$ / $0.94$。**小模型上口径差异高达 50%+，这是拟合曲线时的系统误差源。**

$C$ 也有两种：K20 里 $C$ 是「实际用掉的 FLOPs」，$C_{\min}$ 是「在足够小的 batch（$B \ll B_{\text{crit}}$）下达到同样结果所需的 FLOPs」，两者靠 K20 Eq.(5.5) 换算。K20 Table 5/6 里的 $p_N = 0.73$ 是对 $C_{\min}$ 的指数，而 Fig. 14 左图的**原始**拟合是 $N \propto C^{0.88}$（PW24 §3.1 引作对照，并在 Table 1 里把 $0.88$ 记为 "Kaplan et al."、$0.73$ 记为 "Adjusted Kaplan et al."）。写文章时这两个数不能混。

### 2.2 $C \approx 6ND$ 的逐项来源，以及注意力项什么时候不能扔（补全推导）

**（补）单个线性层。** 权重 $W \in \mathbb{R}^{m\times n}$ 作用在一个 token 上，是一次矩阵-向量乘，做 $mn$ 次乘加 = $2mn$ FLOPs（K20 §2.1：「the factor of two comes from the multiply-accumulate operation」）。所以**前向权重部分 = $2 \times$ 参数量**。

**（补）逐层拆开**（标准 pre-LN Transformer，$d_{\text{attn}} = d$，$d_{\text{ff}} = 4d$）：

| 部件 | 参数 | 前向 FLOPs/token |
|---|---|---|
| QKV 投影 | $3d^2$ | $6d^2$ |
| 输出投影 | $d^2$ | $2d^2$ |
| FFN 两个矩阵 | $2 \cdot d \cdot 4d = 8d^2$ | $16d^2$ |
| **每层小计** | $12d^2$ | $24d^2 = 2\times$ 参数 |

对上 K20 Table 1 的逐行（Attention: QKV $= n_{\text{layer}} d\,3d_{\text{attn}}$ 参数、$2 n_{\text{layer}} d\,3d_{\text{attn}}$ FLOPs；Feedforward $= n_{\text{layer}} 2 d d_{\text{ff}}$ 参数、$2 n_{\text{layer}} 2 d d_{\text{ff}}$ FLOPs），完全一致。

**（补）反向为什么是前向的 2 倍。** 对每个线性层 $y = Wx$，反向要算两件事：$\partial L/\partial x = W^\top \partial L/\partial y$（$2mn$）和 $\partial L/\partial W = \partial L/\partial y \cdot x^\top$（$2mn$），合计 $4mn = 2\times$ 前向的 $2mn$。K20 §2.1 只写「approximately twice the compute as the forwards pass」，这里补上是哪两个矩阵乘。

$$
\boxed{C \approx (1+2)\times 2N \times D = 6ND}
$$

**注意力那一项。** K20 Table 1 的 "Attention: Mask" 行给的是每 token 每层前向 $2 n_{\text{layer}} n_{\text{ctx}} d_{\text{attn}}$，即每层 $2 s d$。

（补）这个 $2sd$ 怎么来的：$QK^\top$ 对一个 query 要和 $s$ 个 key 做内积，$2 s d$；$PV$ 同样 $2 s d$；两项合计 $4sd$。但因果掩码下一个 token 平均只看 $s/2$ 个位置，所以平均值是 $2sd$。**K20 的 $2sd$ 已经含了因果性的 1/2 因子。** PW24 Appendix B 明确指出：CC22 和 DS24 都用了 $2\times$ K20 的值（DS24 的 $M$ 里是 $12 n_{\text{layer}} d\, l_{\text{seq}}$，对应前向 $4sd$），「we believe this is likely because they do not account for the fact that the attention is causal」。

加上反向，注意力项每 token 是 $6\, n_{\text{layer}} s\, d$（K20/因果口径）。于是 PW24 Eq.(6) 定义

$$
N_{\text{eff}} \;:=\; N + n_{\text{ctx}}\, d\, n_{\text{layer}},\qquad C \approx 6 N_{\text{eff}} D .
$$

**（补）临界比值。** 注意力项相对 $6N$ 的占比

$$
r \;=\; \frac{6\, n_{\text{layer}} s\, d}{6N} \;=\; \frac{n_{\text{layer}} s\, d}{N}
\;\xrightarrow[\;N = 12 n_{\text{layer}} d^2\;]{}\;
\boxed{r = \frac{s}{12\,d}}
$$

K20 §2.1 的原话是「For contexts and models with $d_{\text{model}} > n_{\text{ctx}}/12$, the context-dependent computational cost per token is a relatively small fraction」。注意：$d = s/12$ 时 $r = 1$，即注意力项和 $6N$ **一样大**，所以这句话字面读是站不住的，真正能用的是上面的 $r = s/(12d)$，要 $r \le 10\%$ 得 $d \gtrsim 0.83 s$。（补）代几个真数：

| 模型/设置 | $s$ | $d$ | $r = s/(12d)$ |
|---|---|---|---|
| K20 自己的实验（大部分） | 1024 | 1024 | 8.3% |
| PW24 最大模型（depth 30, width 1504） | 2048 | 1504 | 11.3%（论文 Table 2 实测 $N_{\text{eff}}/N$ = +10.2%，因其 $N$ 含 head） |
| PW24 最小模型（depth 3, width 96） | 2048 | 96 | 论文 Table 2 实测 +11.4% |
| DeepSeek-V3 类（$d$=7168，4K 窗口） | 4096 | 7168 | 4.8% |
| Llama-3 405B（$d$=16384，8K 训练窗口） | 8192 | 16384 | 4.2% |
| **长上下文（128K，$d$=7168）** | 131072 | 7168 | **152%** |

结论：**训练窗口 $\le$ 隐藏维时 $6ND$ 误差在 10% 以内，长上下文（$s \gg d$）下 $6ND$ 会低估 2.5 倍以上。** PW24 Table 2 还给出 $N_{\text{eff}}/N$ 在他们的模型网格上是 1.1 → 1.2 → 1.1 的**非单调**曲线，并指出「had this ratio been completely constant, there would have been essentially no difference between working with $N$ and $N_{\text{eff}}$」——因为常数因子在 log-log 里只是平移。真正伤人的是**随规模变化**的偏差。

顺带：GQA 只减 KV cache，不减 $QK^\top$/$PV$ 的 FLOPs（K 被广播到所有 query head），所以上式里的 $d$ 仍是 $n_{\text{head}} d_{\text{head}}$。

CC22 Appendix F Table A4 给了精确 FLOPs 与 $6ND$ 的实测比值：73M → 1.03，305M → 1.10，552M → 1.08，1.1B → 1.04，1.6B → 1.03，6.8B → 0.99。他们的结论是「the differences in FLOP calculation to be very small and they do not impact our analysis」。注意 1.10 出现在 305M 而不是最小的 73M——同样是非单调。

### 2.3 K20 的三条幂律

K20 §1.2，三条各自在「另外两个不是瓶颈」时成立：

$$
L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N},\quad \alpha_N \approx 0.076,\ N_c \approx 8.8\times10^{13}\ \text{(non-embedding params)}\tag{K20 1.1}
$$
$$
L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D},\quad \alpha_D \approx 0.095,\ D_c \approx 5.4\times10^{13}\ \text{tokens}\tag{K20 1.2}
$$
$$
L(C_{\min}) = \left(\frac{C_c^{\min}}{C_{\min}}\right)^{\alpha_C^{\min}},\quad \alpha_C^{\min} \approx 0.050,\ C_c^{\min} \approx 3.1\times10^8\ \text{PF-days}\tag{K20 1.3}
$$

Appendix A Table 5 的完整拟合表（含未调 batch 的版本）：$\alpha_N = 0.076$、$\alpha_D = 0.095$、$\alpha_C = 0.057$（$C_c = 1.6\times10^7$ PF-days）、$\alpha_C^{\min} = 0.050$、$\alpha_B = 0.21$（$B_* = 2.1\times10^8$ tokens）、$\alpha_S = 0.76$（$S_c = 2.1\times10^3$ steps）。

三条重要的补充式：

- **临界 batch size**（K20 Eq.(1.4)，§5.1）：$B_{\text{crit}}(L) = B_*/L^{1/\alpha_B}$，$B_* \approx 2\times10^8$ tokens，$\alpha_B \approx 0.21$。收敛时最大模型约 1–2M token/batch。
- **联合 $L(N,D)$**（K20 Eq.(1.5)/(4.1)）：
  $$L(N,D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}$$
  三条构造原则见 §4.1：(1) 换 tokenizer 只应整体缩放 loss；(2) $N\to\infty$ 回到 $L(D)$，$D\to\infty$ 回到 $L(N)$；(3) 在 $D=\infty$ 处解析，可按 $1/D$ 整数幂展开（原文自承第三条的理论依据「significantly weaker」）。
  推论：**要不过拟合，$D \propto N^{\alpha_N/\alpha_D} = N^{0.74}$**，即「模型放大 8×，数据只需放大 $8^{0.74} \approx 5\times$」（K20 §1.1）。
- **$L(N,S)$**（K20 Eq.(1.6)）：$L(N,S) = (N_c/N)^{\alpha_N} + (S_c/S_{\min}(S))^{\alpha_S}$，$S_c \approx 2.1\times10^3$，$\alpha_S \approx 0.76$。

注意 K20 的 $L(N,D)$ 与 CC22 的 $E + A/N^\alpha + B/D^\beta$ 是**两个不同的函数形式**：K20 没有不可约项 $E$（$N,D\to\infty$ 时 loss → 0），CC22 有。这也是 K20 §6.3 会推出「矛盾」的原因。

### 2.4 K20 怎么得到 $N \propto C^{0.73}$

两条路，K20 都走了：

**经验路（§6.1）**：直接在 Fig. 14 左图上拟合 $N(C_{\min}) \propto C_{\min}^{0.73}$（Eq.(6.1)），Table 6 给 $N_{\text{opt}} = 1.3\times10^9 \cdot C_{\min}^{0.73}$。再由 $C_{\min} \equiv 6 N B_{\text{crit}} S$ 和 $B \propto L^{-4.8}$、$L \propto C_{\min}^{-0.05}$ 推出 $B_{\text{crit}} \propto C_{\min}^{0.24}$，于是 $S_{\min} \propto C_{\min}^{0.03}$（Eq.(6.2)），$D_{\text{opt}} \propto C_{\min}^{0.27}$（Table 6：$D_{\text{opt}} = 2\times10^{10}\cdot C_{\min}^{0.27}$）。

**理论路（§6.2 + Appendix B）**：从 $L(N,S) = (N_c/N)^{\alpha_N} + (S_c/S)^{\alpha_S}$ 出发，代 $S = C/(6NB(L))$，$B(L) = B_*/L^{1/\alpha_B}$，得 K20 Eq.(B.3)：

$$
L(N,C) = \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{6 B_* S_c N}{L^{1/\alpha_B} C}\right)^{\alpha_S}
$$

固定 $C$ 对 $N$ 求导置零，得 Eq.(B.4)：$\dfrac{\alpha_N}{\alpha_S}\left(\dfrac{N_c}{N}\right)^{\alpha_N} = \left(\dfrac{6B_*S_c N}{L^{1/\alpha_B}C}\right)^{\alpha_S}$。代回得两个漂亮结论：

- Eq.(B.5)：$L(N_{\text{eff}}(C), C) = (1 + \alpha_N/\alpha_S)\, L(N_{\text{eff}}, \infty)$ ——**算力最优训练应该停在收敛损失之上约 $\alpha_N/\alpha_S \approx 10\%$ 的位置**。
- Eq.(B.7)/(1.8)：$\alpha_C^{\min} = 1/(1/\alpha_S + 1/\alpha_B + 1/\alpha_N)$。（补）代 $\alpha_S=0.76,\alpha_B=0.21,\alpha_N=0.076$：$1/0.76 + 1/0.21 + 1/0.076 = 1.316+4.762+13.158 = 19.236$，倒数 $= 0.052$（正文 Eq.(6.4) 写 $\approx 0.054$，Appendix B.7 写 $\approx 0.052$，Table 5 的拟合值 $0.050$）。
- Eq.(6.5)/(B.9)：$N(C_{\min}) \propto C_{\min}^{\alpha_C^{\min}/\alpha_N} \approx C_{\min}^{0.71}$。（补）$0.054/0.076 = 0.711$；用拟合的 $0.050$ 则是 $0.658$。经验值 $0.73$ 落在中间。

K20 Appendix B.3 还给了一个有意思的对照：算力最优（$f = \alpha_N/\alpha_S \approx 10\%$）相对研究者习惯的 $f' = 2\%$，用 **2.7× 更多参数、7.7× 更少的更新步、65% 更少算力**达到同一 loss（Eq.(B.12)–(B.14)）。B.4 Eq.(B.16) 给出偏离最优 size 的代价：**0.6×–2.2× 最优 size 之内只有很小的额外开销**。

**K20 自己发现的矛盾（§6.3）**：算力最优路径上 $D(C_{\min}) \approx 4\times10^{10} (C_{\min}/\text{PF-day})^{0.26}$（Eq.(6.7)，单 epoch、$C = 2C_{\min}$），但避免过拟合要求 $D \propto N^{0.74} \propto C_{\min}^{0.54}$（Eq.(6.6)）。前者涨得远比后者慢，于是 $L(C_{\min}) \propto C^{-0.050}$ 迟早会撞穿数据受限下的 $L(D(C_{\min})) \propto C^{-0.03}$。交点（Eq.(6.8)）：$C^* \sim 10^4$ PF-days、$N^* \sim 10^{12}$、$D^* \sim 10^{12}$、$L^* \sim 1.7$ nats/token，原文自承「highly uncertain, varying by an order of magnitude in either direction」。这是一条常被忽略的自我批评。

### 2.5 CC22 的三种方法各做了什么

三种方法共用一个数据集（MassiveText），但取点方式和拟合对象完全不同。

**方法 1（§3.1，"minimum over training curves"）**：固定一族模型（70M–10B），每个模型跑 **4 个不同长度**的 cosine schedule，衰减跨度差 16×。对每条训练曲线平滑后插值，得到「FLOPs → loss」的连续映射；在 1500 个 log 均匀的 FLOPs 值上取「哪个模型此刻 loss 最低」，再对 $(C, N^\star)$ 拟合幂律。结果 $a = 0.50$，$b = 0.50$（Table 2，bootstrap 80% 采样 100 次给出 10/90 分位 $(0.488, 0.502)$ 和 $(0.501, 0.512)$）。脚注 4 是关键：所选的点全部落在「training 的最后 15%」，说明**cosine 周期长度应当匹配训练 token 数**。

**方法 2（§3.2，IsoFLOP profiles）**：固定 9 个 FLOPs 预算（$6\times10^{18}$ 到 $3\times10^{21}$），每个预算下扫模型大小（最大到 16B），只看**最终** loss；对每条 IsoFLOP 曲线拟一条抛物线取谷底。$a = 0.49$，$b = 0.51$。脚注 7：cosine 周期设为与 token 数匹配。

**方法 3（§3.3，参数化拟合）**：把方法 1、2 全部 run 的最终 loss 拿来拟

$$
\hat L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}\tag{CC22 Eq.(2)}
$$

三项的解释（§3.3 + Appendix D.2 Eq.(9) 的风险分解）：$E$ = Bayes 风险 / 自然语言熵；$A/N^\alpha$ = 函数逼近误差（两层网络理论上 $\propto N^{-1/2}$，Siegel & Xu 2020）；$B/D^\beta$ = 单 epoch 随机逼近的次优性（SGD 收敛率下界 $\propto D^{-1/2}$，Robbins–Monro 1951）。**拟合出的 $\alpha, \beta$ 都小于 1/2**，原文说「Future models and training approaches should endeavor to increase these coefficients」。

拟合目标（CC22 Eq.(3) / Appendix D.2 Eq.(11)）：

$$
\min_{a,b,e,\alpha,\beta} \sum_{\text{Run } i} \mathrm{Huber}_\delta\Big(\mathrm{LSE}\big(a - \alpha\log N_i,\ b - \beta\log D_i,\ e\big) - \log L_i\Big),\quad \delta = 10^{-3}
$$

然后 $A, B, E = e^a, e^b, e^e$。用 L-BFGS，初始化网格 $\alpha,\beta \in \{0, 0.5, \ldots, 2\}$，$e \in \{-1,\ldots,1\}$，$a,b \in \{0,5,\ldots,25\}$。**结果（Appendix D.2 Eq.(10)）**：

$$
L(N,D) = 1.69 + \frac{406.4}{N^{0.34}} + \frac{410.7}{D^{0.28}}
$$

更精确的值藏在 arXiv TeX 源的注释里，EP24 §3 Eq.(4) 把它挖出来了：$E = 1.6934$、$A = 406.4$、$B = 410.7$、$\alpha = 0.33917084$、$\beta = 0.2849083$（代码 A `data_analysis.ipynb` cell 16 的 `true_params = np.array([6.0073404, 6.0179186, 0.5267228, 0.33917084, 0.2849083])`，是 $\log A,\log B,\log E,\alpha,\beta$）。

方法 3 给 $a = 0.46$、$b = 0.54$。CC22 §3.4 自己解释为什么方法 3 偏小：低算力点（$C \le 10^{21}$）残差大，Huber 把它们当离群点降权，而经验上 $C \to N_{\text{opt}}$ 的前沿有**负曲率**（Appendix E），于是拟合出的 $N_{\text{opt}}$ 偏低。

**三种方法的对照（CC22 Table 2）**：

| 方法 | $a$（$N_{\text{opt}} \propto C^a$） | $b$（$D_{\text{opt}} \propto C^b$） |
|---|---|---|
| 1. Minimum over training curves | 0.50 (0.488, 0.502) | 0.50 (0.501, 0.512) |
| 2. IsoFLOP profiles | 0.49 (0.462, 0.534) | 0.51 (0.483, 0.529) |
| 3. Parametric modelling | 0.46 (0.454, 0.455) | 0.54 (0.542, 0.543) |
| Kaplan et al. (2020) | 0.73 | 0.27 |

**CC22 Table 3（方法 1 的推荐配比）**——「20 tokens/param」这个口号的真正来源：

| 参数量 | FLOPs | Gopher 单位 | Tokens | （补）D/N |
|---|---|---|---|---|
| 400M | 1.92e19 | 1/29968 | 8.0B | 20.0 |
| 1B | 1.21e20 | 1/4761 | 20.2B | 20.2 |
| 10B | 1.23e22 | 1/46 | 205.1B | 20.5 |
| 67B | 5.76e23 | 1 | 1.5T | 22.4 |
| 175B | 3.85e24 | 6.7 | 3.7T | 21.1 |
| 280B | 9.90e24 | 17.2 | 5.9T | 21.1 |
| 520B | 3.43e25 | 59.5 | 11.0T | 21.2 |
| 1T | 1.27e26 | 221.3 | 21.2T | 21.2 |
| 10T | 1.30e28 | 22515.9 | 216.2T | 21.6 |

**Chinchilla 本身**（§4）：70B 参数、1.4T token，与 Gopher（280B / 300B token）等 FLOPs；用 AdamW 而非 Adam，optimizer state 里存更高精度的权重副本（Appendix G）。CC22 §3.4 的推荐区间是 40–70B，选 70B 是「dataset and computational efficiency considerations」。

**小规模 head-to-head（Appendix D.4）**：在 $10^{21}$ FLOPs 下，K20 的公式给 4.68B，CC22 方法 1 给 2.86B；实际训了 4.74B 和 2.80B（同 depth/width 比），batch 0.5M token，peak LR $1.5\times10^{-4}$ 衰减 10×。方法 1 预测的模型赢（Fig. A4）。

### 2.6 从 $L = E + A/N^\alpha + B/D^\beta$ 与 $C = 6ND$ 推最优分配（完整推导）

这是全篇最该讲全的一段。CC22 §3.4 Eq.(4) 只给了结果，中间步骤这里补上。

**问题**：$\min_{N,D} L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$ s.t. $6ND = C$。

**（补）方法一：拉格朗日乘子。** 令 $\mathcal{L} = E + AN^{-\alpha} + BD^{-\beta} - \lambda(6ND - C)$。

$$
\frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha-1} - 6\lambda D = 0
\quad\Longrightarrow\quad \alpha A N^{-\alpha} = -6\lambda ND
$$
$$
\frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta-1} - 6\lambda N = 0
\quad\Longrightarrow\quad \beta B D^{-\beta} = -6\lambda ND
$$

两式右端相同，于是得到**平衡条件**——这是整个 scaling law 的物理内核：

$$
\boxed{\alpha A N^{-\alpha} = \beta B D^{-\beta}}\tag{*}
$$

即：**最优点上，「模型不够大」这一项的损失贡献乘以 $\alpha$，恰好等于「数据不够多」那一项乘以 $\beta$。** 两个可约损失项按 $\beta : \alpha$ 的比例分配（$AN^{-\alpha} : BD^{-\beta} = \beta : \alpha$）。

**（补）方法二：一元代入（更直观，也是 K20 §6.2 的做法）。** 由约束 $D = C/(6N)$，

$$
L(N) = E + A N^{-\alpha} + B\left(\frac{6N}{C}\right)^{\beta},\qquad
\frac{dL}{dN} = -\alpha A N^{-\alpha - 1} + \beta B \left(\frac{6}{C}\right)^\beta N^{\beta - 1} = 0
$$

$$
\Longrightarrow\quad \alpha A N^{-\alpha} = \beta B (6N/C)^{\beta} = \beta B D^{-\beta}
$$

同样得到 (*)。（二阶导 $\frac{d^2L}{dN^2} = \alpha(\alpha+1)AN^{-\alpha-2} + \beta(\beta-1)B(6/C)^\beta N^{\beta-2}$，在 $\beta<1$ 时第二项为负，但代入一阶条件可验证整体为正，故是极小值；这一步 CC22 没写。）

**（补）解出 $N_{\text{opt}}$。** 把 $D = C/(6N)$ 代入 (*)：

$$
\alpha A N^{-\alpha} = \beta B \left(\frac{6N}{C}\right)^{\beta}
\;\Longrightarrow\;
N^{\alpha + \beta} = \frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^{\beta}
\;\Longrightarrow\;
N_{\text{opt}} = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}} \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}}
$$

记 $G := \left(\dfrac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}$，则（与 CC22 Eq.(4) 完全一致）

$$
\boxed{N_{\text{opt}}(C) = G\left(\frac{C}{6}\right)^{a},\quad D_{\text{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^{b},\quad a = \frac{\beta}{\alpha+\beta},\ b = \frac{\alpha}{\alpha+\beta}}
$$

$a + b = 1$ 是 $C = 6ND$ 的直接后果（两个指数必须加起来是 1）。

**（补）token/param 比。**

$$
\frac{D_{\text{opt}}}{N_{\text{opt}}} = G^{-2}\left(\frac{C}{6}\right)^{b-a} = G^{-2}\left(\frac{C}{6}\right)^{\frac{\alpha - \beta}{\alpha+\beta}}
$$

于是有一条干净的定性结论：**$\alpha = \beta$ 时 token/param 比与算力无关（一个常数）；$\alpha > \beta$（模型项衰减比数据项快）时比值随算力上升；$\alpha < \beta$ 时下降。**

**代入 CC22 的拟合值**（$\alpha = 0.3392$, $\beta = 0.2849$, $A = 406.4$, $B = 410.7$）：

- $a = 0.2849/0.6241 = \mathbf{0.4565}$（论文写 0.46 ✓），$b = 0.5435$。
- （补）$G = \left(\frac{0.3392 \times 406.4}{0.2849 \times 410.7}\right)^{1/0.6241} = (137.85/117.01)^{1.6023} = 1.1781^{1.6023} = \mathbf{1.3004}$。
- （补）Gopher 预算 $C = 5.76\times10^{23}$：$N_{\text{opt}} = 1.3004 \times (9.6\times10^{22})^{0.4565} = \mathbf{4.03\times10^{10}}$（论文 §3.4/Fig.4 写「we project the optimal model size given the Gopher FLOP budget to be 40B parameters」✓）；$D_{\text{opt}} = \mathbf{2.38\times10^{12}}$；校验 $6ND = 5.76\times10^{23}$ ✓。
- （补）**token/param = 2.38T / 40.3B = 59**，不是 20。用论文正文那组四舍五入过的 $\alpha=0.34,\beta=0.28$ 算是 **92.6**。

**这正是 EP24 §3.3 指出的核心矛盾**：CC22 方法 3 的参数暗示「约 70 tokens/param」（他们的措辞），与他们自己方法 1、2 得出的、也是实际用来训 Chinchilla 的 20 tokens/param 不一致。

**代入 EP24 的重拟合值**（$A = 482.01$, $B = 2085.43$, $E = 1.8172$, $\alpha = 0.3478$, $\beta = 0.3658$）：

- $a = 0.3658/0.7136 = \mathbf{0.5126}$（论文 Table 1 ✓）。
- （补）$G = (0.3478\times482.01)/(0.3658\times2085.43) = 167.64/762.85 = 0.21976$，$G = 0.21976^{1/0.7136} = \mathbf{0.1196}$。
- （补）$C = 5.76\times10^{23}$：$N_{\text{opt}} = \mathbf{7.23\times10^{10}}$、$D_{\text{opt}} = \mathbf{1.33\times10^{12}}$、**token/param = 18.4**。校验 $6ND = 5.80\times10^{23}$ ✓。**这才是 20 tokens/param。**
- $\alpha < \beta$ 所以比值随算力**微降**：（补）$10^{21}$ FLOPs 时 21.6，$10^{24}$ 时 18.1，$10^{26}$ 时 16.1。EP24 §4 自己给的区间是「$10^{26}$ FLOPs 以上，4 到 40 之间」（考虑 $a$ 的标准误 0.018 后）。

**代入 MU23 在 C4 上的重拟合**（Appendix B Eq.(20)，$\alpha = \beta = 0.3527$ 被绑定相等）：$L = 1.87 + 521/N^{0.353} + 1488/D^{0.353}$。（补）$G = 0.2259$，$a = b = 0.5$，$C = 5.76\times10^{23}$ → $N = \mathbf{7.00\times10^{10}}$、$D = \mathbf{1.37\times10^{12}}$、比值 19.6。论文原话「predict an optimal allocation of $N_{\text{opt}} = 70.0$ billion parameters and $D_{\text{opt}} = 1.37$ trillion tokens」✓ 完全对上。

### 2.7 K20 与 CC22 分歧的归因

**CC22 自己的假说（§2 相关工作）**：K20 对所有模型用了**固定的** token 数和学习率 schedule（cosine 衰减到 $2.5\times10^5$ 步 ≈ 131B token），所以训练曲线的中间点（$D' \ll 131\text{B}$）是「schedule 长度匹配 $D'$ 时」真实 loss 的**高估**。这让短训练看起来比实际差，于是结论偏向「模型该长得比数据快」。CC22 Fig. A1 显示 cosine 周期超出训练步数 25% 以上时性能明显退化。K20 的 schedule 细节在其 §2.2：「a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero」，固定 $2.5\times10^5$ 步、batch 512×1024 token。CC22 的第二点批评是模型太小：「the majority of runs in Kaplan et al. are significantly smaller—many being less than 100M parameters」，而 CC22 大多数 run 超过 500M。

**PW24 的系统归因（这才是完整答案）**：在 Llama 风格的 OpenLM setup 上、用 RefinedWeb 与 OpenWebText2 两个数据集、900+ 次训练，把 K20 的 $a$ 一步步搬到 CC22 的 $a$。Table 1：

| 步骤 | 数据集 | $a$ 估计 | $R^2$ | $\rho^\star = D/N$ 范围 |
|---|---|---|---|---|
| Hoffmann et al. | MassiveText | 0.5 | — | — |
| Kaplan et al.（原始） | WebText2 | 0.88 | — | — |
| Kaplan et al.（adjusted） | WebText2 | 0.73 | — | — |
| **§3.1 复现 Kaplan** | OpenWebText2 | 0.864 (0.82, 0.90) | 0.998 | (5, 2617) |
| | RefinedWeb | 0.835 (0.82, 0.85) | 0.999 | (8, 1536) |
| **§3.2 把 head 的 FLOPs 算进去** | OpenWebText2 | 0.699 (0.66, 0.72) | 0.998 | (8, 262) |
| | RefinedWeb | 0.706 (0.69, 0.72) | 0.998 | (9, 232) |
| **§3.3 修正 warmup** | OpenWebText2 | 0.603 (0.57, 0.63) | 0.994 | (7, 55) |
| | RefinedWeb | 0.602 (0.59, 0.62) | 0.993 | (7, 50) |
| **§3.4 加 cosine decay** | OpenWebText2 | 0.574 (0.54, 0.61) | 0.999 | (7, 42) |
| | RefinedWeb | 0.571 (0.56, 0.59) | 0.998 | (10, 39) |
| **§3.5 调 lr / batch / $\beta_2$（常数 lr）** | OpenWebText2 | 0.518 (0.49, 0.54) | 0.998 | (11, 22) |
| | RefinedWeb | **0.497 (0.49, 0.50)** | 0.997 | (14, 16) |

三个因子，按贡献从大到小：

1. **最后一层（LM head）的 FLOPs 没算（§3.2）**：$a$ 从 0.835 → 0.706，一步就降 0.13。K20 定义 $N$ 时排除 embedding（Fig. 6 显示这样跨深度的曲线才能合成一条），大概因为 K20 的 embedding 与 head 是权重绑定的，就顺手把 head 的算力也扣掉了（K20 Table 1 最后一行的 $C_{\text{forward}} = 2N + 2n_{\text{layer}}n_{\text{ctx}}d_{\text{attn}}$ 确实不含 de-embed 的 $2 d n_{\text{vocab}}$）。PW24 Table 2 量化了后果：$N_{\text{Kaplan}}$ 相对 $N$ 的偏差**随模型变小平滑增大**，从大模型的 $-8.4\%$ 一路到最小模型的 $-93.5\%$。**这是随规模变化的系统偏差，直接扭转拟合斜率。**
2. **warmup 太长（§3.3）**：$a$ 从 0.706 → 0.602。K20 的 3000 步 warmup（$3000\times2^{19} \approx 1.57$B token）是按「训到完全收敛」设计的，但在低算力预算下，最优 token 数本身就接近甚至小于 warmup 长度（K20 自己的 Fig. 14 右图就显示很多预算下最优步数低于或接近 3000）。小模型被迫「多训 token 才能逃出 warmup」，抬高了低算力端的 $D^\star$，压低了 $N^\star$，于是斜率变陡。PW24 的修正启发式：**warmup token 数 = 模型参数量 $N$**（§3.3），并验证最优 token 数总是至少 5× warmup 长度。
3. **优化超参没随规模调（§3.5）**：$a$ 从 0.571/0.602 → 0.497。固定 batch $2^{19}$ token 在小规模下意味着只训几百步。PW24 对 5M–108M 扫 lr × batch（220M 验证），拟合出（Fig. 3）
   $$\text{BS} = 0.00037\,N^{0.703}\ (R^2 = 0.986),\qquad \text{LR} = 3.7\,N^{-0.36}\ (R^2 = 0.997)$$
   取整版本：$\text{BS} = 160 (N/108\text{e}6)^{2/3}$，$\text{LR} = 0.0047 (N/108\text{e}6)^{-1/3}$。关键细节：**$\beta_2 = 0.95$ 在小 batch（$\le128$）下是次优的**，batch 小时梯度平方噪声大，AdamW 需要更强的平滑，加入 0.99 / 0.999 后才拟出干净趋势（呼应 Zhang et al. 的理论）。他们也指出这与「临界 batch size 以下随便选都行」的传统认知冲突——他们观察到的是一个**最优 batch size，低于它性能会退化**。

4. **学习率衰减基本不是原因（§3.4）**：这是对 CC22 假说的**证伪**。在 FLOPs 计数和 warmup 都修正之后，给每个 (模型, 预算) 单独配一条衰减到 1% 峰值的 cosine，$a$ 只从 0.602 挪到 0.571，$R^2$ 从 0.993 提到 0.998，「most of the gap remains」。反过来，§3.5 的最终配置用的是**常数学习率**却复现了 Hoffmann 定律（$a$ 与 0.5 相差 0.6%，Chinchilla 预算下预测的模型大小在 Chinchilla 真实大小的 15% 以内）。原文结论：「careful learning rate decay is not essential for the validity of their scaling law」。
   （但 §4.1 补充：cosine decay 对**损失本身**的改善很大，而且随算力增长收益持续；常数 lr 在 loss 上明显不如 cosine。区别 loss 和 allocation 两件事。）

5. **交叉验证**：PW24 §3.5 末尾用调好的超参当作「足够小的 batch」的代理，再把 head-FLOPs 和 warmup 两项修正**退回去**，得到 $a = 0.717$，与 K20 的 adjusted 定律 $N^\star(C) = 1.3\text{e}9\,(C/8.64\text{e}19)^{0.73}$ 吻合（Appendix H Fig. 18）。

**PW24 Appendix B 的额外一笔**：如果连注意力 FLOPs 一起算（用 $N_{\text{eff}}$），四步的 $a$ 变成 0.717 / 0.622 / 0.577 / 0.505（Fig. 7），结论不变——因为在他们的模型网格上 $N_{\text{eff}}/N$ 近似常数。

**EP24 对方法 3 的修正**（§3、§3.1、§3.2、Appendix A）：

- 重建数据：把 CC22 Fig. 4 左图的 PDF 存成 SVG，逐点提取 $(N, C, L)$，得 245 个点（去掉 5 个 token/param 极低的离群点后 240 个）。
- 用完全相同的目标（Huber $\delta = 10^{-3}$、LSE、同样的初始化网格；但用 BFGS 而非 L-BFGS，且**跑到收敛**）重拟，得 $L(N,D) = 1.8172 + 482.01/N^{0.3478} + 2085.43/D^{0.3658}$。
- 与 CC22 的差异**极显著**：$\chi^2$ 检验 $p < 10^{-51}$（不含离群点）；单参数看，$E$（$p = 2.6\times10^{-6}$）与 $\beta$（$p = 1.1\times10^{-4}$）显著不同，$A$、$B$、$\alpha$ 不显著。
- **两个原因（v2 新增，经 CC22 作者 Borgeaud 确认）**：
  1. **正文里的参数被四舍五入了**。TeX 源里 $\beta = 0.2849$，正文写 0.28。在 $D = 10^{11}$ 量级下，$(10^{11})^{0.0049} - 1 \approx 13\%$ 的正偏差落在数据项上，足以让残差不居中。
  2. **优化器早停**。CC22 把 Huber loss 在样本上**取平均**而不是**求和**，导致 L-BFGS-B 的 loss scale 过高，优化在收敛前就终止；bootstrap 时同样早停，参数几乎没离开初值，于是给出荒谬窄的置信区间。
- **置信区间有多离谱**：CC22 报 $a \in [0.454, 0.455]$、$b \in [0.542, 0.543]$；EP24 估 $a$ 的标准误 0.018，80% CI 宽约 0.05，**宽 50 倍**。要达到 CC22 那么窄需要 $50^2 = 2500$ 倍的实验，即约 $240 \times 2500 = 600{,}000$ 次训练；CC22 只有「over 400」。
- 似然比检验（Appendix A.2，把 Huber loss 转成一个合法概率密度）：对数似然 562.25（四舍五入版）→ 837.78（未四舍五入版）→ 879.77（EP24 最优拟合），$p = 1.22\times10^{-16}$。**四舍五入解释了大部分但不是全部差距，早停解释剩下的。**
- 含离群点的版本（Table 3）：$\alpha = 0.345 \pm 0.018$、$\beta = 0.452 \pm 0.054$、$a = 0.512 \pm 0.032$，点估计对应 **25.6 tokens/param**。

一句话总结分歧：**Kaplan 的 $C^{0.73}$ 来自三个随规模变化的方法学偏差（head FLOPs、warmup、未调超参）；Chinchilla 的方法 1、2 是对的（$a \approx 0.5$，20 tokens/param）；Chinchilla 的方法 3 因为四舍五入和优化器早停给出了与自家方法 1、2 冲突的参数，修好之后 $a = 0.51$，也是 20 tokens/param。**

### 2.8 数据受限：重复 epoch 的折价

**问题设定（MU23 §3）**：给定唯一数据预算 $D_C$，把 Chinchilla 的 $D$ 拆成「唯一 token 数 $U_D = \min\{D_C, D\}$」和「重复次数 $R_D = D/U_D - 1$」（$R_D$ = epochs $-$ 1，单 epoch 时 $R_D = 0$）。对称地把 $N$ 拆成 $U_N$（$U_D$ 对应的算力最优参数量，或 $N$ 若更小）与 $R_N = N/U_N - 1$。目标：

$$
\arg\min_{N,D} L(N,D)\quad \text{s.t.}\quad \text{FLOPs}(N,D) = C,\quad U_D \le D_C \tag{MU23 Eq.(4)}
$$

**有效数据量（MU23 Eq.(5)）**：假设一个 token 每重复一次就损失约 $(1 - 1/R_D^\star)$ 的价值（指数衰减），积分后

$$
\boxed{D' = U_D + U_D R_D^\star\left(1 - e^{-R_D/R_D^\star}\right)}
$$

对称地（Eq.(6)）$N' = U_N + U_N R_N^\star(1 - e^{-R_N/R_N^\star})$，然后 $L = E + A/N'^\alpha + B/D'^\beta$。

**（补）两个极限**（论文只写了小 $R$ 的一支）：
- $R_D \ll R_D^\star$：$e^{-R_D/R_D^\star} \approx 1 - R_D/R_D^\star$，代入得 $D' \approx U_D(1 + R_D) = D$。**重复的 token 和新 token 一样值钱。**
- $R_D \to \infty$：$D' \to U_D(1 + R_D^\star)$。**无论重复多少次，都不可能好过在 $U_D(1 + R_D^\star)$ 个全新 token 上训一个 epoch。** 这是一条硬天花板。
- $R_D = R_D^\star$：$D' = U_D + U_D R_D^\star(1 - e^{-1})$，即那 $U_D R_D^\star$ 个重复 token 平均只值新 token 的 $1 - 1/e \approx 63\%$。$R^\star$ 就是「半衰期」的意思。

**拟合（MU23 Appendix A Eq.(16)）**：固定 $a,b,e,\alpha,\beta$ 为 C4 上的值，只优化 $R_N^\star, R_D^\star$，同样是 LSE + Huber + LBFGS，初始化网格 $R^\star \in \{0,4,\ldots,20\}$，182 个样本（7M–9B 参数，1–500 epoch，剔除 Appendix F 的离群点）。结果 **$R_N^\star = 5.309743$，$R_D^\star = 15.387756$**。最终公式（Eq.(17)）：

$$
L(U_D, R_N, R_D) = \frac{521}{\left(U_N + 5.3\,U_N(1 - e^{-R_N/5.3})\right)^{0.35}} + \frac{1488}{\left(U_D + 15.4\,U_D(1 - e^{-R_D/15.4})\right)^{0.35}} + 1.87,\quad U_N = 0.051\,U_D
$$

**$R_D^\star > R_N^\star$ 的含义**：多余参数比重复数据**贬值更快**。所以在数据受限时，额外算力应该**优先加 epoch，而不是加参数**——这与 Chinchilla「等比例放大」相反（MU23 §5）。

**具体数字（MU23 §6、摘要、Fig. 5）**：
- **最多 4 个 epoch 几乎无损**：8.7B 模型训 4 epoch（$D_C = 44$B 唯一 token，总 178B token）比单 epoch（$D_C = 178$B）最终验证 loss 只高 **0.5%**。
- **16 epoch（$= R_D^\star \approx 15$ 次重复）之后收益急剧递减**：「Meaningful gains from repeating data can be made up to around 16 epochs ($R_D^\star$) beyond which returns diminish extremely fast.」
- **40 epoch 时重复完全不值钱**（Fig. 1 左图标注：「At 40 epochs, repeating is worthless」）。
- 100M 唯一 token 下（§5，Fig. 3）：相对单 epoch 算力最优的 ~7M 模型，靠多训 epoch + 加参数可以把 loss 降 50% 以上，最好点在 **20–60× 更多参数和 epoch**，代价约 **7000× 更多 FLOPs**。
- 大规模验证：$9.3\times10^{21}$ FLOPs、25B 唯一 token 下，按数据受限前沿训出的模型比按 Chinchilla 前沿训的**参数少 27%**，但 loss 和下游都更好。
- 实验设置（§4）：GPT-2 架构与 tokenizer，最大 8.7B 参数、最多 900B token；跟 CC22 一样用衰减 10× 的 cosine；**不用 early stopping**（为了观察重复导致的过拟合）；每 epoch 后打乱；报 held-out test loss。
- 公式的已知失效点：对「训到中途 loss 反弹」的失败 run（如 44 epoch）会**显著低估**最终 loss；公式结构上不允许「多余 epoch/参数使性能变差」，只允许饱和。

### 2.9 把推理成本放进目标函数

**SF24 §2 的问题反转**：Chinchilla 是「固定算力，最小化 loss」；SF24 是「**固定 loss，最小化训练+推理总算力**」。

$$
N^\star(\ell, D_{\inf}),\ D^\star_{\text{tr}}(\ell, D_{\inf}) = \arg\min_{N, D_{\text{tr}}\,|\,L(N,D_{\text{tr}}) = \ell}\ \underbrace{6 N D_{\text{tr}}}_{\text{训练}} + \underbrace{2 N D_{\inf}}_{\text{推理}}\tag{SF24 Eq.(3)}
$$

训练每 token $6N$、推理每 token $2N$（只有前向）。隐含假设：**在同一 loss 下，推理需求与模型大小无关**（§2；脚注 1 自承实际中更小的模型延迟更低、需求可能更大）。

**（补充完整的）拉格朗日推导**（SF24 Appendix A，Theorem A.1）：约束 $E + A N^{-\alpha} + B D_{\text{tr}}^{-\beta} = \ell$。

$$
\nabla C = (6 D_{\text{tr}} + 2 D_{\inf})\,\hat{i} + 6N\,\hat{j},\qquad
\nabla L = -\alpha A N^{-\alpha-1}\,\hat{i} - \beta B D_{\text{tr}}^{-\beta-1}\,\hat{j}
$$

三方程三未知（Eq.(10)）：

$$
6D_{\text{tr}} + 2D_{\inf} = -\lambda \alpha A N^{-\alpha-1},\qquad
6N = -\lambda \beta B D_{\text{tr}}^{-\beta-1},\qquad
E + \frac{A}{N^\alpha} + \frac{B}{D_{\text{tr}}^\beta} = \ell
$$

消 $\lambda$（Eq.(11)）：

$$
\frac{A}{N^\alpha} = \frac{3\beta B D_{\text{tr}}^{-\beta} + D_{\inf}\beta B D_{\text{tr}}^{-\beta - 1}}{3\alpha}
$$

**（补）对照检查**：令 $D_{\inf} = 0$ 就回到 $\alpha A N^{-\alpha} = 3\beta B D_{\text{tr}}^{-\beta}$。注意这里多了个 3——因为这次是「固定 loss 最小化 $6ND$」而不是「固定 $6ND$ 最小化 loss」……实际上两者应给出同一条前沿。（补：$\nabla C$ 的 $\hat i$ 分量在 $D_{\inf}=0$ 时是 $6D_{\text{tr}}$，$\hat j$ 分量是 $6N$，比值 $D_{\text{tr}}/N$；而 §2.6 的比值也是 $D/N$，所以两式应一致，2.6 的 (*) 是 $\alpha AN^{-\alpha} = \beta B D^{-\beta}$。SF24 Eq.(11) 在 $D_{\inf}=0$ 时给的是 $\alpha A N^{-\alpha} = 3\beta B D^{-\beta}$，多出一个因子 3——**这个 3 我没能从 Eq.(8)–(10) 复原，列入第 8 节待确认**。）

代回约束得 Eq.(12)：

$$
0 = (E - \ell) + \left[\frac{\beta B}{\alpha} + B\right] D_{\text{tr}}^{-\beta} + \frac{D_{\inf}\beta B}{3\alpha} D_{\text{tr}}^{-\beta - 1}
$$

**无解析解**（Theorem A.1）：这要求解形如 $a x^{-1.283} + 756.6\, x^{-0.283} + c = 0$ 的根，一般不可能。SF24 用 Newton 法数值求解。所用常数：$A = 406.4$、$B = 410.7$、$E = 1.69$、$\alpha = 0.336$、$\beta = 0.283$（脚注 2：论文正文的 0.34/0.28 是四舍五入的，「to better fit the results reported in Table A.3 of Hoffmann et al.」改用 0.336/0.283，跟 De Vries 一致）。

**算例（SF24 §2 正文 + Appendix B.1 Table 2）**——「等质量 + 等推理需求」下总 FLOPs 的对比：

| Chinchilla 模型 | 推理 token | 训练 loss | CC 参数 / token / FLOPs | 最优参数 / token / FLOPs | 总算力降 |
|---|---|---|---|---|---|
| 1B | 50B | 2.53 | 1B / 27.4B / 2.64e20 | 6.33M(?) / 46.8B / 2.41e20 | 9.1% |
| 7B | 200B | 2.13 | 7B / 276B / 1.44e22 | 5.4B / 367B / 1.40e22 | 2.6% |
| 13B | 1T | 2.05 | 13B / 577B / 7.10e22 | 8.32B / 967B / 6.49e22 | 8.5% |
| 30B | 5T | 1.96 | 30B / 1.56T / 5.80e23 | 16.4B / 3.27T / 4.86e23 | 16% |
| 70B | 10T | 1.89 | 70B / 4.26T / 3.19e24 | 41.6B / 7.92T / 2.81e24 | 12% |

（第一行的 "6.33M" 明显是 PDF 转文本时丢了字符，按 $6ND$ 反推应是 ~857M，列入第 8 节。）

正文给的两个例子：7B-Chinchilla 质量 + $10^{11}$ token 推理需求 → 训 6B 模型、**1.18×** 数据；30B-Chinchilla 质量 + $10^{13}$ token 推理需求 → 训 **13.6B** 模型、**2.84×** 数据，总 FLOPs 降 **28%**。Fig. 1：想要 13B 质量、预期 2T token 推理需求的人，改训 7B 可省 $1.7\times10^{22}$ FLOPs（17%）。

**真实成本版（§6 Eq.(5)(6)）**：纯 FLOPs 会严重低估推理的实际代价，因为 MFU 差别巨大——训练 40–60%，推理 prefill 接近训练水平，**decode 可低至 ~1%**（Pope et al.）；而且推理可以量化成 INT8。加入 MFU 与单位 FLOP 成本：

$$
\arg\min_{N, D_{\text{tr}} | L = \ell}\ \frac{6 N D_{\text{tr}} C_{\text{tr}}}{\mathrm{MFU}_{\text{tr}}} + 2 N C_{\inf}\left(\frac{D_{\text{inp}}}{\mathrm{MFU}_{\text{inp}}} + \frac{D_{\text{out}}}{\mathrm{MFU}_{\text{out}}}\right)\tag{SF24 Eq.(6)}
$$

设定（Fig. 6 / Appendix B.2）：训练 50% MFU、推理输入 50%、生成 1%；每请求 70 输入 + 215 输出 token（LMSYS-Chat 100 万条请求的均值）；训练 A100-80GB、推理 A100-40GB + INT8。

**FLOPs 视角 vs 成本视角差多大**：同样是 2T token 推理需求（7.02B 请求），Chinchilla-70B 比等质量的**算力**最优模型只多花 **1.3%** FLOPs，却比**成本**最优模型贵 **36%**——「attributable to the 50× lower MFU of each inference output token compared to training」。

**Table 3（成本最优）**：

| 推理请求数 | loss | Chinchilla 参数/token/成本 | 成本最优 参数/token/成本 | 省 |
|---|---|---|---|---|
| 175M | 2.53 | 1B / 27.4B / \$3.77K | 327M / 152B / \$1.89K | 50% |
| 702M | 2.13 | 7B / 276B / \$124K | 2.90B / 929B / \$81.8K | 34% |
| 3.51B | 2.05 | 13B / 577B / \$987K | 430B(?) / 3.1T / \$500K | 49% |
| 17.5B | 1.96 | 30B / 1.56T / \$10.8M | 8.58B / 12.1T / \$4.52M | 58% |
| 35.1B | 1.89 | 70B / 4.26T / \$51.5M | 21.5B / 27T / \$23.8M | 54% |

（第三行 "430B" 显然是 "4.30B" 的转录错误，列入第 8 节。）

**§5 的重要警告——Chinchilla 形式在极端配比下外推不可靠**。SF24 训了 47 个模型（150M–6B），配比从 10 到 **10,000 tokens/param**。结论两条：(1) **没看到饱和点**，模型在极端时长下仍在变好；(2) 但**比 scaling law 预测的慢**。Table 1 是重拟合的对照：

| 拟合所用数据 | $\alpha$ | $\beta$ | $A$ | $B$ | $E$ |
|---|---|---|---|---|---|
| $\le 100$ tok/param | 0.08 | 0.13 | 7.199 | 25.97 | 0.17 |
| $\le 250$ tok/param | 0.13 | 0.16 | 14.23 | 39.54 | 0.98 |
| $\le 500$ tok/param | 0.13 | 0.16 | 17.07 | 35.80 | 0.95 |
| 全部数据 | 0.18 | 0.24 | 33.66 | 138.9 | 1.45 |
| Chinchilla | 0.34 | 0.28 | 406.4 | 410.7 | 1.69 |

「as we use more extreme data in our fitting procedure, our scaling curves become flatter」——**只用常规配比数据拟出来的定律，会高估更多数据在长训练区的收益**。而 CC22 几乎只有 $\le\!100$ tok/param 的 run。这直接质疑「按 Chinchilla 公式外推到几千 tokens/param」的做法（也就是 SF24 自己第 2 节的算例）。

### 2.10 MoE 的 scaling：三代工作

MoE 把「参数量」和「每 token 算力」解耦，所以单变量 $N$ 不够用了。CL22 §2 的记号最清楚：$N$ = **dense model size**（一个输入实际接触到的参数数，即 active params），$P$ = 总参数量（routed 模型下 $P \approx N\cdot E$），$F$ = 一次前向的 TeraFLOPs（$F \approx 2N$，路由开销之外与 dense 等价）。

#### 2.10.1 CL22：EPC（effective parameter count）

**基本律（Eq.(3)(4)）**：固定 $E$ 时 loss 在 $N$ 上是幂律，固定 $N$ 时在 $E$ 上是幂律。但**斜率互相影响**：拟合各 $N$ 的 $b(N)$ 发现它随 $\log N$ 近似线性增大（即 $N$ 越大，加专家的收益越小）。于是引入双线性交互（Eq.(7)）：

$$
\log L(N, E) = a\log N + b\log E + c\log N \log E + d
$$

$$
a(E) \equiv -\frac{\partial \log L}{\partial \log N} = a + c\log E,\qquad
b(N) \equiv -\frac{\partial \log L}{\partial \log E} = b + c\log N \tag{Eq.(8)}
$$

**饱和修正（Eq.(10)）**：$E$ 很小时有固定开销（辅助损失干扰），$E$ 很大时收益饱和，所以用一个单调变换 $\hat E$ 替换 $E$：

$$
\frac{1}{\hat E} = \frac{1}{E - E_{\min} + \left(\frac{1}{E_{\text{start}}} - \frac{1}{E_{\max}}\right)^{-1}} + \frac{1}{E_{\max}},\qquad E_{\min} = 1
$$

构造使 $\hat E(E_{\min}) = E_{\text{start}}$，$\hat E \to E_{\max}$ 当 $E \to \infty$。最终律是 Eq.(1)：$\log L(N,E) = a\log N + b\log\hat E + c\log N\log\hat E + d$。

**EPC 定义（Eq.(11)）**：解 $L(\bar N, 1) = L(N, E)$，得到「与该 routing 网络等效的 dense 模型大小」

$$
\boxed{\bar N \;\equiv\; \left(N\right)^{\alpha(\hat E)/\alpha(E_{\text{start}})}\left(\frac{\hat E}{E_{\text{start}}}\right)^{b/\alpha(E_{\text{start}})}},\qquad \alpha(E) = a + c\log E
$$

于是所有模型（dense 与 routed）落到同一条幂律上（Eq.(12)）：$\log L(N,E) = a \log \bar N(N,E) + d$。CL22 Fig. 1(c) 显示跨 4 个数量级的良好拟合。

**拟合系数（Table 3，全部在固定 130B token 上训得）**：

| 方法 | $a$ | $b$ | $c$ | $d$ | $E_{\text{start}}$ | $E_{\max}$ |
|---|---|---|---|---|---|---|
| S-BASE | $-0.082$ | $-0.108$ | 0.009 | 1.104 | 1.847 | 314.478 |
| RL-R | $-0.083$ | $-0.126$ | 0.012 | 1.111 | 1.880 | 469.982 |
| HASH | $-0.087$ | $-0.136$ | 0.012 | 1.157 | 4.175 | 477.741 |

**$N_{\text{cutoff}}$（§5.2 Eq.(13)）**：$c > 0$ 意味着 routing 的收益随 $N$ 递减；令 $\bar N(N,E) \le N$ 得 $\log N_{\text{cutoff}} = b/c$，超过它 routing 不再有帮助。**S-BASE 937B、RL-R 85B、HASH 83B**。而且 $\bar N_{\max}(N) \le N_{\text{cutoff}}$ 对所有 $N < N_{\text{cutoff}}$ 成立——「routing will never let you train a model more powerful than $N_{\text{cutoff}}$」。

**必须带的限定条件**（§5 开头明写）：「all values are only valid at the specific token count all models were trained at: 130B」。这正是后续工作推翻它的入口。

**变量替换（§4.4 Eq.(2)）**：把 $(N, E)$ 换成 $(F, B)$，$F$ = 每次前向 TeraFLOPs，$B = P/F$ = 参数利用率。这样一来，改变 $K$（每 token 走几个专家，$\in\{1,2,4\}$）和 $R$（routed 层的频率，$\in\{0.25,0.5,1.0\}$）时，损失面几乎重合（Fig. 5），可以共用一套拟合。结论：**$K$ 和 $R$ 这些架构细节几乎不影响 scaling 行为，loss 只由推理 FLOPs $F$ 和总参数 $P$ 决定。**

一个直观数字（§4.3）：$N = 5$M、$E = 128$ 的模型与 $N = 55$M、$E = 1$ 的 dense 等效，后者每次推理要多 10 倍算力。

#### 2.10.2 KR24：把 granularity 放进定律

**granularity 定义（§4）**：$G = d_{\text{ff}} / d_{\text{expert}}$，即把标准 MoE 的每个专家再切成 $G$ 份。**增大 $G$ 不改变 active 参数量**——token 会被路由到 $G$ 个细专家，加起来的中间维不变。expansion rate $E = N_{\text{MoE}}/N_{\text{ff}}$（一层 MoE 总参数 / 标准 FFN 参数），专家总数 $N_{\text{expert}} = G\cdot E$（Eq.(3)）；$G=1$ 时专家数就等于 $E$。

**推导链（§5.1–5.3）**：
1. 固定 $N, D$ 时对 $G$ 是幂律（Eq.(4)）：$L_{N,D}(G) = g_{N,D}/G^{\gamma_{N,D}} + h_{N,D}$。
2. 固定 $G$ 时对 $N, D$ 服从 Chinchilla 形式（Eq.(5)）：$L_G(N,D) = c_G + a_G/N^{\alpha_G} + b_G/D^{\beta_G}$。
3. 两者必须相容（Eq.(6)）。逐项定：
   - $c_G = c$：$N,D\to\infty$ 的极限是数据熵，不能依赖架构（Eq.(7)）。
   - $b_G/D^{\beta_G} = b/D^\beta$：Fig. 3(c) 显示「训更多数据的收益对每个 $G$ 几乎一样」，即 $D$ 与 $G$ 无交互（Eq.(8)）。
   - $\alpha$ 与 $G$ 无关（假设多项式形式），唯一依赖 $G$ 的是 $a_G$。
4. 得**联合定律（Eq.(9)）**：

$$
\boxed{L(N, D, G) = c + \left(\frac{g}{G^{\gamma}} + a\right)\frac{1}{N^\alpha} + \frac{b}{D^\beta}}
$$

保留常数 $a$ 的理由：否则「无限粒度 + 极少 active 参数」就能达到熵下界，而稀疏 MoE 不应超过等总参数的 dense 模型。

**拟合值（Table 1，Huber $\delta = 0.1$，BFGS，weight decay 5e-4，100+ 次实验，129M–3.7B 参数，16B–130B token，$G \in [1,16]$ 对数间隔，$E = 64$ 固定；RMSE = 0.015，剔除 20% 最低 perplexity 后重拟 RMSE = 0.019）**：

| 模型 | $a$ | $\alpha$ | $b$ | $\beta$ | $g$ | $\gamma$ | $c$ |
|---|---|---|---|---|---|---|---|
| MoE | 18.1 | 0.115 | 30.8 | 0.147 | 2.1 | 0.58 | 0.47 |
| Dense | 16.3 | 0.126 | 26.7 | 0.127 | — | — | 0.47 |

**§5.5 的读法**：MoE 的数据项 $30.8 D^{-0.147}$ vs dense 的 $26.7 D^{-0.127}$ ——**MoE 起步更慢但训久了衰减更快**；MoE 的参数项指数 $0.115 <$ dense 的 $0.126$ ——按总参数算 dense 更划算（合理，dense 每 token 用全部参数）。所以必须按 FLOPs 比较。

**加上路由开销的 FLOPs（§6.1 Eq.(10)）**：

$$
F = \left(12 d_{\text{model}}^2 c_f + d_{\text{model}} E G c_r\right)\cdot D \cdot n_{\text{blocks}}
$$

$12 d^2$ 是一个 block 内的 active 参数，$d E G c_r$ 是路由网络的 active 参数（**随 $G$ 线性增长**，这是细粒度的代价）。约束还有 $N = d^2 (8E + 4) n_{\text{layers}}$ 和 $d = 64\,n_{\text{layers}}$（沿用 K20 的深宽比不敏感结论）。一维优化用 Brent 法。

**最优配置（Table 2；$N$ 一栏读作「expansion rate × active 参数」）**：

| 配置 | $D$ | 最优 $G$ | FLOPs | Loss | （补）$D/N_{\text{act}}$ |
|---|---|---|---|---|---|
| 64 × 100M | 4.37B | 8 | 2.95e18 | 3.133 | 43.7 |
| 64 × 1B | 28.94B | 16 | 1.93e20 | 2.491 | 28.9 |
| 64 × 3B | 72.90B | 16 | 1.41e21 | 2.245 | 24.3 |
| 64 × 7B | 137.60B | 32 | 6.46e21 | 2.076 | 19.7 |
| 64 × 70B | 941.07B | 32 | 4.16e23 | 1.694 | 13.4 |
| 64 × 300B | 2.96T | 64 | 5.69e24 | 1.503 | 9.9 |
| 64 × 1T | 7.94T | 64 | 4.97e25 | 1.367 | 7.9 |

两条读数：**(1) 最优 granularity 随算力预算单调上升**（8 → 64）；**(2) 在他们的拟合下，MoE 的 token/active-param 比随规模下降**（43.7 → 7.9），与 dense 的常数 ~20 明显不同。Table 2 caption 自己说「Optimal $N$ and $D$ follow approximately similar relation to these of Hoffmann et al. for active parameters around the range of 1B to 10B」——即只有在 1B–10B active 这一段才和 Chinchilla 差不多。

**主结论（§6.3、§1）**：与 CL22 相反，**任何算力预算下 MoE 都比 dense 更高效**。CL22 得出「>1T 之后 dense 反超」是因为**固定了训练 token 数**（130B），把大模型都推到严重欠训的区域，而欠训区正是 dense 占优的地方。$10^{20}$ FLOPs 下算力最优 MoE ≈ 20× 算力的 dense；$10^{25}$ FLOPs 以上差距超过 **40×**（Fig. 1(b)）。

**§7 的边界**：$d_{\text{model}} = 256$、$E = 64$、$G = 64$ 时性能反而下降——路由网络的参数超过了真正专家的 active 参数。Fig. 5(b)：$N = 64\times7$M、$D = 66$B，按 A100 墙钟时间看 $G = 8$ 最好，$G = 16$ 时路由开销吃掉了收益。**「更细的粒度更优」的条件是：算力预算足够大，且 $EGc_r \ll 12 d_{\text{model}} c_f$（路由 FLOPs 不主导）。**

#### 2.10.3 LU25：$(N_{\text{act}}, D, E)$ 三变量联合律

**动机**：CL22 固定 $D$，KR24 固定 $E = 64$；LU25 把专家数 $E$ 和 token 数 $D$ 同时放开，并把**显存**作为一等约束。

**形式（Eq.(6)）**：

$$
\boxed{L(N_{\text{act}}, D, \hat E) = a\,\hat E^{\delta} N_{\text{act}}^{\alpha + \gamma\ln \hat E} + b\,\hat E^{\omega} D^{\beta + \zeta \ln \hat E} + c}
$$

构造逻辑（§3）：固定 $E$ 时退化为 Chinchilla 形式 $m(E)N^{\mu(E)} + n(E)D^{\nu(E)} + c$；$c$ 与架构无关；$m(E) = aE^\delta$、$n(E) = bE^\omega$（$E$ 上的幂律，取自 CL22 观察 1）；$\mu(E) = \alpha + \gamma\ln E$、$\nu(E) = \beta + \zeta\ln E$（用来表达 CL22 观察 2「固定 $D$，$N$ 越大 MoE 收益越小」和 KR24 观察 3「固定 $N$，$D$ 越大 MoE 收益越大」）。$\hat E$ 沿用 CL22 Eq.(4) 的饱和变换。

**拟合（Appendix B Table 3；280+ 模型，最大 2.7B active / 5B 总参数，FineWeb-Edu，Switch 层，top-1，SwiGLU $3d$，LBFGS + Huber $\delta = 0.01$，离群点降权而非剔除）**：

$a = 35.91$，$\alpha = -0.1889$，$\delta = -0.2285$，$\gamma = 0.0098$，$b = 35.98$，$\beta = -0.1775$，$\omega = 0.5529$，$\zeta = -0.0259$，$E_{\text{start}} = 2.0732$，$E_{\max} = 290.4521$，$c = 1.3637$。

**约化到 Chinchilla 形式后的每个 $E$（Table 4）**：

| $E$ | $m$ | $\mu$ | $n$ | $\nu$ | （补）$a=\nu/(\mu+\nu)$ |
|---|---|---|---|---|---|
| 1 | 30.3640 | $-0.1817$ | 53.9838 | $-0.1965$ | 0.5196 |
| 2 | 27.7982 | $-0.1780$ | 66.8401 | $-0.2065$ | 0.5371 |
| 4 | 24.8462 | $-0.1731$ | 87.7022 | $-0.2192$ | 0.5588 |
| 8 | 21.8330 | $-0.1676$ | 119.9126 | $-0.2338$ | 0.5825 |
| 16 | 19.0159 | $-0.1617$ | 167.5073 | $-0.2494$ | 0.6067 |
| 32 | 16.5424 | $-0.1557$ | 234.6726 | $-0.2652$ | 0.6301 |

论文的解读：「the dataset exponent $\nu$ increases significantly. This is one of the reasons why compute-optimal parameter-to-token ratios change with $E$.」

**Finding 1（§4.1）：专家越多 → 最优 token/active-param 比越高。** Table 1：

| 训练预算 | $E$ | $N_{\text{act}}^{\text{opt}}$ | $D^{\text{opt}}$ | （补）$D/N$ |
|---|---|---|---|---|
| $10^{20}$ | 1 | 1.7B | 9.7B | 5.7 |
| | 8 | 990M | 17B | 17.2 |
| | 32 | 669M | 24.9B | 37.2 |
| $10^{21}$ | 1 | 5.7B | 29.3B | 5.1 |
| | 32 | 2.85B | 58.4B | 20.5 |
| $10^{22}$ | 1 | 18.8B | 88.6B | 4.7 |
| | 8 | 14.4B | 115.8B | 8.0 |
| | 32 | 12.2B | 136.9B | 11.2 |

（补，验算 $E=1$ / $10^{22}$：$G = 0.1775$、$a = 0.5196$ → $N = 1.89\times10^{10}$、$D = 8.84\times10^{10}$、$6ND = 1.0\times10^{22}$ ✓，与表中 18.8B / 88.6B 吻合。）
**注意这里 dense 的 $D/N \approx 5$，远低于 Chinchilla 的 20**——见第 8 节的讨论。

**Finding 2/3**：固定算力预算下，只要 $N$ 和 $D$ 跟着调，**专家越多性能越好**；而且 MoE 可以是**显存最优**的——总参数量相同、算力相同的条件下，MoE 用更少的 active 参数换更多 token，最终 loss 更低（§4.2/4.3，用 1.1B dense 与 $E = \{2,4\}$ 的同尺寸 MoE 实测验证，Fig. 1）。

**Rule of Thumb（§4.5）**：*固定总参数量，$E \le 8$ 的 MoE 若在相同显存下训 $E$ 倍的 token，就会打败算力最优的 dense。* 例：算力最优的 1.1B dense 训 8B token，输给 2 专家 1.1B 总参 MoE 训 16B token，也输给 4 专家 1.1B 总参 MoE 训 32B token；而且 MoE 推理每 token 的 FLOPs 更少。限制 $E\le8$ 是因为再大就进入 token/param 极高的区域（Fig. 6：$E=16$ 匹配 1B dense 训 10B token 时，MoE 只有 155M active 训 64B token，配比 ≈ 414，超出其数据覆盖范围）。

**Table 2（含 KV cache 与推理成本时的最优 $E$；16k token KV，bf16）**：

| 训练预算 \ 显存 | 24GB (RTX4090) | 80GB (H100) | 640GB (8×H100) |
|---|---|---|---|
| $10^{21}$ | 16 | $\ge 32$ | $\ge 32$ |
| $10^{22}$ | 4 | 16 | $\ge 32$ |
| $10^{23}$ | 1 | 8 | $\ge 32$ |
| $10^{24}$ | 1 | 1 | 16 |

**FLOPs 节省（Fig. 2(b)）**：$10^{20}$ FLOPs 处 MoE 相对 dense 省 40%（即同质量只需 60% 预算），且随规模和专家数增大而增大。

### 2.11 超参也有 scaling law；数据质量会改变指数

**DS24 §3.1 Eq.(1)**（在 $10^{17}$–$2\times10^{19}$ 算力上扫，把「泛化误差不超过最小值 0.25%」的点算作近最优）：

$$
\eta_{\text{opt}} = 0.3118\cdot C^{-0.1250},\qquad B_{\text{opt}} = 0.2920\cdot C^{0.3271}
$$

在 $10^{20}$ 上验证有效。注意 DS24 §3.1 末尾自承：这与 K20/McCandlish「最优 batch 只由泛化误差 $L$ 决定」不一致；而且同预算下不同 $N/D$ 分配的最优超参空间略有不同。

PW24 Fig. 3 的对照：把 DeepSeek 的公式经 Hoffmann 律换算到模型大小，**batch size 预测吻合得非常好**（指数差 < 0.05，预测值差 < 60%），**学习率差得多**（指数差 0.11，预测值差 2–3×，PW24 猜是 weight decay 不同）。

**DS24 §3.2 Eq.(4)**（用 $M$ = 非 embedding FLOPs/token 作为模型尺度，8 个预算 $10^{17}$–$3\times10^{20}$，每预算约 10 种分配，IsoFLOP）：

$$
M_{\text{opt}} = 0.1715\cdot C^{0.5243},\qquad D_{\text{opt}} = 5.8316\cdot C^{0.4757}
$$

（补：$0.1715 \times 5.8316 = 1.00003$，与 $C = MD$ 自洽 ✓。）

**DS24 §3.3 Table 4——数据质量改变指数**：

| 方法（数据集） | $a$（$N_{\text{opt}}(M_{\text{opt}}) \propto C^a$） | $b$（$D_{\text{opt}} \propto C^b$） |
|---|---|---|
| OpenAI（OpenWebText2） | 0.73 | 0.27 |
| Chinchilla（MassiveText） | 0.49 | 0.51 |
| Ours（Early Data） | 0.450 | 0.550 |
| Ours（Current Data） | 0.524 | 0.476 |
| Ours（OpenWebText2） | 0.578 | 0.422 |

「as data quality improves, the model scaling exponent $a$ gradually increases, while the data scaling exponent $b$ decreases」——**数据质量越高，增量算力应该更多投给模型而不是数据**。他们的直觉解释：高质量数据逻辑更清晰，充分训练后预测难度更低。

PW24 §5.1 对此持保留：他们也用 OpenWebText2 但拿到了接近 Hoffmann 的指数，猜测 DS24 的 $a = 0.578$ 可能是**重复训练数据**导致的（OpenWebText2 只有约 30B token，DS24 的算力预算下很可能训了多个 epoch）。

**Llama 3 的做法（L3 §3.2.1）**：$6\times10^{18}$ 到 $10^{22}$ FLOPs、40M–16B 参数做 IsoFLOP（二次多项式拟谷底），再拟 $N^\star(C) = A C^\alpha$，得 $(\alpha, A) = (0.537, 0.299)$（这里 $N^\star$ 是**token 数**，记号与别处相反）。外推到 $3.8\times10^{25}$ FLOPs → **402B 参数 / 16.55T token**（补：$D = 0.299\times(3.8\times10^{25})^{0.537} = 1.63\times10^{13}$ ✓；$N = C/(6D) = 3.89\times10^{11}$；**D/N ≈ 42**）。实际训 405B / 15.6T（配比 38.5）。$b = 0.537 > 0.5$ 意味着他们的数据上 **token/param 比随算力上升**。L3 还观察到「IsoFLOPs curves become flatter around the minimum as the compute budget increases」——大预算下配比选错的惩罚变小，这也是他们敢从 402B 挪到 405B 的理由。

---

## 3. 代码落点

### 3.1 精确 FLOPs vs $6ND$ —— `datablations/utils/flops-params_py.py`（commit 1370131）

MU23 的仓库把 CC22 Appendix F 的逐项 FLOPs 直接实现了，可以拿来量化 $6ND$ 的误差：

```python
def full_flops(dataset_size, hidden_size, num_heads, num_layers, seq_len=2048, vocab_size=32000, ffw_size=None):
    if ffw_size is None:
        ffw_size = 4 * hidden_size
    embeddings_flops     = 2 * seq_len * vocab_size * hidden_size
    attention_kqv_proj   = 2 * 3 * seq_len * hidden_size * hidden_size
    attention_kq_logits  = 2 * seq_len * seq_len * hidden_size
    attention_softmax    = 3 * num_heads * seq_len * seq_len
    attention_softmax_q_red = 2 * seq_len * seq_len * hidden_size
    attention_final_layer = 2 * seq_len * hidden_size * hidden_size
    dense_flops          = 2 * seq_len * (hidden_size * ffw_size + ffw_size * hidden_size)
    final_logits         = 2 * seq_len * hidden_size * vocab_size
    total_flops = embeddings_flops + num_layers*(attention_kqv_proj + attention_kq_logits +
         attention_softmax + attention_softmax_q_red + attention_final_layer + dense_flops) + final_logits
    return total_flops * 3 * dataset_size / seq_len     # ×3 = 前向 + 两倍反向

def simple_flops(dataset_size, hidden_size, num_heads, num_layers, seq_len=2048, vocab_size=32000, ...):
    return 6 * params(...) * dataset_size
```

注意三点：(1) `attention_kq_logits` 和 `attention_softmax_q_red` 都是 $2 s^2 d$，**没有除以 2**，即不考虑因果性——这正是 PW24 Appendix B 指出 CC22 把注意力算力算成 2 倍的地方；(2) `* 3` 就是「反向 = 2× 前向」；(3) `params()` 里 `embeddings = hidden_size*vocab_size + vocab_size`（+ 位置编码），即 $N_2$ 口径。

### 3.2 三种 $N$ 口径并排 —— `resolving-scaling-law-discrepancies/data.py` `process_big_df`（commit 0dc60d9）

PW24 的核心实验变量就是这几行：

```python
big_df['params_active_precise'] = precise_param_count_open_lm(big_df.width, big_df.depth)
big_df['params_no_embed']       = precise_param_count_open_lm(big_df.width, big_df.depth, vocab_size=0)

big_df['flops_per_token_att']            = 6 * big_df['params_active_precise'] + 6 * big_df.seq_len * big_df.width * big_df.depth
big_df['flops_per_token_cc']             = precise_flops_per_token_chinchilla(big_df['width'], big_df['depth'])
big_df['flops_per_token_no_att']         = 6 * big_df['params_active_precise']
big_df['flops_per_token_no_att_no_embed']= 6 * big_df['params_no_embed']
big_df['flops_per_token'] = big_df['flops_per_token_no_att']          # 默认口径 = 论文的 N
big_df['eff_params_att']  = big_df['flops_per_token_att'] / 6         # = N_eff
```

`flops_per_token_att` 里的 `6 * seq_len * width * depth` 就是 PW24 Eq.(6) 的 $6\,n_{\text{ctx}} d\, n_{\text{layer}}$（含因果性 1/2 的口径）。`precise_param_count_open_lm` 反映 OpenLM 的 SwiGLU 布局：

```python
def precise_param_count_open_lm(width, depth, vocab_size=50432):
    d_ff = 256 * (((2 * 4 * width / 3).astype(int) + 256 - 1) // 256)   # 对齐到 256
    return (4 * width + 3 * d_ff) * width * depth + vocab_size * width  # 4d² 注意力 + 3 个 d×d_ff + head
```

口径的切换在 `configs.py`：

```python
PARAM_COUNT_TO_FLOP_TOK_KEY = {
    'standard':  'flops_per_token',                     # N（含 head，不含 embedding）
    'attention': 'flops_per_token_att',                 # N_eff
    'kaplan':    'flops_per_token_no_att_no_embed',     # N_Kaplan
}
CHINCHILLA_FLOPS = 5.88e23
```

Fig. 1 的五个面板就是 `CONFIG_DICT_LABEL` 里的五元组，把「数据集 / 是否调参 / warmup 长短 / lr schedule / FLOPs 口径 / train-or-val」六个开关组合起来：

```python
CONFIG_DICT_LABEL = {
    ('rw','base','long','kaplan','kaplan','train'):    'Reproducing Kaplan et al.',
    ('rw','base','long','kaplan','standard','val'):    'Counting last layer FLOPs',
    ('rw','base','short','kaplan','standard','val'):   'Correcting warmup',
    ('rw','base','short','chinchilla','standard','val'):'Cosine decay',
    ('rw','tuned','short','const','standard','val'):   'Optimizer tuning (no decay)',
}
```

拟合本身是 log 空间的加权线性回归（`analysis.py` `power_law_fit`，权重 $1/\sigma^2_{\log}$）：

```python
X_data = np.log(df.dropna()[x].values).reshape(-1, 1)
y_data = np.log(df.dropna()[y].values)
w = 1 / df.dropna()[f'{y}_star_std'].values ** 2 if weighted else None
clf = LinearRegression().fit(X_data, y_data, sample_weight=w)
return {f'{y}_exponent': clf.coef_.item(), f'{y}_coef': np.exp(clf.intercept_), f'{y}_r2': clf.score(X_data, y_data)}
```

### 3.3 Chinchilla 参数化拟合的标准实现 —— `datablations/utils/parametric_fit.ipynb`（cell 6）

这是 CC22 Eq.(3) 的最小实现，后续所有工作（MU23、SF24、EP24）都是它的变体：

```python
def loss(inp, params, tie):
    a, b, e, alpha, beta = (params[0], params[1], params[2], params[3], params[3]) if tie \
                      else (params[0], params[1], params[2], params[3], params[4])
    pre_lse  = torch.stack([a - alpha*torch.log(inp[:, 0]),      # -α log N
                            b - beta *torch.log(inp[:, 1]),      # -β log D
                            e.expand((inp.shape[0]))])           # log E
    post_lse = torch.logsumexp(pre_lse, dim=0)                   # log(A/N^α + B/D^β + E)
    huber_loss = torch.nn.functional.huber_loss(post_lse, torch.log(inp[:, 2]), delta=1e-3, reduction='none')
    return huber_loss.sum()          # ← EP24 指出 CC22 这里用了 mean，导致 L-BFGS 早停

def minimize_loss(inp, init_params=[6, 6, -1, 0.28, 0.28], steps=50, ...):
    params = torch.nn.Parameter(data=torch.Tensor(init_params))
    lbfgs = torch.optim.LBFGS([params], lr=1e-1, history_size=10, max_iter=20, line_search_fn="strong_wolfe")
    ...
```

`reduction='none'` + `.sum()` 这一行就是 EP24 §3.1 第 2 点所说的差别（CC22 用了平均），值得在文章里点出来：**一个 reduction 的选择改变了整个领域引用了两年的常数。**

### 3.4 前沿闭式解 —— `datablations/plotstables/return_alloc.ipynb`（cell 5）

§2.6 的公式在代码里长这样：

```python
a, b, e, alpha, beta = [6.255414, 7.3049974, 0.6254804, 0.3526596, 0.3526596]   # C4 拟合
A, B, E = np.exp(a), np.exp(b), np.exp(e)
G = ((alpha*A)/(beta*B))**(1/(alpha+beta))

def optimal_N(C): return G      * (C/6)**(beta /(alpha+beta))
def optimal_D(C): return (1/G)  * (C/6)**(alpha/(alpha+beta))
def N_to_C(N):    return ((N/G) ** ((alpha+beta)/beta )) * 6
def loss_fn(N, D): return E + A/(N**alpha) + B/(D**beta)
```

### 3.5 数据受限 scaling law —— `datablations/plotstables/return_alloc.ipynb` `scaling_law()`

MU23 Eq.(5)(6)(17) 的完整实现（同样的函数也出现在 `galactica.ipynb`）：

```python
params = [6.255414, 7.3049974, 0.6254804, 0.3526596, 0.3526596, 15.387756, 5.309743]
#         a         b          e          alpha      beta       rd_star    rn_star

def scaling_law(N, D, U, params):
    a, b, e, alpha, beta, rd_star, rn_star = params
    A, B, E = np.exp(a), np.exp(b), np.exp(e)
    RD = np.maximum((D / U) - 1, 0)                      # 数据重复次数
    UN = np.minimum(N, optimal_N(D_to_C(U)))             # U 个唯一 token 对应的算力最优参数量
    RN = np.maximum((N / UN) - 1, 0)                     # 参数"重复"次数
    L = E + A/(UN + UN*rn_star*(1-np.exp(-1*RN/rn_star)))**alpha \
          + B/(U  + U *rd_star*(1-np.exp(-1*RD/rd_star)))**beta
    return L
```

同一仓库的 `plotstables/contours.ipynb` 里还留着一个**早期版本**，用的是「指数随重复次数线性衰减」而不是「有效数据量指数饱和」：`A/(N**(alpha * max(0, 1 - NP/n_star)))`，params 里的 `n_star` 是 26530 / 2040 这种量级——这是被废弃的形式，别拿错（MU23 Appendix A Table 1 比较了几种变体的拟合损失与 $R^2$）。

### 3.6 EP24 的 Huber-as-likelihood —— `analyzing-chinchilla/data_analysis.ipynb`（cell 16）

把 Huber loss 转成合法的对数似然，才能做似然比检验：

```python
true_params = np.array([6.0073404, 6.0179186, 0.5267228, 0.33917084, 0.2849083])  # TeX 源里的未舍入值
true_params_rounded = np.array([np.log(406.4), np.log(410.7), np.log(1.69), 0.34, 0.28])

def log_sum_exp(a, b, e, alpha, beta, N, D):
    return np.log(np.exp(a - alpha*np.log(N)) + np.exp(b - beta*np.log(D)) + np.exp(e))

def huber_normalizing_factor(delta=1e-3):
    return np.sqrt(2*np.pi) * (1 - 2*norm.sf(delta)) + 2 * np.exp(-0.5*delta**2)/delta

def huber_logpdf(x, delta=1e-3, loc=0, scale=1):
    x = (x-loc)/scale
    loss = np.where(np.abs(x) <= delta, 0.5 * x**2, delta * (np.abs(x) - 0.5 * delta))
    return -loss - np.log(huber_normalizing_factor(delta=delta)) - np.log(scale)

def objective(params, N, D, losses):
    a, b, e, alpha, beta, sigma = params
    predictions = log_sum_exp(a, b, e, alpha, beta, N, D)
    return -np.sum(huber_logpdf(np.log(losses), loc=predictions, scale=np.exp(sigma), delta=1e-3))
```

归一化常数 $\sqrt{2\pi}(2\Phi(\delta)-1) + 2e^{-\delta^2/2}/\delta$ 在论文脚注 3 里给出。多出来的 $\sigma$ 是尺度参数，做似然比检验时对两组固定参数各自自由拟合。

---

## 4. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| $\alpha_N = 0.076$，$N_c = 8.8\times10^{13}$ | WebText2，非 embedding 非 head 参数，训到近收敛 | K20 Eq.(1.1)，Table 5 |
| $\alpha_D = 0.095$，$D_c = 5.4\times10^{13}$ tokens | 同上，(36, 1280) 模型在 WebText2 子集上 early stop | K20 Eq.(1.2)，§3.3 |
| $\alpha_C^{\min} = 0.050$，$C_c^{\min} = 3.1\times10^8$ PF-days | 调 batch 后的算力 | K20 Eq.(1.3)，Table 5 |
| $\alpha_B = 0.21$，$B_* = 2.1\times10^8$ tokens | 临界 batch size $B_{\text{crit}} = B_*/L^{1/\alpha_B}$ | K20 Eq.(1.4)，Table 5 |
| $\alpha_S = 0.76$，$S_c = 2.1\times10^3$ steps | $L(N,S)$ 的步数项 | K20 Eq.(1.6)，Table 5 |
| $N \propto C_{\min}^{0.73}$，$D \propto C_{\min}^{0.27}$ | K20 Table 6，$N_{\text{opt}} = 1.3\times10^9 C_{\min}^{0.73}$，$D_{\text{opt}} = 2\times10^{10}C_{\min}^{0.27}$ | K20 §6.1，Table 6 |
| $N \propto C^{0.88}$（未调 batch 的原始拟合） | K20 Fig. 14 左，PW24 引作 "Kaplan et al." 行 | K20 Fig. 14；PW24 Table 1 |
| $D \propto N^{0.74}$（8× 参数只要 5× 数据） | 由 $\alpha_N/\alpha_D$ 得，控制过拟合 | K20 §1.1，Eq.(1.5) |
| 算力最优应停在收敛损失之上 $\alpha_N/\alpha_S \approx 10\%$ | 由 $L(N,S)$ 推 | K20 Eq.(B.5) |
| 0.6×–2.2× 最优 size 之内只有很小额外开销 | $L(N,S)$ 框架下 | K20 Eq.(B.16)，§B.4 |
| 崩溃点 $C^*\sim10^4$ PF-days、$N^*\sim10^{12}$、$D^*\sim10^{12}$、$L^*\sim1.7$ nats | $L(C_{\min})$ 与 $L(D(C_{\min}))$ 的交点，「不确定一个数量级」 | K20 Eq.(6.8) |
| $a = 0.50/0.49/0.46$（三种方法） | MassiveText，70M–16B，bootstrap 80%×100 | CC22 Table 2 |
| $L = 1.69 + 406.4/N^{0.34} + 410.7/D^{0.28}$ | MassiveText，>400 run；未舍入值 $\alpha=0.33917084$，$\beta=0.2849083$ | CC22 Eq.(10)；EP24 Eq.(4) |
| 20–22 tokens/param（400M 到 10T 全程） | CC22 方法 1 的推荐表 | CC22 Table 3 |
| Chinchilla = 70B / 1.4T token / 与 Gopher 等 FLOPs | Gopher 预算 $5.76\times10^{23}$（更精确算法为 $6.3\times10^{23}$） | CC22 §4，Appendix F |
| 精确 FLOPs / $6ND$ = 0.99–1.10 | 73M 到 6.8B，$s = 2048$ | CC22 Table A4 |
| 方法 3 的参数暗示 **59** tokens/param（未舍入）/ **93**（舍入） | 补：$C = 5.76\times10^{23}$ 代入 $D_{\text{opt}}/N_{\text{opt}}$ | 补算，与 EP24 §3.3 的「约 70」同量级 |
| $L = 1.8172 + 482.01/N^{0.3478} + 2085.43/D^{0.3658}$，$a = 0.5126 \pm 0.018$ | 240 个重建点（去 5 离群点），BFGS 跑到收敛 | EP24 Eq.(3)，Table 1 |
| EP24 重拟合在 Gopher 预算下给 72.5B / 1.33T，**18.4 tokens/param** | 补算，$G = 0.1196$ | 补算，与 EP24 §3.3「around 20」一致 |
| CC22 的 CI $[0.454, 0.455]$ 需要约 60 万次训练才合理，实际约 400 次 | 标准误按 $\sqrt{n}$ 缩，$50^2 = 2500$ 倍 | EP24 §3.2 |
| 对数似然 562.25 → 837.78 → 879.77 | 舍入版 / 未舍入版 / EP24 最优；LR 检验 $p = 1.22\times10^{-16}$ | EP24 Table 2 |
| $\beta$ 从 0.2849 舍成 0.28，在 $D = 10^{11}$ 上造成 13% 的正偏差 | $(10^{11})^{0.0049} - 1$ | EP24 §3.1 |
| 含离群点版：$a = 0.512 \pm 0.032$，**25.6** tokens/param | 245 点 | EP24 Table 3，Appendix A.1 |
| $a$: 0.835 → 0.706 → 0.602 → 0.571 → **0.497** | RefinedWeb，OpenLM/Llama 风格，900+ run，5M–901M | PW24 Table 1 |
| $N_{\text{Kaplan}}$ 相对 $N$ 的偏差从 $-8.4\%$（901M）到 $-93.5\%$（5M） | $v = 50432$，depth 3–30 | PW24 Table 2 |
| $N_{\text{eff}}/N$ = 1.10 → 1.21 → 1.10（非单调） | $s = 2048$ | PW24 Table 2 |
| $\text{BS} = 0.00037N^{0.703}$（$R^2 = 0.986$），$\text{LR} = 3.7N^{-0.36}$（$R^2 = 0.997$） | 5M–108M 扫参，220M 验证，20 tokens/param 处 | PW24 Fig. 3 |
| $\beta_2 = 0.95$ 在 batch $\le 128$ 下次优，需 0.99/0.999 | AdamW，小 batch 梯度平方噪声大 | PW24 §3.5 |
| 常数 lr 也能复现 Chinchilla 律（$a$ 差 0.6%，Chinchilla 预算下模型大小差 15% 以内） | 修正 head FLOPs + warmup + 调超参之后 | PW24 §3.5 |
| 固定 lr schedule 每次实验 1.54e20 FLOPs，变长 cosine 2.99e20（约 2×）；超参扫 2.04e20 | 全部实验的成本核算 | PW24 §4.2 |
| $L^\star(C) = 128.93\,C^{-0.106} + 2.01$ | 调参后的算力最优损失，指数约为 K20 的两倍 | PW24 Fig. 4，§4.1 |
| $R_D^\star = 15.387756$，$R_N^\star = 5.309743$ | C4，182 个样本，7M–9B，1–500 epoch | MU23 Appendix A |
| 4 epoch 几乎无损：8.7B 模型 4 epoch 只比 1 epoch 高 **0.5%** 验证 loss | $D_C = 44$B vs 178B 唯一 token，总 token 都是 178B | MU23 §6 |
| ~16 epoch（$= R_D^\star$）之后收益急剧递减；40 epoch 时重复完全无价值 | C4 | MU23 §6，Fig. 1/5 |
| 100M 唯一 token 下最好点在 20–60× 更多参数/epoch，代价 ~7000× FLOPs，loss 降 >50% | 93 个模型 | MU23 §5 |
| 数据受限前沿的模型比 Chinchilla 前沿**少 27% 参数**且更好 | $9.3\times10^{21}$ FLOPs，25B 唯一 token | MU23 §5 |
| C4 拟合 $L = 1.87 + 521/N^{0.353} + 1488/D^{0.353}$；Gopher 预算 → 70.0B / 1.37T | 绑定 $\alpha = \beta$，54 个样本 | MU23 Eq.(20)，Appendix B |
| 7B 质量 + $10^{11}$ token 推理 → 6B 模型 / 1.18× 数据 | Chinchilla 常数，$\alpha=0.336,\beta=0.283$ | SF24 §2 |
| 30B 质量 + $10^{13}$ token 推理 → 13.6B 模型 / 2.84× 数据，总 FLOPs 降 **28%** | 同上 | SF24 §2 |
| 30B 质量 + 5T token 推理 → 16.4B / 3.27T，FLOPs 降 16% | Table 2 | SF24 Table 2 |
| 成本视角：30B 质量 + 17.5B 请求 → 8.58B / 12.1T，**省 58% 成本** | 训练 50% MFU、prefill 50%、decode 1%；70 in + 215 out；A100-80/40GB；INT8 | SF24 Table 3 |
| 同样 2T token 推理需求，Chinchilla-70B 只多 1.3% FLOPs，却贵 **36%** 成本 | decode 的 MFU 比训练低 50× | SF24 §6 |
| 只用 $\le100$ tok/param 拟合会高估长训练收益：$\alpha$ 0.08 → 0.18，$\beta$ 0.13 → 0.24 | 47 个模型，150M–6B，10–10000 tok/param | SF24 Table 1 |
| $N_{\text{cutoff}}$：S-BASE 937B，RL-R 85B，HASH 83B | **固定 130B token**；$\log N_{\text{cutoff}} = b/c$ | CL22 §5.2，Table 3 |
| $N=5$M + $E=128$ ≈ $N=55$M dense（推理算力差 10×） | 130B token | CL22 §4.3 |
| MoE 拟合 $a{=}18.1,\alpha{=}0.115,b{=}30.8,\beta{=}0.147,g{=}2.1,\gamma{=}0.58,c{=}0.47$；dense $16.3/0.126/26.7/0.127$ | $E = 64$，129M–3.7B，16B–130B token，RMSE 0.015 | KR24 Table 1 |
| 最优 granularity 随预算上升：$G = 8 \to 16 \to 32 \to 64$ | $2.95\times10^{18}$ → $4.97\times10^{25}$ FLOPs，$E = 64$ | KR24 Table 2 |
| MoE 在 $10^{20}$ FLOPs 省 20×，$10^{25}$ 以上省 >40× | 相对算力最优 dense，$G$ 也取最优 | KR24 §1，Fig. 1(b) |
| $G = 16$ 时路由开销吃掉收益（墙钟时间上 $G=8$ 最好） | $N = 64\times7$M，$D = 66$B，A100 | KR24 Fig. 5(b) |
| $E$ 越大，最优 $D/N_{\text{act}}$ 越高：$10^{20}$ 下 5.7（$E{=}1$）→ 37.2（$E{=}32$） | FineWeb-Edu，Switch top-1，280+ 模型 | LU25 Table 1 |
| Rule of thumb：固定总参数，$E \le 8$ 的 MoE 训 $E$ 倍 token 打败算力最优 dense | 同显存 | LU25 §4.5 |
| 最优 $E$：$10^{22}$ FLOPs 下 24GB→4、80GB→16、640GB→$\ge$32 | 16k token KV cache，bf16 | LU25 Table 2 |
| $\eta_{\text{opt}} = 0.3118 C^{-0.1250}$，$B_{\text{opt}} = 0.2920 C^{0.3271}$ | $10^{17}$–$2\times10^{19}$ 扫参，$10^{20}$ 验证 | DS24 Eq.(1) |
| $M_{\text{opt}} = 0.1715 C^{0.5243}$，$D_{\text{opt}} = 5.8316 C^{0.4757}$ | $M$ = 非 embedding FLOPs/token，8 个预算 $10^{17}$–$3\times10^{20}$ | DS24 Eq.(4) |
| 数据质量越高 $a$ 越大：Early 0.450 → Current 0.524 → OpenWebText2 0.578 | 三个数据集，同一套方法 | DS24 Table 4 |
| $6N_1/M$ 从 0.43（8 层 512 宽）升到 0.92（80 层 8192 宽） | $n_{\text{vocab}} = 102400$，$l_{\text{seq}} = 4096$ | DS24 Table 3 |
| Llama 3：$(\alpha, A) = (0.537, 0.299)$，外推 $3.8\times10^{25}$ FLOPs → 402B / 16.55T（≈42 tok/param） | $6\times10^{18}$–$10^{22}$ FLOPs，40M–16B，IsoFLOP + 二次拟合 | L3 §3.2.1 |
| 实际训 405B / 15.6T = 38.5 tokens/param | 大预算下 IsoFLOP 谷底变平，配比不敏感 | L3 §3.2.1，摘要 |

---

## 5. 常见误解与澄清

1. **「Kaplan 错了是因为学习率 schedule 没跟着训练长度调」。** 这是 CC22 §2 的**假说**，被 PW24 §3.4 直接证伪：修好 FLOPs 计数和 warmup 之后，逐 run 配 cosine decay 只把 $a$ 从 0.602 挪到 0.571，「most of the gap remains」；而 PW24 最终用**常数**学习率复现了 Chinchilla 律。真正的三个原因是：LM head 的 FLOPs 没算（贡献最大，$-0.13$）、warmup 相对小模型太长（$-0.10$）、优化超参没随规模调（$-0.07$）。PW24 Appendix A 还专门记录了「后续文献（Hu et al. §4.1、Hägele et al. §1）普遍把 CC22 的假说理解成是 decay 那一段的问题」。

2. **「Chinchilla 定律说 20 tokens/param」，然后引用 $L = E + A/N^{0.34} + B/D^{0.28}$。** 这两句话互相矛盾。20 来自**方法 1、2**（Table 3）；那组参数属于**方法 3**，代入 §2.6 的闭式解在 Gopher 预算下给 59（未舍入）到 93（舍入）tokens/param。EP24 §3.3 就是为了指出这个矛盾。要引「20」就引 Table 3 或 EP24 的重拟合 $L = 1.8172 + 482.01/N^{0.3478} + 2085.43/D^{0.3658}$。

3. **「$C = 6ND$ 是精确的」/「$6ND$ 只是忽略了注意力」。** 两处不准。第一，$N$ 数什么本身没有共识（四种口径，小模型上差 90%）；第二，注意力项的相对大小是 $s/(12d)$，训练窗口 $\le$ 隐藏维时确实 <10%，但长上下文（$s = 128$K，$d = 7168$）时高达 150%。第三，即使误差是常数，在 log-log 拟合里也只是平移；真正致命的是**随规模变化**的误差（PW24 Appendix B）。

4. **「注意力的 FLOPs 是 $4 n_{\text{layer}} s d$ 每 token 前向」。** 忽略了因果掩码。K20 Table 1 给的是 $2 n_{\text{layer}} s d$（已含 1/2）。PW24 Appendix B 明确指出 CC22 和 DS24 都用了 2 倍的值，「we believe this is likely because they do not account for the fact that the attention is causal」。DS24 Eq.(2) 的 $M = 72 n_l d^2 + 12 n_l d\, l_{\text{seq}}$ 里那个 12 就是 Kaplan 口径 6 的两倍。

5. **「Chinchilla 的置信区间很窄，说明这个定律很确定」。** CC22 报 $a \in [0.454, 0.455]$。EP24 §3.2 算过，要这么窄需要约 60 万次训练；CC22 只有约 400 次。根因是 L-BFGS-B 早停（Huber 取平均导致 loss scale 过高），bootstrap 时参数几乎没离开初值。真实标准误约 0.018。

6. **「MoE 到某个规模之后就不如 dense 了」（引 CL22 的 $N_{\text{cutoff}}$）。** CL22 §5 自己写明：所有结论只在他们固定的 **130B token** 下成立。KR24 §6.3 指出，固定 token 数会把大模型全部推进严重欠训的区域，而欠训正是 dense 占优的地方；放开 $D$ 并把 $G$ 也优化之后，**任何预算下 MoE 都更高效**，且差距随规模拉大（$10^{25}$ FLOPs 以上 >40×）。

7. **「专家越小越好」。** 只在算力预算足够大且路由开销不主导时成立。KR24 Eq.(10) 里路由的 active 参数是 $d_{\text{model}} E G c_r$，**随 $G$ 线性增长**；$d_{\text{model}} = 256$、$E = 64$、$G = 64$ 时路由参数超过专家 active 参数，性能反而下降（§7）。Fig. 5(b) 的墙钟实验里 $G = 16$ 已经被路由吃掉收益。最优 $G$ 是预算的函数（Table 2：8 → 64）。

8. **「重复数据没用 / 重复数据和新数据一样」。** 都不对。MU23 给的是一条连续曲线：$\le$ 4 epoch 几乎无损（8.7B 模型 4 epoch 只差 0.5%），到 $R_D^\star \approx 15$（16 epoch）收益已经明显递减，40 epoch 时完全无价值。而且有硬上界：无论重复多少次都不会好过在 $U_D(1 + R_D^\star) \approx 16 U_D$ 个新 token 上训一个 epoch。

9. **「数据不够就等比例缩小模型和数据」。** MU23 §5 的结论相反：因为 $R_N^\star (5.3) < R_D^\star (15.4)$，**多余参数比重复数据贬值更快**，所以额外算力应优先给 epoch。他们的实测：数据受限前沿的模型比 Chinchilla 前沿少 27% 参数、loss 更低。

10. **「Chinchilla 公式可以外推到几千 tokens/param」。** SF24 §5 用 47 个模型（最高 10,000 tok/param）测过：模型确实还在变好，**但比公式预测的慢**；而且只用 $\le$100 tok/param 的数据拟合会系统性高估长训练的收益（Table 1：$\alpha$ 从 0.08 涨到 0.18，$\beta$ 从 0.13 涨到 0.24，曲线变平）。CC22 的数据几乎全在 $\le$100。这个警告对 SF24 自己的推理成本算例同样适用。

11. **「Llama 3 训 15T token 是因为不 care Chinchilla」。** L3 §3.2.1 自己也拟了 scaling law，得到 $D \propto C^{0.537}$，外推到他们的预算给的就是 **402B / 16.55T（≈42 tokens/param）**，实际训 405B / 15.6T 基本落在自家前沿上。真正「远超算力最优」的是他们的 8B / 70B（论文明写「we also train our smaller models for much longer than is compute-optimal」）。

12. **「最优配比是个普适常数」。** 不是。它至少依赖：数据质量（DS24 Table 4：$a$ 从 0.450 到 0.578）、是否 MoE 与专家数（LU25 Table 1：$E$ 从 1 到 32，$D/N$ 从 5.7 到 37.2）、是否计入推理需求（SF24）、数据是否受限（MU23）。$D/N$ 随算力变化的方向由 $\alpha$ 与 $\beta$ 的大小关系决定（§2.6 补的公式：$D/N \propto C^{(\alpha-\beta)/(\alpha+\beta)}$）。

13. **「K20 是个纯经验拟合，没有自洽性检查」。** K20 §6.3 自己就发现了矛盾：算力最优路径上数据增长太慢（$D \propto C^{0.26}$），迟早撞穿 $L(D)$ 给的下界，交点在 $C^*\sim10^4$ PF-days / $L^*\sim1.7$ nats。他们甚至猜测这个交点是「Transformer 语言模型性能的上限」。这段常被忽略，但正是「必须有不可约项 $E$」的动机——CC22 的形式里有 $E = 1.69$，就不会出现这个矛盾。

---

## 6. 与本专栏其他文章的接口

**已有文章讲过、这篇只需引用（不重复推）：**

| 概念 | 在哪讲过 | 这篇怎么用 |
|---|---|---|
| 六种并行、切什么、集合通信量、device mesh | `llm-parallel-overview.mdx`（§「一张表收尾」的通信量表，§「怎么叠：一张 device mesh」） | 只在讲「算力预算 $C$ 怎么变成墙钟时间」时引一句：$C$ 是 FLOPs，实际时间 = $C/(\text{卡数}\times\text{峰值}\times\text{MFU})$，MFU 由并行策略决定，链接过去 |
| 气泡 $(P-1)/m$、在途激活 $P-r$ | `llm-pipeline-1f1b.mdx` | 只在解释「为什么 MFU 不是 1」时引用 |
| 每参数 16 字节、ZeRO 三级 | `llm-dp-zero.mdx`（§「每个参数 16 字节」） | 讲 LU25 的「显存最优」时要用：总参数 × 每参数字节 = 训练显存的静态部分。**不重复推 16 字节** |
| 五类显存、激活公式 $a\times S\times \frac{1}{P}\times n_{\text{在途}}$、重算/量化/offload 三种货币 | `llm-memory-ledger.mdx` | LU25 §4.2/4.3 的 memory-optimal 讨论需要「总参数占多少显存」这一行，直接链接 |
| 前缀缓存、KV 池、集群路由 | `llm-serving-cache.mdx` | SF24 §6 的推理成本模型里，「decode MFU ~1%」和「prefill 接近训练 MFU」这两个前提，正是那篇讲的东西。这里只引数字，**不重复讲缓存机制** |
| DeepSeekMoE 细粒度 expert + shared expert 的**具体配置** | `deepseek-v4-05-moe.mdx`（§「骨架：DeepSeekMoE」，routed expert 数 256/384） | 讲 granularity 时可以说「DeepSeekMoE 的细粒度切分就是 KR24 定义的 $G > 1$，具体配置见那篇」 |
| LatentMoE 的五步论证、$\alpha = 4$ 的推荐 | `kimi-k3-05-stable-latentmoe.mdx` | 同上，那是**模型特有**的旋钮选择；本篇只给通用的 $L(N,D,G)$ 和最优 $G$ 随预算上升的规律 |
| K3 / V4 的参数账（总参 vs 激活参数） | `kimi-k3-05`、`deepseek-v4-00` §「参数账」 | 讲 $N_{\text{act}}$ vs $N_{\text{total}}$ 时引作实例，不重算 |

**这篇独占、别的文章不要重复：**

- $C = 6ND$ 的逐项推导与 $r = s/(12d)$ 的临界比值（**这是全专栏的公共基础设施**，其他文章要用直接链回来）。
- $N$ 的四种口径对照表。
- 拉格朗日推 $N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$ 的完整过程与平衡条件 $\alpha AN^{-\alpha} = \beta BD^{-\beta}$。
- Kaplan/Chinchilla 分歧的三因子归因。
- 数据重复的有效数据量公式。
- 推理感知的目标函数。
- MoE 的三代 scaling law（EPC / granularity / joint）——**只讲定律本身，具体模型怎么选 $E$、$G$ 留给模型连载**。

**留给别的文章（本篇不展开，只提一句并留钩子）：**

- **临界 batch size 与梯度噪声尺度**（K20 §5.1 Eq.(1.4)，McCandlish et al. 2018；PW24 §3.5 对「临界 batch 以下随便选」的反驳）——这该是「并行」章 DP 子系列的一篇（`drafts/llm-parallel/PLAN-dp-fsdp.md` 里如果没有，值得加），本篇只给 $B_{\text{crit}} = B_*/L^{1/\alpha_B}$ 和 DS24/PW24 的两条经验式，不展开推导。
- **学习率 schedule 本身**（cosine vs WSD vs 常数）——PW24 §4.1 显示它对 loss 影响很大但对 allocation 影响很小。可以是独立一篇「学习率与训练时长」。
- **downstream 能力的可预测性**（L3 §3.2.1 的两段式：loss → 归一化 NLL → sigmoid → accuracy；PW24 §5.2 把它列为 open problem）——留给「评测」方向。
- **MoE 的负载均衡、all-to-all 实现、EP 通信**——`llm-parallel-overview.mdx` 已列为待写的第 4 篇。
- **量化对 scaling law 的影响**（Kumar et al. 等）——本篇完全没覆盖，可以是「性能优化」章的延伸。

---

## 7. 图的建议

**图 1（主图）：一张 $(N, D)$ 平面 + 两条前沿 + 三条约束线。**
横轴 $\log N$，纵轴 $\log D$。画上：
- $L(N,D) = E + A/N^\alpha + B/D^\beta$ 的等值线（几条 iso-loss 曲线，凸向原点）；
- 等算力线 $6ND = C$（斜率 $-1$ 的直线族）；
- **算力最优前沿**（每条 iso-loss 曲线上 $6ND$ 最小的切点连成的线），斜率 $= b/a = \alpha/\beta$；
- 在切点处标注**平衡条件** $\alpha A N^{-\alpha} = \beta B D^{-\beta}$，用两个不同颜色的小柱子表示「模型项」和「数据项」两部分可约损失，比例是 $\beta : \alpha$。

要表达的机制：**最优点是「等算力线与 iso-loss 曲线相切」的几何事实**，$a + b = 1$ 是约束 $C = 6ND$ 的直接结果，$D/N$ 随 $C$ 变化的方向由 $\alpha - \beta$ 的符号决定。同一张图上叠一条虚线表示「加了推理成本之后」的约束线（斜率变成 $6D + 2D_{\inf}$ 那一项主导，线变陡），切点沿 iso-loss 曲线**向左上滑**（更小的 $N$、更多的 $D$）——这一笔就把 SF24 讲完了。

**图 2：Kaplan → Chinchilla 的「阶梯」瀑布图。**
横轴是五个状态（复现 Kaplan / 算 head FLOPs / 修 warmup / 加 cosine / 调超参），纵轴是指数 $a$，从 0.835 逐格降到 0.497，每格标注降幅与原因，右侧画一条 $a = 0.5$ 的参考线和一条 $a = 0.73/0.88$ 的参考线，误差棒用 PW24 Table 1 的 95% CI。第四格（cosine decay）只降 0.03，视觉上就能看出**「学习率衰减不是主因」**。

配套的小插图：一条 $N_{\text{Kaplan}}/N$ 随模型大小变化的曲线（$-93.5\%$ → $-8.4\%$），说明「这是随规模变化的偏差，所以会扭转斜率，而不只是平移」。

**图 3：重复数据的折价曲线。**
横轴 epoch 数（对数，1 到 100），纵轴「有效 token / 实际 token」，即 $D'/D = \frac{1 + R_D^\star(1 - e^{-R_D/R_D^\star})}{1 + R_D}$。在 $R_D^\star = 15.4$ 处画竖线，标出三个锚点：4 epoch（$D'/D \approx$ 接近 1，「几乎无损」）、16 epoch（$1-1/e$ 折价点）、40 epoch（几乎水平，「重复无价值」）。右侧画一条水平渐近线 $D' \to 16 U_D$，标注「无论重复多少次的上限」。

如果只画两张，选图 1 和图 2：图 1 是「怎么算」，图 2 是「为什么大家算错了」。图 3 可以退化成正文里的一个小表。

---

## 8. 待确认 / 没查到的点

1. **SF24 Eq.(11) 里的因子 3 没能复原。** 从 Eq.(8)–(10) 消 $\lambda$ 应得 $\alpha A N^{-\alpha}\cdot\frac{1}{6D_{\text{tr}}+2D_{\inf}} = \beta B D_{\text{tr}}^{-\beta}\cdot\frac{1}{6D_{\text{tr}}}$，整理后 $\alpha A N^{-\alpha} = \beta B D_{\text{tr}}^{-\beta}\big(1 + \frac{D_{\inf}}{3D_{\text{tr}}}\big)$，即 $D_{\inf}=0$ 时回到 $\alpha AN^{-\alpha} = \beta B D^{-\beta}$（与 §2.6 一致，**没有** 3）。而论文 Eq.(11) 写的是 $\frac{A}{N^\alpha} = \frac{3\beta B D^{-\beta} + D_{\inf}\beta B D^{-\beta-1}}{3\alpha}$，即 $\alpha AN^{-\alpha} = \beta BD^{-\beta}(1 + \frac{D_{\inf}}{3D})$——**其实是一致的**（我上面的整理和它相同）。写作时按我推的形式写，并注明与论文 Eq.(11) 等价。*（此条已自查通过，保留记录以便复核。）*

2. **SF24 Table 2 第一行的 "6.33M" 与 Table 3 第三行的 "430B"** 明显是 PDF→文本的转录损坏。按 $6ND$ 与相邻行的量级反推，前者应是 ~857M（$6\times N\times46.8\text{B} = 2.41\times10^{20} \Rightarrow N = 8.6\times10^8$），后者应是 4.30B。**写文章前需要回原 PDF 的表格图确认。**

3. **EP24 §3.3 说 CC22 方法 3 的参数「暗示约 70 tokens/param」，我算出的是 59（未舍入）/ 93（舍入，$C = 5.76\times10^{23}$）。** 差异可能来自他们取的算力点不同（比值随 $C^{0.087}$ 增长：$10^{24}$ 时 62，$10^{26}$ 时 92.5）或用了别的 $\alpha,\beta$ 精度。不影响定性结论，但引用时应给出自己算的数和条件，不要直接抄「70」。

4. **LU25 的 dense（$E=1$）拟合给出的 $D/N$ 只有 4.7–5.7**（Table 1），远低于 Chinchilla 的 20。他们的 $|\mu|, |\nu| \approx 0.18$–$0.20$ 也远小于 CC22 的 0.34/0.28。可能原因：FineWeb-Edu 是高度过滤的高质量数据（按 DS24 的规律，高质量 → 更多算力给模型 → 更低 $D/N$）；也可能与他们的 batch ramp-up、SwiGLU $3d$、GPT-2 tokenizer 有关。**论文没有直接讨论「为什么我们的 dense 基线偏离 Chinchilla 这么多」，这是一个需要在写作时明确标注的不确定性**，不要把 Table 1 的绝对数当普适结论，只用它的**趋势**（$E$ 越大 $D/N$ 越高）。

5. **KR24 Table 2 的 $D/N_{\text{act}}$ 随规模下降（43.7 → 7.9），LU25 Table 1 的 $D/N_{\text{act}}$ 随 $E$ 上升。** 两篇同一批作者，结论方向不冲突（一个是随 $C$ 变，一个是随 $E$ 变），但绝对数差很多（KR24 在 $E=64$、$10^{20}$ FLOPs 附近给 ~40，LU25 在 $E=32$、$10^{20}$ 给 37.2，倒是接近）。**没有找到两篇之间的直接对照说明**，写作时分开引用各自的实验条件。

6. **K20 §2.1 的「$d_{\text{model}} > n_{\text{ctx}}/12$ 时注意力开销是很小的一部分」这句话，按 $r = s/(12d)$ 算在 $d = s/12$ 时 $r = 1$（100%）。** 我按公式推的结论与原文措辞不一致。可能原文的意思是「$d \gg n_{\text{ctx}}/12$」（原文下一句确实写了 $d_{\text{model}} \gg n_{\text{ctx}}/12$）。**写作时用 $r = s/(12d)$ 这个式子，不要引原文那句阈值。**

7. **CC22 Table A4 的「精确 FLOPs / $6ND$」比值里的 $N$ 是哪个口径**没有明说（从比值 1.03–1.10 在小模型偏大看，$N$ 应含 embedding，即 $N_2$；否则小模型的比值会远大于 1.10）。PW24 Appendix B 说 CC22 方法 3 用的是 $N' = N + dv$。**Table A4 用的是不是同一个 $N$，论文没写。**

8. **CL22 的 $\hat E$ 变换里 $E_{\min}$ 在 Eq.(10) 固定为 1，但 §4.4 说改用 $(F, B)$ 变量时「setting $E_{\min}$ to $\frac{1}{2}$」**，为什么是 1/2 没有解释。LU25 Eq.(4) 抄这个变换时写的是 $E - 1$（即 $E_{\min}=1$）。不影响主线。

9. **MU23 Eq.(5) 的「指数衰减」推导过程在 Appendix A**，我只读到了拟合部分（Eq.(16)(17)）和「After some derivations and approximations」这句，**没有逐步核对 Eq.(11)–(15) 的推导**（论文里提到一个小量 $\delta \approx 6\times10^{-2}$ 的假设：「This value of $R_D^\star$ yields $\delta \approx 6\times10^{-2}$ (0.19 for $R_N^\star$), which respects the assumption that $\delta$ is small」）。如果文章要讲这条公式的来历，需要回去补读 Appendix A 的 Eq.(11)–(15)。

10. **K20 的 $\alpha_C^{\min}$ 在正文 Eq.(6.4) 写 $\approx 0.054$、附录 Eq.(B.7) 写 $\approx 0.052$、Table 5 的拟合值是 0.050**，三处不一致，论文没解释。我按公式算是 0.0520。写作时给公式和三个数，标注不一致。

11. **没有查证的相关工作**：Pearce & Song, *Reconciling Kaplan and Chinchilla scaling laws*（arXiv:2406.12907，PW24 §5.1 作为并行独立工作讨论：他们也定位到 last-layer FLOPs，但**没有**发现 warmup 问题，所以复现 Kaplan 时只到 0.73 而非 0.88，且实验规模小 3 个数量级）；Hu et al.（MiniCPM）报告更高的 token/param 比；Gadre et al.（超越算力最优的 loss 预测）；Abnar et al. 2025（最优稀疏度）。这些都只从二手引用中读到，**没有读原文**。

12. **本笔记没有覆盖**：多模态/视觉的 scaling law、迁移与微调的 scaling law、推理时算力（test-time compute）的 scaling、量化位宽进入 scaling law、以及 scaling law 的理论解释（Michaud et al. 的 quantization model、Bordelon et al. 等）。如果文章要提，需要另做一手调研。
