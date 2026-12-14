# MoE 的通用部分：router、top-k、shared expert、负载均衡

> 本文是给写作用的一手资料精读笔记，不是博客正文。所有结论都标了出处（论文章节/公式/表号，或代码文件+函数名）。查不到的进第 8 节。

## 0. 一句话：这篇要解决什么问题

MoE 把 FFN 换成"一堆 FFN + 一个 router"之后，模型多了一个**离散的、不可微的、而且会自我强化地失衡的**决策环节；这篇要把这个环节拆开：router 用什么函数打分、top-k 怎么取、梯度沿哪条边回传、用什么机制把负载摁平（辅助损失 / 容量截断 / expert 选 token / per-expert 偏置），以及这些机制各自付出什么代价（梯度干扰 / 丢 token / 破坏因果 / 多一个控制器超参）。

---

## 1. 一手资料清单（URL + 版本 + 读了哪些部分）

论文（本地已转 txt，路径 `<S>` = `/tmp/claude-1000/-home-ljb-JavaZeroo-github-io/cdfd8a65-bb94-4fce-a266-7078506d7eea/scratchpad`）：

| 简称 | arXiv | 本地文件 | 实际读了 |
|---|---|---|---|
| Shazeer 2017（Sparsely-Gated MoE） | [1701.06538](https://arxiv.org/abs/1701.06538) v1 | `<S>/moe/1701.06538.txt` | §2（式 1）、§2.1 GATING NETWORK（式 2–5）、§3.1 shrinking batch、§4 BALANCING EXPERT UTILIZATION（式 6–7）、Appendix A LOAD-BALANCING LOSS（式 8–11 + Table 6）、Appendix B 层次 MoE（式 12–14）、Appendix F STRICTLY BALANCED GATING（式 15–20） |
| GShard | [2006.16668](https://arxiv.org/abs/2006.16668) | `<S>/moe/2006.16668.txt` | §2.2 Position-wise MoE Layer（式 1–3）、Algorithm 1 全文（含 (13) 行的 ℓaux）、Algorithm 2、§3.1 复杂度分析、§1 摘要里的 600B/2048 TPU 数字 |
| Switch Transformer | [2101.03961](https://arxiv.org/abs/2101.03961) | `<S>/moe/2101.03961.txt` | §2.1 Simplifying Sparse Routing（式 1–2）、§2.2 分布式实现 + 容量式 (3)、可微负载均衡损失（式 4–6）、Table 1/2/3、Figure 5（7× 加速）、Appendix B No-Token-Left-Behind、Appendix C 探索策略 Table 11 |
| ST-MoE | [2202.08906](https://arxiv.org/abs/2202.08906) | `<S>/moe/2202.08906.txt` | Table 1 术语表（CF 定义）、§3 稳定性 + router z-loss（式 5–6）、Table 4、§3.4 精度与 roundoff（脚注 7 的算例）、§4.2 Table 5（drop 率 vs SuperGLUE）、§5.1/5.2 Table 8/9（CF 与 top-n）、Appendix A（aux loss 式 7–9）、Appendix B（cz sweep）、Appendix C Table 16/17、Appendix D BPR + Table 18、Appendix J 负面结果 |
| Expert Choice | [2202.09368](https://arxiv.org/abs/2202.09368) | `<S>/moe/2202.09368.txt` | §3.1 token-choice 的问题、§3.2 EC 定义（式 1–4）、§3.3 带约束的 EC（熵正则 LP）、§4.2–4.7 实验、Table 2/3/4、Fig 3/4、§6 Limitations |
| DeepSeekMoE | [2401.06066](https://arxiv.org/abs/2401.06066) | `<S>/moe/2401.06066.txt`（有 NUL 字节，先 `tr -d '\000'` 成 `dsmoe.txt`） | §2 基础式 (5)、§3.1 细粒度分割（式 6–8 + 组合数）、§3.2 shared expert 隔离（式 9–11）、§3.3 两个 balance loss（式 12–17）、§4.1.3 超参、Table 1/2、§4.4 消融、§4.5 专家特化分析、§5.1.2 16B 配置 |
| Loss-Free Balancing | [2408.15664](https://arxiv.org/abs/2408.15664) | `<S>/moe/2408.15664.txt` → `lossfree.txt` | §2.2 aux loss（式 2）、§3 Loss-Free（式 3 + Algorithm 1）、Table 1 性质对比、§4 实验 Table 2/3/4 + Fig 3/4/5、§5.1 EP 兼容性、§5.2 未来 token 泄漏、Appendix A/B（Table 5 架构）、Appendix C softmax gate（Table 6）、Appendix D.1 泄漏比特数（式 7）+ D.2 |
| MoE Scaling Law（granularity） | [2402.07871](https://arxiv.org/abs/2402.07871) | `<S>/moe/2402.07871.txt` → `gran.txt` | §3 定义、§4 GRANULARITY（G = dff/dexpert，E = N_MoE/N_ff，N_expert = G·E，式 3）、§5.1–5.4 联合 scaling law（式 4–9 + Table 1 拟合值）、§6.1 路由 FLOPs（式 10）、§6.3 Table 2 compute-optimal G、§7 极端粒度 |

代码：

| 仓库 | commit / 位置 | 读了什么 |
|---|---|---|
| NVIDIA Megatron-LM | `<S>/Megatron-LM`，HEAD = `b1fe7599e18a213292600177ad7ff290a1127160`（2026-09-05） | `megatron/core/transformer/moe/router.py`：`Router.gating`、`TopKRouter.routing`、`_apply_aux_loss`/`_apply_seq_aux_loss`/`_apply_global_aux_loss`、`attach_and_log_load_balancing_loss`、`apply_z_loss`、`sinkhorn_load_balancing`、`quantile_balancing`、`_apply_expert_bias`、`InferenceTopKRouter`；`moe/moe_utils.py`：`switch_load_balancing_loss_func`、`z_loss_func`、`get_capacity`、`sinkhorn`、`MoEAuxLossAutoScaler`、`group_limited_topk`、`topk_routing_with_score_function`、`compute_routing_scores_for_aux_loss`、`apply_router_token_dropping`、`get_updated_expert_bias`、`pad_routing_map`；`moe/shared_experts.py`：`SharedExpertMLP`；`core/distributed/finalize_model_grads.py`：`_update_router_expert_bias`、`reset_model_temporary_tensors`；`core/transformer/transformer_config.py`：`moe_router_*` 全部字段与断言 |
| DeepSeek 官方推理代码 | `<S>/papers/dsv3code/model.py` | `ModelArgs`（MoE 部分）、`Gate.forward`、`Expert`、`MoE.__init__/forward` |
| vLLM | `<S>/vllm` | `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py`（`grouped_topk`）、`router/` 目录清单（对照"推理侧没有 capacity/drop"） |

---

## 2. 核心机制与推导

### 2.1 一层 MoE 的三个自由度

Shazeer 2017 式 (1)：

$$
y = \sum_{i=1}^{n} G(x)_i\, E_i(x)
$$

> "We save computation based on the sparsity of the output of G(x). Wherever G(x)i = 0, we need not compute Ei(x)."（1701.06538 §2）

一层 MoE 的全部设计空间落在三处：

1. **$G$ 怎么算**：打分函数（softmax / sigmoid / sqrt-softplus）、归一化放在 top-k 之前还是之后、要不要加噪声、要不要加偏置。
2. **稀疏模式怎么选**：token 选 expert（top-k）还是 expert 选 token（Expert Choice）；选完之后要不要被容量截断。
3. **怎么防止塌缩**：辅助损失、容量+drop、per-expert 偏置、或者干脆用不学的路由（hash）。

后面每一节对应其中一处。

GShard 把它写成 Transformer 里的形式（2006.16668 式 1–3）：

$$
\mathcal{G}_{s,E} = \mathrm{GATE}(x_s),\quad
\mathrm{FFN}_e(x_s) = w_o^e \cdot \mathrm{ReLU}(w_i^e \cdot x_s),\quad
y_s = \sum_{e=1}^{E} \mathcal{G}_{s,e}\cdot \mathrm{FFN}_e(x_s)
$$

DeepSeekMoE 加上残差和 shared expert 之后是式 (9)：

$$
\mathbf h_t^l = \sum_{i=1}^{K_s}\mathrm{FFN}_i(\mathbf u_t^l)
+\sum_{i=K_s+1}^{mN}\big(g_{i,t}\,\mathrm{FFN}_i(\mathbf u_t^l)\big)+\mathbf u_t^l
$$

**先摆一个动机上的观察**（这是后面所有机制的共同前提）：Shazeer §4 开门见山地说了失衡是自我强化的——

> "We have observed that the gating network tends to converge to a state where it always produces large weights for the same few experts. This imbalance is self-reinforcing, as the favored experts are trained more rapidly and thus are selected even more by the gating network."（1701.06538 §4）

这句话解释了为什么 MoE 里所有的"均衡"机制都不是锦上添花，而是训练能不能跑起来的前提：router 和 expert 之间是一个正反馈回路，没有外力它会自己收敛到只用几个 expert。

---

### 2.2 gating 函数：三种形式，三条不同的梯度路径

#### 2.2.1 三种形式的定义

设 router logits $z = W_r x \in \mathbb R^{N}$，选中集合 $\mathcal T = \operatorname{argtop}_k(\cdot)$。

**(A) softmax-then-topk（pre-softmax）**。Switch 用的就是这个（2101.03961 式 1–2）：

$$
p_i(x)=\frac{e^{z_i}}{\sum_{j=1}^N e^{z_j}},\qquad
y=\sum_{i\in\mathcal T} p_i(x) E_i(x)
$$

注意：**权重不重新归一化**，$\sum_{i\in\mathcal T}p_i < 1$。Switch 论文明确说这个形式保住了 router 的可微性：

> "Note that for both MoE and Switch Routing, the gate value pi(x) in Equation 2 permits differentiability of the router."（2101.03961 §2.1）

**(B) topk-then-softmax（post-softmax）**。先在原始 logits 上取 top-k，再只对这 $k$ 个做 softmax：

$$
\mathcal T=\operatorname{argtop}_k(z),\qquad
g_i=\frac{e^{z_i}}{\sum_{j\in\mathcal T}e^{z_j}}\ (i\in\mathcal T)
$$

此时 $\sum_{i\in\mathcal T}g_i = 1$。Megatron 的**默认**就是这个（`moe_router_pre_softmax: bool = False`，注释："By default, softmax is done after top-k"）。

**(C) sigmoid（或 sqrt-softplus）打分 + 归一化**。DeepSeek-V3 起改成这个：

$$
s_i=\sigma(z_i),\qquad
\mathcal T=\operatorname{argtop}_k(s+b),\qquad
g_i=\gamma\cdot\frac{s_i}{\sum_{j\in\mathcal T}s_j}
$$

代码见 `<S>/papers/dsv3code/model.py::Gate.forward`（下面第 3 节摘录）。Megatron 里对应 `score_function ∈ {softmax, sigmoid, sqrtsoftplus}`。

GShard 是 (A) 的一个变体：top-2 之后把两个 gate 除以它们的和（Algorithm 1 第 (6)、(16) 行：`g1 ← g1/(g1+g2)`、`g2 ← g2/(g1+g2)`），也就是 softmax 先在全体上算、然后在选中的 2 个上重新归一化。

#### 2.2.2 梯度是否流经未被选中的 expert（推导）

关键在于**未选中的 logits 有没有出现在计算图里**。

**(A) pre-softmax**：$p_i$ 的分母 $\sum_{j=1}^N e^{z_j}$ 遍历所有 $N$ 个 expert，所以对任意 $j$（包括未选中的）：

$$
\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)\neq 0
$$

于是主损失 $\mathcal L$ 对未选中 expert 的 router 行 $W_r[j,:]$ 有非零梯度：

$$
\frac{\partial \mathcal L}{\partial z_j}
=\sum_{i\in\mathcal T}\frac{\partial\mathcal L}{\partial p_i}\,p_i(\delta_{ij}-p_j)
\;\overset{j\notin\mathcal T}{=}\;-p_j\sum_{i\in\mathcal T}\frac{\partial\mathcal L}{\partial p_i}p_i
$$

**（补）** 这一项的符号很好解释：括号里 $\sum_{i\in\mathcal T}\frac{\partial\mathcal L}{\partial p_i}p_i$ 是"当前选中的这批 expert 有多亏"，如果选中的 expert 让损失上升（该项为正），那么所有未选中 expert 的 logit 都会被**抬高**，抬高幅度正比于它们现在的概率 $p_j$。也就是说 pre-softmax 天然带一点"探索"：选错了会顺手把所有候选人的分数一起往上抬。这是 (A) 相对于 (B) 唯一实质的区别。

注意：无论 (A) 还是 (B)，**未选中 expert 的权重矩阵 $W_1^{(j)}, W_2^{(j)}$ 永远拿不到梯度**——它们根本没参与前向。所谓"梯度流经未选中的 expert"只可能发生在 router 那一列上。这个区分在网上经常被搅在一起。

**(B) post-softmax**：$\operatorname{argtop}_k$ 是分段常数，未选中的 $z_j$ 完全不进入 $g$ 的表达式，因此 $\partial\mathcal L/\partial z_j = 0$（几乎处处）。router 只从被选中的 $k$ 个 expert 上收到梯度。

**(B) 的退化情形（重要）**：当 $k=1$ 时，post-softmax 对单个元素做 softmax，恒等于 1，导数恒为 0——**router 从主损失上一点梯度都收不到**，只能靠辅助损失或别的机制来学。这就是为什么 Switch 虽然是 top-1，却必须用 pre-softmax（式 1 的分母跑遍全部 $N$）。Megatron 代码里这两条路径在 `topk_routing_with_score_function` 里是并列的 `if use_pre_softmax:` 分支，用户可以配出 `topk=1 && pre_softmax=False` 这种坏组合，代码并没有拦。

**(C) sigmoid**：$s_i=\sigma(z_i)$ 逐元素算，然后 `torch.gather` 取选中的 $k$ 个。未选中的 $s_j$ 被算出来但没有被使用，梯度为 0。和 (B) 一样只有 $k$ 条路。但 (C) **不会**在 $k=1$ 时退化，因为 $\sigma'(z)\neq0$；只是 $k=1$ 时 Megatron 跳过归一化（`probs = scores / (sum) if topk > 1 else scores`），此时 $g=\sigma(z)$ 是一个真正的标量门。

#### 2.2.3 归一化放在 top-k 之前还是之后，对训练的影响

三点差别，逐条列：

1. **权重的和不同。** pre-softmax 不归一化时 $\sum_{i\in\mathcal T}p_i\in(k/N,1)$，是一个随 token 变化的、随训练推进会漂移的量（router 越自信，这个和越接近 1）。它相当于给 MoE 层输出加了一个**内生的、逐 token 的缩放**。post-softmax / sigmoid+renorm 把这个和钉在 1，去掉了这个漂移。DeepSeek 用 `route_scale`（`Gate.forward` 最后一行 `weights *= self.route_scale`）把归一化之后的和重新放大到一个**固定**常数，等于把"缩放"这件事从隐式变成了一个显式超参。

2. **expert 之间的耦合不同。** softmax 的分母是共享的：一个 expert 的 logit 涨，其他所有 expert 的分数必然跌。sigmoid 逐元素，解除了这个耦合（这正是 V2→V3 改打分函数的动机，见 `deepseek-v4-05-moe.mdx`）。代价是 sigmoid 的分数不再是概率、不再和为 1，**辅助损失的归一化必须自己补上**（见 2.3.5）。

3. **和 loss-free 偏置的相容性不同。** 加性偏置 $b$ 要能起作用，需要"分数 + 偏置"这个排序有意义。sigmoid 分数落在 $(0,1)$、量纲固定，偏置是一个可解释的"价格"；softmax 分数因为共享分母，两个 expert 的分差对**其他** expert 的分数敏感，同样的 $b$ 在不同 token 上效果不一样。Loss-Free 论文 Appendix C.2 明说：

> "Adjusting the per-expert bias for the softmax gate is more challenging due to the normalization property of softmax, which makes the score gap between two experts sensitive to the scores of other experts. In such a situation, we choose the $b_i = b_i + u * e_i$ variant to maintain load balance"（2408.15664 §C.2）

Megatron 直接把这条写成了硬断言（`transformer_config.py`，`__post_init__`）：

```python
if self.moe_router_enable_expert_bias and self.moe_router_score_function not in (
    "sigmoid",
    "sqrtsoftplus",
):
    raise ValueError(
        "Expert bias for aux-loss-free routing only supports 'sigmoid' and 'sqrtsoftplus' "
        "score functions. ..."
    )
```

**（补）经验排序**：sigmoid 基线本身就比 softmax 基线好。Loss-Free 论文 Fig 7：

> "the softmax gate exhibits higher perplexity under similar load balance conditions, and its performance is more sensitive to load imbalance compared to the sigmoid gate."（2408.15664 §C.1）

具体数字：softmax gate 下 loss-controlled 9.604 / loss-free 9.599（Table 6），而 sigmoid gate 下是 9.56 / 9.50（Table 2），同为 1B/100B tokens。

#### 2.2.4 Noisy top-k：噪声不是为了探索，是为了让负载可微

Shazeer 式 (3)(4)(5)：

$$
G(x)=\mathrm{Softmax}\big(\mathrm{KeepTopK}(H(x),k)\big)
$$
$$
H(x)_i=(x\cdot W_g)_i+\mathrm{StandardNormal}()\cdot \mathrm{Softplus}\big((x\cdot W_{noise})_i\big)
$$
$$
\mathrm{KeepTopK}(v,k)_i=\begin{cases}v_i & v_i \text{ 在 top-}k\\ -\infty & \text{otherwise}\end{cases}
$$

这里的 $-\infty$ 写法说明 Shazeer 用的是 **(B) post-softmax**（softmax 作用在 KeepTopK 之后；被置 $-\infty$ 的项贡献 0，等价于只对 top-k 归一化）。

噪声的用途，论文自己说得很清楚——**不是探索**：

> "The noise term helps with load balancing, as will be discussed in Appendix A."（§2.1）
> "Instead, we define a smooth estimator Load(X) of the number of examples assigned to each expert for a batch X of inputs. The smoothness allows us to back-propagate gradients through the estimator. **This is the purpose of the noise term in the gating function.**"（Appendix A）

具体推导（Appendix A 式 8–10）：定义 $P(x,i)$ 为"重新采一次第 $i$ 维的噪声、其它维噪声保持不变时，$G(x)_i$ 非零的概率"。$G(x)_i>0$ 当且仅当 $H(x)_i$ 超过**排除自身之后**的第 $k$ 大，于是

$$
P(x,i)=\Pr\Big[(x W_g)_i + \mathcal N(0,1)\cdot\mathrm{Softplus}((xW_{noise})_i) > \mathrm{kth\_excluding}(H(x),k,i)\Big]
$$
$$
=\Phi\left(\frac{(x W_g)_i-\mathrm{kth\_excluding}(H(x),k,i)}{\mathrm{Softplus}((x W_{noise})_i)}\right),\qquad
\mathrm{Load}(X)_i=\sum_{x\in X}P(x,i)
$$

$\Phi$ 是标准正态 CDF。**（补）** 为什么必须"排除自身"：如果直接用 $H(x)$ 的第 $k$ 大，当 $i$ 本身就是第 $k$ 大时，阈值等于自己，$P$ 恒等于 $1/2$，梯度信息被自己污染掉了。排除自身之后阈值与第 $i$ 维完全独立，$\Phi(\cdot)$ 才是一个干净的、对 $(xW_g)_i$ 单调递增的可微替身。

**（补）** 更本质地：$\mathbf 1[\cdot]$ 的期望在噪声下被"抹平"成了 CDF——这是把不可微的计数变成可微量的标准手法（和 Gumbel-softmax、直通估计是同一族思想），代价是需要一个可学习的噪声尺度 $W_{noise}$，Shazeer 把它初始化成全 0（连同 $W_g$）来保证开局负载均匀：

> "we initialize the matrices Wg and Wnoise to all zeros, which yields no signal and some noise."（Appendix A, Initial Load Imbalance）

这套 noisy top-k + 可微 Load 后来被 Switch 全部丢掉了（换成 $f\cdot P$ 一个损失），原因见下一节。Megatron 也没有实现它（router.py 只有 jitter 噪声 `apply_input_jitter`，作用在**输入**上而不是 logits 上，且 Switch Appendix C Table 11 的结论是 input jitter -1.468 优于 argmax -1.471、优于 sample softmax -1.570）。

---

### 2.3 辅助损失：为什么必须是 $f_i \cdot P_i$ 这个乘积

#### 2.3.1 Shazeer 的两个损失：importance 和 load

Shazeer 用了**两个**损失（式 6–7、10–11）：

$$
\mathrm{Importance}(X)=\sum_{x\in X}G(x),\qquad
\mathcal L_{importance}=w_{imp}\cdot \mathrm{CV}\big(\mathrm{Importance}(X)\big)^2
$$
$$
\mathcal L_{load}=w_{load}\cdot \mathrm{CV}\big(\mathrm{Load}(X)\big)^2
$$

$\mathrm{CV}$ 是变异系数（标准差/均值），平方后是尺度无关的失衡度。为什么要两个，论文说得很具体：

> "While this loss function can ensure equal importance, experts may still receive very different numbers of examples. For example, one expert may receive a few examples with large weights, and another may receive many examples with small weights."（§4）

也就是说：**门控质量之和均衡 ≠ token 数均衡**。前者管的是"这个 expert 对输出的贡献"，后者管的是"这张卡上有多少活"。系统上真正卡时间的是后者。

#### 2.3.2 GShard / Switch：把两个损失压成一个乘积

GShard 的推导写在正文里，是理解这个乘积的关键一段：

> "the term $c_e/S$ represents the fraction of input routed to each expert, and we want to minimize mean square of $c_e/S$. But because $c_e$ is derived from top-2 operation and is not differentiable, we use the mean gates per expert $m_e$ as a differentiable approximation and **replace $(c_e/S)^2$ with $m_e(c_e/S)$**, which can now be optimized with gradient descent."（2006.16668 §2.2）

也就是说：本来想优化的目标是 $\sum_e (c_e/S)^2$（$\ell_2$ 范数，在单纯形上唯一最小点是均匀分布），但 $c_e$ 不可微；于是**把平方拆成两个因子，一个保持硬计数（不可微，当常数），另一个换成可微的软概率**。这就是 $f\cdot P$ 的全部来历。

GShard Algorithm 1 第 (13) 行：

$$
\ell_{aux}=\frac{1}{E}\sum_{e=1}^{E}\frac{c_e}{S}\cdot m_e,
\qquad m_E=\frac{1}{S}\sum_{s=1}^{S}g_{s,E}
$$

Switch 式 (4)(5)(6)：

$$
\mathrm{loss}=\alpha\cdot N\cdot\sum_{i=1}^{N}f_i P_i,\quad
f_i=\frac 1T\sum_{x\in B}\mathbf 1\{\arg\max p(x)=i\},\quad
P_i=\frac1T\sum_{x\in B}p_i(x)
$$

#### 2.3.3 梯度推导（补：论文只说"P 可微、f 不可微"，没写出梯度）

把 $f$ 当常数（实现上 detach），对 $p_{j,t}$（token $t$ 在 expert $j$ 上的路由概率）求导：

$$
\frac{\partial \mathcal L_{aux}}{\partial p_{j,t}}=\frac{\alpha N}{T}f_j
$$

再经过 softmax 的 Jacobian $\partial p_i/\partial z_j = p_i(\delta_{ij}-p_j)$：

$$
\frac{\partial \mathcal L_{aux}}{\partial z_{j,t}}
=\sum_{i=1}^{N}\frac{\alpha N}{T}f_i\,p_{i,t}(\delta_{ij}-p_{j,t})
=\frac{\alpha N}{T}\,p_{j,t}\Big(f_j-\underbrace{\textstyle\sum_i f_i\,p_{i,t}}_{\langle f\rangle_{p,t}}\Big)
$$

于是梯度下降 $z_{j,t}\leftarrow z_{j,t}-\eta\frac{\alpha N}{T}p_{j,t}(f_j-\langle f\rangle_{p,t})$，读出三个性质：

1. **方向对。** $f_j$ 高于"以当前 token 的路由概率加权的平均负载"的 expert，logit 被压低；低于的被抬高。
2. **强度正比于 $p_{j,t}$。** router 只在自己已经给了质量的 expert 上被推，不会去动它根本不考虑的 expert。这是这个损失"温和"的原因。
3. **完美均衡时梯度精确为零。** 若 $f_j\equiv \bar f$（全部相等），则 $f_j-\langle f\rangle_{p,t}=\bar f-\bar f\sum_i p_{i,t}=\bar f(1-1)=0$。**注意这一步用到了 $\sum_i p_{i,t}=1$**——这就是为什么用 sigmoid 打分时，辅助损失里必须先把分数归一化（见 2.3.5 的 Megatron 代码）。

#### 2.3.4 为什么单用任一项都不行

**只用 $f$**：$f_i$ 是 $\mathbf 1\{\arg\max\}$ 的平均，对 $z$ 分段常数，梯度几乎处处为 0。没有任何信息可回传。

**只用 $P$**（比如 $\mathcal L=N\sum_i P_i^2$）：确实可微，且由 Cauchy–Schwarz，在 $\sum_i P_i=1$ 的约束下唯一最小点是 $P$ 均匀。但有两个毛病：

- **均匀的 $P$ 不蕴含均衡的负载。** 这正是 Shazeer §4 那句 importance/load 的区别：几个 token 给 expert A 很大的门控值，很多 token 给 expert B 很小的门控值，两者的 $P$ 可以相等而 $f$ 差很多。
- **它在负载已经均衡时仍然继续施压。** 梯度 $\partial\mathcal L/\partial z_{j,t}=\frac{2N}{T}p_{j,t}(P_j-\sum_i P_i p_{i,t})$ 只在 $P$ 均匀时为零，所以哪怕硬分派已经完全均衡，只要 router 的软分布还是尖的，损失就还在把它往均匀推——这是对语言建模目标的净干扰。$f\cdot P$ 形式则是"负载一均衡，压力立刻消失"，**不管 $p$ 有多尖**。

**（补）另一个角度**：固定 $f$ 时，$\sum_i f_i P_i$ 是 $P$ 的**线性**函数，在单纯形上它的负梯度方向就是"把概率质量从高 $f$ 的 expert 挪到低 $f$ 的 expert"，是一个一阶的重分配算子；而 $\sum P_i^2$ 是二次的，会额外惩罚任何尖锐性。前者只管均衡，后者顺带管熵——后者管多了。

#### 2.3.5 Switch 的 $\alpha N\sum f_iP_i$ 与 GShard 版本的差别

写成同一套符号（$f_i=c_i/(\text{分派总数})$，$P_i=$ 平均门控，$N=E$）：

| | 表达式 | 完美均衡时的值 | $E$ 变大时 |
|---|---|---|---|
| GShard 式 (13) | $\frac1E\sum_e f_e P_e$ | $\frac1E\cdot E\cdot\frac1E\cdot\frac1E=\frac{1}{E^2}$ | 损失值 $\propto E^{-2}$，均衡压力随 expert 数迅速稀释 |
| Switch 式 (4) | $\alpha\cdot N\sum_i f_i P_i$ | $\alpha\cdot N\cdot N\cdot\frac1N\cdot\frac1N=\alpha$ | 损失值与 $N$ 无关 |

Switch 论文对 $\times N$ 的解释是原文：

> "The final loss is multiplied by expert count N to keep the loss constant as the number of experts varies since under uniform routing $\sum_1^N(f_i\cdot P_i)=\sum_1^N(\frac1N\cdot\frac1N)=\frac1N$."（2101.03961 §2.2）

**（补）** 两者相差的因子是 $\alpha E^2$。实践含义：GShard 的 $k$（论文里 $L=\ell_{nll}+k\cdot\ell_{aux}$ 的那个 $k$）必须随 expert 数重新调，而 Switch 的 $\alpha$ 可以固定（他们全程用 $\alpha=10^{-2}$，扫过 $10^{-1}\sim10^{-5}$）。这就是"标准化"的实际价值。

**第二个差别，而且经常被忽略：$f$ 只统计 top-1。**

- GShard Algorithm 1 里，$c_E$ 在**第一个循环**（第 4–12 行，只处理 $e_1$）里累加，$\ell_{aux}$ 在第 (13) 行计算，**在第二个循环（处理 $e_2$）之前**。所以 $c_e$ 只是首选计数。
- ST-MoE Appendix A 式 (8) 写得更直白：$f_i=\frac1T\sum_{x\in B}\mathbf 1\{\arg\max p(x),i\}$——即使是 top-2 路由，$f$ 也只看 argmax。
- ST-MoE Appendix J 还专门做过这个实验并报告为负面结果：

  > "In the standard top-n MoE formalization there is only loading balancing over the top expert a token is sent to. We experimented with adding an auxiliary load balancing term to the other n−1 experts in top-n routing, but found this to provide minimal benefits."（2202.08906 Appendix J）

- 而 **Megatron 和 DeepSeekMoE 统计全部 top-k**：Megatron 的 `f_i = tokens_per_expert_i / (topk * T)`（`switch_load_balancing_loss_func` docstring 与实现一致），DeepSeekMoE 式 (13) 是 $f_i=\frac{N'}{K'T}\sum_t \mathbf 1(\text{token }t\text{ selects Expert }i)$。

DeepSeekMoE 式 (12)–(14) 的归一化方式又不一样，值得单独看：

$$
\mathcal L_{ExpBal}=\alpha_1\sum_{i=1}^{N'}f_iP_i,\quad
f_i=\frac{N'}{K'T}\sum_{t=1}^{T}\mathbf 1(\cdot),\quad
P_i=\frac1T\sum_{t=1}^{T}s_{i,t}
$$

其中 $N'=mN-K_s$（routed expert 数），$K'=mK-K_s$（激活的 routed 数）。**（补）** 它把 Switch 的 $\times N$ 折进了 $f$ 的定义里：此时 $\sum_i f_i=N'$，完美均衡时 $f_i\equiv1$、$P_i=1/N'$，$\sum f_iP_i=1$，损失值 $=\alpha_1$。和 Switch 完全等价，只是常数搬了个家，而且顺手把 $K'>1$ 的情况处理对了（Switch 的 $f$ 因为 $k=1$ 没有除以 $k$）。

**Megatron 的实现和 Switch 完全对齐**（见第 3 节摘录），docstring 里写的是 `loss = E * Σ (f_i * P_i)`，$f_i=\frac{1}{T\cdot topk}\sum_x \text{routing\_map}(x,i)$。

**sigmoid 打分时的补救**：Megatron 在算辅助损失之前会把 sigmoid/sqrtsoftplus 的分数**重新归一化到和为 1**：

```python
elif score_function == "sigmoid":
    scores = torch.sigmoid(logits.float())
    scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
```

（`moe_utils.py::compute_routing_scores_for_aux_loss`）。这正好补上了 2.3.3 第 3 条推导需要的 $\sum_i p_i=1$，否则"完美均衡时梯度为零"这条性质就不成立了。**这是一个只有读代码才看得到、论文里没人写的细节。**

#### 2.3.6 三个统计范围：micro-batch / sequence / global

Megatron 的 `TopKRouter.routing` 里三种辅助损失是**并列**叠加的（`_apply_aux_loss` + `_apply_seq_aux_loss` + `_apply_global_aux_loss`），差别只在 $f_i$ 和 $T$ 在哪个范围上统计：

- `aux_loss`：micro-batch（跨 TP×CP all-reduce 计数）。
- `seq_aux_loss`：把 batch 维折进 expert 维（`reshape(seq_length, -1)`），等于**每条序列各算一份再除以 bsz**。这就是 DeepSeek-V3/V4 的 sequence-wise auxiliary loss 的实现方式。
- `global_aux_loss`：跨梯度累积步累计 `global_tokens_per_expert`，在全局 batch 上算（引用 arXiv 2501.11873）。

**（补）为什么需要三个层级**：均衡是给谁看的？
- 给**训练效率**看 → 需要每个 computation batch（micro-batch × EP-DP）均衡，否则最慢的 expert 卡住这一层。
- 给**表达能力**看 → 只需要全局均衡，逐 batch 强行均衡反而是过度约束。
- 给**单序列鲁棒性**看 → 一整段代码全打到同一个 expert 上，全局统计看不出来，序列级损失能兜底。

DeepSeekMoE 的 device-level balance loss（式 15–17）是同一思路的另一个切法：把 expert 分成 $D$ 组（每组一张卡），只要求组间均衡：

$$
\mathcal L_{DevBal}=\alpha_2\sum_{i=1}^{D}f_i'P_i',\quad
f_i'=\frac{1}{|\mathcal E_i|}\sum_{j\in\mathcal E_i}f_j,\quad
P_i'=\sum_{j\in\mathcal E_i}P_j
$$

论文的理由直接写出来了：

> "When aiming to alleviate computation bottlenecks, it becomes unnecessary to enforce strict balance constraints at the expert level, because excessive constraints on load balance will compromise model performance. ... In practice, we set a small expert-level balance factor to mitigate the risk of routing collapse, and meanwhile set a larger device-level balance factor to promote balanced computation across the devices."（2401.06066 §3.3）

145B 模型的取值：$\alpha_1=0.003$（防塌缩），$\alpha_2=0.05$（保算力）。而 16B 模型因为用 PP、每层的全部 expert 都落在同一张卡上，**根本不需要 device-level 损失、也不 drop token**，$\alpha_1$ 直接降到 0.001。

#### 2.3.7 辅助损失怎么进反向：Megatron 的 AutoScaler 技巧

辅助损失是一个标量，但它要影响的是 router 的 logits。Megatron 不把它加进总 loss，而是用一个自定义 autograd Function 把它"挂"在 probs 这个激活上：

```python
class MoEAuxLossAutoScaler(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, aux_loss):
        ctx.save_for_backward(aux_loss)
        return output                      # 前向恒等
    @staticmethod
    def backward(ctx, grad_output):
        (aux_loss,) = ctx.saved_tensors
        aux_loss_backward_scale = MoEAuxLossAutoScaler.main_loss_backward_scale
        scaled_aux_loss_grad = torch.ones_like(aux_loss) * aux_loss_backward_scale
        return grad_output, scaled_aux_loss_grad   # 给 aux_loss 注入 dL/dL = scale
```

**（补）读法**：前向是恒等函数，反向时对第二个输入（aux_loss）返回一个全 1（乘上主 loss 的缩放），等价于在反向图里"点火"，让 `aux_loss` 这条子图按 $\partial\mathcal L/\partial\mathcal L_{aux}=\text{scale}$ 自己反传下去。好处是辅助损失不需要穿过 pipeline / 梯度累积 的 loss 汇总路径，也不需要改主 loss 的定义；坏处是 loss scale 要手动对齐（`set_loss_scale`），而且 `calculate_per_token_loss` 模式下需要那一大段乘 `num_local_tokens * tp_cp_group.size()` 的补偿（router.py 里有 20 行注释在解释这个）。

---

### 2.4 router z-loss

ST-MoE 式 (5)：

$$
L_z(x)=\frac1B\sum_{i=1}^{B}\left(\log\sum_{j=1}^{N}e^{x^{(i)}_j}\right)^2
$$

$B$ 是 token 数，$N$ 是 expert 数，$x\in\mathbb R^{B\times N}$ 是进 router 的 logits。总损失（式 6）：

$$
L_{tot}=L_{CE}+c_B L_B+c_z L_Z,\qquad c_z=0.001
$$

**动机（论文的说法）**：低精度下 logits 越大，舍入误差越大，而 router 里有指数函数，误差会被放大。ST-MoE §3.4 脚注 7 给了一个具体算例：

> "consider inputting 10 logits to a softmax function with values of 128 and one logit with a value 128.5. A roundoff error of 0.5 in bfloat16 will alter the softmax output by 36% and incorrectly make all logits equal. The calculation goes from $\frac{\exp(0)}{\exp(0)+10\exp(-0.5)}\approx0.142$ to $\frac{\exp(0)}{\exp(0)+10\exp(0)}\approx0.091$."

以及精度本身的量：bfloat16 有 7 位尾数、float32 有 23 位，同一数量级下 bf16 的舍入误差约是 fp32 的 $2^{16}=65536$ 倍（§3.4）。

**（补）梯度与"为什么不掉质量"**：令 $z_i=\mathrm{logsumexp}(x_i)$，则

$$
\frac{\partial L_z}{\partial x_{i,j}}=\frac{2}{B}\,z_i\cdot \mathrm{softmax}(x_i)_j
$$

关键在于 **softmax 对 logits 的整体平移不变**：$x\to x+c\mathbf 1$ 不改变任何路由决策，却把 $\mathrm{logsumexp}$ 改成 $z+c$。也就是说 logits 的"绝对高度"是模型里一个**不可辨识的自由方向**；z-loss 恰好只钉住这个方向，原则上可以在**完全不改变路由**的前提下降到 0（取 $c=-z$ 即可）。这解释了 Table 4 里"稳定性提升而质量不降（甚至微升）"：

| 方法 | Fraction Stable | Quality (neg log perp) |
|---|---|---|
| Baseline | 4/6 | −1.755 ± 0.02 |
| Update clipping (clip=0.1) | 3/3 | −4.206 ± 0.17（灾难性） |
| Router z-loss | 3/3 | −1.741 ± 0.02 |

**为什么不是 clip logits**，论文专门辩了一段：

> "Clipping the logits occurs after any roundoff errors – resulting in even larger discontinuities. In one view, clipping in itself is a roundoff error; conversely, the z-loss naturally encourages the model to produce logits that are small in value and thus more accurately modeled."（2202.08906 §3.4, "An aside on the router z-loss"）

**血统**：z-loss 不是 ST-MoE 发明的，是从 Mesh TensorFlow 里给最终 softmax 用的 z-loss 搬过来的（§3 引 Shazeer et al. 2018）。ST-MoE 还提到试过给 attention logits 也加 z-loss，同样改善稳定性（脚注 4）。

$c_z$ 的选取：Appendix B Fig 7 扫了 $\{0, 10^{-4},10^{-3},10^{-2},10^{-1}\}$，$\ge10^{-2}$ 时 z-loss 被压到接近 0（说明过强），选 $10^{-3}$。

**代码**（`moe_utils.py::z_loss_func`）就是字面翻译：`logsum = torch.logsumexp(logits, dim=-1); z_loss_values = torch.square(logsum)`。Megatron 在 `TopKRouter.routing` 里把它放在**最前面**（top-k 之前），并且只在 `self.training and torch.is_grad_enabled()` 时算——重算（activation recompute）时跳过，避免重复计入。

**和选择性精度的关系**：Switch 已经把 router 内部转 fp32（Table 2：float32 −1.718 / bfloat16 −3.780 发散 / selective precision −1.716，速度 1160 / 1390 / 1390 examples/sec）。ST-MoE 说在最大规模上"selective precision 仍然不够"，才加了 z-loss。Megatron 两条都有：`moe_router_dtype ∈ {fp32, fp64}` + `moe_z_loss_coeff`。

---

### 2.5 capacity factor 与 token drop

#### 2.5.1 容量的定义式

Switch 式 (3)：

$$
\text{expert capacity}=\left(\frac{\text{tokens per batch}}{\text{number of experts}}\right)\times\text{capacity factor}
$$

ST-MoE Table 1（术语表）：

> "Each expert can only process up to a fixed number of tokens, which is often set by evenly dividing across experts, $\frac{\text{tokens}}{\text{experts}}$. The capacity factor can expand or contract this amount to $CF\cdot\frac{\text{tokens}}{\text{experts}}$."

GShard 用的是"每组的分数容量"：全 batch $N$ 个 token 分成 $G$ 组，每组 $S=N/G$，每个 expert 在每组里的容量是 $2N/(G\cdot E)=2S/E$（§2.2 Local group dispatching）。**注意 GShard 是 top-2，分子上那个 2 就是"每个 token 占两个槽位"**。

Megatron 把这件事写清楚了（`moe_utils.py`）：

```python
def get_capacity(num_tokens, num_experts, capacity_factor, min_capacity=None):
    capacity = math.ceil((num_tokens / num_experts) * capacity_factor)
    ...
# 调用处（apply_router_token_dropping）：
expert_capacity = get_capacity(
    num_tokens=num_tokens * router_topk,   # ← 用的是 (token, expert) 对数
    num_experts=num_experts,
    capacity_factor=capacity_factor,
)
```

即 $C=\lceil \mathrm{CF}\cdot \frac{T\cdot k}{E}\rceil$。**这是一个容易踩的坑**：同样写 "CF = 1.25"，分母上是 token 数还是槽位数，在 top-2 下差一倍。Switch 因为 $k=1$，两种写法一致，它的公式被后人直接搬到 top-2 场景就会错。（详见第 5 节误解 2、第 8 节待确认 5。）

#### 2.5.2 超容量的 token 走残差

Switch §2.2：

> "If too many tokens are routed to an expert (referred to later as dropped tokens), computation is skipped and the token representation is passed directly to the next layer through the residual connection."

GShard §2.2 同样：

> "When both experts selected by a token already exceed their capacity, the token is considered as an overflowed token, where $\mathcal G_{s,E}$ degenerates into a zero vector. Such tokens have their representation $x_s$ passed on to the next layer via residual connections."

**（补）** 所以 drop 不是"丢掉这个 token"，而是"这一层对它做恒等映射"。这在**训练**里可以视为一种随机深度/正则（ST-MoE 脚注 8 就是这么猜的），但在**推理**里意味着同一个输入的输出取决于同批次的其他输入——见 2.5.5。

#### 2.5.3 丢谁：三种 drop policy

1. **位置序（左到右）**。GShard/Switch 的默认，因为它们的实现是顺序扫过 token 累加计数器。ST-MoE Appendix D 解释了为什么必须是**从左到右**而不是别的顺序：

   > "we drop tokens going left to right (e.g. tokens earlier in the sentence will be routed first over the end tokens). This is done to avoid the model cheating. If we dropped tokens in another ordering, the model gets information on what tokens are occurring later in the sequence based on if tokens are being dropped or not."

   这已经是"路由泄漏未来信息"这个主题的第一次出现。

2. **按路由分数（Batch Prioritized Routing, BPR）**。来自 Riquelme et al. 2021（Vision MoE），ST-MoE Appendix D 把它搬到语言模型：对每个 expert，在所有想去它那儿的 $N$ 个 token 里只留分数最高的 $M$ 个。效果（Table 18）：CF ≤ 1 时明显更好；CF = 1.25 时优势消失甚至不如 top-2。

   **但它只能用在 encoder 上**：
   > "If you use BPR on the decoder, it learns to cheat by using future token information to improve current token predictions."

3. **迭代重路由（No-Token-Left-Behind）**。Switch Appendix B：溢出的 token 改投第二高的 expert，可以迭代到几乎不丢。结论是**负面**的：

   > "We hypothesised that this could improve performance and further stabilize training, but we found no empirical benefits. We suspect that once the network learns associations between different tokens and experts, if this association is changed (e.g. sending a token to its second highest expert) then performance could be degraded."

Megatron 支持前两种（`moe_token_drop_policy ∈ {"probs", "position"}`，见 `apply_router_token_dropping`），并且可以 `pad_to_capacity`（把每个 expert 的槽位填满，得到静态形状）。

#### 2.5.4 drop 率与质量的关系

三组数字，条件各不相同，不要混着引：

**（a）Switch 预训练**：
> "Throughout our experiments we didn't notice any dependency on the number of experts for the number of tokens dropped (typically < 1%). Using the auxiliary load balancing loss (next section) with a high enough coefficient ensured good load balancing."（§2.2）

**（b）ST-MoE 微调（Table 5，SuperGLUE，encoder-decoder，ST-MoE-L 级别）**：

| Train CF | Eval CF | Aux Loss | % Tokens Dropped | SuperGLUE |
|---|---|---|---|---|
| 0.75 | 2.0 | Yes | 10.6% | 86.5 ± 0.21 |
| 1.25 | 2.0 | Yes | 0.3% | 86.7 |
| 2.0 | 3.0 | Yes | 0.0% | 85.8 |
| 4.0 | 5.0 | Yes | 0.0% | 86.4 |
| 0.75 | 2.0 | No | 15.6% | 85.7 |
| 1.25 | 2.0 | No | 2.9% | 85.8 |
| 2.0 | 3.0 | No | 0.4% | 85.9 |
| 4.0 | 5.0 | No | 0.0% | 86.4 |

论文结论：**微调阶段丢 10–15% 的 token 几乎不掉分**，而且开着 aux loss 比关掉好。

**（c）ST-MoE 预训练（Table 8）**：CF 从 1.0→1.25，top-1 提升 +0.011 neg log perp；top-2 从 1.25→2.0 提升 +0.009。作为标尺：稠密模型规模翻三倍（Dense-L→Dense-XL）是 +0.090。所以 CF 的收益约是它的 1/10。但代价是线性的：

> "Increasing the capacity factor linearly increases the einsums costs, memory for activations, all2all communication costs, and model-parallelism allreduce communication costs for expert layers."（§5.2）

实测步时（Table 9，TPU）：ST-MoE-L 从 CF 1.25 → 2.0 步时 2.397s → 2.447s（+7%）；ST-MoE-32B 4.244s → 4.819s（**+14%**）。规模越大，高 CF 越亏，所以 32B 用 1.25。

**（d）Expert Choice 对 token-choice 失衡程度的观察**：
> "we empirically observe that the over-capacity ratio can reach 20%–40% for some experts in token choice routing"（2202.09368 §3.1）

（条件不明，见第 8 节。）

#### 2.5.5 为什么推理时不能 drop

三条理由，前两条有直接出处，第三条是补：

1. **框架根本就没实现。** Megatron 的 `InferenceTopKRouter` docstring 一句话说尽：
   > "A stripped-down version of TopKRouter that skips z-loss, auxiliary load balancing losses, **token dropping**, and expert bias updates."

   vLLM 的整个 `vllm/model_executor/layers/fused_moe/router/` 目录里没有任何容量/丢弃逻辑：`grouped_topk` 算完 `topk_weights, topk_ids` 就直接返回，后续 `moe_align_block_size` 是把 token 按 expert 分块对齐给 GEMM，不做截断。

2. **decode 阶段 batch 太小，容量本身失去意义。** Expert Choice 论文的 Limitations 说的是同一件事的另一面：
   > "Another scenario where the expert choice method does not immediately apply is when the batch size becomes very small during serving or inference."（§6）

   **（补）** 具体地：decode 时一步只有 $B$ 个 token（$B$ 是并发数，常见几十到几百），$E$ 可能是 256 甚至 896。$C=\lceil \mathrm{CF}\cdot Bk/E\rceil$ 往往等于 1 或 2，任何 CF 都救不了；而且 $B$ 随时在变（连续批处理），容量成了一个随请求到达而抖动的量。

3. **（补）drop 破坏请求隔离。** 训练时批内耦合无所谓（梯度本来就是批内平均的），但服务里一个请求的输出取决于"同一 step 里恰好还有哪些别的请求"，这既不可复现，也是一条跨请求的信息通道。这一条和 Expert Choice 的因果泄漏是同一个病根（批内耦合），只是一个发生在序列内、一个发生在请求间。

**推论**：训练时开 capacity+drop，推理时不开，等于**训练/推理不一致**。ST-MoE 的做法是把 eval CF 调高（train 1.25 / eval 2.0），把不一致压到最小；DeepSeekMoE 干脆训练时也不 drop（16B 用 PP 让每层 expert 同卡，"we also do not drop any tokens during training"，§5.1.2）；loss-free 路线则是把均衡做到不需要容量。

---

### 2.6 Expert Choice：由 expert 选 token

#### 2.6.1 形式化定义

2202.09368 式 (1)–(4)。每个 expert 的桶大小

$$
k=\frac{n\times c}{e}
$$

$n$ = batch 里 token 总数，$c$ = capacity factor，$e$ = expert 数。$c$ 的语义变了：**它是"平均每个 token 用几个 expert"**（"The capacity factor $c$ denotes on average how many experts are utilized by a token"）。

$$
S=\mathrm{Softmax}(X\cdot W_g),\ S\in\mathbb R^{n\times e};\qquad
G,I=\mathrm{TopK}(S^{\top},k),\quad P=\mathrm{Onehot}(I)
$$

注意 $S^\top$：**top-k 沿 token 轴取**，$I\in\mathbb R^{e\times k}$ 里 $I[i,j]$ 是第 $i$ 个 expert 选中的第 $j$ 个 token。然后

$$
X_{in}=P\cdot X,\qquad
X_e[i]=\mathrm{GeLU}(X_{in}[i]\,W_1[i])\,W_2[i]^{\top},\qquad
X_{out}[l,d]=\sum_{i,j}P[i,j,l]\,G[i,j]\,X_e[i,j,d]
$$

#### 2.6.2 为什么天然完美均衡，以及代价

**均衡是构造出来的**：每个 expert 恰好取 $k$ 个 token，$k$ 是常数。论文原话："expert choice achieves perfect load balancing by design"。所以不需要辅助损失，也不需要容量检查。

**代价一：token 侧不均衡。** 一个 token 可能被 0 个、1 个、5 个 expert 选中。论文把这说成优点（"flexibly allocate its compute resource based on the complexity of the input"），并给了分布（Fig 3，100M/64E）：大多数 token 拿到 1–2 个 expert，23% 拿到 3–4 个，约 3% 拿到 4 个以上。**（补）** 图里 0 这一档非零——也就是说 **EC 也在丢 token**，只是丢法是隐式的、由"没有任何 expert 选它"决定，而不是由容量溢出决定。

论文用带约束的 EC（§3.3）验证了变长确实有用：把每个 token 的 expert 上限设为 2（EC-CAP2）平均掉 0.8 分，设为 3（EC-CAP3）追平不限制的版本（Table 4）。

$$
\max_{A}\ \langle S^\top,A\rangle+\lambda H(A)\quad
\text{s.t. }\forall i:\sum_{j'}A[i,j']=k;\ \forall j:\sum_{i'}A[i',j]\le b;\ 0\le A\le1
$$

用 Dykstra 交替投影解（$\lambda=0.001$，最多 100 次迭代）。**（补）** 这是一个熵正则的最优传输问题，和 Sinkhorn 路由（Megatron 的 `sinkhorn_load_balancing`）是同一族；区别在于 EC 只在 expert 侧加等式约束、token 侧加不等式约束，所以解是"每个 expert 满、每个 token 至多 $b$ 个"。

**代价二（致命）：破坏自回归的因果性。** 论文自己在 Limitations 里承认：

> "The expert choice method might not immediately apply to auto-regressive text generation as our current implementation takes in the past and future tokens to perform the top-k selection."（§6）

Loss-Free 论文把这条量化了（Appendix D.1 式 7）。设稀疏率 $R=K/N$（$K$ 为平均每 token 激活数，$N$ 为 expert 数），一层 EC 的路由分配最多能携带

$$
I=\log_2\binom{KT/N}{T}\Big/T \;\xrightarrow[\ T\to\infty\ ]{}\;
K\log_2\frac{1-R}{R}\quad\text{bits per token}
$$

代入 $R=2/16=0.125$：$2\log_2 7=5.61$ bits/层；9 层 MoE 合计 $\approx50.5$ bits/token。论文的结论是：

> "For a 9-layer MoE model with 16 experts and an average of 2 experts per token, this amounts to 50 bits, sufficient for each token to determine its successor's identity."（§5.2）

**（补）读法**：50 bits 远超词表的 $\log_2 32000\approx15$ bits，也就是说光靠"我被路由到哪几个 expert"这条边信道，前一个 token 就能把后一个 token 的身份编码进去。模型如果学会用这条通道，训练 loss 会掉但泛化是假的。

**实验证据（§5.2 + Appendix D.2，2B 模型 / 100B tokens）**：
- 把做 top-k 的 chunk 从 8192 token（4 句）缩到 512 token（1/4 句），出现约 **10% 的异常 loss 下降**（chunk 越小，泄漏越容易被利用）。
- 在 chunk 之前把 token 打乱，异常下降消失。

所以 Loss-Free 论文直接把 EC 排除在对比之外："We do not take the EC method into comparison due to its issue of future token leakage."

Table 1 的三维对比（2408.15664）值得整段照抄进文章：

| 方法 | 负载均衡 | 干扰梯度 | 未来 token 泄漏 |
|---|---|---|---|
| Loss-Controlled（强 aux loss） | 均衡 | 强 | 无 |
| Loss-Controlled（弱 aux loss） | 不均衡 | 弱 | 无 |
| Expert Choice | 均衡 | 无 | **有** |
| Loss-Free | 均衡 | 无 | 无 |

#### 2.6.3 EC 的效果数字（要带条件）

- 训练效率：EC-CF2 vs GShard top-2，收敛到同一 perplexity **步数不到一半**，且 GShard 每步还慢 20%（§4.2，8B/64E 在 512 TPU v4 上训练）。论文称 "more than 2× training efficiency"。
- 微调（11 个 GLUE/SuperGLUE 任务平均）：100M/64E 上 ST Top-1 80.6 / GS Top-2 83.5 / EC-CF2 85.0；100M/128E 上 88.9 / 90.3 / 92.6（Table 2）。8B/64E 上比 dense 8B 高 3.4 分（89.2 → 92.6，Table 3）。
- CF 消融（Fig 4a）：CF 从 2 降到 1 perplexity 变差但仍胜 top-1；降到 0.5 仍胜 top-1。
- 和 Hash Layer 比（Table 4）：hash 81.3 ± 0.1 vs EC-CF2 84.0 ± 0.2。论文的结论一句话很有用：**"This indicates that load balancing alone does not generate all the benefits."**

#### 2.6.4 2017 年就有的先例：Shazeer Appendix F

Shazeer 的 Appendix F（STRICTLY BALANCED GATING）已经是 EC 的雏形。式 (18)：

$$
M_{batchwise}(X,m)_{j,i}=\begin{cases}1 & X_{j,i}\text{ 在 expert }i\text{ 的 batch 内 top-}m\\0&\text{otherwise}\end{cases},\qquad m=\frac{k|X|}{n}
$$

**和 EC 的 $k=nc/e$ 是同一个式子。** 更值得注意的是，他们当时就意识到了训练/推理不一致，并给了一个解法：训练一个 per-expert 阈值向量 $T$，推理时用 $M_{threshold}(x,T)_i=\mathbf 1[x_i>T_i]$，再加一个损失（式 20）让两个 mask 一致：

$$
L_{batchwise}(X,T,m)=\sum_{j}\sum_{i}\big(M_{threshold}(x,T)_i-M_{batchwise}(X,m)_{j,i}\big)(X_{j,i}-T_i)
$$

**（补）** 这个"per-expert 阈值"和 Loss-Free 的 per-expert bias、K3 的 Quantile Balancing 的 $\beta$ 是**同一个量**：都是让 batch 级的均衡约束固化成一个可以在推理时单独使用的每-expert 标量。三者的区别只在怎么求它：Shazeer 用一个额外的损失去拟合，DeepSeek 用 SignSGD 追，K3 直接解对偶的坐标极小点。这条线索串起来会是文章里很有力的一段。

---

### 2.7 细粒度 expert 与 shared expert 隔离

#### 2.7.1 细粒度分割：定义与不变量

DeepSeekMoE §3.1：把每个 expert 的 FFN 中间维缩到 $1/m$，expert 数变成 $mN$，同时把激活数从 $K$ 提到 $mK$。式 (6)(7)：

$$
\mathbf h_t^l=\sum_{i=1}^{mN}\big(g_{i,t}\,\mathrm{FFN}_i(\mathbf u_t^l)\big)+\mathbf u_t^l,\qquad
g_{i,t}=\begin{cases}s_{i,t}, & s_{i,t}\in\mathrm{Topk}(\{s_{j,t}\}_{j=1}^{mN},\,mK)\\ 0,&\text{otherwise}\end{cases}
$$

**三个不变量**（论文明说 "the number of expert parameters and computational costs remain constant"，Fig 2 caption）：总参数量不变（$mN\times \frac{1}{m}=N$ 个标准 FFN）、激活参数量不变（$mK\times\frac1m=K$）、每 token FLOPs 不变。**变的只有组合数和路由开销。**

#### 2.7.2 组合数论证

论文的算例（§3.1）：

$$
N=16,\ K=2:\quad \binom{16}{2}=120
$$
$$
m=4\Rightarrow mN=64,\ mK=8:\quad \binom{64}{8}=4{,}426{,}165{,}368
$$

（我用 `math.comb` 复核过，两个数都对。）比值约 $3.69\times10^7$。

**（补）一般规律**：用 Stirling 近似，$\log_2\binom{mN}{mK}\approx mN\cdot H_2(K/N)$，其中 $H_2$ 是二元熵（比特）。也就是说**可用组合的对数随 $m$ 线性增长，组合数本身随 $m$ 指数增长**。数值核对（$N=16,K=2$，$H_2(1/8)=0.5436$）：$m=1$ 时近似给 8.7 bits、真值 $\log_2 120=6.9$；$m=4$ 时近似 34.8 bits、真值 $\log_2(4.43\times10^9)=32.0$。Stirling 在小 $n$ 上偏大，但"线性增长"这个结论稳。

**（补）这个论证的边界在哪。** 组合数只是"表达能力的上界"，不是"实际学到的多样性"。DeepSeekMoE 用两个实验补上了这一步：
- **冗余度**（Fig 4）：屏蔽路由概率最高的一定比例 expert 后看 Pile loss。DeepSeekMoE 比同 Pile loss 的 GShard×1.5 **更敏感**——说明每个 routed expert 更不可替代、冗余更低。
- **需要多少个才够**（Fig 5）：把激活的 routed expert 从 7 降到 3，只用 **4 个**就达到 GShard（top-2 全激活）的 Pile loss。
- 从头训一个"1 shared + 63 routed，只激活 3 个"的模型（Fig 6），总 expert 参数相同、激活参数减半，仍然胜过 GShard。

#### 2.7.3 granularity 的正式定义与 scaling law

2402.07871 §4 把它变成一个可扫的超参：

$$
G=\frac{d_{ff}}{d_{expert}},\qquad
E=\frac{N_{MoE}}{N_{ff}},\qquad
N_{expert}=G\cdot E \quad(\text{式 3})
$$

$G$ 就是 DeepSeekMoE 的 $m$，$E$ 是"扩张率"（MoE 层参数 / 稠密 FFN 参数，也等于总参数/激活参数）。$G=1$ 时 $E$ 就是 expert 数。

联合 scaling law（式 9）：

$$
L(N,D,G)=c+\left(\frac{g}{G^{\gamma}}+a\right)\frac{1}{N^{\alpha}}+\frac{b}{D^{\beta}}
$$

推导链条（§5.3，值得复述，因为它示范了怎么"猜"函数形式）：
1. 固定 $N,D$ 时经验上 $L\propto G^{-\gamma}$（式 4）。
2. 固定 $G$ 时服从 Chinchilla 形式（式 5）。
3. $N,D\to\infty$ 的下界 $c_G$ 是数据熵，不该依赖架构 ⟹ $c_G=c$ 常数。
4. Fig 3(c) 显示"训更多 token 的收益对每个 $G$ 几乎一样" ⟹ $D$ 与 $G$ 无交互，$b_G/D^{\beta_G}=b/D^{\beta}$。
5. 假设多项式形式 ⟹ $\alpha$ 与 $G$ 无关，唯一依赖 $G$ 的是 $a_G$。
6. 保留常数 $a$ 而不是让 $a_G=g/G^\gamma$，理由是"无穷粒度 + 少量激活参数不应该达到下界"——即稀疏模型不该超过同总参数量的稠密模型。

拟合值（Table 1，Huber loss $\delta=0.1$ + BFGS + weight decay 5e-4，RMSE 0.015）：

| Model | $a$ | $\alpha$ | $b$ | $\beta$ | $g$ | $\gamma$ | $c$ |
|---|---|---|---|---|---|---|---|
| MoE | 18.1 | 0.115 | 30.8 | 0.147 | 2.1 | 0.58 | 0.47 |
| Dense | 16.3 | 0.126 | 26.7 | 0.127 | — | — | 0.47 |

两个可以直接引用的读数（§5.5）：MoE 的 $\beta=0.147 >$ dense 的 $0.127$（**MoE 需要训更久但训久了 scale 更好**）；MoE 的 $\alpha=0.115 <$ dense 的 $0.126$（**按总参数量算 dense 更划算**，因为 dense 每个参数都在干活）。

#### 2.7.4 细粒度不是免费的：路由的 FLOPs 与最优 $G$

式 (10)：

$$
F=\big(12 d_{model}^2 c_f + d_{model}\,E\,G\,c_r\big)\cdot D\cdot n_{blocks}
$$

第二项就是路由：**路由的激活参数量正比于 $E\cdot G$，即正比于 expert 总数**。所以 $G$ 翻倍，路由代价翻倍。实测（Fig 5b，$N=64\times7\mathrm M$，$D=66\mathrm B$，NVIDIA A100，按 wall-clock）：**$G=8$ 最好，$G=16$ 时路由成本吃掉了粒度的收益**。

极端粒度会崩（§7）：

> "at exceedingly high granularity levels, such as $G=64$ in models characterized by $d_{model}=256$ and $E=64$, there is an observable decline in performance. This phenomenon is particularly evident in scenarios where the number of parameters in the routing mechanism exceeds active parameters in actual experts."

compute-optimal $G$ 随算力预算增长（Table 2）：

| $N$ | $D$ | $G$ | FLOPs | Loss |
|---|---|---|---|---|
| 64×100M | 4.37B | 8 | 2.95e18 | 3.133 |
| 64×1B | 28.94B | 16 | 1.93e20 | 2.491 |
| 64×3B | 72.90B | 16 | 1.41e21 | 2.245 |
| 64×7B | 137.60B | 32 | 6.46e21 | 2.076 |
| 64×70B | 941.07B | 32 | 4.16e23 | 1.694 |
| 64×300B | 2.96T | 64 | 5.69e24 | 1.503 |
| 64×1T | 7.94T | 64 | 4.97e25 | 1.367 |

DeepSeekMoE 16B 自己也踩了这条线（§5.1.2）：

> "An even finer expert segmentation granularity is not employed due to the potential reduction in computational efficiency associated with excessively small expert sizes. At a larger scale over 16B, a finer granularity can still be employed."

**（补）第三个代价，论文没展开但对系统很关键**：$G$ 变大后每个 expert 的 GEMM 变窄（$d_{expert}=d_{ff}/G$），单个矩阵乘可能跑不满 GPU；而且 top-$mK$ 里 $mK$ 变大，all-to-all 的通信量正比于 $k$（本专栏并行总览那篇已经推过 $4k\,bSd$ 字节/层）。这两条把细粒度的上限从"loss 曲线"挪到了"硬件"。

#### 2.7.5 shared expert 隔离

DeepSeekMoE §3.2 的动机是一句纯算法的话：

> "With a conventional routing strategy, tokens assigned to different experts may necessitate some common knowledge or information. As a result, multiple experts may converge in acquiring shared knowledge in their respective parameters, thereby resulting in redundancy in expert parameters."

式 (9)(10)：$K_s$ 个 shared expert 恒激活，routed 侧从剩下的 $mN-K_s$ 里选 $mK-K_s$ 个，**总激活数不变**。

**血统**：论文自己标注了（§3.2 末）：

> "It is worth noting that the prototype of shared expert isolation can be credited to Rajbhandari et al. (2022). The key distinction lies in the fact that they derive this strategy from an engineering perspective, while we approach it from an algorithmic standpoint."

（Rajbhandari 2022 = DeepSpeed-MoE 的 Residual-MoE / PR-MoE。写文章时这句"工程动机 vs 算法动机"的区分值得点出来。）

**证据（§4.5，DeepSeekMoE 2B，1 shared + 7/63 routed）**：
- **不可替代性**：把 shared expert 关掉、多激活一个 routed expert（算力持平），Pile loss 从 **1.808 → 2.414**。这是全文最有力的一个数字。
- **比例不敏感**：64 个 expert 里隔离 1 / 2 / 4 个作为 shared，Pile loss 1.808 / 1.806 / 1.811。最后按 shared : 激活 routed = 1 : 3 的比例放大。
- **消融曲线**（Fig 3，四个配置，同总参数同激活参数）：GShard(0 shared + 2/16) → +shared(1 + 1/15) → +细粒度(1 + 3/31) → +更细(1 + 7/63)，性能单调改善。

**实现上的两个变体**：
- DeepSeek 官方代码把 $K_s$ 个 shared expert **融成一个宽 MLP**：`self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)`（`model.py::MoE.__init__`）。数学上等价（几个并联的 SwiGLU 拼成一个宽的），工程上省一次 kernel launch。
- Megatron 的 `SharedExpertMLP` 可选一个 **sigmoid 门**（Qwen2-MoE 的做法）：`gate_score = sigmoid(linear(hidden_states, gate_weight)); output = output * gate_score`。DeepSeek 没有这个门。

---

### 2.8 loss-free 均衡：per-expert bias

#### 2.8.1 机制

2408.15664 式 (3)：

$$
g_{i,t}=\begin{cases}
s_{i,t}, & s_{i,t}+b_i\in\mathrm{Topk}(\{s_{j,t}+b_j\}_{j=1}^{N},K)\\
0,&\text{otherwise}
\end{cases}
$$

论文紧跟着强调（这是全文最关键的一句）：

> "Note that the expert bias term $b_i$ is only used to adjust the routing strategy by influencing the top-K selection. **It is not added to the $g_{i,t}$ that weights the output of the MoE layer** when computing the final output."

Algorithm 1（更新规则）：

```
Input: MoE model θ, training batch iterator B, bias update rate u.
1. Initialize b_i = 0 for each expert;
for a batch {(x_k, y_k)}_k in B do
    2. Train MoE model θ on the batch, gating scores per Eq. (3);
    3. Count the number of assigned tokens c_i for each expert, and the average number c̄_i;
    4. Calculate the load violation error  e_i = c̄_i − c_i;
    5. Update b_i by  b_i = b_i + u * sign(e_i);
end
```

（PDF 的文字层丢了 overline，我用 pymupdf 抽取了 drawings 层，确认横线画在 **$e_i=\bar c_i-c_i$ 的第一个 $c$ 上**，即"平均减实际"。这和 Megatron 的 `offset = average_tokens - tokens_per_expert; bias += sign(offset) * u` 完全一致。）

论文还特意说明为什么用**上一个 batch** 的负载而不是当前的：

> "we update the biases based on the historical balance condition, since utilizing the load information of the current sequence will break the causal constraint of language modeling, leading to leakage of the information of future tokens."

#### 2.8.2 为什么不干扰梯度（补：论文只给结论，没给论证）

三步：

1. $b$ **不是模型参数**，它由一条 `torch.no_grad()` 的控制规则更新，不出现在任何损失里，所以没有 $\partial \mathcal L/\partial b$ 这回事。
2. $b$ **不出现在 $g_{i,t}$ 的取值里**（式 3 右边是 $s_{i,t}$ 不是 $s_{i,t}+b_i$），所以前向输出对 $\theta$ 的表达式和不加 bias 时**形式完全相同**。
3. $b$ 唯一的作用是改变**集合** $\mathcal T_t$。而 $\operatorname{argtop}_k$ 本来就分段常数、几乎处处零梯度——不管有没有 bias，这条边都不传梯度。

所以：**bias 改变的是"哪些边存在"，不改变"每条边上传什么"**。对比之下，辅助损失往 router logits 上注入了一项 $\frac{\alpha N}{T}p_{j,t}(f_j-\langle f\rangle_{p,t})$（2.3.3 的推导），这一项和语言建模目标无关，就是论文说的 "interference gradients"。

**（补）这也给出了 bias 的正确心智模型：它是一个控制器的状态，不是模型的一部分。** 跟 BatchNorm 的 running stats、Adam 的 $m,v$ 同一类。推理时冻结（Megatron `_apply_expert_bias` 只在 `torch.is_grad_enabled()` 时累计计数；`InferenceTopKRouter` 明确跳过 bias 更新但**照常使用** bias 参与 top-k）。

**（补）与 K3 的 Quantile Balancing 的关系**：QB 论文把平衡路由写成一个最大分数的平衡指派 LP，对 expert 侧约束的对偶乘子 $\beta$ 求解，$b=-\beta$；而 DeepSeek 的 sign 更新恰好是对同一个对偶目标做 SignSGD（次梯度 = 目标负载 − 实际负载）。**所以 sign 更新和 QB 找的是同一个量，区别只是"追"还是"解"。** 这一段在 `kimi-k3-05-stable-latentmoe.mdx` 已经写透了，本文只需一句话链接过去（见第 6 节）。

#### 2.8.3 实验数字

**主结果（Table 2，DeepSeekMoE 架构 + sigmoid gate；1B 训 100B tokens、3B 训 200B tokens）：**

| Model Size | 方法 | Validation PPL | MaxVio_global |
|---|---|---|---|
| 1B | Loss-Controlled ($\alpha=10^{-3}$) | 9.56 | 0.72 |
| 1B | Loss-Free | **9.50** | **0.04** |
| 3B | Loss-Controlled | 7.97 | 0.52 |
| 3B | Loss-Free | **7.92** | **0.04** |

**更新率 $u$（Fig 4，1B）**：$u=10^{-4}$ PPL 9.51（收敛慢，早期不均衡）；$u=10^{-3}$ PPL 9.50（选它）；$u=10^{-2}$ PPL 9.51（后期震荡）。

**更新规则变体（Table 3）**：

| 规则 | PPL | MaxVio_global |
|---|---|---|
| $b_i \mathrel{+}= u\cdot\mathrm{sign}(e_i)$, $u=10^{-3}$ | **9.50** | 0.044 |
| $b_i \mathrel{+}= u\cdot e_i$, $u=10^{-2}$ | 9.53 | **0.028** |
| $b_i \mathrel{+}= u\cdot e_i$, $u=10^{-3}$ | 9.51 | 0.036 |
| $b_i \mathrel{+}= u\cdot e_i$, $u=10^{-4}$ | 9.51 | 0.040 |

**（补）读法**：正比更新把均衡做得更好，但 PPL 反而略差——说明**均衡不是越极致越好**，这和 DeepSeekMoE §3.3 那句"excessive constraints on load balance will compromise model performance"是同一个观察。

**乘性 bias（Table 4）**：加性 9.50 / MaxVio 0.044；乘性最好 9.52 / 0.036。结论保留加性。

**softmax gate（Table 6）**：必须换成 $b+u\cdot e$ 变体（$u=10^{-3}$），基线 $\alpha=0.0003$。Loss-Controlled 9.604 / 0.937，Loss-Free 9.599 / **0.027**。

**与 EP 的相容性（§5.1，Fig 5）**：定义 computation batch = `micro_batch_size × ep_data_parallel_size`。Loss-Free 的 MaxVio_computation-batch 随 computation batch 增大**持续改善**，而 aux-loss 方法在大 batch 上**卡在一个常数水平**。所以 EP 规模越大，loss-free 的优势越明显。

**（补）为什么会这样**：aux loss 是对**每个 micro-batch 的 $P$** 施压的，它把软分布推向均匀，但硬分派的方差不随 batch 变大而消失（router 本身仍然有偏好）；loss-free 直接把每个 expert 的**长期**接收速率钉在均值上，batch 越大，采样噪声越小，观测到的失衡就越接近它控制的那个量。

#### 2.8.4 aux loss 的困境（这是 loss-free 的立论）

§2.2 "The Dilemma Between Load Balance and Model Performance"，配 Fig 2（1B，$\alpha\in\{0,10^{-4},10^{-3},10^{-2}\}$）：

> "The absence of an auxiliary loss or a small auxiliary loss coefficient $\alpha$ can lead to poor balance, while a large $\alpha$ can impair training, resulting in suboptimal performance."

这条曲线（横轴 MaxVio、纵轴 PPL）是这篇文章最该复现的一张图（见第 7 节）。

---

### 2.9 均衡度怎么量：三个指标

| 指标 | 定义 | 出处 | 备注 |
|---|---|---|---|
| $\mathrm{CV}(\mathrm{Load})^2$ | $(\sigma/\mu)^2$ | Shazeer 式 11 | 尺度无关；对整体离散度敏感，对单个热点不敏感 |
| $\max(\mathrm{Load})/\mathrm{mean}(\mathrm{Load})$ | 最大负载 / 平均负载 | Shazeer Table 6 第 4 列 | 论文说 "This last value is significant for load balancing purposes on distributed hardware" |
| $\mathrm{MaxVio}$ | $\dfrac{\max_i \mathrm{Load}_i-\overline{\mathrm{Load}_i}}{\overline{\mathrm{Load}_i}}$ | 2408.15664 式 4 | 分 global / batch / computation-batch 三个统计范围 |

**（补）三者的关系**：$\mathrm{MaxVio}=\max(\mathrm{Load})/\mathrm{mean}(\mathrm{Load})-1$，所以 Shazeer 的第 4 列和 MaxVio 是同一个量差个 1。Shazeer Table 6 里最好的一行 max/mean = 1.07，即 MaxVio = 0.07，和 loss-free 的 0.04 是同一个量级（但 Shazeer 是 256 experts / top-4 的 LSTM 语言模型，loss-free 是 64 routed / top-6 的 Transformer，不能直接比）。

**为什么系统上要看 max 而不是 CV**：EP 下一层的时间由**最慢的那张卡**决定（本专栏并行总览那篇的原话："收到最多的那张卡决定这一层的时间"），所以 max/mean 才是那个直接换算成 wall-clock 的量。CV 是训练动力学的指标，MaxVio 是效率的指标。

Shazeer Table 6（MoE-256 模型，1B Word Benchmark，训 10 epoch）：

| $w_{importance}$ | $w_{load}$ | Test PPL | CV(Importance) | CV(Load) | max/mean(Load) |
|---|---|---|---|---|---|
| 0.0 | 0.0 | 39.8 | 3.04 | 3.01 | **17.80** |
| 0.2 | 0.0 | 35.6 | 0.06 | 0.17 | 1.47 |
| 0.0 | 0.2 | 35.7 | 0.22 | 0.04 | 1.15 |
| 0.1 | 0.1 | 35.6 | 0.06 | 0.05 | 1.14 |
| 0.01 | 0.01 | 35.7 | 0.48 | 0.11 | 1.37 |
| 1.0 | 1.0 | 35.7 | 0.03 | 0.02 | **1.07** |

论文结论："All the combinations containing at least one the two losses led to very similar model quality, where having no loss was much worse. Models with higher values of $w_{load}$ had lower loads on the most overloaded expert."

**（补）这张表读出两件事**：(1) 不加任何均衡损失 PPL 39.8 vs 加了 35.6，差距巨大，而且最热的 expert 收到 17.8 倍平均负载——塌缩是真的会发生；(2) 一旦加上，$w$ 在 0.01 到 1.0 之间 PPL 几乎没差（35.6–35.7），**均衡损失是一个"开/关"开关，不是一个需要精调的旋钮**——至少在这个规模上。这和 loss-free 论文 Fig 2 里"$\alpha$ 大了明显掉分"的观察不一致，差别可能来自规模（Shazeer 是 LSTM + 256 expert，loss-free 是 1B/3B Transformer）。这个不一致值得在文章里点出来。

---

### 2.10 顺带：分组受限路由（group-limited / device-limited / node-limited）

这是 DeepSeek 系列引入、现在两个框架都实现了的通用机制，属于"通用部分"该讲的。

Megatron `moe_utils.py::group_limited_topk` 的三步（docstring 原文）：

> "1. Experts are divided into 'moe_router_num_groups' equal-sized groups
> 2. For each token, 'moe_router_group_topk' groups are selected based on routing scores (specifically, the sum of top-2 expert scores within each group)
> 3. From these selected groups, 'moe_router_topk' individual experts are chosen"

两种用法：`num_groups = EP size` 是 device-limited routing（DeepSeek-V2）；`num_groups = 节点数` 是 node-limited routing（DeepSeek-V3）。动机纯粹是压 all-to-all：**限制每个 token 最多落在几台机器上**。

实现上有一个**代码与代码之间的不一致**值得记下：
- Megatron：组分数 = 组内 **top-$(topk/group\_topk)$** 分数之和（`scores.view(...).topk(topk // group_topk, dim=-1)[0].sum(dim=-1)`）。
- DeepSeek 官方代码：有 bias 时组分数 = 组内 **top-2** 之和；无 bias 时 = 组内 **最大值**（`group_scores = scores.amax(dim=-1)`）。

（DeepSeek-V2 的论文用的是 max，V3 换成 top-2 之和；Megatron 的 `topk//group_topk` 是一个更一般的写法，在 V3 配置 $k=8$、$group\_topk=4$ 下正好等于 2，与 DeepSeek 一致。）

---

## 3. 代码落点

### 3.1 Megatron-LM `moe_utils.py::topk_routing_with_score_function`
仓库 `NVIDIA/Megatron-LM`，本地 HEAD `b1fe7599e18a213292600177ad7ff290a1127160`，路径 `megatron/core/transformer/moe/moe_utils.py`（函数从 L766 开始）。**这是 2.2 节三种 gating 形式的权威落点**：

```python
    if score_function == "softmax":
        if use_pre_softmax:
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            probs, top_indices = compute_topk(scores, topk, num_groups, group_topk)
        else:
            scores, top_indices = compute_topk(logits, topk, num_groups, group_topk)
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    elif score_function in ("sigmoid", "sqrtsoftplus"):
        if score_function == "sigmoid":
            scores = torch.sigmoid(logits.float())
        else:
            scores = torch.nn.functional.softplus(logits.float()).sqrt()
        if expert_bias is not None:
            scores_for_routing = scores + expert_bias.float()          # 偏置只进选择
            _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
            scores = torch.gather(scores, dim=1, index=top_indices)    # 权重用原始分
        else:
            scores, top_indices = compute_topk(scores, topk, num_groups, group_topk)
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
    if scaling_factor:
        probs = probs * scaling_factor
```

三点：(a) `use_pre_softmax` 分支就是 2.2.2 里两条梯度路径的分界；(b) sigmoid 分支里 `scores_for_routing` 与 `scores` 分家，这就是 loss-free 的"偏置只管分发"；(c) `topk > 1` 才归一化，`topk == 1` 时 sigmoid 门是裸的 $\sigma(z)$。注释还写明"Logits are converted to fp32 for score functions"。

### 3.2 Megatron-LM `moe_utils.py::switch_load_balancing_loss_func`
同文件 L63。docstring 里写死了公式 `loss = E * Σ (f_i * P_i)`，实现是：

```python
    aggregated_probs_per_expert = probs.sum(dim=0)                       # Σ_t p_{t,i}
    aux_loss = torch.sum(aggregated_probs_per_expert * tokens_per_expert) * (
        num_experts * moe_aux_loss_coeff / (topk * total_num_tokens * total_num_tokens)
    )
```

核对：$\sum_i (\sum_t p_{t,i})\cdot c_i \cdot \frac{E\alpha}{k T^2} = \alpha E\sum_i \underbrace{\frac{c_i}{kT}}_{f_i}\underbrace{\frac{\sum_t p_{t,i}}{T}}_{P_i}$，与 Switch 式 (4) 一致，且 $f_i$ 统计**全部 top-k**（除以 `topk`），和 GShard/ST-MoE 只统计 argmax 不同。

配套的 `compute_routing_scores_for_aux_loss`（L960）里 sigmoid/sqrtsoftplus 分数**先归一化再进损失**（`scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)`），这一步保住了 2.3.3 推导里"完美均衡 ⟹ 梯度为零"的性质。

### 3.3 Megatron-LM 容量与丢弃 `moe_utils.py::get_capacity` / `apply_router_token_dropping`
L248 / L1019。

```python
    expert_capacity = get_capacity(
        num_tokens=num_tokens * router_topk,     # ← 槽位数，不是 token 数
        num_experts=num_experts,
        capacity_factor=capacity_factor,
    )
    if expert_capacity > num_tokens:
        capacity_mask = torch.ones_like(routing_probs).bool()
    else:
        if drop_policy == "probs":                                  # BPR 式：按分数留
            _, capacity_indices = torch.topk(routing_probs, k=expert_capacity, dim=0, sorted=False)
        elif drop_policy == "position":                             # 位置序：按 token 下标留
            _, capacity_indices = torch.topk(routing_map.int(), k=expert_capacity, dim=0, sorted=False)
        capacity_mask = torch.zeros_like(routing_probs).scatter(0, capacity_indices, 1).bool()
    if pad_to_capacity:
        final_map = capacity_mask                                   # 补齐到定长
    else:
        final_map = torch.logical_and(routing_map, capacity_mask)
    final_probs = routing_probs * final_map
```

`dim=0` 是 token 维——两种 policy 都是**沿 token 轴取 top-C**，也就是 Expert Choice 的那个方向；只不过这里是在 token-choice 的结果上做二次截断，而 EC 是一开始就沿这个方向选。`drop_policy="probs"` 在数学上就是 ST-MoE 的 Batch Prioritized Routing。

### 3.4 Megatron-LM 偏置更新 `moe_utils.py::get_updated_expert_bias` + `finalize_model_grads.py::_update_router_expert_bias`
`moe_utils.py` L1199：

```python
    with torch.no_grad():
        torch.distributed.all_reduce(tokens_per_expert, group=tp_dp_cp_group)   # 全局 batch 计数
        average_tokens = tokens_per_expert.sum(dim=-1, keepdim=True) / tokens_per_expert.shape[-1]
        offset = average_tokens - tokens_per_expert          # e_i = c̄ − c_i
        updated_expert_bias = expert_bias + torch.sign(offset) * expert_bias_update_rate
        return updated_expert_bias
```

调用时机在 `finalize_model_grads.py::_update_router_expert_bias`，即**一个全局 batch 结束、梯度归约的同一个位置**；计数由 `router.py::_apply_expert_bias` 在每次前向累加到 `local_tokens_per_expert` 这个 persistent buffer 上，`reset_model_temporary_tensors` 在每步末清零。默认 `moe_router_bias_update_rate: float = 1e-3`，注释写着 "The default value 1e-3 is same as that used in DeepSeekV3."

三个细节：`torch.is_grad_enabled()` 守卫（避免 eval 和重算重复计数）、`_maintain_float32_expert_bias`（bias 强制 fp32，"to avoid routing errors when updating the expert_bias"）、`frozen_expert_bias` 开关。

### 3.5 DeepSeek 官方推理代码 `Gate.forward`
`<S>/papers/dsv3code/model.py` L566：

```python
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = linear(x, self.weight)
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            scores = scores.sigmoid()
        original_scores = scores                       # ← 权重用这个
        if self.bias is not None:
            scores = scores + self.bias                # ← 选择用这个
        if self.n_groups > 1:
            scores = scores.view(x.size(0), self.n_groups, -1)
            if self.bias is None:
                group_scores = scores.amax(dim=-1)                     # V2：组内最大
            else:
                group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)   # V3：组内 top-2 之和
            indices = group_scores.topk(self.topk_groups, dim=-1)[1]
            mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
            scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func == "sigmoid":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights.type_as(x), indices
```

一个只有读代码才知道的事实：`self.bias = nn.Parameter(...) if self.dim == 7168 else None`（L564）——**偏置只在 671B 那个配置（$d_{model}=7168$）里存在**，小配置退回纯 top-k。另外 `weights /= sum` 只在 sigmoid 分支执行，softmax 分支不归一化（因为 softmax 分数本身就是概率，作者选择保留"和 < 1"的 pre-softmax 语义）。

### 3.6 DeepSeek `MoE.forward`：shared expert 是一个融合的宽 MLP
同文件 L636：

```python
        self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)
        ...
    def forward(self, x):
        shape = x.size(); x = x.view(-1, self.dim)
        weights, indices = self.gate(x)
        y = torch.zeros_like(x)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0: continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx]) * weights[idx, top, None]
        z = self.shared_experts(x)
        if world_size > 1:
            dist.all_reduce(y)
        return (y + z).view(shape)
```

两点：(a) $K_s$ 个 shared expert 融成一个中间维 $K_s\times d_{expert}$ 的 MLP，数学等价、少一次 launch；(b) `z = self.shared_experts(x)` 和 `dist.all_reduce(y)` 之间没有依赖，**shared expert 的计算天然可以和 routed 侧的通信重叠**——这是 shared expert 除了算法动机之外的系统红利（这份参考实现没有真的重叠，但结构摆在那儿）。

### 3.7 Megatron-LM `router.py::InferenceTopKRouter`（推理侧砍掉了什么）
L890 的 docstring 一句话就是第 4/5 节要引的证据：

> "A stripped-down version of TopKRouter that skips z-loss, auxiliary load balancing losses, token dropping, and expert bias updates."

注意 **skips 的是 bias 的 update，不是 bias 本身**：`_forward` 里照常传 `expert_bias=self.expert_bias` 给 `topk_routing_with_score_function`。

### 3.8 vLLM `grouped_topk`（推理侧只剩三件事）
`<S>/vllm/vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py` L84：

```python
    if e_score_correction_bias is not None:
        original_scores = scores
        scores = scores + e_score_correction_bias.unsqueeze(0)
        group_scores = scores.view(num_token, num_expert_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
    else:
        group_scores = scores.view(num_token, num_expert_group, -1).max(dim=-1).values
    ...
    if e_score_correction_bias is not None:
        topk_ids = torch.topk(tmp_scores, k=topk, dim=-1, sorted=use_sorted)[1]
        topk_weights = original_scores.gather(1, topk_ids)   # 权重用未加偏置的分数
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor
```

和 DeepSeek 的训练/参考实现逐行对得上。**整个目录里没有 capacity、没有 drop、没有 aux loss**——推理侧 router 只剩"打分、选、归一化、缩放"。

### 3.9 Megatron-LM `moe_utils.py::sinkhorn`（历史路径，读一眼即可）
L185。对 $\exp(\text{logits})$ 做行列交替归一化直到收敛（`tol=1e-4`），然后在归一化后的矩阵上取 top-k，但**门控值用未归一化的 sigmoid/softmax**（`sinkhorn_load_balancing` 里 `logits = _sinkhorn_activation(logits)` 与 `indices` 分开）。断言 `moe_aux_loss_coeff == 0`——sinkhorn 路由不和辅助损失共用。这是 Megatron 早期（GPT-MoE）的路径，现在基本被 aux_loss / bias 取代，但它是"把路由当最优传输问题"这条线的代表（和 Expert Choice §3.3 的熵正则 LP、K3 的 QB 对偶同族）。

---

## 4. 关键数字（数字 / 条件 / 出处）

| 数字 | 条件 | 出处 |
|---|---|---|
| 不加均衡损失时 max(Load)/mean(Load) = **17.80**，加了之后 1.07–1.47 | MoE-256（256 experts，noisy top-4），1B Word Benchmark，LSTM，训 10 epoch | 1701.06538 Table 6 |
| 不加均衡损失 PPL 39.8 vs 加了 35.6–35.7 | 同上 | 1701.06538 Table 6 |
| $\alpha=10^{-2}$，扫过 $10^{-1}\sim10^{-5}$ | Switch，C4，T5-Base FLOP-matched，128 experts | 2101.03961 §2.2 |
| token drop 率 **< 1%**，与 expert 数无关 | Switch 预训练，aux loss 系数足够大 | 2101.03961 §2.2 |
| Switch-Base(CF 1.0) 达到 −1.50 用 **62.8h**，T5-Base 100k 步没达到；MoE-Base(CF 2.0) 68.7h | 32 TPUv3 核，128 experts，每隔一层一个 MoE | 2101.03961 Table 1 |
| bfloat16 训练直接发散（−3.780），float32 −1.718，选择性精度 −1.716 且速度与 bf16 同（1390 ex/s vs 1160） | Switch-Base，32 experts，训练早期固定步数 | 2101.03961 Table 2 |
| Switch-Base 64 experts 达到 T5-Base 同质量只用 **1/7** 的时间 | 32 TPUv3 核，等 FLOPs/example | 2101.03961 Fig 5 |
| 探索策略：input jitter −1.468 > argmax −1.471 > input dropout −1.480 > sample softmax −1.570 | Switch，neg log perp | 2101.03961 Table 11 |
| router z-loss：baseline 稳定 4/6 且 −1.755；update clipping 3/3 但 **−4.206**；z-loss 3/3 且 −1.741 | ST-MoE，FLOP-matched T5-XL，32 experts，每 4 层一个 MoE，mC4，train CF 1.25 / eval CF 2.0 | 2202.08906 Table 4 |
| $c_z=0.001$（扫 $0,10^{-4},10^{-3},10^{-2},10^{-1}$） | 同上 | 2202.08906 §3.1 + Fig 7 |
| bf16 舍入误差约为 fp32 的 **65536×**（23−7=16 位尾数差） | — | 2202.08906 §3.4 |
| 10 个 128 的 logit + 1 个 128.5：bf16 下 0.5 的舍入让 softmax 输出从 0.142 变成 0.091（**36%**） | — | 2202.08906 §3.4 脚注 7 |
| 微调时丢 **10.6%** token（train CF 0.75）SuperGLUE 86.5，丢 0.3%（CF 1.25）86.7，丢 0% 85.8–86.4 | ST-MoE 稀疏模型，eval CF 2.0，开 aux loss | 2202.08906 Table 5 |
| 关掉 aux loss 后同 CF 的 drop 率升到 15.6% / 2.9% / 0.4%，SuperGLUE 85.7 / 85.8 / 85.9 | 同上 | 2202.08906 Table 5 |
| train CF 1.0→1.25 top-1 提升 +0.011；top-2 CF 1.25→2.0 提升 +0.009；稠密模型规模 ×3 提升 +0.090 | 100k 步、1M token/batch、32 experts、FLOP-matched T5-Large | 2202.08906 Table 8 |
| top-2 比 top-1 在 CF 1.25 上只多 **+0.004**（约稠密 ×3 的 1/20） | 同上；**并且论文明说这修正了 Switch 的 top-1 建议** | 2202.08906 §5.2 |
| train CF 1.25→2.0：ST-MoE-L 步时 +7%（2.397→2.447s），ST-MoE-32B **+14%**（4.244→4.819s） | TPU + Mesh TensorFlow | 2202.08906 Table 9 |
| BPR top-1 在 CF 0.5 上 −1.433（普通 top-1 无此配置），CF 0.75 上 −1.409 vs top-1 −1.428 / top-2 −1.424；CF 1.25 上 −1.376 已不如 top-2 −1.375 | ST-MoE，**只能用于 encoder** | 2202.08906 Table 18 |
| token-choice 的 over-capacity ratio 可达 **20%–40%**（部分 expert） | Expert Choice 论文的观察，未给具体模型/层/阶段 | 2202.09368 §3.1 |
| EC-CF2 达到 GShard top-2 同 perplexity 的步数 **不到一半**，且 GShard 每步慢 20% | 8B/64E，512 TPU v4，SentencePiece 256K 词表，dropout 0 | 2202.09368 §4.2 |
| 11 个 GLUE/SuperGLUE 平均：100M/64E → ST Top-1 80.6 / GS Top-2 83.5 / EC-CF2 85.0；100M/128E → 88.9 / 90.3 / 92.6 | 微调 | 2202.09368 Table 2 |
| EC 8B/64E 比 dense 8B 平均高 **3.4** 分（89.2→92.6） | 同上 | 2202.09368 Table 3 |
| 限制每 token 最多 2 个 expert（EC-CAP2）掉 **0.8** 分（83.2 vs 84.0）；最多 3 个持平 | 同上 | 2202.09368 Table 4 |
| EC 里 23% 的 token 拿到 3–4 个 expert，约 3% 拿到 >4 个 | 100M/64E | 2202.09368 Fig 3 |
| Hash Layer 81.3 ± 0.1 vs EC-CF2 84.0 ± 0.2 | 同上；结论"load balancing alone does not generate all the benefits" | 2202.09368 Table 4 |
| $\binom{16}{2}=120 \to \binom{64}{8}=4{,}426{,}165{,}368$（$m=4$），比值 **3.69e7** | $N=16$、top-2、每 expert 切 4 份 | 2401.06066 §3.1（我用 math.comb 复核） |
| 关掉 shared expert、多激活一个 routed expert：Pile loss **1.808 → 2.414**（算力持平） | DeepSeekMoE 2B，1 shared + 7/63 routed，100B tokens | 2401.06066 §4.5 |
| 隔离 1 / 2 / 4 个 shared expert：Pile loss 1.808 / 1.806 / 1.811 | 64 expert 总数固定 | 2401.06066 §4.4 |
| 只激活 **4** 个 routed expert 就追平 GShard top-2 全激活的 Pile loss | DeepSeekMoE 2B | 2401.06066 Fig 5 |
| DeepSeekMoE(1+63, 激活 1+7) Pile 1.808 vs GShard×1.5(0+16, 激活 0+2) 1.808 vs Dense×16 1.806；FLOPs/2K tokens = **4.3T / 5.8T / 24.6T** | 9 层、hidden 1280、10 头，100B tokens | 2401.06066 Table 2 |
| $\alpha_1$（expert-level）：2B 用 0.01，16B 用 **0.001**，145B 用 0.003；$\alpha_2$（device-level）145B 用 **0.05** | 16B 用 PP 让每层 expert 同卡，因此 **不 drop token、不用 device-level loss** | 2401.06066 §4.1.3 / §5.1.2 / §6 |
| DeepSeekMoE 16B：28 层、hidden 2048、2 shared + 64 routed（各 0.25× 标准 FFN）、top-6、16.4B 总参 / **2.8B 激活**、2T tokens；第一层不换 MoE（"load balance status converges especially slower for the first layer"） | — | 2401.06066 §5.1.2 |
| Loss-Free vs Loss-Controlled：1B PPL 9.50/9.56、MaxVio_global **0.04/0.72**；3B PPL 7.92/7.97、MaxVio **0.04/0.52** | DeepSeekMoE 架构 + sigmoid gate，1B 训 100B / 3B 训 200B tokens，基线 $\alpha=0.001$ | 2408.15664 Table 2 |
| 更新率 $u$：1e-4 → PPL 9.51（收敛慢）、1e-3 → 9.50、1e-2 → 9.51（后期震荡） | 1B | 2408.15664 Fig 4 |
| $b+u\cdot e$ 变体：MaxVio 更好（0.028@u=1e-2）但 PPL 更差（9.53） | 1B | 2408.15664 Table 3 |
| 乘性 bias：PPL 9.52 vs 加性 9.50，MaxVio 相当 | 1B | 2408.15664 Table 4 |
| softmax gate 下：Loss-Controlled 9.604/0.937，Loss-Free 9.599/**0.027**（必须用 $b+u\cdot e$，$\alpha$ 基线 0.0003） | 1B | 2408.15664 Table 6 |
| EC 的信息泄漏 $\ge K\log_2\frac{1-R}{R}$ bits/token；$R=2/16$、9 层 ⟹ **>50 bits/token** | 理论上界 | 2408.15664 §5.2 + 式 (7) |
| EC chunk 从 8192 缩到 512 出现约 **10%** 的异常 loss 下降；打乱 token 后消失 | 2B 模型，100B tokens | 2408.15664 §5.2 / D.2 |
| loss-free 实验架构：1B → 9 个 MoE 层、granularity **16/3**、2 shared + 64 routed、激活 6；3B → 11 层、granularity **4**、2 shared + 64 routed、激活 6 | — | 2408.15664 Table 5（用 pymupdf 读分数线确认） |
| MoE scaling law 拟合：MoE $a{=}18.1,\alpha{=}0.115,b{=}30.8,\beta{=}0.147,g{=}2.1,\gamma{=}0.58,c{=}0.47$；Dense $16.3,0.126,26.7,0.127,-,-,0.47$；RMSE **0.015** | 最多 $64\times49$M 参数、16/33/66B tokens、$G\in\{1,2,4,8,16\}$ | 2402.07871 Table 1 |
| wall-clock 上 $G=8$ 最优，**$G=16$ 时路由成本吃掉粒度收益** | $N=64\times7$M，$D=66$B，NVIDIA A100 | 2402.07871 Fig 5(b) |
| compute-optimal $G$：64×100M→8；64×1B/3B→16；64×7B/70B→32；64×300B/1T→**64** | 按式 (9)+(10) 求解 | 2402.07871 Table 2 |
| GShard 600B：**2048 TPU v3 核 × 4 天 = 22 核年**；37.5B→600B（16×）成本 6→22 核年（3.6×）；对照 2.3B 稠密模型 GPipe 6 周 = 235.5 核年 | 100 语言的多语言翻译（M4） | 2006.16668 §1 |
| Switch-C：1.6T 参数、2048 experts、纯 expert 并行、无观察到不稳定 | C4 | 2101.03961 §5–6 |

---

## 5. 常见误解与澄清

1. **"aux loss 里的 $f_i$ 统计的是全部 top-k 分派"** —— 分两派。GShard（Algorithm 1 的 $c_e$ 只在第一个循环里累加，$\ell_{aux}$ 算在第二个循环之前）和 ST-MoE（式 8 明写 $\mathbf 1\{\arg\max p(x),i\}$）**只统计 top-1**；Megatron（除以 `topk`）和 DeepSeekMoE（式 13 的 $N'/(K'T)$）统计全部 top-k。ST-MoE Appendix J 还专门报告过"给 top-1 之外的 $n{-}1$ 个也加均衡项收益甚微"。写文章时不要含糊带过。

2. **"capacity factor = 1.25 就是每个 expert 多 25% 余量"** —— 取决于 $\mathrm{CF}\cdot\frac{\text{tokens}}{\text{experts}}$ 里的分子是 token 数还是 (token, expert) 槽位数。Switch 是 top-1，两者相同；到了 top-2 就差一倍。Megatron 明确用槽位数（`num_tokens=num_tokens * router_topk`）。引 Switch 式 (3) 到 top-k 场景要补上 $\times k$。

3. **"先 softmax 再 top-k 和先 top-k 再 softmax 只差一个归一化常数"** —— 不是。前者未选中的 logits 通过 softmax 分母进入计算图、拿得到梯度；后者完全不进图。更要命的是 **top-1 + post-softmax 时 router 从主损失上收不到任何梯度**（对单元素做 softmax 恒为 1），Switch 正因如此才用 pre-softmax（论文自己点了这句"permits differentiability of the router"）。

4. **"Switch 证明了 top-1 最好"** —— ST-MoE 在约 8 倍规模（1B FLOP-matched × 100B tokens vs Switch 的 220M × 50B）上得到相反建议，并明说 "This revises an earlier recommendation from Fedus et al. (2021)"，推荐 **top-2 + CF 1.25**。差别来源他们也说了：小模型上 router 计算占比大，top-1 的速度优势才显著。

5. **"Expert Choice 完美均衡所以不丢 token"** —— 均衡只在 **expert 侧**。token 侧完全不受约束，Fig 3 里有一档是"0 个 expert"，那些 token 这一层就是恒等映射，本质上和 drop 一样。而且 EC 有更严重的问题：批内 top-k 让一个 token 的路由依赖同批其他 token，泄漏 >50 bits/token（9 层、16 expert、top-2）。

6. **"loss-free 的 per-expert bias 是学出来的参数"** —— 不是。它是一个 `no_grad` 的控制器状态（Megatron 里注册为 buffer 不是 parameter），按上一个全局 batch 的负载误差走 SignSGD；推理时冻结但照常参与 top-k。心智模型应该是 BatchNorm 的 running stats，不是权重。

7. **"shared expert 是为了省通信"** —— 省通信是真的（shared 分支不走 all-to-all，可以和 dispatch 重叠），但那是 Rajbhandari et al. 2022 的**工程**动机；DeepSeekMoE §3.2 明确把自己的动机定位为**算法**上的（消除 routed expert 之间的知识冗余），并在文中标注了这个区别。它的证据也是算法侧的：关掉 shared expert 后 Pile loss 1.808→2.414。

8. **"z-loss 就是把 logits clip 一下"** —— ST-MoE 专门写了一段反驳：clipping 发生在舍入误差**之后**，反而制造更大的不连续；"In one view, clipping in itself is a roundoff error"。实测 update clipping 稳定但质量灾难（−4.206）。

9. **"细粒度 expert 是免费的午餐"** —— 参数量和 FLOPs 确实不变，但路由的激活参数量正比于 $E\cdot G$（2402.07871 式 10），all-to-all 通信量正比于激活的 expert 数 $mK$，且每个 expert 的 GEMM 变窄。实测 A100 上 $G=16$ 就已经被路由吃掉收益；$G=64$、$d_{model}=256$ 时路由参数超过 expert 激活参数，性能倒退。

10. **"token drop 一定掉质量"** —— ST-MoE Table 5 显示微调阶段丢 10–15% 几乎不掉分（86.5 vs 86.7），论文甚至猜测这是一种正则。但**条件很重要**：这是 encoder-decoder 的微调、批内 drop、eval CF 已经放大到 2.0。不能外推到推理。

11. **"noisy top-k 的噪声是为了探索"** —— Shazeer 自己说两遍：噪声是为了让"被分派的样本数"这个离散量有一个可微的替身（Appendix A 的 $\Phi(\cdot)$ 估计）。探索是副作用不是目的。Switch 后来做的探索实验（Table 11）用的是 **input jitter**（作用在输入上）而不是 logits 噪声。

12. **"aux loss 系数 $\alpha=0.01$ 是标准值"** —— 没有普适值，取决于并行策略对均衡的需求有多严：Switch 用 $10^{-2}$；DeepSeekMoE 2B 用 0.01、16B 降到 **0.001**（因为用 PP 让 expert 同卡，不需要严格均衡）、145B 用 0.003 + device-level 0.05；loss-free 论文的 baseline 用 0.001；DeepSeek-V3/V4 的序列级损失量级到 $10^{-4}$。

13. **"均衡越好模型越好"** —— 反例有两个：loss-free Table 3 里 $b+u\cdot e$ 变体 MaxVio 更低（0.028 vs 0.044）但 PPL 更差（9.53 vs 9.50）；DeepSeekMoE §3.3 明说 "excessive constraints on load balance will compromise model performance"，所以才把 expert-level 系数压小、device-level 系数放大。均衡是**手段**（为了算力和防塌缩），不是目标。

14. **"Shazeer 那套 importance + load 双损失过时了"** —— 形式上被 Switch 的单个 $f\cdot P$ 取代了，但**它区分的两件事一直有效**：$P$（importance，门控质量）管的是模型质量，$f$（load，token 计数）管的是硬件效率。今天 loss-free 的 bias 控的是 load，aux loss 里的 $P$ 提供的是可微性——还是同一组概念，只是打包方式变了。

---

## 6. 与本专栏其他文章的接口

（动笔前已 grep 过下列文件。）

### 6.1 已经讲过、本文只引用不重复

| 文章 | 已覆盖的内容 | 本文怎么用 |
|---|---|---|
| `llm-parallel-overview.mdx` §「expert 并行：切 expert」 | MoE 层的形式 $y=\sum_{e\in\text{top-}k}g_e E_e(x)$；dispatch/combine 两次 all-to-all；通信量 $4k\,bSd$ 字节前向（$k{=}8$ 时每层 $64\,bSd$，比 TP 还多）；「收到最多的那张卡决定这一层的时间」；三条应对偏斜的路（容量+drop / aux loss / 冗余 expert）；expert 用 EP 而不是 TP 的算力理由 | **本文不重推 EP 通信量**。讲 capacity 和均衡指标时反向引用它回答"为什么均衡值钱"（因为一层的时间由 max(Load) 决定）；讲细粒度 expert 的代价时引用它"expert 矩阵再切 TP 就跑不满 GPU"那段，说明 $G$ 变大和 TP 的冲突 |
| `llm-memory-ledger.mdx` | 五类显存；激活公式；重算/量化/offload 三种货币 | 讲 capacity factor 时挂过去：ST-MoE §5.2 明说提高 CF "linearly increases the einsums costs, **memory for activations**, all2all …"，也就是 CF 是显存账本里"激活"那一行的一个乘数；不重讲显存分类 |
| `llm-dp-zero.mdx` | 每参数 16 字节；ZeRO 三级 | 讲细粒度/大 expert 数时一句话：MoE 的总参数量爆炸首先撞的是优化器状态那 12 字节，具体账见那篇 |
| `llm-pipeline-1f1b.mdx` | 气泡占比 $(P{-}1)/m$；在途激活 $P-r$ 份 | 只在一处引用：DeepSeekMoE 16B「用 PP 让每层的 expert 全部落在同一张卡上，因此训练时既不 drop token 也不用 device-level balance loss」（§5.1.2）——这是"并行策略决定了要多严的均衡"的具体例子 |
| `llm-serving-cache.mdx` | 前缀缓存、KV 池三层存储、集群路由 | 呼应而非引用：那篇讲的是 KV 侧的跨请求耦合，本文 2.5.5 讲的是 router 侧的批内耦合，可以互相打个照面（"服务里任何让一个请求的输出依赖同批其他请求的机制都要格外小心"） |

### 6.2 留给模型系列的（本文只提一句 + 链接）

| 文章 | 它独占的内容 | 本文的边界 |
|---|---|---|
| `kimi-k3-05-stable-latentmoe.mdx` | **Quantile Balancing 全部**（价格解释、平衡指派 LP 的对偶推导、坐标下降的闭式解、直方图估计与 all-reduce 通信量）；K3 的具体路由配置（sigmoid + bias + 按原分归一化、`num_expert_group=1`）；LatentMoE、SiTU-GLU、latent 上的 RMSNorm | 本文写到 **sign 更新**这一层为止，末尾一句："这条 sign 更新其实是同一个对偶目标上的 SignSGD，把它换成精确的坐标极小点就是 K3 的 Quantile Balancing，推导见〈…〉。" 不搬对偶推导 |
| `deepseek-v4-05-moe.mdx` | $\sqrt{\mathrm{softplus}}$ 打分的动机分析（sigmoid 的两个饱和问题）；前三层 hash routing（`tid2eid`）；V4 的序列级平衡损失权重；SwiGLU 截断；`routed_scaling_factor`；FP4 expert | 本文 2.2 只讲三种打分形式的**梯度路径**这个通用维度，$\sqrt{\mathrm{softplus}}$ 作为"sigmoid 的无饱和替代"一句带过并链接；hash routing 只在讲 Expert Choice 的"load balancing alone is not enough"（EC Table 4 与 Hash Layer 的对比）时引一次 |
| `kimi-k3-08-parallel-moonep.mdx` | 冗余 expert / MoonEP 的系统侧均衡（每张卡最多 $E/R$ 个冗余 expert 就能完全平衡） | 本文只讲**算法侧**均衡（损失 / 容量 / 偏置 / EC）。系统侧均衡（冗余副本、动态迁移）明确划给那篇，在 2.9 末尾点一句"另一条完全不同的路是不改 router、改部署" |

### 6.3 本文该独占的地盘（其余文章都没写）

- gating 三种形式的**梯度路径对比**，以及 top-1 + post-softmax 的退化（没人写过）
- $f_i\cdot P_i$ 的**梯度推导**，以及"为什么必须是乘积、单用任一项为什么不行"
- Switch 的 $\alpha N$ 归一化 vs GShard 的 $1/E$，以及"$f$ 只统计 top-1"这个分歧
- router z-loss（平移不变性 ⟹ 免费的正则）
- capacity factor 的定义分歧、三种 drop policy、drop 率与质量的三组数字、推理为什么不能 drop
- Expert Choice 的形式化 + 因果泄漏的比特数
- 细粒度 expert 的组合数论证 + granularity scaling law + 路由成本上限
- shared expert 隔离的算法动机与那个 1.808→2.414 的数字
- MaxVio / CV / max-mean 三个指标的关系
- Shazeer Appendix F 是 Expert Choice + per-expert 阈值的 2017 年先例（这条串联在中文材料里几乎没人写）

---

## 7. 图的建议

按 SVG 图的约定（公式走 `SvgTex`/MathJax，禁用 `foreignObject`；流程图用 `FlowDiagram` 不用 mermaid）。

### 图 1：三种 gating 的计算图与梯度路径（静态 SVG，最优先）

三列并排，每列画同一个 $N=6$、$k=2$ 的例子：`x → logits z → 打分 → top-k → 权重 g → 加权求和`。

- 第一列 **pre-softmax**：softmax 框横跨全部 6 条边（画一条包住所有 logits 的横杠表示共享分母），top-k 之后 6 条边里有 2 条实线（前向）、6 条边全部有反向箭头（梯度）——**关键视觉：反向箭头比前向箭头多**。
- 第二列 **post-softmax**：top-k 先切断，softmax 框只罩住 2 条边；反向箭头只有 2 条。角上放一个小标注框：`k=1 时 softmax([z]) ≡ 1，router 梯度恒为 0`。
- 第三列 **sigmoid + bias + renorm**：6 个独立的 $\sigma$ 小方块（强调无共享分母），下面并排两条支路：`+b → top-k`（虚线，标"只管选谁"）和 `gather → 归一化 → ×γ`（实线，标"只管权重"）；反向箭头 2 条，且**没有一条经过 $b$**。

这张图一次性讲清 2.2 的全部内容，也是全文最该有的图：它把"梯度流经未被选中的 expert 吗"这个问题从文字变成了可以一眼数箭头的事情，并且顺手把 loss-free bias 为什么"不干扰梯度"画在了同一张图上。

### 图 2：aux loss 的梯度方向（交互）

上下两排柱状图，$N=8$：上排是实际负载 $f_i$（可拖动），下排是当前 token 的路由概率 $p_i$（可拖动）。中间画每个 expert 的 logit 更新箭头，长度 $\propto p_j|f_j-\langle f\rangle_p|$，方向由 $\mathrm{sign}(f_j-\langle f\rangle_p)$ 决定，并在上排画一条 $\langle f\rangle_p=\sum_i f_ip_i$ 的水平线（注意是 **$p$ 加权**的均值，不是算术均值——这是这张图能教会读者的东西）。

三个必须能被拖出来的状态：
1. 某个 expert 严重超载 → 它的箭头长且向下；
2. 把 $f$ 拖成全等 → **所有箭头同时归零**（这是 $f\cdot P$ 乘积形式的核心性质）；
3. 把 $p$ 拖成尖的（集中在一个 expert） → 只有那个 expert 有明显箭头，其余几乎不动（"router 只在自己给了质量的地方被推"）。

再加一个切换开关对比 $\sum_i P_i^2$：切过去之后，即使 $f$ 全等，箭头仍然存在（只要 $P$ 不均匀）——一眼看出"为什么单用 $P$ 会过度约束"。

### 图 3：同一批路由分数，四种稀疏化策略的去向（静态 SVG 或轻交互）

一个 $T{=}12$ × $E{=}4$ 的分数热力格子（同一份分数贯穿四个面板），每个面板画出被激活的格子：

- (a) **纯 top-2**：每行 2 个亮格 → 行均衡、列不均衡（标出最热的列有 7 个、最冷的只有 1 个）。
- (b) **top-2 + 容量 $C=\lceil 1.25\cdot12\cdot2/4\rceil=8$，位置序 drop**：热列超出的格子打叉，标注"被丢的 token 走残差"，并特别标出**靠后的 token 更容易被丢**。
- (c) **top-2 + 容量，按分数 drop（BPR）**：打叉的换成分数最低的那些；旁注"只能用于 encoder：要看到整列才能排序"。
- (d) **Expert Choice，$k=6$**：每列恰好 6 个亮格 → 列完美均衡；行数变成 0/1/2/3 不等，把"0 个 expert"的那几行用灰色标出来。

这张图能同时讲清 capacity factor 的算式、三种 drop policy 的差别、EC 的"列均衡/行不均衡"，以及 (c)(d) 共有的因果问题（都需要沿列方向看到全批数据）。如果做成交互，一个滑块控制 CF、一个下拉控制 policy，读者可以直接看到 drop 率随 CF 的变化。

**（备选，如果只能画两张）** 保图 1 和图 3；图 2 的内容可以退化成正文里的一段推导 + 一个小的静态示意。

---

## 8. 待确认 / 没查到的点

1. **DeepSeek-V3 的 `routed_scaling_factor` 具体值。** 本地 `model.py` 的 `ModelArgs.route_scale` 默认是 `1.0`，671B 的 config json 不在本地清单里。本仓库 `deepseek-v4-05-moe.mdx` 写的是 ×2.5（那是 V4）。写 V3 时不要直接照搬 2.5，需要拿 `DeepSeek-V3/inference/configs/config_671B.json` 核对。

2. **DeepSeek-V3 论文的 sequence-wise auxiliary loss 系数。** V3/V4 论文不在本次下载清单里。本仓库 `deepseek-v4-05-moe.mdx` 说 V4 用 $10^{-4}$、偏置更新率 0.001。V3 的数值需要另查。

3. **ST-MoE 的 capacity factor 在 top-2 下分母到底是什么。** Table 1 只写 $\mathrm{CF}\cdot\frac{\text{tokens}}{\text{experts}}$，没说 tokens 是 token 数还是槽位数。Table 5 里 top-2 / train CF 1.25 的 drop 率只有 0.3%，按 token 数解读会算出约 37% 的丢弃，所以实际实现几乎肯定是槽位数，但**论文没有明文**。引这个式子时要注明这一点。

4. **Expert Choice 那个 "over-capacity ratio 可达 20%–40%" 的实验条件。** 2202.09368 §3.1 只说 "we empirically observe"，没给模型规模、层号、训练阶段、CF 设定。作为定性证据可以用，不要当成可复现的数字。

5. **Loss-Free 论文引用的 "Table 9"（EC chunk size 的 loss 数字）在 PDF 里不存在。** §D.2 写 "The results, shown in Table 9"，但用 pymupdf 遍历全部 14 页只找到 Figure 9（loss 曲线），没有 Table 9。所以"约 10% 的异常 loss 下降"这个数字只能从曲线读，没有表格支撑（论文自己的排版疏漏）。

6. **Shazeer Table 6 对应的 MoE-256 模型细节。** Appendix C 我只读了架构开头（5 层：embedding / LSTM / MoE / LSTM / softmax，各维 512），没有核对 batch size、步数、$k$ 的取值（正文 §5.1 提到 "We use Noisy-Top-K Gating (see Section 2.1) with k = 4"，但那是 1B Word Benchmark 主实验，Table 6 是否同配置未确认）。

7. **GShard 没有直接给 token drop 率的数字。** 只有 Switch（<1%）和 ST-MoE（Table 5）。如果文章要说"早期 MoE 丢多少 token"，只能引这两处。

8. **Megatron 的 `quantile_balancing` 与 K3 论文 QB 的对应关系没有逐行核对。** 代码里有 `qb_dual_update`、`qb_beta`、`moe_router_quantile_balancing_ema`，注释也写了"dual coordinate-descent update on a per-expert bias"，与 K3 文章描述吻合；但 `qb_dual_update` 的实现（在 `moe/ops` 或别处）我没有打开读。如果文章要在通用篇里提一句 Megatron 已经收了 QB，需要先确认这一点。

9. **`moe_router_force_biased` / `moe_router_force_load_balancing` 这类 benchmark 开关**只看了 config 注释，没看使用场景；不影响正文，记一笔以免误当成正经均衡机制。

10. **Rajbhandari et al. 2022（DeepSpeed-MoE / PR-MoE）原文没读。** DeepSeekMoE 把 shared expert 的原型归给它，本文只能转引 DeepSeekMoE §3.2 的那句话，不能替它复述 PR-MoE 的具体设计。
