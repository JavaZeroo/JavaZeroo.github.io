# 位置编码：RoPE 的推导与长度外推

> 一手资料精读笔记，供后续写作用，不是博客正文。
> 出处约定：论文写「简称 §节 / Eq. (n) / Thm. n / Table n」，代码写「仓库 路径 函数名（commit）」。论文跳过、我自己补的推导步骤标「**（补）**」。
> 本地缓存：PDF 与转出的文本在 scratchpad `pdf/*.pdf` / `pdf/*.txt`（`pdf2txt.py` 用 PyMuPDF 转，页边界标记 `=====PAGE n=====`；这些 .txt 含二进制字节，grep 要加 `-a`）；代码在 scratchpad `transformers/`（commit `f62dc9bf2c90353b442a56e74391fbb8c689b55e`，2026-09-04）和 `attn/modeling_deepseek_v3.py`。

## 0. 一句话：这篇要解决什么问题

注意力对 token 的排列是等变的，位置必须显式注入。RoPE 的做法不是「设计一个位置向量」，而是**先写下约束**——要求 $\langle f_q(x_m,m), f_k(x_n,n)\rangle$ 只依赖 $m-n$——然后在 2D 下把这个泛函方程解出来，唯一解（在给定初值条件下）是把向量按位置旋转 $m\theta$，推广到 $d$ 维就是分块对角旋转矩阵（RoFormer §3.1–3.2, §3.4.1）。这套构造给了「相对位置」和「绝对位置实现」的统一，但它同时埋了一个雷：$\theta_i = b^{-2i/d}$ 是几何级数，低频维度的波长 $\lambda_i = 2\pi/\theta_i$ 会**超过训练长度 $L$**，这些维度在训练中从没转满一圈，于是它们编码的实际上是绝对位置，外推到 $L' > L$ 时落进从未见过的角度区间，注意力 logits 爆炸（YaRN §3.2；PI §2.2）。长度外推的所有主流方法——PI、NTK-aware、NTK-by-parts、YaRN、Llama 3 的分段 scaling——都是同一件事的不同做法：**对每个维度决定「插值多少 / 外推多少」**，统一写成 $f'_W(x_m,m,\theta) = f_W(x_m, g(m), h(\theta))$ 这一对映射（YaRN Eq. 7）。ALiBi 和 NoPE 是两个对照：前者把位置塞进 logits 的线性偏置里，后者根本不加、靠因果掩码 + softmax 让第一层自己数出绝对位置（NoPE Thm. 1）。

## 1. 一手资料清单（URL + 版本 + 读了哪些部分）

| 资料 | URL / 版本 | 读了哪些部分 |
|---|---|---|
| Vaswani et al. 2017, *Attention Is All You Need* | arXiv 1706.03762v7（2023-08-02）；本地 `pdf/vaswani.pdf` → `vaswani.txt` | §3.5 Positional Encoding 全节（正弦公式、波长几何级数 $2\pi \to 10000\cdot 2\pi$、「$PE_{pos+k}$ 是 $PE_{pos}$ 的线性函数」的说法、为什么选正弦）；§6.2 Table 3 row (E)（learned vs sinusoidal 几乎相同） |
| Su et al. 2021/2023, *RoFormer: Enhanced Transformer with Rotary Position Embedding* | arXiv 2104.09864v5（2023-11-08）；本地 `pdf/rope.pdf` → `rope.txt` | §2.2–2.3（已有方案的分类，Eq. 3–10）；**§3.1 Eq. (11) 约束**；**§3.2.1 Eq. (12)(13) 2D 解**；**§3.2.2 Eq. (14)(15)(16) d 维推广**；§3.3（长程衰减声明、线性注意力 Eq. 17–19）；**§3.4.1 Eq. (20)–(33) 完整推导**；§3.4.2 Eq. (34) 高效实现；**§3.4.3 Eq. (35)–(37) Abel 变换**；§4.1–4.5 实验（Table 1–5）；§4.5.5 Limitations |
| Press, Smith, Lewis 2022, *Train Short, Test Long: Attention with Linear Biases (ALiBi)* | arXiv 2108.12409v2，ICLR 2022；本地 `pdf/alibi.pdf` → `alibi.txt` | §1（1.3B 模型 L=1024 打平 sinusoidal L=2048，快 11% 省 11% 显存）；§2.1（$L$ / $L_{valid}$ 定义）；**§3 全节（bias 公式、斜率几何级数、为什么不训练斜率）**；§4.1–4.2（WikiText-103 与 CC100+RoBERTa 数字）；附录 Table 2/3/5；**附录 B.1–B.2（sliding window 评测、early token curse、ALiBi 其实没在用更长上下文）** |
| Chen et al. 2023, *Extending Context Window of LLMs via Position Interpolation (PI)* | arXiv 2306.15595v2；本地 `pdf/pi.pdf` → `pi.txt` | §2.1 Eq. (1)(2) RoPE 复习；**§2.2 直接外推为什么炸（基函数论证 + Fig. 2）**；**§2.3 Eq. (4) PI + Thm. 2.1 + Eq. (5)(6)(7)(8) 两个上界**；§3.1 训练设置；§3.2 Table 1/2 困惑度；§3.3 Table 4 passkey 有效上下文；§3.4；**附录 A Eq. (9)–(17) Thm. 2.1 完整证明**；附录 B |
| Peng, Quesnelle, Fan, Shippole 2023/2026, *YaRN: Efficient Context Window Extension of LLMs* | arXiv 2309.00071v3（文件头日期 2026-02-06）；本地 `pdf/yarn.pdf` → `yarn.txt` | **§2.1 Eq. (5)(6)(7) 统一记号 $(g,h)$**；**§2.2 Eq. (8) 波长**；§2.3 Eq. (9) PI；**§3.1 NTK-aware 的动机**；**§3.2 Eq. (10)(11)(12)(13) NTK-by-parts + ramp**；**§3.3 Eq. (14)(15) 温度 + length scaling trick**；§3.4 Dynamic Scaling；§4.1 训练设置；§4.2 Table 1；§4.4 Table 2/3；**附录 A.1/A.2（base change 推导 Eq. 16–22）/A.3（温度的困惑度扫描 Eq. 23/24）**；附录 B.1 Table 5 消融 |
| Kazemnejad et al. 2023, *The Impact of Positional Encoding on Length Generalization in Transformers (NoPE)* | arXiv 2305.19466v2，NeurIPS 2023；本地 `pdf/nope.pdf` → `nope.txt` | §4 结果讨论；**§5.1 Thm. 1 / Thm. 2 陈述**；§5.2（JSD 度量 attention pattern 距离，Eq. 2）；**附录 C.1 Thm. 1 完整构造 Eq. (17)–(27)**；**附录 C.2 Thm. 2 构造 Eq. (28)–(31)** |
| Barbero et al. 2025, *Round and Round We Go! What Makes Rotary Positional Encodings Useful?* | arXiv 2410.06205v3，ICLR 2025；本地 `pdf/round.pdf` → `round.txt` | §2.1 Eq. (3)；§2.2 related work；**§3 Prop. 3.1 / Prop. 3.2（长程衰减不成立）**；**§4（频率使用的 2-范数度量，Gemma 7B）**；**§5 Def. 5.1 / Prop. 5.2 / Thm. 5.3（高频做 positional head，NoPE 做不到）**；**§6 Thm. 6.1（低频做语义但长上下文下不鲁棒）**；§6.1 p-RoPE + Table 1/2 |
| Xiong et al. 2023, *Effective Long-Context Scaling of Foundation Models*（RoPE ABF） | arXiv 2309.16039v3；本地 `pdf/xiong.pdf` → `xiong.txt` | §4.1（base 10000→500000 的动机、Fig. 4/5、Table 5/6）；脚注 3（衰减量的确切定义）；附录 B（ABF 与 PI 的 granularity 对比，$(\log b + \log\beta)^{-1}$ vs $\alpha(\log b)^{-1}$） |
| Llama 3 团队 2024, *The Llama 3 Herd of Models* | arXiv 2407.21783v3；本地 `llama3.txt` | §3.2 Table 3（`RoPE (θ = 500,000)`）+ 正文（引 Xiong et al. 说 500k 对 32,768 有效）；§3.4.2 长上下文预训练（6 个阶段 8K→128K，约 800B token）；§3.4.3 annealing |
| 代码：huggingface/transformers | commit `f62dc9bf2c90353b442a56e74391fbb8c689b55e`（2026-09-04），本地 `transformers/` | `src/transformers/modeling_rope_utils.py`：`dynamic_rope_update`、`_compute_linear_scaling_rope_parameters`、`_compute_dynamic_ntk_parameters`、`_compute_yarn_parameters`、`_compute_llama3_parameters`、`ROPE_INIT_FUNCTIONS`；`src/transformers/models/llama/modeling_llama.py`：`LlamaRotaryEmbedding.compute_default_rope_parameters` / `forward`、`rotate_half`、`apply_rotary_pos_emb`；`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py`：`apply_rotary_pos_emb_interleave` |
| 代码：DeepSeek-V3 官方推理参考实现 | 本地 `attn/modeling_deepseek_v3.py`（与 `papers/dsv3code/model.py` 同一份） | `ModelArgs`（`original_seq_len=4096, rope_theta=10000, rope_factor=40, beta_fast=32, beta_slow=1, mscale=1.0`）；`precompute_freqs_cis`（`find_correction_dim` / `find_correction_range` / `linear_ramp_factor`）；`MLA.__init__` 里的 `softmax_scale *= mscale * mscale` |

> 注：任务说明里点名的 `_compute_default_rope_parameters` 在这个版本的 transformers 里已经不在 `modeling_rope_utils.py`，被下放成各模型 rotary 类的 `@staticmethod compute_default_rope_parameters`（见 `modeling_llama.py:91`）；`ROPE_INIT_FUNCTIONS` 里也没有 `"default"` 这一项，`rope_type == "default"` 时直接走类里的静态方法。写文章时不要照抄旧博客里的函数名。

## 2. 核心机制与推导

### 2.0 记号

$d$：**注意力头维度**（head_dim，不是 model dim）。$L$：预训练上下文长度。$L'$：要扩到的长度，$s = L'/L$ 是 scale factor（YaRN §2.2）。$b$：RoPE 的 base（论文里也写 $c$ 或 $\theta$，容易和角度撞名）。频率下标本文一律用 $j \in \{0,1,\dots,d/2-1\}$，$\theta_j = b^{-2j/d}$。

一个容易踩的坑：RoFormer Eq. (15) 写的是 $\Theta = \{\theta_i = 10000^{-2(i-1)/d},\, i\in[1,\dots,d/2]\}$（1-indexed），而 §3.3 正文写 $\theta_i = 10000^{-2i/d}$（0-indexed）。两处是同一组数，只是下标起点不同。HF 代码用的是 0-indexed：`1.0 / (base ** (torch.arange(0, dim, 2) / dim))`，`arange(0,dim,2)` 给出 $0,2,4,\dots,d-2$，除以 $d$ 得指数 $2j/d$。另外 RoFormer §3.4.3 里 $i$ 同时当虚数单位和求和下标用（$e^{i(m-n)\theta_i}$），写文章时必须换掉一个。

### 2.1 位置信息可以注入的三个位置

Vaswani 的原始做法（§3.5）是**加在输入**：$f_{q,k,v}(x_i,i) = W(x_i + p_i)$（RoFormer Eq. 3 的写法）。这一路的问题在 RoFormer Eq. (6) 里说得很清楚——把 $q_m^\top k_n$ 展开成四项

$$q_m^\top k_n = x_m^\top W_q^\top W_k x_n + x_m^\top W_q^\top W_k p_n + p_m^\top W_q^\top W_k x_n + p_m^\top W_q^\top W_k p_n$$

位置和内容纠缠在中间两项里，谁也不是纯相对量。Transformer-XL（RoFormer Eq. 7）、T5（Eq. 8/9）、DeBERTa（Eq. 10）都是在改这四项：**把位置搬到 logits 上**，$q_m^\top k_n = x_m^\top W_q^\top W_k x_n + b_{m-n}$ 这种形态。ALiBi 是这一路的极简版。

RoPE 是第三条路：**乘在 $q$、$k$ 上**。RoFormer §3 的原话是 "our approach aims to derive the relative position encoding from Equation (1) under some constraints"——不是设计一个编码再验证性质，而是先写性质再解出编码。这个「从约束出发」正是写文章时最该讲的动机。

### 2.2 正弦编码：形式与「线性函数」论证（Vaswani §3.5）

$$PE_{(pos, 2i)} = \sin\!\big(pos / 10000^{2i/d_{model}}\big),\qquad PE_{(pos, 2i+1)} = \cos\!\big(pos / 10000^{2i/d_{model}}\big)$$

论文给的两条理由：

1. **波长构成几何级数，从 $2\pi$ 到 $10000\cdot 2\pi$**（§3.5 原文）。这是后面所有波长讨论的起点。
2. **「对任何固定偏移 $k$，$PE_{pos+k}$ 可以表示成 $PE_{pos}$ 的线性函数」**——论文只说了这句话，没写出这个线性函数。**（补）** 就是 2×2 旋转：记 $\omega_i = 1/10000^{2i/d}$，第 $i$ 对分量 $\begin{pmatrix}\sin \omega_i pos\\ \cos \omega_i pos\end{pmatrix}$，则

$$\begin{pmatrix}\sin \omega_i (pos+k)\\ \cos \omega_i (pos+k)\end{pmatrix} = \begin{pmatrix}\cos \omega_i k & \sin \omega_i k\\ -\sin \omega_i k & \cos \omega_i k\end{pmatrix}\begin{pmatrix}\sin \omega_i pos\\ \cos \omega_i pos\end{pmatrix}$$

矩阵只依赖 $k$，不依赖 $pos$。**这一步就是 RoPE 的胚胎**：正弦编码把这个旋转结构放在「加到输入上的向量」里，指望模型自己从加法里把旋转关系学出来；RoPE 直接把旋转矩阵**乘**到 $q,k$ 上，让内积天然只依赖 $m-n$。文章里这个对照值得画一张图。

3. 论文说选正弦是因为 "it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training"——**这个期待后来被证伪**（见 §5 误解 1）。同一节还说 learned position embedding 和正弦「产生几乎相同的结果」（Table 3 row (E)：base 模型 PPL 4.92 / BLEU 25.7，对照 base 的 4.92 / 25.8 量级）。

### 2.3 从约束到 2D 解（RoFormer §3.1 Eq. 11，§3.4.1 Eq. 20–33，完整）

**约束（Eq. 11）**：要找 $f_q, f_k$ 使得

$$\langle f_q(x_m, m),\, f_k(x_n, n)\rangle = g(x_m, x_n, m-n)$$

即内积里只出现相对位置。**再加一个初值条件（Eq. 22）**：$q = f_q(x_q, 0)$，$k = f_k(x_k, 0)$，读作「位置 0 处不带位置信息」。没有这个条件解不唯一。

**第 1 步：换成极坐标（Eq. 23）。** $d=2$，把 $\mathbb{R}^2$ 认同为 $\mathbb{C}$：

$$f_q(x_q,m) = R_q(x_q,m)e^{\mathrm{i}\Theta_q(x_q,m)},\quad f_k(x_k,n) = R_k(x_k,n)e^{\mathrm{i}\Theta_k(x_k,n)},\quad g = R_g e^{\mathrm{i}\Theta_g}$$

**（补）** 这里用的事实是：2D 内积 $\langle u,v\rangle = \mathrm{Re}[u \bar v]$，而 $u\bar v$ 的模是 $|u||v|$、幅角是 $\arg u - \arg v$。RoFormer 在 Eq. (21) 里把左边直接写成复数 $g$（而不是 $\mathrm{Re}$），是把「内积」暂时提升成复数乘积来解方程，最后再取实部（Eq. 12 的 $g$ 才带 $\mathrm{Re}$）。

**第 2 步：拆成模与幅角两个方程（Eq. 24）。**

$$R_q(x_q,m)R_k(x_k,n) = R_g(x_q,x_k,n-m),\qquad \Theta_k(x_k,n) - \Theta_q(x_q,m) = \Theta_g(x_q,x_k,n-m)$$

**第 3 步：令 $m=n$（Eq. 26a/26b）。** 右边变成 $n-m=0$ 的值，而这个值由初值条件已知：

$$R_q(x_q,m)R_k(x_k,m) = R_g(\cdot,\cdot,0) = R_q(x_q,0)R_k(x_k,0) = \lVert q\rVert\lVert k\rVert$$
$$\Theta_k(x_k,m) - \Theta_q(x_q,m) = \Theta_g(\cdot,\cdot,0) = \theta_k - \theta_q$$

**第 4 步：模不依赖位置（Eq. 27）。** 上式对所有 $m$ 成立且右边是常数，取 $R_q(x_q,m)=\lVert q\rVert$、$R_k(x_k,m)=\lVert k\rVert$ 是一个解。**（补）** 论文说 "a straightforward solution"——严格说这不是唯一解（可以让 $R_q$ 乘一个 $c(m)$、$R_k$ 除以同一个 $c(m)$），论文没排除这一支；实际选它是因为要求 $f_q,f_k$ 形式对称、且不希望模长随位置漂移（模长漂移会让 logits 尺度随位置变化，正是后面要避免的东西）。这是原文的一个缺口，写文章时应当明说而不是含糊过去。

**第 5 步：幅角的位置部分与内容无关（Eq. 28）。** 由 Eq. (26b)，$\Theta_q(x_q,m)-\theta_q = \Theta_k(x_k,m)-\theta_k$，左边只含 $x_q$、右边只含 $x_k$，两边相等就说明它们都与词向量无关，只是 $m$ 的函数，记作 $\phi(m)$：

$$\Theta_f(x_{\{q,k\}}, m) = \phi(m) + \theta_{\{q,k\}}$$

**第 6 步：$\phi$ 是等差数列（Eq. 29–30）。** 把 $n = m+1$ 代回 Eq. (24) 的幅角方程：

$$\phi(m+1) - \phi(m) = \Theta_g(x_q,x_k,1) + \theta_q - \theta_k$$

右边与 $m$ 无关，所以差分是常数，$\phi(m) = m\theta + \gamma$。

**第 7 步：合成并取 $\gamma=0$（Eq. 31–33）。**

$$f_q(x_m,m) = \lVert q\rVert e^{\mathrm{i}(\theta_q + m\theta + \gamma)} = q\,e^{\mathrm{i}(m\theta+\gamma)},\qquad f_k(x_n,n)=k\,e^{\mathrm{i}(n\theta+\gamma)}$$

令 $q = W_q x_m$、$k = W_k x_n$、$\gamma=0$，得最终解（Eq. 33 / Eq. 12）：

$$\boxed{f_q(x_m,m) = (W_q x_m)e^{\mathrm{i}m\theta},\qquad f_k(x_n,n)=(W_k x_n)e^{\mathrm{i}n\theta}}$$
$$g(x_m,x_n,m-n) = \mathrm{Re}\big[(W_qx_m)\overline{(W_kx_n)}\,e^{\mathrm{i}(m-n)\theta}\big]$$

**第 8 步：写成矩阵（Eq. 13）。** 复数乘 $e^{\mathrm{i}m\theta}$ 就是 2D 旋转：

$$f_{\{q,k\}}(x_m,m) = \begin{pmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{pmatrix} W_{\{q,k\}} x_m$$

**一句话总结这一小节的动机链**：约束「内积只依赖 $m-n$」+ 初值「位置 0 无编码」⇒ 模长与位置无关 ⇒ 幅角的位置部分与内容无关 ⇒ 幅角对位置是线性的 ⇒ 唯一形式是**按位置旋转固定角度**。这条链是文章的主干。

### 2.4 从 2D 到 $d$ 维，以及 $R_m^\top R_n = R_{n-m}$（RoFormer §3.2.2 Eq. 14–16）

$d$ 维（$d$ 偶）时把空间劈成 $d/2$ 个 2D 子空间，每个子空间给一个自己的角频率 $\theta_j$：

$$f_{\{q,k\}}(x_m,m) = R^d_{\Theta,m} W_{\{q,k\}} x_m,\qquad R^d_{\Theta,m} = \mathrm{diag}\big(R(m\theta_1), R(m\theta_2), \dots, R(m\theta_{d/2})\big)$$

其中 $R(\varphi) = \begin{pmatrix}\cos\varphi & -\sin\varphi\\ \sin\varphi & \cos\varphi\end{pmatrix}$，$\Theta = \{\theta_j = b^{-2j/d}\}$（Eq. 15）。

**为什么可以这样拼（补）。** 内积对直和分解是可加的：若 $u = (u^{(1)},\dots,u^{(d/2)})$、$v=(v^{(1)},\dots,v^{(d/2)})$ 按 2 维一组切开，则 $\langle u,v\rangle = \sum_j \langle u^{(j)}, v^{(j)}\rangle$。所以只要每个 2D 块各自满足约束，整体就满足，且每块可以用不同的 $\theta_j$——这正是「多频率」的来源，也是 RoPE 比单频率强的地方（§2.13 会看到 Gemma 用不同频段干不同的事）。

**相对性质的证明（补，论文 Eq. 16 只给结论）。** 对 2×2 块，$R(\varphi)^\top = R(-\varphi)$，且 $R(a)R(b) = R(a+b)$（这就是 $e^{\mathrm{i}a}e^{\mathrm{i}b}=e^{\mathrm{i}(a+b)}$）。所以

$$R(m\theta_j)^\top R(n\theta_j) = R(-m\theta_j)R(n\theta_j) = R((n-m)\theta_j)$$

分块对角矩阵的转置与乘积都逐块进行，于是

$$\boxed{(R^d_{\Theta,m})^\top R^d_{\Theta,n} = R^d_{\Theta,\,n-m}}$$

代进注意力（Eq. 16）：

$$q_m^\top k_n = (R^d_{\Theta,m}W_qx_m)^\top(R^d_{\Theta,n}W_kx_n) = x_m^\top W_q^\top R^d_{\Theta,n-m} W_k x_n$$

**三条推论**（前两条论文有，第三条是写作时值得强调的）：

- $R^d_\Theta$ 是**正交矩阵**，$\lVert R x\rVert = \lVert x\rVert$。RoFormer 说这 "ensures stability during the process of encoding position information"。这也是它能和线性注意力配合的原因（§3.3 Eq. 19：$\phi,\varphi$ 的非负性不被旋转破坏，因为旋转不改模长）。
- 用**绝对**位置实现（每个 token 只需知道自己的 $m$），得到的是**相对**效果。所以推理时 KV cache 里可以存旋转后的 $k$，不需要为每个新 query 重算——这一点和 T5 bias / ALiBi 之类需要 $O(L^2)$ 偏置矩阵的方案在工程上完全不同。
- 因为是乘性的、逐块的，任何对 $\theta_j$ 的修改都可以**逐维独立**进行——这是后面 NTK-by-parts / YaRN / Llama 3 一整套「分段处理」得以成立的前提。

**高效实现（Eq. 34）**：不真的建 $d\times d$ 矩阵，而是

$$R^d_{\Theta,m}x = x \otimes \begin{pmatrix}\cos m\theta_1\\ \cos m\theta_1\\ \cos m\theta_2\\ \cos m\theta_2\\ \vdots\end{pmatrix} + \begin{pmatrix}-x_2\\ x_1\\ -x_4\\ x_3\\ \vdots\end{pmatrix}\otimes\begin{pmatrix}\sin m\theta_1\\ \sin m\theta_1\\ \vdots\end{pmatrix}$$

$\otimes$ 是逐元素乘。代码里这就是 `rotate_half` / `rotate_every_two` 那一行（见 §3.1，注意两种配对约定不兼容）。

### 2.5 长程衰减：Abel 变换那一步（RoFormer §3.4.3 Eq. 35–37）

**动机。** 论文想论证「相对距离越大内积越小」，以此说明 $\theta_j = 10000^{-2j/d}$ 这个选择是合理的。

**第 1 步（Eq. 35）：把实内积写成复数和。** 记 $q = W_qx_m$、$k=W_kx_n$，按 2 维一组配对成复数：

$$(R^d_{\Theta,m}q)^\top(R^d_{\Theta,n}k) = \mathrm{Re}\Big[\sum_{j=0}^{d/2-1} q_{[2j:2j+1]}\,\overline{k_{[2j:2j+1]}}\;e^{\mathrm{i}(m-n)\theta_j}\Big]$$

记 $h_j := q_{[2j:2j+1]}\overline{k_{[2j:2j+1]}}$（复数，只依赖内容），$S_J := \sum_{j=0}^{J-1} e^{\mathrm{i}(m-n)\theta_j}$（只依赖位置差），约定 $h_{d/2}=0$、$S_0=0$。注意 $S_{j+1}-S_j = e^{\mathrm{i}(m-n)\theta_j}$。

**第 2 步（Eq. 36）：Abel 变换（分部求和）。**

$$\sum_{j=0}^{d/2-1} h_j e^{\mathrm{i}(m-n)\theta_j} = \sum_{j=0}^{d/2-1} h_j(S_{j+1}-S_j) = -\sum_{j=0}^{d/2-1} S_{j+1}(h_{j+1}-h_j)$$

**（补）论文没验证这一步，验一下：**

$$\underbrace{\sum_{j=0}^{n-1} h_j S_{j+1} - \sum_{j=0}^{n-1} h_j S_j}_{\text{LHS}} \;-\; \underbrace{\Big(-\sum_{j=0}^{n-1}S_{j+1}h_{j+1} + \sum_{j=0}^{n-1}S_{j+1}h_j\Big)}_{\text{RHS}} = \sum_{j=1}^{n} S_j h_j - \sum_{j=0}^{n-1} S_j h_j = S_n h_n - S_0 h_0$$

（$n=d/2$）。所以 LHS = RHS **当且仅当** $S_{d/2}h_{d/2} = S_0h_0$，而论文设的两个边界条件 $h_{d/2}=0$、$S_0=0$ 恰好让两边都为 0。这两个「随手」的约定不是装饰，是 Abel 变换成立的充要条件。

**第 3 步（Eq. 37）：放缩。**

$$\Big|\sum_j h_je^{\mathrm{i}(m-n)\theta_j}\Big| = \Big|\sum_j S_{j+1}(h_{j+1}-h_j)\Big| \le \sum_j |S_{j+1}||h_{j+1}-h_j| \le \Big(\max_j |h_{j+1}-h_j|\Big)\sum_{j=0}^{d/2-1}|S_{j+1}|$$

**第 4 步：论文的结论只是数值观察。** 原文：「Note that the value of $\frac{1}{d/2}\sum_{i=1}^{d/2}|S_i|$ decay with the relative distance $m-n$ increases by setting $\theta_i = 10000^{-2i/d}$, as shown in Figure (2).」——**这是画图看出来的，不是证明的**。Fig. 2 横轴 relative distance 50–250，纵轴 "relative upper bound" 从约 20 降到约 8。写文章时必须诚实：RoPE 的长程衰减是**上界的一个因子**在数值上单调下降，不是内积本身单调下降；而且上界里那个 $\max_j|h_{j+1}-h_j|$ 完全由内容决定，可以任意大。PI §2.2 明确说这个界 "may be too loose ... and thus vacuous"，Round §3 更进一步给了反例（见 §2.13、§5 误解 2）。

RoFormer 自己在 §4.5.5 Limitations 里也承认：证明了长程衰减，但**解释不了**为什么它在长文本上比同样有长程衰减的方案更好。

### 2.6 波长视角：哪些维度「转不满一圈」（YaRN §2.2 Eq. 8，§3.2）

定义第 $j$ 个维度对的**波长**（YaRN Eq. 8）：

$$\lambda_j = \frac{2\pi}{\theta_j} = 2\pi\, b^{\,2j/d}$$

含义：位置每前进 $\lambda_j$ 个 token，这一维度对刚好转满一圈 $2\pi$。定义**训练长度内的圈数**（YaRN Eq. 10）：

$$r(j) = \frac{L}{\lambda_j} = \frac{L}{2\pi b^{2j/d}}$$

**这是整篇文章的枢纽。** YaRN §3.2 的论证：

- $\lambda_j \ll L$（$r$ 很大）：这一维在训练中转了很多圈，角度 $m\theta_j \bmod 2\pi$ 在 $[0,2\pi)$ 上铺满了，模型只能从它读出**相对**信息（同一个角度对应很多个绝对位置）。
- $\lambda_j > L$（$r < 1$）：这一维在整个训练窗口里**连一圈都没转满**。原文的脚注说得最清楚：「Since the dimension never rotates fully at least once during pre-training, if we pick the first token as the anchor, every other token during pre-training has an unique distance to it, which the neural network can use to determine its absolute position.」也就是说，**RoPE 号称是相对位置编码，但它的低频维度事实上在编码绝对位置**。
- 外推到 $L' > L$ 时，这些低频维度会转到训练中从没出现过的角度区间 → 分布外 → logits 爆炸。

**分界维度的算式（补）。** 令 $\lambda_{j^*} = L$：

$$2\pi b^{2j^*/d} = L \;\Longrightarrow\; j^* = \frac{d}{2}\cdot\frac{\ln\!\big(L/2\pi\big)}{\ln b}$$

**任务点名的算例：$d=128$、$b=10000$、$L=8192$。**

$$j^* = 64\cdot\frac{\ln(8192/2\pi)}{\ln 10000} = 64\cdot\frac{\ln 1303.80}{9.2103} = 64\times 0.77881 = 49.84$$

所以 $j \ge 50$ 的 14 个维度对（共 64 对，占 **21.9%**）在 8192 的训练窗口里转不满一圈。具体几个点：

| $j$ | $\theta_j$ | $\lambda_j$ | $r=L/\lambda_j$（$L=8192$） |
|---|---|---|---|
| 0 | 1.000 | 6.28 | 1303.8 |
| 20 | 5.623e-2 | 111.7 | 73.32 |
| 30 | 1.334e-2 | 471.2 | 17.39 |
| 40 | 3.162e-3 | 1986.9 | 4.123 |
| 45 | 1.540e-3 | 4080.2 | 2.008 |
| **49** | 8.660e-4 | 7255.7 | **1.129** |
| **50** | 7.499e-4 | 8378.8 | **0.978** ← 分界 |
| 63 | 1.155e-4 | 54410.1 | 0.151 |

同一算式换别的设置（都用 $d=128$）：

| 设置 | $j^*$ | 转不满一圈的对数 / 64 |
|---|---|---|
| LLaMA-1：$b=10^4$, $L=2048$ | 40.21 | 23 对（35.9%） |
| Llama 2：$b=10^4$, $L=4096$ | 45.03 | 18 对（28.1%） |
| $b=10^4$, $L=8192$ | 49.84 | 14 对（21.9%） |
| Llama 3：$b=5\times10^5$, $L=8192$ | 34.98 | 29 对（45.3%） |
| Llama 3.1：$b=5\times10^5$, $L=131072$ | 48.51 | 15 对（23.4%） |

**这张表本身就是一个结论**：把 base 从 $10^4$ 提到 $5\times10^5$ 而训练长度不变，等于把更多维度推进「转不满一圈」的区间（14→29 对）。表面看更糟，但配合把训练长度也拉到 128K，比例又回到 23%。所以 ABF 不是「让衰减变慢」这么简单，它是在重新分配「哪些维度负责相对、哪些负责绝对」——这与 Round §6 的结论一致（低频要足够慢才能当稳定的语义通道）。

### 2.7 直接外推为什么是灾难（PI §2.2，Fig. 2）

PI 的论证不走「衰减」而走**基函数**。把注意力分数看成 $s=m-n$ 的函数（PI Eq. 3）：

$$a(s) = \mathrm{Re}\Big[\sum_{j=0}^{d/2-1} h_j e^{\mathrm{i}s\theta_j}\Big],\qquad h_j = (q_{2j}+\mathrm{i}q_{2j+1})(k_{2j}-\mathrm{i}k_{2j+1})$$

（注意 $h_j$ 的定义与 RoFormer §3.4.3 的 $h$ 完全一致，PI 明说了这点。）

关键观察：三角函数族 $\{\phi_j(s)=e^{\mathrm{i}s\theta_j}\}$ 在 $d$ 足够大时是**万能逼近器**。所以对任意在 $[0,L]$ 上"看起来正常"的函数，总存在系数 $\{h_j\}$（也就是总存在 $q,k$）让它在 $[0,L]$ 内取值很小、在 $[0,L]$ 外取值巨大。Fig. 2 中间那张图（$d = 4096/32 = 128$，LLaMA-7B 设置）：拟合出的 $a(s)$ 在 $[0, 2048]$ 内大致落在 $[-1,1]$，出了这个区间能飙到 **8000 以上**。原文强调 "here we do not cherry pick at all: almost every learned curve from a set of randomly generated input points within $[0,L]$ has the extrapolation issue."

配套的实验数字（PI Table 1）：LLaMA 7B 训练窗口 2048，直接在 4096/8192/16384/32768 上评 PG-19，困惑度 $> 10^3$；作为对比，同样长度上 PI 微调后是 6.9x 量级。

**这一节和 §2.5 的关系值得在文章里点破**：RoPE 论文的长程衰减给人「距离远了自然就不重要」的印象，PI 直接说这个上界 vacuous——因为界里那个 $\max_j|h_j|$（内容项）可以任意大，而它恰恰是训练里被优化的对象。

### 2.8 PI：$m \mapsto mL/L'$，以及 600× 的来源（PI §2.3，Thm. 2.1，附录 A）

**做法（Eq. 4）：**

$$f'(x,m) = f\Big(x, \frac{mL}{L'}\Big)$$

即位置索引从 $[0,L')$ 压回 $[0,L)$。用 YaRN 的统一记号（Eq. 9）：$g(m)=m/s$，$h(\theta)=\theta$。**（补）** 因为 RoPE 里位置和频率永远以乘积 $m\theta_j$ 出现，$m\to m/s$ 与 $\theta_j \to \theta_j/s$ **完全等价**——HF 代码正是用后者实现的（`inv_freq /= factor`，见 §3.2），并且在注释里明说了这一点。这个等价是理解后面所有方法的钥匙：**PI 是「所有维度统一除以 $s$」，其他方法只是把这个"统一"换成"逐维不同"**。

**Thm. 2.1（插值上界）** 与其证明（附录 A Eq. 9–17）：

$$|a(s) - a_{\text{linear}}(s)| \le d\big(\max_j|h_j|\big)\frac{(s-s_1)(s_2-s)}{8\ln c}$$

其中 $a_{\text{linear}}$ 是相邻两个整数格点 $a(s_1), a(s_2)$ 的线性插值。证明四步：

1. 在 $s$ 处对 $a(s_1)$、$a(s_2)$ 做二阶 Taylor 展开（带 Lagrange 余项），消去一阶项得到
   $$a(s)-a_{\text{linear}}(s) = -\frac{(s-s_1)(s-s_2)}{2(s_1-s_2)}\big[a''(\xi_1)(s-s_1) - a''(\xi_2)(s-s_2)\big]$$
2. 界二阶导：$|a''(s)| \le \sum_j |h_j|\theta_j^2 \le (\max_j|h_j|)\sum_{j=0}^{d/2-1}c^{-4j/d} = (\max_j|h_j|)\frac{1}{1-c^{-4/d}}$（等比求和，$d/2\to\infty$ 的上界）。
3. 用 $c^x \le 1+x\ln c$（$x<0$，$c>1$）得 $\frac{1}{1-c^{-4/d}} \le \frac{d}{4\ln c}$，故 $|a''| \le M := (\max_j|h_j|)\frac{d}{4\ln c}$。
4. 代回，用 $(s-s_1)+(s_2-s)=s_2-s_1$，得 $|R(s)|\le \frac{M}{2}(s-s_1)(s_2-s)$。

**数值（Eq. 7）**：整数格点相邻时 $(s-s_1)(s_2-s)\le 1/4$，$c=10000$，故

$$|a(s)-a_{\text{linear}}(s)| \le \frac{d\max_j|h_j|}{32\ln c} = \frac{d\max_j|h_j|}{294.73}$$

（$32\ln 10000 = 294.73$，我算了一遍，对得上。）

**外推界（Eq. 8）** 引的正是 RoFormer §3.4.3：

$$|a(s)| \le \big(\max_j|h_j-h_{j+1}|\big)\sum_{k=0}^{d/2-1}|A_{k+1}(s)| \le 2\big(\max_j|h_j|\big)B(s),\quad A_k(s)=\sum_{j=0}^{k-1}e^{\mathrm{i}s\theta_j}$$

附录 B 数值检查：$B(s)/d$ 几乎总是 $>1$，很多地方 $\gg 1$。所以外推界至少是 $2d\max|h_j|$ 量级，插值界是 $d\max|h_j|/294.73$，比值 $\ge 2\times 294.73 \approx \mathbf{600\times}$（Eq. 7 下面那段）。

**PI 牺牲了什么。** 论文自己承认（§3.2）：在原始 2048 窗口内困惑度**变差** 0.01–0.05（Proof-pile），"expected since Position Interpolation forces position encodings in original context window to reside in a much narrower region"。YaRN §3.1 把这句话说得更狠：**PI 把所有维度等比拉伸，等于抹掉 RoPE 的高频成分**；用 PI 微调过的模型 $s$ 大约到 8 就开始退化。

### 2.9 NTK-aware：换 base（YaRN §3.1 + 附录 A.2 Eq. 16–22）

**动机（§3.1）。** 引 Tancik et al. 2020 的 Fourier Features / NTK 结论：如果输入维度低、嵌入缺高频成分，深网络学不动高频信息。RoPE 把 1 维的位置展开成 $d/2$ 个频率，本质上就是一个 1D Fourier Feature。PI 等比压缩把高频也压了，于是"高频信息丢失"。补救思路：**高频少插值、低频多插值**，把插值压力摊开。

**做法（Def. 3，Eq. 17–19）：** $g(m)=m$（位置不动），$h(\theta_j) = b'^{-2j/d}$，其中

$$b' = b\cdot s^{\frac{d}{d-2}}$$

**推导（附录 A.2 Eq. 21–22，论文给了，抄一遍）：** 想要的性质是「最低频维度被缩放得和线性插值一样多，最高频维度完全不动」。最后一个维度是 $j$ 对应原始索引 $d-2$（因为 RoPE 隔一个跳一个），要求它的波长与 scale $s$ 的线性插值一致：

$$b'^{\frac{d-2}{d}} = s\cdot b^{\frac{d-2}{d}} \;\Longrightarrow\; b' = b\cdot s^{\frac{d}{d-2}}$$

**（补）等价的逐维缩放。** 换 base 之后每一维的频率比是

$$\frac{\theta'_j}{\theta_j} = \Big(\frac{b}{b'}\Big)^{2j/d} = s^{-\frac{d}{d-2}\cdot\frac{2j}{d}} = s^{-\frac{2j}{d-2}}$$

也就是**第 $j$ 维的等效插值倍率是 $s_j = s^{2j/(d-2)}$**，从 $j=0$ 的 $1$（完全不插值 = 纯外推）几何式增长到 $j=d/2-1$ 的 $s$（完全插值 = 和 PI 一样）。我验算了 $d=128$、$s=8$：$j=0$ 比值 1.000，$j=32$ 比值 2.876，$j=50$ 比值 5.209，$j=63$ 比值 8.000。这个"几何插值曲线"就是 NTK-aware 与后面 by-parts 的分段折线的区别所在——**画在同一张图上是本文最该有的一张图**（见 §7）。

具体数字（$d=128$）：$s=8 \Rightarrow b' = 82{,}685$；$s=16\Rightarrow 167{,}199$；$s=32\Rightarrow 338{,}097$；$s=40 \Rightarrow 424{,}121$。

**保护了什么、牺牲了什么。**

- 保护：高频（局部相对顺序）几乎不动，所以**不微调直接用效果就不错**（YaRN Table 5：LLaMA 7B 不微调、$s=16$，在 2048/4096/8192/16384 上 PPL 5.23/5.02/5.22/6.85，而 PI 不微调是 $>10^2$）。
- 牺牲：它不是纯插值。$j$ 小的维度实际上被**外推**到了界外（"some dimensions are slightly extrapolated to out-of-bound values"，附录 A.2）。后果有两条：(a) **微调之后反而不如 PI**；(b) 理论 $s$ 不等于真实扩展倍率，实践中 $s$ 要设得比目标大。YaRN §3.1 还抱怨"最优 base 只能靠试"。
- Table 5 里 NTK-aware 微调 400 步、$s=16$：2048/4096/8192/16384/32768 → 4.39/3.92/3.73/3.21/**8.49**。最后一列的 8.49 就是"界外维度"的报应。

**与 ABF 的关系。** Code Llama 直接把 $b$ 设成 $10^6$、Llama 3 设成 $5\times10^5$，YaRN 脚注说这就是 NTK-aware 的手工版本（"RoPE adjusted base frequency, ABF"）。Xiong et al. §4.1 给的动机不一样（说是为了减小衰减），但操作完全相同。注意 Xiong 的 Fig. 4 明确标注 "assuming keys and queries are all-ones vectors"——这个假设正是 Round §3 攻击的对象（见 §5 误解 2）。

### 2.10 NTK-by-parts：按 $r=L/\lambda$ 分三段（YaRN §3.2 Eq. 10–13）

**动机。** §2.6 的观察给出了明确的分类标准，不必像 NTK-aware 那样用一条几何曲线糊弄过去：

> - 若 $\lambda \ll L$：**不插值**（这些维度只承载相对信息，是模型分辨近邻顺序的依据，动了就坏）。
> - 若 $\lambda \ge L$：**只插值、不外推**（这些维度承载绝对信息，外推必然分布外）。
> - 中间：两者混合。

**做法。** 引入两个阈值 $\alpha, \beta$（按圈数 $r$ 定），ramp 函数（Eq. 11）：

$$\gamma(r) = \begin{cases}0, & r<\alpha\\ 1, & r>\beta\\ \dfrac{r-\alpha}{\beta-\alpha}, & \text{otherwise}\end{cases}$$

**Def. 1（Eq. 12–13）：** $g(m)=m$，

$$h(\theta_j) = \big(1-\gamma(r(j))\big)\frac{\theta_j}{s} + \gamma(r(j))\,\theta_j$$

读法：$\gamma=1$（圈数多、高频）→ 保留原频率（外推）；$\gamma=0$（圈数少、低频）→ 频率除以 $s$（等价于位置除以 $s$，纯 PI）；中间线性混合。

**LLaMA 家族的推荐值：$\alpha=1$、$\beta=32$**（§3.2 末）。$\alpha=1$ 对应 $\lambda=L$，**正是 §2.6 算的那个分界维度**——这不是巧合，by-parts 的整个设计就是围着"转不满一圈"这条线做的。$\beta=32$ 对应 $\lambda=L/32$。

**（补）分界维度的闭式。** 由 $r(j)=L/(2\pi b^{2j/d})= r$ 解出

$$j(r) = \frac{d\,\ln\!\big(L/(2\pi r)\big)}{2\ln b}$$

这正是代码里的 `find_correction_dim`（见 §3.4）。验算：$d=128,b=10^4,L=2048$，$r=1$ → $j=40.21$，与我在 §2.6 算的 LLaMA-1 分界 $j^*=40.21$ 完全一致；$r=32$ → $j=16.13$。所以 LLaMA-1 上 by-parts 的三段是：$j\le16$ 原样、$16<j<41$ ramp、$j\ge41$ 除以 $s$。Llama 2（$L=4096$）：$j\le20$ / $20<j<46$ / $j\ge46$。

**保护了什么、牺牲了什么。** 保护了两头（高频的局部顺序 + 低频的分布内），牺牲的是多了两个要调的超参 $\alpha,\beta$（论文明说 "should be tuned on a case-by-case basis"）。效果（Table 5，LLaMA 7B 微调 400 步 $s=16$）：4.14/3.75/3.62/3.12/2.81，比 PI（5.70/4.95/4.64/3.97/3.57）和 NTK-aware 都好，且没有 NTK-aware 在 32768 处的爆点。但**不微调**时 by-parts 反而炸（Table 5：6.04/7.54/>10¹/…），要配 Dynamic scaling 才稳（4.05/3.71/4.11/5.79/>10¹）。

### 2.11 YaRN 的温度项（YaRN §3.3 Eq. 14–15，附录 A.3）

**做法（Eq. 14）：** softmax 前给 logits 乘 $1/t$：

$$\mathrm{softmax}\Big(\frac{q_m^\top k_n}{t\sqrt{|D|}}\Big)$$

**为什么这么做是"免费"的（Eq. 14 下一段，这一点很漂亮）：** RoPE 把 $q,k$ 都乘上模长为 1 的旋转，所以只要把**旋转矩阵本身**乘以常数 $\sqrt{1/t}$，$q$ 和 $k$ 各拿一个 $\sqrt{1/t}$，内积就自动带上 $1/t$。于是"改注意力温度"变成"改预先算好的 cos/sin 表"，**推理和训练都零开销，也不用碰 attention kernel**（因此和 FlashAttention-2 直接兼容）。HF 代码里这就是 `attention_factor`，乘在 `cos`/`sin` 上（见 §3.1、§3.4）。

**经验公式（Eq. 15）：**

$$\sqrt{1/t} = 0.1\ln(s) + 1$$

**这是拟合出来的，不是推出来的**——论文原话：「The equation above is found by fitting $\sqrt{1/t}$ at the lowest perplexity against the scale extension by various factors $s$ using the "NTK-by-parts" method on LLaMA 7b, 13b, 33b and 65b models without fine-tuning.」写文章时必须原样交代，不要包装成理论结果。论文对**为什么**只给了一句 "the property of increased entropy"（§3.3 末），没有展开。

**（补）我能给出的机制性说法**，要标明是补的：$1/t > 1$ 等于把 logits 放大，softmax 变尖、熵下降。为什么外推时需要变尖？因为注意力分布的熵随可见 token 数增长——粗略地，若把 logits 看成均值 $\mu$、方差 $\sigma^2$ 的随机变量，$N$ 个 key 的 softmax 输出熵大致随 $\ln N$ 增长（在 $\sigma$ 固定时），上下文从 $L$ 扩到 $L'=sL$ 就多了 $\ln s$ 的熵。要把熵拉回去，需要把 logits 尺度乘一个随 $\ln s$ 增长的因子——**这正好解释了公式里为什么是 $\ln s$ 而不是 $s$**，而 $0.1$ 和 $+1$ 两个常数是拟合的。这个说法是启发式的，论文没给，写进文章时要标清楚。

**证据（附录 A.3）：** 固定 $s=8$，在 896 篇 16k-token 的 RedPajama 文档上扫 $1/\sqrt{t}$，推荐值 $0.1\ln 8+1\approx 1.208$（Eq. 23）落在困惑度最低处；Fig. 5 把文档切成 2048 的段，画各段相对 $t=1$ 的困惑度变化百分比（Eq. 24），显示**最优 $t$ 在不同样本、不同位置段上基本一致**，Fig. 6 给出 896 个样本在 8 个位置段上最优 $1/\sqrt{t}$ 的直方图。这就是论文说 $t$ 有一定 "universality" 的依据。

**Def. 2：YaRN = NTK-by-parts + 这个温度。** 数值（$d$ 无关）：$s=8\Rightarrow \sqrt{1/t}=1.2079$（$1/t=1.459$）；$s=16\Rightarrow 1.2773$（$1.631$）；$s=32\Rightarrow 1.3466$（$1.813$）；$s=40\Rightarrow 1.3689$（$1.874$，DeepSeek-V3 用的就是这个）。

### 2.12 Dynamic Scaling（YaRN §3.4）

两种用法：(1) 固定 $s=L'/L$；(2) 每次前向按当前序列长度取 $s=\max(1, l'/L)$。后者叫 Dynamic Scaling，配 NTK-aware 叫 "Dynamic NTK"。好处是在 $l' < L$ 时不损失短上下文性能、超过 $L'$ 时优雅退化而不是断崖。

**一个工程坑（§3.4 末，值得写进文章）：** 用 KV cache 时，**必须缓存加 RoPE 之前的 k**，因为 $s$ 一变，所有历史 token 的 RoPE 都变了。缓存旋转后的 k 会静默出错。

### 2.13 Llama 3 的 rope scaling：分段版 NTK-by-parts（对着 `_compute_llama3_parameters` 讲）

**先厘清一件事**：Llama 3 论文（arXiv 2407.21783）**只**说了两件事：Table 3 里 `RoPE (θ = 500,000)`，以及 §3.4.2 分 6 个阶段从 8K 扩到 128K、用了约 800B token。论文里**没有** `low_freq_factor` / `high_freq_factor`——这套参数只存在于 Llama 3.1 的 `config.json` 和参考实现里，HF 把它实现成 `rope_type: "llama3"`。写文章引用时不要把它算到论文头上。

**代码里的做法（`modeling_rope_utils.py:_compute_llama3_parameters`）：**

```python
low_freq_wavelen  = old_context_len / low_freq_factor      # 8192 / 1 = 8192
high_freq_wavelen = old_context_len / high_freq_factor     # 8192 / 4 = 2048
wavelen = 2 * math.pi / inv_freq
inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
smoothed_inv_freq = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
```

原始实现的默认值（代码注释直接标了）：`factor=8`，`low_freq_factor=1`，`high_freq_factor=4`，`original_max_position_embeddings=8192`。

**它就是 NTK-by-parts，只是换了个变量名（补，逐项对上）：**

- `old_context_len / wavelen` $= L/\lambda_j = r(j)$，正是 YaRN Eq. 10 的圈数。
- `smooth_factor` $=\dfrac{r-\text{low\_freq\_factor}}{\text{high\_freq\_factor}-\text{low\_freq\_factor}} = \dfrac{r-\alpha}{\beta-\alpha}$，正是 YaRN Eq. 11 的 ramp，且 **$\alpha = $ `low_freq_factor` $=1$、$\beta=$ `high_freq_factor` $=4$**。
- `smoothed_inv_freq` $=(1-\gamma)\theta/s + \gamma\theta$，与 YaRN Eq. 13 **逐字符相同**。
- 差别只有两处：(1) YaRN 对 LLaMA 推荐 $(\alpha,\beta)=(1,32)$，Llama 3.1 用 $(1,4)$——**ramp 区间窄得多**；(2) Llama 3.1 **不带温度**（代码里 `attention_factor = 1.0`，注释写 "Unused in this type of RoPE"），YaRN 带。

**分段结果（我按 $d=128$、$b=5\times10^5$、$L_{\text{old}}=8192$ 算的）：**

| $j$ 区间 | $\lambda_j$ | 处理 |
|---|---|---|
| $0 \le j \le 28$ | $6.3 \dots 1956$ | $\lambda<2048$，**原样保留**（纯外推） |
| $29 \le j \le 34$ | $2402 \dots 6695$ | ramp，$\gamma$ 从 0.804 降到 0.075 |
| $35 \le j \le 63$ | $8219 \dots 2.56\times10^6$ | $\lambda>8192$，**除以 8**（纯 PI） |

即 29 对不动、6 对过渡、29 对全插值。对照 YaRN $(\alpha,\beta)=(1,32)$ 在同样设置下 ramp 区间会宽得多（$r=32$ 对应 $j\approx 17.5$，即 $j$ 从 ~18 一直 ramp 到 ~35）。**为什么 Llama 3.1 敢用窄 ramp**：它的 base 已经是 $5\times10^5$，高频段本来就比 $10^4$ 慢，"需要保护的相对信息维度"占比不同；而且它是**预训练里就分 6 阶段扩**（论文 §3.4.2），不是事后打补丁。这两点值得在文章里对照说。

### 2.14 统一映射表：四种方法就是四种 $(g,h)$

YaRN Eq. (7) 的统一框架：$f'_W(x_m,m,\theta) = f_W\big(x_m,\, g(m),\, h(\theta)\big)$。

| 方法 | $g(m)$ | $h(\theta_j)$ | 等效逐维插值倍率 $s_j := \theta_j/h(\theta_j)$ | 温度 | 出处 |
|---|---|---|---|---|---|
| 原始 RoPE | $m$ | $\theta_j = b^{-2j/d}$ | $1$ | 1 | RoFormer Eq. 15 |
| PI | $m/s$ | $\theta_j$ | $s$（所有维度相同） | 1 | PI Eq. 4；YaRN Eq. 9 |
| ABF / NTK-aware | $m$ | $b'^{-2j/d}$，$b'=b\,s^{d/(d-2)}$ | $s^{2j/(d-2)}$，从 1 几何增到 $s$ | 1 | YaRN Def. 3 Eq. 17–19 |
| NTK-by-parts | $m$ | $\big(1-\gamma(r_j)\big)\theta_j/s + \gamma(r_j)\theta_j$，$r_j=L/\lambda_j$ | $\big[(1-\gamma)/s+\gamma\big]^{-1}$，分三段折线 | 1 | YaRN Def. 1 Eq. 11–13 |
| YaRN | 同 by-parts | 同 by-parts | 同 by-parts | $\sqrt{1/t}=0.1\ln s+1$ | YaRN Def. 2 Eq. 15 |
| Llama 3.1 | $m$ | 同 by-parts，$\alpha=$`low_freq_factor`$=1$，$\beta=$`high_freq_factor`$=4$ | 同 by-parts | 1 | `_compute_llama3_parameters` |
| Dynamic NTK | $m$ | NTK-aware，但 $s$ 每步按 $\max(1,l'/L)$ 重算 | 随长度变 | 1 | YaRN §3.4；`_compute_dynamic_ntk_parameters` |

「等效逐维插值倍率」这一列是我加的（**补**），用来把四种方法画进同一张图：横轴 $j$（或 $\log\lambda_j$），纵轴 $s_j$，PI 是水平线 $s$，NTK-aware 是指数曲线 $s^{2j/(d-2)}$，by-parts / Llama 3 是三段折线，原始 RoPE 是水平线 1。**这是本文第一张该画的图。**

### 2.15 ALiBi：把位置塞进 logits 的线性偏置（ALiBi §3）

**做法（§3）：** 不加任何 position embedding，只在 $qk^\top$ 之后加一个静态、不学习的偏置：

$$\mathrm{softmax}\big(q_iK^\top + m\cdot[-(i-1), \dots, -2, -1, 0]\big)$$

$m$ 是**每个头一个的固定斜率**。8 头时用几何数列 $\tfrac{1}{2^1},\tfrac{1}{2^2},\dots,\tfrac{1}{2^8}$；16 头时对相邻两项取几何平均插值，得到首项 $2^{-0.5}$、公比 $2^{-0.5}$ 的数列；一般 $n$ 头时是首项和公比都为 $2^{-8/n}$ 的几何数列。脚注 10 说 ALiBi 的偏置**不乘** $1/\sqrt{d_k}$。

**几个细节论文明说了、容易被漏掉的：**

- 斜率是**试出来的**（"A brief manual exploration of around ten slope sets"），不是推出来的。主要经验是斜率要落在 $(0,1)$、越靠近 0 越密。作者试过让斜率可学习，**外推效果反而不好**，还慢 3%。
- 位置信息**每层都加**、只加在 q/k 不加在 v（和 T5 bias、RoPE 一致）。
- 归纳偏置是**近因偏好**：距离越远惩罚越大，不同头以不同速率惩罚。

**外推数字（Table 2，WikiText-103，$L=512$ 训练）：** $L_{valid}=15512$ 时，sinusoidal PPL **406.01**、rotary **79.25**、T5 bias **OOM**、ALiBi **18.31**。同表 $L_{valid}=512$ 时四者分别是 20.05 / 20.07 / 19.65 / 19.73——**没有外推时 ALiBi 并不比 rotary 好**。

**1.3B 规模（§4.2）：** ALiBi 训 $L=1024$、评 $L_{valid}=2048$，比训 $L=2048$ 的 sinusoidal **好 0.09 PPL**，同时快 11%、省 11% 显存（§1；§4.2 说 $L=512$ vs $L=1024$ 那组省 1.6 GB、快 7%）。ALiBi 相对同长度 sinusoidal 的额外显存是 **0–0.7%**（§1）；实测在 1024 和 3072 输入长度上多用 100MB（§2 脚注附近）。

**但是（附录 B.2，这条是文章里最该讲的）：** 作者自己做了个诚实的对照——用 stride $S=1$ 的滑窗评测（让每个预测都拿到模型能用的最大上下文），此时 ALiBi 的困惑度**随 $L_{valid}$ 增长基本持平**，而不是继续下降。结论：**ALiBi 在 $L_{valid}>L$ 时困惑度改善，主要不是因为它用上了更长的上下文，而是因为更长的输入段减轻了 "early token curse"**（每段开头的 token 缺少左上下文）。原文：「our analysis reveals that when $L_{valid} > L$, ALiBi might not be using contexts longer than the ones it was trained on.」

### 2.16 NoPE：因果 decoder 不加位置编码为什么也能学到位置（NoPE §5，附录 C）

**Thm. 1（绝对位置，附录 C.1 完整构造）。** 输入 $x=[\texttt{<bos>}, x_1,\dots,x_T]$，则第一层就能把绝对位置 $[1,\dots,T+1]$ 写进隐状态。构造只用一个头的三个维度：

1. 词嵌入矩阵 $W_E$ 造成：**第 1 维恒为 1**（所有 token），**第 2 维当且仅当是 `<bos>` 时为 1**，第 3 维置 0（Eq. 17）。
2. $W_K$ 只读第 1 维 → **所有 key 向量完全相同**（都是全 1，Eq. 22）。$W_V$ 只读第 2 维 → **只有 `<bos>` 的 value 第 1 维是 1**，其余全 0（Eq. 26）。$W_Q$ 任意。
3. 于是位置 $t$ 的注意力 logits 是 $[\alpha^*,\alpha^*,\dots,\alpha^*]$（$t$ 个相同值），softmax 给出**均匀分布 $(1/t,\dots,1/t)$**（Eq. 25）——**这里用到了因果掩码**：query 只能看 $\le t$ 的位置，所以分母里恰好是 $t$ 项。
4. 加权求和只有 `<bos>` 那项非零，输出是 $1/t$；$W_O$ 把它写到第 3 维（Eq. 27）。
5. FFN（ReLU MLP，万能逼近）从 $1/t$ 还原出 $t$。

**要点：位置信息来自「softmax 的分母数了几个 token」，而这个计数只有因果掩码才提供。** 论文明确点出两个前提：causal mask，以及一个可当锚点的 `<bos>`（原文补充说实践中 instruction 前缀可以当锚点）。

**Thm. 2（相对位置，附录 C.2）。** 假设第 1 层已把绝对位置写进第 3 维，且后续层不覆盖它。构造 $W_Q$ 使 $q_t = [1, -t, q_3,\dots]$，$W_K$ 使 $k_i=[i, 1, k_3,\dots]$（Eq. 28–31），则

$$\langle q_t, k_i\rangle = i - t + \underbrace{\textstyle\sum_{l\ge3} q_lk_l}_{f_{cnt}} = f_{cnt}(q_t,k_i) + f_{rel}(t-i)$$

即 $l\ge 2$ 的任何一层都能实现相对位置编码（Eq. 1）。

**实证（§5.2）：** 用 JSD 度量注意力分布的头间最小距离（Eq. 2），在 SCAN 上比较 NoPE 与各种 PE 训出来的模型，结果 NoPE 的注意力模式**最接近 T5 的 relative bias**，而不是 APE。也就是说 SGD 在两个可能性里选了相对的那个。

**性能结论（§4）：** 在一组推理/数学的 length generalization 任务上，NoPE $\ge$ T5 relative bias > ALiBi > {APE, Rotary}。论文特别指出 **Rotary 的表现更像 APE 而不像相对方案**，并且 ALiBi 在多数情况下不如 T5 bias。NoPE 的额外好处是零计算开销（引 Press et al. 说 T5 bias 能让训练/推理慢近一倍）。

### 2.17 频率的分工：高频做位置、低频做语义（Round §3–§6）

这是目前对 RoPE"到底在干什么"最细的机制性研究，对象是 Gemma 7B（$d=256$，即 128 个频率块）。

**(a) 长程衰减不成立（§3）。**
- Prop. 3.1：给定任意 query $q$ 和任意相对距离 $r$，都能找到 key $k$ 使 softmax 在距离 $r$ 处取最大。也就是 RoPE 提供的是「可以精确对准任意相对距离」的能力，不是「距离远就衰减」。
- Prop. 3.2：若 $q,k\sim N(0,I)$ 独立，则 $\mathbb{E}[q^\top R_r k]=0$，**与 $r$ 无关**。Fig. 2 的合成实验：全 1 向量时确有衰减，高斯向量时没有。
- 论文脚注 5 一针见血：Su et al. 问的是"已经对齐的 q/k 随距离怎么变"，但忽略了"原本不对齐的 q/k 的内积可以随距离**增大**"。

**(b) 频率使用的度量（§4）。** 由 Cauchy–Schwarz，第 $k$ 个频率块对 logits 的贡献被 $\lVert q^{(k)}\rVert\lVert k^{(k)}\rVert$ 上界。于是画每层/每头各频率块的平均 2-范数。结论：**Gemma 7B 把绝大部分范数分配给最低频**，且首尾两层有明显的高频使用。作为对照，value 向量没有这种分布（附录 E.2 Fig. 14）——说明这是 RoPE 造成的压力：中高频块"没用"，训练就把它们的范数压到 0，而 value 不被旋转所以没有这种压力。

**(c) 高频 = positional head（§5）。** Def. 5.1 定义 diagonal / previous-token 注意力模式（$\alpha_{i,i}>1-\epsilon$ / $\alpha_{i,i-1}>1-\epsilon$）。**Prop. 5.2：NoPE 做不到**（反例用 token 重复构造）。**Thm. 5.3：RoPE 做得到**——构造是令 $q=k$（对角情形），则 $\langle q_i, R_{j-i}k_j\rangle$ 在 $j=i$ 时最大；偏离得多快取决于旋转把 q/k 错开的速度，**最高频最快**（$g_1$ 一个 token 就错开 1 弧度，$g_{d/2}\approx 1/10000$ 要 10000 个 token）。Gemma 7B 第一层的 Head 5（纯对角）和 Head 8（previous-token）正是这个构造。

**(d) 低频 = semantic head（§6）。** 低频对相对距离最不敏感，所以适合做"与位置无关的语义匹配"。但 **Thm. 6.1**：无理旋转在长序列上是稠密的，给定足够长的 $N$，总存在某个相对距离让这个"语义通道"错误地对齐，所以低频语义通道在长上下文下**不鲁棒**。这给了 base 增大的一个新解释：$b=10^4$、上下文 128k 时最低频要转 $128000/(2\pi\cdot 10^4)\approx 2.04$ 圈，足以把语义信息破坏掉；提到 $5\times10^5$ 就转不满一圈。

**(e) p-RoPE（§6.1）。** 干脆把最低的 $1-p$ 比例频率的旋转**去掉**（那部分变成 NoPE），$p=1$ 是 RoPE、$p=0$ 是 NoPE。Gemma 2B 从头训（8k 上下文，$\theta=10^4$），验证集困惑度 Table 2：

| 编码 | Wiki | FlanV2 |
|---|---|---|
| NoPE | 4.8594 | 6.6429 |
| RoPE $\theta=10$k | 4.4627 | 6.4429 |
| RoPE $\theta=500$k | 4.4485 | 6.4593 |
| 0.75-RoPE**reversed**（去掉最高频） | 4.4592 | 6.4683 |
| 0.25-RoPE | 4.5302 | 6.5111 |
| **0.75-RoPE** | **4.4414** | **6.4422** |

即去掉 25% 最低频**不但不掉、还略好**，去掉最高频则不如。论文自己承认 8k 上下文不够长，没资源验大上下文。

**Table 1 的三行小结**（论文自己的表述）：NoPE 有语义、无位置；RoPE 有位置、无（鲁棒的）语义；p-RoPE 两者都有。

### 2.18 线性注意力 / SSM 里位置由衰减项承担（接口，不展开）

RoPE 的打分可以写成 $s_{t,i}=q_t^\top\big(\prod_{j=i+1}^{t}R^{-1}\big)k_i$；KDA / GDN / Mamba2 这类线性递推的读出是 $q_t^\top\big(\prod_j T_j\big)k_i$，形状相同，只是固定正交的 $R$ 换成了数据相关、可收缩的转移矩阵 $T_j$。这一段**已经在 `kimi-k3-01-kda-recurrence.mdx` 的「转移矩阵的累乘就是位置编码」一节完整写过**（包括并排对比的三处差别：固定 vs 数据相关、正交 vs 收缩、多频率 vs 逐通道门），本文只需引用并说明接口，见 §6。

## 3. 代码落点

仓库：huggingface/transformers，commit `f62dc9bf2c90353b442a56e74391fbb8c689b55e`（2026-09-04），本地路径 scratchpad `transformers/`。

### 3.1 基础 RoPE：`inv_freq` 与 `apply_rotary_pos_emb`

`src/transformers/models/llama/modeling_llama.py`，`LlamaRotaryEmbedding.compute_default_rope_parameters`（91–108 行）与 `forward`（111–127 行）、`rotate_half`（130–134）、`apply_rotary_pos_emb`（138–160）：

```python
    @staticmethod
    def compute_default_rope_parameters(config, device=None, **kwargs):
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)...
        position_ids_expanded = position_ids[:, None, :].float()
        with maybe_autocast(device_type=device_type, enabled=False):     # 强制 fp32
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim); sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

四个值得讲的点：

1. **配对约定和论文不一样。** RoFormer Eq. (34) 配的是相邻两维 $(x_1,x_2),(x_3,x_4),\dots$；这里 `rotate_half` 配的是 $(x_j, x_{j+d/2})$，靠 `emb = cat((freqs, freqs), -1)` 让第 $j$ 维和第 $j+d/2$ 维共用同一个 $\theta_j$。两者在数学上等价（差一个固定的维度置换，可以被 $W_q,W_k$ 吸收），但**权重不可互换**——这是 GPT-NeoX 风格 vs GPT-J 风格的老坑，跨框架转换模型时必须对齐。DeepSeek 用的是交错（interleaved）约定，HF 为此专门写了 `apply_rotary_pos_emb_interleave`（`models/deepseek_v3/modeling_deepseek_v3.py:322`），注释说得很直白：「DeepSeek lays the rotary dimensions out in interleaved pairs `(x0, x1), (x2, x3), ...` ... the output is bit-identical to the de-interleaved `rotate_half` formulation」（注意它**输入**按交错读、**输出**写成半分层布局）。
2. **cos/sin 强制在 fp32 里算**（`maybe_autocast(enabled=False)`），最后才转回 `x.dtype`。长上下文时 $m\theta_j$ 会很大，bf16 算三角函数精度不够。
3. **`attention_scaling` 就是 YaRN 的 $\sqrt{1/t}$**，直接乘在 cos/sin 上——正是 YaRN §3.3 说的 "length scaling trick"，所以 attention kernel 一行都不用改。
4. `@dynamic_rope_update` 装饰器（`modeling_rope_utils.py:34`）负责 dynamic / longrope 在 forward 里按 `seq_len` 重算 `inv_freq`，并在序列缩回原长度时恢复 `original_inv_freq`。

### 3.2 PI = `rope_type: "linear"`（`modeling_rope_utils.py:_compute_linear_scaling_rope_parameters`，133–190 行）

```python
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(...) / dim))
    # Then applies linear scaling to the frequencies.
    # NOTE: originally, scaling was applied to the position_ids. However, we get `embs = inv_freq @ position_ids`, so
    # applying scaling to the inverse frequencies is equivalent.
    inv_freq /= factor
    return inv_freq, attention_factor        # attention_factor = 1.0
```

那条注释就是 §2.8 里"$m\to m/s$ 等价于 $\theta\to\theta/s$"的代码版本。docstring 还挂着 "Credits to the Reddit user /u/kaiokendev"——PI 论文 §1 也承认 SuperHOT 博文是并行工作。

### 3.3 NTK-aware / Dynamic NTK（`_compute_dynamic_ntk_parameters`，269–343 行）

```python
    if seq_len is None:
        seq_len = config.max_position_embeddings
    else:
        seq_len = max(seq_len, config.max_position_embeddings)
    base = base * ((factor * seq_len / config.max_position_embeddings) - (factor - 1)) ** (dim / (dim - 2))
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(...) / dim))
```

指数 `dim / (dim - 2)` 正是 YaRN Eq. (22) 的 $d/(d-2)$。括号里的 $\big(\text{factor}\cdot l'/L\big) - (\text{factor}-1)$ 是 Dynamic Scaling 的等效 scale：$l'=L$ 时它等于 1（不缩放），随 $l'$ 线性增长。docstring 归功给 "/u/bloc97 and /u/emozilla"，和 YaRN 引的两个 reddit 出处一致。**注意 `factor` 在这里的语义并不直观**（见 §8 待确认 1）。

### 3.4 YaRN（`_compute_yarn_parameters`，345–484 行）

```python
    def get_mscale(scale, mscale=1):
        if scale <= 1: return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0
    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = get_mscale(factor)

    beta_fast = rope_parameters_dict.get("beta_fast") or 32
    beta_slow = rope_parameters_dict.get("beta_slow") or 1

    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))
    def find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings, truncate):
        low = find_correction_dim(low_rot, ...); high = find_correction_dim(high_rot, ...)
        if truncate: low = math.floor(low); high = math.ceil(high)
        return max(low, 0), min(high, dim - 1)
    def linear_ramp_factor(min, max, dim):
        if min == max: max += 0.001
        return torch.clamp((torch.arange(dim, dtype=torch.float32) - min) / (max - min), 0, 1)

    pos_freqs = base ** (torch.arange(0, dim, 2).to(...) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_max_position_embeddings, truncate)
    inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, dim // 2)
    inv_freq = (inv_freq_interpolation * (1 - inv_freq_extrapolation_factor)
                + inv_freq_extrapolation * inv_freq_extrapolation_factor)
    return inv_freq, attention_factor
```

**逐行对上论文：**

- `get_mscale` 就是 YaRN Eq. (15) $\sqrt{1/t}=0.1\ln s+1$，返回值当 `attention_factor` 乘到 cos/sin 上（§3.1），$q,k$ 各拿一份，logits 就带上 $1/t$。`mscale`/`mscale_all_dim` 的比值形式是 DeepSeek 的扩展（MLA 里 rope 维和 nope 维要区别对待）。
- **`find_correction_dim` 就是我在 §2.10 补的 $j(r)=\dfrac{d\ln(L/2\pi r)}{2\ln b}$**。验算：$d=128$、$b=10^4$、$L=2048$，`beta_slow=1` → 40.210，与 §2.6 表里 LLaMA-1 的 $j^*=40.21$ **完全相同**。所以这个函数返回的是**频率对的下标 $j$**（0..d/2-1），不是原始维度下标——虽然名字叫 `..._dim` 而且 `find_correction_range` 把上界 clamp 到 `dim - 1`（127）而不是 `dim//2 - 1`（63）。典型设置下 `high` 只有 40 左右，clamp 不生效，所以是无害的不一致，但读代码时别被名字带偏（DeepSeek 官方实现是同样的写法，见 §3.6）。
- `beta_fast=32` / `beta_slow=1` 就是论文的 $\beta=32$ / $\alpha=1$。**名字反直觉**：`beta_fast` 是"快频率"那一端的阈值（圈数多 = 高频），对应论文的 $\beta$；`beta_slow` 对应 $\alpha$。
- `inv_freq_extrapolation_factor = 1 - ramp` 就是论文的 $\gamma$：$j<$`low`（高频）时 ramp$=0$ → $\gamma=1$ → 取 `inv_freq_extrapolation`（原频率）；$j>$`high`（低频）→ $\gamma=0$ → 取 `inv_freq_interpolation`（$\theta/s$）。与 Eq. (13) 逐项对上。
- `factor` 为 `None` 时用 `max_position_embeddings / original_max_position_embeddings` 推出来（代码注释点名 DeepSeek-V3）。

### 3.5 Llama 3.1（`_compute_llama3_parameters`，580–662 行）

代码见 §2.13，那里已逐项对上 YaRN Eq. (11)(13)。补两点：`attention_factor = 1.0`（**不带温度**，与 YaRN 的区别之一）；`original_max_position_embeddings` 在这里是"扩展前"的 8192，不是模型的 `max_position_embeddings`。

`ROPE_INIT_FUNCTIONS`（668–675 行）目前注册了 `linear` / `dynamic` / `yarn` / `longrope` / `llama3` / `proportional` 六种；`default` 不在表里，走各模型 rotary 类的静态方法（见 §1 的注）。

### 3.6 DeepSeek-V3 官方推理实现里的 YaRN（本地 `attn/modeling_deepseek_v3.py`）

```python
class ModelArgs:
    qk_rope_head_dim: int = 64
    original_seq_len: int = 4096
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.

def precompute_freqs_cis(args) -> torch.Tensor:
    dim = args.qk_rope_head_dim            # 64，只有 rope 那一半参与
    ...
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if seqlen > args.original_seq_len:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, args.original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)      # 复数形式，交错配对

class MLA(nn.Module):
    def __init__(self, args):
        ...
        self.softmax_scale = self.qk_head_dim ** -0.5
        if args.max_seq_len > args.original_seq_len:
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale
```

三个可以直接引用的点：

1. **温度是平方进 `softmax_scale` 的**：`mscale * mscale` $=(0.1\ln s+1)^2 = 1/t$。这是 YaRN Eq. (14)(15) 最直白的实现——HF 那边是把 $\sqrt{1/t}$ 乘进 cos/sin 让 $q,k$ 各拿一半，DeepSeek 这边是直接把 $1/t$ 乘进 `softmax_scale`。**两者等价**，是同一个公式的两种落地。$s=40$ → $\sqrt{1/t}=1.3689$，$1/t=1.8739$。
2. `dim = qk_rope_head_dim = 64`：MLA 只有 64 维带 RoPE，另外 448/512 维不带。所以 YaRN 的所有波长计算是在 **64 维**上做的，不是 head_dim 全长。
3. 频率用 `torch.polar` 存成复数、`apply_rotary_emb` 走交错配对，与 §3.1 说的第 1 点呼应。

## 4. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 波长几何级数 $2\pi \to 10000\cdot2\pi$ | 正弦编码，$b=10000$ | Vaswani §3.5 |
| learned PE vs sinusoidal：PPL 4.92 vs 4.92、BLEU 25.7 vs 25.8 | Transformer base，EN-DE newstest2013 | Vaswani Table 3 row (E) |
| $j^*=49.84$，14/64 对（21.9%）$\lambda>L$ | $d=128$、$b=10^4$、$L=8192$ | **我算的（补）**，公式来自 YaRN Eq. 8/10 |
| 23/64 对（35.9%）$\lambda>L$ | $d=128$、$b=10^4$、$L=2048$（LLaMA-1） | 同上 |
| 29/64 对（45.3%）$\lambda>L$ | $d=128$、$b=5\times10^5$、$L=8192$（Llama 3） | 同上 |
| 15/64 对（23.4%）$\lambda>L$ | $d=128$、$b=5\times10^5$、$L=131072$（Llama 3.1） | 同上 |
| 长程衰减上界从 ~20 降到 ~8 | 相对距离 50→250，$\theta_i=10000^{-2i/d}$；**画图观察不是证明** | RoFormer Fig. 2 + §3.4.3 末句 |
| 拟合的 $a(s)$ 在 $[0,2048]$ 内约 $[-1,1]$，界外飙到 $>8000$ | $d=4096/32=128$（LLaMA-7B 设置），随机点最小二乘拟合 | PI Fig. 2 中图 |
| 插值界 $\le d\max_j|h_j|/294.73$ | $c=10000$，相邻整数格点（$(s-s_1)(s_2-s)\le1/4$） | PI Eq. 7（$32\ln 10^4=294.73$，已验算） |
| 插值界比外推界小 $\ge$ **600×** | 同上，外推界 $\ge 2d\max_j|h_j|$（$B(s)/d>1$ 数值验证） | PI Eq. 7–8 + 附录 B Fig. 5 |
| 直接外推 PPL $>10^3$ | LLaMA 7B、$L=2048$，PG-19 与 Proof-pile，评 4096–32768，滑窗 $S=256$ | PI Table 1/2 第一行 |
| PI 后 7B 在 16384 上 PPL 6.83（vs 2048 上 7.20） | LLaMA 7B → 16384，微调 1000 步，PG-19 | PI Table 1 |
| PI 在原窗口 2048 上退化 0.01–0.05 | Proof-pile，所有 PI 模型 | PI §3.2 |
| PI 微调 200 步即达到目标有效上下文 $k_{max}=L'$；直接微调 10000 步只从 2048 涨到 2560 | passkey retrieval，成功率 $\ge$20%，7B/33B，$L'$ 到 32768 | PI Table 4 + §3.3 |
| PI 微调超参：7B/13B lr $2\times10^{-5}$，33B/65B lr $10^{-5}$；扩到 8192 用 32×A100 + global batch 64，其余 128×A100 + batch 128；PI 1000 步 / 直接微调 10000 步 | Pile 语料，FSDP + FlashAttention | PI §3.1 |
| NTK-aware $b'$：$s=8\to82{,}685$；$s=16\to167{,}199$；$s=32\to338{,}097$；$s=40\to424{,}121$ | $d=128$，$b'=b\,s^{d/(d-2)}$ | **我算的（补）**，公式 YaRN Eq. 22 |
| NTK-aware 等效逐维倍率 $s^{2j/(d-2)}$：$j$=0/32/50/63 → 1.00/2.88/5.21/8.00 | $d=128$、$s=8$ | **我算的（补）** |
| YaRN 温度：$s$=8/16/32/40 → $\sqrt{1/t}$=1.2079/1.2773/1.3466/1.3689 | Eq. 15 $0.1\ln s+1$，LLaMA/Llama 2 家族拟合 | YaRN Eq. 15/23，数值我算的 |
| 消融（LLaMA 7B，$s=16$，微调 400 步，Proof-pile 滑窗 $S=256$）在 2048/4096/8192/16384/32768：PI 5.70/4.95/4.64/3.97/3.57；NTK-aware 4.39/3.92/3.73/3.21/**8.49**；NTK-by-parts 4.14/3.75/3.62/3.12/2.81；**YaRN 4.19/3.77/3.30/3.09/2.77** | 同上，基线 None 在 2048 上 4.05 | YaRN Table 5（附录 B.1） |
| 不微调时：PI $>10^2$（全部长度）；NTK-aware 5.23/5.02/5.22/6.85/$>10^1$；NTK-by-parts 6.04/7.54/$>10^1$/…；YaRN 4.61/4.24/4.18/3.66/3.45 | LLaMA 7B，$s=16$，同上 | YaRN Table 5 |
| Dynamic + YaRN 不微调：4.05/3.67/3.65/3.33/3.45 | 同上 | YaRN Table 5 |
| Llama 2 7B + YaRN，$s=32$（400+200 步），128k 上 PPL 2.37；13B 2.24 | 10 篇 $\ge$128k 的 Proof-pile 文档，滑窗 $S=256$；训练只用 64k 数据 | YaRN Table 1 |
| YaRN 训练：lr $2\times10^{-5}$、warmup 20 步、AdamW $\beta=(0.9,0.95)$、无 weight decay、$s=16$ 400 步 global batch 64、$s=32$ 再 200 步；PG19 切 64k 段；FSDP + FlashAttention-2 | Llama 2 7B/13B | YaRN §4.1 |
| YaRN 比 PI 省 2.5× 训练步数/数据得到相当结果 | Llama 2 7B 4096→8192，对照 LLongMA-2 7B | YaRN 附录 B.2 |
| 短上下文退化（Open LLM，LLaMA 7B，$s=16$ 微调 400 步）ARC-c/HellaSwag/MMLU/TruthfulQA：基线 51.0/77.8/35.7/34.3；PI 44.8/70.2/25.9/34.1；NTK-aware 47.4/73.9/27.7/32.6；NTK-by-parts 48.5/76.6/32.7/33.4；YaRN 48.1/77.2/30.0/35.1 | 25-shot ARC-c、10-shot HellaSwag、5-shot MMLU、0-shot TruthfulQA | YaRN Table 2 |
| Llama 2 7B + YaRN $s$=16/32 的短上下文：52.3/78.8/42.5/38.2 与 52.1/78.4/41.7/37.3（基线 53.1/77.8/43.8/39.0） | 同上 | YaRN Table 3 |
| Llama 3.1 rope scaling 默认：`factor=8`、`low_freq_factor=1`、`high_freq_factor=4`、`original_max_position_embeddings=8192` | HF `_compute_llama3_parameters` 代码注释标注 "in the original implementation" | transformers `modeling_rope_utils.py:645-648` |
| Llama 3.1 分段：$j\le28$ 原样、$29\le j\le34$ ramp、$j\ge35$ 除以 8（29/6/29 对） | $d=128$、$b=5\times10^5$ | **我算的（补）** |
| Llama 3：RoPE $\theta=5\times10^5$；上下文分 6 阶段 8K→128K，约 800B token | 405B 预训练最后阶段 | Llama 3 Table 3 + §3.4.2 |
| ABF：$b$ 从 $10^4$ 改到 $5\times10^5$；32768 长序列验证 PPL Books/CC/Wiki：RoPE 6.548/6.816/3.802，PI 6.341/6.786/3.775，**ABF 6.323/6.780/3.771** | Llama 2 7B 继续预训练 80B token，32768 长序列 | Xiong et al. Table 5 |
| ABF granularity $(\log b+\log\beta)^{-1}\approx0.076$ vs PI $\alpha(\log b)^{-1}\approx0.027$ | $b=10^4$、$\beta=50$、$\alpha=1/4$ | Xiong et al. 附录 B |
| ALiBi 斜率：$n$ 头时首项与公比均为 $2^{-8/n}$（8 头即 $1/2,1/4,\dots,1/256$） | 静态，不训练 | ALiBi §3 |
| $L=512$ 训练、$L_{valid}=15512$：sinusoidal 406.01、rotary 79.25、T5 bias OOM、**ALiBi 18.31** | WikiText-103 验证集，非重叠评测 | ALiBi Table 2 |
| $L=L_{valid}=512$：sinusoidal 20.05、rotary 20.07、T5 19.65、ALiBi 19.73 | 同上（**无外推时 ALiBi 不占优**） | ALiBi Table 2 |
| 1.3B 模型：ALiBi $L=1024$ 比 sinusoidal $L=2048$ 好 0.09 PPL，快 11%、省 11% 显存 | CC100+RoBERTa 461GB，25 层 16 头 dim 2048，1 epoch = 50k 步 × 128 V100 | ALiBi §1 + §4.2 |
| ALiBi 额外显存 0–0.7%（实测 +100MB @ L=1024/3072） | 相对同长度 sinusoidal | ALiBi §1、§2 |
| 滑窗 $S=1$ 评测下 ALiBi 的 PPL 随 $L_{valid}$ **持平而非下降** | WikiText-103 dev，$L$=512/1024/3072 | ALiBi 附录 B.2 Fig. 11 + Table 15 |
| Gemma 2B 从头训 8k 上下文：NoPE 4.8594/6.6429；RoPE$_{10k}$ 4.4627/6.4429；RoPE$_{500k}$ 4.4485/6.4593；0.75-RoPE **4.4414/6.4422**；0.25-RoPE 4.5302/6.5111；去最高频版 4.4592/6.4683 | Wiki / FlanV2 验证困惑度 | Round Table 2 |
| $b=10^4$ 时最低频在 128k 上下文里转 $\approx2.04$ 圈 | Llama 3 的 128k 上下文 | Round §6 |
| RoFormer 自身实验：WMT14 EN-DE BLEU 27.5 vs baseline 27.3；CAIL2019-SCM RoFormer-1024 测试 69.79% vs WoBERT-512 68.10% | 2 台 4×V100 | RoFormer Table 1 / Table 5 |

## 5. 常见误解与澄清

1. **「正弦编码能外推，因为它是周期函数 / 因为偏移是线性变换」。** Vaswani §3.5 确实写了 "it may allow the model to extrapolate"，但这只是当年的猜想。ALiBi §2 用受控实验证伪：训练 $L=512$、评 $L_{valid}=15512$ 时 sinusoidal 的 PPL 是 406.01（对照 $L_{valid}=512$ 的 20.05）。原文说得很客气："we show for the first time that the sinusoidal position method, which technically should be able to extrapolate, in practice has very limited extrapolation capabilities."

2. **「RoPE 的长程衰减保证了远处 token 自然不重要」。** 三处一手材料都不支持这个强版本：
   - RoFormer §3.4.3 本身只给了**上界**，而且"衰减"是对 $\frac{1}{d/2}\sum|S_i|$ 画图看出来的（Fig. 2），不是定理；§4.5.5 Limitations 承认解释不了效果。
   - PI §2.2：这个界 "may be too loose ... and thus vacuous"，因为它正比于 $\max_j|h_j|$（内容项），而内容项是训练里被优化的自由度；正是这一点让直接外推炸到 $>10^3$。
   - Round §3：Prop. 3.1 说给定任意 query 都能造出 key 使注意力在**任意**指定相对距离处最大；Prop. 3.2 说 $q,k\sim N(0,I)$ 时 $\mathbb{E}[q^\top R_r k]=0$ 与 $r$ 无关。Fig. 2 显示"衰减"只在 q/k 是全 1 向量时出现。**而 Xiong et al. Fig. 4（ABF 的动机图）恰恰标着 "assuming keys and queries are all-ones vectors"** ——写文章时把这两张图并排放，是最有说服力的一段。

3. **「RoPE 是纯相对位置编码」。** YaRN §3.2 的脚注给了反例：$\lambda_j>L$ 的维度在训练中从未转满一圈，以第一个 token 为锚点时每个位置到它的角度都是唯一的，网络可以据此读出**绝对**位置。NoPE §4 的实证也指向同一结论：Rotary 在 length generalization 上的表现"更像 APE 而不像其他相对方案"。所以"RoPE 是相对的"只在高频维度上成立。

4. **「NTK-aware 就是把 base 调大，等价于 ABF」。** 操作确实相同（换 base），但 (a) NTK-aware 有一个由 $s$ 决定的公式 $b'=b\,s^{d/(d-2)}$，ABF 是手工设一个值（Code Llama $10^6$、Llama 3 $5\times10^5$）；(b) 动机不同：YaRN §3.1 说是为了保住高频（Fourier feature / NTK），Xiong et al. §4.1 说是为了减小衰减，而后一个动机建立在被 Round §3 反驳的全 1 向量假设上；(c) YaRN 明确说 NTK-aware 会把部分维度**外推到界外**，因此**微调后反而不如 PI**（Table 5 里 NTK-aware 在 32768 上 8.49 就是这个后果）。

5. **「YaRN 的温度是从注意力熵推出来的」。** 不是。YaRN Eq. (15) 的 $\sqrt{1/t}=0.1\ln s+1$ 是在 LLaMA 7b/13b/33b/65b 上**扫 $t$ 找困惑度最低点再拟合**出来的（§3.3 原话）。论文只用一句 "the property of increased entropy" 提了动机，没有推导。任何"从熵推出 $0.1$"的说法都是事后编的。

6. **「PI 只改推理不用训练」。** PI 论文的主结果全部带微调（1000 步）。不微调时 PI 在 8192 上 PPL $<20$（比直接外推的 $>10^3$ 好很多）但远不可用；YaRN Table 5 里不微调的 PI（$s=16$）是 $>10^2$。真正"不微调也能用"的是 NTK-aware 和 Dynamic 变体。

7. **「ALiBi 能用上更长的上下文」。** ALiBi 自己的附录 B.2 否认了：用 stride $S=1$ 的滑窗评测（消除 early token curse）后，ALiBi 的困惑度随 $L_{valid}$ **持平**而不是继续下降。作者的结论是非重叠评测下的收益主要来自"每段开头缺上下文的 token 变少了"。这不否定 ALiBi 的实用价值（$L_{valid}>L$ 时它比其他方案都稳），但"外推 = 用上了更长上下文"是错的。

8. **「因果 decoder 不加位置编码就分不清顺序」。** NoPE Thm. 1 给了显式构造：因果掩码让位置 $t$ 的 softmax 分母恰有 $t$ 项，配一个 `<bos>` 锚点，一个头就能把 $1/t$ 写进残差流，FFN 再还原出 $t$。Thm. 2 说后续层能把它变成相对形式。实测（§5.2，JSD）SGD 学到的更接近 T5 relative bias。**但**这不是"NoPE 全面更好"：Round Prop. 5.2 证明 NoPE **做不出** diagonal / previous-token 这类纯位置注意力头，而 Gemma 7B 里确实存在这样的头。两篇的正确合读是：NoPE 有语义通道没有精确位置通道，RoPE 反过来（Round Table 1）。

9. **`rotate_half` 就是论文里的公式。** 不是。RoFormer Eq. (34) 配相邻两维，HF 的 `rotate_half` 配 $(x_j, x_{j+d/2})$。数学等价（差一个维度置换），但**权重不能互换**，跨实现转模型必须处理。DeepSeek 走交错约定，HF 为此单独写了 `apply_rotary_pos_emb_interleave`。

10. **YaRN 代码里 `beta_fast` 对应论文的 $\beta$、`beta_slow` 对应 $\alpha$，而且 `find_correction_dim` 返回的是频率对下标 $j$ 而不是维度下标。** `find_correction_range` 把上界 clamp 到 `dim-1` 而不是 `dim//2-1`，看起来像 bug，实际上典型设置下不生效（`high` 约 40 < 64）。写代码解读时不要照着名字讲。

## 6. 与本专栏其他文章的接口

**动笔前 grep 过的文件**：`llm-parallel-overview.mdx`、`llm-pipeline-1f1b.mdx`、`llm-dp-zero.mdx`、`llm-memory-ledger.mdx`、`llm-serving-cache.mdx`、`kimi-k3-*.mdx`（0–10）、`deepseek-v4-*.mdx`（0–7）。

### 已经写过、本文只引用不重讲

| 概念 | 在哪篇 | 本文怎么用 |
|---|---|---|
| **「转移矩阵的累乘就是位置编码」**：RoPE 的 $s_{t,i}=q_t^\top(\prod R^{-1})k_i$ 与 KDA 的 $q_t^\top(\prod T_j)k_i$ 并排；三处差别（固定 vs 数据相关、正交 vs 收缩、逐频率 vs 逐通道门） | `kimi-k3-01-kda-recurrence.mdx` §「转移矩阵的累乘就是位置编码」（含 `<TransitionChain />` 组件） | §2.18 的全部内容。本文只在结尾用一段说明"线性注意力/SSM 里位置由衰减项承担"，然后链过去。**不要重画那张链式图。** |
| K3 全部 MLA 用 NoPE、扩上下文不动任何位置编码参数、带 RoPE 的消融在 128K RULER 上 84.3→78.8 | `kimi-k3-01`、`kimi-k3-03-gated-mla.mdx` | 作为「NoPE 在真实大模型里的一个落地」引用一句。K3 特有的动机（KDA 层已经提供位置敏感性）留在那边。 |
| MLA 里部分维度带 RoPE（DeepSeek 的 `qk_rope_head_dim=64`）、低秩吸收为什么和 RoPE 冲突 | `deepseek-v4-01-kv-compression.mdx`、`kimi-k3-03-gated-mla.mdx` | 本文 §3.6 只用它说明「YaRN 是在 64 维上算波长，不是 head_dim 全长」，架构动机不重讲。 |
| K=V 导致输出带绝对位置、用 $R_{-t}$ 反旋转抵消（从 $R_aR_b=R_{a+b}$ 推） | `deepseek-v4-03-hybrid-attention.mdx` §「部分 RoPE 与输出反旋转」 | 本文 §2.4 证 $R_m^\top R_n=R_{n-m}$ 时可以提一句"这个群性质的另一个用途见 V4 那篇"，但反旋转的推导归 V4。 |
| DeepSeek-V4 两套 RoPE：压缩层 $\theta=160000$ + YaRN（factor 16，原始长度 64K），滑窗层 $\theta=10000$ 不用 YaRN | `deepseek-v4-03`、`deepseek-v4-00-overview.mdx` | 本文 §3.6 讲的是 V3 参考实现的 YaRN 代码（$\theta=10^4$、factor 40、原长 4096）。**两组数字不同，引用时别混。** V4 的分层选择归 V4。 |
| 上下文并行 / ring attention / zigzag 切分 / DeepSpeed-Ulysses；线性注意力跨卡只传状态 | `llm-parallel-overview.mdx` §「上下文并行」 | 本文谈长上下文时若涉及"怎么把 1M 上下文放进卡里"，直接链过去，一句不重复。 |
| 激活公式 $34\,sbd$、五类显存、重算/量化/offload 三种货币 | `llm-memory-ledger.mdx` | 本文不碰显存账。若要说"扩上下文的成本"，链过去。 |
| 前缀缓存、KV 池三层存储、集群路由 | `llm-serving-cache.mdx` | 本文 §2.12 提到"Dynamic Scaling 下必须缓存加 RoPE 之前的 k"，这是一条和 KV cache 直接相关的坑，可以在那篇里回链一句；缓存机制本身不重讲。 |
| online softmax / FlashAttention 的三元组 | `drafts/llm-perf/refs/flash-attention.md`（尚未成文） | 本文 §2.11 说 YaRN 的 length-scaling trick "不用碰 attention kernel、和 FA2 兼容"时引用。 |

### 本文该占的地盘（通用知识，归 llm 专栏架构章）

- 正弦编码 → RoPE 的**推导链**（约束 → 2D 解 → $d$ 维），以及 $R_m^\top R_n=R_{n-m}$ 的证明。
- **波长 / 圈数**这套语言，以及"转不满一圈 = 事实上的绝对位置 = 外推失败根源"。
- PI / NTK-aware / NTK-by-parts / YaRN / Llama 3 的**统一 $(g,h)$ 映射表**与逐维插值倍率曲线。
- YaRN 温度项（含"公式是拟合的"这条诚实说明）。
- ALiBi、NoPE、p-RoPE 三个对照，以及 Round 那篇的频率分工结论。
- HF `modeling_rope_utils.py` 的五个函数怎么和论文对上（这是所有模型共用的代码，属通用知识）。

### 明确留给别的文章

- **模型特有的选择**：K3 为什么全 NoPE（K3 篇）、V4 为什么两套 base（V4 篇）、MLA 的部分 RoPE 与低秩吸收的冲突（V4/K3 篇）。
- **多模态位置编码**：2D RoPE、可学习 2D 位置嵌入 + 1D 正弦时间嵌入 —— `kimi-k3-06-vision-and-parts.mdx` 已有一行表格，若要展开应另起一篇视觉编码器的文章。
- **长上下文的系统侧**：上下文并行、KV cache 分层、prefill/decode 分离 —— 并行章与性能优化章。
- **注意力变体本身**：GQA / MQA / MLA / 滑窗 —— 架构章的另一篇（「注意力的 KV 预算」之类）。

## 7. 图的建议

**图 1（核心，一定要画）：四种外推方法的「逐维插值倍率」曲线。**
横轴：频率对下标 $j\in[0,63]$（或等价地 $\log_{10}\lambda_j$，双刻度更好）。纵轴：等效插值倍率 $s_j = \theta_j / h(\theta_j)$，对数刻度，从 1 到 $s$。四条线：
- 原始 RoPE：水平线 $s_j\equiv1$；
- PI：水平线 $s_j\equiv s$；
- NTK-aware：指数曲线 $s_j=s^{2j/(d-2)}$，从 1 平滑升到 $s$；
- NTK-by-parts / YaRN：三段折线，$j<j(\beta)$ 段贴着 1，$j>j(\alpha)$ 段贴着 $s$，中间线性（注意是对 $\theta$ 线性混合，画成 $s_j$ 时不是直线，要标清楚）；
- Llama 3.1：同为折线但 ramp 区间窄得多（$j$ 29–34）。
再在横轴上竖两条参考线：$\lambda_j=L$（$j^*=49.84$，$b=10^4,L=8192$）和 $\lambda_j=L/32$。
**要表达的机制**：所有方法都是在回答同一个问题——「每一维该插值多少」；分歧只在这条曲线的形状，而形状的分界点由波长决定。这张图一画出来，后面所有推导都有了骨架。

**图 2：波长阶梯与训练窗口。**
一根横轴是 token 位置 $0\to L$；纵向排 $d/2$ 行，每行画第 $j$ 维在这段位置上转过的圈数（可以画成一条盘旋的螺线，或者更简单：每行画一段正弦波，波长 $=\lambda_j$）。用一条竖线标出训练长度 $L$，把 $\lambda_j<L$ 的行涂一种颜色（"转满了 → 只剩相对信息"）、$\lambda_j>L$ 的行涂另一种（"没转满 → 事实上在编码绝对位置"），并标出分界 $j^*=50$（$d=128,b=10^4,L=8192$）。右侧再画一段 $L\to L'$ 的延长区，让读者直接看到低频行"转进了训练中从没出现过的角度"。
**要表达的机制**：外推为什么会炸，一张图说清，不需要任何公式。

**图 3（可选，若篇幅允许）：高频做位置、低频做语义。**
左半：一个 $L\times L$ 的注意力矩阵示意，画一条对角线（diagonal head）和一条次对角线（previous-token head），旁边标"只用最高频几个块"。右半：一个语义匹配的注意力图（比如 Round Fig. 7 的 apostrophe head），旁边标"高范数集中在最低频的几个带"。中间画 Gemma 7B 的频率-范数分布（横轴频率块 1→128，纵轴平均 2-范数，低频端高、中高频端接近 0）。
**要表达的机制**：RoPE 不是"一个位置编码"，它是 $d/2$ 个不同尺度的编码器，模型自己把它们分工了；这也解释了为什么按频率分段处理（by-parts / p-RoPE）比一刀切（PI）好。

（不要画的：RoPE 二维旋转示意图——RoFormer Fig. 1 已经是标准图，网上到处都是，重画没有增量；转移矩阵链式图——`kimi-k3-01` 的 `<TransitionChain />` 已有。）

## 8. 待确认 / 没查到的点

1. **HF `_compute_dynamic_ntk_parameters` 里 `factor` 的确切语义。** 代码是 `base * ((factor * seq_len / max_position_embeddings) - (factor - 1)) ** (dim/(dim-2))`。$l'=L$ 时括号为 1（不缩放），但 $l' = \text{factor}\cdot L$ 时括号是 $\text{factor}^2-\text{factor}+1$，而不是 $\text{factor}$——按 YaRN Eq. (22) 的直觉应该是后者。没找到 HF 侧的说明，也没在 YaRN 论文里找到这个具体插值式（论文 §3.4 只说 $s=\max(1,l'/L)$）。这个式子的来源是 emozilla 的 reddit 帖，我没去查原帖。**写文章时要么查清楚，要么只讲 $s=\max(1,l'/L)$ 的论文版本，不要照抄代码式子解释。**

2. **`low_freq_factor` / `high_freq_factor` 的一手出处。** Llama 3 论文里没有；我只在 HF `_compute_llama3_parameters` 的代码注释里看到 "in the original implementation" 的默认值标注（8 / 1 / 4 / 8192）。真正的一手来源应该是 Meta 的 `llama-models` 仓库 `models/llama3/reference_impl/model.py` 里的 `apply_scaling`，或 Llama-3.1 各模型的 `config.json`。**没有联网抓，未核对**。写文章前应该抓一次 GitHub raw 确认，并说明"这是实现而非论文"。

3. **RoFormer §3.4.1 第 4 步的唯一性。** 论文说 $R_q(x_q,m)=\lVert q\rVert$ 是 "a straightforward solution"，但没排除 $R_q(x_q,m)=c(m)\lVert q\rVert$、$R_k(x_k,m)=\lVert k\rVert/c(m)$ 这一支。我在 §2.3 第 4 步标了这是原文的缺口。**没查到后续文献是否补过这个唯一性证明**（比如苏剑林的中文博客可能讲过）。若要写"唯一解"，需要补一个额外假设（$f_q,f_k$ 形式对称）或改口说"一族解中的自然选择"。

4. **YaRN Eq. (13) 的 ramp 是对 $\theta$ 线性还是对 $\lambda$ 线性。** 论文脚注 ‡ 明说"也可以对波长做线性插值再换回 $\theta$（等价于对 $\theta/s$ 与 $\theta$ 取调和平均）"，选现在这个写法只是实现简单，"both would work"。**没有对照实验**说明两者差多少。

5. **YaRN 的 attention scaling 与 QK-norm / logit soft-cap 的相互作用。** 现在很多模型（Gemma 2、K3 等）本来就有 QK-norm 或 logit capping，再乘一个 $1/t$ 是否还合适、常数要不要重标定，**没查到**。这一条与 `kimi-k3` / `deepseek-v4` 系列里的 QK-norm 讨论相关，可能值得单独查一次。

6. **`truncate` 参数**（HF `_compute_yarn_parameters` 里 `config.rope_parameters.get("truncate", True)`）：默认 True 时对 `low`/`high` 取 floor/ceil。哪些模型设 False、为什么，**没查**。

7. **NoPE Thm. 1 依赖 `<bos>` 锚点**，论文说"实践中 instruction 前缀可以当锚点"。但真实 LLM 训练里 `<bos>` 并不总是存在（比如 packing 后的中间样本）。**没查到**有工作验证过没有锚点时 NoPE 还能不能数出位置。这可能是 NoPE 在实际大模型上采用率低的一个原因，但我没有证据。

8. **Round §5 Thm. 5.3 / Prop. 5.2 的完整证明**（附录 A.2）我只读了正文的构造描述（$q=k$、逐块反向单位旋转），**没读附录里的 $\epsilon$-$N$ 论证**。若文章要引用"NoPE 证明做不到 previous-token head"，最好再读一遍附录 A.2 确认前提（比如是否要求 token 可重复）。

9. **ALiBi 的斜率几何数列为什么是 $2^{-8/n}$**（而不是别的）：论文只说是手工试了约十组选出来的，"slopes in $(0,1)$、越靠近 0 越密"是唯一的经验规律，**没有理论**。不要在文章里给它编理由。

10. **`attention_scaling` 在 KV cache 里的位置。** HF 把 $\sqrt{1/t}$ 乘进 cos/sin，于是缓存的 k 已经带了这个因子；DeepSeek 把 $1/t$ 乘进 `softmax_scale`，缓存的 k 不带。两者在数学上等价，但**在量化 KV cache 的场景下数值行为不同**（缩放因子影响量化范围）。这一点是我推的（补），**没有一手材料**，写文章时要么验证要么删。
