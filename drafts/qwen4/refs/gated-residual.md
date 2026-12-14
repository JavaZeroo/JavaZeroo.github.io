# Gated Residual：加宽的残差流与逐通道读门（参考笔记）

对应 [P §2.2]（论文 580–844 行）、[T] `modeling_qwen4_exp.py` 的 `Qwen4ExpTextGatedResidual`（1211–1240 行）与 `Qwen4ExpTextDecoderLayer`（1486–1535 行）。缩写见 [`sources.md`](sources.md)。标「补」的是我自己的推算。

## 0. 一句话

pre-norm 让每一层都读同一条残差流，早写进去的特征要和后面所有东西挤在一条流里。GR 把残差流**加宽成 4 条**，并把「这一层读哪条、写多少」都做成**数据相关**的门：读门逐通道（$n_r\times d$ 个 sigmoid），写门每支路一个标量。相对 HC / mHC，GR 砍掉了支路之间的混合算子 $H_{\rm res}$，省掉每个 block 对整条残差状态的一次完整读。

## 1. 从加宽到 GR 的四步

### 1.1 只加宽（简化版 AltUp）

残差状态 $R^{(\ell)} \in \mathbb{R}^{n_r\times d}$。每个 block 用 $n_r$ 个可学标量 $h$ 读：

$$x^{(\ell)} = \sum_{i=1}^{n_r} h_i R^{(\ell)}_i \tag{21}$$

输出按深度轮流写回一条支路：

$$R^{(\ell+1)}_i = R^{(\ell)}_i + \mathbb{1}[i = \ell \bmod n_r]\, y^{(\ell)} \tag{22}$$

每个 block 只多 $n_r$ 个参数、没有矩阵乘，额外成本只有「搬 $n_r$ 条流而不是 1 条」的访存。即便如此，25B-A3B MoE 在 400B token 上训练损失降约 **0.01**。[P §2.2 Widening]

### 1.2 Hyper-Connections 的三个算子

$$x^{(\ell)} = H_{\rm mix}^\top R^{(\ell)},\quad y^{(\ell)} = F^{(\ell)}(\mathrm{Norm}(x^{(\ell)})),\quad R^{(\ell+1)} = H_{\rm res}R^{(\ell)} + H_{\rm combine}\,y^{(\ell)\top} \tag{23–25}$$

三个算子都是「静态项 + 数据相关项」：$H_\star = H^s_\star + \lambda_\star \odot \phi(\bar{R}W_\star)$（式 26–28）。HC 用 $\phi=\tanh$、$\lambda$ 初始化 0.01；mHC 用 sigmoid 并把 $H_{\rm res}$ 约束在双随机矩阵流形上。静态项取 $H^s_{\rm mix}=e_{\ell \bmod n_r}$、$H^s_{\rm combine}=\mathbf{1}$、$H^s_{\rm res}=I$，于是 $W_\star=0$ 时整个加宽网络正好退化成 pre-norm 基线，$\lambda_\star=0$ 时退化成 §1.1 的简化 AltUp。

> 站内：mHC 的双随机约束和单 pass 实现已经在 [DeepSeek-V4.1 第 4 篇](/2026/10/02/deepseek-v41-04-single-pass-mhc/) 讲过，这里只引。

### 1.3 消融（[P Tab. 5]，25B-A3B MoE / 560B token / $n_r=4$）

| 残差 | Loss | MMLU | MMLU-Pro | SuperGPQA | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pre-norm | 1.617 | 64.29 | 38.40 | 21.78 | 53.92 | 77.41 | 64.73 | 51.26 | 49.25 | 37.15 | 50.91 |
| mHC（静态） | 1.596 | 64.62 | 43.69 | 22.20 | 55.08 | 78.05 | 65.42 | 52.78 | 49.59 | 40.94 | 52.49 |
| mHC（动态） | 1.594 | 66.11 | 45.84 | 24.20 | 59.54 | 78.51 | 66.01 | 56.61 | 52.16 | 41.30 | 54.47 |
| GR | 1.590 | 66.69 | 46.02 | 23.80 | 61.18 | 78.20 | 66.54 | 56.19 | 51.36 | 42.00 | 54.66 |

论文从这张表里读出五条，直接决定了 GR 的形状：

1. **有界正门更好**：sigmoid 优于 tanh，损失和稳定性都是；和 GDN、注意力里「sigmoid 门优于 SiLU / tanh」一致。
2. **数据相关值不值**：静态→动态只降 loss 0.002，但基准涨 1.98 分；而 pre-norm→静态降 loss 0.021、基准只涨 1.58 分。**loss 和下游不同向**，这是论文反复强调的方法论例子。
3. **读的粒度比写的粒度重要**：把 $H_{\rm mix}$ 从「每支路一个标量」细化到「每支路每通道一个权重」有用；同样细化 $H_{\rm combine}$ 几乎没用，所以写保持每支路一个标量。
4. **读要读全部支路**：从所有支路预测算子，好过只用最后一条或先池化；每条支路**单独** RMSNorm（即对加宽流做 group RMSNorm）再涨一点。
5. **$H_{\rm res}$ 可以不要**：读写够表达之后，$n_r\times n_r$ 的支路混合没有显著增益。

### 1.4 GR 的式子

先用 GatedNorm（来自 [P] 引的另一篇工作 Qiu et al. 2026）：

$$\mathrm{GatedNorm}(u) = \mathrm{RMSNorm}(u)\odot\sigma(W_2\,\mathrm{SiLU}(W_1\,\mathrm{RMSNorm}(u))) \tag{29}$$

消融得到的那个读（逐通道、数据相关、sigmoid）正好就是把式 (29) 用在加宽流上，于是两者合并，叫 Gated Residual：

$$\hat{R}_i = \mathrm{RMSNorm}(R_i;\gamma_i),\quad i = 1,\dots,n_r \tag{30}$$

$$G = \mathrm{unvec}\,\sigma\!\left(W_u\,\mathrm{SiLU}\!\left(\tfrac{1}{n_r}W_d\,\mathrm{vec}(\hat{R})\right)\right) \in \mathbb{R}^{n_r\times d} \tag{31}$$

$$x = \frac{1}{n_r}\sum_{i=1}^{n_r} G_i\odot \hat{R}_i \tag{32}$$

$$s = 2\sigma\!\left(\tfrac{1}{n_r}W_w\,\mathrm{vec}(\hat{R})\right)\in\mathbb{R}^{n_r},\qquad R'_i = R_i + s_i\,y \tag{33–34}$$

其中 $W_d\in\mathbb{R}^{r\times n_r d}$、$W_u\in\mathbb{R}^{n_r d\times r}$，bottleneck rank $r = d/8$，$y=F(x)$。$n_r=4$，**attn block 和 MLP block 各一个独立的 GR 模块**。静态项 $H^s_\star$ 对 GR 没有增益，权重用主干一样的随机初始化即可。

写门的 $2\sigma(\cdot)$ 值域是 $(0,2)$，初始期望 1，等于「默认每条支路都整份写入」。补：这解释了为什么不需要特殊初始化——期望意义上 GR 初始就是 $n_r$ 条并联的 pre-norm 残差。

**rank 对账**：$r = d/8$ 给 Flash-Next 的 $2560/8 = 320$、Qwen4 的 $2048/8 = 256$，正好是 config 的 `hc_lowrank`。

### 1.5 和 AttnRes 的对比（[P Tab. 6]，28 层 = 56 个子层）

| 残差设计 | Loss | Loss + GatedNorm |
|---|---|---|
| Pre-norm | 1.789 | 1.787 |
| Block AttnRes, $S=4$ | 1.773 | 1.768 |
| Block AttnRes, $S=2$ | 1.770 | 1.766 |
| Full AttnRes | 1.762 | 1.758 |
| GR（$n_r=4$） | — | 1.762 |

Full AttnRes 是那一族里最强的设置，和 GR 打平（1.762）；按块求和会掉 0.008（$S=2$）到 0.011（$S=4$）。48 层时顺序不变：Block AttnRes $S=4$ 为 1.711，GR 为 1.707。GatedNorm 在每个设置上都降 loss（AttnRes 上 0.004–0.005，pre-norm 上 0.002）。

> 站内：AttnRes 是 Kimi K3 的做法，已在 [Kimi K3 第 4 篇](/2026/09/05/kimi-k3-04-attnres/) 讲过。

## 2. 代码里的 GR（[T]）

`Qwen4ExpTextGatedResidual.forward` 和式 (30)–(33) 逐项对得上：

```python
hyper_input_normed = self.hc_norm(hyper_input)                       # 式 (30)，group_size=hidden_size 的分组 RMSNorm
input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))   # 式 (31)
mixed_input = (input_mix_weight.unflatten(...) * hyper_input_normed.unflatten(...)).mean(dim=-2)  # 式 (32)
injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)  # 式 (33)
```

decoder 层里残差状态是**一条 $n_r d$ 维的张量**（4 × hidden 拼在最后一维），读写各一次：

```python
hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
hidden_states = self.linear_attn(...) 或 self.self_attn(...)
injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
hidden_states = hyper_input + injection.flatten(-2)                  # 式 (34)
# MLP 前再来一遍
```

几个只有代码里才看得到的点：

- 每个 block 的输出写进**全部 4 条**支路（各乘自己的 $s_i$），不是轮流写一条。式 (34) 也是这个意思，但看 (22) 容易想成轮流写。
- 模块里没有 pre-norm：GR 的读自带 RMSNorm，[P §2.2] 明说 GR 替掉了 block 的 pre-normalization（式 (24) 里的 Norm 消失）。
- 模型级还有一个 `hyper_connection_mixer`（`use_combine=False`，只有读没有写），对应 [P §3.3] 说的「把残差读和 LM head 前的最终归一化融成一个门控读」。
- `base_model_tp_plan` 把 `input_mix_weight_down` 标成 `rowwise_split_input`，`base_model_fsdp_plan` 对 `hyper_connection_mixer` 标 `keep_full_weight`。

## 2.9 形状核对（[ckpt]）

权重文件里 GR 的四个张量（Qwen4 / Flash-Next）：`input_mix_weight_down [256, 8192]` / `[320, 10240]`、`input_mix_weight_up [8192, 256]` / `[10240, 320]`、`hc_norm [8192]` / `[10240]`、`block_inject_weight [4, 8192]` / `[4, 10240]`。即读门是在**加宽后的** $4d$ 上做 $4d \to r \to 4d$ 的低秩逐通道映射（$r$ = `hc_lowrank`），写门第一维就是 4、每条支路一个标量——式 (29)–(34) 的两种粒度在权重里能直接看到。`hyper_connection_mixer` 是独立模块，主干 LM head 前一份、MTP 入口一份。详见 `checkpoint-audit.md` §4。

## 3. 四条支路被用在哪（[P §2.2] 的路径分解）

没有支路混合，每条支路就是过去各 block 输出的纯累加器，于是可以**精确**拆出「第 $v$ 个 block 读到的东西里有多少来自第 $u$ 个 block」：

$$R^{(v)}_c = R^{(0)}_c + \sum_{u<v} s^{(u)}_c y^{(u)} \tag{35}$$

$$a_{u\to v} = \frac{1}{n_r}\sum_{c=1}^{n_r} G^{(v)}_c\odot\gamma_c\odot\frac{s^{(u)}_c y^{(u)}}{\mathrm{rms}(R^{(v)}_c)} \tag{36}$$

$$\pi_{uv} = \frac{\lVert a_{u\to v}\rVert}{\sum_{u'<v}\lVert a_{u'\to v}\rVert} \tag{37}$$

分解是精确的：每个 reader 的各份额加起来等于 1，误差 $3\times10^{-8}$。比较对象是同配方但没有 GR 的 20 层 MoE，报的是差值 $\Delta_{uv} = \pi^{\rm GR}_{uv} - \pi^{\rm ref}_{uv}$。

结论：

- 780 个有序对里只有 **21** 个满足 $\Delta_{uv}\ge0.05$（图 7）。校准：第 15 层有 30 个 writer，均分是 0.03，0.13 就是四倍。
- **恰好一条支路**承担长程路径（五个 GR checkpoint 都是这样，典型跨度 10.9 层），另外三条是局部的（中位跨度 1.2–3.5 层，另一处写 3.4–3.9）。哪一条无所谓，初始化时支路可交换。
- 三个例子：第 0 层 GDN → 第 15 层注意力，份额从 0.020 升到 0.138，而且第 10–19 层的每个 reader 都是 0.072–0.138，没有衰减趋势；第 10 层 GDN → 第 11 层注意力 $\Delta=0.117$（短程也被加强）；第 0 层 MLP 同时走两条支路，到第 15 层（长程支路）0.008→0.058、到第 2 层（局部支路）0.139→0.192——**同一个输出以不同强度送到远近两个 reader，单条残差流做不到，因为它对每个 writer 只有一个衰减率**。
- 读 GR 支路最重的子层主要是 softmax 注意力层：全局注意力成了「把 GDN 压掉的长程历史重新整合」的枢纽。
- 按跨度分组求和：相邻层（跨 1）总共多拿 0.96 份额，长程（跨 > 12）多拿 0.91，中程（跨 2–12）合计少 3.21。加权平均跨度几乎不变（3.97 vs 3.91）。**跨层信息总量没变，变的是分布：GR 挑出少数路径放大，代价是中程。**

## 4. 推理成本：两次尝试，一次否定

- **稀疏读/写（否定）**：训练好的模型里每层的写通常由两条支路主导，于是试过「只读门值最高的 2 条支路」（从头训和中途切都试了）。预训练 loss 和基准几乎不变，**post-training 之后质量明显掉**，没有采用。按层改变稀疏度等变体也没解决。论文把这条明确写成「只看预训练指标会做错决定」的案例。xHC（Zhang et al. 2026）用更大的 $n_r$ 让稀疏更新更容易，但 $n_r$ 大了访存更贵，没继续。
- **FP8 残差（采用）**：GR、gated attention、GDN 的门都把写进流里的量限幅，残差值域窄，适合低精度。支路存 FP8，相对 BF16 **搬运字节减半**，质量几乎无损。
- **融核**：式 (30)–(32) 的读与 (33)–(34) 的写各融成一个 kernel，group RMSNorm 折进读里，于是加宽的流每个 block 每个方向只过一遍。
- GR 相对 mHC 的效率优势就是去掉 $H_{\rm res}$：省掉每个 block 对整条残差状态的一次完整读，论文称这是「加宽流的主要推理成本」。

## 5. 稳定性里 GR 的位置

细节在 [`train-recipe.md`](train-recipe.md) §3，这里只记结论：单变量对照（28 层、3× 最优学习率、AdamW、只开关 GatedNorm）把 loss spike 从 **32.0 降到 3.2 次 / 万步**、梯度裁剪触发从 256 次降到 20 次。论文的解释：高学习率下网络需要一个重标定机制，没有显式的门时它靠**把激活离群值养大**来实现，于是很脆；乘性门直接提供这个重标定。

## 6. 存疑

- [P Tab. 6] 的 GR 行没有「Loss + GN」列（GR 自带门，没有「关掉 GN」的对照），文字里只给 48 层的 1.707 vs 1.711。
- 支路路径分析是 20 层 MoE 上做的，48 层主干上是不是同一条支路承担长程，论文没给。
- FP8 残差是推理还是训练也用，[P §2.2] 的措辞（"Storing the branches in FP8 halves the bytes moved"）在推理一节里，训练是否同样存 FP8 没说清。
