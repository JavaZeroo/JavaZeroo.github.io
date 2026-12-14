# 投机解码：四篇论文的一手摘录（部分成果，由推理计算侧调研的子任务产出）

> 来源：子 agent 从 arXiv PDF 转文本后逐页精读。页码指 PDF 页。引文保留原文措辞。「不在论文中」表示全文检索后确认缺失。

## 1. Chen et al. 2023 — "Accelerating LLM Decoding with Speculative Sampling"（arXiv 2302.01318v1）

无编号章节：Introduction / Related Work / Auto-regressive Sampling / Speculative Sampling（Conditional Scoring, Modified Rejection Sampling, Choice of Draft Models）/ Results / Conclusion / Supplementary（Hyperparams, Proofs）。

### 1.1 Algorithm 2、记号、接受规则、残差分布

记号（p.3）：`q(.|.)` = **target** 模型，`p(.|.)` = **draft** 模型。

Algorithm 2（p.3，照抄）：
```
Given lookahead K and minimum target sequence length T.
Given target q, draft p, initial prompt x_0..x_t. n <- t.
while n < T:
  for t = 1..K: sample draft x~_t ~ p(x | x_1..x_n, x~_1..x~_{t-1})
  In parallel, compute K+1 sets of logits: q(x|x_1..x_n), q(x|x_1..x_n,x~_1), ..., q(x|x_1..x_n,x~_1..x~_K)
  for t = 1..K:
    r ~ U[0,1]
    if r < min(1, q(x~_t|...)/p(x~_t|...)): x_{n+t} <- x~_t; n <- n+1
    else: sample x_{n+t} ~ (q(x|...) - p(x|...))_+ ; exit for
  If all K accepted: sample extra x_{n+K+1} ~ q(x|x_1..x_n, x~_1..x~_K); n <- n+1
```
接受规则（p.4）：以概率 `min(1, q(x~)/p(x~))` 接受；拒绝时从 `(q − p)_+` 重采样，`(f)_+ = max(0,f)/Σ max(0,f)`。每轮至少产出 1 个 token；全接受时用最后一组 logits 再采一个，所以每轮最多 K+1 个。

### 1.2 定理 1 与证明（p.10–11）

P(X=x) = P(x~=x)P(accept|x~=x) + P(reject)P(X=x|reject)
- 第一项 = p(x)·min(1, q(x)/p(x)) = min(p(x), q(x))
- P(reject) = 1 − Σ_{x'} min(p,q) = Σ_{x'} max(0, q−p)，恰好是残差分布的归一化分母
- 于是第二项 = max(0, q(x) − p(x))
- 合计 = min(p,q) + max(0, q−p) = q(x)。∎
多 token 串行版本的正确性论文只用一句话「By applying this sequentially, we recover the distribution of the target model」。

### 1.3 为什么打分 K+1 个 token 与打分 1 个几乎同价（p.3–4，Conditional Scoring）

三部分开销都在小 K 下不变：
1. 线性层：小 batch 下 memory-bound，K 小时仍 memory-bound。
2. 注意力：KV cache 读带宽占主导，K 增大时 KV cache 大小不变。
3. all-reduce（Megatron 式 TP）：小 token 数时 latency-bound 而非 throughput-bound。
另外（p.2）「Transformer sampling is typically memory bandwidth bound (Shazeer, 2019)」；模型大小除以总带宽是自回归采样速度的硬上限；SpS 常超过这个上限。

### 1.4 数字

Table 1（p.6）：Chinchilla 70B，batch 1，K=4：
| 方法 | 基准 | 结果 | ms/token | 加速 |
|---|---|---|---|---|
| ArS nucleus | XSum ROUGE-2 0.112 | | 14.1 | 1× |
| SpS nucleus | XSum 0.114 | | 7.52 | 1.92× |
| ArS greedy | XSum 0.157 | | 14.1 | 1× |
| SpS greedy | XSum 0.156 | | 7.00 | 2.01× |
| ArS nucleus | HumanEval 45.1% | | 14.1 | 1× |
| SpS nucleus | HumanEval 47.0% | | 5.73 | 2.46× |

draft：4B（d_model 6144，48 头，8 层），16 TPU v4；1.8 ms/token vs 目标 14.1 ms/token（比值 ≈0.13，我的算术）。为什么不用 7B：7B 在 4 TPU 上 5 ms/token，放到 16 TPU 反而更慢（通信开销）。接受率：只有 Figure 1 中图（0.5–1.0 随 K 下降），无数值。

### 1.5 K 的选择、温度

Fig.1：K 增大加速趋于平台甚至退化（XSum 在 K=3 最优）；每轮时间随 K 近似线性增长；方差随 K 增大（对 P90/P99 不利）。温度/nucleus：「acceptance rate is robust to the exact parameters used」。领域差异：代码接受率高。全部实验 batch 1。

## 2. Cai et al. 2024 — MEDUSA（arXiv 2401.10774v3）

### 2.1 结构
- K 个解码头接在最后隐藏状态 h_t 上，第 k 个头预测第 t+k+1 位置：`p_t^{(k)} = softmax(W_2^{(k)} (SiLU(W_1^{(k)} h_t) + h_t))`，W_2 初始化为原 LM head，W_1 初始化为 0。
- 头数：「five heads are sufficient at most」；优化后的树只用 4 个头（64 节点、深度 4）。
- Tree attention（§2.1.2）：第 k 个头取 top-s_k，笛卡尔积形成候选树，节点数 Σ_k Π_{i≤k} s_i；掩码只允许同一条延续内回看；位置索引按树调整。自顶向下静态树，对比 SpecInfer 的自底向上合并。

### 2.2 训练
- Medusa-1（Eq.1）：`L = Σ_k −λ_k log p_t^{(k)}(y_{t+k+1})`，λ_k = 0.8^k；骨干冻结（可量化）；Vicuna 7B 单 A100 上 60k ShareGPT 样本 5 小时。
- Medusa-2（Eq.2）：`L = L_LM + λ_0 L_Medusa-1`；头 LR 是骨干 4 倍；两阶段 warmup（先只训头，再联训）。λ_0 = 0.2（7B/13B），0.01（33B/Zephyr 自蒸馏）。
- 自蒸馏（§2.3.2）：无训练数据或经过 RLHF 时，用模型自己生成回复；Medusa-2 用硬标签会降质量，改为 KL(p_original || p)；用 LoRA 让教师=关掉 adapter 的自己，不额外占显存。

### 2.3 Typical acceptance 与树优化
- 放弃精确拒绝采样的理由（§2.3.1）：温度升高时拒绝采样效率下降；draft 和 target 独立采样，即使分布一致也可能拒绝；温度只是调「创造性」，不必严格匹配分布。
- 准则：接受位置 n+k 当 `p_original(x_{n+k}|...) > min(ε, δ·exp(−H(p_original(·|...))))`。第一个 token 用贪心无条件接受。ε 扫 0.01–0.25：ε 增大质量升、加速降。
- 树构造（§2.3.3）：a_k^{(i)} = 第 k 头第 i 名的准确率（top-i 减 top-(i−1)），假设独立，期望接受长度 = Σ_节点 Π a；贪心加入准确率最高的可连节点直到预算。64 节点稀疏树优于 256 节点稠密树（后者进入 compute-bound）。加速随候选数对数增长：acc rate ≈ 0.477 log(num candidate)。

### 2.4 数字
- Fig.3a MT-Bench：Vicuna-7B Medusa-1 2.18×、Medusa-2 2.83×；13B 2.33× / 2.83×。分类别：Coding 3.29×、Extraction 3.62×、Humanities 2.58×。
- Table 1（Medusa-2）：接受长度 3.47 / 3.14 / 3.51 / 3.01（V7B / Zephyr / V13B / V33B）；每步开销 1.22 / 1.18 / 1.23 / 1.27；Speedup = 接受长度 / 开销 = 2.83 / 2.66 / 2.83 / 2.35；质量变化 +0.01 / −0.07 / −0.14 / +0.05。
- Table 3 消融：无树 ~1.5× → 树 ~1.9× → 优化树 ~2.2× → Medusa-2 ~2.8×。
- App. G roofline（A100-80GB PCIe 1935 GB/s, 312 TFLOP/s）：batch > 32 时线性层从 memory-bound 转 compute-bound，加速消失甚至为负；序列变长时注意力开销让性能下降。

## 3. Li et al. 2024 — EAGLE（arXiv 2401.15077v3）

### 3.1 两个观察
- 特征级自回归比 token 级简单：预测倒数第二层特征再过 LM head，加速 1.5× → 1.9×（Fig.4）。
- 采样不确定性：同一特征 f_I 后可能采到 "am" 或 "always"，导致下一特征歧义；EAGLE 把**提前一步的 token 序列**（含采样结果）也喂给 draft，1.9× → 2.8×。

### 3.2 结构与训练
- draft = Embedding（复用）+ LM Head（复用）+ Autoregression Head（一个 FC 把 2k 维压到 k 维 + 一层 decoder）。可训练参数：0.24B / 0.37B / 0.56B / 0.99B（7B/13B/33B/70B），Mixtral 0.28B。
- 损失：`L = SmoothL1(f_{i+1}, f̂_{i+1}) + 0.1·CE(p_{i+2}, p̂_{i+2})`；训练时对特征加 U(−0.1,0.1) 噪声；lr 3e-5，AdamW(0.9,0.95)，clip 0.5；68k ShareGPT 对话，2–4B token；70B 在 4×A100-40G 上 1–2 天。
- 树 draft：m 次前向生成深度 m、节点数 > m 的树；验证用 tree attention 一次前向；多轮投机采样（Algorithm 1）：兄弟节点逐个用残差分布测试，全拒绝则从残差采样。

### 3.3 数字
- Fig.1 MT-bench T=0：Vicuna 7B/13B/33B 2.90/3.07/2.95×；LLaMA2-Chat 7B/13B/70B 2.78/3.03/3.01×。T=1：2.13/2.32/2.40，2.22/2.68/2.67。
- τ（每次目标前向接受 token 数）3.6–4.5；0-α ≈ 0.75–0.85，1-α 到 4-α 只小幅下降（对特征误差鲁棒）。
- 树 vs 链：τ 增加 0.6–0.8，加速增加 0.3–0.5；链式也有 2.3–2.7×。
- Mixtral 8x7B 只有 1.50×：验证时多 token 可能激活超过两个 expert，权重读取增加。
- batch 1→4（Table 7）：Vicuna 7B 2.90→2.76×；70B 3.01→2.40×；最大 batch 下吞吐约 2×。
- gpt-fast 叠加：LLaMA2-Chat 7B 单 3090，24.5 → 100.2 tok/s（FP16），int4 160.4。

## 4. Li et al. 2025 — EAGLE-3（arXiv 2503.01840v3）

### 4.1 改动
- 去掉特征预测约束：EAGLE 的 l_fea 限制表达力，数据放大无收益。去掉后 0-α 升但 1-α 崩（第二步输入偏离训练分布）→ **training-time test**：训练时执行 draft 的多步并把输出回喂，配合树状注意力掩码（只对对应位置算点积）。
- 多层特征融合：拼接低/中/高层特征（3k 维）经 FC 压到 k 维，再与采样 token 的 embedding 拼接、FC、单层 decoder。
- 与 HASS 区别：HASS 仍做特征预测；EAGLE-3 输入完全自由。

### 4.2 数字
- Table 1 T=0 MT-bench：Vicuna 13B：SpS 1.93×、Medusa 2.07×、EAGLE 3.07×、EAGLE-2 4.26×、EAGLE-3 5.58×（τ 6.65）；HumanEval EAGLE-3 6.47× / τ 7.54。LLaMA 3.1 8B：EAGLE-2 3.16× → EAGLE-3 4.40×；LLaMA 3.3 70B 2.83× → 4.11×；DeepSeek-R1-Distill-LLaMA 8B 2.92× → 4.05×（GSM8K 5.01×）。
- 消融（LLaMA 3.1 8B MT-bench）：EAGLE-2 3.16×/4.05 → 去特征约束 3.82×/5.37 → 加融合特征 4.40×/6.13。
- SGLang v0.4.4 单 H100 LLaMA 3.1 8B 吞吐相对无投机：batch 2/8/16/32/64：EAGLE 1.40/1.23/1.02/0.94/0.99；EAGLE-3 1.81/1.62/1.48/1.32/1.38。vLLM（A100 或 3090，论文自相矛盾）：EAGLE 在 batch 32 跌破 1.0，EAGLE-3 在 batch 56 仍 1.01。
- batch 1 吞吐（H100）：无投机 158.34 tok/s，EAGLE-2 244.10，EAGLE-3 373.25。
- Scaling：数据 1→8× ShareGPT，EAGLE-3 加速持续上升，EAGLE 不上升。

## 5. 跨论文：batch 退化与 draft 开销

- 原理一致：decode memory-bound，投机利用闲置算力；batch 增大后闲置算力减少。Medusa 模拟 batch > 32 负收益；EAGLE batch 4 时 70B 从 3.01 降到 2.40；EAGLE-3 给出完整曲线。
- draft 开销：Chen 1.8 vs 14.1 ms（≈0.13）；Medusa 每步开销 1.18–1.27；EAGLE 无数值。
- 不在论文中：Chen 接受率数值；Medusa 评测 GPU 型号；EAGLE 树的精确形状与 GPU；EAGLE-3 低/中/高层具体是哪几层。
