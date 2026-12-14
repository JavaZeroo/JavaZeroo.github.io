# 量化：FP8 训练、推理权重量化、KV cache 量化

## 0. 一句话：这篇要解决什么问题

量化是把张量从 16/32 位换成 8/4/2 位存储或计算，换来带宽、显存和算力，付出的是精度。但「训练用 FP8」和「推理用 W4A16」是**两个不同的问题**：训练关心的是梯度还能不能正确反传、数值会不会发散（瓶颈在动态范围和累加精度），推理关心的是权重能不能少读几个字节（瓶颈在访存带宽）。两边共用同一套底层事实——均匀量化误差方差 $\Delta^2/12$、缩放粒度决定 $\Delta$ 正比于哪个 max、LLM 激活里有固定的离群通道让 per-tensor 缩放失效——但因为「缩放因子能放在 GEMM 的哪一维」这个硬件约束不同，长出了完全不同的解法：训练侧是 delayed/current scaling 与 DeepSeek-V3 的 1×128 / 128×128 细粒度量化加 CUDA core 两级累加；推理侧是 GPTQ（二阶误差补偿）、AWQ（等价缩放保护激活显著通道）、SmoothQuant（把难度从激活迁到权重）；KV cache 侧则是 KIVI 的 K per-channel / V per-token 不对称。这篇把这几条线的公式、代码落点和数字都摊开。

## 1. 一手资料清单

### 论文（本地 `.txt` 均为 arXiv HTML 转文本，路径前缀 `scratchpad/papers/q/`）

| 资料 | arXiv / 版本 | 读了哪些部分 |
|---|---|---|
| Micikevicius 等, *FP8 Formats for Deep Learning* (NVIDIA/Arm/Intel) | arXiv 2209.05433v2（2022-09-29），本地 `fp8formats.txt` | §2（scaling / 转换 / 溢出处理）、§3 + Table 1（E4M3/E5M2 完整编码）、§3.1（特殊值与 binade）、§3.2（exponent bias vs per-tensor scale）、§4.1 Table 2/3/4、§4.2 Table 5、§4.3（per-tensor scaling 的必要性、Figure 2）、§5 |
| DeepSeek-AI, *DeepSeek-V3 Technical Report* | arXiv 2412.19437v2，本地 `dsv3.txt` | §1 Table 1（训练成本）、§3.3.1 混合精度框架、§3.3.2（Fine-Grained Quantization / Increasing Accumulation Precision / Mantissa over Exponents / Online Quantization）、§3.3.3（低精度存储与通信）、§3.4 部署、§5「对硬件厂商的建议」三小节（Higher FP8 GEMM Accumulation Precision / Support for Tile- and Block-Wise Quantization / Support for Online Quantization）、附录 B.1、B.2 |
| Dettmers, Lewis, Belkada, Zettlemoyer, *LLM.int8()* | arXiv 2208.07339，本地 `llmint8.txt` | §2.1（absmax / zeropoint，Eq. 1–6）、§3.1 vector-wise（Eq. 7）、§3.2 混合精度分解（Eq. 8）、§3.4 Table 1、§4.1 离群特征的判定标准、§4.2、§4.3、附录 C Table 4 |
| Frantar, Ashkboos, Hoefler, Alistarh, *GPTQ* | arXiv 2210.17323v2，本地 `gptq.txt` | §3（Eq. 1 层重构目标、OBQ 的 Eq. 2/3）、§4 Step 1/2/3（Eq. 4/5）、Algorithm 1、§5 Setup/Baselines/Runtime Table 2、Table 3（OPT WikiText2）、Table 6（延迟）、§6 限制、附录 A.2.2 |
| Lin 等, *AWQ* | arXiv 2306.00978v6，本地 `awq.txt` | §3.1 Table 1（按激活/按权重/随机选 1%）、§3.2（Eq. 1–3、Table 2 的 $s$ 扫描）、Searching to scale（Eq. 4/5）、§4.1 roofline、§4.2 TinyChat、§5.4 |
| Xiao, Lin, Seznec, Wu, Demouth, Han, *SmoothQuant* | arXiv 2211.10438v7，本地 `smoothquant.txt` | §2（Eq. 1、per-tensor/per-token/per-channel 的定义 Figure 3）、§3（三条观察、Table 1、Eq. 2 的外维约束）、§4（Eq. 3/4、$\alpha$）、§5.1 Table 2（O1–O3）、Table 3、§5.3（Figure 8/9、Table 8） |
| Liu 等, *KIVI* | arXiv 2402.02750v2，本地 `kivi.txt` | §3.1（RTN 定义、Table 1 六种配置、OB1–OB3）、§3.2（Table 2 的重构/注意力分数误差、Eq. 2 的稀疏性论证）、§3.3（grouped/residual 拆分、Eq. 3、$R/2$ 与 $R$ 的滑窗）、§4.1 设置、§4.2 Table 3、§4.2.4 吞吐 |
| Hooper 等, *KVQuant* | arXiv 2401.18079v6，本地 `kvquant.txt` | §3.1 per-channel Key、§3.2 pre-RoPE、§3.3 nuqX（Eq. 1）、§3.4 per-vector dense-and-sparse、§3.5 attention sink、§3.6 离线标定 vs 在线计算、§3.7 kernel、§4.1 Table 1、§4.4 与附录 A Table 8 |
| Grattafiori 等, *The Llama 3 Herd of Models* | arXiv 2407.21783v3，本地 `llama3.txt` | §6.2 FP8 Quantization（三条改动、Figure 25/26/27） |

### 代码（本地 clone，路径前缀 `scratchpad/`）

| 仓库 | commit | 读了哪些文件/函数 |
|---|---|---|
| NVIDIA/TransformerEngine | `5f6105b900778068144f1b24e25a2e84066983cb`（2026-09-05） | `transformer_engine/common/recipe/__init__.py`（`Format`、`_FormatHelper`、`MMParams.use_split_accumulator`、`QParams`、`DelayedScaling`、`Float8CurrentScaling`、`MXFP8BlockScaling`、`Float8BlockScaling`）、`transformer_engine/pytorch/quantization.py`（`_update_amax_history`、`_default_get_amax_and_update_history`、`_default_sf_compute`、`_compute_scaling_factor`、`DelayedScalingRequest`）、`transformer_engine/pytorch/tensor/float8_blockwise_tensor.py`（`block_len = 128`） |
| deepseek-ai/DeepGEMM | `559d79fb6994a58b8a15b4b93bf13ccc16edf247`（2026-07-15，"Public release 26/07"） | `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`（`accum` / `final_accum` 与 "Promote with scales" 段、`DG_STATIC_ASSERT(BLOCK_K == 128, ...)`）、`deep_gemm/include/deep_gemm/mma/sm90.cuh`（FP8 WGMMA 的 `M=64, K=32`）、`csrc/jit_kernels/heuristics/sm90.hpp`、`README.md`（SM90 FP32 scale vs SM100 packed UE8M0、News 里 1550 TFLOPS） |
| deepseek-ai/DeepSeek-V3（推理代码，本地副本 `papers/dsv3code/`） | 未记录 commit（见 §8） | `kernel.py`（`act_quant_kernel` / `act_quant` / `weight_dequant_kernel` / `fp8_gemm_kernel`）、`model.py`（`block_size = 128`、`gemm_impl`、`linear()`、`Linear.__init__` 的 scale 形状） |
| IST-DASLab/gptq | `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`（2023-07-11） | `gptq.py`（`GPTQ.add_batch`、`GPTQ.fasterquant`） |
| mit-han-lab/llm-awq | `d6e797a42b9ef7778de8ee2352116e0f48a78d61`（2025-07-17） | `awq/quantize/auto_scale.py`（`get_act_scale`、`scale_ln_fcs`、`_search_module_scale`） |
| mit-han-lab/smoothquant | `c61476d728e42ae0d8a35e7e78494edcac3237b5`（2024-07-12） | `smoothquant/smooth.py`（`smooth_ln_fcs`、`smooth_ln_fcs_llama_like`）、`smoothquant/calibration.py`（`get_act_scales`） |
| jy-yuan/KIVI | `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`（2025-11-20） | `quant/new_pack.py`（`triton_quantize_and_pack_along_last_dim`、`_minmax_along_last_dim`）、`models/llama_kivi.py`（prefill / decode 两条路径、`transpose(2,3)` 的位置、`cuda_bmm_fA_qB_outer`） |

未读、留到第 8 节的：MXFP / microscaling 的 OCP 规范原文（Rouhani 2023）、QuaRot / Hadamard 旋转原文、FBGEMM 的 Llama 3 FP8 kernel、NVIDIA H100/H800 datasheet 的 FP8 峰值算力。

## 2. 核心机制与推导

### 2.1 两个 8 位浮点格式：完整数值特性

FP8 定义了两种编码，E4M3（4 位指数 3 位尾数）和 E5M2（5 位指数 2 位尾数），符号位各 1 位（论文 §3）。Table 1 逐项照录：

| | E4M3 | E5M2 |
|---|---|---|
| Exponent bias | 7 | 15 |
| Infinities | 不表示 | $S.11111.00_2$ |
| NaN | $S.1111.111_2$（只有一个尾数位型） | $S.11111.\{01,10,11\}_2$ |
| Zeros | $S.0000.000_2$ | $S.00000.00_2$ |
| Max normal | $S.1111.110_2 = 1.75\times 2^{8} = 448$ | $S.11110.11_2 = 1.75\times 2^{15} = 57344$ |
| Min normal | $S.0001.000_2 = 2^{-6}$ | $S.00001.00_2 = 2^{-14}$ |
| Max subnormal | $0.875\times 2^{-6}$ | $0.75\times 2^{-14}$ |
| Min subnormal | $2^{-9}$ | $2^{-16}$ |

**E4M3 为什么最大值是 448 而不是 240**（§3.1）：E4M3 故意偏离 IEEE-754——不表示无穷、NaN 只保留一个尾数位型，把 $1111_2$ 这个指数码腾出来给正常数，「extends the dynamic range by one extra power of 2, from 17 to 18 binades」，多出 256/288/320/352/384/416/448 七个可表示幅值；「The maximum representable magnitude without this modification would be 240」。论文还说明为什么不再多要一个 480：那需要打破正负零/NaN 的对称性，会破坏「用整数比较排序浮点」这类实现假设，收益不值得。E5M2 则完全遵循 IEEE，可以看成「少两位尾数的 FP16」，两者互转很直接。

**【补】动态范围与相对精度的数值。** 论文只给了 binade 数，把常用的几个量补齐：

- E4M3：可表示幅值区间 $[2^{-9},\,448]$，跨 18 个 binade（$2^{-9}\to 2^{9}$），动态范围 $448\cdot 2^{9}=2.29\times 10^{5}$。
- E5M2：$[2^{-16},\,57344]$，跨 32 个 binade，动态范围 $57344\cdot 2^{16}=3.76\times 10^{9}$。两者之比正好 $2^{14}=16384$。

对尾数 $m$ 位的浮点，在 binade $[2^e,2^{e+1})$ 内间距是 $2^{e-m}$，round-to-nearest 的绝对误差 $\le 2^{e-m-1}$，于是**相对误差与数值大小无关**，只在一个 binade 内在 $[2^{-m-1},\,2^{-m}]$ 之间摆动（binade 底部最差、顶部最好）：

$$
\text{E4M3}\ (m=3):\ \epsilon_{\text{rel}}\in[3.125\%,\,6.25\%],\qquad
\text{E5M2}\ (m=2):\ \epsilon_{\text{rel}}\in[6.25\%,\,12.5\%].
$$

也就是 **E4M3 的相对精度正好是 E5M2 的两倍，E5M2 的动态范围是 E4M3 的 $2^{14}$ 倍**。这一句就是「前向用 E4M3、反向用 E5M2」的全部内容：

- 前向的权重和激活经过 LayerNorm/RMSNorm 之后分布集中，一个张量里的值通常只跨几个 binade，18 个 binade 绰绰有余，缺的是尾数——所以要 E4M3。
- 反向的梯度跨层、跨 token 差好几个数量级，而且训练过程中整体量级会持续变小，容易下溢到 min subnormal 以下变成 0，缺的是指数——所以要 E5M2。论文 §3 的原话是「The recommended use of FP8 encodings is E4M3 for weight and activation tensors, and E5M2 for gradient tensors. While some networks can train with just the E4M3 or the E5M2 type, there are networks that require both types」。

**scaling 和 exponent bias 的关系**（§2、§3.2）。FP8 的动态范围不够覆盖「所有同类张量重要值的并集」，所以需要 per-tensor 的缩放因子：把高精度值先乘 $s$ 再 cast，使张量最大幅值接近格式最大可表示值，溢出的饱和到最大值；用完再乘 $1/s$ 还原。论文特别说明**不能照搬 FP16 AMP 的「溢出就跳过这一步并降 loss scale」**：FP8 动态范围窄得多，溢出频繁，会跳掉太多次更新。

per-tensor scale 与 per-tensor exponent bias 在数学上等价，但论文选择保留 IEEE 的固定 bias、把缩放交给软件：「the scaling factor can take on any real value (typically represented in higher precision), while programmable bias is equivalent to allowing only powers of 2」。**【补】** 反过来看这句话就得到一条实践规则：**如果把 scale 限制成 2 的整数次幂，缩放就是精确的（只改指数不动尾数），套一层再脱一层不引入任何误差**。这正是 DeepSeek-V3 在「同一份激活要按 1×128 和 128×1 两种 tile 各量化一次」的地方要求「all the scaling factors are round scaled, i.e., integral power of 2」（§3.3.3）的原因，也是 TE 的 `QParams.power_2_scale`、MXFP8 的 E8M0 scale、DeepGEMM SM100 的 packed UE8M0 的共同动机。

§4.3 给了一个直接的实验支撑：把 bf16 训练的 1.3B GPT-3 直接 cast 到 E4M3（无标定、只改 exponent bias），只量化 GEMM 输入时 bias 取 $[7,10]$ 都能追平 bf16（ppl 10.19）；但一旦把残差连接的加法输入也量化，**没有任何单一 bias 值够用**，bias=7 时 ppl 恶化到 12.59；改成每张量各自标定 scale（权重 per-channel、激活 per-tensor），两种情形分别是 10.29 和 10.44。结论：**张量越多地下沉到 FP8，per-tensor（乃至更细）的 scale 就越是必需**。

### 2.2 量化误差的基本模型：$\Delta^2/12$ 与它的两个推论

**【补，标准结果，几篇论文都默认没写】** 设均匀量化步长 $\Delta$，round-to-nearest 的误差 $e=Q(x)-x$ 落在 $[-\Delta/2,\Delta/2]$。在「高分辨率假设」下（$\Delta$ 远小于 $x$ 的变化尺度，$e$ 近似均匀分布且与 $x$ 独立）：

$$
\mathbb{E}[e]=0,\qquad
\operatorname{Var}[e]=\int_{-\Delta/2}^{\Delta/2}\frac{e^{2}}{\Delta}\,\mathrm{d}e
=\frac{1}{\Delta}\cdot\frac{2}{3}\Big(\frac{\Delta}{2}\Big)^{3}=\frac{\Delta^{2}}{12}.
$$

**推论一：信噪比与位宽、与「离群倍数」的换算。** 对称 absmax 的 $N$ bit 整数量化里 $\Delta = 2\max|x|/(2^{N}-1)\approx \max|x|/2^{N-1}$（SmoothQuant Eq. 1、LLM.int8() §2.1 都是这个式子）。记信号标准差 $\sigma$、**峰值因子** $\rho=\max|x|/\sigma$，则

$$
\mathrm{SQNR}=\frac{\sigma^{2}}{\Delta^{2}/12}
=\frac{12\sigma^{2}\cdot 4^{\,N-1}}{\rho^{2}\sigma^{2}}
=\frac{3\cdot 4^{N}}{\rho^{2}},
\qquad
\mathrm{SQNR}_{\mathrm{dB}}=6.02N+4.77-20\log_{10}\rho .
$$

两条读法：**每多 1 bit 换 6.02 dB；$\rho$ 每翻一倍就吃掉整整 1 bit**。LLM 激活里离群通道比普通通道大约 $100\times$（SmoothQuant §3 观察 2：「The scale of outliers in activations is $\sim100\times$ larger than most of the activation values」），$\log_2 100 = 6.64$，所以 **INT8 对非离群通道只剩约 1.4 个有效 bit**。SmoothQuant 用另一种说法给出同一个数：「suppose the maximum magnitude of channel $i$ is $m_i$, and the maximum value of the whole matrix is $m$, the effective quantization levels of channel $i$ is $2^{8}\cdot m_i/m$」，$m/m_i=100$ 时是 2.56 个格子，论文写「2-3」。两条路算出同一个数，可以互相印证。

**推论二：粒度变细为什么让误差变小。** 缩放粒度唯一影响的量就是 $\Delta$，而 $\Delta$ 正比于**这个缩放组内的最大幅值**。设线性层 $\mathbf{Y}=\mathbf{X}\mathbf{W}$，$\mathbf{X}\in\mathbb{R}^{T\times C_i}$（$T$ 个 token、$C_i$ 个输入通道），$\mathbf{W}\in\mathbb{R}^{C_i\times C_o}$（SmoothQuant §2 的记号）。四种粒度：

| 粒度 | 一个 scale 覆盖的元素 | $\Delta \propto$ | scale 个数 |
|---|---|---|---|
| per-tensor | $T\times C_i$ 全部 | $\max_{t,j}\lvert X_{tj}\rvert$ | 1 |
| per-token（激活按行） | 一行 $C_i$ 个 | $\max_{j}\lvert X_{tj}\rvert$ | $T$ |
| per-channel（激活按列 / 权重按输出通道） | 一列 $T$ 个 | $\max_{t}\lvert X_{tj}\rvert$ | $C_i$ |
| per-block / per-tile（$1\times G$ 或 $G\times G$） | 组内 $G$ 或 $G^2$ 个 | 组内 $\max$ | $TC_i/G$ 等 |

**【补】无离群时的收益也不小。** 若 $X_{tj}$ 近似 iid 高斯，$n$ 个样本的最大绝对值期望 $\approx\sigma\sqrt{2\ln n}$，于是 $\Delta\propto\sqrt{2\ln n}$，误差按 $\sqrt{\ln n}$ 缓慢增长。从 per-tensor（$n=4096^2\approx1.7\times10^7$，$\sqrt{2\ln n}=5.77$）换成 128 元素的 tile（$\sqrt{2\ln 128}=3.11$），$\Delta$ 小 1.86 倍，$5.4$ dB，接近 1 个 bit。**有离群时收益是量级性的**：per-tensor 下所有元素都为全局最大值买单；1×128 tile 下，只有含离群元素的那 $1/(C_i/128)$ 个块受害，其余块的 $\Delta$ 按本地 max 算。

**【补】per-token 为什么救不了激活。** 关键是离群**沿通道方向持久**（LLM.int8() §4、SmoothQuant §3 观察 3：「If one channel has an outlier, it persistently appears in all tokens」）。写成模型 $X_{tj}=c_j z_{tj}$，$z$ 同分布、$c_j$ 是通道尺度且少数 $c_j$ 极大：

- per-token：$\Delta_t\propto\max_j c_j\lvert z_{tj}\rvert\approx \max_j c_j$——**每一行都会横穿离群列**，所以每一行的 max 都被离群通道支配，等价于 per-tensor。
- per-channel：$\Delta_j\propto c_j\max_t\lvert z_{tj}\rvert$——每个通道只为自己的 $c_j$ 买单，相对误差跟通道无关，是最优解。

SmoothQuant Table 1 是这段推理的实测（OPT，四个 zero-shot 任务平均正确率）：OPT-13B，FP16 65.6%，INT8 per-tensor 33.0%，**per-token 33.0%（几乎零改善）**，per-channel 65.6%（完全恢复）。

### 2.3 硬件约束：scale 只能放在 GEMM 的外维

上一节的结论是「激活应该 per-channel」，但这条路在标准 INT8/FP8 Tensor Core GEMM 上走不通，原因是纯粹的硬件形状问题（SmoothQuant §3 末尾 + Figure 3）：

> per-channel activation quantization does not map well to hardware-accelerated GEMM kernels, that rely on a sequence of operations executed at a high throughput (e.g., Tensor Core MMAs) and do not tolerate the insertion of instructions with a lower throughput (e.g., conversions or CUDA Core FMAs) in that sequence. In those kernels, scaling can only be performed along the outer dimensions of the matrix multiplication.

写成公式（SmoothQuant Eq. 2）：

$$
\mathbf{Y}=\operatorname{diag}(\mathbf{\Delta}_{\mathbf{X}}^{\text{FP16}})\cdot(\bar{\mathbf{X}}^{\text{INT8}}\bar{\mathbf{W}}^{\text{INT8}})\cdot\operatorname{diag}(\mathbf{\Delta}_{\mathbf{W}}^{\text{FP16}}).
$$

只有当 scale 沿**外维**（激活的 token 维 $T$、权重的输出通道维 $C_o$）变化时，它才能提到矩阵乘外面、在 epilogue 里一次乘完；沿**内维**（$C_i$，即 reduction 维）变化的 scale 必须在累加循环内部逐项施加。LLM.int8() 的 vector-wise 量化（Eq. 7）正是这个约束下的最优形态：激活按行、权重按列，反量化就是外积 $\mathbf{c}_x\otimes\mathbf{c}_w$。

这条约束是后面所有方案的分岔点：

- **SmoothQuant**：接受约束，通过等价变换把难度从内维搬到外维（§2.9）。
- **AWQ / GPTQ**：绕开约束——激活根本不量化（W4A16），scale 只作用在权重上。
- **LLM.int8()**：把违反约束的那 $\le 7$ 个通道整列拆出来走 FP16（§2.4）。
- **DeepSeek-V3**：正面付账——把 scale 放在内维上，但让它每 128 个元素才变一次，正好和 Tensor Core → CUDA Core 的 promotion 间隔对齐，于是「逐项施加」的代价被摊薄（§2.6）。

### 2.4 离群通道：LLM.int8() 到底发现了什么

**判定标准**（§4.1，原文）：一个特征维 $h_i$ 被算作离群特征，要同时满足三条——幅值至少 6.0；在至少 25% 的层里出现；在至少 6% 的序列维（token 位置）上出现。三个阈值都是用 125M 这个最小模型标定出来的（125M 上只有一个特征能过线，第二常见的离群只出现在 2% 的层里）。统计只在注意力的 Q/K/V/O 投影和 FFN 的升维层上做，忽略注意力函数本身和 FFN 的降维层。

**发现**（§1、§4.2）：

1. **相变**：按参数量看，6B → 6.7B 之间，受影响的层比例从 65% 跳到 100%，受影响的序列维从 35% 跳到 75%（Figure 3a）。这个跳变点和量化方法开始崩的点重合。
2. **按困惑度看是平滑的**：改用 C4 困惑度做横轴，离群的出现是随困惑度下降的指数曲线（Figure 3b），离群特征的**数量**对困惑度严格单调，对参数量却不单调（Figure 4b）。作者的结论是「emergence is not only about model size but about perplexity」。
3. **极其系统**：6.7B、序列长 2048 时，整个 transformer 每条序列约有 **150k 个离群值，但它们集中在仅 6 个隐藏维上**；13B 以内的模型离群维不超过 7 个（$|O|\le 7$）。占全部特征的约 0.1%。
4. **幅值**：附录 C Table 4——离群维的幅值比其他维的最大幅值大 **3–20 倍**，其他维通常在 $[-3.5,3.5]$；离群通常**单边**（只正或只负，非对称分布）。
5. **它们不可删**：把这 $\le 7$ 个维置零，top-1 softmax 概率从约 40% 掉到约 20%，验证困惑度恶化 **600–1000%**；随机置零同样多的维，概率只掉 0.02–0.3%，困惑度只涨 0.1%。

**为什么让 per-tensor 激活量化失效**（§4.2 结论 3、§4.3）：「the range of the quantization distribution is too large so that most quantization bins are empty and small quantization values are quantized to zero, essentially extinguishing information」；而且「row-wise and vector-wise quantization scale each hidden state sequence dimension $s$ (rows) and because outliers occur in the feature dimension $h$ (columns), both methods cannot deal with these outliers effectively」——这正是 §2.2 推论二的实测版本。

离群的单边性还解释了一个副产品：zeropoint（非对称）量化能把单边离群塞进完整的 $[-127,127]$ 区间，所以在 Table 1 里明显优于 absmax；但一旦上了混合精度分解，这个优势就消失了（离群已经不走 INT8 了）。

**解法**（Eq. 8）：把有离群的维集合 $O=\{i:\exists\,\lvert X_{\cdot i}\rvert>\alpha\}$（取 $\alpha=6.0$）单独拎出来走 FP16，其余 99.9% 走 INT8 vector-wise：

$$
\mathbf{C}_{f16}\approx\sum_{h\in O}\mathbf{X}^{h}_{f16}\mathbf{W}^{h}_{f16}
\;+\;\mathbf{S}_{f16}\cdot\sum_{h\notin O}\mathbf{X}^{h}_{i8}\mathbf{W}^{h}_{i8}.
$$

因为 $|O|\le 7$，额外显存约 0.1%。

### 2.5 训练侧路线一：per-tensor 的 delayed / current scaling（TransformerEngine）

FP8 训练的第一代做法是**每张量一个 scale**，问题变成「这个 scale 从哪来」。TE 的 `DelayedScaling` recipe（`transformer_engine/common/recipe/__init__.py`）给的答案是：**用历史 amax 推断当前 scale**。

字段（默认值来自源码）：`margin=0`、`fp8_format=Format.HYBRID`、`amax_history_len=1024`、`amax_compute_algo="max"`、`reduce_amax=True`。`Format` 的定义直接编码了 §2.1 的两个最大值：

```python
E4M3  = _FormatHelper(max_fwd=448,   max_bwd=448)
E5M2  = _FormatHelper(max_fwd=57344, max_bwd=57344)
HYBRID = _FormatHelper(max_fwd=E4M3.max_fwd, max_bwd=E5M2.max_bwd)
```

即 HYBRID = 前向 E4M3、反向 E5M2，正是 FP8 formats 论文 §3 的推荐。`__post_init__` 里有一条硬断言：`assert self.fp8_format != Format.E5M2, "Pure E5M2 training is not supported."`——**纯 E5M2 训练是被禁止的**，尾数太少。

scale 的计算（`quantization.py::_default_sf_compute`，docstring 列了四种情形）：

$$
s=\frac{\text{FP8}_{\max}}{\mathrm{amax}}\cdot 2^{-\text{margin}},
$$

`amax==0` 或 `amax` 非有限时沿用上一次的 scale；$s$ 溢出到 inf 时钳到 FP32 最大值。amax 从长度 1024 的环形历史里取 max（`_default_get_amax_and_update_history`），每步 `torch.roll(amax_history, -1, 0)` 后把第 0 槽清零（`_update_amax_history`）。`reduce_amax=True` 时还要在 DP/TP 组里 all-reduce，保证各 rank 的 scale 一致（否则 checkpoint 必须每个 rank 都存）。

**【补】delayed 和 current 的取舍。** TE 同时提供 `Float8CurrentScaling`（per-tensor，当步算 amax）。delayed 的代价是**滞后**：当张量量级突然变大（训练早期、loss spike、长尾 token），上一步的 scale 偏小，这一步就溢出饱和；current 的代价是**多一次全张量归约**——要先读完整个张量求 amax 才能开始 cast，这一步无法和产生该张量的 kernel 融合。这条取舍的推理是我补的，源码没有明说（见 §8）；但可以从两条旁证支持：(a) DeepSeek-V3 §3.3.2 明确说他们改用 online（current）量化，理由是「to ensure accurate scales and simplify the framework」，而他们能这么做的前提是量化组只有 1×128，amax 归约是块内局部的、非常便宜；(b) Llama 3 §6.2 用 dynamic（即 current）scaling 并专门「optimizing our CUDA kernels to reduce the overhead of calculating the scales」，说明这个开销是真实的。

TE 的另外三个 recipe 反映了硬件的演进：`Float8CurrentScaling`（per-tensor 在线）、`MXFP8BlockScaling`（每 32 个连续值一个 E8M0 scale，即 2 的幂，Blackwell 起）、`Float8BlockScaling`（可配 1D/2D 块，`block_len = 128`）。后者的默认字段正是 DeepSeek-V3 那套：

```python
x_block_scaling_dim: int = 1      # 激活 1×128
w_block_scaling_dim: int = 2      # 权重 128×128
grad_block_scaling_dim: int = 1   # 梯度 1×128
fp8_gemm_fprop / dgrad / wgrad: MMParams(use_split_accumulator=True)
```

`__post_init__` 里三条断言：`"2D by 2D block gemm not supported"`（两个操作数不能都用 2D 块）、以及三个 GEMM 都强制 `use_split_accumulator=True`，docstring 写明「FP8 block scaling requires split accumulation for numerical accuracy」。这正是下一节的主题。

### 2.6 训练侧路线二：DeepSeek-V3 的细粒度量化 + 两级累加

#### 2.6.1 混合精度框架：哪些算子下沉、哪些留高精度

（§3.3.1）三个 GEMM——Fprop（前向）、Dgrad（对激活的反传）、Wgrad（对权重的反传）——全部走 FP8，输入 FP8、输出 BF16 或 FP32，「theoretically doubles the computational speed compared with the original BF16 method」；Wgrad 走 FP8 还带来一个副产品：**前向的激活可以直接以 FP8 存下来给反向用**。

保持原精度（BF16/FP32）的部分，原文逐条列出：**embedding 模块、output head、MoE gating、归一化算子、注意力算子**。理由是两类——对低精度敏感的，和本来就便宜、升精度也不心疼的。此外 **master weights、weight gradients、optimizer states 一律高精度**，靠 DP 维度的 sharding 摊掉显存。

#### 2.6.2 为什么激活 1×128 tile、权重 128×128 block

（§3.3.2 Fine-Grained Quantization）动机就是 §2.2/§2.4：per-tensor 的做法「makes low-precision training highly sensitive to activation outliers」。改成：

- **激活**：$1\times 128$ tile，即**每个 token 的每 128 个通道**共享一个 scale；
- **权重**：$128\times 128$ block，即**每 128 个输入通道 × 128 个输出通道**共享一个 scale。

**【补】为什么两边粒度不一样，四个理由。**

1. **权重没有 token 轴**。$\mathbf{W}$ 的两个维度都是通道维，2D 块在两个方向上都能限制离群的影响范围；激活的行是 token，token 之间的量级差异是真实信号（长尾 token 的激活会大得多），不该被混进一个 scale。
2. **权重在一步内是静态的，激活不是**。权重的 128×128 块 scale 一次算好，Fprop（$\mathbf{W}$ 作右乘）和 Dgrad（$\mathbf{W}^\top$ 作右乘）可以共用同一份 scale，只需要转置；这是 2D 块最直接的好处。
3. **1×128 恰好让 scale 在 K 循环里是常数**。GEMM $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top$ 沿 $C_i$ 归约。把 $C_i$ 切成 128 一段：$\mathbf{X}$ 的一段是「一行 × 128 列」，正好一个 scale；$\mathbf{W}$ 的一段是「128 输出通道 × 128 输入通道」，也正好一个 scale。于是在每个 K-chunk 内，A、B 的 scale 都是标量，可以在 chunk 边界一次性乘上去（见 §2.6.4 的 DeepGEMM 代码）。
4. **实测：激活梯度用 128×128 会发散**（附录 B.2）。作者试过把 Dgrad 相关的所有张量都按 128×128 块量化（好处是反向只需转置，不需要重新量化），结果 **16B 的 MoE 模型训到约 300B token 时模型发散**。原文假设：「activation gradients are highly imbalanced among tokens, resulting in token-correlated outliers (Xi et al., 2023). These outliers cannot be effectively managed by a block-wise quantization approach.」——128×128 块把 128 个 token 混在一个 scale 里，一个「热」token 的离群会抬高其余 127 个 token 的 $\Delta$；$1\times 128$ 把它关在一个 token 里。

**代价**：$1\times 128$ 的粒度和 reduction 方向绑死，而前向、Dgrad、Wgrad 三个 GEMM 的 reduction 方向不同。§3.3.3(1) 明说，注意力后那个 Linear 的输入激活「will be converted from an 1x128 quantization tile to an 128x1 tile in the backward pass. To avoid introducing extra quantization error, all the scaling factors are round scaled, i.e., integral power of 2」——**同一份数据被量化两次，靠 2 的幂 scale 保证第二次量化不叠加第一次的缩放误差**（呼应 §2.1 的补充）。TE 的 `Float8BlockScaling` / `MXFP8BlockScaling` docstring 给了同一件事的另一种处理：「the quantized tensor and its transpose are not numerically equivalent. Due to this, when Transformer Engine needs both the FP8 tensor and its transpose ..., during the quantization both versions are computed from the high precision input to avoid double quantization errors」——两份都从高精度原件生成，不从彼此转换。

#### 2.6.3 Tensor Core 的 14 位累加：问题与 promotion

（§3.3.2 Increasing Accumulation Precision，以及 §5「对硬件厂商的建议」里更细的一段）

> we observe that the accumulation precision of FP8 GEMM on NVIDIA H800 GPUs is limited to retaining around 14 bits, which is significantly lower than FP32 accumulation precision. This problem will become more pronounced when the inner dimension K is large ... Taking GEMM operations of two random matrices with K = 4096 for example, in our preliminary test, the limited accumulation precision in Tensor Cores results in a maximum relative error of nearly 2%.

§5 那段把硬件行为写得更明确：

> After aligning 32 mantissa products by right-shifting based on the maximum exponent, the Tensor Core only uses the highest 14 bits of each mantissa product for addition, and truncates bits exceeding this range. The accumulation of addition results into registers also employs 14-bit precision.

**【补】这 14 位为什么会伤人。** 两个 E4M3 相乘，各自 $1+3=4$ 位有效数字，乘积 8 位有效数字。硬件把一批乘积按最大指数右移对齐后，只保留最高 14 位相加，也就是**比当前最大项低超过 $14-8=6$ 个 binade 的项，其有效位会被整体移出窗口**。而在 $K$ 项随机求和里，部分和会长到约 $\sqrt{K}$ 倍单项大小：$K=4096$ 时 $\sqrt{K}=64=2^{6}$——**恰好踩在 6 个 binade 的边界上**。这就解释了原文那句「$K$ 越大问题越明显」，以及 $K=4096$ 这个具体例子。误差量级也对得上：单次加法相对误差 $\sim 2^{-14}$，$K$ 次随机游走式累积 $\sqrt{K}\cdot 2^{-14}=64/16384\approx0.4\%$，最坏情形同向累积 $K\cdot 2^{-14}\approx 25\%$，实测最大相对误差 2% 落在两者之间。（这段推理是我补的，硬件细节只到论文那两句为止，见 §8。）

**promotion 的做法**（§3.3.2，引 Thakkar 2023 即 CUTLASS）：MMA 在 Tensor Core 上以受限位宽累加，**每累到 $N_C$ 个元素就把中间结果拷进 CUDA Core 的 FP32 寄存器做全精度累加**。而「fine-grained quantization applies per-group scaling factors along the inner dimension K. These scaling factors can be efficiently multiplied on the CUDA Cores as the dequantization process with minimal additional computational cost」——**反量化和 promotion 是同一个动作，所以细粒度 scale 是搭便车的**。

$N_C=128$ 的来历：「setting $N_C=128$ elements, equivalent to 4 WGMMAs, represents the minimal accumulation interval that can significantly improve precision without introducing substantial overhead」。（Hopper 的 FP8 WGMMA 是 `m64nNk32`，128/32 = 4，与 DeepGEMM 源码一致，见 §3。）

**开销**：promotion 会降低单个 warpgroup 的 WGMMA 发射率；H800 上通常有两个 warpgroup 并存，「while one warpgroup performs the promotion operation, the other is able to execute the MMA operation」，两者重叠，Tensor Core 利用率保住。**注意方向：promotion 是花时间买精度，不是省时间。**

§5 里作者还把这件事定性为硬件缺陷的将就：「it is merely a compromise due to the Hopper architecture's hardware deficiency in FP8 GEMM accumulation precision」，并建议未来芯片让 Tensor Core 直接接收 scaling factor、在内部完成 group scaling 的 MMA，「avoiding frequent data movements」。

#### 2.6.4 Mantissa over Exponents：为什么 DeepSeek 全用 E4M3

（§3.3.2）与 NVIDIA/Peng 2023 的 hybrid 方案（Fprop 用 E4M3、Dgrad/Wgrad 用 E5M2）不同，**DeepSeek-V3 所有张量都用 E4M3**。理由一句话：

> We attribute the feasibility of this approach to our fine-grained quantization strategy, i.e., tile and block-wise scaling. By operating on smaller element groups, our methodology effectively shares exponent bits among these grouped elements, mitigating the impact of the limited dynamic range.

**【补】把这句话翻译成数字。** 一个 per-group 的 FP32 scale 相当于给这一组数额外配了一个共享的、任意精度的指数。E4M3 自身只有 18 个 binade，但组内数据的动态范围通常远小于整个张量的动态范围——梯度跨层差几个数量级，可组内的 128 个元素往往只跨几个 binade。于是「张量级动态范围」由 scale 承担，「组内动态范围」由格式的 4 位指数承担，格式的位预算就可以全押在尾数上，换来 2 倍的相对精度。这就是「细粒度 scaling 让格式选择从『范围 vs 精度』变成『精度优先』」的机制。

#### 2.6.5 低精度存储与通信（§3.3.3）

- **优化器状态**：AdamW 的一阶、二阶矩用 BF16 而非 FP32，「without incurring observable performance degradation」；但 **master weights 和用于梯度累加的 gradients 仍是 FP32**。
- **激活**：Wgrad 走 FP8 → Linear 的输入激活以 FP8 缓存。两个例外：(1) 注意力之后那个 Linear 的输入，因为还要参与注意力的反向，敏感，用**定制的 E5M6 格式**，且 scale 取 2 的幂（因为反向要换成 128×1 tile）；(2) MoE 里 SwiGLU 的输入按 FP8 细粒度缓存，输出反向时重算。
- **通信**：MoE up-projection 之前的激活先量化成 FP8 再 dispatch（与 FP8 Fprop 兼容），scale 取 2 的幂；down-projection 之前的激活梯度同理。**combine 方向前后向都保持 BF16**。

**【补】把这些数摆进显存账本。** 经典混合精度 + Adam 是每参数 $2+2+4+4+4=16$ B（见 `llm-dp-zero.mdx`）。DeepSeek-V3 的配置换成：FP8 权重副本 1 + FP32 梯度 4 + FP32 master 4 + BF16 一阶矩 2 + BF16 二阶矩 2 $=13$ B。**FP8 训练几乎不改静态那三行**（16 → 13，19%），真正的收益全在**激活减半、all-to-all 字节数减半、GEMM 吞吐翻倍**上。这个 13 是我按原文描述算的，论文没有直接给这个数（是否另存一份 BF16 权重未说明），见 §8。

### 2.7 推理侧的另一个瓶颈：为什么权重量化管的是带宽

推理的两个阶段性质完全不同，AWQ §4.1 用 roofline 把这件事量化了（Llama-2-7B / LLaMA-7B，RTX 4090，batch=1）：

- 生成 20 个 token 要 310 ms，而 prefill 200 个 token 只要 10 ms——**decode 才是大头**（Figure 3a）。
- 4090 峰值算力 165 TFLOPS、带宽 1 TB/s，脊点在 165 FLOP/Byte；**FP16 decode 的算术强度约为 1**（Figure 3b）。差两个数量级，纯粹访存受限。
- 访存里**权重占绝对主导**，激活的字节数小几个数量级（Figure 3c）。

结论：「Since the FLOPs of a given model is fixed, the only way to improve the peak performance is to reduce the total amount of memory traffic」。W4 把算术强度提到约 4 FLOP/Byte，理论峰值从 1 TFLOPS 到 4 TFLOPS。

GPTQ 把同一件事从另一头说透（§1 限制、§6、附录 A.2.2）：

- 「our method obtains speedups from reduced memory movement, and does not lead to computational reductions」；
- 「our method currently does not provide speedups for the actual multiplications, due to the lack of hardware support for mixed-precision operands (e.g. FP16 x INT4)」；
- kernel 的做法是「quantized-matrix full-precision-vector product kernel which performs a matrix vector product by dynamically dequantizing weights when needed. Most notably, this does not require any activation quantization」；
- **大 batch / prefill 场景不适用**：「For non-generative and large-batch applications, operations may be compute- rather than memory-bound and our kernels thus not directly applicable. Instead, one could simply decompress the matrix before performing the corresponding matrix-matrix calculations: this takes <1.5ms on an A100 ... compared to 76ms ... for the subsequent OPT-175B FC2 layer computation with batchsize 16×1024 tokens.」

**所以 W4A16 与 W8A8 是两个赛道**：W4A16（GPTQ/AWQ）优化的是 **小 batch decode 的延迟和单卡放得下**，不加速矩阵乘；W8A8（SmoothQuant）优化的是 **compute-bound 阶段的吞吐**，因为它真的用上了 INT8 GEMM，代价是必须解决激活量化（也就是 §2.4 的离群问题）。KV cache 量化则是第三个赛道：它既省显存（换 batch size）又省 decode 时读 KV 的带宽。

### 2.8 GPTQ：从 OBS/OBQ 的二阶误差到逐列量化

#### 2.8.1 目标函数与 Hessian

**层重构目标**（§3 Eq. 1）：对每个线性层，用一小批标定数据的输入 $\mathbf{X}$，找量化后的 $\widehat{\mathbf{W}}$ 使输出误差最小：

$$
\arg\min_{\widehat{\mathbf{W}}}\;\lVert \mathbf{W}\mathbf{X}-\widehat{\mathbf{W}}\mathbf{X}\rVert_2^2 .
$$

**【补】这个目标对每一行可分，且是精确二次型。** 记一行为 $\mathbf{w}\in\mathbb{R}^{1\times d_{\text{col}}}$、扰动 $\boldsymbol{\delta}=\widehat{\mathbf{w}}-\mathbf{w}$，则

$$
\lVert \boldsymbol\delta\mathbf{X}\rVert_2^2=\boldsymbol\delta\,(\mathbf{X}\mathbf{X}^{\top})\,\boldsymbol\delta^{\top}
=\tfrac12\,\boldsymbol\delta\,\mathbf{H}\,\boldsymbol\delta^{\top},\qquad \mathbf{H}=2\mathbf{X}\mathbf{X}^{\top}.
$$

这里 **$\mathbf{H}$ 是这个重构目标的精确 Hessian，不是全模型损失的 Hessian 近似**；一旦接受「逐层重构」这个代理目标，二阶信息就是精确的、而且只依赖输入不依赖权重（这一点在 Step 1 里至关重要）。

#### 2.8.2 OBS/OBQ 的一步：约束优化的解

论文直接给出结果（§3 Eq. 2），推导补上：

固定第 $q$ 个权重到量化格点，即约束 $\delta_q = \operatorname{quant}(w_q)-w_q \triangleq c$，在此约束下最小化 $\tfrac12\boldsymbol\delta\mathbf{H}\boldsymbol\delta^{\top}$。拉格朗日函数 $\mathcal{L}=\tfrac12\boldsymbol\delta\mathbf{H}\boldsymbol\delta^{\top}-\lambda(\delta_q-c)$：

$$
\frac{\partial\mathcal{L}}{\partial\boldsymbol\delta}= \mathbf{H}\boldsymbol\delta^{\top}-\lambda\mathbf{e}_q=0
\;\Longrightarrow\;
\boldsymbol\delta^{\top}=\lambda\,\mathbf{H}^{-1}_{:,q},
$$

代回约束 $\delta_q=\lambda[\mathbf{H}^{-1}]_{qq}=c$ 得 $\lambda=c/[\mathbf{H}^{-1}]_{qq}$，于是

$$
\boxed{\;\boldsymbol\delta_F=-\frac{w_q-\operatorname{quant}(w_q)}{[\mathbf{H}^{-1}_F]_{qq}}\cdot(\mathbf{H}^{-1}_F)_{:,q}\;}
$$

与论文 Eq. 2 的第二式一致。把 $\boldsymbol\delta$ 代回目标得到这一步的误差增量：

$$
\tfrac12\boldsymbol\delta\mathbf{H}\boldsymbol\delta^{\top}
=\tfrac12\lambda^{2}\,\mathbf{e}_q^{\top}\mathbf{H}^{-1}\mathbf{H}\mathbf{H}^{-1}\mathbf{e}_q
=\tfrac12\lambda^{2}[\mathbf{H}^{-1}]_{qq}
=\frac{1}{2}\cdot\frac{(\operatorname{quant}(w_q)-w_q)^2}{[\mathbf{H}^{-1}_F]_{qq}},
$$

这正是 Eq. 2 第一式那个 $\arg\min$ 的判据（OBQ 每步贪心地挑误差增量最小的权重）。

量化完 $w_q$ 之后要把它从「待定集合 $F$」里删掉，即删掉 $\mathbf{H}$ 的第 $q$ 行列。论文用一步高斯消元直接在逆上做（Eq. 3）：

$$
\mathbf{H}^{-1}_{-q}=\Big(\mathbf{H}^{-1}-\frac{1}{[\mathbf{H}^{-1}]_{qq}}\mathbf{H}^{-1}_{:,q}\mathbf{H}^{-1}_{q,:}\Big)_{-p}.
$$

OBQ 的复杂度是 $O(d_{\text{row}}\cdot d_{\text{col}}^{3})$——ResNet-50（25M 参数）约 1 小时，十亿级模型完全不可行。

#### 2.8.3 Step 1：任意顺序 → 复杂度掉一个维度

（§4 Step 1）观察：贪心顺序相比任意固定顺序的收益「generally small, in particular on large, heavily-parametrized layers」。作者给的解释是一种平衡——贪心确实让「个体误差大」的权重变少，但那些权重被推到最后量化时，能用来补偿的自由权重也所剩无几。

一旦所有行用**同一个顺序**，关键性质就出现了：$\mathbf{H}_F$ 只依赖 $\mathbf{X}_F$，**与权重无关**，所以所有行共享同一个 $\mathbf{H}_F^{-1}$，Eq. 3 只需执行 $d_{\text{col}}$ 次而不是 $d_{\text{row}}\cdot d_{\text{col}}$ 次：

$$
O(d_{\text{row}}d_{\text{col}}^{3})\;\longrightarrow\;O(\max\{d_{\text{row}}d_{\text{col}}^{2},\,d_{\text{col}}^{3}\}),
$$

即快了 $\min\{d_{\text{row}},d_{\text{col}}\}$ 倍。

#### 2.8.4 Step 2：Lazy batch update 解决的是带宽

（§4 Step 2）「a direct implementation ... will not be fast in practice, because the algorithm has a relatively low compute-to-memory-access ratio. For example, Equation (3) needs to update all elements of a potentially huge matrix using just a few FLOPs for each entry.」——每次量化一列，要对整个 $\mathbf{W}$ 和 $\mathbf{H}^{-1}$ 做一次 rank-1 更新，算术强度约等于 1，纯访存受限。

解法基于一个观察：**第 $i$ 列的最终舍入决策只受作用在这一列上的更新影响**，对更靠后列的更新此刻无关紧要。于是取 $B=128$ 列一批，批内只更新这 128 列和 $\mathbf{H}^{-1}$ 对应的 $B\times B$ 块；一批做完再用多权重版本（Eq. 4、Eq. 5）一次性更新剩余部分：

$$
\boldsymbol\delta_F=-(\mathbf{w}_Q-\operatorname{quant}(\mathbf{w}_Q))\big([\mathbf{H}_F^{-1}]_{QQ}\big)^{-1}(\mathbf{H}_F^{-1})_{:,Q},
$$
$$
\mathbf{H}^{-1}_{-Q}=\Big(\mathbf{H}^{-1}-\mathbf{H}^{-1}_{:,Q}([\mathbf{H}^{-1}]_{QQ})^{-1}\mathbf{H}^{-1}_{Q,:}\Big)_{-Q}.
$$

「Although this strategy does not reduce the theoretical amount of compute, it effectively addresses the memory-throughput bottleneck. This provides an order of magnitude speedup for very large models」——**128 个 rank-1 更新被合成一次 $d_{\text{row}}\times B$ 乘 $B\times(d_{\text{col}}-i)$ 的 GEMM。**

#### 2.8.5 Step 3：Cholesky 解决的是数值

（§4 Step 3）问题：反复应用 Eq. 5（里面还带一次矩阵求逆）会累积数值误差，$\mathbf{H}_F^{-1}$ 可能变成不定矩阵，「can cause the algorithm to aggressively update the remaining weights in incorrect directions, resulting in an arbitrarily-bad quantization」；而且「the probability of this happening increases with model size: concretely, it almost certainly occurs for at least a few layers on models that are larger than a few billion parameters」。小模型加阻尼（$\lambda=$ 对角均值的 1%）就够，大模型不够。

关键观察：量化第 $q$ 个权重时，从 $\mathbf{H}^{-1}_{F_q}$ 需要的**只有第 $q$ 行、从对角线开始往右的部分**。而「the row removal via (3) for our symmetric $\mathbf{H}^{-1}$ essentially corresponds to taking a Cholesky decomposition」，于是可以一次性用高度优化的 Cholesky kernel 把所有需要的行预先算出来。

**【补】把「本质上对应」补成等式。** 设 $\mathbf{U}$ 是 $\mathbf{H}^{-1}$ 的上三角 Cholesky 因子，$\mathbf{H}^{-1}=\mathbf{U}^{\top}\mathbf{U}$。把下标分成已量化的前块 $P=\{1..j-1\}$ 和待定的后块 $S=\{j..d\}$。对 $\mathbf{U}^{\top}$（下三角）用标准的 Cholesky–Schur 关系，$\mathbf{H}^{-1}$ 关于 $P$ 的 Schur 补等于 $\mathbf{U}_{SS}^{\top}\mathbf{U}_{SS}$。另一方面由分块求逆恒等式，

$$
(\mathbf{H}^{-1})_{SS}-(\mathbf{H}^{-1})_{SP}\big((\mathbf{H}^{-1})_{PP}\big)^{-1}(\mathbf{H}^{-1})_{PS}=(\mathbf{H}_{SS})^{-1}=\mathbf{H}^{-1}_{F_j}.
$$

两式相等，取第一行（$i=j$）：

$$
\boxed{\;[\mathbf{H}^{-1}_{F_j}]_{jj}=U_{jj}^{2},\qquad [\mathbf{H}^{-1}_{F_j}]_{jk}=U_{jj}U_{jk}\ (k\ge j).\;}
$$

代进 Eq. 2 的更新式：

$$
\delta_k=-\frac{w_j-q_j}{[\mathbf{H}^{-1}_{F_j}]_{jj}}\,[\mathbf{H}^{-1}_{F_j}]_{jk}
=-\frac{w_j-q_j}{U_{jj}^{2}}\cdot U_{jj}U_{jk}
=-\underbrace{\frac{w_j-q_j}{U_{jj}}}_{\text{代码里的 err1}}\cdot\,U_{jk},
$$

误差增量 $\tfrac12 (w_j-q_j)^2/U_{jj}^{2}$。**这两条正是 `gptq.py` 里那三行的样子**（见 §3.4）。论文 Algorithm 1 里写的 $[\mathbf{H}^{-1}]_{jj}$、$\mathbf{H}^{-1}_{j,j:}$ 都是「已被 `Cholesky(H^{-1})^T` 覆盖之后的 $\mathbf{H}^{-1}$」，也就是这里的 $U$，读伪代码时容易误解成真的逆矩阵元素——这是一个值得在正文里点破的坑。

### 2.9 AWQ：按激活选显著权重，用等价缩放代替混合精度

#### 2.9.1 显著权重要按激活挑，不是按权重挑

（§3.1 Table 1，OPT，INT3-g128，WikiText 困惑度）

| | FP16 | RTN | 按**激活**留 1% FP16 | 按**权重**留 1% | **随机**留 1% |
|---|---|---|---|---|---|
| OPT-1.3B | 14.62 | 119.00 | **16.91** | 98.55 | 109.38 |
| OPT-6.7B | 10.86 | 23.54 | **11.39** | 22.37 | 24.23 |
| OPT-13B | 10.13 | 46.04 | **10.43** | 48.96 | 42.00 |

**按权重幅值挑和随机挑一样没用**。原因是目标函数：输出误差是 $\lVert\Delta\mathbf{W}\cdot\mathbf{X}\rVert$，权重通道 $j$ 的误差贡献是「$\Delta W_{:,j}$ 乘上 $X_{j,:}$」。一个 $|w|$ 很大但对应激活很小的通道，误差被 $x$ 乘没了；反过来，激活大的通道即使权重不大，误差也会被放大。所以「weight channels corresponding to larger activation magnitudes are more salient since they process more important features」（§1）。这和 GPTQ 用 $\mathbf{H}=2\mathbf{X}\mathbf{X}^{\top}$ 是同一个道理的两种表达：**二阶信息全在激活的二阶矩里**。

#### 2.9.2 等价缩放：为什么数学上无损，量化后为什么不再无损

对任意正的 per-input-channel 缩放向量 $\mathbf{s}$：

$$
\big(\mathbf{W}\operatorname{diag}(\mathbf{s})\big)\big(\operatorname{diag}(\mathbf{s})^{-1}\mathbf{X}\big)=\mathbf{W}\operatorname{diag}(\mathbf{s})\operatorname{diag}(\mathbf{s})^{-1}\mathbf{X}=\mathbf{W}\mathbf{X},
$$

因为 $\operatorname{diag}(\mathbf{s})\operatorname{diag}(\mathbf{s})^{-1}=\mathbf{I}$。**恒等式成立与 $\mathbf{s}$ 无关，所以在全精度下这是一次自由变换。**

加上量化就不再无损，因为 $Q(\cdot)$ 不是线性的、更不与对角缩放交换：$Q(\mathbf{W}\operatorname{diag}(\mathbf{s}))\operatorname{diag}(\mathbf{s})^{-1}\ne Q(\mathbf{W})$。论文把误差写出来（Eq. 1–3）。量化函数为组内 absmax 均匀量化：

$$
Q(\mathbf{w})=\Delta\cdot\operatorname{Round}\!\Big(\frac{\mathbf{w}}{\Delta}\Big),\qquad \Delta=\frac{\max(|\mathbf{w}|)}{2^{N-1}} .
$$

对单个元素 $w$ 乘 $s$、对 $x$ 除 $s$：

$$
\texttt{Err}(Q(w)x)=\Delta\cdot\texttt{RoundErr}\!\Big(\frac{w}{\Delta}\Big)\cdot x,
\qquad
\texttt{Err}\Big(Q(ws)\frac{x}{s}\Big)=\Delta'\cdot\texttt{RoundErr}\!\Big(\frac{ws}{\Delta'}\Big)\cdot x\cdot\frac1s .
$$

三条经验前提：(1) `RoundErr` 的期望不变（均匀分布在 $[0,0.5]$，均值 0.25）；(2) 放大**少数**元素通常不改变整组的 max，故 $\Delta'\approx\Delta$；(3) $\Delta$ 和 $x$ 是 FP16，本身无量化误差。于是新旧误差之比是

$$
\boxed{\;\frac{\Delta'}{\Delta}\cdot\frac{1}{s}\;}
$$

$s>1$ 且 $\Delta'\approx\Delta$ 时小于 1——**显著权重的相对量化误差被压小了**。Table 2（OPT-6.7B，把 1% 显著通道乘 $s$）给出这个比值的实测：

| | $s=1$ | 1.25 | 1.5 | 2 | 4 |
|---|---|---|---|---|---|
| $\Delta'\ne\Delta$ 的比例 | 0% | 2.8% | 4.4% | 8.2% | 21.2% |
| 平均 $\Delta'/\Delta$ | 1 | 1.005 | 1.013 | 1.038 | 1.213 |
| 平均 $(\Delta'/\Delta)/s$ | 1 | 0.804 | 0.676 | 0.519 | 0.303 |
| WikiText-2 PPL | 23.54 | 12.87 | 12.48 | **11.92** | 12.36 |

**误差比一直在降，但困惑度在 $s=2$ 触底**：$s$ 太大时越来越多的组的 max 被改写，$\Delta'/\Delta>1$ 会**放大非显著通道**的误差（$s=4$ 时 21.2% 的通道受影响）。所以最优 $s$ 是两类误差的折中，必须搜。

#### 2.9.3 怎么搜最优 $s$

（Eq. 4/5）目标是逐层输出差：

$$
\mathbf{s}^{*}=\arg\min_{\mathbf{s}}\ \big\lVert\,Q(\mathbf{W}\operatorname{diag}(\mathbf{s}))\,(\operatorname{diag}(\mathbf{s})^{-1}\mathbf{X})-\mathbf{W}\mathbf{X}\,\big\rVert .
$$

$Q$ 不可导，直通估计器（STE）作者试了「still suffers from unstable convergence」。于是把搜索空间压到一维：

$$
\mathbf{s}=\mathbf{s}_{\mathbf{X}}^{\alpha},\qquad \alpha^{*}=\arg\min_{\alpha\in[0,1]}\mathcal{L}(\mathbf{s}_{\mathbf{X}}^{\alpha}),
$$

$\mathbf{s}_{\mathbf{X}}$ 是**每通道激活幅值的平均**（不是 max，注意和 SmoothQuant 不同），$\alpha=0$ 不缩放、$\alpha=1$ 最激进，网格搜索。之后再做一次 weight clipping 最小化量化 MSE。

三个优点（Advantages 段）：不需要回归/反传；对标定集依赖极小（只用到每通道平均幅值），不容易过拟合标定分布；因此能保住标定集分布之外的能力。

$\mathbf{s}^{-1}$ 落在哪：「it can usually be fused into the previous operator」——代码里就是把它除进前一个 LayerNorm/RMSNorm 的 weight（§3.5）。推理期零开销。

**注意 AWQ 是 W4A16**：激活根本不量化，$\mathbf{s}$ 只是在权重量化误差在通道之间的**再分配装置**，不解决任何激活量化问题。

### 2.10 SmoothQuant：把量化难度按 $\alpha$ 在激活和权重之间分配

（§4）同一个恒等式（Eq. 3）：

$$
\mathbf{Y}=\big(\mathbf{X}\operatorname{diag}(\mathbf{s})^{-1}\big)\big(\operatorname{diag}(\mathbf{s})\mathbf{W}\big)=\hat{\mathbf{X}}\hat{\mathbf{W}} .
$$

但目的不同：AWQ 用它保护权重的显著通道，SmoothQuant 用它**把激活的离群搬进权重**，好让激活能用 per-tensor 静态量化、真正跑 INT8 GEMM。

两个极端（§4 正文）：$s_j=\max(|\mathbf{X}_j|)$ 把所有难度推给权重（$\hat{\mathbf{X}}$ 每通道 max 都是 1），权重量化误差爆掉；$s_j=1/\max(|\mathbf{W}_j|)$ 反过来，激活误差爆掉。于是引入 **migration strength** $\alpha$（Eq. 4）：

$$
\boxed{\;\mathbf{s}_j=\frac{\max(|\mathbf{X}_j|)^{\alpha}}{\max(|\mathbf{W}_j|)^{1-\alpha}}\;}
$$

**【补】把 $\alpha$ 的含义算出来。** 记 $a_j=\max|\mathbf{X}_j|$、$w_j=\max|\mathbf{W}_j|$，代入：

$$
\max|\hat{\mathbf{X}}_j|=\frac{a_j}{s_j}=a_j^{1-\alpha}w_j^{1-\alpha}=(a_jw_j)^{1-\alpha},
\qquad
\max|\hat{\mathbf{W}}_j|=s_jw_j=a_j^{\alpha}w_j^{\alpha}=(a_jw_j)^{\alpha}.
$$

于是两件事一目了然：

1. **两边的 max 都是同一个量 $g_j=a_jw_j$ 的幂**，指数分别是 $1-\alpha$ 和 $\alpha$。$\alpha=0.5$ 时两边都是 $\sqrt{g_j}$——正是论文那句「The formula ensures that the weights and activations at the corresponding channel share a similar maximum value, thus sharing the same quantization difficulty」。
2. **难度守恒**：$\max|\hat{\mathbf{X}}_j|\cdot\max|\hat{\mathbf{W}}_j|=g_j=a_jw_j$，**与 $\alpha$ 无关**。等价缩放不能消灭量化难度，只能把它挪到有余量的一侧。之所以有用，是因为权重分布「quite uniform and flat」（§3 观察 1）本来就有余量，而激活没有。

$\alpha$ 的取值：OPT 和 BLOOM 全系列 $\alpha=0.5$；**GLM-130B 因为约 30% 的通道是离群，要 $\alpha=0.75$**（§4、§5.1）。取法是在 Pile 验证集的子集上做快速网格搜索。

**量化配置**（§5.1 Table 2）：O1 权重 per-tensor + 激活 per-token dynamic；O2 激活 per-tensor dynamic；O3 激活 per-tensor **static**（最快）。对照组里 LLM.int8() 是「权重 per-channel + 激活 per-token dynamic + FP16 分解」。SmoothQuant 把「所有线性层 + 注意力里的 BMM」都量化到 INT8（§4 末、Figure 6）。

### 2.11 KV cache 量化：KIVI 的 K/V 不对称

#### 2.11.1 实验事实

（§3.1 Table 1，Llama-2-13B，group size 32，$\mathbb{C}$=per-channel、$\mathbb{T}$=per-token，fake quantization，全部 token 都量化）

| | CoQA | TruthfulQA |
|---|---|---|
| 16 bit | 66.37 | 29.53 |
| 4 bit (K-$\mathbb{T}$, V-$\mathbb{T}$) | 66.48 | 29.51 |
| 2 bit (K-$\mathbb{T}$, V-$\mathbb{T}$) | 52.93 | 24.98 |
| 2 bit (K-$\mathbb{C}$, V-$\mathbb{C}$) | 2.88 | 0.74 |
| 2 bit (K-$\mathbb{T}$, V-$\mathbb{C}$) | 2.80 | 0.26 |
| **2 bit (K-$\mathbb{C}$, V-$\mathbb{T}$)** | **63.53** | **28.60** |

三条观察（OB1–OB3）：INT4 下 per-token/per-token 就够；INT2 下它明显掉；**只要 V 用 per-channel 就崩，不管 K 怎么量化**；INT2 下唯一活下来的配置是 K per-channel + V per-token。

#### 2.11.2 K 为什么 per-channel：分布

Figure 2：key cache 里「some fixed channels exhibit very large magnitudes」——和 LLM.int8()/AWQ 观察到的激活离群通道是同一件事（论文明确引用 Dettmers 2022 和 Lin 2023）。「The persistence of outliers within each channel means that per-channel quantization can confine the quantization error to each individual channel without impacting the other normal channels.」Table 2 的数字（Llama-2-13B，全层全头平均）：

| | K per-token | K per-channel |
|---|---|---|
| 重构相对误差 $\lVert (X_K-X_K')/X_K\rVert_F$ | 13.67 | 4.55 |
| 注意力分数相对误差 $\lVert (A-A')/A\rVert_F$ | 47.00 | **9.60**（约 $5\times$） |

#### 2.11.3 V 为什么 per-token：不是分布，是稀疏加权求和

这是 KIVI 最不显然的一步。Figure 2 显示 **V 没有明显的通道离群结构**，按分布论两种粒度应该差不多；实际 V per-channel 是灾难性的（2.88 / 0.74）。作者的解释走 attention 输出这一路（Eq. 2）：

$$
[\mathbf{A}\mathbf{X}_V]_{i*}=\sum_{j=1}^{l_{\text{prompt}}}\mathbf{A}_{ij}\,[\mathbf{X}_V]_{j*},
$$

即输出是**按注意力分数加权的 token 求和**，而注意力高度稀疏（Table 2 实测 attention sparsity 84.3%）。于是应该看的不是 $\lVert X_V-X_V'\rVert$ 而是 $\Delta=\lVert (\mathbf{A}\mathbf{X}_V-\mathbf{A}\mathbf{X}_V')/(\mathbf{A}\mathbf{X}_V)\rVert_F$：

| | V per-token | V per-channel |
|---|---|---|
| $\lVert (X_V-X_V')/X_V\rVert_F$ | 4.57 | 3.73（per-channel 反而更小） |
| $\Delta$（输出误差） | **3.55** | 49.89（约 $15\times$） |

**【补】机制。** per-token 量化时，token $j$ 的量化误差 $\mathbf{e}_j$ 只属于它自己，进入输出时被自己的注意力权重 $\mathbf{A}_{ij}$ 缩放；84% 的 token 权重接近 0，它们的误差就被压掉了，输出误差 $\approx$ 少数重要 token 的误差。per-channel 量化时，一个 scale 横跨所有 token，误差被写进**每一个 token 的同一个通道**；求和时 $\sum_j\mathbf{A}_{ij}=1$，这些同量级、同方向的误差不但不被稀疏性压制，还会相干叠加。所以「重构误差更小但输出误差大 15 倍」这个看似矛盾的现象是自洽的：**评价 V 的量化必须在 $\mathbf{A}\mathbf{X}_V$ 上评价，不能在 $\mathbf{X}_V$ 上评价。**

#### 2.11.4 不对称对 kernel/数据结构的代价

（§3.3）per-token 天然适配流式：新 token 的 KV 量化完直接沿 token 维 append。per-channel 不行——一个通道的 scale 要看完这个通道的所有 token 才能定。KIVI 的解法是**分组 + 残差**：

- 把 $\mathbf{X}_K$ 拆成 grouped 部分 $\mathbf{X}_{K_g}=\mathbf{X}_K[:l-r]$ 和 residual 部分 $\mathbf{X}_{K_r}=\mathbf{X}_K[l-r:]$，$l-r$ 能被 $G$ 整除；只有 grouped 部分量化，residual 保持全精度。
- decode 时新 key 进 $\mathbf{X}_{K_r}$，攒够 $R$ 个（residual length，超参，要求 $R\bmod G=0$）就整块量化并拼进 $Q(\mathbf{X}_{K_g})$，然后清空。
- 注意力分数分两段算再拼（Eq. 3）：$\mathbf{A}_g=\mathbf{t}_QQ(\mathbf{X}_{K_g}^{\top})$ 走融合了反量化的混合精度矩阵乘（Q_Matmul），$\mathbf{A}_r=\mathbf{t}_Q\mathbf{X}_{K_r}^{\top}$ 走普通矩阵乘，最后 concat。V 同理，维护一个长度 $R$ 的队列，弹出的 token per-token 量化后沿 token 维拼上。
- **prefill 阶段传给下一层的是精确的 K/V，只有存进 cache 的那份是量化的。**

代价清单：

1. **两条代码路径 + 一次 concat**，每一步 decode 都要做。
2. **一个全精度滑窗**：$R\le128$，key 的期望窗口 $R/2$、value 的期望窗口 $R$（§3.3 Analysis）。作者强调这个窗口对硬任务是决定性的——fake 2bit(K-$\mathbb{C}$,V-$\mathbb{T}$) 在 Llama-2-7B GSM8K 上只有 5.76，KIVI-2（同样 2 bit，多了滑窗）是 12.74，16 bit 是 13.50。
3. **K 的量化维和归约维错开**。KVQuant §3.1 把这点说得最直白：「this can potentially add runtime overhead since the quantization dimension is now misaligned with the reduction dimension for the Keys when performing matrix-vector multiplications」。实现上必须把反量化融进矩阵乘的 tiling 里（KIVI 的 `Q_Matmul` / `cuda_bmm_fA_qB_outer`），不能先反量化成完整张量再乘——那样就白省了带宽。

#### 2.11.5 KVQuant：同一诊断，另外四招

KVQuant（§3）从同样的分布观察出发（Key 有明显离群通道，Value「exhibit both outlier channels as well as outlier tokens (although these outliers are less extreme)」），给了四个正交的改进：

1. **Per-channel Key**：和 KIVI 同一结论，3-bit LLaMA-7B 上 WikiText-2 改善 **3.82 ppl**。与 KIVI 的区别在于**离线标定 scale**，从而「we can accurately perform per-channel quantization without grouping」，不需要 KIVI 那套 grouped/residual 结构（§3.1 末尾直接点名了这个并发工作）。
2. **Pre-RoPE Key**：RoPE 把成对通道按位置相关的角度旋转，「leads to mixing pairs of channels by different amounts for different positions」，**破坏了固定通道的幅值结构**。所以在 RoPE 之前量化、反量化后用融合 kernel 把 RoPE 补上，3-bit LLaMA-7B 再改善 **0.82 ppl**。
3. **nuqX：逐层敏感度加权的非均匀数据类型**。理由很直接：「KV cache loading is memory bandwidth bound, regardless of batch size or sequence length, meaning that the dequantization overhead introduced by non-uniform quantization methods is not problematic」——**访存受限意味着查表反量化是免费的**，那就不该用均匀量化。目标（Eq. 1）用对角 Fisher 信息加权：$Q(A)^{*}\simeq\arg\min_Q\sum_i\mathcal{F}_{ii}(A_i-Q(A_i))^2$，离线在标定集上用 k-means 求 signposts；为了和 per-vector scaling 兼容，先把每个通道归一化到 $[-1,1]$ 再求共享数据类型。相对 3-bit 均匀量化改善 **0.29 ppl**。
4. **Per-vector dense-and-sparse**：每个 vector（per-channel 时是每通道、per-token 时是每 token）用**各自的**离群阈值，把 1% 的数值离群单独走稀疏格式（CSR/CSC），剩下的归一化后再量化。再改善 **0.19 ppl**，此时 3-bit LLaMA-7B 距 fp16 只差 0.07 ppl。
5. （附）**Attention sink 感知**：第一个 token 因为 sink 现象对量化误差异常敏感，只把它留在 fp16 就有收益，2-bit 时尤其明显；标定 nuqX 和 Key 的 scale 时也要把第一个 token 排除在外。

**离线 vs 在线的分工**（§3.6）值得单独记：**Key 的 per-channel scale 适合离线标定**（在线更新代价大：每来一个 token，所有通道的 scale 都可能要更新）；**Value 的 per-token scale 必须在线算**（因为存在离群 value token，离线标定会失准）。这是「量化维 = 流式维」与否带来的必然分工。

### 2.12 两类问题的对照表

| | 训练 FP8 | 推理 W4A16 | 推理 W8A8 | KV cache 量化 |
|---|---|---|---|---|
| 真正的瓶颈 | GEMM 吞吐 + 激活显存 + 集合通信字节 | decode 的权重读带宽 | compute-bound 阶段的 INT8 算力 | KV 读带宽 + KV 显存（换 batch） |
| 谁被量化 | 三个 GEMM 的两个操作数（含梯度） | 只有权重 | 权重和激活 | 只有 K/V cache |
| 主要难点 | 动态范围（梯度）+ 累加精度 | 4 bit 下的权重重构误差 | 激活离群通道 | K 的通道离群 + V 的稀疏加权 |
| 代表解法 | delayed/current per-tensor scaling；1×128 / 128×128 + CUDA core promotion | GPTQ（二阶补偿）、AWQ（等价缩放） | SmoothQuant（难度迁移）、LLM.int8()（离群分解） | KIVI（K per-channel / V per-token + 残差窗）、KVQuant（离线标定 + 非均匀 + 稀疏离群） |
| 典型失败模式 | 梯度下溢/溢出导致发散；块粒度选错（DSV3 附录 B.2 的 16B 发散）；累加截断使大 $K$ 误差到 2% | 3 bit 以下 RTN 崩溃（OPT-175B RTN 3bit ppl 7.3e3）；标定集过拟合 | 离群通道让 per-tensor 激活量化崩（OPT-175B W8A8 ppl 93080）；$\alpha$ 选错 | 2 bit 下没有全精度滑窗时硬任务崩（GSM8K 13.50→5.76）；V 用 per-channel 直接归零 |
| 不能省的东西 | master weights / 梯度累加缓冲 / 归一化 / gating / 注意力 | 首尾层、embedding、output head 常留高精度 | 同左 | 首 token（attention sink）、最近 $R$ 个 token |

## 3. 代码落点

### 3.1 TransformerEngine：delayed scaling 的 amax 历史与 recipe

仓库 `NVIDIA/TransformerEngine` @ `5f6105b`。

`transformer_engine/common/recipe/__init__.py`（格式常量，第 20–50 行）：

```python
class _FormatHelper(NamedTuple):
    max_fwd: float
    max_bwd: float

class Format(Enum):
    E2M1   = _FormatHelper(max_fwd=6,     max_bwd=6)
    E4M3   = _FormatHelper(max_fwd=448,   max_bwd=448)
    E5M2   = _FormatHelper(max_fwd=57344, max_bwd=57344)
    HYBRID = _FormatHelper(max_fwd=E4M3.max_fwd, max_bwd=E5M2.max_bwd)
```

448 和 57344 直接对应 FP8 formats 论文 Table 1 的 max normal，HYBRID 就是「前向 E4M3 / 反向 E5M2」。`DelayedScaling.__post_init__` 里 `assert self.fp8_format != Format.E5M2, "Pure E5M2 training is not supported."`。

`transformer_engine/pytorch/quantization.py`（第 1067–1116 行，amax 历史与 scale 公式）：

```python
def _update_amax_history(amax_history: torch.Tensor) -> torch.Tensor:
    """Update amax history and set next amax to zero."""
    if amax_history.shape[0] > 1:
        new_amax_history = torch.roll(amax_history, -1, 0)
        amax_history.copy_(new_amax_history)
    amax_history[0].fill_(0.0)
    return amax_history

@torch.jit.script
def _default_get_amax_and_update_history(amax_history, amax_compute_algo):
    if amax_compute_algo == "max":
        amax = torch.max(amax_history, dim=0).values
    else:  # "most_recent"
        amax = amax_history[0].clone()
    amax_history = _update_amax_history(amax_history)
    return amax_history, amax

@jit_fuser
def _default_sf_compute(amax, scale, fp8_max, margin, _fp32_max=...):
    sf = (fp8_max / amax) / (2**margin)
    sf = torch.where(amax > 0.0, sf, scale)             # amax==0：沿用旧 scale
    sf = torch.where(torch.isfinite(amax), sf, scale)   # inf/nan：沿用旧 scale
    sf = torch.where(torch.isinf(sf), torch.full_like(sf, _fp32_max), sf)
    scale.copy_(sf)
    return scale
```

读法：`amax_history` 是形如 `(amax_history_len, num_tensors)` 的环形缓冲（默认长度 1024），每步向后 roll 一格、第 0 槽清零，取 max 得到本步的 amax；scale 就是 $\text{FP8}_{\max}/\text{amax}\cdot 2^{-\text{margin}}$，并对四种退化情形做了兜底。`margin` 相当于「预留 $2^{\text{margin}}$ 倍的溢出余量」。

`transformer_engine/common/recipe/__init__.py` 的 `Float8BlockScaling`（DeepSeek 风格块量化的 recipe）：

```python
x_block_scaling_dim: int = 1        # 激活 1D 块（1×128）
w_block_scaling_dim: int = 2        # 权重 2D 块（128×128）
grad_block_scaling_dim: int = 1     # 梯度 1D 块
fp8_gemm_fprop: MMParams = MMParams(use_split_accumulator=True)
fp8_gemm_dgrad: MMParams = MMParams(use_split_accumulator=True)
fp8_gemm_wgrad: MMParams = MMParams(use_split_accumulator=True)

def __post_init__(self) -> None:
    assert not (self.x_block_scaling_dim == 2 and self.w_block_scaling_dim == 2), \
        "2D by 2D block gemm not supported."
    assert self.fp8_gemm_fprop.use_split_accumulator, "Split accumulator required for fprop."
```

三点值得记：默认 `Format.E4M3`（不是 HYBRID，和 DeepSeek 的 Mantissa-over-Exponents 一致）；激活/梯度 1D、权重 2D，两个操作数不能都是 2D；三个 GEMM 强制 split accumulator，docstring 明写「FP8 block scaling requires split accumulation for numerical accuracy」。`MMParams.use_split_accumulator` 的 docstring 指向 cuBLASLt 的 `CUBLASLT_MATMUL_DESC_FAST_ACCUM`——**split accumulator = 关掉 fast accum，也就是不走 Tensor Core 的 14 位快速累加路径**。`transformer_engine/pytorch/tensor/float8_blockwise_tensor.py` 里 `self.block_len = 128`。

### 3.2 DeepSeek-V3 推理代码：块量化与带 scale 的 FP8 GEMM

本地副本 `papers/dsv3code/`，对应 `deepseek-ai/DeepSeek-V3` 的 `inference/kernel.py` 与 `inference/model.py`（commit 见 §8）。

`kernel.py::act_quant_kernel`（激活的 1×128 在线量化，全文 26 行）：

```python
@triton.jit
def act_quant_kernel(x_ptr, y_ptr, s_ptr, BLOCK_SIZE: tl.constexpr, scale_fmt: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs).to(tl.float32)
    amax = tl.max(tl.abs(x))          # reduction，只在块内
    amax = tl.maximum(amax, 1e-4)     # clamp to 1e-4，防止 amax=0 时 scale 爆炸
    s = amax / 448.                   # 448 = E4M3 max normal
    if scale_fmt == "ue8m0":
        exp = tl.math.ceil(tl.math.log2(s))
        s = tl.math.exp2(exp)         # 把 scale 圆到 2 的幂
    y = x / s
    y = y.to(y_ptr.dtype.element_ty)  # torch.float8_e4m3fn
    tl.store(y_ptr + offs, y)
    tl.store(s_ptr + pid, s)
```

四处对应论文：`448.` 就是 E4M3 max normal；`amax` 是**块内**归约，这就是「online quantization」为什么便宜（§3.3.2）；`clamp(1e-4)` 是全零块的兜底；`ue8m0` 分支把 scale 圆到 2 的幂并**向上取整**（`ceil`，宁可 scale 偏大、值偏小，也不溢出），对应 §3.3.3 的「round scaled, i.e., integral power of 2」，也对应 DeepGEMM SM100 的 packed UE8M0 布局。`act_quant()` 包装函数里 `s` 的形状是 `(*x.shape[:-1], x.shape[-1] // block_size)`——**最后一维每 128 个元素一个 scale，前面的维度（含 token 维）逐个独立**，即 $1\times128$ tile。

`model.py`（权重侧，第 15 行、第 154–166 行、第 179–190 行）：

```python
block_size = 128
gemm_impl: Literal["bf16", "fp8"] = "bf16"

def linear(x, weight, bias=None, scale_fmt=None):
    if weight.element_size() > 1:                       # 权重不是 FP8：直接走 BF16
        return F.linear(x, weight, bias)
    elif gemm_impl == "bf16":                           # 权重是 FP8 但用 BF16 计算：先反量化
        weight = weight_dequant(weight, weight.scale)
        return F.linear(x, weight, bias)
    else:                                               # 真 FP8 路径
        x, scale = act_quant(x, block_size, scale_fmt)
        y = fp8_gemm(x, scale, weight, weight.scale)
        ...

class Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, dtype=None):
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype or Linear.dtype))
        if self.weight.element_size() == 1:
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features  = (in_features  + block_size - 1) // block_size
            self.weight.scale = self.scale = nn.Parameter(
                torch.empty(scale_out_features, scale_in_features, dtype=torch.float32))
```

权重的 scale 张量形状是 $\lceil C_o/128\rceil\times\lceil C_i/128\rceil$——**两个维度都被 128 分块**，即 $128\times128$ block；对比激活只有最后一维分块。这两行代码就是「激活 1×128、权重 128×128」的全部实现。另外注意 `weight_dequant` 那条分支：**权重可以只作为一种存储格式**（省显存、省加载带宽），计算仍走 BF16——这正是 W8A16 式的用法，和 §2.7 的带宽论证一致。

`kernel.py::fp8_gemm_kernel` 的 K 循环（Triton 参考实现，`BLOCK_SIZE_K` 固定 128）：

```python
accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
for i in range(k):
    a = tl.load(a_ptrs, ...); b = tl.load(b_ptrs, ...)
    a_s = tl.load(a_s_ptrs)                 # 本 token 本 128-chunk 的 scale
    b_s = tl.load(b_s_ptrs)                 # 本 128×128 权重块的 scale
    accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
    a_ptrs += BLOCK_SIZE_K; b_ptrs += BLOCK_SIZE_K
    a_s_ptrs += 1; b_s_ptrs += 1
```

`tl.dot` 是 128 长度的 FP8 内积（Tensor Core），乘 scale 再加进 FP32 的 `accumulator`（CUDA core）——**这就是 promotion 的教科书写法**：每 128 个元素出 Tensor Core 一次，顺手反量化，进 FP32 累加器。注意 `fp8_gemm_configs` 里 `'BLOCK_SIZE_K': 128` 是写死的，只有 M/N 参与 autotune。

### 3.3 DeepGEMM：生产版的 promotion

仓库 `deepseek-ai/DeepGEMM` @ `559d79f`，文件 `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`。

第 52 行的断言把「块大小必须是 128」写死：

```cpp
DG_STATIC_ASSERT(BLOCK_K == 128, "Only support per-128-channel FP8 scaling");
```

第 262 行起两个累加器，第 276–320 行是 K 循环（摘录 22 行）：

```cpp
float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum] = {0};
float2 scales_b[WGMMA::kNumAccum / 4];
...
for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
    ...
    // Read A scales  (r_0 / r_1 是本线程负责的两行 → 每 token 一个 scale)
    auto scale_a_0 = ptx::ld_shared(smem_sfa[stage_idx] + r_0);
    auto scale_a_1 = ptx::ld_shared(smem_sfa[stage_idx] + r_1);
    // Read B scales
    for (int i = 0; i < WGMMA::kNumAccum / 4; ++i)
        scales_b[i] = ptx::ld_shared(...smem_sfb[stage_idx] + i * 8 + col_idx * 2);

    ptx::warpgroup_arrive();
    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k)      // 128/32 = 4 条 WGMMA
        WGMMA::wgmma(desc_a, desc_b, accum, k);
    ptx::warpgroup_commit_batch();
    ptx::warpgroup_wait<0>();

    // Promote with scales
    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
        final_accum[i * 4 + 0] += scale_a_0 * scales_b[i].x * accum[i * 4 + 0];
        final_accum[i * 4 + 1] += scale_a_0 * scales_b[i].y * accum[i * 4 + 1];
        final_accum[i * 4 + 2] += scale_a_1 * scales_b[i].x * accum[i * 4 + 2];
        final_accum[i * 4 + 3] += scale_a_1 * scales_b[i].y * accum[i * 4 + 3];
    }
}
```

逐条对上论文：

- `accum` 是 WGMMA 的累加器（Tensor Core，受 14 位限制），`final_accum` 是 CUDA core 上的 FP32 累加器，注释就叫 `// Promote with scales`。
- `BLOCK_K / WGMMA::K` = 128/32 = **4 条 WGMMA**，与 §3.3.2「$N_C=128$ elements, equivalent to 4 WGMMAs」严丝合缝（`deep_gemm/mma/sm90.cuh` 里 FP8 WGMMA 是 `M=64, N=N_, K=32`）。
- **反量化和 promotion 是同一条语句**：`scale_a * scale_b * accum` 一次乘完再加进 FP32——这就是论文说的「These scaling factors can be efficiently multiplied on the CUDA Cores as the dequantization process with minimal additional computational cost」。
- `scale_a_0/scale_a_1` 是按**行**（token）取的，`scales_b` 是按**列块**取的：A 用 1D（1×128）scale，B 用块 scale，与 kernel 文件名 `1d1d` / `1d2d` 的命名对应。

README 里另外两条有用的事实：SM90 的 scaling factor 是 FP32，**SM100 要求 packed UE8M0**（4 个 UE8M0 打进一个 `torch.int`），即新硬件把「2 的幂 scale」变成了接口的一部分；News 里「2025.04.18: DeepGEMM now achieves up to 1550 TFLOPS on H800」。

### 3.4 GPTQ：三行代码对应两条公式

仓库 `IST-DASLab/gptq` @ `2d65066`，文件 `gptq.py`。

Hessian 的累积（`add_batch`，第 33–58 行关键几行）：

```python
self.H *= self.nsamples / (self.nsamples + tmp)
self.nsamples += tmp
inp = math.sqrt(2 / self.nsamples) * inp.float()
self.H += inp.matmul(inp.t())     # H = (2/nsamples) * X X^T，滑动平均
```

主循环（`fasterquant`，第 96–142 行，摘录）：

```python
damp = percdamp * torch.mean(torch.diag(H))      # percdamp = 0.01
H[diag, diag] += damp
H = torch.linalg.cholesky(H)
H = torch.cholesky_inverse(H)
H = torch.linalg.cholesky(H, upper=True)         # U，满足 U^T U = H^{-1}
Hinv = H

for i1 in range(0, self.columns, blocksize):     # blocksize = 128
    i2 = min(i1 + blocksize, self.columns)
    W1, Q1, Err1, Hinv1 = W[:, i1:i2].clone(), ..., Hinv[i1:i2, i1:i2]
    for i in range(count):                       # 块内逐列
        w = W1[:, i]
        d = Hinv1[i, i]                          # = sqrt([H^{-1}_{F_j}]_{jj})
        q = quantize(w.unsqueeze(1), self.quantizer.scale,
                     self.quantizer.zero, self.quantizer.maxq).flatten()
        Q1[:, i] = q
        Losses1[:, i] = (w - q) ** 2 / d ** 2    # 误差增量（×1/2 在块外）
        err1 = (w - q) / d
        W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))  # 块内补偿
        Err1[:, i] = err1
    Q[:, i1:i2] = Q1
    Losses[:, i1:i2] = Losses1 / 2
    W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])   # 块外一次性补偿（lazy batch update）
```

对照 §2.8.5 的推导：`d = U_{jj}`，所以 `Losses1 = (w-q)^2 / U_{jj}^2 = (w-q)^2/[H^{-1}_{F_j}]_{jj}` 正是误差增量（除以 2 在块尾统一做）；`err1 = (w-q)/U_{jj}`，`W1[:, i:] -= err1 ⊗ U_{j, j:}` 正是 $\delta_k=-\text{err1}\cdot U_{jk}$。**块内是 $d_{\text{row}}\times1$ 乘 $1\times B$ 的小外积，块外是一次 $d_{\text{row}}\times B$ 乘 $B\times(d_{\text{col}}-i_2)$ 的大 GEMM**——Step 2 的全部内容就是最后那一行。

几个论文里没强调、代码里能看到的点：`dead = torch.diag(H) == 0` 时把 `H[dead,dead]=1; W[:,dead]=0`（该输入通道在标定集上恒为零，权重直接置零）；`actorder=True` 时按 `torch.argsort(torch.diag(H), descending=True)` 重排列——**这是后加的启发式，不是论文 Step 1 描述的算法**，Step 1 的主张恰恰是「任意固定顺序就够」；`groupsize` 允许每 128 列重新 `find_params` 一次量化 scale（这就是 GPTQ-g128）。

### 3.5 AWQ：$\alpha$ 网格搜索与 scale 折叠

仓库 `mit-han-lab/llm-awq` @ `d6e797a`，文件 `awq/quantize/auto_scale.py`。

```python
@torch.no_grad()
def get_act_scale(x):
    return x.abs().view(-1, x.shape[-1]).mean(0)      # 每输入通道的平均 |x|，不是 max

def _search_module_scale(block, linears2scale, x, kwargs={}):
    org_out = block(x, **kwargs)
    x_max = get_act_scale(x)
    n_grid = 20
    for ratio in range(n_grid):
        ratio = ratio * 1 / n_grid                    # α ∈ {0, 0.05, ..., 0.95}
        scales = x_max.pow(ratio).clamp(min=1e-4).view(-1)
        scales = scales / (scales.max() * scales.min()).sqrt()   # 几何均值归一化
        for fc in linears2scale:
            fc.weight.mul_(scales.view(1, -1))
            fc.weight.data = w_quantize_func(fc.weight.data) / (scales.view(1, -1))
        out = block(x, **kwargs)
        loss = (org_out - out).float().pow(2).mean().item()      # 块输出 MSE
        ...
        block.load_state_dict(org_sd)                 # 每次试完复原

def scale_ln_fcs(ln, fcs, scales):
    ln.weight.div_(scales)                            # s^{-1} 折进前一个 LayerNorm
    if hasattr(ln, "bias") and ln.bias is not None:
        ln.bias.div_(scales)
    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))            # s 折进权重
```

三处和论文的差异/细节：

1. `get_act_scale` 用的是**平均绝对值**（论文 §3.2「$\mathbf{s_X}$ is the average magnitude of activation (per-channel)」），不是 max——这一点和 SmoothQuant 用 max 不同，也是 AWQ 说自己「minimal reliance on the calibration set」的依据。
2. `scales / sqrt(scales.max()*scales.min())` 这一步论文没写：把整组 scale 按几何均值归一化到 1 附近，避免整体放大/缩小权重导致 $\Delta$ 系统性偏移。
3. `fc.weight.data = w_quantize_func(fc.weight) / scales` 是**模拟量化**（quantize-dequantize），搜索阶段只算误差；真正打包在 `qmodule.py` / 部署侧。搜索目标是**整个 block 的输出 MSE**（不是单层），比论文 Eq. 4 写的单层更强一点。
4. `n_grid = 20`，即 $\alpha$ 在 $[0,1)$ 上 20 等分——论文只说「a fast grid search over the interval of $[0,1]$」，粒度在代码里。

### 3.6 SmoothQuant：一行公式，一次折叠

仓库 `mit-han-lab/smoothquant` @ `c61476d`。

`smoothquant/calibration.py::get_act_scales`（默认 512 条样本、序列长 512）：

```python
def stat_tensor(name, tensor):
    hidden_dim = tensor.shape[-1]
    tensor = tensor.view(-1, hidden_dim).abs().detach()
    comming_max = torch.max(tensor, dim=0)[0].float().cpu()      # per-channel absmax
    act_scales[name] = torch.max(act_scales[name], comming_max) if name in act_scales else comming_max
```

`smoothquant/smooth.py::smooth_ln_fcs`：

```python
weight_scales = torch.cat([fc.weight.abs().max(dim=0, keepdim=True)[0] for fc in fcs], dim=0)
weight_scales = weight_scales.max(dim=0)[0].clamp(min=1e-5)      # 每输入通道的 max|W_j|
scales = (act_scales.pow(alpha) / weight_scales.pow(1 - alpha)).clamp(min=1e-5)
ln.weight.div_(scales)                                            # s^{-1} 折进 LayerNorm
ln.bias.div_(scales)
for fc in fcs:
    fc.weight.mul_(scales.view(1, -1))                            # s 折进权重
```

`fc.weight` 是 `(out_features, in_features)`，`max(dim=0)` 得到的是「对每个输入通道 $j$，跨所有输出通道的最大 $|W_{j}|$」，正是公式里的 $\max(|\mathbf{W}_j|)$。多个 fc 共享同一个前置 LayerNorm 时（QKV 三个投影、gate/up 两个投影），要在它们之间**再取一次 max**，因为 $\mathbf{s}$ 必须对这几个 fc 通用——论文正文没提这条实现约束。`smooth_ln_fcs_llama_like` 是 RMSNorm 版本（没有 bias）。

### 3.7 KIVI：per-channel 靠一次转置

仓库 `jy-yuan/KIVI` @ `876b4d2`。

`quant/new_pack.py::triton_quantize_and_pack_along_last_dim`（非对称 RTN，沿**最后一维**分组）：

```python
def triton_quantize_and_pack_along_last_dim(data: torch.Tensor, group_size: int, bit: int):
    B, nh, D, T = data.shape
    assert T % group_size == 0
    num_groups = T // group_size
    data = data.reshape(B * nh * D, num_groups, group_size)
    _minmax_along_last_dim[grid](data, mn, mx, ...)      # Triton 求组内 min/max
    scale = (mx - mn) / (2 ** bit - 1)
    data = data - mn.unsqueeze(-1)
    data.div_(scale.unsqueeze(-1))
    data = data.clamp_(0, 2 ** bit - 1).round_().to(torch.int32)
    feat_per_int = 32 // bit                              # 2 bit → 16 个值打进一个 int32
    _pack_along_last_dim[grid](bit, data, code, ...)
```

`models/llama_kivi.py`（关键在转置的位置）：

```python
# Key：先把 token 维换到最后，再沿最后一维（= token 维）分组 → per-channel 量化
key_states_quant_trans, key_scale_trans, key_mn_trans = triton_quantize_and_pack_along_last_dim(
    key_states_quant.transpose(2, 3).contiguous(), self.group_size, self.k_bits)

# Value：不转置，沿最后一维（= head_dim）分组 → per-token 量化
value_states_quant, value_scale, value_mn = triton_quantize_and_pack_along_last_dim(
    value_states_quant, self.group_size, self.v_bits)

# decode：量化段与全精度残差段分别算，再拼
att_qkquant = cuda_bmm_fA_qB_outer(self.group_size, query_states, key_states_quant_trans,
                                   key_scale_trans, key_mn_trans, self.k_bits)
att_qkfull  = torch.matmul(query_states, key_states_full.transpose(2, 3))
attn_weights = torch.cat([att_qkquant, att_qkfull], dim=-1) / math.sqrt(self.head_dim)

# 残差攒够 R 个就整块量化并入
if key_states_full.shape[-2] == self.residual_length:
    assert self.residual_length % self.group_size == 0
    ...
```

三个可直接引用的点：

1. **K 和 V 走的是同一个量化函数，唯一的区别是 K 多一次 `transpose(2, 3)`**——「per-channel vs per-token」在实现上就是这一次转置。KV 张量布局是 `(B, num_heads, seq, head_dim)`，K 转置后变成 `(B, nh, head_dim, seq)`，于是「最后一维分 32 个一组」= 一个通道内每 32 个 token 一个 scale。
2. `feat_per_int = 32 // bit`，2 bit 时 16 个值打进一个 `int32`；这是「2 bit 真的省了 8 倍字节」的实现层面保证。
3. 注意力必须**分两段算再 `cat`**（对应论文 Eq. 3），量化段走 `cuda_bmm_fA_qB_outer`（tiling 级融合反量化的混合精度 BMM），残差段走普通 `torch.matmul`。这就是 §2.11.4 说的「两条代码路径」的代价。

## 4. 关键数字

### 4.1 数值格式

| 数字 | 条件 | 出处 |
|---|---|---|
| E4M3 max normal = 448、min normal $2^{-6}$、min subnormal $2^{-9}$ | | FP8 formats §3 Table 1 |
| E5M2 max normal = 57344、min normal $2^{-14}$、min subnormal $2^{-16}$ | | 同上 |
| E4M3 若遵循 IEEE 特殊值约定，max 只有 240 | 不砍 inf、不砍多余 NaN 位型 | FP8 formats §3.1 |
| E4M3 18 binade / E5M2 32 binade（含 subnormal） | | FP8 formats §3.1 |
| E4M3 相对误差 3.125%–6.25%；E5M2 6.25%–12.5% | RTN，一个 binade 内 | 【补】由尾数位数 $m$ 推得，见 §2.1 |
| E4M3 动态范围 $2.3\times10^5$；E5M2 $3.8\times10^9$（比值 $2^{14}$） | | 【补】同上 |
| TE `amax_history_len` 默认 1024，`margin` 默认 0，`amax_compute_algo` 默认 `"max"` | DelayedScaling | TE `common/recipe/__init__.py` |

### 4.2 离群通道（LLM.int8()）

| 数字 | 条件 | 出处 |
|---|---|---|
| 相变点在 6B→6.7B：受影响层从 65%→100%，受影响序列维 35%→75% | OPT 系列，C4 | §4.2 结论 1、Figure 3a |
| 6.7B、序列长 2048：每序列约 150k 个离群值，集中在仅 **6** 个隐藏维 | | §1、§4.2 |
| 13B 以内离群维数 $\le 7$，占全部特征约 0.1%，额外显存约 0.1% | | §3.2、§4.2 |
| 离群幅值比其他维的最大幅值大 **3–20×**；其他维通常在 $[-3.5,3.5]$ | | 附录 C Table 4 |
| 置零这 $\le7$ 个维：top-1 softmax 概率 40%→20%，困惑度恶化 600–1000% | | §4.2 |
| 随机置零同样多的维：概率降 0.02–0.3%，困惑度涨 0.1% | | §4.2 |
| 判定阈值：幅值 $\ge 6.0$、$\ge25\%$ 的层、$\ge6\%$ 的序列维 | 用 125M 模型标定 | §4.1 |
| C4 ppl（32-bit / int8 absmax / LLM.int8()）：6.7B 13.30 / 14.59 / 13.24；13B 12.45 / **19.08** / 12.45 | OPT-like，C4 验证集 | Table 1 |
| BLOOM-176B 显存减少 1.96× | | §3 |
| LLM.int8() 在 <6.7B 上比 FP16 **更慢**；175B 规模的大矩阵乘约快 2× | | §3.4 |

### 4.3 激活量化粒度（SmoothQuant）

| 数字 | 条件 | 出处 |
|---|---|---|
| OPT-13B 四任务平均正确率：FP16 65.6% / per-tensor 33.0% / **per-token 33.0%** / per-channel 65.6% | INT8 模拟量化 | Table 1 |
| OPT-175B：FP16 65.6→71.6%… per-tensor 32.3%、per-token 31.7%、per-channel 71.4% | 同上 | Table 1 |
| 激活离群比普通值大约 $100\times$；非离群通道的有效量化级数只剩 2–3 | | §3 观察 2 |
| OPT-175B WikiText ppl：FP16 10.99 / W8A8 朴素 **93080** / ZeroQuant 84648 / LLM.int8() 11.10 / SmoothQuant-O3 11.17 | | Table 3 |
| $\alpha=0.5$ 适用 OPT/BLOOM 全系列；GLM-130B 要 $\alpha=0.75$（约 30% 离群通道） | 在 Pile 子集上网格搜 | §4、§5.1 |
| PyTorch 实现：OPT-30B seq 256 上 1.51× 加速、1.96× 省显存；LLM.int8() 多数情况比 FP16 慢 | 单张 A100-80GB，context 阶段，batch 4 | §5.3 Figure 8 |
| FasterTransformer 实现：OPT-13B/30B 最高 1.56× 加速；OPT-66B 用 1 卡追平 FP16 的 2 卡、OPT-175B 用 4 卡追平 8 卡 | A100-80GB | §5.3 Figure 9 |
| decode 阶段最高 1.42× 加速，显存减半 | | Table 8 |
| 标定：512 条样本、序列长 512 | | 代码 `calibration.py` 默认值 |

### 4.4 权重量化（GPTQ / AWQ）

| 数字 | 条件 | 出处 |
|---|---|---|
| OPT-175B WikiText2 ppl：FP16 8.34 / RTN-4bit 10.54 / **GPTQ-4bit 8.37** / RTN-3bit 7.3e3 / GPTQ-3bit 8.68 | 128 条 C4 片段标定 | GPTQ Table 3 |
| OPT-13B：FP16 10.13 / RTN-4bit 11.32 / GPTQ-4bit 10.31 | 同上 | GPTQ Table 3 |
| 量化耗时：OPT-175B 4.2h、BLOOM-176B 3.8h、OPT-13B 20.9m、BLOOM-1.7B 2.9m | 单张 A100-80GB | GPTQ Table 2 |
| 对照：ZeroQuant-LKD 对 1.3B 要 3 小时（同硬件），线性外推到 175B 是几百小时 | | GPTQ §5 Runtime |
| OPT-175B 3-bit 权重约 63 GB（embedding/输出层保持 FP16）+ 2048 token 的 KV 约 9 GB → 单张 80GB A100 装得下 | FP16 要 5×80GB，LLM.int8() 要 3× | GPTQ §5 |
| 每 token 延迟（batch 1、生成 128 token）：A100 230ms→71ms（3.24×，5 卡→1 卡）；A6000 589ms→130ms（4.53×，8 卡→2 卡） | OPT-175B 3-bit | GPTQ Table 6 |
| 通信开销 <5% 总时长（8 卡），加速几乎全来自 kernel | HuggingFace accelerate 式切层部署 | GPTQ 附录 A.2.2 |
| 大 batch 下先整体反量化只要 <1.5ms（A100），而后续 FC2 GEMM 是 76ms（batch 16×1024） | | GPTQ 附录 A.2.2 |
| AWQ：OPT-6.7B INT3-g128 ppl，FP16 10.86 / RTN 23.54 / 按激活留 1% FP16 **11.39** / 按权重 22.37 / 随机 24.23 | WikiText | AWQ Table 1 |
| AWQ：$s$ 从 1 到 2，OPT-6.7B ppl 23.54→11.92；$s=4$ 反弹到 12.36（21.2% 的通道 $\Delta$ 被改写） | 只缩放 1% 显著通道 | AWQ Table 2 |
| RTX 4090：峰值 165 TFLOPS、带宽 1 TB/s → 脊点 165 FLOP/Byte；FP16 decode 算术强度 ≈ 1；W4 提到 ≈ 4 | Llama-2-7B，batch 1 | AWQ §4.1 Figure 3 |
| Llama-7B on 4090：生成 20 token 310ms，prefill 200 token 10ms | FP16 / FasterTransformer | AWQ §4.1 |
| TinyChat 实测：桌面/移动 GPU 平均 3.2–3.3× 加速（对 HF FP16），4090 上 2.7–3.9×，Orin 上最高 3.5× | 4-bit AWQ | AWQ §5.4、Figure 9 |

### 4.5 FP8 训练

| 数字 | 条件 | 出处 |
|---|---|---|
| FP8 vs bf16 训练困惑度：GPT 175B 6.65→6.68（bf16 基线报的是 75% 训练进度）、22B 7.21→7.24、5B 8.94→8.98、1.3B 10.62→10.66 | 模拟 FP8（clip 到可表示值），只量化 GEMM 输入 | FP8 formats Table 4 |
| FP8 PTQ vs INT8 PTQ（16-bit 训练的模型）：BERT Base SQuAD F1 88.19 / int8 **76.89** / E4M3 88.09；GPT3-1.3B wikitext103 ppl 10.19 / int8 12.74 / E4M3 10.29 | 权重 per-channel、激活 per-tensor scale | FP8 formats Table 5 |
| 不加 scale 直接 cast 到 FP8：GPT3-1.3B ppl 涨到 11.0 | | FP8 formats §4.2 |
| 只量化 GEMM 输入时 exponent bias 取 7–10 都能追平 bf16；一旦把残差加法的输入也量化，**没有单一 bias 可用**（bias=7 时 ppl 12.59 vs bf16 10.19） | 无标定，bf16 训练的 1.3B GPT3 | FP8 formats §4.3 Figure 2 |
| DeepSeek-V3：FP8 训练相对 BF16 的**相对 loss 误差始终 <0.25%** | 16B MoE / 1.33T token 与 230B MoE / 0.9T token 两个尺度 | DSV3 §3.3、附录 B.1 |
| H800 上 FP8 GEMM 的 Tensor Core 累加只保留约 **14 bit**；$K=4096$ 的随机矩阵最大相对误差近 **2%** | | DSV3 §3.3.2、§5 |
| $N_C=128$（= 4 条 WGMMA）是「显著提升精度且不引入大开销」的最小累加间隔 | H800 | DSV3 §3.3.2 |
| 激活梯度改用 128×128 块量化 → 16B MoE 训到约 300B token **发散** | | DSV3 附录 B.2 |
| DeepSeek-V3 全训练 2.788M H800 GPU 小时（预训练 2.664M，每 1T token 180K 卡时 = 2048 卡上 3.7 天），按 \$2/卡时约 \$5.576M | 2048 张 H800，14.8T token | DSV3 §1 Table 1、§4 |
| DeepGEMM 在 H800 上最高 1550 TFLOPS | FP8 GEMM | DeepGEMM README News（2025.04.18） |
| 【补】DSV3 式配置的每参数静态字节：FP8 权重 1 + FP32 梯度 4 + FP32 master 4 + BF16 一二阶矩 2+2 = **13 B**（经典 Adam 混合精度是 16 B） | 未含可能的 BF16 权重副本 | 【补】依 DSV3 §3.3.1/§3.3.3 描述计算，见 §8 |

### 4.6 推理 FP8（Llama 3 405B）

| 数字 | 条件 | 出处 |
|---|---|---|
| 只量化 FFN 里的大部分参数和激活，约占推理计算时间的 50%；**自注意力的参数不量化** | H100 原生 FP8 | Llama 3 §6.2 |
| 首尾两个 transformer 层不量化 | | 同上 |
| 动态 scaling factor 上界钳到 **1200** | 不钳时会偶发「corrupted responses」，而 benchmark 看不出来 | 同上 |
| 用 row-wise（不是 tensor-wise）scale | | 同上 |
| prefill 阶段吞吐提升最高 **50%**；decode 的吞吐-延迟折中显著改善 | 4096 输入 token / 256 输出 token，对照两机 BF16 | 同上 Figure 27 |
| 评估方法：对 100,000 条回复比较 FP8 与 BF16 的 reward model 分数分布，而不是跑 benchmark | | 同上 Figure 26 |

### 4.7 KV cache 量化

| 数字 | 条件 | 出处 |
|---|---|---|
| Llama-2-13B，2 bit fake quant：K-$\mathbb{C}$/V-$\mathbb{T}$ CoQA 63.53（16bit 66.37）；K-$\mathbb{T}$/V-$\mathbb{T}$ 52.93；**V 只要 per-channel 就到 2.88 / 2.80** | group size 32，全部 token 量化 | KIVI Table 1 |
| K per-token 的注意力分数相对误差 47.00 vs per-channel 9.60（约 5×）；重构误差 13.67 vs 4.55 | Llama-2-13B，全层全头平均 | KIVI Table 2 |
| V per-token 的输出相对误差 3.55 vs per-channel 49.89（约 15×）；但**重构误差反过来**（4.57 vs 3.73） | 同上 | KIVI Table 2 |
| 实测 attention sparsity 84.3% | Llama-2-13B | KIVI Table 2 |
| Llama-2-7B GSM8K：16bit 13.50 / fake 2bit(K-$\mathbb{C}$,V-$\mathbb{T}$) 5.76 / **KIVI-2 12.74**（差别就是全精度滑窗） | $G=32$、$R=128$ | KIVI Table 3 |
| 全精度滑窗期望长度：key $R/2$、value $R$，$R\le128$ | | KIVI §3.3 Analysis |
| 峰值显存降 2.6×（含模型权重），batch 最大到 4×，吞吐 2.35–3.47× | Llama-2-7B，单张 A100-80GB | KIVI 摘要、§4.2.4 Figure 5 |
| KVQuant：per-channel Key 带来 3.82 ppl 改善；pre-RoPE 再 0.82；nuqX 非均匀再 0.29；1% per-vector 稀疏离群再 0.19，最终距 fp16 仅 0.07 ppl | 3-bit LLaMA-7B，WikiText-2 | KVQuant §3.1–3.4 |
| KVQuant 4-bit：LLaMA-7B ppl 5.68→5.72，KV cache 64.0→16.0 GB（128K 序列） | | KVQuant Table 1 |
| 4/3/2 bit 分别 3.7× / 4.8× / 6.9× KV 压缩，ppl 恶化 <0.02 / <0.1 / <0.5 | LLaMA/Llama-2/Llama-3/Mistral 全系列 | KVQuant §4.1 |
| 2-bit 下 LLaMA-7B 单张 A100-80GB 可跑 1M 上下文（KV 占 64GB）；8 卡可跑 10M | | KVQuant §4.4、附录 A Table 8 |
| kernel 相对 fp16 矩阵-向量乘最高约 1.7× 加速（含 1% 稀疏离群） | LLaMA-7B，4-bit | KVQuant §3.7、§4.4 |
