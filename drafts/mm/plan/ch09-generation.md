# 多模态笔记 PLAN §1 每篇要点：第 9 章 生成与动作

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 9 章 生成与动作

本章回答「能不能让同一个模型也画图、出动作」，最后用 `mm-unified-design-space` 收尾。生成侧 7 个 P1 候选（GE#0–6）全部恢复为 P1（questions 方案把它们降成了 P2）。全专栏的横向全景在第 10 章。

### mm-diffusion-basics（order 0｜B1｜P1）给 LLM 开发者的扩散最小集：从 DDPM 的噪声预测到 rectified flow 的速度场，以及生成质量怎么量
前置：无｜站内相关：无｜并入：GE#2｜survey：visual-generation-unified §1.5、D3、P3
- 开头放第 9 章的「本章地图 + 固定问题」框。本篇是 flow matching 的唯一主场，语音声码、VLA、DiT、Flow-GRPO 都引用；B1 发布，`mm-speech-detokenize` 的指针发布时就能点。
- 先排除：「flow matching 和扩散是两类模型」不成立，rectified flow 只是一种插值路径加一种速度参数化；x、ε、v 三种预测可以互换。
- 前向加噪 $q(x_t\mid x_0)$；推 $\mathcal L_\text{simple}$ 与 $\mathcal L_\text{CFM}$。rectified flow 的直线路径与 $v=\varepsilon-x_0$；$\hat x_0=x_t-t\,v$。
- logit-normal 时间采样与分辨率 shift：$t_m=\sqrt{m/n}\,t_n/(1+(\sqrt{m/n}-1)t_n)$（SD3 在 1024² 取 α = 3）。
- CFG $\tilde\varepsilon=\varepsilon_u+s(\varepsilon_c-\varepsilon_u)$ 与 batch 翻倍；「CFG 只属于扩散」不成立（logits 上的 CFG 在 `mm-ar-image-gen`）。少步方法：consistency、DMD、MeanFlow、Drifting（2602.04770，1-NFE FID 1.54）。
- 生成质量怎么量（本专栏图像生成指标的唯一主场，写前补读 FID 与 GenEval 原文）：FID 的定义（Inception 特征上两个高斯的 Fréchet 距离）；rFID（重建）与 gFID（生成）是两件事，`mm-gen-latent` 的论点靠这个区别；ImageNet 256 类条件生成与文生图的分数不能比；CFG 强度会改变 FID，比分数要看是否用了 CFG、用了多大；GenEval 用检测器检查物体、数量、颜色、位置，测的是指令遵循，不是画质。
- 把采样当策略（Flow-GRPO）移出本篇，单独写 `mm-flow-grpo`（评审指出基础篇不该混进 RL）。
- 图：ε / x / v 的向量关系 + 直线 vs 曲线路径；分辨率 shift 曲线。

### mm-gen-tokenizer（order 1｜B4｜P1）生成用的离散视觉 token 要能解码回像素：LFQ、FSQ、IBQ 怎样把码本做大而不坍缩，统一 tokenizer 怎样兼顾语义
前置：`mm-rvq-codec`、`mm-contrastive-encoder`｜站内相关：`kimi-k3-06`、`deepseek-v41-07`｜并入：GE#0、GE#9｜survey：visual-generation-unified §1.1、§1.3、D1、P1/P10
- 理解侧 patch 与生成侧 token 的区别：前者只要能被 LLM 读懂，后者还要能解码回像素（MoonViT、DeepSeek-ViT 一句话对照）。
- VQ 基础引用 `mm-rvq-codec`。新增：LFQ 的 sign 量化 $\mathrm{Index}(z)=\sum 2^{i-1}\mathbf 1\{z_i>0\}$ 与熵惩罚 $\mathcal L_\text{ent}=\mathbb E[H(q)]-H[\mathbb E(q)]$；IBQ 的全码字 softmax 直通 $\mathrm{Ind}=\mathrm{Ind}_\text{hard}-\mathrm{sg}[\mathrm{Ind}_\text{soft}]+\mathrm{Ind}_\text{soft}$。「码本越大越好」只在 LFQ / FSQ / IBQ 下成立。
- 每 token 比特数与压缩率：256²×3×8 bit vs 256×14 bit ≈ 439×；TiTok 1D tokenizer（256² 只要 32 token）与 VAR 的多尺度残差 tokenizer。
- 统一 tokenizer（GE#9，从 unified-design-space 移入，评审要求给谱系文减负）：语义 token 与像素 token 的矛盾；五种做法：VILA-U 对比损失、UniTok 多码本、TokenFlow 双码本、TA-Tok、Manzano 混合 adapter；RecA 自重建对齐。对比损失部分引用 `mm-contrastive-encoder`。
- 资料提醒：LlamaGen tokenizer 的 rFID 摘要写 0.94、正文表另有 2.19，测试分辨率条件没对上，引用前核实。
- 图：`QuantGeometry`（VQ 最近邻 / LFQ 超立方体顶点 / FSQ 网格 / IBQ softmax）；统一 tokenizer 五种做法对照。

### mm-gen-latent（order 2｜B4｜P1）重建分数不决定生成质量：连续 latent 的压缩倍数、通道数与语义对齐
前置：`mm-diffusion-basics`、`mm-gen-tokenizer`｜站内相关：无｜并入：GE#1｜survey：visual-generation-unified §1.2、D9、P2
- 连续 latent 的演化：SD-VAE f8c4 → 16 通道 → DC-AE f32 / f64；工业侧 f16c64（Qwen-Image-2.0，2605.10730）、f16c32（HunyuanImage 3.0）、FLUX.2 32 通道（f8c32 是推断，未找到官方明文）。
- 两本账：每像素浮点数 vs token 数。f16c64 与 f8c16 每像素都是 0.25 个浮点数，但前者 token 数少 4 倍；和理解侧的 ℓ 对照。
- 重建与生成的矛盾：VA-VAE f16d32 rFID 0.26 / gFID 22.62，加 VF loss 后 0.28 / 15.82（VA-VAE 表 2）。rFID 与 gFID 的定义引用 `mm-diffusion-basics`。
- 语义对齐：REPA $\mathcal L=\mathcal L_\text{velocity}+\lambda\mathcal L_\text{REPA}$（第 8 层对齐 DINOv2，λ = 0.5，收敛快 17.5×）/ REPA-E；RAE、Scale-RAE 用冻结的表征编码器当 latent；JiT 回到像素空间做 x-prediction（统一模型里的像素空间路线 SenseNova-U1、PixelUMM 在 `mm-unified-design-space`）。
- 资料提醒：Qwen-Image-VAE-2.0（2605.13565）的具体数字需读全文；Qwen-Image-2.0 的参数量与 DiT patch 大小未公开。
- 图：重建-生成权衡散点（VA-VAE 表 2）。

### mm-dit（order 3｜B4｜P1）DiT 与 MMDiT：一张图在扩散 Transformer 里是多少 token、每步多少 FLOPs，文本和参考图从哪进
前置：`mm-diffusion-basics`、`mm-gen-latent`、`mm-mrope`、`mm-image-tokens`｜站内相关：无｜并入：GE#3、GE#10、GE#13｜survey：visual-generation-unified §1.6、§1.8、D2、P4/P11/P14
- patchify：$N=(H/(fp))(W/(fp))$，和理解侧 ℓ 对照（ℓ 换成 f·p）；`in_channels` 64 = 16 通道 × 2×2 patch；adaLN-Zero。推导：p 减半 FLOPs × 4；每步 FLOPs = 2·参数·N + 注意力项，CFG × 2。
- 文本注入三种形态：cross-attn（Wan）、MMDiT 双流（SD3、Qwen-Image 60 层）、单流（Z-Image）与混合（FLUX.1 19 + 38、FLUX.2 8 + 48）。文本编码器换成 LLM / VLM（Qwen2.5-VL、Mistral-3 24B、Qwen3）；用 VLM 当条件编码器的模型不算统一模型。
- 参考图走哪条路进模型（GE#10，图像编辑只写这一节）：通道拼接（InstructPix2Pix 2211.09800，参考图 latent 与噪声 latent 在通道维拼起来）；序列拼接 + RoPE 虚拟时间偏移（FLUX.1 Kontext 2506.15742、Z-Image-Edit：参考图 token 接在序列里，用时间轴上的偏移区分参考图与目标图，和 `mm-mrope` 的多轴位置号是同一个工具）；VLM 语义 + VAE 双通道（Qwen-Image-Edit）。推参考图数 × N 的注意力代价；多参考图时参考图 KV 在第 0 步算好、后续步复用，最多快 2.5×（FLUX.2 [klein] 9B KV 的 HF model card）。闭源编辑系统没有细节，不写。
- RoPE 轴拆分 [16,56,56] / [32,32,32,32] / MSRoPE，多轴 RoPE 引用 `mm-mrope`。
- 读 config 走一遍（GE#13）：Qwen-Image 1328² → 83×83 = 6889 token；动态 shift 在 seq_len 256–8192 之间插值（shift 公式引用 `mm-diffusion-basics`）。FLUX 的 HF config 需要登录，改用 GitHub 代码（`flux/src/flux/util.py`、`flux2/src/flux2/model.py`）。
- 图：三种文本注入方式的块图；参考图三条路的块图；token 数对照条形图（理解侧图像 / DiT 图像 / 视频 DiT）。

### mm-video-gen（order 4｜B4｜P2）视频生成的 token 账：因果 3D VAE、时空 patch 与百万级序列的上下文并行
前置：`mm-dit`、`llm-parallel-overview`、`llm-memory-ledger`｜站内相关：无｜并入：GE#14、GE#15｜survey：visual-generation-unified §1.10、D7、P15/P16
- 因果 3D VAE：首帧为什么单独编码；Wan VAE 的分块编码 + feature cache。
- token 账：$L=(1+T/4)(H/16)(W/16)$，81 帧 720p → 21 × 45 × 80 = 75,600 token；Wan 2.2 TI2V 的 4×16×16。Wan 论文里的「1M token」是作者讨论的极端长度，不是 81 帧 720p。
- 每层 FLOPs ∝ $L(\alpha bsh^2+\beta bs^2h)$：1M token 时注意力占比可达 95%，DiT 激活系数 γ > 60。
- 2D 上下文并行（Ring 外层、Ulysses 内层）把通信占比降到 1% 以下，CP / Ulysses 的背景引用 `llm-parallel-overview`；和 LLM 的三处不同：双向注意力、没有 KV cache、多步采样。
- 边界一节（GE#15，P3）：自回归视频与「世界模型」：Diffusion Forcing 每帧不同噪声级、Self-Forcing 修正训练与推理的分布错位、CausVid / LongLive 在视频扩散里用 KV cache、MAGI-1；把 Emu3.5、Cosmos 叫作世界模型时这个说法到哪为止。Sora / Veo / Kling 等产品没有架构论文，不写。
- 图：视频 → 3D VAE → 时空 patch 的尺寸流水；注意力与线性层 FLOPs 占比随序列长度的曲线。

### mm-ar-image-gen（order 5｜B4｜P1）自回归画图有三条路：raster 逐 token、next-scale 与连续 token 的 diffusion loss，和扩散的差别在串行步数与每步的瓶颈
前置：`mm-gen-tokenizer`、`mm-diffusion-basics`、`mm-dit`、`mm-multicodebook-generation`、`mm-native-multimodal`、`llm-norm-residual`†（回顾框放本篇）、`llm-inference-compute`†（算术强度回顾框在 image-cost）｜站内相关：无｜并入：GE#4、GE#7、GE#12（一半）｜survey：visual-generation-unified §1.4、D5、D8、P5/P8/P13
- raster AR：LlamaGen 的 CFG 作用在 logits 上 $\tilde\ell=\ell_u+s(\ell_c-\ell_u)$，vLLM 加速 3.26–4.14×，3.1B 模型 FID 2.18；MaskGIT / Show-o 的并行揭开（约 20 步）。
- next-scale：VAR 尺度金字塔（10 个尺度共 680 = Σ patch_nums² 个 token）、块因果掩码、FID 1.73；Infinity 的 bitwise 生成；与语音多码本「粗到细」的对照（引用 `mm-multicodebook-generation`）。先排除：「VAR 比 raster AR 少两个数量级计算」只在不用 KV cache 时成立——引理 B.1 的 $\sum i^2=O(n^6)$ 以无 KV cache 为前提，有 KV cache 时两者都是 $O(n^4)$，VAR 省的是串行步数 $O(n^2)\to O(\log n)$。
- 连续 token：MAR 的逐 token 去噪头 $\mathcal L=\mathbb E\|\varepsilon-\varepsilon_\theta(x_t\mid t,z)\|^2$（FID 1.55）；NextStep-1 的 14B 主干 + 157M flow head。先排除「自回归必须是离散 token」。
- 全离散 early fusion 的训练稳定性（GE#7，本专栏这段推导的唯一主场；「原生多模态」的定义链 `mm-native-multimodal`）：同一词表做 NTP；Chameleon 的 norm 增长与发散；softmax 平移不变性为什么引发 logit 范数竞争；QK-Norm 与 z-loss $10^{-5}\log^2Z$；Emu3 视觉 loss 权重 0.5；Emu3.5（约 13T token、DiDA 并行解码约 20×）；ERNIE 5.0、LongCat-Next 各一句。RL 修复离散 AR：X-Omni 用 GRPO 追上扩散，可以不用 CFG。
- 一张图的推理账（GE#12 的前一半，本专栏图像生成推理账的主场）：raster / next-scale / 并行揭开 / DiDA / 扩散五种形态的串行步数与每步工作量；roofline 对接——扩散每步一次处理整张图的 token，受算力限制；AR 解码每步一个 token，受访存限制（算术强度回顾框在 `mm-image-cost`）；蒸馏到 4–8 步（Qwen-Image-2.0 DMD 40 → 4 步、Z-Image-Turbo 8 NFE）；CFG 让 batch 翻倍；闭源锚点：Gemini 2.5 Flash Image 每张图按 1290 个输出 token 计费。LLM 内嵌扩散与统一模型复用文本前缀 KV 的账在下一篇。
- 图：三条路的生成顺序网格（raster 逐格 / next-scale 逐尺度 / MAR 逐 token 去噪）；串行步数 × 每步工作量散点（标算力受限与访存受限两个区域）。

### mm-diffusion-in-llm（order 6｜B4｜P1）LLM 内嵌扩散：混合损失、图内双向掩码与 MoT 参数分流
前置：`mm-diffusion-basics`、`mm-gen-latent`、`mm-fusion-entry`、`mm-native-multimodal`、`mm-ar-image-gen`｜站内相关：无｜并入：GE#6、GE#16、GE#12（后一半）｜survey：visual-generation-unified §1.7、D4、P7/P17
- 主例是 Transfusion 与 BAGEL，HunyuanImage 3.0、Show-o2、JanusFlow 作对照。
- 混合损失与掩码：Transfusion $\mathcal L=\mathcal L_\text{LM}+5\,\mathcal L_\text{DDPM}$；文本因果、图内双向、BOI / EOI 的掩码构造；在 Transfusion 论文的对比条件下，用 Chameleon 1/34 的算力追平 T2I FID。
- MoT 参数分流：BAGEL 把全部参数复制成两个专家并硬路由（MoT 机制引用 `mm-fusion-entry`）；noisy / clean VAE token 与 ViT token 三类视觉 token；训练序列里一张图出现几份、对应的 token 账；KV cache 存哪一份。
- BAGEL 能力出现的顺序（以「达到峰值 85% 所需 token」为口径：理解约 0.18T、生成约 0.68T、编辑 2.64T、智能编辑 3.61T）与四阶段数据配比（GE#16，不写成单模型拆解）；GenEval 0.82（不用 rewriter）/ 0.88（用 LLM rewriter，Table 5 的 BAGEL†）。
- HunyuanImage 3.0：同一个 80B MoE（激活 13B）对文本做 NTP、对 f16c32 VAE latent 做扩散（Transfusion 式），掩码为广义因果注意力（报告 §3）。Show-o2 的 flow head；JanusFlow。
- 推理账（GE#12 的后一半）：内嵌扩散每张图要在 LLM 主干上跑多少步、每步处理多少 token；统一模型服务时复用文本前缀的 KV，只对图像部分迭代去噪，省掉的比例（我算的）；和上一篇五种形态并列进同一张散点。
- 图：`AttnMaskGrid`（Transfusion / BAGEL / HunyuanImage 3.0 并排）；BAGEL 一条训练序列里三类视觉 token 的布局。

### mm-flow-grpo（order 7｜B4｜P2，短篇）GRPO 用到扩散模型：Flow-GRPO 把确定性 ODE 换成保边缘分布的 SDE 来得到随机策略
前置：`mm-diffusion-basics`、`mm-rl-question-filtering`（GRPO 回顾框）、`llm-grpo`†｜站内相关：无｜并入：GE#11｜survey：visual-generation-unified D6、P12
- ODE 采样不能直接当策略：确定性映射给不出每一步的 log-prob。
- 保边缘分布的 ODE → SDE：$\sigma_t=a\sqrt{t/(1-t)}$，每一步变成高斯，log-prob 与两个高斯策略之间的 KL 都有闭式。推导放折叠，每步写明用了 Fokker-Planck 方程的哪一项。
- 训练 10 步、推理 40 步的解耦；DanceGRPO、MixGRPO、SRPO 各改了哪一项。
- 离散自回归侧直接用 GRPO（X-Omni、Emu3.5），和扩散侧对照（X-Omni 的细节在 `mm-ar-image-gen`）；reward hacking 与多样性坍缩。
- 篇幅：短篇，按「推导折叠 + 一张图」写。图：同一边缘分布下的 ODE 轨迹与 SDE 轨迹。

### mm-vla-actions（order 8｜B4｜P2）动作也是一种输出模态：分箱 token、DCT + BPE 压缩与 flow matching 动作专家
前置：`mm-diffusion-basics`、`mm-diffusion-in-llm`、`mm-coordinates`、`mm-rvq-codec`｜站内相关：无｜并入：DG#7、DG#8｜survey：docs-grounding-agents §1.5、D10–D11、A11/A12
- 边界：只讲动作怎么接到 VLM 主干，机器人硬件、遥操作、sim2real、真机 RL 不讲。先排除：VLA 不等于 VLM 直接输出动作 token，π0 系和 GR00T 用连续动作头。
- 分箱 token：RT-2 每维均匀分 256 bin；OpenVLA 先按训练数据 1%–99% 分位数截断再分 256 bin，并覆盖 Llama 词表中最少用的 256 个 token。分箱量化误差与每 token 信息量，和 `mm-coordinates` 的量化误差是同一个式子；高频控制下每个 token 的边际信息趋零。
- FAST：DCT 让能量集中到低频 → 量化 → 低频优先展平 → BPE（词表 1024）；1 秒 chunk 的 token 数 35 → 20、105 → 29、700 → 53；推理 750 ms vs 100 ms；与音频 codec token 的类比（引用 `mm-rvq-codec`）。
- π0：PaliGemma 3B + 300M 动作专家（独立权重，只在注意力层交互，和 MoT 同形，引用 `mm-diffusion-in-llm`）；三块注意力掩码；前缀 KV 只算一次，10 步积分只算后缀，共 73 ms；flow matching 动作损失引用 `mm-diffusion-basics`。论文与 openpi 代码的符号约定不一致，标出。
- π0.5 先离散预训练再接 flow；Knowledge Insulation 的 stop-gradient；π0.7（2604.15483）与 RTC（2506.07339）；GR00T 的 DiT 头（N1.6 发布时间的说法冲突）；与 Thinker–Talker 对照：都是在 LLM 后面挂一个新输出模态的生成器。
- 图：π0 的三块注意力掩码与 KV 复用（`AttnMaskGrid`）；1 秒动作 chunk 在三种 token 化下的长度。

### mm-unified-design-space（order 9｜B4｜P1）同时看图和画图的统一模型要做四个选择：视觉表征、生成头、参数共享与注意力掩码
前置：`mm-gen-tokenizer`、`mm-gen-latent`、`mm-ar-image-gen`、`mm-diffusion-in-llm`、`mm-native-multimodal`、`mm-fusion-entry`｜站内相关：无｜并入：GE#5、GE#8；LS#7（Emu3.5、HunyuanImage 3.0 作主例）｜survey：visual-generation-unified §1.7、§1.9、P6/P9/P18 与第 116–119、321、337 行；landscape-2026 MC8
- 生成侧收尾的谱系篇，放在本章机制篇之后（评审要求：谱系篇不被别的篇依赖，只链接）。按 overview.md 写：2023–2026 时间线流程图，每条边标「加了什么」，节点可点到 h2；四个选择各占一个 h2，回答本章固定问题；推导只链接，不重推。
- 先排除：「统一模型就是一个共享的视觉 tokenizer」不成立（Janus、BAGEL、HunyuanImage 3.0 都把两侧表征分开）；Qwen-Image、FLUX.2 这类用 VLM 当条件编码器的模型不算统一模型。
- 理解和生成放进同一个模型会互相帮忙吗（受控实验的结论，一个 h2）：BAGEL 报告了随数据量出现的能力（顺序链 `mm-diffusion-in-llm`）；UniSandbox（2511.20561）发现推理生成与知识迁移存在明显 gap；2609.01607 的受控研究发现两个目标被迫走同一条计算路径时一方会压制另一方，解耦视觉计算后才转为协同；Manzano 在 300M–30B 规模下几乎没有冲突。结论照写为「证据是混合的」。
- 轴 1 表征：共享还是解耦（Janus 解耦的动机）；统一 tokenizer 的细节链 `mm-gen-tokenizer`；像素空间、不要编码器也不要 VAE：SenseNova-U1（2605.12500）/ U1.5（2609.11929）用 32×32 像素 patch 在像素空间做 flow matching、配 MoT，PixelUMM（2609.38597）在像素空间统一图像和视频的理解与生成；和 `mm-gen-latent` 里 JiT 回到像素空间是同一方向。
- 轴 2 生成头：离散 NTP（Chameleon、Emu3.5，稳定性链 `mm-ar-image-gen`）；LLM 内嵌扩散（链 `mm-diffusion-in-llm`）；冻结 MLLM 外接扩散（GE#8，本篇新内容，压成一个 h2：MetaQuery 256 个 query、BLIP3-o、Bifrost-1、OmniGen2、InternVL-U，三种接口：query、语义特征、VLM 隐状态）；离散扩散（MMaDA、Lumina-DiMOO）。
- 轴 3 参数共享：dense / MoT / MoE（MoT 链 `mm-fusion-entry`）；HunyuanImage 3.0 的 80B MoE。轴 4 注意力掩码：文本因果、图内双向、广义因果（掩码图链 `mm-diffusion-in-llm`）。
- 末尾：各模型在四个选择上的取值总结表（原 16 个模型 + SenseNova-U1、PixelUMM，共 18 个），三条路并存、没有收敛；主流框架怎么表达（diffusers 与 transformers 的拆分、vLLM-Omni 对生成 stage 的支持，动笔前核实）；闭源（GPT-4o「natively embedded」、Gemini Image）只写有日期、有出处的接口事实（GE#17 不单独成篇）。
