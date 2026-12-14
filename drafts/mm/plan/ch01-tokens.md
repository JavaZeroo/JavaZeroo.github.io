# 多模态笔记 PLAN §1 每篇要点：第 1 章 图像和声音变成 token

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 1 章 图像和声音变成 token

### mm-series-intro（order 0｜B1｜P1）多模态模型比 LLM 多出五个设计维度和一章系统问题：从一条带图带声的请求看专栏地图
前置：无（默认读者已读 5 篇已发布 llm 文章，见 §0.4）｜站内相关：K3、V4.1 连载｜并入：无（地图篇）｜survey：landscape-2026 §0、§4、§5；omni §5；audio-speech §5
- 用一条「截图 + 语音提问 → 语音回答」的请求走完全程，配 `MmPipeline` 总图，每个方块链到负责它的文章：像素 → patch → 合并 → LLM token → 位置号；波形 → log-mel → 编码器特征；Thinker 出文本、Talker 出码本、声码器出波形。
- 两条实算走查（移植自 case-anchored，只给结论，推导链到主场）：1920×1080 截图在 Qwen3-VL-8B 下，1080/32 = 33.75 取整为 34，60×34 = 2040 个 token，同一张图在其他模型里是 280–2691 个；10 秒语音在 Qwen3-Omni 下约为 $10\cdot f_\text{LLM}$ 个音频 token（$f_\text{LLM}$ 与代码、论文两种取值的出入链 `mm-audio-tokens`）；Talker 每帧出 K 个码本，声码器把每帧上采样回 24 kHz 波形（K、上采样倍数代入链 `mm-multicodebook-generation`、`mm-speech-detokenize`）。
- 五个设计维度：编码器；连接器（每个 LLM token 管多少像素 ℓ）；LLM 侧位置编码；时间编码；输出端（坐标文本、语音码本、图像 latent、动作）。每个维度对应哪几章；系统问题（异构负载、编码器放哪、EPD）单独是第 8 章。
- 先排除八个常见误解，每条一句话并链到主场：原生多模态 ≠ 没有编码器；音频 LLM 的输入多数不是离散 token；token 越少 ≠ 越省；Qwen3-Omni 的「MTP 模块」≠ DeepSeek 的 MTP；234 ms 首包 ≠ 用户说完到听到；thinking with images ≠ 模型画图；统一理解与生成的模型多数不是纯自回归；POPE F1 高 ≠ 幻觉少。
- 五个设计维度的快照，标明 2026-10：每个维度只写一行「已收敛 / 仍有分歧」。已收敛：合并 + MLP、视频时间用文本时间戳（多数模型；Qwen3.5-Omni 是文本时间戳与 TMRoPE 叠加）、Thinker–Talker。仍有分歧：编码器自研还是沿用 SigLIP 续训、LLM 侧要不要多轴 RoPE（线性注意力混合主干只在部分层有 RoPE）、语音输出离散还是连续、统一生成的三条路。逐模型的矩阵在 `mm-landscape`。
- 声明 §0.5 的标注约定与术语表；给出专栏地图：10 章各回答什么问题、依赖 DAG（`DepDag`，阅读路径分色，一小时速览不上色）、§0.7 的七条阅读路径；说明背景知识在 llm 专栏，模型特有内容在 K3、V4.1 连载与卫星连载。
- 发布方式：B1 最后写，作为地图先发；`MmPipeline` 的 `LINKS` 表里未写的篇填 `null`，每批写完回填再发一次。

### mm-image-tokens（order 1｜B1｜P1）一张图变成多少 token 由三个数决定：patch 边长、合并倍数与像素预算
前置：无｜站内相关：`kimi-k3-06`、`deepseek-v41-07`｜并入：VE#0、VE#7（动手框）｜survey：vision-encoder §1.4、§2.1–2.2、篇 A/H；landscape-2026 D1；mm-systems §2.1
- 开头放第 1 章的「本章地图 + 固定问题」框。先排除「视觉 token 数 = patch 数」。
- 通式 $N=\lceil H/\ell\rceil\lceil W/\ell\rceil+N_\text{special}$，$\ell=p\cdot s$ 是一个 LLM token 管的像素边长（本专栏图像 token 数的唯一主场）；28 / 32 / 42 / 48 / 56 / 64 px 这把尺子上各家的位置（`TokenRuler`）。预算缩放因子 $r=\min(1,\sqrt{B\ell^2/HW})$。
- 三种 resize 规则：Qwen `smart_resize`（factor 28 / 32、min/max_pixels 的取整与夹紧）；InternVL 448 tile + 缩略图（这里只算 token 数，切块在序列里怎么排见 `mm-connector`）；Gemma 4 固定 token 预算（70 / 140 / 280 / 560 / 1120 五档，Algorithm 1 的向下取整）。「原生分辨率」也会取整和夹紧。
- 同一张 1080p 截图的 token 数表（数字取自 survey landscape-2026 D1）：Qwen3-VL 2040、Gemma 4 默认 280、Gemini 3 high 1120、GPT-5.4/5.5 high 2448、Claude 4.7+ 高分辨率档 2691（长边 ≤ 2576 px、≤ 4784 token，更早的模型长边 ≤ 1568 px）。闭源只按官方公开的计费规则算，标快照日期。另列三行站内对照，细节只链接：K3 的 3584² → 16384 token（K3 第 6 篇）；V4.1 的方图上限 1302² → 961 个视觉 token、994 个位置（V4.1 第 7 篇，1024 是位置上限）；DeepSeek-OCR 的 ℓ = 64（`mm-visual-text-compression`）。
- 只在代码里看得到的两处：Qwen 系 processor 把单张图复制成两帧，去配 temporal patch；processor 先按 2×2 组重排 patch，PatchMerger 才能直接 view。
- 「token 少不等于省」只留一句，算力账链到下一篇 `mm-image-cost`；这 N 个 token 怎样排进一条消息链到 `mm-input-sequence`。
- 动手框（移植自 modality）：用 transformers 的 image processor 对同一组截图和文档页计数，画每 token 像素数与字号的关系。页面放 `TokenCalc`（分辨率 × 模型 → token 数）和 `ConfigCard`（Qwen3-VL-8B 的 patch_size、spatial_merge_size、min/max_pixels）。

### mm-image-cost（order 2｜B1｜P1）一张图的算力与显存账：ViT 的线性项与 N² 项、编码器与 LLM 的算力比、每 token 的 KV
前置：`mm-image-tokens`、`llm-memory-ledger`、`llm-inference-compute`†（回顾框放本篇）｜站内相关：`deepseek-v41-07`｜并入：SY#0（「传输字节」一节移交 `mm-epd`）、SY#9（附注）｜survey：mm-systems §2.2–2.3、P1、P10；vision-encoder §2.3–2.4；landscape-2026 D2
- 单图 token 的跨度：Qwen3-VL 64–16384，相差 256 倍。token 数引用上一篇。
- ViT 每层 FLOPs $=2NP+4N^2d$（本专栏 ViT FLOPs 的唯一主场）；窗口注意力把 $N^2$ 项换成 $4Nwd$。Qwen2.5-VL 保留了 4 层全局层，最大分辨率时这 4 层的注意力 FLOPs 与全部线性层同量级，所以「窗口注意力让 ViT 变线性」不成立。4K 图的 ViT 计算超过 8B LLM 的 prefill，约占 55%（我算的，附脚本）。
- 编码器 / LLM 算力比 $R=P_v s^2/P_a$（只算线性层）：Qwen3-VL-235B 约 0.07、30B-A3B 约 0.5、V4.1 约 0.46、Step3 约 1.8（都按 config 推算；Step3 的 ViT 约 4.3B 待核实）。由此解释大模型的编码器为什么停在 0.3–0.7B，以及小激活 MoE 为什么更需要把编码器拆出去。
- LLM 很小时编码器成了大头（端侧模型）：按同一个式子，MiniCPM-V 4.6（SigLIP2-400M + Qwen3.5-0.8B，4× / 16× 两档压缩）的 R 约为 2 / 8（我算的，按 config 复核）；Gemma 4 的小编码器档与 70 token 档（档位与编码器参数量动笔前对 Gemma 4 报告）；MiniCPM-o 4.5（9B）在 12 GB 以内跑全双工。ViT 量化的附注放这一节：FP8 checkpoint 为什么整段 ViT 仍是 BF16（Qwen3-VL-235B FP8 config 的 `ignored_layers`），文献对 ViT 量化敏感度的分歧只列出处。
- 「ViT 才 0.4B，可以忽略」不成立：平均开销很小（LongCat 视觉 89.85 vs LLM 3531 TFLOPs），训练和服务的问题出在方差。
- llm 推理回顾框（`llm-inference-compute`† 发布前全专栏唯一一处）：KV 每 token $=2\cdot L\cdot n_\text{kv}\cdot d_h\cdot b$（vLLM §3 的 800 KB 例子）；chunked prefill 一段（Sarathi 的切块与掩码，数学上与整条 prefill 等价）；decode 的算术强度等于这一步喂进模型的 token 数，一段。llm 篇发布后换成链接。
- 代入多模态的数字（本篇只做代入，不重推）：Qwen3-VL-8B 每 token 144 KiB、235B 188 KiB、Qwen3.5 混合注意力 30 KiB；一张 1024² 图在三个模型里各占多少。混合主干要注明：公式里的 $L$ 只数全注意力层（$L_\text{full}$），线性注意力层的递推状态大小与 token 数无关，这就是 Qwen3.5 只有 30 KiB 的原因。
- E→P、P→D 的传输字节交给 `mm-epd`。图：`CostStack`（交互：调分辨率与 LLM 规模，看 ViT 线性项、注意力项、LLM prefill 的堆叠，带一个端侧档）；`ConfigCard`。

### mm-native-resolution-vit（order 3｜B1｜P1）原生分辨率 ViT 靠三件事处理任意尺寸的图：NaViT 打包、2D RoPE 与位置嵌入插值
前置：`mm-image-tokens`、`mm-image-cost`、`llm-rope`†、`llm-flash-attention`†（两个回顾框都放在本篇）｜站内相关：`kimi-k3-06`｜并入：VE#3｜survey：vision-encoder §1.3、§2.6、篇 E
- 先排除：原生分辨率不是「不缩放」（引 `mm-image-tokens`）；它和「切块 + 缩略图」不是一回事。
- NaViT 打包 + 块对角掩码，对应 LLM 侧 `cu_seqlens` 的 varlen 注意力，padding < 2%。回顾框：varlen 与 `cu_seqlens` 是什么。
- 回顾框：1D RoPE 的相对性。由它推 axial 2D RoPE：每轴分到 $d_h/4$ 个频率对，内积只依赖 $(\Delta h,\Delta w)$；对比 RoPE-Mixed。本篇是多轴 RoPE 推导的主场，`mm-mrope` 直接引用。
- 可学习绝对位置嵌入的 bilinear / bicubic 插值（GLM-4.1V 式 1–2 的坐标映射、Qwen3-VL 48×48 表插值），写出插值坐标的归一化公式；为什么 MoonViT、GLM-4.1V、Qwen3-VL、Gemma 4、K3 都同时保留两种位置编码。
- Qwen2.5-VL 的窗口注意力 + 4 层全局层只讲结构，FLOPs 引用 `mm-image-cost`。NaFlex（SigLIP 2）与 FlexiViT 的 patch resize 各一段。
- 图：`AttnMaskGrid`（打包序列与块对角掩码）；`FreqBands`（2D 频率对按 h / w 分配）；位置嵌入网格插值示意。

### mm-contrastive-encoder（order 4｜B2｜P1）对比学习的编码器学到了什么：InfoNCE 的互信息上限与 SigLIP 的 sigmoid 损失
前置：`mm-native-resolution-vit`、`llm-parallel-overview`｜站内相关：`deepseek-v41-07`、`deepseek-v41-08`｜并入：VE#1｜survey：vision-encoder §1.2、§2.5、篇 B
- CLIP 对称 InfoNCE：对 logit 的梯度是 $p_{ij}-\delta_{ij}$，每个负例的梯度依赖整行的归一化项，所以要 all-gather 并物化 B×B 矩阵。
- InfoNCE 的互信息下界 $I\ge\log B-\mathcal L$：B = 32768 时上限约 10.4 nats，对比目标能装下的信息量有上限。
- sigmoid 损失逐对做二分类，梯度只依赖 (i, j) 一格；偏置初值 b = −10 对应 32k batch 下正对的先验 log-odds（SigLIP 正文与 Algorithm 1 里 b 的符号不一致，动笔前对 PDF）。
- chunked 实现：collective permute 转 D 圈，显存从 $|B|^2$ 降到 $b^2$；对照 Inf-CL（softmax 也能分块）。sigmoid 去掉的是归一化耦合，不是 batch 上限，两者都在约 32k 饱和。
- SigLIP 2 在 sigmoid 损失上叠加了什么：LocCa 解码器、训练到 80% 时加自蒸馏与 masked prediction、NaFlex。
- 站内对接只链接：V4.1 第 7 篇 DeepSeek-ViT 第一阶段的对比训练；V4.1 第 8 篇「对比学习阶段把通信藏在计算后面」的排程。CLIP 本身就是 embedding 模型，检索用法链 `mm-visual-retrieval`。
- 图：B×B logit 矩阵（softmax 按行归一 vs sigmoid 逐格）；chunked sigmoid 的轮转图。

### mm-encoder-blind-spots（order 5｜B2｜P1）对比编码器漏小字有四个原因，各家的补法一一对应：换目标、加分辨率、换数据、取中间层
前置：`mm-contrastive-encoder`、`mm-native-resolution-vit`｜站内相关：`kimi-k3-06`｜并入：VE#2、VE#4｜survey：vision-encoder §1.2、§2.7、篇 C/D
- 先排除：「对比编码器不会读字」不成立，CLIP 系的 OCR 强于 SSL；差距是相对 caption / 自回归目标和低分辨率而言的。
- 原因 1 训练目标。先交代 CLIP 当年为什么选对比：以 zero-shot ImageNet 衡量，transformer 语言模型目标比 bag-of-words 预测慢 3×，对比目标再快 4×（CLIP Fig. 2）；选对比是为了训练效率，代价是丢掉细粒度文本。同架构同数据下 TextVQA 为 CLIP 24.6 / 26.3、CapPa 30.6、AIMv2 37.5（AIMv2 Table 9b）；ARO 的 bag-of-words 捷径。补法（VE#4）：CapPa 并行预测、AIMv2 前缀注意力 + 像素 MSE、OpenVision 2 去掉文本编码器；K3 从零 NTP 训 ViT 只链 K3 第 6 篇。
- 原因 2 分辨率：每 token 像素数与字号的换算（我算的）；汉字笔画密，同样字号下需要的像素比拉丁字母多，CJK 单列一行（换算按常见字体实测，标「我算的」）。MM1 发现分辨率的影响大于编码器大小。补法链接 `mm-native-resolution-vit`。
- 原因 3 数据：Web-SSL 只用 1.3% 文本密集图，OCR & Chart 就反超同尺寸 CLIP；Kimi-VL 加大 OCR 数据后 caption loss 出现涌现。
- 原因 4 取哪一层：LLaVA 用倒数第二层，PE 显示最好的特征在中间层，DeepStack 取多层（机制在下一章 `mm-fusion-entry`，这里一句话）。
- MMVP 的 CLIP-blind pair：除了小字，还漏朝向、计数、视角。
- 编码器初始化路线有五条，本篇只讲其中「换训练目标」这一条，其余路线（直接用对比编码器、MIM → 对比、从零 NTP、用 LLM 权重初始化）在 `mm-landscape` 的编码器维度。互信息上界与 caption 交叉熵的对比标「这是我的解读」。图：四个原因 × 补法对照图；TextVQA 条形图。

### mm-audio-tokens（order 6｜B1｜P1）一秒音频进 LLM 是几个 token：log-mel、编码器下采样与上下文预算
前置：`mm-image-tokens`｜站内相关：无｜并入：AS#0、AS#4｜survey：audio-speech §1.1–1.3、§2.1、A1/A2；landscape-2026 第 103 行（Gemma 4）
- 先排除：理解侧多数模型输入的是连续编码器特征，不是离散 token（Kimi-Audio、MiMo-Audio 例外）。离散语音 token 在第 7 章输出端讲。
- log-mel 的来历：16 kHz、25 ms 窗、10 ms hop → 每秒 100 帧；80 或 128 个 mel bin。
- 帧率梯子 $f_\text{LLM}=100/(s_\text{conv}s_\text{pool}s_\text{adapter})$：Whisper conv stem stride 2 → 50 Hz（30 s 对应 1500 个 position，30 s → 3000 → 1500 → 750）；pooling → 25 Hz；MLP adapter → 12.5 Hz；AuT 用 Conv2D 降 8 或 16 倍。「12.5 Hz」是 token 帧率，不是采样率。每个时间 ID 对应多少毫秒（40 / 80 / 160 ms）在这里记一笔，TMRoPE 本身在 `mm-video-time`。
- 音频编码器从哪来（本专栏这一题的唯一主场）：弱监督 ASR（Whisper）、从零训的大规模 AED（AuT，20M / 40M 小时）、自监督（HuBERT / WavLM）、声音侧（BEATs / CLAP）、USM 结构的 Conformer（Gemma 4：305M、40 ms 一帧、训练时冻结；「从 680M 降到 305M」与冻结方式动笔前对 Gemma 4 §2.2–2.3）、不要音频编码器（Gemma 4 12B：40 ms 原始波形 16 kHz × 0.04 = 640 维，直接线性投影进 LLM，25 Hz）。XY-Tokenizer 表 1 说明为什么音频 LLM 多选有监督 ASR 编码器；SALMONN 双编码器。
- 30 s 感受野的约束：长音频切 chunk 独立编码，Voxtral 发现去掉 30 s padding 会变差；AuT 的动态窗口 1–8 s 兼顾流式与长音频。
- Qwen3-Omni 的帧率出入（全专栏只在这里完整写一次，标「只在代码里可见」）：论文写每个时间 ID 80 ms（12.5 Hz），代码每 1 s chunk 出 13 个 token（`_get_feat_extract_output_lengths`）、config `position_id_per_seconds = 13`、`n_window_infer = 800`；10 秒语音按代码是 130 个位置，按论文是 125 个。入口篇与 `mm-video-time` 只写变量加链接；卫星 `qwen3-omni` 01 补源码跟踪，数字链回这里。
- 上下文预算 $T_\max=L_\text{ctx}/f_\text{LLM}$：复算 Voxtral 32K 约 40 分钟、Qwen3.5-Omni 256K 放 10 小时以上（6.25 Hz）；Voxtral 在 50 / 25 / 12.5 / 6.25 Hz 上的消融；对照文本每秒 3–4 token。
- 图：`RateLadder`（波形 → log-mel → conv → pool → adapter，另加两行：USM Conformer 25 Hz、原始波形直接投影 25 Hz）；各模型输入帧率与上下文可容纳时长；`ConfigCard`（Qwen3-Omni 的 audio_config）。
