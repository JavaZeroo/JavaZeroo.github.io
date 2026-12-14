# 2025H2–2026 多模态模型全景

> 调研日期 2026-10-02。范围：2025-07 到 2026-10 发布的多模态模型与技术报告，前面补几个 2025 上半年的基线（Llama 4、Kimi-VL、Seed1.5-VL、BAGEL）。
> 一手来源优先级：arXiv 原文 > HF config / 仓库代码 > 官方 model card / API 文档 > 维基等二手（只用于闭源模型的发布日期）。
> 「我算的」= 按 config 或公开规则自己推的数，论文没给。「未核实」= 只在二手来源看到或没查到。
> 本次 WebSearch 配额中途用完，2026 年下半年闭源模型的细节、Meta 的新模型只查到维基级别，见 §9。
> 姊妹笔记：`vision-encoder.md`（编码器）、`omni.md`（Thinker–Talker、首包延迟）、`audio-speech.md`（语音 token），本篇只做横向对照，机制细节引用它们。

## 0. 这一块回答 LLM 开发者的什么问题

1. **过去 15 个月出了哪些多模态模型，哪些能读？** 读 = 有权重、有技术报告、transformers 或仓库里有可读的推理代码和 config。
2. **每个模型在五个格子里各选了什么？** 编码器（从哪来、多大）、连接器（几倍下采样、每个 LLM token 管多少像素）、LLM（哪个主干、视觉何时进预训练）、位置编码（ViT 内、LLM 内、视频时间）、输出端（只出文本 / 出语音 / 出图）。哪些格子已经收敛，哪些仍在分歧。
3. **哪些值得做成像站内 K3、DeepSeek-V4 那样的拆解连载，哪些只在知识篇里当例子。**

先给结论（每条在后文有出处）：

- **2026 年的旗舰几乎都是「原生多模态」**：视觉在主预训练里就进来，不再是「先训 LLM、后接 ViT」。Qwen3.5（early fusion）、Kimi K2.5（在 K2 上续训 15T 图文混合）、Kimi K3、GLM-5.3-Flash（GLM-5 系列第一个原生多模态）、DeepSeek-V4.1-Flash、MiMo-V2.5、Gemma 4、Seed2.0 都是。
- **编码器分三派**：沿用 SigLIP2-So400m 形状（Qwen 全系、Kimi K2.5/K2.6、Gemma 4 31B、Keye、Ling）；自研从零训（DeepSeek-ViT、MoonViT-V2、GLM-5V 的 CogViT、LongCat-ViT、微软 Mage-ViT、Mistral Medium 3.5）；无编码器（Gemma 4 12B Unified，48×48 像素块直接一次矩阵乘进 LLM）。
- **「每个 LLM token 管多少像素」从 28 px 到 64 px 不等**，这是比较各家视觉账本的第一个量。闭源 API 也公开了计费规则：Claude 28×28、GPT-5.2 以后 32×32 再乘 1.2、Gemini 3 按档位给固定预算。
- **LLM 侧位置编码出现分化**：Qwen、GLM-4.xV、Keye 用 M-RoPE 族（Qwen3-VL 改成 Interleaved-MRoPE）；DeepSeek、Kimi、Step、MiniMax、Gemma 4 在 LLM 里只有 1D 位置甚至没有 RoPE（K3、GLM-5.3-Flash 的 MLA 不加旋转），2D 信息只在 ViT 里。视频时间普遍改用**文本时间戳**。
- **omni 的开源范式已定型**：Thinker–Talker、多码本 codec、MTP 补码本、流式卷积解码。2026 年的新问题是全双工（MiniCPM-o 4.5 的 Omni-Flow）和文本/语音速率对齐（Qwen3.5-Omni 的 ARIA）。
- **统一理解与生成没有收敛**：纯离散自回归（LongCat-Next、Emu3.5、ERNIE 5.0）、自回归 + 扩散解码器（GLM-Image、Manzano）、MLLM + DiT 头（InternVL-U、BAGEL）三条路并存。

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 原生多模态预训练：视觉什么时候进来、占多少

| 子问题 | 核心机制 / 结论 | 代表工作 |
|---|---|---|
| 视觉进预训练的时机与比例 | 固定总 token 预算下，「早融合、低视觉比例」优于「晚融合、高比例」：Early 10% vision → 视觉知识 25.8 / 文本推理 58.5；Mid 20% → 25.0 / 58.6；Late 50% → 24.2 / 57.8 | Kimi K2.5: Visual Agentic Intelligence，arXiv 2602.02276（2026-02），§2.1 Table 1 |
| early fusion 不掉文本能力 | Qwen3.5 model card：「Early fusion training on multimodal tokens achieves cross-generational parity with Qwen3 and outperforms Qwen3-VL」；训练效率「Near-100% multimodal training efficiency compared to text-only training」 | HF `Qwen/Qwen3.5-397B-A17B` README（2026-02-16）；无技术报告 |
| 原生训练的 scaling | 数据受限下端到端原生 MLLM 的设计空间与 scaling，视觉编码器与 LLM 规模正相关 | NaViL，arXiv 2510.08565（2025-10） |
| 范式综述 | 把「原生」形式化为 mid-fusion / early-fusion，按输入输出分 Multi-to-Text / Multi-to-Target / Multi-to-Multi | Toward Native Multimodal Modeling: A Roadmap，arXiv 2605.25343（2026-05） |
| 多模态 loss 归一 | 按样本做「square-root-normalized per-token loss」平衡文本与多模态数据 | Qwen3-VL Technical Report，arXiv 2511.21631，Introduction |
| 文本 SFT 激活视觉能力 | 「zero-vision SFT」：只用文本 SFT 数据，图像操作经 IPython 程序代理；视觉 RL 反哺文本（MMLU-Pro 84.7 → 86.4，GPQA-Diamond 84.3 → 86.4） | Kimi K2.5 §2.2、§2.3 Table 2 |
| 分模态 MoE 负载均衡 | 文本与图像各一套 aux-loss-free bias | DeepSeek-V4.1-Flash，arXiv 2609.19969 §2.1.1（站内 V4.1 第 7 篇已规划） |

### 1.2 视觉编码器：从哪来

| 派别 | 机制 | 代表 |
|---|---|---|
| 沿用对比学习预训练的 ViT | SigLIP2-So400m（27 层、hidden 1152、16 头、MLP 4304）几乎成了「默认形状」 | Qwen3-VL（「we default to the SigLIP2-SO-400M variant and use SigLIP2-Large (300M) for small-scale LLMs (2B and 4B)」，§2）；Qwen3.5/3.6/3.8 config 同形；Kimi K2.5（「Initialized from SigLIP-SO-400M」，§4.2）；Gemma 4 31B 的 550M 编码器（27 层 1152，Table 10）；Keye-VL-2.0、Ling-3.0-flash-VL config 同形 |
| 其他预训练编码器 | Perception Encoder（Meta）；C-RADIOv4-H（NVIDIA 蒸馏聚合）；RICE-ViT；AIMv2 | Step3 / Step-3.7-Flash（config `model_type: perception_encoder`，47 层 width 1536）；Nemotron 3 Nano Omni（C-RADIOv4-H，arXiv 2604.24954）；LLaVA-OneVision-1.5（`rice-vit-large-patch14-560`）；GLM-4.1V/4.5V（「initializes from AIMv2-Huge」，arXiv 2507.01006 §2） |
| 自研、从零训 | 对比学习 + 接小 LLM 做 NTP；或 MIM 蒸馏 + 对比 | DeepSeek-ViT（SigLIP loss 在 47B 图文对上、224² → 再接 4B MoE 做 236B token NTP，V4.1 §4.2）；MoonViT-V2（K3，NTP 从零训，站内 K3 第 6 篇）；CogViT（GLM-5V-Turbo：先用 SigLIP2 + DINOv3 双教师做 MIM 蒸馏，35% mask、224²，再用 NaFlex + SigLIP loss 在 8B 中英图文对上训，arXiv 2604.26752）；LongCat-ViT 637M（arXiv 2511.00279 §2.1）；Mage-ViT 4B（微软 Mage-VL，HF README）；Mistral Medium 3.5（「We trained the vision encoder from scratch」，HF README） |
| 无编码器 | 像素块经一次线性投影直接进 LLM | Gemma 4 12B Unified：「takes in 48×48×3 RGB patches, but replaces the 550M vision encoder by a single large matmul (35M parameters)」，arXiv 2607.02770 §2.3 |
| LLM 当编码器 | 用 Qwen2-0.5B 替代 CLIP，视觉 token 双向注意，可学习 query 因果注意 | DeepSeek-OCR 2（Visual Causal Flow），arXiv 2601.20552 §3.2 |
| 编码器本身的新架构 | MoE 视觉编码器；「ViT-5」现代化改造 | MoE-ViE，arXiv 2608.17402；ViT-5，arXiv 2602.08071 |

编码器预训练目标的谱系（SigLIP 2 / PE / DINOv3 / MetaCLIP 2）放 `vision-encoder.md`，本篇不展开。

### 1.3 图像怎么变成 token：patch、合并、分辨率策略

| 子问题 | 机制 | 代表 |
|---|---|---|
| patch → LLM token 的合并 | 2×2 相邻 patch 拼通道后过两层 MLP（最常见）；3×3 pixel-unshuffle；3×3 池化；两级卷积 | Qwen3-VL「a two-layer MLP to compress 2×2 visual features … into a single visual token」（§2）；DeepSeek-V4.1 3×3 pixel-unshuffle（§2.1.1）；Gemma 4 `pooling_kernel_size: 3`（config）；Step3 `understand_projector_stride: 2` 且 728 px → 169 token（config） |
| 分辨率策略 | 原生分辨率 + token 上限（Qwen、Kimi、DeepSeek-V4.1）；按档位的固定预算（Gemma 4：70/140/280/560/1120）；切块 tiling（InternVL3.5 448 tile、Step3 728 全局 + 裁剪块、MiniMax-M3 的 336 倍数网格） | Gemma 4 §2.1「restrict the maximum number of tokens, Nmax to the values 70, 140, 280, 560 and 1120」；InternVL3.5 HF README；MiniMax-M3 config `image_grid_pinpoints` |
| 按内容动态压缩 | 每个 tile 由路由器决定 256 或 64 token | InternVL3.5-Flash 的 ViR（Visual Resolution Router），训练阶段 ViCO；「reduce the number of visual tokens by 50% while maintaining nearly 100% of the performance」（HF README） |
| 端侧混合压缩率 | 4×/16× 两档可切 | MiniCPM-V 4.6（SigLIP2-400M + Qwen3.5-0.8B，HF README 2026-04） |

### 1.4 位置编码：ViT 内、LLM 内、视频时间

| 层级 | 机制 | 代表 |
|---|---|---|
| ViT 内 | 2D-RoPE + 可学习绝对位置嵌入插值（两者叠加） | Qwen3-VL「2D-RoPE and interpolate absolute position embeddings based on input size, following the methodology of CoMP」（§2），config `num_position_embeddings: 2304`（= 48×48 网格，我算的）；GLM-4.5V 双三次插值公式（2507.01006 §2 式 2）；Gemma 4「axial 2D-RoPE with non-causal attention and 2D absolute positional embeddings」（§2.1），代码里是 x、y 分开查表（`position_embedding_table` 形状 `(2, 10240, hidden)`，`modeling_gemma4.py`）；Kimi K2.5/K3 `pos_emb_type: divided_fixed`；DeepSeek-ViT 只写 2D-RoPE（V4.1 §2.1.1） |
| ViT 内（3D） | 视频帧在 ViT 里做时空注意 / 3D RoPE | Kimi K2.5 `video_attn_type: spatial_temporal`；MiniMax-M3 ViT `rope_mode: 3d`；Mage-ViT「3D rotary position encoding」 |
| LLM 内：M-RoPE 族 | 把 RoPE 频率对分给 t/h/w 三轴 | Qwen3-VL 改成交错分配（Interleaved-MRoPE，§2.1），`mrope_section [24,20,20]`；Qwen3.5 `[11,11,10]`（`partial_rotary_factor 0.25`，head_dim 256）；GLM-4.6V `[8,12,12]`（partial 0.5，head_dim 128）；Keye-VL-2.0 `[16,24,24]`；GLM-4.5V 称「3D-RoPE」（§2） |
| LLM 内：1D 或无 RoPE | 图像 token 在 LLM 里只按序号排，或干脆 NoPE | DeepSeek-V4/V4.1（1D YaRN，`qk_rope_head_dim 64`）；Kimi K2.5（1D YaRN）；K3 与 GLM-5.3-Flash（MLA 的 rope 维为 0 或不加旋转：GLM-5.3-Flash config `qk_rope_head_dim: 0`，并有 KDA 线性注意层）；Step-3.7-Flash（`rope_type: llama3`）；MiniMax-M3（1D，partial 0.5）；Gemma 4（全局层 `proportional` RoPE，滑窗层默认 RoPE） |
| 视频时间 | 文本时间戳替代「绝对时间 → position id」 | Qwen3-VL「each video temporal patch is prefixed with a timestamp … e.g., <3.0 seconds>」（§2.3）；GLM-4.5V「time index token after each frame」（§2）；LongCat-Flash-Omni「Second{i}‖Vi‖Second{j}‖Vj」（§2.4.1）；Qwen3.5-Omni 放弃 TMRoPE，同样改文本时间戳（§2.3） |

RoPE 本身和 YaRN 在站内「大模型笔记」调研里已有，只引用。

### 1.5 视频：时间维怎么压

| 机制 | 压缩量 | 代表 |
|---|---|---|
| 相邻两帧合成一个 temporal patch | 时间 2× | Qwen 全系 `temporal_patch_size: 2`；GLM-4.1V「replacing the original 2D convolutions with 3D convolutions」（§2）；LongCat-Flash-Omni「3D convolution with temporal stride of 2」（§2.4.1）；Nemotron 3 Nano Omni Conv3D 2× |
| 4 帧一组在 patch 级平均 | 时间 4× | Kimi K2.5 MoonViT-3D「lightweight temporal pooling … yielding 4× temporal compression」（§4.2）；K3 同类（`merge_type: sd2_tpool`） |
| 3D-Resampler | 6 帧 448² → 64 token，相对 ViT patch 数 96× | MiniCPM-V 4.5，arXiv 2509.18154；HF README |
| 按帧间相似度分快慢通路 | 关键帧高分辨率，静态帧低分辨率多帧 | Keye-VL 1.5 Slow-Fast，arXiv 2509.01563 |
| 运行时丢 token | 按帧间余弦相异度保留 token；与 Conv3D 合用在 512 帧上 −70% | Nemotron 3 Nano Omni 的 EVS（Efficient Video Sampling），2604.24954 |
| 编解码器原生 | 用 H.264/HEVC 运动矢量 + 残差能量分配 token，I/P 帧；视觉 token「over 75%」节省 | 微软 Mage-VL（HF README，2026-07，论文号未查到） |
| 长视频的注意力 | 把 DSA 稀疏注意力搬到 GQA 多模态模型上，256K | Keye-VL-2.0，arXiv 2606.10651 |

### 1.6 视觉-文本压缩与 OCR

| 子问题 | 机制 | 代表 |
|---|---|---|
| 把长文本渲染成图，用视觉 token 存上下文 | DeepEncoder = SAM-base 80M（窗口注意）→ 16× 卷积压缩 → CLIP-large 300M（全局注意）；解码器 DeepSeek3B-MoE-A570M | DeepSeek-OCR: Contexts Optical Compression，arXiv 2510.18234（2025-10） |
| 视觉 token 的阅读顺序 | 可学习因果 query 重新排序视觉信息；编码器换成 Qwen2-0.5B | DeepSeek-OCR 2: Visual Causal Flow，arXiv 2601.20552（2026-01） |
| 长上下文的渲染式扩展 | 把长文本渲染成图喂 VLM | Glyph，arXiv 2510.17800（智谱，2025-10）；LensVLM（Apple，选择性展开压缩图像，arXiv 2605.07019） |
| 小型文档解析 VLM | 0.9B 级文档解析；解耦的版面 + 识别 | PaddleOCR-VL，arXiv 2510.14528；MinerU2.5，arXiv 2509.22186；HunyuanOCR、GLM-OCR、Qianfan-OCR、PaddleOCR-VL-1.5/1.6（HF 仓库，2025-11 至 2026-05） |

### 1.7 Omni（听、看、说）

| 子问题 | 机制 | 代表 |
|---|---|---|
| Thinker–Talker | Thinker（MoE）出文本；Talker（MoE）读 Thinker 的多模态 hidden 出多码本语音；MTP 模块补剩余码本；因果 ConvNet 流式出波形 | Qwen3-Omni，arXiv 2509.17765（Thinker 48 层 128 专家激活 8；Talker 20 层 128 专家激活 6；`accept_hidden_layer: 24`；16 码本 × 2048；code predictor 5 层；Code2Wav 总上采样 8·5·4·3·2·2 = 1920，均见 config）；「theoretical end-to-end first-packet latency of 234 ms」（摘要） |
| 混合注意力的 omni | Thinker、Talker 都用 Hybrid-Attention MoE（含 Gated DeltaNet）；AuT 编码器 6.25 Hz；ARIA 约束语音/文本累计比例；首包 235 ms（Flash，音频）/ 435 ms（Plus） | Qwen3.5-Omni，arXiv 2604.15804 §2.2、§2.4、Table 2；**未见开源权重**（报告只说 API） |
| 超大 omni | 560B（激活约 27B）ScMoE；LongCat-ViT 637M + 流式音频编码器（80 ms/帧）+ LongCat-Audio-Codec 4 码本 16.67 Hz；1 秒 chunk 音视频交错 | LongCat-Flash-Omni，arXiv 2511.00279（2025-10，开源） |
| 连续语音生成 | 连续自回归 + DiT 头统一生成语音、音效、音乐 | Ming-Flash-Omni，arXiv 2510.24821（100B 总 / 6.1B 激活，Ling-Flash-2.0）；2.0 正式版 2026-02-11（HF README） |
| 全双工 | Omni-Flow：所有输入输出对齐到同一时间轴，边看边听边说，可主动发言 | MiniCPM-o 4.5，arXiv 2604.27393（9B，<12GB 端侧） |
| 编码器拼装型 omni | C-RADIOv4-H + Parakeet-TDT-0.6B-v2（约 12.5 token/s）+ Nemotron 3 Nano 30B-A3B（Mamba-Transformer 混合 MoE） | Nemotron 3 Nano Omni，arXiv 2604.24954 |
| 端侧小模型的音频 | USM 结构 305M Conformer，40 ms 一帧；12B 版直接把 40 ms 原始波形（16 kHz × 0.04 = 640 维）线性投影进 LLM | Gemma 4，arXiv 2607.02770 §2.2、§2.3 |
| 原生全模态大 MoE | 视觉 + 音频编码器经投影接主干，1M 上下文 | MiMo-V2.5（310.8B / 15B 激活，2026-04-23；config 有 `audio_config` 与 28 层窗口注意 ViT）；技术报告未查到 |

机制细节（首包延迟账、码本自回归方式、全双工）见 `omni.md`、`audio-speech.md`。

### 1.8 统一理解与生成

| 路线 | 机制 | 代表 |
|---|---|---|
| 纯离散自回归 | 图像/音频离散化进同一词表，一个 next-token 目标 | Emu3.5（34B 级，10T+ 交错 token；DiDA 把逐 token 解码改成双向并行预测，单图约 20× 加速，arXiv 2510.26583）；LongCat-Next（DiNA 框架 + dNaViT 任意分辨率离散化，RQ 8 级、每级 16384 码本，arXiv 2603.27538；config `quantizer_type: rq`）；ERNIE 5.0（万亿参数、next-group-of-tokens、模态无关路由、弹性训练，arXiv 2602.04705）；AR-Omni（2601.17761） |
| 单模型内统一自回归框架的大 MoE 生图 | 80B 总 / 13B 激活、64 专家 | HunyuanImage 3.0，arXiv 2509.23951（生成侧具体是离散还是扩散头：未细读，§9） |
| 自回归 + 扩散解码器 | LLM 出语义级 token，扩散模型还原像素 | GLM-Image（9B AR 先出约 256 token 再扩到 1K–4K token + 7B 单流 DiT 解码器，HF README 2026-01）；Manzano（一个共享编码器、两个适配器：理解用连续、生成用离散，arXiv 2509.16197） |
| MLLM + 扩散头 / MoT | 理解用 MLLM，生成用 MMDiT 头或 Mixture-of-Transformers | BAGEL（arXiv 2505.14683，2025-05）；InternVL-U 4B（MLLM + MMDiT 头，arXiv 2603.09877）；Ming 系列 |
| 生成侧的潜空间 | 用 DINO/SigLIP 等表征编码器 + 训练解码器替代 VAE | RAE，arXiv 2510.11690 |
| 纯生成模型 | MMDiT / 单流 DiT | Qwen-Image（20B MMDiT，arXiv 2508.02324）→ Qwen-Image-2.1（7B 生成部分、32 层单流 DiT，2026-09，HF README）；Seedream 4.0（2509.20427）；Seedance 2.0（视频，2604.14148） |

### 1.9 训练与推理系统

| 问题 | 做法 | 代表 |
|---|---|---|
| ViT 与 LLM 的负载异构 | 编码器复制到所有卡、单独平衡；每步拆成「编码器前向 → LLM 前后向 → 编码器重算 + 反向」三段 | DistTrain（SIGCOMM 2025）；Kimi K2.5 DEP（Decoupled Encoder Process，§4.5.1，「90% relative to text-only training」）；DeepSeek-V4.1 §3.1.1 同思路 |
| 模态解耦并行 | 编码器用 HSDP + 全重算；LLM 用 PP + ZeRO-1 + CP + EP | LongCat-Flash-Omni MDP，「sustains more than 90% of the throughput achieved during pure text training」 |
| 推理时编码器与 LLM 分离部署 | ViT 与 LLM 放不同 GPU | InternVL3.5 DvD（Decoupled Vision-Language Deployment），「4.05× inference speedup」（摘要，含 ViR 等合计）；站内 V4.1 第 8 篇的 EPD |
| 视频长序列 | 异构 ViT-LM 并行 + DSA 内核 | Keye-VL-2.0 §infra |
| 编码器塞进流水线气泡、大图上下文并行 | — | 站内 K3 第 7、8 篇已写 |

### 1.10 多模态 agent 与 RL

| 做法 | 代表 |
|---|---|
| 视觉作为 agent 的一等输入：工具调用可直接传图 | GLM-4.6V「native multimodal function calling」（2025-12，GLM-V README）；GLM-5V-Turbo（30+ 任务类的联合 RL，arXiv 2604.26752） |
| MTP 里的视觉 token 处理 | GLM-5V-Turbo 的 MMTP：「preserves visual positional information, but replaces all visual tokens with a shared learnable <\|image\|> special token」 |
| 课程采样 RL | GLM-4.1V-Thinking 的 RLCS（2507.01006 §5.3） |
| 离线 + 在线两段 RL | InternVL3.5 Cascade RL |
| 测试时并行推理 | Step3-VL-10B 的 PaCoRe（arXiv 2601.09668） |
| 多教师在线蒸馏 | Keye-VL-2.0 的 MOPD |
| 多模态 agent 评测成了发布标配 | DeepSeek-V4-Flash-Vision-Exp（ApexBench、Agents' Last Exam、Chartography、ZeroBench）；Qwen3.8-Flash-Next（ClawEval-MM、OSWorld 2.0、Vision2Web）；均见 HF README |

### 1.11 闭源前沿模型：公开的只有接口层事实

| 模型 | 日期 | 公开的多模态信息 | 出处 |
|---|---|---|---|
| GPT-5 | 2025-08-07 | system card 称原生多模态；没有架构细节 | 维基 GPT-5 条目（二手） |
| GPT-5.2 及以后（5.4、5.5、`gpt-6-astra`） | 未核实各自日期 | 图像按 32×32 patch 计数，乘 1.2 计费；high 档上限 2500 patch / 长边 2048，original 档 10000 patch / 长边 6000；GPT-5.1 及更早按 512 tile（GPT-5.1：base 70 + 每 tile 140） | OpenAI 官方文档 developers.openai.com/api/docs/guides/images-vision |
| Gemini 2.5 | 2025-07（报告） | 最后一份有较多多模态细节的 Gemini 报告 | arXiv 2507.06261 |
| Gemini 3 / 3.1 / 3.5–3.8 / Gemini 4 Argon 预览 | 3 Flash 2025-12-17；3.1 Pro 2026-02-19；3.5 Flash 2026-05-19；4 Argon 预览 2026-09-30 | `media_resolution` 档位：图像 280 / 560 / 1120 / 2240（ultra_high）token；视频每帧 70（low/medium）或 280（high）；音频 25 token/s；可按单个媒体项设置 | 日期：维基（二手）；token 规则：ai.google.dev/gemini-api/docs/media-resolution |
| Nano Banana 系列 | 2025-08-26（2.5 Flash Image）、2025-11-20（Pro = Gemini 3 Pro Image）、2026-02-26（Nano Banana 2） | 只有能力描述 | 维基（二手） |
| Claude Opus 4.5 → 4.6 → 4.7 → 4.8 → 5 → 5.5 | 2025-11-24、2026-02-05、04-16、05-28、07-24、09-22 | 图像按 28×28 patch 计 token；Claude 4.7 起「high-resolution tier」长边 2576 px、上限 4784 token，其余模型长边 1568 px、上限 1568 token；只理解不生成 | 日期：维基（二手）；规则：platform.claude.com/docs/en/build-with-claude/vision |
| Seed2.0 | 2026-02-14 发布；model card arXiv 2607.00248 | 摘要未披露视觉架构 | arXiv 2607.00248 |
| Meta Muse Spark | 2026-04 | 替代 Llama 用于 Meta 产品；架构与是否开源未查到 | 维基 Llama 条目，引 The Guardian 2026-04-09 |

结论：闭源模型只能写「接口账本」（见 §2 D1），不能写架构。

## 2. 值得在文章里推导的东西

### D1. 一张图变多少 token：通式与 1080p 截图的账

**问题**：同一张 1920×1080 截图，喂给不同模型，LLM 要多处理多少 token？

**推导骨架**：

1. ViT 把图切成 $p\times p$ 的 patch，patch 数 $N_p=\lceil H/p\rceil\lceil W/p\rceil$（各家会先把 $H,W$ 取整到 $p\cdot s$ 的倍数）。
2. 连接器把 $s\times s$ 个相邻 patch 合成一个 LLM token，于是
   $$N_{\text{tok}}=\Big\lceil \tfrac{H}{p s}\Big\rceil\Big\lceil \tfrac{W}{p s}\Big\rceil + N_{\text{special}}.$$
   定义「每 token 边长」$\ell=p\cdot s$，它是比较各家账本的唯一参数。
3. 有上限时（token 预算 $B$），等比缩放因子 $r=\min\!\big(1,\sqrt{B\ell^2/(HW)}\big)$。
4. 视频再乘 $\lceil T/\tau\rceil$，$\tau$ 是时间合并帧数（2 或 4）。

**各家的 $\ell$**（config 推算，我算的）：

| 模型 | $p$ | $s$ | $\ell$ | 出处 |
|---|---|---|---|---|
| Qwen3-VL / 3.5 / 3.6 / 3.8、Nemotron 3 Nano Omni、MiMo-V2.5 | 16 | 2 | 32 px | config `patch_size 16`, `spatial_merge_size 2`；Nemotron「pixel shuffle with 4× downsampling」 |
| Kimi K2.5 / K2.6 / K3、GLM-4.6V / 5.3-Flash、Keye-VL-2.0、MiniMax-M3、InternVL3.5 | 14 | 2 | 28 px | config |
| DeepSeek-V4.1-Flash | 14 | 3 | 42 px | config `downsample_ratio 3`，`max_image_tokens 1024` → 1344²（论文 §2.1.1） |
| Gemma 4（非 12B） | 16 | 3（池化） | 48 px | config `pooling_kernel_size 3`；12B `model_patch_size 48` |
| Step3 / Step-3.7-Flash | 14 | 4 | 56 px | config：728 px → `image_token_len 169` = 13²，728/13 = 56 |
| InternVL3.5-Flash（ViR 低档） | 14 | 4 | 56 px | 448 tile → 64 token |
| DeepSeek-OCR | 16 | 4（16× 卷积压缩） | 64 px | Tiny 512² → 64、Small 640² → 100、Base 1024² → 256、Large 1280² → 400（论文 Table 1） |
| Claude API | 28 | — | 28 px | 官方文档 |
| OpenAI GPT-5.2+ | 32 | — | 32 px × 1.2 | 官方文档 |

**1080p 截图**（我算的，除注明外）：

| 模型 | token | 说明 |
|---|---|---|
| Claude 4.7+（高分辨率档） | 2691 | 69×39，官方文档表格给出 |
| Claude 其他模型 | 1560 | 缩到 1456×819，官方表格 |
| GPT-5.4/5.5 high | 2448 | 60×34 = 2040 patch < 2500，×1.2 |
| Qwen3-VL / 3.5 | 2040 | 60×34（未触发处理器的像素上限，上限值未核实） |
| Kimi / GLM（28 px） | ≈2600–2700 | 取整规则各家不同，只给量级 |
| DeepSeek-V4.1 | ≈1008 | 46×26 = 1196 > 1024，按预算缩到约 1792×1008 → 42×24 |
| Gemini 3 high | 1120 | 固定档位，与分辨率无关 |
| Gemma 4 31B 默认 | 280 | 默认 `vision_soft_tokens_per_image 280`，最高 1120 |

**读出的结论**：同一张图在主流模型里差 2–10 倍 token。$\ell$ 越大，LLM 越省，但 ViT 每 token 要处理的 patch（$s^2$）越多，账转到 D2。

### D2. ViT 与 LLM 的算力比：为什么小激活 MoE 更需要把编码器拆出去

**问题**：每处理一个图像 token，ViT 和 LLM 各花多少 FLOPs？

**推导骨架**（只算线性层，忽略注意力的 $N^2$ 项）：

- ViT 前向：$2P_v N_p$；LLM 前向：$2P_a N_{\text{tok}}=2P_a N_p/s^2$。
- 比值 $R=\dfrac{P_v s^2}{P_a}$。

代入（$P_v$ 取 config 估算，均为我算的）：

| 模型 | $P_v$ | $s^2$ | $P_a$ | $R$ |
|---|---|---|---|---|
| Qwen3-VL-235B-A22B | ≈0.4B | 4 | 22B | 0.07 |
| Qwen3-VL-30B-A3B / Qwen3.6-35B-A3B | ≈0.4B | 4 | 3B | 0.5 |
| Kimi K3 | ≈0.4B | 4 | 104B | 0.015 |
| DeepSeek-V4.1-Flash（prefill） | ≈0.41B（32 层 × (4·1024² + 3·1024·2816)） | 9 | 8B | 0.46 |
| Step3 | ≈4.3B（63 层 × (4·1792² + 2·1792·15360)） | 16 | 38B | 1.8 |
| Step-3.7-Flash | ≈1.8B（报道值，config 47 层 width 1536 可复算） | 16 | ≈11B | 2.6 |

**结论**：大 $s$、小 $P_a$ 时 ViT 的算力和 LLM 同量级甚至更多。这解释了为什么 2025–2026 年的训练系统都在做编码器解耦（K2.5 DEP、LongCat MDP、V4.1、DistTrain），推理侧做 EPD / DvD。注意力项、视频的时间合并、ViT 的窗口注意都会改写这个比值，文章里要列出来。

### D3. Interleaved-MRoPE：频率对怎么分给 t、h、w

**问题**：Qwen2-VL 的 M-RoPE 把连续的频率段分给三轴，Qwen3-VL 为什么改成交错？

**推导骨架**：

1. RoPE 第 $i$ 对维度的角频率 $\theta_i=b^{-2i/d_r}$，$i=0..d_r/2-1$，$i$ 越小转得越快。
2. 分块分配：t 占 $i\in[0,a)$，h 占 $[a,a+b)$，w 占 $[a+b, d_r/2)$。t 只拿到高频、w 只拿到低频，各轴的分辨力不对称。报告原话：「imbalanced frequency spectrum」（§2.1）。
3. 交错分配：代码 `recomposition_frequencies` 先整份取 t 的频率，再把 `slice(1, 3·h_sec, 3)` 换成 h、`slice(2, 3·w_sec, 3)` 换成 w（`modeling_qwen3_vl.py`）。Qwen3-VL-235B 的 head_dim 128 → 64 对，`[24,20,20]`：h 取 1,4,…,58，w 取 2,5,…,59，t 取 0,3,…,57 外加 60–63，合计 20+4 = 24 对。每轴都覆盖高中低频。
4. Qwen3.5 只对 1/4 的维度做旋转（`partial_rotary_factor 0.25`，head_dim 256 → 64 维 → 32 对），`[11,11,10]` 恰好 32；而且只有每 4 层一层的 Gated Attention 有 RoPE，Gated DeltaNet 层没有。

**可配图**：横轴频率序号、三种颜色标轴归属，分块 vs 交错对照。

### D4. 音频 / 语音进上下文的速率账

**问题**：一小时音频占多少上下文？报告里「10 小时音频」「400 秒 720p 视频」放得下吗？

**推导骨架**：$N=f\cdot t$，$f$ 为 token 率。

| 来源 | $f$ | 1 小时 | 出处 |
|---|---|---|---|
| Qwen3.5-Omni AuT | 6.25 Hz（每帧约 160 ms） | 22,500 | 2604.15804 §2.2 |
| Nemotron 3 Nano Omni（Parakeet） | ≈12.5 token/s | 45,000 | 2604.24954 |
| Qwen3-Omni 输出 codec | 12.5 Hz × 16 码本 | 45,000 帧 | config，见 `omni.md` |
| LongCat-Audio-Codec | 16.67 Hz × 4 码本 | 60,000 帧 | 2511.00279 §2.2 |
| Gemma 4 12B 输入 | 25 token/s（40 ms 一块） | 90,000 | 2607.02770 §2.3 |
| Gemini 3 输入 | 25 token/s | 90,000 | media-resolution 文档；另一页音频文档写 32 token/s（未说明适用模型），两处不一致 |

**一致性检查**（我算的）：Qwen3.5-Omni 宣称 256K 上下文里放「more than 10 hours of audio」：$10\times3600\times6.25=225{,}000<262{,}144$，自洽。「400 seconds of 720P video (at 1 FPS)」：720p 按 32 px → 40×23 = 920 token/帧，两帧合一个 temporal patch → 每秒约 460 token，400 秒约 18.4 万，加音频 2,500，也在 256K 内。实际每帧 token 取决于处理器的缩放，待读代码确认。

### D5. Thinker–Talker 首包延迟

推导与对账见 `omni.md` D1。本篇只记数字：Qwen3-Omni 理论首包 234 ms（2509.17765 摘要）；Qwen3.5-Omni Flash 音频 235 ms、视频 426 ms，Plus 音频 435 ms、视频 651 ms；Talker 每包时间 14.2–27.1 ms，随并发变（2604.15804 Table 2）。

### D6. 光学压缩比与精度

**问题**：DeepSeek-OCR 说「10× 压缩 97% 精度」，压缩比怎么定义、怎么来的？

**骨架**：

1. 压缩比 $\rho=N_{\text{text}}/N_{\text{vision}}$，$N_{\text{text}}$ 是该页 ground-truth 文本的 token 数。
2. 视觉 token 由 D1 的通式给出，$\ell=64$：1024² → 256。
3. Fox 基准、600–1300 文本 token 的英文页：64 视觉 token 时 $\rho=10.5$–$19.7$，精度约 83–96%；100 视觉 token 时 $\rho=6.7$–$12.6$，精度约 87–98%（Table 2）；$\rho<10$ 约 97%，$\rho\approx20$ 约 60%（摘要）。
4. 要强调这只是「解码回原文」的精度，不等于长上下文推理能力（§5）。
5. OCR 2：全局 1024² 出 256 token，最多 6 个 768² 局部块各 144 token，合计 256–1120（2601.20552）；OmniDocBench v1.5 从 87.36 到 91.09，阅读顺序编辑距离 0.085 → 0.057（Table 1）。

### D7. 视频压缩率的分母

**问题**：「96× 压缩」相对谁算？

MiniCPM-V 4.5：6 帧 × (448/14)² = 6 × 1024 = 6144 个 ViT patch → 64 token，6144/64 = 96（我算的，与 README 的 96× 一致）。如果分母取「2×2 合并后的 token」（6 × 256 = 1536，README 也写了这个数），压缩比是 24×。写文章时要把分母说清楚。同理：K2.5 的「4× temporal compression」只算时间维；Nemotron 的「−70%」是 Conv3D + EVS 合计、相对基线、在 512 帧上。

### D8. 多模态 loss 的归一方式

**问题**：一个 batch 里纯文本样本几百 token、视频样本几万 token，loss 怎么加？

**骨架**：设样本 $j$ 有 $n_j$ 个算 loss 的 token，逐 token 损失 $\ell_{j,k}$。

- 按 token 平均：权重 $1/\sum_j n_j$，长样本主导。
- 按样本平均：每个样本先除 $n_j$，短样本里每个 token 权重大。
- 平方根归一：每个 token 权重 $\propto 1/\sqrt{n_j}$，样本 $j$ 的总权重 $\propto\sqrt{n_j}$，介于两者之间。Qwen3-VL 用这个（Introduction）；InternVL 系列 README 里也有同类讨论（「N denotes the number of tokens in the training sample」）。

### D9. ViR 的路由比例

InternVL3.5-Flash 每个 tile 256 或 64 token，宣称视觉 token 减半：$256(1-f)+64f=128\Rightarrow f=2/3$，即约三分之二的 tile 被路由到低档（我算的；README 只给 50% 这个结果）。

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 256K 原生上下文；预训练四段 S0 67B token / 8K、S1 ≈1T / 8K、S2 ≈1T / 32K、S3 100B / 262K | Qwen3-VL | 2511.21631 预训练阶段表（节号未核对） |
| DeepStack 注入层：ViT 第 8、16、24 层特征加到 LLM 前三层 | Qwen3-VL config `deepstack_visual_indexes [8,16,24]`；Qwen3-Omni 同 | config；代码 `_deepstack_process` |
| DeepStack 被删除 | Qwen3.5/3.6/3.8 config `deepstack_visual_indexes []`，`modeling_qwen3_5.py` 无 deepstack 代码 | config + transformers 源码（我查的） |
| Qwen 视觉编码器自 Qwen3-VL 起不变 | 27 层、hidden 1152、patch 16、merge 2、temporal 2、`num_position_embeddings 2304` | Qwen3-VL / 3.5 / 3.6 / 3.8 / Ling-3.0-flash-VL config |
| 15T 图文混合 token 续训 | Kimi K2.5，基于 K2-Base（1.04T 总 / 32B 激活） | 2602.02276 摘要、§4.1 |
| 编码器解耦后吞吐约为纯文本的 90% | K2.5 DEP；LongCat-Flash-Omni MDP「more than 90%」；Qwen3.5「Near-100%」 | 2602.02276 §4.5.1；2511.00279；Qwen3.5 README |
| DeepSeek-ViT 32 层、hidden 1024、patch 14、3×3 unshuffle、最多 1024 token | V4.1-Flash；V4-Flash-Vision-Exp 为 384 token | V4.1 config；`DeepSeek-V4-Flash-Vision-Exp` config `vision_max_n_token 384` |
| DeepSeek-ViT 训练：47B 图文对 SigLIP 对比（224²）→ 接 4B MoE 做 236B token NTP（544²–1344²） | V4.1 | 2609.19969 §4.2 |
| Gemma 4 编码器：E2B/E4B 150M（16 层 768）；26B/31B 550M（27 层 1152）；音频 305M（原 680M，降 55%） | Gemma 4 | 2607.02770 §2.1、§2.2、Table 10 |
| Gemma 4 12B 无编码器：48×48 patch，一次矩阵乘 35M 参数；音频 40 ms 块 = 640 维 | Gemma 4 12B Unified（2026-06-03 发布，维基） | 2607.02770 §2.3；config `model_patch_size 48`、`audio_samples_per_token 640` |
| Gemma 4 token 档位 70 / 140 / 280 / 560 / 1120，默认 280 | Gemma 4；与 Gemini 3 的 280/560/1120 档位重合 | 2607.02770 §2.1；config |
| Qwen3-Omni：首包 234 ms；文本 119 语言、语音理解 19 种、语音生成 10 种；音频最长 40 分钟 | Qwen3-Omni-30B-A3B | 2509.17765 摘要 |
| AuT 训练数据：Qwen3-Omni 2000 万小时；Qwen3.5-Omni 4000 万小时音频-文本对 | — | 2509.17765；2604.15804 §2.2 |
| LongCat-Flash-Omni：560B 总、激活 18.6B–31.3B（平均 27B）；ViT 637M；codec 4 码本 16.67 Hz；128K | — | 2511.00279 §2 |
| Ming-Flash-Omni：100B 总 / 6.1B 激活 | — | 2510.24821 摘要 |
| MiniCPM-o 4.5：9B，端侧 <12GB 全双工 | — | 2604.27393 |
| Nemotron 3 Nano Omni：每图 1024–13312 个 16×16 patch（约 512²–1840²），pixel shuffle 4× 后进 LLM；256K | — | 2604.24954 |
| DeepSeek-OCR：ρ<10 时 97%，ρ≈20 时约 60%；单张 A100-40G 每天 20 万+ 页 | — | 2510.18234 摘要 |
| MiniCPM-V 4.5：6 帧 448² → 64 token（96×），最高 10 FPS | 8B | HF README；2509.18154 |
| InternVL3.5：+16.0% 推理、4.05× 推理加速（相对 InternVL3）；每 tile 1024 patch → 256 token，Flash 低档 64 | — | 2508.18265 摘要；HF README |
| Step3：321B 总（LLM 316B）/ 38B 激活；ViT 63 层 hidden 1792 | — | HF README、config |
| Step-3.7-Flash：196B LLM（Step-3.5-Flash 派生，45 层、288 专家激活 8）+ 1.8B PE ViT（47 层），约 11B 激活，2026-05-28 | — | config；发布信息来自 MarkTechPost 等二手报道（未核实） |
| Seed1.5-VL：532M 编码器 + 20B 激活 MoE | 2025-05 | 2505.07062 摘要 |
| Intern-S1：241B 总 / 28B 激活，5T 续训（其中 2.5T 科学）；Intern-S1-Pro 万亿参数 | — | 2508.15763；2603.25040 |
| Mistral Large 3：675B 总 / 41B 激活，2.5B 视觉编码器；Ministral 3 用 Mistral Small 3.1 的 410M ViT 冻结 | 2025-12 | HF README；2601.08584 |
| HunyuanImage 3.0：80B 总 / 13B 激活、64 专家 | 2025-09 | 2509.23951；HF README |
| Emu3.5：10T+ 交错 token，DiDA 约 20× | 2025-10 | 2510.26583 |
| GLM-5.3-Flash：320B 总 / 18B 激活（二手报道）；config 45 层（34 层 KDA + 11 层 MLA，MLA `qk_rope_head_dim 0`），ViT 24 层 hidden 1024 patch 14 | 2026-08-26 | config；参数量来自二手报道（未核实） |
| MiniMax-M3：428B 总 / 约 23B 激活，1M 上下文，MSA 稀疏注意力；ViT 32 层 hidden 1280，3D RoPE | 2026-06 | config；MSA 论文 2606.13392；参数量来自二手报道 |
| Claude 高分辨率档 2576 px / 4784 token；OpenAI 32 px × 1.2；Gemini 3 档位 | 2026 | 各家官方文档 |

## 4. 代表模型做法对照表

### 4.1 理解为主的 VLM / 原生多模态 LLM

| 模型 | 日期 | 权重 | 报告 | 代码 / config | 编码器 | 连接器（$\ell$） | LLM | LLM 侧位置 | 独特贡献 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL | 2025-09-22（HF）；报告 2025-11-26 | 开 | 2511.21631 | transformers `qwen3_vl` | SigLIP2-So400m（小模型用 SigLIP2-L） | 2×2 MLP（32 px） | Qwen3 dense 2B–32B、MoE 30B-A3B / 235B-A22B | Interleaved-MRoPE + 文本时间戳 | Interleaved-MRoPE；DeepStack；文本时间戳；sqrt loss 归一 |
| Qwen3.5 → 3.6 → 3.8 | 2026-02-16 / 04-15 / 08-05 | 开（3.8-2.4T 只出文本版） | 无（只有 model card） | transformers `qwen3_5` | 同 Qwen3-VL | 同（32 px） | Gated DeltaNet : Gated Attention = 3 : 1 的混合 MoE（397B-A17B 等） | Interleaved-MRoPE，只在 1/4 层、1/4 维 | early fusion；删掉 DeepStack；Qwen3.8-Flash-Next 加 n-gram embedding（51B）和 4 路 hyper-connection（`hc_count 4`），称为 Qwen4 架构预览 |
| Kimi K2.5 / K2.6 | 2026-01（arXiv 2026-02-02）/ 2026-04-20 | 开 | 2602.02276 | 仓库 `modeling_kimi_k25.py`；transformers `kimi_k25` | MoonViT（SigLIP-So400m 初始化），NaViT packing | 2×2 + 4 帧时间池化（28 px） | K2（1T / 32B，MLA） | 1D | 早融合低比例配比实验；zero-vision SFT；联合文本-视觉 RL；DEP |
| Kimi K3 | 2026-06（HF）；报告 2026-07-27 | 开 | 2607.24653 | config | MoonViT-V2（从零 NTP） | 2×2 + 时间池化（28 px） | KDA + Gated MLA 混合 2.8T | MLA 不加旋转 | **站内已有连载** |
| DeepSeek-V4.1-Flash | 2026-09-10 | 开 | 2609.19969 | 仓库 inference 代码 | DeepSeek-ViT（自研，linear patch embed 以适配 Muon） | 3×3 unshuffle + MLP（42 px） | 552B CED | 1D YaRN | 分模态 bias；**站内 V4.1 连载第 7 篇已规划** |
| GLM-4.1V / 4.5V / 4.6V | 2025-07-01 / 08-11 / 12 | 开 | 2507.01006 | transformers `glm4v_moe` | AIMv2-Huge 初始化（4.6V config 24 层 hidden 1536） | 2×2（28 px） | GLM-4-9B / GLM-4.5-Air 106B | 3D-RoPE（M-RoPE 族 `[8,12,12]`）+ 帧后时间 token | 2D-RoPE + 双三次插值绝对位置（式 2）；3D 卷积；RLCS；4.6V 原生多模态工具调用 |
| GLM-5V-Turbo | 2026-04-01 | 闭（API） | 2604.26752 | — | CogViT（MIM 蒸馏 SigLIP2+DINOv3 → NaFlex 对比） | 未核实 | GLM-5-Turbo | 未核实 | MMTP；30+ 任务类联合 RL |
| GLM-5.3-Flash | 2026-08-26 | 开（MIT） | 未查到 | transformers `glm5_next` | 24 层 hidden 1024 patch 14（是否 CogViT 未核实） | 2×2（28 px） | KDA + MLA 混合 MoE（288 专家） | MLA 无 RoPE | GLM-5 系列第一个原生多模态 |
| InternVL3.5 | 2025-08-25 | 开 | 2508.18265 | 仓库 + HF | InternViT-300M / 6B | 448 tile，pixel shuffle → 256（Flash 64） | Qwen3 / GPT-OSS 等 1B–241B | 1D（未细查） | ViR + ViCO；DvD；Cascade RL |
| MiniCPM-V 4.5 / 4.6 | 2025-08 / 2026-04 | 开 | 2509.18154 | HF | SigLIP2-400M | 3D-Resampler（64 token/图或 6 帧）；4.6 为 4×/16× 两档 | Qwen3-8B / Qwen3.5-0.8B | — | 96× 视频压缩；端侧 |
| LLaVA-OneVision-1.5 | 2025-09 | 开（含数据） | 2509.23661 | Megatron 训练框架全开 | RICE-ViT | — | Qwen3-8B | — | 全开源训练框架，A100 上约 1.6 万美元端到端 |
| Keye-VL 1.5 / 671B-A37B / 2.0 | 2025-08 / 2025-11 / 2026-05 | 开 | 2509.01563；2606.10651 | HF 仓库代码 | SigLIP 形 27 层，learnable pos + RoPE | 2×2（28 px） | Qwen3-8B / DeepSeek-V3-Terminus（二手报道）/ 30B-A3B | M-RoPE `[16,24,24]` | Slow-Fast 视频；2.0 把 DSA 搬进 GQA 多模态模型 |
| Step3 / Step3-VL-10B / Step-3.7-Flash | 2025-07-25 / 2026-01-14 / 2026-05-28 | 开 | 2507.19427；2601.09668 | 仓库 `modeling_step3p7.py` | Step3 自研 63 层；3-VL-10B 与 3.7 用 PE（语言对齐版） | 728 全局 + 504 裁剪块，56 px | Step3 MFA 316B；Qwen3-8B；Step-3.5-Flash | 1D | AFD（attention-FFN 分离，属系统）；PaCoRe |
| MiniMax-M3 | 2026-06 | 开 | MSA 2606.13392（不是整模型报告） | transformers `minimax_m3_vl` | 32 层 hidden 1280，3D RoPE | anyres 336 网格 + 2×2（28 px） | 60 层 MoE，MSA | 1D | 1M 上下文长视频 |
| Gemma 4 | 2026-04-02；12B 2026-06-03 | 开（Apache 2.0） | 2607.02770 | transformers `gemma4` | 150M / 550M ViT；12B 无编码器 | 3×3 池化（48 px），按档位预算 | dense / 26B-A4B MoE | 1D（全局层 proportional RoPE） | 编码器-无编码器同代对照；音频 Conformer 305M |
| Molmo2 | 2025-12（HF）；报告 2026-01-15 | 开（含数据） | 2601.10611 | allenai/molmo2 | 未细查 | — | 8B 等 | — | 视频指点与跟踪；视觉 token 双向注意；全开数据（不蒸馏闭源） |
| Mistral Large 3 / Ministral 3 / Medium 3.5 | 2025-12 / 2025-12 / 2026-03 | 开 | Ministral 3：2601.08584 | HF | 2.5B（Large 3）；410M Pixtral ViT（Ministral）；Medium 3.5 自研从零 | — | 675B MoE / dense 3–14B / dense 128B | — | 视觉编码器尺寸差 6 倍的同族对照 |
| Phi-4-reasoning-vision-15B | 2026-01 | 开 | aka.ms 链接 | HF | SigLIP-2 | mid-fusion | Phi-4-Reasoning | — | 小模型推理 + GUI grounding |

### 4.2 Omni 与统一生成

| 模型 | 日期 | 权重 | 报告 | 输入编码 | 输出端 | 独特贡献 |
|---|---|---|---|---|---|---|
| Qwen3-Omni | 2025-09-22 | 开（Apache 2.0） | 2509.17765 | Qwen3-VL ViT（带 DeepStack）+ AuT（32 层，从零在 2000 万小时上训） | Talker MoE → 16 码本 → MTP（5 层）→ Code2Wav | 不掉单模态性能；234 ms |
| Qwen3.5-Omni | 2026-04-17 | 未见开源 | 2604.15804 | Qwen3.5 ViT + AuT（6.25 Hz） | Hybrid-Attention MoE Talker + RVQ + MTP | ARIA；文本时间戳替代 TMRoPE；10 小时音频 |
| LongCat-Flash-Omni | 2025-10-31 | 开 | 2511.00279 | LongCat-ViT 637M + 流式音频编码器 | LongCat-Audio-Codec 4 码本 16.67 Hz | 560B 级 omni；1 秒 chunk 交错；MDP |
| Ming-Flash-Omni / 2.0 | 2025-10-28 / 2026-02-11 | 开 | 2510.24821 | — | 连续自回归 + DiT 头（语音、音效、音乐）；也能生图与分割 | 理解 + 语音 + 图像生成一体 |
| MiniCPM-o 4.5 | 2026-02（HF）；报告 2026-04-30 | 开 | 2604.27393 | — | 语音 | Omni-Flow 全双工、主动发言 |
| Nemotron 3 Nano Omni | 2026-04-27 | 开（BF16/FP8/FP4 + 部分数据与代码） | 2604.24954 | C-RADIOv4-H + Parakeet | 文本 | EVS、Conv3D；全开放，适合动手篇 |
| MiMo-V2.5 / Pro | 2026-04-23 | 开 | 未查到 | 28 层窗口注意 ViT（`fullatt_block_indexes [0,9,18,27]`，ViT 内用 GQA 与 sink）+ 音频编码器 | 文本 | 把 V2-Omni 与 V2-Pro 合成一个原生全模态模型（二手报道） |
| Gemma 4 E2B/E4B/12B | 2026-04 / 06 | 开 | 2607.02770 | 编码器 / 无编码器两种 | 文本 | 端侧音频 |
| Emu3.5 | 2025-10-30 | 开 | 2510.26583 | 离散视觉 token | 交错图文 | next-state 预测；DiDA |
| HunyuanImage 3.0 | 2025-09-28 | 开（生成模块） | 2509.23951 | — | 图像 | 最大开源生图 MoE |
| LongCat-Next | 2026-03-29 | 开（含 tokenizer） | 2603.27538 | dNaViT 离散（RQ 8 级） | 文本、图像、语音 | 离散视觉在理解任务上追平连续 |
| ERNIE 5.0 | 2026-02-04 | 未核实 | 2602.04705 | 全模态从零 | 文本、图、视频、音频 | 万亿统一 AR、弹性训练 |
| InternVL-U | 2026-03-10 | 开 | 2603.09877 | InternVL | MMDiT 头 | 4B 统一模型 |
| GLM-Image | 2026-01-08 | 开 | 未查到 | X-Omni 的 VQ tokenizer 与 ViT | 9B AR + 7B DiT 解码器 | AR 管语义、扩散管细节 |
| BAGEL（基线） | 2025-05-20 | 开 | 2505.14683 | — | MoT | 统一预训练的涌现 |

## 5. 常见误解与澄清

1. **「原生多模态 = 没有视觉编码器」。** 不对。Qwen3.5 的「early fusion」仍有 27 层 ViT（config），「原生」指视觉 token 从主预训练早期就和文本一起训。真正无编码器的是 Gemma 4 12B Unified（2607.02770 §2.3）。Roadmap 论文（2605.25343）把 mid-fusion 和 early-fusion 都算「native」。
2. **「多模态模型都用 SigLIP」。** 2026 年自研编码器明显变多：DeepSeek-ViT、MoonViT-V2、CogViT、LongCat-ViT、Mage-ViT、Mistral Medium 3.5。理由各不相同：DeepSeek 要换 linear patch embedding 适配 Muon（V4.1 §2.1.1）；CogViT 要同时拿 SigLIP2 的语义和 DINOv3 的纹理（2604.26752）。
3. **「DeepStack 是 Qwen 的标配」。** Qwen3-VL 和 Qwen3-Omni 有；Qwen3.5 起 config 为空、代码里删了。没有报告解释原因（§9）。
4. **「LLM 里必须有 2D/3D RoPE 才能理解空间」。** K3、GLM-5.3-Flash 的 MLA 不带旋转；DeepSeek、Step、MiniMax、Gemma 4 只有 1D。空间信息由 ViT 内的 2D-RoPE + 绝对位置嵌入编码进 token 内容。M-RoPE 是一种选择，不是必需。
5. **「视频时间靠 position id 对齐」。** Qwen2.5-VL / Qwen2.5-Omni 的 TMRoPE 是这样做的，但 Qwen3-VL、GLM-4.5V、LongCat-Flash-Omni、Qwen3.5-Omni 都改成了文本时间戳。
6. **「一张图的 token 数各家差不多」。** 同一张 1080p 图在 Gemma 4 默认 280、Gemini 3 high 1120、DeepSeek-V4.1 约 1008、Qwen 2040、Claude 4.7+ 2691（D1）。
7. **「token 越少越省」。** 只对 LLM 侧成立。大合并比把算力转到 ViT：Step3 的 ViT 线性层算力约为 LLM 的 1.8 倍（D2，我算的）。
8. **「DeepSeek-OCR 证明了视觉 token 能无损压缩 10 倍文本」。** 它证明的是「把渲染的文本解码回原文」在 ρ<10 时 97% 精度；ρ≈20 时只有约 60%。能否在压缩表示上做长上下文推理是另一个问题，Glyph、LensVLM 在继续试。
9. **「omni = VLM + TTS」。** Thinker–Talker 是端到端训练的：Qwen3-Omni 的 Talker 读 Thinker 第 24 层的多模态 hidden（config `accept_hidden_layer 24`），不是读文本再合成。
10. **「统一理解生成 = 纯自回归」。** 多数是混合：GLM-Image、Manzano 是 AR + 扩散解码器；BAGEL、InternVL-U 是 MLLM + 扩散头；即便 Emu3.5 是离散 AR，推理时也用 DiDA 改成并行预测。
11. **「多模态训练必然比纯文本慢很多」。** 编码器解耦后 K2.5、LongCat 报约 90%，Qwen3.5 报「near-100%」。
12. **「闭源模型的多模态能力没法量化比较」。** 架构不公开，但计费规则公开：可以精确算出每家看一张图花多少 token（D1）。

## 6. 候选文章（模型拆解连载）

筛选标准：开源权重 + 技术报告 + 可读代码/config 三者齐全；多模态部分有独特改动；站内没写过。

### MC1　Qwen3-VL 到 Qwen3.5：同一个 ViT，LLM 侧换了三次接法（优先级 1）

- 要点：
  1. 总览：五格对照（编码器、合并、位置、时间、LLM），Qwen2.5-VL → Qwen3-VL → Qwen3.5 → Qwen3.8 每一格改了什么，用 config 做证据。
  2. ViT：SigLIP2-So400m、patch 16、2D-RoPE + 48×48 绝对位置插值（`fast_pos_embed_interpolate`），为什么两种位置一起用。
  3. Interleaved-MRoPE：分块与交错的频率分配（D3）；Qwen3.5 的 1/4 维、1/4 层。
  4. DeepStack：三个 ViT 层的特征加到 LLM 前三层（`_deepstack_process`）；Qwen3.5 把它删了，这是只在 config 和代码里能看到的事实。
  5. 视频：temporal patch 2 + 文本时间戳；token 账（D1、D4）。
  6. 训练：四段预训练到 256K；sqrt loss 归一（D8）；Qwen3.5 的 early fusion 与「near-100%」训练效率。
- 推的公式：token 通式、RoPE 频率分配、sqrt 归一的梯度权重。
- 前置：站内 RoPE / YaRN 调研；知识篇「图像怎么变 token」「位置编码扩到 2D/3D」。
- 通用 vs 特有：RoPE、ViT 结构属通用，放知识篇；Interleaved 的切法、DeepStack、删 DeepStack、时间戳格式属 Qwen 特有。
- 资料：Qwen3-VL 报告齐、transformers 代码齐、各代 config 齐；Qwen3.5 无报告，只能靠 config + 代码 + model card，相关结论要标「只在代码里可见」。
- 篇数：5–6。

### MC2　Qwen3-Omni 与 Qwen3.5-Omni：Thinker–Talker 从 MoE 到混合注意力（优先级 1）

- 要点：总览（三段流水线）；AuT 编码器（从 Whisper 换成自研，block-wise window attention 支持预填缓存）；Talker 读第 24 层 hidden；16 码本 + 5 层 MTP；Code2Wav 1920 倍上采样；Qwen3.5-Omni 的 6.25 Hz、ARIA、时间戳替代 TMRoPE、Slow-Fast（若报告确有，需核实）；首包延迟对账。
- 推的公式：码率账（D4）、首包延迟分解（`omni.md` D1）、ARIA 的前缀比例约束。
- 前置：MC1 第 1–3 篇或知识篇；`audio-speech.md` 的 RVQ 与 codec。
- 通用 vs 特有：RVQ、MTP、流式卷积解码是通用机制（知识篇）；Talker 接哪一层、码本数、ARIA 是特有。
- 资料：Qwen3-Omni 报告 + 权重 + transformers `qwen3_omni_moe` 齐；Qwen3.5-Omni 只有报告，**无权重**，第二部分只能对照报告写。
- 篇数：4–5。与 `omni.md` 的 P1-b、P2-b 有重叠，二选一：要么 omni 知识篇讲机制、本连载只讲 Qwen 的选择；要么不单开连载，把 Qwen3-Omni 当知识篇的主例子。

### MC3　DeepSeek-OCR 1 与 2：把文本渲染成图能省多少 token（优先级 1）

- 要点：DeepEncoder 的串联结构为什么先窗口注意、再压缩、再全局注意（激活显存账）；五种分辨率模式的 token 数（D1，$\ell=64$）；压缩比-精度曲线（D6）；OCR 2 用 Qwen2-0.5B 当编码器、视觉 token 双向 + 因果 query 的注意力掩码（式 1）；与 Glyph、LensVLM 的对照。
- 推的公式：激活显存随分辨率的增长（窗口注意 vs 全局注意）；压缩比；注意力掩码分块。
- 前置：知识篇「图像怎么变 token」。
- 通用 vs 特有：视觉-文本压缩作为一个方向放知识篇一节；DeepEncoder、Causal Flow 是特有。
- 资料：两篇论文 + 权重 + 仓库代码（`deepencoderv2.py`）齐。和站内 DeepSeek 系列读者重合度高。
- 篇数：3–4。

### MC4　LongCat-Flash-Omni：560B 级 omni 的结构与训练系统（优先级 2）

- 要点：LongCat-ViT 637M 与原生分辨率规则（边长取 112 的倍数，patch 数 576–5832）；视频 2 FPS + 3D 卷积时间 2×；流式音频编码器（Fbank、80 ms/帧、FSMN）；4 码本 16.67 Hz codec（1 语义 + 3 声学）；1 秒 chunk 的音视频交错与回复期稀疏采样；ScMoE 零计算专家（激活 18.6–31.3B）；MDP 并行（编码器 HSDP、LLM PP+ZeRO-1+CP+EP，90%+ 吞吐）。可加一篇 LongCat-Next 的离散化（dNaViT、RQ 8 级）。
- 推的公式：MDP 的显存与通信账；音视频 chunk 的 token 预算；RQ 的残差量化误差。
- 前置：站内并行总览、DP/ZeRO、1F1B；知识篇 omni。
- 资料：报告详细，权重开，HF 有 `modeling_longcat_flash.py`；音频 codec 单独开源（`LongCat-Audio-Codec`）。系统部分和站内 K3 第 7、8 篇可对照。
- 篇数：4–5。

### MC5　Gemma 4：同一代里的编码器与无编码器（优先级 2）

- 要点：150M / 550M ViT 的结构（Table 10）；2D-RoPE + 分轴绝对位置表（代码）；3×3 池化与 70–1120 档位预算（与 Gemini 3 档位一致）；12B 的 48×48 patch 一次矩阵乘 + 40 ms 原始波形投影；编码器冻结；音频 Conformer 从 680M 降到 305M。
- 推的公式：档位预算下的缩放（D1 第 3 步）；无编码器时 LLM 第一层承担的计算（对照 D2）。
- 前置：知识篇编码器、图像 token 化。
- 通用 vs 特有：encoder-free 作为一个方向在知识篇里讲一节，Gemma 4 的具体做法在本连载。
- 资料：报告 + transformers `gemma4` + config 齐。
- 篇数：3。

### MC6　GLM-V 一族：从 GLM-4.1V 到 GLM-5.3-Flash（优先级 3）

- 要点：GLM-4.1V/4.5V 的双三次插值位置（式 2）、3D 卷积、3D-RoPE；RLCS；GLM-5V-Turbo 的 CogViT 两阶段预训练与 MMTP；GLM-5.3-Flash 的 KDA + 无 RoPE MLA 怎么放图像 token。
- 资料：4.1V/4.5V 报告详细；5V-Turbo 报告偏训练与 agent，结构数字少；5.3-Flash 只有 config（报告未查到）。跨三代、三个模型，连载主线不如 MC1 清楚。
- 篇数：3–4，建议等 GLM-5.3-Flash 报告出来再定。

### MC7　Kimi K2.5：联合文本-视觉预训练的配比与 zero-vision SFT（优先级 3，建议并入 K3 连载做补篇）

- 要点：Table 1 的早/中/晚融合实验；15T 续训；zero-vision SFT；视觉 RL 反哺文本；DEP 三阶段。
- 判断：MoonViT 结构已在 K3 第 6 篇写过，系统已在 K3 第 7、8 篇写过；K2.5 的独特内容是训练配方，一篇够。

### MC8　原生统一生成：Emu3.5 与 HunyuanImage 3.0（优先级 3）

- 要点：Emu3.5 的 next-state 预测与 DiDA；HunyuanImage 3.0 的 80B MoE 统一框架。
- 资料：两篇报告 + 权重；但生成侧离 LLM 读者较远，先写知识篇「统一理解与生成的三条路」，用它们做例子，看反馈再决定是否拆解。

### 只适合在知识篇里当例子的模型

| 模型 | 当什么例子 |
|---|---|
| InternVL3.5（ViR、DvD、Cascade RL） | 动态 token 压缩；推理侧编码器分离；多模态 RL |
| MiniCPM-V 4.5 / 4.6、MiniCPM-o 4.5 | 3D-Resampler 视频压缩；端侧；全双工 |
| Keye-VL 1.5 / 2.0 | Slow-Fast 视频；稀疏注意力处理长视频 |
| Step3 / Step-3.7-Flash | ViT 算力反超 LLM 的账（D2）；AFD 属 LLM 系统 |
| MiniMax-M3 | anyres 切块 + 3D RoPE ViT + 1M 长视频 |
| Nemotron 3 Nano Omni、LLaVA-OneVision-1.5、Molmo2 | 全开放（含数据、训练代码），适合「动手」篇：在小模型上复现一个 VLM 的训练 |
| Mistral Large 3 / Ministral 3 / Medium 3.5 | 同族编码器从 410M 到 2.5B 到自研的对照 |
| MiMo-V2.5 | ViT 内窗口注意 + 少数全注意层 + GQA + sink（config 可见） |
| Seed1.5-VL / Seed2.0、ERNIE 5.0 | 闭源或权重未核实，只引报告结论 |
| Qwen-Image / Qwen-Image-2.1、GLM-Image、Seedream 4.0、Seedance 2.0 | 生成侧 |
| 闭源 GPT-5.x、Gemini 3.x、Claude | 接口账本（D1） |

## 7. 最该画的图

1. **时间线泳道图**（2025-07 → 2026-10）：三条泳道「理解 VLM / Omni / 统一生成」，开源实心、闭源空心。回答：这 15 个月发生了什么，哪些开源。
2. **五格对照矩阵**：行 = 模型，列 = 编码器来源 / $\ell$ / LLM 侧位置 / 时间编码 / 输出端，格子用颜色分派别。回答：哪些格子已收敛、哪些在分歧。
3. **每 token 像素条形图 + 1080p 截图 token 账**（D1）：横轴 $\ell$（28–64 px），叠加闭源 API。回答：同一张图在各家多少 token。
4. **ViT/LLM 算力比散点图**（D2）：横轴 $s^2$，纵轴 $P_a$，气泡大小 $P_v$，标 $R$。回答：什么时候编码器的算力不能忽略。
5. **编码器来源谱系图**：SigLIP2 初始化 / 其他预训练 / 自研从零 / 无编码器 / LLM 当编码器，每格挂模型名。回答：2026 年谁在自己训 ViT。
6. **Interleaved-MRoPE 频率分配条带**（D3）：64 个频率对，分块 vs 交错，三色。回答：交错改了什么。
7. **视频时间维压缩方式对照**：temporal patch 2 / 4 帧池化 / 3D-Resampler / Slow-Fast / EVS / codec-native，每种画一小格并标压缩率与分母（D7）。回答：「96×」「4×」「−70%」各相对什么。
8. **编码器解耦的单步时间线**：编码器前向 → LLM 前后向 → 编码器重算 + 反向，对照「编码器放进流水线第一段」的气泡。回答：为什么能到 90% 吞吐（可与站内 K3 第 8 篇的气泡图并排）。
9. **统一理解生成三条路的方块图**：纯离散 AR / AR + 扩散解码器 / MLLM + 扩散头。回答：生成侧到底谁出像素。
10. **DeepSeek-OCR 压缩比-精度曲线**（D6）。回答：光学压缩的边界在哪。

## 8. 2025H2–2026 新进展（按时间）

| 日期 | 事件 | 出处 |
|---|---|---|
| 2025-07-01 | GLM-4.1V-Thinking 报告（后更名含 GLM-4.5V） | arXiv 2507.01006 |
| 2025-07-07 | Gemini 2.5 技术报告 | arXiv 2507.06261 |
| 2025-07-25 | Step-3 报告（MFA + AFD） | arXiv 2507.19427 |
| 2025-07-29 | Meta CLIP 2 | arXiv 2507.22062 |
| 2025-08-04 | Qwen-Image 报告 | arXiv 2508.02324 |
| 2025-08-07 | GPT-5 发布 | 维基（二手） |
| 2025-08-11 | GLM-4.5V 发布 | GLM-V README |
| 2025-08-13 | DINOv3 | arXiv 2508.10104 |
| 2025-08-21 | Intern-S1 报告 | arXiv 2508.15763 |
| 2025-08-25 | InternVL3.5 | arXiv 2508.18265 |
| 2025-08-26 | Gemini 2.5 Flash Image（Nano Banana） | 维基（二手） |
| 2025-09-16 | MiniCPM-V 4.5 报告 | arXiv 2509.18154 |
| 2025-09-19 | Manzano | arXiv 2509.16197 |
| 2025-09-22 | Qwen3-Omni 报告；Qwen3-VL 权重上线 | arXiv 2509.17765；HF |
| 2025-09-24 | Seedream 4.0 | arXiv 2509.20427 |
| 2025-09-28 | LLaVA-OneVision-1.5；HunyuanImage 3.0 | arXiv 2509.23661；2509.23951 |
| 2025-10-13 | RAE（表征自编码器替代 VAE） | arXiv 2510.11690 |
| 2025-10-16 | PaddleOCR-VL | arXiv 2510.14528 |
| 2025-10-20 | Glyph | arXiv 2510.17800 |
| 2025-10-21 | DeepSeek-OCR | arXiv 2510.18234 |
| 2025-10-28 | Ming-Flash-Omni | arXiv 2510.24821 |
| 2025-10-30 | Emu3.5 | arXiv 2510.26583 |
| 2025-10-31 | LongCat-Flash-Omni | arXiv 2511.00279 |
| 2025-11-06 | NVIDIA Nemotron Nano V2 VL | arXiv 2511.03929 |
| 2025-11-19 | Keye-VL-671B-A37B 权重 | HF |
| 2025-11-20 | SAM 3；Nano Banana Pro | arXiv 2511.16719；维基 |
| 2025-11-26 | Qwen3-VL 技术报告 | arXiv 2511.21631 |
| 2025-12-07 | GLM-4.6V / 4.6V-Flash | HF |
| 2025-12 | Mistral Large 3（2.5B 视觉编码器）、Ministral 3 | HF |
| 2026-01-08 | GLM-Image（AR + 扩散解码器） | HF |
| 2026-01-14 | STEP3-VL-10B | arXiv 2601.09668 |
| 2026-01-15 | Molmo2 | arXiv 2601.10611 |
| 2026-01-28 | DeepSeek-OCR 2 | arXiv 2601.20552 |
| 2026-02-02 | Kimi K2.5 报告 | arXiv 2602.02276 |
| 2026-02-04 | ERNIE 5.0 报告 | arXiv 2602.04705 |
| 2026-02-11 | Ming-flash-omni 2.0 正式版 | HF README |
| 2026-02-14 | Seed2.0 发布 | Seed 官方博客（未直接读到正文） |
| 2026-02-16 | Qwen3.5（early fusion、删 DeepStack） | HF |
| 2026-03-10 | InternVL-U | arXiv 2603.09877 |
| 2026-03-26 | Intern-S1-Pro（万亿） | arXiv 2603.25040 |
| 2026-03-29 | LongCat-Next（离散原生多模态） | arXiv 2603.27538 |
| 2026-04-01 | GLM-5V-Turbo | arXiv 2604.26752 |
| 2026-04-02 | Gemma 4（E2B / E4B / 26B-A4B / 31B） | 维基；arXiv 2607.02770 |
| 2026-04-15 | Qwen3.6-35B-A3B | HF |
| 2026-04-17 | Qwen3.5-Omni 报告 | arXiv 2604.15804 |
| 2026-04-20 | Kimi K2.6（加视频输入） | 二手报道（MarkTechPost） |
| 2026-04-23 | MiMo-V2.5（原生全模态） | HF；二手报道 |
| 2026-04-27 | Nemotron 3 Nano Omni | arXiv 2604.24954 |
| 2026-04-30 | MiniCPM-o 4.5 报告 | arXiv 2604.27393 |
| 2026-05-25 | Native Multimodal Modeling Roadmap | arXiv 2605.25343 |
| 2026-05-28 | Step-3.7-Flash | HF；二手报道 |
| 2026-06-03 | Gemma 4 12B Unified（无编码器） | 维基；arXiv 2607.02770 |
| 2026-06 | MiniMax-M3；Keye-VL-2.0 报告（2026-06-09） | HF；arXiv 2606.10651 |
| 2026-07-02 | Gemma 4 技术报告 | arXiv 2607.02770 |
| 2026-07-25 | 微软 Mage-VL（编解码器原生流式） | HF |
| 2026-07-27 | Kimi K3 报告 | arXiv 2607.24653 |
| 2026-08-13 | Intern-S2-Preview 报告 | arXiv 2608.13505 |
| 2026-08-18 | MoE-ViE（MoE 视觉编码器） | arXiv 2608.17402 |
| 2026-08-24 | Qwen3.8-Flash-Next（Qwen4 架构预览，含视觉） | HF |
| 2026-08-26 | GLM-5.3-Flash（GLM-5 系列首个原生多模态，开源） | HF；GLM-V README |
| 2026-08-31 | DeepSeek-V4-Flash-Vision-Exp | HF |
| 2026-09-10 / 09-17 | DeepSeek-V4.1-Flash 权重 / 报告 | HF；arXiv 2609.19969 |
| 2026-09-14 | Qwen-Image-2.1 | HF |
| 2026-09-30 | Gemini 4 Argon 有限预览 | 维基（二手） |

## 9. 待确认 / 没查到的点

1. **Qwen3.5 为什么删 DeepStack**：没有技术报告，只有 config 和代码证据。写文章时只能陈述事实，不能给理由。
2. **Qwen3.5-Omni 是否开源**：HF 上 Qwen 组织没有对应仓库；报告只提 API。Slow-Fast 视频编码：一条搜索摘要说有，WebFetch 读报告时说没提到，需打开 PDF §2.3 核对。
3. **GLM-5.3-Flash、MiMo-V2.5、Step-3.7-Flash、MiniMax-M3 的整模型技术报告**：未查到（MiniMax 只有 MSA 论文）。它们的参数量（320B/18B、310.8B/15B、196B/11B、428B/23B）来自二手报道，config 只能部分佐证。
4. **GLM-5.3-Flash 的 ViT 是否就是 CogViT**：config 只给结构（24 层、1024、patch 14），没给名字。
5. **HunyuanImage 3.0 的生成头**：报告称「unified autoregressive framework」，像素到底由离散 token 还是同一网络内的扩散过程生成，未细读。
6. **LongCat-Flash-Omni 的 ViT 输出是否再做 2×2 合并**：报告摘要只给 patch 数范围，未看到合并比。
7. **Qwen 处理器的像素上限默认值**：D1 的 Qwen 1080p 账假设未触发上限。
8. **Kimi K2.6 的视觉改动**：config 与 K2.5 完全相同；「加视频」来自二手报道，官方博客未读到。
9. **闭源模型**：GPT-5.1 之后各版本日期、gpt-6-astra 是什么、Gemini 3.x 的发布日期，都只有维基或文档侧面信息；Gemini 音频 25 vs 32 token/s 两页文档不一致。Meta 2025-04 之后只查到 Muse Spark（是否开源、是否多模态均未知）。WebSearch 配额用完，没法再查 Meta、OpenAI 的官方页面。
10. **Seed2.0 model card（2607.00248）的视觉部分**：摘要没写，PDF 未读。
11. **Step3 的 ViT 参数量**：约 4.3B 是我按 config 估算（63 层 × hidden 1792 × MLP 15360），官方未给。
12. **Mage-VL 的论文号**：HF README 未给 arXiv 号。
13. **ERNIE 5.0 是否开源权重**：报告摘要未提，HF baidu 组织下未见。
