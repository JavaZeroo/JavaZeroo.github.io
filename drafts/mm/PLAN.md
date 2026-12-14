# 多模态笔记 写作大纲

> 目标读者：熟悉 LLM 的开发者。懂 Transformer、注意力、RoPE、MoE、预训练 / SFT / RL、并行训练与推理服务，不熟悉视觉、音频、生成那一侧。
> 定位：知识类专栏，series `mm`，按知识结构组织，文件名 `mm-<主题>.mdx` 不带序号。只讲 LLM 之外多出来的机制：像素和波形怎么变成 token、怎么接进 LLM、怎么训和评、视频与语音多了什么、输出怎么从文本扩到坐标 / 语音 / 图像 / 动作、训练和服务多了哪些等待。
> 与「大模型笔记」（series `llm`）的关系：背景知识（并行、ZeRO、显存账本、前缀缓存、KV 每 token 字节与 chunked prefill、RoPE 推导与长度外推、FlashAttention、packing 与 loss 归一、MoE、scaling law、GRPO、DPO、投机解码、PD 分离）归 llm，本专栏只引用。llm 里还没发布的，本专栏先放加框回顾，发布后换成链接（§0.4）。
> 与模型连载的关系：K3 第 6、7、8、10 篇，V4 第 5、6 篇，V4.1 第 6、7、8 篇只作「站内相关」链接，不当前置。模型自己的选择（层号、码本数、DeepStack 的加与删、源码单步跟踪）进卫星连载（§3）。
> 资料：`drafts/mm/survey/` 下 11 份调研笔记（vision-encoder、connector-fusion、vlm-training、vlm-rl-reasoning、video、audio-speech、omni、visual-generation-unified、docs-grounding-agents、mm-systems、landscape-2026）。写某篇前按 `/research-topic` 补 `drafts/mm/refs/<主题>.md`：对论文原表、config 和代码，再动笔。标「需补调研」的篇或节，survey 里没有一手资料，先调研再定稿。
> 本稿由四份架构设计合成（附录 B），再按四位批评者的意见修订（§9）。依赖与阅读路径用 `drafts/mm/depcheck.py` 核对，改前置或路径后重跑。

候选编号的缩写（对应 `drafts/mm/survey/candidates.json` 的子领域与下标）：VE = vision-encoder，CF = connector-fusion，VT = vlm-training，RL = vlm-rl-reasoning，VI = video，AS = audio-speech，OM = omni，GE = visual-generation-unified，DG = docs-grounding-agents，SY = mm-systems，LS = landscape-2026。例如 `VE#0` 是 vision-encoder 的第 0 个候选。

> **文件布局**（2026-10-04 拆分，节号保持全文编号）：本文件放 §0 总表与依赖、§2 去重主场、§3 卫星连载、§5 不讲什么、§7 待决定。其余：
> - §1 每篇要点按章拆在 `plan/ch01…ch10-*.md`
> - §4 图的方案 `plan/figures.md`；§6 小心的点 `plan/pitfalls.md`；§8 资料索引 `plan/sources.md`；附录 A/B 与 §9 修订记录 `plan/history.md`
> - 写某篇时读：本文件 + 对应章文件 + `plan/pitfalls.md`（+ 画图时 `plan/figures.md`）
> - arXiv 编号：2026-10-04 用 arXiv API 逐个核对过全部 320 个，编号与论文名都对得上。HF config 快照在 `refs/configs/`。

## 0. 结论：59 篇，10 章

### 0.1 专栏与 series 文件草案

- 专栏名「多模态笔记」，与「大模型笔记」并列；slug `mm`。
- 颜色用站内还没被占用的 `var(--cat-emerald)`（已用：cyan、indigo、rose；amber 也空着，可二选一）。
- 9 个知识章加 1 个单篇章「全景」。入口篇放进第 1 章 order 0（与 `llm-series-intro` 的做法一致）；「评测」并入训练章；「语音进出」与「实时语音对话」合成一章。`mm-landscape` 横跨编码器、连接器、位置、时间与输出端，不属于生成章，单独成第 10 章；站内已有单篇章的先例（`deepseek-v4` 的「总览」只有 00）。
- 第 6 章叫「偏好对齐与强化学习」：除了 GRPO 系的四篇，还收了以 DPO 系为主的 `mm-hallucination`。

`src/content/series/mm.md` 草案：

```yaml
---
title: "多模态笔记"
description: "给熟悉 LLM 的开发者：图像、视频、语音怎么变成 token、怎么接进 LLM、怎么训和评，输出怎么扩到坐标、语音、图像和动作，训练与服务又多了哪些等待。按知识结构组织，不按时间；模型特有的改动放模型连载。"
parts:
  - "图像和声音变成 token"
  - "接进 LLM"
  - "训练与评测"
  - "视频"
  - "框、文档与界面"
  - "偏好对齐与强化学习"
  - "语音输出与实时对话"
  - "系统"
  - "生成与动作"
  - "全景"
color: "var(--cat-emerald)"
---
```

章的顺序就是读者接手多模态项目时依次会问的问题：一张图、一秒音频是多少 token（1）→ 怎么接进我的 LLM、一条带图的消息在序列里长什么样（2）→ 怎么训才不掉文本、分数能不能信（3）→ 视频多了什么（4）→ 怎么让它输出框、读文档、检索页面、点界面（5）→ 怎么降幻觉、怎么做 RL（6）→ 怎么让它开口说话、延迟花在哪、语音 LLM 怎么训（7）→ 怎么训练和服务才不浪费卡（8）→ 能不能也画图、出动作（9）→ 2026 年各家在五个设计维度上怎么选（10）。

两处相对 questions 方案的调整：
- `mm-audio-tokens` 从语音章移到第 1 章（移植自 pipeline）。理解侧的音频输入是连续特征，和图像 token 是同一类问题；离散 token 只出现在输出端，所以第 7 章从 `mm-rvq-codec` 开始。这样也消掉了 `mm-video-time` 讲 TMRoPE 时对语音章的隐性前向依赖。
- `mm-image-cost` 从系统章移到第 1 章紧跟 `mm-image-tokens`。ViT FLOPs 与算力比 R 在第 2 章 `mm-fusion-entry` 就要用；KV 每 token 字节与 chunked prefill 属于 llm 背景，计划中的 `llm-inference-compute`† 发布前，它的回顾框放在这一篇（§0.4）。

### 0.2 总表

order 是章内顺序（front-matter 的 `order` 按章内编号）。§1 各篇前置里带 `†` 的是计划中、尚未发布的 llm 篇，处理办法见 §0.4。

| 章 | order | 文件 | 标题 | 主要资料 | 主要图 | 优先级 | 批次 | 状态 |
|---|---|---|---|---|---|---|---|---|
| 1 图像和声音变成 token | 0 | `mm-series-intro` | 多模态模型比 LLM 多出五个设计维度和一章系统问题：从一条带图带声的请求看专栏地图 | Qwen3-VL 2511.21631、Qwen3-Omni 2509.17765 + 两者 HF config；survey landscape-2026 §0/§4/§5 | `MmPipeline`（全链路总图）、`DepDag`、五个设计维度的收敛快照表 | P1 | B1 | 未写 |
| 1 图像和声音变成 token | 1 | `mm-image-tokens` | 一张图变成多少 token 由三个数决定：patch 边长、合并倍数与像素预算 | Qwen2-VL 2409.12191、Qwen3-VL 2511.21631 + preprocessor_config、Gemma 4 2607.02770 Alg. 1、transformers `smart_resize` | `TokenRuler`、`TokenCalc`（交互）、`ConfigCard` | P1 | B1 | 未写 |
| 1 图像和声音变成 token | 2 | `mm-image-cost` | 一张图的算力与显存账：ViT 的线性项与 N² 项、编码器与 LLM 的算力比、每 token 的 KV | HF config Qwen3-VL-8B/235B、Qwen3.5-397B、Qwen2.5-VL-7B、MiniCPM-V 4.6；ModServe 2502.00937；LongCat-Flash-Omni 2511.00279；llm 调研 `inference-compute.md` | `CostStack`（交互）、`ConfigCard` | P1 | B1 | 未写 |
| 1 图像和声音变成 token | 3 | `mm-native-resolution-vit` | 原生分辨率 ViT 靠三件事处理任意尺寸的图：NaViT 打包、2D RoPE 与位置嵌入插值 | NaViT 2307.06304、RoPE-ViT 2403.13298、GLM-4.1V 2507.01006 §2、SigLIP 2 2502.14786、transformers `fast_pos_embed_interpolate` | `AttnMaskGrid`（打包）、`FreqBands`（2D） | P1 | B1 | 未写 |
| 1 图像和声音变成 token | 4 | `mm-contrastive-encoder` | 对比学习的编码器学到了什么：InfoNCE 的互信息上限与 SigLIP 的 sigmoid 损失 | CLIP 2103.00020、SigLIP 2303.15343、SigLIP 2 2502.14786、CPC 1807.03748、Inf-CL 2410.17243 | B×B logit 矩阵对照、chunked 轮转图 | P1 | B2 | 未写 |
| 1 图像和声音变成 token | 5 | `mm-encoder-blind-spots` | 对比编码器漏小字有四个原因，各家的补法一一对应：换目标、加分辨率、换数据、取中间层 | CLIP 2103.00020 Fig. 2、AIMv2 2411.14402 Table 9、CapPa 2306.07915、Web-SSL 2504.01017、PE 2504.13181、MMVP 2401.06209 | 四原因 × 补法对照图、TextVQA 条形图 | P1 | B2 | 未写 |
| 1 图像和声音变成 token | 6 | `mm-audio-tokens` | 一秒音频进 LLM 是几个 token：log-mel、编码器下采样与上下文预算 | Whisper 2212.04356 + config、Qwen3-Omni 2509.17765 §2.2 + `modeling_qwen3_omni_moe.py`、Voxtral 2507.13264、Qwen3.5-Omni 2604.15804、Gemma 4 2607.02770 §2.2–2.3 | `RateLadder`、`ConfigCard` | P1 | B1 | 未写 |
| 2 接进 LLM | 0 | `mm-connector` | 视觉向量变成 LLM token 有三类算子：线性投影、空间合并与 query 重采样，切块的大图再靠 tile 标记排进序列 | LLaVA 2304.08485、BLIP-2 2301.12597、MM1 2403.09611 §3.2、Idefics3 2408.12637、InternVL3.5 2508.18265、NVLM 2409.11402 | 连接器谱系图、合并 + Linear ≡ 卷积核对照、tile 布局 | P1 | B1 | 未写 |
| 2 接进 LLM | 1 | `mm-input-sequence` | 一条带图的消息怎样变成 LLM 输入：chat template、placeholder 展开与多图编号 | transformers `processing_qwen3_vl.py`、Qwen3-VL chat template、`modeling_qwen3_vl.py`（placeholder 掩码与 `masked_scatter`）；vLLM 多模态输入文档（`limit_mm_per_prompt`）；survey 无，需补调研 | `PlaceholderExpand`（新）、多图交错序列图 | P1 | B1 | 未写 |
| 2 接进 LLM | 2 | `mm-fusion-entry` | 视觉 token 进 LLM 有三个位置：输入拼接、交叉注意力与 DeepStack，进去以后还可以走单独的模态参数 | Llama 3 2407.21783 §7、NVLM 2409.11402、DeepStack 2406.04334、Qwen3-VL §2.2 Table 12、CogVLM 2311.03079、MoT 2411.04996 | 三种融合位置并排图、FLOPs/KV 对照曲线（交互）、参数路由对照 | P1 | B2 | 未写 |
| 2 接进 LLM | 3 | `mm-mrope` | M-RoPE：把位置号拆成时间、高、宽三个，再决定每个频率对归哪一轴 | Qwen2-VL §2.1、Qwen3-VL §2.1、MRoPE-I 2510.23095、V2PE 2412.09616、transformers `get_rope_index`、HF config Qwen3.5 / GLM-5.3-Flash；llm 调研 `positional-encoding.md`（PI / YaRN） | `PosIdGrid`、`FreqBands`、最大相对旋转角对比 | P1 | B1 | 未写 |
| 2 接进 LLM | 4 | `mm-native-multimodal` | 「原生多模态」有四种意思：无编码器、单阶段联合、预训练期混入视觉、ViT 从零训 | Shukor 2504.07951、NMM 路线图 2605.25343、EVE 2406.11832、NEO 2510.14979、Gemma 4 §2.2–2.3、K2.5 2602.02276 §4.3 / Table 1 | 四种「原生」并排方块图、NMM 指数对照 | P1（术语主场） | B2 | 未写 |
| 3 训练与评测 | 0 | `mm-sequence-loss-packing` | 一条 VLM 训练序列的构造：图像 token 不算 loss、二维装箱的掩码与位置 id | LLaVA 式 (3) + `llava/constants.py`、Qwen2-VL §2.2、Qwen2.5-VL 2502.13923 Table 2、Molmo2 2601.10611 §3、LLaVA-OV-1.5 2509.23661、InternVL2.5 2412.05271 | `LossMaskStrip`、`AttnMaskGrid`、装箱效率对照 | P1 | B1 | 未写 |
| 3 训练与评测 | 1 | `mm-loss-normalization` | 长短回答的 loss 怎么平衡：token 平均、样本平均与平方根平均是同一个式子的三个取值 | InternVL2.5 §4、InternVL3 式 (6)(7)、InternVL3.5 式 (2)、Qwen3-VL §1、Molmo2 §3、HF 梯度累积修复博客 | N^{1−α} 曲线 + 梯度份额堆叠条 | P1 | B2 | 未写 |
| 3 训练与评测 | 2 | `mm-training-stages` | VLM 训练从两段变成五段又变回一段：每一段在解决什么问题 | LLaVA、LLaVA-OV 2408.03326、Qwen2.5-VL、Kimi-VL 2504.07491、Seed1.5-VL 2505.07062、MiMo-VL 2506.03569、GLM-4.1V、Qwen3-VL、InternVL3/3.5、K2.5、Eagle 2.5、V2PE | 阶段演化流程图（边标「加了什么」）、泳道图、末尾七模型表 | P1 | B2 | 未写 |
| 3 训练与评测 | 3 | `mm-keep-text` | 加视觉不掉文本能力靠四个可调的量：文本比例、注入时机、冻结与文本恢复 | DeepSeek-VL 2403.05525 §3.2.2、VILA 2312.07533、NVLM、K2.5 Table 1–2 与 §4.3、Nemotron Nano V2 VL 2511.03929、物理论文 2608.05000 | 口径换算表、注入时机示意 | P1 | B2 | 未写 |
| 3 训练与评测 | 4 | `mm-vlm-data` | VLM 数据的四类做法：重写 caption、收集交错图文、长尾重采样与合成文本密集图 | ShareGPT4V 2311.12793、OBELICS 2306.16527、MINT-1T 2406.11271、Seed1.5-VL §3、FineVision 2510.17269、MiniCPM-V 4.5 2509.18154 | 分域幂律双直线、合成流水线 | P1 | B3 | 未写 |
| 3 训练与评测 | 5 | `mm-vlm-eval` | VLM 分数怎么读：benchmark 的构造与随机基线，以及不看图可答、答案抽取、judge、污染四种失真 | MMMU 2311.16502、MMBench 2307.06281、POPE 2305.10355、MMStar 2403.20330、DatBench 2601.02316、Video-MME 2405.21075、VideoEval-Pro 2505.14640、FineVision App. A.5 | 评分流水线误差来源图、随机基线与盲答对照条形图 | P1 | B2 | 未写 |
| 4 视频 | 0 | `mm-video-tokens` | 一段视频进模型变成多少 token：帧采样、时间 patch 与总预算 | Qwen2.5-VL §2.1、qwen-vl-utils `smart_nframes`、`video_processing_qwen3_vl.py`、Seed1.5-VL §2.2、Apollo 2412.10360 | `TokenCalc`（视频档）、计数流水线 | P1 | B2 | 未写 |
| 4 视频 | 1 | `mm-video-time` | 模型怎么知道第几秒：帧序号、绝对时间位置号、TMRoPE 与文本时间戳，以及怎样把时间说出来 | Qwen2.5-VL §2.1.3、Qwen2.5-Omni 2503.20215、Qwen3-Omni、Qwen3-VL §2.3、Qwen3.5-Omni 2604.15804 §2.3、VideoRoPE 2502.05173、TimeLens 2512.14698 | 三种时间布局对照、`FreqBands`（时间轴）、音视频交错示意 | P1 | B2 | 未写 |
| 4 视频 | 2 | `mm-visual-token-compression` | 图像和视频的视觉 token 压缩可以发生在五个位置：进 ViT 前、ViT 内、连接器、LLM 内与 KV cache，推理引擎只接受 token 数预先确定的压缩 | 综述 2609.10355、EVS 2510.14624、FastV 2403.06764、Token Pruning 2502.11501 Table 7、MiniCPM-V 4.5、vLLM `video_pruning_rate` | 压缩位置图（可点击）、统一口径压缩率条形图 | P1 | B3 | 未写 |
| 4 视频 | 3 | `mm-long-streaming-video` | 视频长到装不下时有三种办法：长上下文外推、序列并行与流式有界 KV | LongVILA 2408.10188 §4.2、StreamingVLM 2510.09608、VideoLLM-online 2406.11816、LiveCC 2504.16030、Qwen3-VL | 离线 vs 流式序列形态、有界 KV 窗口、1 小时 KV 堆叠条 | P2 | B4 | 未写 |
| 5 框、文档与界面 | 0 | `mm-coordinates` | VLM 输出框和点的七种写法：专用坐标 token 与文本数字，各自的量化误差与 token 开销 | Pix2Seq 2109.10852、Kosmos-2 2306.14824、PaliGemma 2407.07726、Rex-Omni 2510.12798、Qwen2.5-VL、Qwen3-VL、Gemini API 文档 | `BoxTokens`、`CoordMap`（交互） | P1 | B3 | 未写 |
| 5 框、文档与界面 | 1 | `mm-doc-parsing` | 文档解析有两条路：版面检测加区域识别的流水线，和整页一次输出 | MinerU2.5 2509.22186、PaddleOCR-VL 2510.14528、GLM-OCR 2603.10910、dots.ocr 2512.02498、OmniDocBench 2412.07626 | 两条路流程图（边标「加了什么」）、OmniDocBench 版本差 | P1 | B3 | 未写 |
| 5 框、文档与界面 | 2 | `mm-visual-text-compression` | 把文字渲染成图再读能省多少 token：DeepSeek-OCR 的压缩账与反方证据 | DeepSeek-OCR 2510.18234、DeepSeek-OCR 2 2601.20552、Glyph 2510.17800、Bad Autoencoding 2512.03643、VTCBench 2512.15649 | DeepEncoder 串联图、压缩比-精度曲线叠反方结果 | P1 | B3 | 未写 |
| 5 框、文档与界面 | 3 | `mm-visual-retrieval` | 整页截图当检索单元：单向量 embedding 与多向量 late interaction 的存储与召回账 | CLIP 2103.00020；ColPali 系与 VLM embedding / reranker 论文（survey 无，需补调研） | 每页存储账条形图、MaxSim 打分示意 | P2（有条件） | B4 | 未写 |
| 5 框、文档与界面 | 4 | `mm-gui-agent-step` | GUI agent 的一步：截图变多少 token、动作写成什么字符串、历史截图留几张 | UI-TARS 2501.12326、UI-TARS-2 2509.02544、ScreenSpot-Pro 2504.07981、OSWorld 2404.07972、OSWorld 2.0 2606.29537、Mis-Score 2607.28367、Anthropic / Gemini computer use 文档 | 单步数据流、`TrajBudget`、目标面积分布 | P1 | B3 | 未写 |
| 6 偏好对齐与强化学习 | 0 | `mm-rl-question-filtering` | VLM 的 RL 题目要先筛掉两类：整组同分的题与不看图也能答的题 | VL-Rethinker 2504.08837、R1V2 2504.16656、MMR1 2509.21268、GLM-4.1V §5.3.1、Seed1.5-VL §4.3.1、Qwen3-VL §4.4.1 | `P0Curve`（交互，G 可调） | P1（短篇） | B3 | 未写 |
| 6 偏好对齐与强化学习 | 1 | `mm-rl-visual-rewards` | 视觉任务的可验证奖励怎么写：IoU、匈牙利匹配、编辑距离各自被怎样钻空子 | GLM-4.1V §5.2 Table 1、Perception-R1 2504.07954、Visual-RFT 2503.01785、K2.5 §4.4.2、Keye-VL-2.0 2606.10651 式 (8)、Seed1.5-VL §4.3 | IoU/GIoU/阈值奖励曲线、刷框得分对比 | P1 | B3 | 未写 |
| 6 偏好对齐与强化学习 | 2 | `mm-hallucination` | VLM 幻觉的来源、度量与补法：多模态偏好对齐在 RLHF / DPO 上改了四处 | LLaVA-RLHF 2309.14525、RLHF-V 2312.00849、POVID 2402.11411、RLAIF-V 2405.17220、mDPO 2406.11839、MPO 2411.10442、POPE 2305.10355、HallusionBench 2310.14566 | 偏好对构造对照（换回答 vs 换图）、POPE yes 比例条形图 | P1 | B3 | 未写 |
| 6 偏好对齐与强化学习 | 3 | `mm-rl-cot-less-seeing` | CoT 越长越不看图：视觉 token 注意力占比的稀释、诊断与五类补救 | More Thinking Less Seeing 2505.21523、TVC 2503.13360、PAPO 2507.06448、VGPO 2604.09349、Perception-R1、Video-R1 2503.21776、Step-Audio-R1 2511.15848 | 注意力占比衰减曲线、PAPO 双前向示意 | P1 | B3 | 未写 |
| 6 偏好对齐与强化学习 | 4 | `mm-thinking-with-images` | thinking with images 的 RL：工具调用给 MDP 加了观察 token、上下文预算与截断 | DeepEyes 2505.14362、Mini-o3 2509.07969、Pixel Reasoner 2505.15966、Thyme 2508.11630、Qwen3-VL §4.5 | `TrajBudget`、over-turn masking 前后 advantage 对比 | P1 | B3 | 未写 |
| 6 偏好对齐与强化学习 | 5 | `mm-rl-recipes` | 多模态 RL 配方由六个要素组成：从 R1 式复现到文本-视觉联合 RL，每个要素各加了什么 | k1.5 2501.12599、Vision-R1 2503.06749、Seed1.5-VL §4、MiMo-VL §3、GLM-4.1V §5、InternVL3.5 Table 16、K2.5 §4.4、GLM-5V-Turbo 2604.26752、OpenMMReasoner 2511.16334、EasyR1 仓库 | 配方谱系流程图、Cascade RL 散点、图像在 RL 数据流中的路径 | P1 | B4 | 未写 |
| 6 偏好对齐与强化学习 | 6 | `mm-gui-agent-training` | GUI agent 的训练配方从 grounding 数据走到多轮 RL：每一步加了什么数据和训练阶段 | SeeClick 2401.10935、OS-Atlas 2410.23218、UGround 2410.05243、Aguvis 2412.04454、UI-TARS 2501.12326、UI-TARS-2 2509.02544、OpenCUA 2508.09123、EvoCUA 2601.15876、Qwen-UI-Agent 2607.28227 | 配方谱系流程图（边标「加了什么」） | P2 | B4 | 未写 |
| 7 语音输出与实时对话 | 0 | `mm-rvq-codec` | 离散语音输出的基础：VQ 的训练技巧与 RVQ 多码本的码率账 | VQ-VAE 1711.00937、SoundStream 2107.03312 §III-C、EnCodec 2210.13438、DAC 2306.06546、Mimi 2410.00037 §3.3、FSQ 2309.15505 | RVQ 逐层残差、`QuantGeometry`、码率-帧率散点 | P1 | B1 | 未写 |
| 7 语音输出与实时对话 | 1 | `mm-speech-semantic-tokens` | 语音 token 按训练目标分语义和声学两端：从 HuBERT k-means、有监督 FSQ 到 split RVQ | HuBERT 2106.07447、AudioLM 2209.03143 表 I、CosyVoice 2 2412.10117、GLM-4-Voice 2412.02612、SpeechTokenizer 2308.16692 | 语义-声学连续谱散点、split RVQ 结构图 | P1 | B2 | 未写 |
| 7 语音输出与实时对话 | 2 | `mm-multicodebook-generation` | 多码本语音 token 有四种生成顺序：展平、并行与 delay、首层自回归加其余非自回归、Depth Transformer 沿码本维自回归 | MusicGen 2306.05284 表 4、VALL-E 2301.02111、Moshi §3.4、Qwen3-Omni `code_predictor_config`、MiMo-Audio 2512.23808、MOSS-TTS 2603.18090 | `CodebookGrid`、Temporal/Depth 计算量条 | P1 | B1 | 未写 |
| 7 语音输出与实时对话 | 3 | `mm-speech-detokenize` | token 变回声音有两条路：flow matching 生成 mel 再过声码器，或因果 codec decoder 直接出波形，各自给首包加多少延迟 | CosyVoice 2、Kimi-Audio 2504.18425、Qwen2.5-Omni、Qwen3-Omni + transformers Code2Wav | 两条路的方块图 + 延迟、chunk-aware causal mask | P1 | B2 | 未写 |
| 7 语音输出与实时对话 | 4 | `mm-thinker-talker` | 语音对话模型从级联走到 Thinker–Talker：文本和语音分给谁生成，中间传 hidden state 还是 token | Qwen2.5-Omni §2.3–2.4、Qwen3-Omni §2.1/§2.4、MinMo 2501.06282、Freeze-Omni 2411.00774、GLM-4-Voice、Kimi-Audio、RelayS2S 2603.23346 | 五种形态谱系流程图、Thinker→Talker 数据流 | P1 | B2 | 未写 |
| 7 语音输出与实时对话 | 5 | `mm-omni-latency` | 单路请求的语音首包延迟由六段串行时间组成：用 Qwen3-Omni、MinMo、Freeze-Omni 的表逐项对账 | Qwen3-Omni Table 1/2 §2.5、MinMo §3.2 式 (1) 与 §4.5 Table 21、Freeze-Omni Table 4、LLaMA-Omni 2 2505.02625、LongCat §6.2 | `LatencyWaterfall`（单路）、每帧 RTF 预算条、`ConfigCard` | P1 | B2 | 未写 |
| 7 语音输出与实时对话 | 6 | `mm-text-speech-timeline` | 文本和语音排在一条时间线上有五种办法：固定比例交错、逐帧叠加、时间对齐的文本流、并行头与前缀比例约束下的交错 | GLM-4-Voice、MinMo、LLaMA-Omni 2、Moshi §3.4.4、DSM 2509.08753、Kimi-Audio、Qwen3.5-Omni §2.4 | 五种排法 token 排布对照、`RateLadder` | P1 | B3 | 未写 |
| 7 语音输出与实时对话 | 7 | `mm-full-duplex` | 全双工的轮次判断可以放在四个位置：外部 VAD、分类头、token 序列与共享表示 | 全双工综述 2606.19453、Moshi 2410.00037 + kyutai-labs/moshi、SyncLLM 2409.15594、MiniCPM-o 4.5 2604.27393、Full-Duplex-Bench 2503.04721 | L0–L3 层级图、`CodebookGrid`（Moshi 17 条流）、时间片序列图 | P1 | B3 | 未写 |
| 7 语音输出与实时对话 | 8 | `mm-speech-lm-training` | 语音 LLM 的训练与评测：交错预训练、模态配比、多码本损失权重，以及语音回答怎么打分 | GLM-4-Voice 2412.02612、交错 scaling 2504.02398、Qwen3.5-Omni 2604.15804 §3、LongCat-Flash-Omni 2511.00279 §3.2.2、Moshi 2410.00037、Kimi-Audio、MiMo-Audio、Qwen3-Omni；评测部分需补调研 | 模态配比堆叠条、各码本损失权重条 | P2 | B3 | 未写 |
| 8 系统 | 0 | `mm-vllm-media-path` | 一张图和一段视频在 vLLM 里走过的路：processor、哈希、encoder 预算、前缀缓存与 chunked prefill | vLLM 源码 commit 0154979（scheduler、encoder_cache_manager、hasher）、PR #15837/#22711/#35963、SGLang radix cache、MPIC 2502.01960、Kamera 2606.23581、CodecSight 2604.06036 | `MediaPath` 请求链路、chunked prefill 切图、块哈希 extra key | P1 | B2 | 未写 |
| 8 系统 | 1 | `mm-epd` | EPD 分离把编码器从 prefill 里拿出来：每一跳传多少字节、三个池怎么配、什么负载才划算 | EPD 2501.05460、vLLM blog 2025-12-15、LMSYS blog 2026-01-12、ModServe、EAServe 2609.31551、RServe 2509.24381 | EPD 拓扑与每跳字节、`PoolMatch`（交互） | P1 | B2 | 未写 |
| 8 系统 | 2 | `mm-omni-serving` | Thinker–Talker 类 omni 模型的服务是三级流水线：LLM、语音 token 生成与声码器各成一个引擎，RTF 预算决定副本数 | Qwen3-Omni Table 2、vLLM-Omni 2602.02204 + vLLM-Omni 博客 2026-07-01、M* 2606.12688、Cornfigurator 2512.14098、LongCat | 三级流水线拓扑、`LatencyWaterfall`（并发 1/4/6）、副本数与 RTF | P1 | B3 | 未写 |
| 8 系统 | 3 | `mm-encoder-placement` | 训练时编码器有四种放法：放进 stage 0 让首段过载、复制到每张卡重复计算、独立 GPU 组要跨组传输、塞进流水线气泡受气泡容量限制 | DistTrain 2408.04275、Optimus 2408.03505、BigMac 2605.25451、异构并行 2605.27678、Seed1.5-VL §5.1、K2.5 §4.5.1 | 四种布局时间线、复用 `k3/PpTimeline`、训练系统谱系流程图 | P1 | B3 | 未写 |
| 8 系统 | 4 | `mm-load-balance` | 多模态让每个 micro-batch 的计算量都不同：DP 间 LPT 均衡、micro-batch 重排与数据管线 | Seed1.5-VL §5.1.2、DistTrain §5.2–5.3、OrchMLLM 2503.23830、MegaScale-Omni 2605.08962、Entrain 2605.27918、MegaScale-Data 2504.09844 | `LptDemo`（贪心 vs 随机）、预处理与计算重叠时间线 | P1 | B3 | 未写 |
| 9 生成与动作 | 0 | `mm-diffusion-basics` | 给 LLM 开发者的扩散最小集：从 DDPM 的噪声预测到 rectified flow 的速度场，以及生成质量怎么量 | DDPM 2006.11239、Flow Matching 2210.02747、Rectified Flow 2209.03003、SD3 2403.03206、CFG 2207.12598、FID / GenEval 原文（需补调研） | ε/x/v 向量关系、分辨率 shift 曲线 | P1 | B1 | 未写 |
| 9 生成与动作 | 1 | `mm-gen-tokenizer` | 生成用的离散视觉 token 要能解码回像素：LFQ、FSQ、IBQ 怎样把码本做大而不坍缩，统一 tokenizer 怎样兼顾语义 | VQGAN 2012.09841、MAGVIT-v2 2310.05737、IBQ 2412.02692、TiTok 2406.07550、LlamaGen 2406.06525、UniTok 2502.20321、TokenFlow 2412.03069 | `QuantGeometry`（四种量化）、统一 tokenizer 五种做法对照 | P1 | B4 | 未写 |
| 9 生成与动作 | 2 | `mm-gen-latent` | 重建分数不决定生成质量：连续 latent 的压缩倍数、通道数与语义对齐 | LDM 2112.10752、DC-AE 2410.10733、VA-VAE 2501.01423、REPA 2410.06940、RAE 2510.11690、JiT 2511.13720、Qwen-Image-VAE-2.0 2605.13565 | 重建-生成权衡散点（VA-VAE 表 2） | P1 | B4 | 未写 |
| 9 生成与动作 | 3 | `mm-dit` | DiT 与 MMDiT：一张图在扩散 Transformer 里是多少 token、每步多少 FLOPs，文本和参考图从哪进 | DiT 2212.09748、SD3、Qwen-Image 2508.02324 + HF config、flux/flux2 代码、Z-Image 2511.22699、InstructPix2Pix 2211.09800、FLUX.1 Kontext 2506.15742 | 三种文本注入块图、参考图三条路、理解侧/DiT/视频 DiT token 数对照 | P1 | B4 | 未写 |
| 9 生成与动作 | 4 | `mm-video-gen` | 视频生成的 token 账：因果 3D VAE、时空 patch 与百万级序列的上下文并行 | Wan 2503.20314 §4.3 + configs、HunyuanVideo 2412.03603、Diffusion Forcing 2407.01392、Self Forcing 2506.08009、MAGI-1 2505.13211 | 3D VAE 尺寸流水、注意力占比曲线 | P2 | B4 | 未写 |
| 9 生成与动作 | 5 | `mm-ar-image-gen` | 自回归画图有三条路：raster 逐 token、next-scale 与连续 token 的 diffusion loss，和扩散的差别在串行步数与每步的瓶颈 | LlamaGen、VAR 2404.02905 + 代码、MAR 2406.11838、Infinity 2412.04431、Chameleon 2405.09818、Emu3.5 2510.26583 | 三条路生成顺序网格、串行步数 × 每步工作量 | P1 | B4 | 未写 |
| 9 生成与动作 | 6 | `mm-diffusion-in-llm` | LLM 内嵌扩散：混合损失、图内双向掩码与 MoT 参数分流 | Transfusion 2408.11039、BAGEL 2505.14683 + 代码、HunyuanImage 3.0 2509.23951、Show-o2 2506.15564、JanusFlow 2411.07975 | `AttnMaskGrid`（三家并排）、BAGEL 序列布局 | P1 | B4 | 未写 |
| 9 生成与动作 | 7 | `mm-flow-grpo` | GRPO 用到扩散模型：Flow-GRPO 把确定性 ODE 换成保边缘分布的 SDE 来得到随机策略 | Flow-GRPO 2505.05470、DanceGRPO 2505.07818、MixGRPO 2507.21802、SRPO 2509.06942、X-Omni 2507.22058 | ODE 与 SDE 轨迹对照 | P2（短篇） | B4 | 未写 |
| 9 生成与动作 | 8 | `mm-vla-actions` | 动作也是一种输出模态：分箱 token、DCT + BPE 压缩与 flow matching 动作专家 | RT-2 2307.15818、OpenVLA 2406.09246、FAST 2501.09747、π0 2410.24164 + openpi、π0.5 2504.16054、KI 2505.23705、π0.7 2604.15483、RTC 2506.07339 | π0 三块注意力掩码与 KV 复用、1 秒动作 chunk 三种 token 化长度 | P2 | B4 | 未写 |
| 9 生成与动作 | 9 | `mm-unified-design-space` | 同时看图和画图的统一模型要做四个选择：视觉表征、生成头、参数共享与注意力掩码 | 统一模型综述 2505.02567、Janus 2410.13848、MetaQuery 2504.06256、BLIP3-o 2505.09568、Emu3.5、HunyuanImage 3.0、Manzano 2509.16197、UniSandbox 2511.20561、Synergy 2609.01607、SenseNova-U1 2605.12500、PixelUMM 2609.38597 | 设计空间网格（可点击）、2023–2026 谱系流程图 | P1 | B4 | 未写 |
| 10 全景 | 0 | `mm-landscape` | 多模态模型的五个设计维度：2026-10 各家怎么选 | survey landscape-2026 §1/§4/§8；Qwen3-VL、K2.5、K3、V4.1、Gemma 4、GLM-4.1V/5V-Turbo、InternVL3.5 报告；Qwen3.5/3.8、GLM-5.3-Flash config | 模型谱系流程图（边标改动）、末尾五个维度总表 | P2 | B4 | 未写 |

### 0.3 第一批 12 篇，以及写作顺序

**第一批（B1）**：`mm-series-intro`、`mm-image-tokens`、`mm-image-cost`、`mm-native-resolution-vit`、`mm-audio-tokens`、`mm-connector`、`mm-input-sequence`、`mm-mrope`、`mm-sequence-loss-packing`、`mm-rvq-codec`、`mm-multicodebook-generation`、`mm-diffusion-basics`。

为什么是这 12 篇：
1. 它们是被引用最多的主场。图像 token 数公式和 ℓ 尺子后面 20 多篇要用；ViT FLOPs、算力比 R 与 llm 推理回顾框（KV 每 token 字节、chunked prefill）被融合、EPD、长视频、OCR 压缩、GUI、omni 延迟、训练系统引用；一条带图消息的序列构造被 packing、vLLM 链路、RL 引用；2D RoPE 推导、M-RoPE 频率分配与 PI / YaRN 回顾框被视频、训练阶段、DiT 和 Qwen 卫星复用；label 构造与 packing 被 loss 归一、负载均衡、RL 引用；VQ / RVQ 被语义 token 与生成 tokenizer 引用；多码本自回归被 omni 全章引用；flow matching 与生成指标被语音声码、VLA、DiT、Flow-GRPO 引用。
2. 资料最足。调研都标「充足 / 高」，论文、HF config、transformers 或 vLLM 源码都已读，关键数字（smart_resize 取整、KV 每 token 字节、SoundStream 80 bit）已经复算。例外是 `mm-input-sequence`：survey 没有覆盖 chat template，但要读的只有 transformers 的 processor、chat template 与 vLLM 文档，写前补一份 refs 即可。`mm-diffusion-basics` 新加的「生成质量怎么量」一节也要补读 FID 与 GenEval 原文。
3. 四条阅读路径的开头都在这一批，发出去当天就能连着读：VLM（image-tokens → native-resolution-vit → connector → input-sequence → mrope → sequence-loss-packing）、语音（audio-tokens → rvq-codec → multicodebook-generation）、系统（image-tokens → image-cost）、生成（diffusion-basics）。
4. 依赖闭合（`depcheck.py` 核对）：B1 只依赖 B1 内部与站内已发布文章；依赖未发布 llm 背景的四篇（image-cost、native-resolution-vit、mrope、sequence-loss-packing）自带回顾框。

**不进 B1 的**：首包延迟 `mm-omni-latency` 的总式要用 Talker 的 k / w、Depth Transformer 与声码器，主场分别在 thinker-talker 与 speech-detokenize，三篇一起放 B2；RL 需要 GRPO / DPO 回顾框和坐标篇，放 B3；视频需要 mrope 与 audio-tokens，放 B2。

**B1 内的写作顺序**：image-tokens → image-cost → native-resolution-vit → connector → input-sequence → mrope → sequence-loss-packing → audio-tokens → rvq-codec → multicodebook-generation → diffusion-basics → series-intro。入口篇最后写，当地图发；之后每批写完回填链接再发一次。和 B1 一起提交的共用组件见 §4。

**后续批次**：
- B2（16 篇）补齐 VLM 主线（编码器、融合、原生多模态、loss 归一、训练阶段、文本保持、评测）、视频的 token 与时间、语义 token、声码、Thinker–Talker 与首包延迟、vLLM 媒体链路与 EPD。
- B3（17 篇）是框 / 文档 / 界面、RL 与偏好对齐机制五篇（含幻觉）、视觉 token 压缩、时间线、全双工与语音 LLM 训练、omni 服务、训练系统两篇、数据篇。
- B4（14 篇）是长视频、视觉检索、RL 与 GUI agent 两篇谱系、生成章其余各篇、统一模型与全景两篇收尾。B4 内先写机制篇，最后写 `mm-unified-design-space` 与 `mm-landscape`：按 overview.md，谱系文要等机制篇写完，才能只链接、不重推。

### 0.4 依赖怎么处理

**每篇第一行的格式**：前置（只列本专栏与 llm 专栏的文章）｜站内相关（模型连载等，只给链接，不要求先读）｜并入的调研候选｜survey 的节。K3、V4、V4.1 连载一律放「站内相关」：知识篇是底，模型连载是它的实例，方向不能反。`DepDag` 和 `depcheck.py` 只读「前置」一列。

**专栏内部（`depcheck.py` 按前置 × 章序 × 批次核对过）**：
- 没有向后的前置，也没有早发篇依赖晚发篇。原来唯一的向后前置 `mm-speech-detokenize` → `mm-diffusion-basics` 降为指针：detokenize 的 OT-CFM 框只摆 $\mathcal L_\text{CFM}$ 的结论和步数，不推导。
- 「回顾框放在某篇」也算前置：用到框里内容的文章，要么把该篇列为前置，要么在阅读路径里写「只读回顾框」。
- 向后的「指针」只是一句话加链接，不是前置：`mm-input-sequence` 说多图的位置号在 `mm-mrope`；`mm-connector` 的 ViR 一节指向 `mm-visual-token-compression`；`mm-encoder-blind-spots` 提到 DeepStack 取多层（第 2 章 `mm-fusion-entry`）；`mm-fusion-entry` 说 early fusion 的定义在本章末篇；`mm-training-stages` 说长 CoT 冷启动数据怎么造在 `mm-rl-recipes`；`mm-doc-parsing` 的「MTP 三义」指向第 7 章（该篇 B1 已发布）；`mm-gui-agent-step` 说训练配方在 `mm-gui-agent-training`；`mm-rl-visual-rewards` 与 `mm-text-speech-timeline` 指向 `mm-video-time`；`mm-speech-detokenize` 指向 `mm-diffusion-basics`；`mm-omni-latency` 的 PD 分离一句指向 `mm-epd`；`mm-omni-serving` 的三池匹配式加框后指向 `mm-epd`；`mm-load-balance` 提到长视频序列并行（B4 发布后补链接）；`mm-speech-lm-training` 指向 `mm-full-duplex`、`mm-keep-text`。

**依赖未发布的 llm 背景**：发布稿里不许出现 `drafts/` 路径。前置写成计划中的 llm 篇编号并标「未发布」，正文先放一个加框回顾，llm 篇发布后换成链接。每个回顾框全专栏只放一处，其他篇链到那一处。

| 计划中的 llm 篇 | 现有调研笔记 | 回顾框放在哪一篇、写什么 | 其他用到的篇 |
|---|---|---|---|
| `llm-inference-compute` | `drafts/llm-perf/refs/inference-compute.md` | `mm-image-cost`：KV 每 token 字节 $2\cdot L\cdot n_\text{kv}\cdot d_h\cdot b$（vLLM §3 的 800 KB 例子）、chunked prefill、decode 的算术强度，各一段 | fusion-entry、epd、visual-text-compression、long-streaming-video、gui-agent-step、vllm-media-path、thinker-talker、omni-latency、ar-image-gen（roofline 一段） |
| `llm-rope` | `drafts/llm-arch/refs/positional-encoding.md` | 两个框：`mm-native-resolution-vit` 放 1D RoPE 的相对性（$q_m \cdot k_n$ 只依赖 $m-n$）与频率 $\theta_j=b^{-2j/d}$；`mm-mrope` 放 PI 与 YaRN 按频率决定插值多少（YaRN Eq. 7 的 $(g,h)$ 记号） | mrope、video-time、dit（1D 框）；training-stages、long-streaming-video（PI / YaRN 框） |
| `llm-flash-attention` | `drafts/llm-perf/refs/flash-attention.md` | `mm-native-resolution-vit`：varlen 注意力与 `cu_seqlens` | sequence-loss-packing、visual-token-compression |
| `llm-packing-loss` | 暂无 | 两个框：`mm-sequence-loss-packing` 放一维 packing（padding 效率 η、块对角掩码）与 SFT 的回合掩码；`mm-loss-normalization` 放梯度累积与 DP 下 loss 分母必须用全局 token 数（HF 2024-10 修复） | load-balance、thinking-with-images |
| `llm-grpo` | 暂无 | `mm-rl-question-filtering`：组内 advantage $A_i=(r_i-\mathrm{mean}(r))/\mathrm{std}(r)$、零优势概率 $P_0=p^G+(1-p)^G$ 与 Bernoulli 方差 $p(1-p)$ | RL 章其余各篇、mm-flow-grpo、mm-gui-agent-training |
| `llm-dpo` | 暂无 | `mm-hallucination`：DPO 损失与隐式奖励 $\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ | rl-recipes（MPO）、rl-cot-less-seeing |
| `llm-pd-disaggregation` | `drafts/llm-perf/refs/partial-pd-disaggregation.md` | `mm-epd`：PD 分离一段话与 KV 传输 | omni-latency、omni-serving（都只是指针） |
| `llm-scaling-law` | `drafts/llm-arch/refs/scaling-laws.md` | `mm-native-multimodal`：$L=E+A/N^\alpha+B/D^\beta$ 与 $C\approx 6ND$ | speech-lm-training（指针） |
| `llm-norm-residual` | `drafts/llm-arch/refs/norm-residual.md` | `mm-ar-image-gen`：QK-Norm 与 z-loss 的作用 | mm-unified-design-space |
| `llm-moe` | `drafts/llm-arch/refs/moe-generic.md` | 不放框，暂链已发布的 `deepseek-v4-05-moe` 路由一节 | mm-fusion-entry、mm-thinker-talker |
| `llm-speculative-decoding` | `drafts/llm-perf/refs/partial-speculative-decoding.md` | 不放框，暂链 `deepseek-v41-06-dspark` 折叠块里的接受规则、`kimi-k3-06` 与 `deepseek-v4-06` 的 MTP 一节 | mm-multicodebook-generation、mm-doc-parsing、mm-thinker-talker（RelayS2S 的投机前缀） |

建议「大模型笔记」先补 `llm-rope` 与 `llm-inference-compute`（B1 的 image-cost、native-resolution-vit、mrope 直接依赖它们），B2 前补 `llm-packing-loss`，B3 前补 `llm-grpo` 与 `llm-dpo`。补上之前沿用回顾框。

**`llm-series-intro` 目前是 `draft: true` 的占位稿**。入口篇不把它列为前置；正文改为列出默认读者已读的 5 篇已发布 llm 文章：`llm-parallel-overview`、`llm-pipeline-1f1b`、`llm-dp-zero`、`llm-memory-ledger`、`llm-serving-cache`。

### 0.5 全专栏的标注约定、术语与「config 字段卡片」

- 标注四种来源（入口篇统一声明，移植自 case-anchored）：「config 可见」「只在代码里可见」「我算的」「这是我的解读」。后两者对应 post-style 的「自己补的推理」。
- 「本篇用到的 config 字段」卡片（共用组件 `mm/ConfigCard`）只在账本类文章用：`mm-image-tokens`、`mm-image-cost`、`mm-audio-tokens`、`mm-omni-latency`。卡片只列字段和数值，每个字段标来源。
- 章内尽量沿用同一个例子模型，让数字能串起来：第 1、2 章的图像用 Qwen3-VL-8B（MoE 比值用 235B-A22B），音频与 omni 用 Qwen3-Omni-30B-A3B。但不把整章绑在一个模型上：机制推导保留变量，例子模型只代入数字；例子模型缺某个特性时，在节首声明换用哪个模型。
- 模型特有的细节只写一处：同一个 Qwen 数字（例如 Qwen3-Omni 代码里每秒 13 个时间 ID 与论文 12.5 Hz 的出入）在全专栏只完整写一次，其他篇用变量加链接。Qwen 怎么一代代改接法的叙事、DeepStack 为什么加上又删掉、源码单步跟踪归卫星连载（§3），知识篇不写。
- 术语全专栏统一，图里的标签与正文一致：
  - 写 M-RoPE；MRoPE-I、Interleaved-MRoPE 只作论文或配置里的专名。写 TMRoPE，不写 TM-RoPE。
  - 「视觉 token 的注意力占比（attention mass）」，不写「注意力质量」。
  - 「压缩发生的位置」，不写「落点」；「token 数预先确定的压缩（placeholder 数先定）」，不写「定额压缩 / 定额剪枝」。
  - 「flow matching 生成 mel 再过声码器」，不写「声码链」。
  - 专栏的横向切分统一叫「五个设计维度」：编码器、连接器、LLM 侧位置编码、时间编码、输出端；系统问题单独成第 8 章，不算第六个维度。不写「五样东西」「五个格子」。

### 0.6 每章的固定问题与章首地图框

每章第一篇（按阅读顺序）开头放一个「本章地图 + 本章固定问题」框，章内每篇都回答这组问题（移植自 pipeline 的章内入口写法）。第 1 章的入口篇是全专栏地图，所以第 1 章的地图框放在 `mm-image-tokens`；第 8 章先讲服务、再讲训练，地图框放在 `mm-vllm-media-path`；第 10 章只有一篇谱系文，固定问题写在该篇里。

| 章 | 地图框所在篇 | 固定问题 |
|---|---|---|
| 1 图像和声音变成 token | mm-image-tokens | 一张 1080p 截图 / 一秒音频在这一步变成多少 patch、多少 token；这一步丢掉了什么（分辨率、位置、小字）；对应 config 或 processor 的哪个字段；各家怎么选 |
| 2 接进 LLM | mm-connector | LLM 侧多了哪些参数；每个视觉 token 在 LLM 里花多少 FLOPs、占多少 KV、拿到什么位置号；文本 token 的行为有没有被改变；主流选哪种、证据是什么 |
| 3 训练与评测 | mm-sequence-loss-packing | 这一段冻谁、训谁；loss 落在哪些 token 上、权重多少；数字的口径（条目还是 token、含不含图像 token）；文本能力用什么指标验证；分数的随机基线与不看图基线是多少 |
| 4 视频 | mm-video-tokens | 每秒视频进 LLM 多少 token；时间信息存在哪（位置号、文本，还是都不存）；省 token 的代价落在哪个能力上；上下文和 KV 卡在哪 |
| 5 框、文档与界面 | mm-coordinates | 输出写成什么 token 序列；一个输出单元（框、页、动作、检索向量）占多少 token 或字节；量化或识别误差多大；怎么评，分数跨版本能不能比 |
| 6 偏好对齐与强化学习 | mm-rl-question-filtering | 和文本 RL / 文本 DPO 相比新增了什么问题；用哪个公式量化它；会怎样被钻空子或失效；各家配方怎么处理 |
| 7 语音输出与实时对话 | mm-rvq-codec | 每秒多少帧、多少 bit；token 里装的是内容还是音色；生成一秒语音主干跑几步；这一段在首包延迟里占多少毫秒；训练时各类 token 的 loss 权重多少 |
| 8 系统 | mm-vllm-media-path | 等待发生在哪一段；每张图（每秒音频）的 FLOPs、KV 与传输字节；多花的卡或显存换来什么；vLLM、SGLang、Megatron、vLLM-Omni 里怎么实现 |
| 9 生成与动作 | mm-diffusion-basics | 生成一张图（一段动作）要多少 token、多少步；训练目标是什么；和 LLM 主干共享什么；推理每步多少 FLOPs、能复用哪些 KV；怎么评、分数能不能横向比 |
| 10 全景 | mm-landscape（篇内） | 每个设计维度上主流选什么、分歧在哪、对 token / FLOPs 账的影响、代表模型、机制在哪篇讲 |

### 0.7 阅读路径（写进入口篇，按目标分色）

除第 1 条外，每条路径都用 `depcheck.py` 按前置核对过：路径里每篇的前置都排在它前面。括号里的「只读某节」表示只需要那一节的加框结论，这样的篇不再要求它自己的前置。

1. **一小时速览**（移植自 case-anchored）：series-intro → image-tokens → audio-tokens → mrope → thinker-talker → unified-design-space。这是跳读路径，不满足前置，`DepDag` 不给它上色。B4 发布前这条路径止于 thinker-talker。
2. **只关心 VLM（图像理解）**：series-intro → image-tokens → image-cost → native-resolution-vit → contrastive-encoder → encoder-blind-spots → connector → input-sequence → fusion-entry → mrope → native-multimodal → sequence-loss-packing → loss-normalization → training-stages → keep-text → vlm-data → vlm-eval → coordinates → video-tokens（只读计数公式）→ visual-token-compression。再按需：视频 video-tokens → audio-tokens（只读帧率一节）→ video-time → long-streaming-video；文档 doc-parsing → visual-text-compression；幻觉 hallucination。
3. **只关心语音与 omni**：series-intro → image-tokens（只读 ℓ 一节）→ image-cost（只读 llm 推理回顾框）→ audio-tokens → rvq-codec → speech-semantic-tokens → multicodebook-generation → speech-detokenize → thinker-talker → omni-latency → text-speech-timeline → full-duplex → speech-lm-training → omni-serving。选读 TMRoPE：connector（只读合并一节）→ native-resolution-vit（只读 RoPE 回顾框）→ input-sequence → mrope → video-tokens → video-time（只读 TMRoPE 一节）。生成 mel 的 flow matching 想看完整推导再读 diffusion-basics。
4. **只关心系统**：series-intro → image-tokens → image-cost → connector（只读合并算子一节）→ input-sequence → fusion-entry（只读 DeepStack 与双向注意力两节）→ video-tokens（只读计数公式）→ vllm-media-path → epd → native-resolution-vit（只读 varlen 回顾框）→ mrope（只读三轴位置号一节）→ sequence-loss-packing → loss-normalization → encoder-placement → load-balance。做 omni 服务再加 audio-tokens → rvq-codec（只读码率一节）→ multicodebook-generation → speech-detokenize → thinker-talker → omni-latency → omni-serving。
5. **只关心偏好对齐与多模态 RL**：series-intro → image-tokens → image-cost（只读 llm 推理回顾框）→ connector → input-sequence → native-resolution-vit（只读 varlen 回顾框）→ mrope（只读三轴位置号一节）→ sequence-loss-packing（只读 label 构造一节）→ vlm-eval → coordinates → rl-question-filtering → rl-visual-rewards → hallucination → video-tokens → rl-cot-less-seeing → thinking-with-images → training-stages（只读「预训练之后」一节）→ rl-recipes → gui-agent-step → gui-agent-training。地图在 rl-question-filtering 的章首框，rl-recipes 与 gui-agent-training 是收尾谱系，不当入口。
6. **只关心生成与统一模型**：series-intro → image-tokens → image-cost → native-resolution-vit → contrastive-encoder → connector → input-sequence → fusion-entry（只读模态专家一节）→ mrope → native-multimodal → rvq-codec（只读 VQ 一节）→ multicodebook-generation（只读 pattern 记号一节）→ diffusion-basics → gen-tokenizer → gen-latent → dit → video-gen → ar-image-gen → diffusion-in-llm → rl-question-filtering（只读 GRPO 回顾框）→ flow-grpo → coordinates（只读量化误差一节）→ vla-actions → unified-design-space。
7. **只关心文档、OCR、检索与 GUI agent**：image-tokens → image-cost（只读 llm 推理回顾框）→ native-resolution-vit → contrastive-encoder → encoder-blind-spots → coordinates → vlm-data（只读文本密集图与坐标数据一节）→ doc-parsing → visual-text-compression → vlm-eval（只读构造与随机基线）→ visual-retrieval → gui-agent-step → rl-question-filtering（只读 GRPO 回顾框）→ connector → input-sequence → sequence-loss-packing（只读 label 构造一节）→ thinking-with-images → gui-agent-training。

## 1. 每篇要点（按章拆分）

每篇第一行是：前置｜站内相关｜并入的调研候选｜对应 survey 的节。前置只列本专栏与 llm 专栏里必须先读的文章；站内相关只给链接；向后的指针不算前置。

  - [`plan/ch01-tokens.md`](plan/ch01-tokens.md)：第 1 章 图像和声音变成 token
  - [`plan/ch02-into-llm.md`](plan/ch02-into-llm.md)：第 2 章 接进 LLM
  - [`plan/ch03-training-eval.md`](plan/ch03-training-eval.md)：第 3 章 训练与评测
  - [`plan/ch04-video.md`](plan/ch04-video.md)：第 4 章 视频
  - [`plan/ch05-boxes-docs-gui.md`](plan/ch05-boxes-docs-gui.md)：第 5 章 框、文档与界面
  - [`plan/ch06-rl.md`](plan/ch06-rl.md)：第 6 章 偏好对齐与强化学习
  - [`plan/ch07-speech.md`](plan/ch07-speech.md)：第 7 章 语音输出与实时对话
  - [`plan/ch08-systems.md`](plan/ch08-systems.md)：第 8 章 系统
  - [`plan/ch09-generation.md`](plan/ch09-generation.md)：第 9 章 生成与动作
  - [`plan/ch10-landscape.md`](plan/ch10-landscape.md)：第 10 章 全景

## 2. 去重与主场表

每个主题只有一个主场；其他篇用一句话加链接，或用加框结论摆出公式后链接，不重推。前八行是任务指定必须去重的重叠主题；「llm†」表示主场是计划中的 llm 篇，发布前回顾框放在括号里的那篇。

| 主题 | 主场 | 其他文章怎么引用 |
|---|---|---|
| 图像 token 数公式（ℓ = p·s、resize 规则、1080p 对照） | `mm-image-tokens` | input-sequence 用 N 展开 placeholder；video-tokens 加框摆出后只加时间维；connector 只讲合并算子；dit 把 ℓ 换成 f·p 做一句对照；audio-tokens 用帧率做类比；intro、landscape 只给结论 |
| 多码本生成顺序（展平、并行与 delay、首层 AR 加其余 NAR、Depth Transformer；Moshi 的 80(1 + τ) 推导） | `mm-multicodebook-generation` | thinker-talker、omni-latency、full-duplex 只用「主干每帧一步 + 残差码本 K − 1 步」的结论；full-duplex 写 160 ms 时注明推导在这里；ar-image-gen 做「粗到细」对照；speech-lm-training 只讲各码本的 loss 权重 |
| TMRoPE 与时间编码（含 Qwen3.5-Omni 的文本时间戳叠加） | `mm-video-time` | mrope 只讲三轴拆分与频率分配；audio-tokens 只记每个时间 ID 多少毫秒与 Qwen3-Omni 的帧率出入；text-speech-timeline、thinker-talker 只链接 |
| EPD 分离（E→P / P→D 字节比、三池匹配式） | `mm-epd` | V4.1 第 8 篇只有一句，只链接；vllm-media-path 提一句；omni-serving 把三池匹配式加框后链接；全专栏不许写「部署见 V4.1 第 8 篇」 |
| OCR / 文档 / 自然图像 grounding 数据 | `mm-vlm-data` 的「文本密集图与坐标数据」一节 | doc-parsing 只保留「MinerU2.5-Pro 只改数据就涨分」；coordinates 只讲格式；GUI 截图的 grounding 与轨迹数据另有主场（见下） |
| packing 与 loss mask | 多模态部分（图像位置 IGNORE_INDEX、ViT crop 与 LLM token 的二维装箱、ViT 侧第二套 `cu_seqlens`、M-RoPE 按样本重置、message tree）：`mm-sequence-loss-packing`；一维 packing 与 SFT 回合掩码：llm†（`llm-packing-loss`，框在 sequence-loss-packing） | load-balance、thinking-with-images（观察 token 掩码）、training-stages 只链接 |
| loss 归一 | α 族与任务梯度份额：`mm-loss-normalization`；梯度累积与 DP 下的全局分母：llm†（`llm-packing-loss`，框在 loss-normalization） | load-balance 说明「重排不改结果」以全局归一为前提并链接；speech-lm-training 用梯度份额式算码本权重 |
| flow matching（ε / x / v、rectified flow、shift、CFG） | `mm-diffusion-basics` | speech-detokenize 放 OT-CFM 结论框；vla-actions 只讲动作专家的掩码与 KV 复用；dit 只讲网络结构与 token / FLOPs；flow-grpo 只讲 ODE → SDE |
| early fusion / 原生多模态的定义（四种意思、encoder-free、NMM scaling law） | `mm-native-multimodal` | fusion-entry 开头排除混淆并指向它；training-stages、keep-text 链接；ar-image-gen 只补全离散路线的训练稳定性；unified-design-space 不重新定义 |
| 推理侧输入序列构造（chat template、placeholder 展开、`masked_scatter`、多图编号与每图预算） | `mm-input-sequence` | sequence-loss-packing 只讲训练 label；vllm-media-path 只讲引擎侧缓存、哈希与调度；mrope 讲多图的位置号；video-tokens 讲视频的总像素预算 |
| ViT FLOPs、编码器 / LLM 算力比 R（含端侧小 LLM） | `mm-image-cost` | native-resolution-vit 只讲窗口注意力的结构；image-tokens 留一句「token 少不等于省」；landscape 引用 R 的数值表与端侧档 |
| KV 每 token 字节、chunked prefill、decode 的算术强度 | llm†（`llm-inference-compute`，框在 image-cost） | image-cost 只代入多模态数字（含混合主干只数全注意力层）；fusion-entry、epd、visual-text-compression、long-streaming-video、gui-agent-step 代入数字；vllm-media-path 只讲图像 placeholder 怎样跨 chunk 切；thinker-talker、omni-latency 只用 chunked prefill 的结论；ar-image-gen 用算术强度做 roofline 对接 |
| 1D RoPE 回顾、多轴 RoPE 推导（2D 相对性） | 回顾框：llm†（`llm-rope`，框在 native-resolution-vit）；2D 推导：`mm-native-resolution-vit` | mrope 扩到三轴；video-time 只算时间轴；dit 的轴拆分只引用 |
| PI / YaRN（长度外推按频率插值） | llm†（`llm-rope`，框在 mrope） | training-stages 的长上下文段（V2PE 对照 PI）、long-streaming-video（YaRN 到 1M）链接 |
| M-RoPE 三轴与频率分配、多图的位置号、主干只有部分层有 RoPE 或没有 RoPE 时的位置 | `mm-mrope` | video-time 复用 `FreqBands` 只算时间轴；connector、landscape 一句话；Qwen 卫星只写 Qwen 各代 config 的差异并链接 |
| DeepStack | `mm-fusion-entry` | encoder-blind-spots 的「取哪一层」一句话；epd 的字节账用 $n_\text{ds}$；landscape 一句话 |
| 图内双向注意力（Gemma 3、NEO）及其在线性注意力层里的限制 | `mm-fusion-entry` | vllm-media-path 只讲它对调度的约束；diffusion-in-llm 讲生成侧的图内双向 |
| MoT 与模态专家（visual expert、MoMa、MoT、与 MoE 的区别） | `mm-fusion-entry` 的「模态专家」一节 | native-multimodal 只提 NMM 里 MoE 学出模态专属权重；diffusion-in-llm（BAGEL）、vla-actions（π0 动作专家）、unified-design-space（参数共享轴）只链接；V4.1 的 `bias_vl` 只链 V4.1 第 7 篇 |
| Chameleon 式全离散训练稳定性（norm 增长、QK-Norm、z-loss） | `mm-ar-image-gen` | native-multimodal 只给定义；unified-design-space 只链接 |
| 「MTP」的三个意思 | Depth Transformer 补码本：`mm-multicodebook-generation`；OCR 一步多 token：`mm-doc-parsing`；预测未来 token 再当草稿：K3 第 6 篇、V4 第 6 篇（llm 投机解码篇发布后补链接） | 三处各写一句「和另外两个不是一回事」；入口篇的误解列表一条 |
| 向量量化基础（VQ、straight-through、commitment、码本坍缩、FSQ） | `mm-rvq-codec` | speech-semantic-tokens、gen-tokenizer 只讲各自新增的 FSQ 用法、LFQ、IBQ、语义蒸馏 |
| 统一 tokenizer 的五种做法 | `mm-gen-tokenizer` | unified-design-space 的表征轴只链接 |
| 音频编码器从哪来（含 USM Conformer、无编码器的原始波形投影） | `mm-audio-tokens` | thinker-talker 的谱系图只标「从零训编码器」的趋势；native-multimodal 的 Gemma 4 12B 一句话 |
| Qwen3-Omni 帧率的论文值与代码值出入（12.5 Hz vs 每秒 13 个） | `mm-audio-tokens`（全专栏只完整写这一次） | intro、video-time 用变量 $f_\text{LLM}$ 加链接；卫星 `qwen3-omni` 01 补源码跟踪，数字链回 |
| 视觉编码器从哪来、要多大（五条初始化路线） | `mm-landscape` 编码器维度 | encoder-blind-spots 只讲「换训练目标」这一条 |
| 坐标约定（绝对像素 vs 0–1000、Gemini y 在前） | `mm-coordinates` | gui-agent-step、rl-visual-rewards、vla-actions（分箱）只引用 |
| 时序定位的输出格式与指标 | `mm-video-time` | rl-visual-rewards 只写 tIoU 奖励 |
| 随机基线、不看图可答、单帧可答、数据污染 | `mm-vlm-eval` | rl-question-filtering 的「删掉不看图也能答的题」引用度量；hallucination 引用 POPE 的 0.667；vlm-data 的 SSCD 去重链接；video-tokens 一句话 |
| 幻觉的来源、度量（yes 比例、HallusionBench 一致性指标）与偏好对齐（Fact-RLHF、DDPO、RLAIF-V、POVID、mDPO、MPO） | `mm-hallucination` | vlm-eval 的速查表列 HallusionBench 规模并链接；rl-cot-less-seeing 链「DPO 可以不看图」；rl-recipes 只写 MPO 在 Cascade RL 里的位置；gui-agent-training 的反思 DPO 链 DPO 框 |
| DPO 回顾框 | llm†（`llm-dpo`，框在 hallucination） | rl-recipes、gui-agent-training 链接 |
| 视觉 token 剪枝（算法、批评、引擎只接受 token 数预先确定的压缩；图像与视频共用） | `mm-visual-token-compression` | connector 的 ViR 一节、vllm-media-path 只链接 |
| 视频请求的解码与预处理开销 | `mm-vllm-media-path` | visual-token-compression、epd 只链接 |
| 多模态前缀缓存（extra key、pad 值碰撞、位置无关 KV 复用） | `mm-vllm-media-path` | fusion-entry 一句；llm-serving-cache 是背景 |
| 单路首包延迟分解与 RTF 定义（每帧 80 ms 预算） | `mm-omni-latency` | speech-detokenize 只讲声码端的最小延迟；full-duplex 只讲反应延迟下界；Qwen 卫星只引用 |
| omni 服务的并发、副本与 RTF 随并发的变化（Qwen3-Omni Table 2 并发行、vLLM-Omni 博客） | `mm-omni-serving` | omni-latency 只给单并发的数 |
| Moshi | 双流结构、17 条流、全双工数据：`mm-full-duplex` | RQ-Transformer、acoustic delay 与 80(1 + τ) 在 multicodebook-generation；PAD / EPAD 在 text-speech-timeline；损失权重在 speech-lm-training；不写成模型拆解 |
| 语音 LLM 的训练（交错预训练、模态配比、多码本损失权重、数据规模、Talker 训练、文本是否退化）与语音问答 / 音频理解的评测 | `mm-speech-lm-training` | full-duplex 只讲全双工数据；thinker-talker 只讲结构；keep-text 提供证明标准 |
| TTS / 语音输出质量指标（ASR 回转写 WER、UTMOS、SIM） | `mm-speech-detokenize` | speech-lm-training 链接 |
| 图像生成指标（FID、rFID vs gFID、GenEval） | `mm-diffusion-basics` | gen-latent、gen-tokenizer、ar-image-gen、diffusion-in-llm、unified-design-space 引用 |
| GRPO 组内 advantage 与零优势概率 | llm†（`llm-grpo`，框在 rl-question-filtering） | RL 章其余各篇、flow-grpo、gui-agent-training 链接；正文只放 VLM 论文的过滤窗口 |
| 视频 RL（T-GRPO、打乱帧对照、时间线索奖励） | `mm-rl-cot-less-seeing` 的视频一节 | thinking-with-images 只写按需取帧的工具形态；video-time 不再收 RL |
| 多任务奖励尺度对齐（RaaS、共享 critic） | `mm-rl-visual-rewards` | rl-recipes 只在谱系边上写课程与分域 |
| 长 CoT 冷启动数据怎么造（Vision-R1、R1-OneVision、Open Vision Reasoner、OpenMMReasoner、MMR1） | `mm-rl-recipes` 的「冷启动」一节 | training-stages 的「预训练之后」一节只讲阶段形态并指向这里 |
| 后训练的阶段形态（SFT、长 CoT 冷启动、纯文本蒸馏） | `mm-training-stages` | rl-recipes、keep-text 链接 |
| 长上下文多模态训练（长度课程、回放、Eagle 2.5 采样、V2PE vs PI） | `mm-training-stages` 的「长上下文段」一节 | long-streaming-video 只讲视频序列并行与流式有界 KV；keep-text 的回放比例链接 |
| GUI agent 的训练配方（GUI grounding 数据、分阶段训练、ActRe 与反思、多轮 RL、合成任务与大规模环境） | `mm-gui-agent-training` | thinking-with-images 只保留观察 token 的 MDP 机制；gui-agent-step 只放指针；vlm-data 指向这里 |
| GUI agent 的 prompt injection | `mm-gui-agent-step` 的一节 | thinker-talker 的「解耦后可插安全过滤」互链 |
| RL 系统账（带图 rollout、ViT 重算、按视觉 token 装箱） | `mm-rl-recipes` 末尾「框架怎么表达」 | K3 第 10 篇的 co-located RL 只链接 |
| 编码器放置、训练系统谱系 | `mm-encoder-placement` | V4.1 第 8 篇「编码器移出参数树」、K3 第 8 篇「ViT 塞进气泡」只链接 |
| 负载均衡与数据管线 | `mm-load-balance` | V4.1 第 8 篇的 ρ 条件只链接 |
| 对比训练的通信隐藏 | V4.1 第 8 篇（已发布） | contrastive-encoder 只链接，不复述 |
| 长视频序列并行与流式 | `mm-long-streaming-video` | video-gen 的 2D CP 只做对照；背景链 llm-parallel-overview；K3 动态 CP 只链 K3 第 7、8 篇 |
| 参考图怎么进生成模型（通道拼接、序列拼接 + RoPE 偏移、多参考图 KV 复用） | `mm-dit` | unified-design-space 只链接 |
| 图像生成的推理账 | AR、next-scale、并行揭开、DiDA、扩散与 roofline 对接：`mm-ar-image-gen`；内嵌扩散与复用文本前缀 KV：`mm-diffusion-in-llm` | unified-design-space 只引用 |
| 理解与生成是否互相促进（受控实验）、像素空间统一路线 | `mm-unified-design-space` | gen-latent 的 JiT 一句话指过去 |
| 多模态检索（单向量 embedding、多向量 late interaction、OCR 后检索的取舍） | `mm-visual-retrieval`（有条件） | contrastive-encoder、visual-text-compression 一句话指过去 |
| 多语言 OCR 与压缩比随语言的变化 | 多语言 OCR：`mm-doc-parsing`；ρ 随语言变：`mm-visual-text-compression`；CJK 字号换算：`mm-encoder-blind-spots` | vlm-data 一句话 |
| 2025H2–2026 各设计维度的进展 | `mm-landscape` | 入口篇只放每个维度一行的收敛快照 |
| 闭源 API 的图像计费规则 | `mm-image-tokens` | landscape、ar-image-gen（Gemini 图像输出计费）只引用；gui-agent-step 只写 computer use 的截图上限与缩放约定 |
| 模型特有选择（Qwen 的层号、Talker 单步跟踪、DeepStack 加删的原因） | 卫星连载（§3） | 知识篇只在 `ConfigCard` 或正文里代入数字，标来源 |

## 3. 卫星模型拆解连载

写法与 K3、V4.1 连载相同：每篇对应报告的一节，开头放总图并高亮本篇模块，只写这个模型自己的改动。机制推导一律链接本专栏的知识篇，卫星里一句话带过。开写门槛统一为两条：(1) 报告、权重、config / 代码三样齐全，缺一样就不开或单独开一个系列；(2) 本专栏对应的知识篇已发布，这样卫星里每个机制都只需要一句话加链接。

### 3.1 Qwen3-Omni 模型结构（确定开，3 篇，series slug 建议 `qwen3-omni`，放在本专栏 B3 之后）

- 理由：Qwen3-Omni 是本专栏语音章的主例，报告（arXiv 2509.17765）、权重、transformers 代码（`qwen3_omni_moe`）、config 都齐；它是 Thinker–Talker + Depth Transformer（「MTP 模块」）+ 因果 ConvNet 声码器这套范式的代表实现。资料同样齐全的开源 omni 还有 Qwen2.5-Omni、LongCat-Flash-Omni、MiniCPM-o 4.5。这些层号、码本数、`chunked_decode` 参数是 Qwen 自己的选择，放进知识篇会越界，需要一个连载来收。候选 OM#6（transformers 单步跟踪 Talker）与 LS#1 的 Qwen3-Omni 部分归这里。
- 开写时间：B3 之后。02 篇要对照 vLLM-Omni 的实测，对应的知识篇 `mm-omni-serving` 在 B3。
- 篇目：
  - 00 总览：一条语音请求在 AuT、Thinker、Talker、Depth Transformer、Code2Wav 之间走过的路。
  - 01 AuT 编码器与 TMRoPE 的具体取值：从 `_get_feat_extract_output_lengths` 与 `get_rope_index` 跟踪出每秒 13 个时间 ID 的来历（论文值与代码值的出入只链 `mm-audio-tokens`，不重写数字）。
  - 02 单步跟踪 Talker：输入构造（`accept_hidden_layer = 24`、共 48 层，文本用完后补 `tts_pad`）、Depth Transformer 补 15 个码本、Code2Wav 的 `chunked_decode`；附 vLLM-Omni 实测 TTFP（vLLM-Omni 博客 2026-07-01）与 Table 2 对照。
- Qwen3.5-Omni（arXiv 2604.15804）不进这个系列：它没有权重，不满足门槛 (1)；按站内先例（V4.1 单开 `deepseek-v41`，没有并进 `deepseek-v4`），新版本应单独成系列。它的要点（6.25 Hz AuT、ARIA、文本时间戳与 TMRoPE 叠加、混合注意力 Thinker / Talker）先作为例子写进 `mm-audio-tokens`、`mm-text-speech-timeline`、`mm-video-time`、`mm-omni-serving`；权重开源后再评估单开 `qwen35-omni`。
- 边界：RVQ、多码本自回归、速率账、首包延迟总式、全双工、三段流水线服务都在本专栏，连载只写 Qwen 的数字、层号、代码路径，并标「config / 代码可见」。

### 3.2 Qwen3-VL 到 Qwen3.5 / 3.8 的视觉通路（有条件，3–4 篇，series slug 建议 `qwen-vl`）

- 开写门槛：等 Qwen3.5 技术报告发布再开；报告不出就不开（移植自 pipeline 的门槛）。Qwen3.5 / 3.6 / 3.8 目前只有 model card、config、代码，关键结论（为什么删 DeepStack）只能写「原因未公开」，现在写会和知识篇大面积重复。候选 LS#0 与 VI#9（Qwen-VL 视频方案演化）归这里。
- 篇目：
  - 00 五个设计维度对照：Qwen2.5-VL → Qwen3-VL 换过一次 ViT（自研从零训的约 675M ViT、patch 14、窗口注意力、只有 4 层全局 → SigLIP2-So400m 续训的 Qwen3-ViT、patch 16，ℓ 从 28 变成 32；2502.13923 §2.1.1 Table 1、2511.21631 §2）；Qwen3-VL → 3.5 → 3.8 的 ViT 形状不变，LLM 侧的接法换了三次，config 为证。
  - 01 DeepStack 从加到删，以及 ViT 里两种位置编码为什么一起用（48×48 位置表插值与 2D RoPE；只适用于 Qwen3-VL 及以后，Qwen2.5-VL 的 ViT 不是这个结构）。
  - 02 LLM 侧位置编码的两代 config：Qwen3-VL 用 Interleaved-MRoPE `[24,20,20]`，每层都用；Qwen3.5 用 `[11,11,10]`、`partial_rotary_factor` 0.25，只用在每 4 层一层的 gated attention 上，Gated DeltaNet 层没有 RoPE。机制只链 `mm-mrope` 的末节；early fusion 的训练配方。
  - 03（可选）视频方案演化：2 fps 3D patch → 绝对时间 M-RoPE → 文本时间戳。四段预训练与平方根 loss 归一只链 `mm-training-stages`、`mm-loss-normalization`，不复述。
- 边界：M-RoPE 推导、频率分配、时间编码、DeepStack 的一般机制、平方根归一、混合主干的位置都在本专栏；连载只写各代 config 的差异与代码证据。只在 config / 代码可见的结论一律标出，不写成原因。

### 3.3 LongCat-Flash-Omni 模型结构（可选，排在 Qwen 之后，5–6 篇，series slug 建议 `longcat-omni`）

- 理由：资料齐全（arXiv 2511.00279，权重开源，HF 有模型代码），在 omni 的每个设计维度上都和 Qwen3-Omni 选得不同，能检验知识篇推出的机制在另一个设计点上是否成立：1 秒 chunk 的音视频交错；4 码本 16.67 Hz codec；FSMN 流式音频编码器；ScMoE 零计算专家；MDP 训练系统保持纯文本吞吐的 90% 以上，可以和站内 K3 第 7、8 篇的系统篇直接对照。候选 LS#3 归这里。
- 篇目（沿用 case-anchored 的拆法）：00 总览与 Qwen3-Omni 的逐维度对照；01 视觉与视频输入（LongCat-ViT 637M、2 FPS 加 3D 卷积、Second{i} 文本时间戳）；02 音频输入与输出（FSMN 编码器每帧 80 ms、LongCat-Audio-Codec（2510.15227）的 4 码本 16.67 Hz、4 个错开一步的输出头）；03 音视频怎么交错（1 秒 chunk、回复期 0.5 FPS 稀疏采样）；04 MDP 训练系统；05 服务（模块解耦部署、投机式 prefill → decode、600–700 ms 端点检测）；可选 06 LongCat-Next 的离散视觉 tokenizer。
- 边界：MDP 那篇只写 LongCat 自己的选择，机制链 `mm-encoder-placement` 与 K3 第 7、8 篇；ScMoE 骨干属于 LongCat-Flash 文本模型，只用一段带过；Stage-1 的损失权重机制在 `mm-speech-lm-training`，卫星只写取值。待核实：ViT 输出后有没有空间合并。

### 3.4 Kimi K2.5 默认不另开连载，训练配方作为证据写进 mm-keep-text

- K2.5 独特的只有训练配方（从 K2 文本 checkpoint 续训 15T 图文 token、固定视觉总量下早注入 10% 优于晚注入 50%、zero-vision SFT、视觉 RL 反哺文本）。默认做法：作为证据写进 `mm-keep-text` 与 `mm-training-stages`，结构与系统部分已在 K3 第 6–8 篇写过。
- 「kimi-k3-11 补篇」降为可选：K3 连载已经完结，而且约定只写 K3 本身，往里加 K2.5 需要作者拍板（§7）。

### 3.5 考虑过但暂不开连载的模型

- DeepSeek-OCR 1 / 2：独特内容一篇通用文加反方证据就写得完，按站规作为 `mm-visual-text-compression` 的主例，不开连载（LS#2）。
- Gemma 4：资料三齐，同一代里既有带编码器的版本也有无编码器的 12B（视觉与音频都不要编码器），是最接近「编码器要不要」受控对照的一组；但它的独特点已分别进 `mm-native-multimodal`（encoder-free 12B）、`mm-audio-tokens`（USM Conformer 与原始波形投影）、`mm-image-tokens`（五档 token 预算）、`mm-image-cost`（端侧档）、`mm-vllm-media-path`（prefix-LM 必须整图）。等本专栏写完再看是否值得 3–4 篇（LS#4）。
- GLM-V 一族：4.1V / 4.5V 报告详细，5V-Turbo 结构数字少，5.3-Flash 只有 config，只在知识篇当例子（LS#5）。
- Emu3.5 / HunyuanImage 3.0：作 `mm-unified-design-space` 的主例（LS#7）。
- InternVL3.5、MiniCPM、Keye、Step、MiniMax-M3、MiMo-V2.5：资料不全或独特点只有一两个，只在知识篇当例子。

## 4. 图的方案

见 [`plan/figures.md`](plan/figures.md)。

## 5. 本专栏不讲（及理由）

- **文本 RL 与 DPO 算法本身**（GRPO、PPO、DAPO、GSPO、SAPO、mirror descent、DPO 及其变体）：读者已懂，本专栏只写多模态带来的差异。站内目前没有 GRPO、DPO 的文章，建议 llm 专栏补 `llm-grpo`、`llm-dpo`；补上之前只在 `mm-rl-question-filtering`、`mm-hallucination` 各放一个回顾框。
- **背景知识**（RoPE 推导与外推、注意力基础、FlashAttention、KV 与 chunked prefill、packing 与 loss 归一、量化、投机解码、PD 分离、并行、ZeRO、1F1B、优化器、MoE 路由、scaling law）：归 llm 专栏，本专栏只引用或放回顾框（§0.4）。
- **音频与全双工的 RL 专篇**：公开配方少（Step-Audio-R1、DuplexPO 等多为 2025-11 之后的单篇），只在 `mm-rl-cot-less-seeing` 与 `mm-full-duplex` 里做对照。资料多起来后再评估。
- **多模态安全专篇**（排版式越狱如 FigStep、视觉指令微调后文本安全对齐还剩多少、声音克隆滥用）：11 份 survey 里没有一条一手资料，写不出有出处的数字。先在 `mm-gui-agent-step` 写 prompt injection 一节；要不要补调研写 `mm-safety` 交作者决定（§7）。
- **空间推理与 3D**（SpatialVLM、VSI-Bench、VGGT 双编码器、9-DoF 框，DG#11）：路线多、结论不稳，评测有效性还在争论（NoSense 拿到 95%、ReVSI）。Qwen3-VL 的 9-DoF 3D 框只在 `mm-coordinates` 提一句；2027 年再评估。
- **机器人侧**（硬件、遥操作采数据、sim2real、全身控制、真机 RL、World Action Model）：脱离读者。VLA 只保留 `mm-vla-actions` 一篇边界篇，讲「新输出模态怎么接到 LLM 主干」，和 Talker、坐标 token 是同一类问题。
- **视频生成产品**（Sora 2、Veo、Kling、Seedance）：没有架构论文，写出来的数字没有出处。视频生成只写 `mm-video-gen` 一篇通用的 token 账加 CP，自回归视频与世界模型在其中占一节。
- **闭源图像生成系统专篇**（GE#17）：官方只给产品级信息；`mm-unified-design-space` 末尾只写有日期、有出处的接口事实，`mm-ar-image-gen` 只引用 Gemini 2.5 Flash Image 的计费数字。
- **闭源模型的架构**（GPT-5.x、Gemini 3.x、Claude、Seed2.0）：不推测；只写各家官方公开的图像、音频计费规则（`mm-image-tokens`）和 computer use 的 API 约定（`mm-gui-agent-step`）。聚合站的榜单数字一律不引用。
- **音乐生成与理解**：MusicGen 只作为码本 pattern 记号的出处。
- **ASR 工程**（热词、方言、说话人分离）**与开源 TTS 产品对比**：只作为编码器与 codec 对照表里的数据点。
- **分割模型内部**（SAM 的 mask decoder、视频 memory）：只讲它和 VLM 的接口（[SEG] token、SAM 3 Agent）。
- **视觉编码器量化专篇**（SY#9）：文献结论互相矛盾，只在 `mm-image-cost` 的端侧一节附注「FP8 checkpoint 为什么不动 ViT」。
- **能耗类工作**（Modality Inflation、Grace Hopper 能耗分析）**与科学多模态**（Intern-S1 / S2）：只作脚注或评测里的例子。
- **单模型拆解**：一律进卫星连载（§3）或只在知识篇当例子，知识篇不写「某模型为什么这么改」的叙事。

## 6. 小心的点

见 [`plan/pitfalls.md`](plan/pitfalls.md)（6.1 与站内已发布文章对数、6.2 易错事实与常见误解、6.3 待核实项、6.4 写作约束）。

## 7. 待作者决定的问题

> 2026-10-04 作者回复「可以的」：下面各条先按推荐执行，写到相关篇时再议。

1. **专栏名、slug、颜色**。推荐「多模态笔记」、`mm`、`var(--cat-emerald)`。备选名：「多模态：给 LLM 开发者的笔记」「从 LLM 到多模态：看、听、说、画」。
2. **`mm-landscape` 放哪**。本稿已改为单篇的第 10 章「全景」（批评者二的意见：站内有单篇章先例，而且它横跨全部五个维度，不属于生成章）。推荐保持；如果你不想要单篇章，可退回第 9 章末尾，章名改回「生成、动作与全景」。
3. **K2.5 怎么处理**。推荐默认做法：K2.5 的续训设定、注入时机实验、zero-vision SFT、视觉 RL 反哺文本作为证据写进 `mm-keep-text` 与 `mm-training-stages`，不动已完结的 K3 连载。「kimi-k3-11 补篇」只有在你愿意改变「K3 连载只写 K3」的约定时才写。
4. **llm 专栏先补哪几篇**。推荐 B1 发布前写 `llm-rope` 与 `llm-inference-compute`（B1 的 image-cost、native-resolution-vit、mrope 直接依赖它们，调研笔记都已齐）；B2 前写 `llm-packing-loss`；B3 前写 `llm-grpo` 与 `llm-dpo`（这三篇还没有调研笔记）。来不及就按 §0.4 用回顾框，发布后统一换链接。
5. **卫星连载开几个、什么时候开**。推荐 B3 发布后开 `qwen3-omni`（3 篇）；Qwen3.5-Omni 有权重后再单开；`qwen-vl` 等 Qwen3.5 技术报告；`longcat-omni` 排在 Qwen 之后、可选；Gemma 4 暂不开。
6. **生成章的篇幅**。生成与动作章 10 篇，把调研的 P1 全部恢复。如果想先收窄，可把 `mm-video-gen`、`mm-flow-grpo`（都是 P2）推迟到专栏主体写完之后。
7. **`mm-keep-text` 的兜底**。如果「口径换算 + 固定视觉总量下的注入时机 + 证明标准」三个推导核心做不出来，并进 `mm-training-stages` 作为一个 h2。推荐先按独立篇写，动笔后再判断。
8. **RL 动手篇要不要独立**。本稿把 EasyR1 / verl 的数据流放在 `mm-rl-recipes` 末尾「框架怎么表达」一节（评审三认为资料偏少、不宜独立）。如果找到 dummy ViT 前向的出处、又在 GPU 上跑通了 Geometry3K，可以拆成 `mm-rl-hands-on`，放 RL 章末尾。
9. **第 8 章的顺序**。本稿先服务（B2 已发）、后训练，章地图放在 `mm-vllm-media-path`。如果更看重「训练在前」的直觉，可以反过来，但地图框要等 B3 才有。
10. **闭源 API 的 token 数要不要进表**。推荐进（`mm-image-tokens` 的 1080p 表），只按官方公开的计费规则算并标快照日期；不推测架构。
11. **要不要写 `mm-safety`**。推荐现在不写：survey 没有一手资料。先在 `mm-gui-agent-step` 写 prompt injection 一节；B4 前补一轮调研（排版式越狱、视觉微调后文本安全对齐的保持、声音克隆），资料够再在第 6 章末加一篇，不够就维持 §5 的写法。
12. **`mm-visual-retrieval` 写不写**。推荐写，但设条件：B4 前补调研，ColPali 系的每页向量数、维度与召回分数都能对回论文表格才动笔；对不上就撤回本篇，移入 §5。
13. **`mm-hallucination` 独立成篇还是并进 `mm-rl-cot-less-seeing`**。推荐独立：它要放 DPO 回顾框和四处改动的推导，并进去会让 cot-less-seeing 超长；两篇相邻，互相链接。
14. **`mm-speech-lm-training` 的位置**。推荐放第 7 章末尾（order 8），而不是紧跟 thinker-talker：交错预训练要用 text-speech-timeline 的排法，Moshi 的损失权重要先知道语义码本与声学码本，放末尾不需要向后指针。
15. **`mm-input-sequence` 进 B1**。推荐进：它是 LLM 开发者第一个动手碰到的环节，sequence-loss-packing 与 mrope 的多图一节都要用它；补调研只需读 processor、模板与 vLLM 文档，一天内能完成。如果调研赶不上，B1 先发其余 11 篇，它随 B2 第一批补发，sequence-loss-packing 与 mrope 里的相关句暂写成指针。

## 8. 资料索引

见 [`plan/sources.md`](plan/sources.md)。附录 A（51 个 P1 候选的归宿）、附录 B（合成记录）与 §9 修订记录见 [`plan/history.md`](plan/history.md)。
