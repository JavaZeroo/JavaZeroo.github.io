# OCR 与文档理解、grounding、GUI agent、空间推理与 VLA

调研日期 2026-10-02。所有 arXiv 编号都用 arxiv.org/abs 页面核过标题与提交日期（脚本：抓 abs 页 `<title>` 与 "Submitted on"）。数字优先取论文正文表格、官方 README、官方 benchmark 仓库；只来自聚合站或二手博客的数字一律标「未核实」。

---

## 0. 这一块回答 LLM 开发者的什么问题

读者已经会把文本当 token 处理。这一块回答的是：**模型的输出不再只是自然语言时，要怎样把「位置」「版面」「动作」也写成 token 序列，代价是什么。**具体拆成五个问题：

1. **OCR / 文档解析**：一页 PDF 进模型要多少视觉 token？整页一次吐 Markdown，和先版面分析、再逐区域识别，哪个划算？「视觉 token 压缩文本上下文」（DeepSeek-OCR、Glyph）到底省了什么，反方证据是什么？
2. **grounding**：框和点怎么写进输出序列——归一化到 0–1000 的数字、特殊 location token、绝对像素坐标，还是不写坐标、直接对视觉 token 做注意力选择？每种写法的量化误差、token 开销、和图像 resize 策略的耦合各是多少？
3. **GUI agent / computer use**：一步交互 = 截图 → 视觉 token → thought → 动作字符串 → 执行器。截图要多少 token、历史保留几张、坐标怎么映射回屏幕、多轮 RL 怎么做稳？
4. **空间推理与 3D**：VLM 为什么在距离、方位、计数上弱？补的办法是合成 3D 问答数据、接几何编码器（VGGT 类），还是让模型直接输出 3D 框？
5. **VLA（边界话题）**：动作这种连续、高频的模态怎么接到 VLM 上——离散成 token（RT-2 分箱、FAST 的 DCT+BPE），还是挂一个 flow matching 动作专家（π0 系列、GR00T）？

这五块共享一个主线：**「输出模态」的 token 化**。编码侧（图像怎么切 patch、2D RoPE、token 数公式）属于专栏另一子领域，这里只引用。

---

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 OCR 与文档解析

| 子主题 | 核心机制 | 代表工作（全名 / arXiv / 年份 / 代码） |
|---|---|---|
| OCR-free 端到端（前 LLM 时代） | 图像编码器 + seq2seq 解码器直接输出文本/JSON，不经过外部 OCR | Donut: *OCR-free Document Understanding Transformer*, [2111.15664](https://arxiv.org/abs/2111.15664), 2021（ECCV 2022），github.com/clovaai/donut；Pix2Struct: *Screenshot Parsing as Pretraining for Visual Language Understanding*, [2210.03347](https://arxiv.org/abs/2210.03347), 2022；Nougat: *Neural Optical Understanding for Academic Documents*, [2308.13418](https://arxiv.org/abs/2308.13418), 2023（学术 PDF → Markdown/LaTeX），github.com/facebookresearch/nougat |
| 「OCR-2.0」统一模型 | 高压缩编码器（1024² → 256 token）+ 小 LLM 解码器（Qwen-0.5B），580M 总参；统一处理文本、公式、表格、乐谱、几何图 | GOT: *General OCR Theory: Towards OCR-2.0 via a Unified End-to-end Model*, [2409.01704](https://arxiv.org/abs/2409.01704), 2024，github.com/Ucas-HaoranWei/GOT-OCR2.0；前身 Vary: *Scaling up the Vision Vocabulary for Large Vision-Language Models*, [2312.06109](https://arxiv.org/abs/2312.06109), 2023 |
| 单 VLM 同时出版面 + 内容 | 一次前向输出带 bbox、类别、阅读顺序的结构化结果 | dots.ocr: *Multilingual Document Layout Parsing in a Single Vision-Language Model*, [2512.02498](https://arxiv.org/abs/2512.02498)（模型 2025-08 开源，论文 2025-12），1.2B 视觉编码器 + 1.7B LLM，github.com/rednote-hilab/dots.ocr；olmOCR: *Unlocking Trillions of Tokens in PDFs with Vision Language Models*, [2502.18443](https://arxiv.org/abs/2502.18443), 2025；SmolDocling: [2503.11576](https://arxiv.org/abs/2503.11576), 2025（DocTags 格式）；HunyuanOCR, [2511.19575](https://arxiv.org/abs/2511.19575), 2025-11（1B，Native ViT + 小 LLM + MLP adapter） |
| 解耦两阶段（版面 → 区域识别） | 阶段 1 低分辨率缩略图做版面分析；阶段 2 原分辨率裁剪区域逐块识别，可并行 | MinerU2.5: *A Decoupled Vision-Language Model for Efficient High-Resolution Document Parsing*, [2509.22186](https://arxiv.org/abs/2509.22186), 2025-09，1.2B（675M NaViT + Qwen2-0.5B），github.com/opendatalab/MinerU；PaddleOCR-VL: *Boosting Multilingual Document Parsing via a 0.9B Ultra-Compact VLM*, [2510.14528](https://arxiv.org/abs/2510.14528), 2025-10（PP-DocLayoutV2 + NaViT 编码器 + ERNIE-4.5-0.3B）；Dolphin: *Document Image Parsing via Heterogeneous Anchor Prompting*, [2505.14059](https://arxiv.org/abs/2505.14059), 2025；MonkeyOCR: *Structure-Recognition-Relation Triplet Paradigm*, [2506.05218](https://arxiv.org/abs/2506.05218), 2025；GLM-OCR Technical Report, [2603.10910](https://arxiv.org/abs/2603.10910), 2026-03（0.4B CogViT + 0.5B GLM，外接 PP-DocLayout-V3，MTP 平均 5.2 token/步） |
| 数据工程与后训练 | 不改结构，扩数据 + 一致性校验 + GRPO；或针对薄弱区域定向补数据 | MinerU2.5-Pro, [2604.04771](https://arxiv.org/abs/2604.04771), 2026-04（训练样本 <10M → 65.5M）；PaddleOCR-VL-1.5, [2601.21957](https://arxiv.org/abs/2601.21957), 2026-01；PaddleOCR-VL-1.6, [2606.03264](https://arxiv.org/abs/2606.03264), 2026-06；olmOCR 2: *Unit Test Rewards for Document OCR*, [2510.19817](https://arxiv.org/abs/2510.19817), 2025-10（合成文档 → HTML → 自动生成二值单元测试 → GRPO） |
| 解码加速 | OCR 输出低熵、可预测，适合一步多 token；多区域并行 | GLM-OCR（MTP，k 个共享参数的预测头）；Youtu-Parsing, [2601.20430](https://arxiv.org/abs/2601.20430), 2026-01（token 并行：每步最多 64 个候选再校验，5–11×；query 并行：最多 5 个框同时解码，再 2×）；*Efficient Document Parsing via Parallel Token Prediction*, [2603.15206](https://arxiv.org/abs/2603.15206), 2026-03（1.6–2.2×）；Unlimited OCR, [2606.23050](https://arxiv.org/abs/2606.23050), 2026-06（Reference Sliding Window Attention，解码显存恒定，32K 内一次处理几十页） |
| 视觉-文本压缩（VTC） | 把长文本渲染成图，用视觉 token 代替文本 token 作上下文 | DeepSeek-OCR: *Contexts Optical Compression*, [2510.18234](https://arxiv.org/abs/2510.18234), 2025-10-21，github.com/deepseek-ai/DeepSeek-OCR；DeepSeek-OCR 2: *Visual Causal Flow*, [2601.20552](https://arxiv.org/abs/2601.20552), 2026-01-28；Glyph: *Scaling Context Windows via Visual-Text Compression*, [2510.17800](https://arxiv.org/abs/2510.17800), 2025-10，github.com/thu-coai/Glyph；*Text or Pixels? It Takes Half*, [2510.18279](https://arxiv.org/abs/2510.18279), 2025-10（EMNLP 2025 Findings） |
| VTC 的反方与评测 | 质疑「视觉有独特优势」「重建好 = 对语言建模有用」 | *Optical Context Compression Is Just (Bad) Autoencoding*, [2512.03643](https://arxiv.org/abs/2512.03643), 2025-12；VTCBench, [2512.15649](https://arxiv.org/abs/2512.15649), 2025-12；*How Much Information Can a Vision Token Hold? A Scaling Law for Recognition Limits in VLMs*, [2602.02539](https://arxiv.org/abs/2602.02539), 2026-01（三相：stable / instability / collapse）；SPIRAL: *Same Semantics, Different Paths*, [2608.02109](https://arxiv.org/abs/2608.02109), 2026-08（用模型自身文本通路做自监督对齐，Qwen3-VL-8B 在 VTCBench 35.10 → 54.02，原生文本输入 55.60） |
| Benchmark | 端到端整页解析评测；OCR 能力综合评测 | OmniDocBench, [2412.07626](https://arxiv.org/abs/2412.07626), CVPR 2025，github.com/opendatalab/OmniDocBench（v1.5 2025-09-25，v1.6 2026-04-10，v1.7 2026-04-30）；olmOCR-Bench（olmOCR 2 论文）；OCRBench v2, [2501.00321](https://arxiv.org/abs/2501.00321), 2024-12 |
| 商用 API | 不开权重 | Mistral OCR（2025-03-06 发布，官方页称单节点每分钟最多 2000 页、$1/1000 页；现已标注被 Mistral OCR 4 取代——OCR 3/4 细节未核实） |

### 1.2 Grounding（框、点、掩码）

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 坐标即离散 token（起源） | 检测 = 语言建模：坐标量化成 bin，按序列自回归输出 | Pix2Seq: *A Language Modeling Framework for Object Detection*, [2109.10852](https://arxiv.org/abs/2109.10852), 2021 |
| 专用 location token | 词表里加 P×P 或 N 个位置 token | Kosmos-2: *Grounding Multimodal Large Language Models to the World*, [2306.14824](https://arxiv.org/abs/2306.14824), 2023（每轴 32 bin，共 1024 个 location token；`[text span](boxes)` 的 markdown 链接格式）；Florence-2: *Advancing a Unified Representation for a Variety of Vision Tasks*, [2311.06242](https://arxiv.org/abs/2311.06242), 2023（1000 bin；box / quad box / polygon 三种区域格式；FLD-5B：1.26 亿图 54 亿标注）；PaliGemma, [2407.07726](https://arxiv.org/abs/2407.07726), 2024（`<loc0000>`–`<loc1023>` 1024 个位置 token + `<seg000>`–`<seg127>` 128 个 VQ-VAE 掩码码字，词表 256000+1024+128=257216）；Rex-Omni: *Detect Anything via Next Point Prediction*, [2510.12798](https://arxiv.org/abs/2510.12798), 2025-10（基于 Qwen2.5-VL-3B，0–999 映射到特殊 token，一个框 4 token，论文对比的文本写法需 15 token） |
| 坐标即普通文本数字 | 不加词表，直接写数字 | Shikra: *Unleashing Multimodal LLM's Referential Dialogue Magic*, [2306.15195](https://arxiv.org/abs/2306.15195), 2023（归一化小数，精度位数未核实）；Qwen-VL / Qwen2-VL（归一化到 [0,1000)）；Qwen2.5-VL Technical Report, [2502.13923](https://arxiv.org/abs/2502.13923), 2025-02（**改用输入图实际尺寸的绝对坐标**，理由「相对坐标无法表示物体原始大小和位置」，支持 JSON/XML 格式）；Qwen3-VL Technical Report, [2511.21631](https://arxiv.org/abs/2511.21631), 2025-11（**改回归一化 [0,1000]**，理由是对分辨率、长宽比变化更鲁棒、后处理更简单；新增 9-DoF 单目 3D 框）；Gemini API（`box_2d = [ymin, xmin, ymax, xmax]` 归一化到 0–1000，注意 y 在前，见 ai.google.dev/gemini-api/docs/image-understanding）；Molmo & PixMo, [2409.17146](https://arxiv.org/abs/2409.17146), 2024（点坐标为 0–100 的百分比文本，HTML 式 `<point x=.. y=.. alt=..>`；多点按自上而下、自左而右排序，论文称有序训练显著好于无序，且纯文本优于专用 location token） |
| 不写坐标：对视觉 token 做选择 | 一个特殊 token 的 hidden state 对所有 patch 做注意力，选中的 patch（再细化到子 patch）就是位置 | GUI-Actor: *Coordinate-Free Visual Grounding for GUI Agents*, [2506.03143](https://arxiv.org/abs/2506.03143), 2025-06（`<ACTOR>` token + attention action head + grounding verifier）；MolmoPoint: *Better Pointing for VLMs with Grounding Tokens*, [2603.28069](https://arxiv.org/abs/2603.28069), 2026-03（pointing token cross-attend 视觉 token → 子 patch → 精确位置；PointBench 70.7，ScreenSpot-Pro 61.1）；RULER tokens + Interleaved MRoPE: *Improving GUI Grounding with Explicit Position-to-Coordinate Mapping*, [2510.03230](https://arxiv.org/abs/2510.03230), 2025-10 |
| 区域输入（referring） | 用户给框/点，模型描述区域 | Ferret: *Refer and Ground Anything Anywhere at Any Granularity*, [2310.07704](https://arxiv.org/abs/2310.07704), 2023（hybrid region representation） |
| 掩码：VLM + 分割模型分工 | LLM 输出 `[SEG]` 一类特殊 token，其 hidden state 经 MLP 投到分割解码器作 prompt | SAM, [2304.02643](https://arxiv.org/abs/2304.02643), 2023；SAM 2, [2408.00714](https://arxiv.org/abs/2408.00714), 2024；LISA: *Reasoning Segmentation via LLM*, [2308.00692](https://arxiv.org/abs/2308.00692), 2023；Sa2VA: *Marrying SAM2 with LLaVA*, [2501.04001](https://arxiv.org/abs/2501.04001), 2025；SAM 3: *Segment Anything with Concepts*, [2511.16719](https://arxiv.org/abs/2511.16719), 2025-11（promptable concept segmentation：名词短语或示例图 → 所有实例；presence head 把「识别」与「定位」解耦；SAM 3 Agent = MLLM 当大脑、SAM 3 当手；SAM 3 本身不支持复杂指代表达）；Qwen3-VL-Seg, [2605.07141](https://arxiv.org/abs/2605.07141), 2026-05 |
| 开集检测（非 LLM 基线） | DETR 系 + 文本对齐 | Grounding DINO, [2303.05499](https://arxiv.org/abs/2303.05499), 2023 |
| RL 做 grounding | IoU / 点在框内作为可验证奖励，GRPO | Visual-RFT, [2503.01785](https://arxiv.org/abs/2503.01785), 2025-03；GUI-G²: *Gaussian Reward Modeling for GUI Grounding*, [2507.15846](https://arxiv.org/abs/2507.15846), 2025-07 |
| 视频 pointing / tracking | 时空点 | Molmo2, [2601.10611](https://arxiv.org/abs/2601.10611), 2026-01（视频 pointing F1 38.4 vs Gemini 3 Pro 20.0；视频 tracking J&F 56.2 vs 41.1，摘要数字） |

### 1.3 GUI agent / computer use

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 高分辨率截图理解 | 双编码器：低分辨率主分支 + 高分辨率 cross-attention 分支，支持 1120×1120 | CogAgent: *A Visual Language Model for GUI Agents*, [2312.08914](https://arxiv.org/abs/2312.08914), 2023（18B，CVPR 2024 highlight；后续 CogAgent-9B-20241220） |
| GUI grounding 预训练 | 大规模「指令 → 元素坐标」数据 | SeeClick, [2401.10935](https://arxiv.org/abs/2401.10935), 2024（提出 ScreenSpot）；Ferret-UI, [2404.05719](https://arxiv.org/abs/2404.05719), 2024；OS-Atlas: *A Foundation Action Model for Generalist GUI Agents*, [2410.23218](https://arxiv.org/abs/2410.23218), 2024；UGround: *Navigating the Digital World as Humans Do*, [2410.05243](https://arxiv.org/abs/2410.05243), 2024（1.3M 截图上 10M 元素） |
| 纯视觉端到端 agent | 截图进、动作字符串出；统一跨平台动作空间；inner monologue | Aguvis, [2412.04454](https://arxiv.org/abs/2412.04454), 2024（grounding 与 planning 两阶段训练）；UI-TARS: *Pioneering Automated GUI Interaction with Native Agents*, [2501.12326](https://arxiv.org/abs/2501.12326), 2025-01（基于 Qwen2-VL；五类感知数据；ActRe 反向标注 thought；反思轨迹 + DPO）；UI-TARS-1.5（2025-04，基于 Qwen2.5-VL，绝对坐标，见 github.com/bytedance/UI-TARS 的 README_coordinates.md） |
| 多轮 RL 与环境规模 | PPO 变体 + 异步 rollout + 大规模沙箱 | UI-TARS-2: *Advancing GUI Agent with Multi-Turn Reinforcement Learning*, [2509.02544](https://arxiv.org/abs/2509.02544), 2025-09；OpenCUA: *Open Foundations for Computer-Use Agents*, [2508.09123](https://arxiv.org/abs/2508.09123), 2025-08（AgentNet 22.6K 人工任务，3 OS / 200+ 应用；reflective long CoT）；Mobile-Agent-v3 / GUI-Owl, [2508.15144](https://arxiv.org/abs/2508.15144), 2025-08；UI-Venus, [2508.10833](https://arxiv.org/abs/2508.10833), 2025-08；GTA1: *GUI Test-time Scaling Agent*, [2507.05791](https://arxiv.org/abs/2507.05791), 2025-07；UI-R1, [2503.21620](https://arxiv.org/abs/2503.21620), 2025-03；EvoCUA, [2601.15876](https://arxiv.org/abs/2601.15876), 2026-01（合成任务 + 自动 validator 的演化循环，OSWorld 56.7）；Qwen-UI-Agent Technical Report, [2607.28227](https://arxiv.org/abs/2607.28227), 2026-07（GUI 与 CLI 交错的统一动作空间、一轮多动作、>100 轮、>10,000 并发环境在线 RL） |
| 小模型 CUA | 端侧可跑的 7B 级 | Fara-7B（Microsoft, 2025-11, MSR-TR-2025-54；145K 轨迹 / 1M 步）；Fara-1.5: *Scalable Learning Environments for Computer Use Agents*, [2606.20785](https://arxiv.org/abs/2606.20785), 2026-06（基于 Qwen3.5 的 4B/9B/27B，MIT 许可） |
| 商用接口（只讲契约） | 截图缩放与坐标系约定 | Anthropic computer use tool（文档建议截图缩到 XGA 1024×768，坐标按比例映射回原分辨率；小屏加黑边补到 1024×768）；Gemini 2.5 Computer Use（2025-10；`click_at` 等动作坐标在 1000×1000 归一化网格上，需 `x/1000*viewport_width` 换算）；OpenAI CUA / Operator（细节未核实） |
| Benchmark | grounding 单步 vs 在线任务 | ScreenSpot（SeeClick）；ScreenSpot-Pro, [2504.07981](https://arxiv.org/abs/2504.07981), 2025-04（1581 样本、23 个专业应用、最高 3840×2160；目标平均只占截图面积 0.07%，ScreenSpot 是 2.01%）；OSWorld, [2404.07972](https://arxiv.org/abs/2404.07972), 2024（人类 72.36%）；OSWorld 2.0, [2606.29537](https://arxiv.org/abs/2606.29537), 2026-07；AndroidWorld, [2405.14573](https://arxiv.org/abs/2405.14573), 2024；Mind2Web, [2306.06070](https://arxiv.org/abs/2306.06070), 2023；WebArena, [2307.13854](https://arxiv.org/abs/2307.13854), 2023 |
| 评测可靠性 | 审计失败判定 | *How Benchmarks Mis-Score Computer-Use Agents*, [2607.28367](https://arxiv.org/abs/2607.28367), 2026-07；*Efficient GUI Agents: A Systems Survey*, [2609.02309](https://arxiv.org/abs/2609.02309), 2026-09 |

### 1.4 空间推理与 3D

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 合成 3D 空间问答数据 | 分割 + 单目深度 + 描述专家模型，把 2D 图提升成度量空间 3D，再模板生成定量/定性 QA | SpatialVLM, [2401.12168](https://arxiv.org/abs/2401.12168), 2024-01；SpatialRGPT, [2406.01584](https://arxiv.org/abs/2406.01584), 2024；SenseNova-SI: *Scaling Spatial Intelligence with Multimodal Foundation Models*, [2511.13719](https://arxiv.org/abs/2511.13719), 2025-11（SenseNova-SI-8M 数据；InternVL3-8B 版 VSI-Bench 68.7、MindCube 85.6） |
| 视频空间智能评测 | 室内扫描视频上的计数、距离、方位、路径 | *Thinking in Space* / VSI-Bench, [2412.14171](https://arxiv.org/abs/2412.14171), 2024-12（5000+ QA，288 视频）；Cambrian-S: *Towards Spatial Supersensing in Video*, [2511.04670](https://arxiv.org/abs/2511.04670), 2025-11（VSI-590K 数据，7B 达 VSI-Bench 67.5；VSI-SUPER 基准）；*Holistic Evaluation of Multimodal LLMs on Spatial Intelligence*（原题 Has GPT-5 Achieved Spatial Intelligence?）, [2508.13142](https://arxiv.org/abs/2508.13142), 2025-08 |
| 接几何编码器 | 2D 语义编码器 + 3D 几何编码器（VGGT 主干）双路融合 | VGGT: *Visual Geometry Grounded Transformer*, [2503.11651](https://arxiv.org/abs/2503.11651), 2025-03；Spatial-MLLM, [2505.23747](https://arxiv.org/abs/2505.23747), 2025-05；VLM-3R, [2505.20279](https://arxiv.org/abs/2505.20279), 2025-05；G2VLM, [2511.21688](https://arxiv.org/abs/2511.21688), 2025-11 |
| 直接输出 3D | 9-DoF 3D 框 JSON | Qwen3-VL（技术报告 §数据：单目 3D 框 9-DoF） |
| 评测反思 | 捷径、标注伪影、输入帧不匹配 | *Solving Spatial Supersensing Without Spatial Supersensing*, [2511.16655](https://arxiv.org/abs/2511.16655), 2025-11；ReVSI, [2604.24300](https://arxiv.org/abs/2604.24300), 2026-04 |
| 具身推理（ER）模型 | 指点、轨迹、任务进度估计，供 VLA 上层规划 | Gemini Robotics-ER 1.5（见 Gemini Robotics 1.5, [2510.03342](https://arxiv.org/abs/2510.03342)）；RoboBrain 2.5, [2601.14352](https://arxiv.org/abs/2601.14352), 2026-01（只看到标题，内容未核实） |

### 1.5 VLA（vision-language-action）

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 动作即文本 token（分箱） | 每个动作维度均匀分 256 bin，复用词表 | RT-1, [2212.06817](https://arxiv.org/abs/2212.06817), 2022；RT-2, [2307.15818](https://arxiv.org/abs/2307.15818), 2023；OpenVLA, [2406.09246](https://arxiv.org/abs/2406.09246), 2024（7B：Llama 2 + DINOv2/SigLIP 融合 600M 编码器，224²；7-DoF 每维按训练数据 1%–99% 分位数分 256 bin，覆盖 Llama 词表里最少用的 256 个 token；970k 演示；64×A100 训 14 天；4090 上约 6 Hz） |
| 压缩式动作 tokenizer | DCT 把动作块变到频域 → 量化 → 低频优先展平 → BPE | FAST: *Efficient Action Tokenization for VLA Models*, [2501.09747](https://arxiv.org/abs/2501.09747), 2025-01；FASTer, [2512.04952](https://arxiv.org/abs/2512.04952), 2025-12（神经网络 action tokenizer，未细读） |
| 连续动作头（diffusion / flow matching） | VLM 作前缀，独立权重的动作专家对 action chunk 去噪 | Octo, [2405.12213](https://arxiv.org/abs/2405.12213), 2024；RDT-1B, [2410.07864](https://arxiv.org/abs/2410.07864), 2024；π0: *A Vision-Language-Action Flow Model for General Robot Control*, [2410.24164](https://arxiv.org/abs/2410.24164), 2024-10，代码 github.com/Physical-Intelligence/openpi；π0.5, [2504.16054](https://arxiv.org/abs/2504.16054), 2025-04；Knowledge Insulating VLA, [2505.23705](https://arxiv.org/abs/2505.23705), 2025-05；π*0.6 / RECAP, [2511.14759](https://arxiv.org/abs/2511.14759), 2025-11；π0.7: *A Steerable Generalist Robotic Foundation Model*, [2604.15483](https://arxiv.org/abs/2604.15483), 2026-04-16；GR00T N1, [2503.14734](https://arxiv.org/abs/2503.14734), 2025-03（System 2 = Eagle-2 VLM，System 1 = DiT）→ N1.5 → N1.6 → N1.7（github.com/NVIDIA/Isaac-GR00T）；SmolVLA, [2506.01844](https://arxiv.org/abs/2506.01844), 2025-06；OpenVLA-OFT: *Fine-Tuning VLA Models: Optimizing Speed and Success*, [2502.19645](https://arxiv.org/abs/2502.19645), 2025-02；GR-3, [2507.15493](https://arxiv.org/abs/2507.15493), 2025-07 |
| 「先想再动」与分层 | VLM 输出语言子任务 / 推理，再出动作 | Gemini Robotics, [2503.20020](https://arxiv.org/abs/2503.20020), 2025-03；Gemini Robotics 1.5, [2510.03342](https://arxiv.org/abs/2510.03342), 2025-10（Motion Transfer 跨本体；动作与多级语言推理交错）；MolmoAct2, [2605.02881](https://arxiv.org/abs/2605.02881), 2026-05 |
| World Action Model（2026 趋势） | 用视频生成模型做主干，预测未来再出动作 | *World Action Models: A Survey*, [2606.20781](https://arxiv.org/abs/2606.20781), 2026-06；NVIDIA 博客 *Pretrained to Imagine, Fine-Tuned to Act* |

---

## 2. 值得在文章里推导的东西

### D1. 坐标量化误差与 token 开销（grounding 通用）

骨架：
1. 设图宽 $W$，每轴 $N$ 个 bin，bin 宽 $\Delta = W/N$；取 bin 中心时单轴最大误差 $\Delta/2$。
2. 代入：Kosmos-2 $N=32$，在 1024 px 宽图上 $\Delta=32$ px；Florence-2 / Qwen3-VL / Gemini $N=1000$，在 3840 px 宽屏上 $\Delta=3.84$ px；PaliGemma $N=1024$。
3. 对比目标大小：ScreenSpot-Pro 目标平均占 0.07% 面积，在 3840×2160 上约 5806 px²，若为正方形边长约 76 px（这是我的估算，论文只给面积比）。结论：1000 bin 的量化误差不是瓶颈，瓶颈在视觉 token 粒度（见 D2）。
4. token 开销：Rex-Omni 论文给「特殊 token 一个框 4 个，对比写法 15 个」；Qwen 系 tokenizer 把数字逐位切开（待在文中用 tokenizer 实测一个框 `[123, 456, 789, 1011]` 的 token 数，标注为实测）。Kosmos-2 一个框用左上、右下两个 bin token（需对照论文 §2 原文确认）。
5. 多目标的序列顺序：Pix2Seq 随机顺序 + 序列增强；Molmo 发现自上而下、自左而右排序显著更好。这里讲清「检测是集合预测，自回归是序列预测」的错配。

出处：Kosmos-2 §2；Florence-2 §3；PaliGemma §3；Rex-Omni 摘要与 §3；Molmo §3；ScreenSpot-Pro §3。

### D2. 原图 ↔ 模型输入图的坐标映射（smart_resize）

骨架（Qwen2.5-VL / UI-TARS-1.5 代码，github.com/bytedance/UI-TARS/blob/main/README_coordinates.md）：
1. 每个视觉 token 覆盖 $28\times28$ 像素（14 px patch × 2×2 合并）。
2. `smart_resize`：$h' = \text{round}(h/28)\cdot 28$，$w'$ 同理；若 $h'w' > \text{max\_pixels}$，令 $\beta=\sqrt{hw/\text{max\_pixels}}$，$h'=\lfloor h/\beta/28\rfloor\cdot28$；若小于 min_pixels 则向上取整放大。
3. 模型输出的绝对坐标 $(x_m, y_m)$ 是在 $(w', h')$ 图上的像素；映射回原图 $x = x_m\cdot w/w'$，$y = y_m\cdot h/h'$。
4. 归一化写法（Qwen3-VL / Gemini / UI-TARS v1）：$x = x_m/1000\cdot w$，与 resize 策略解耦。这就是 Qwen3-VL 换回 0–1000 的理由（技术报告原话：对分辨率和长宽比更鲁棒）。
5. 实算（这是我的计算，代码复现即可）：
   - 1920×1080，max_pixels=16384·28² → 1932×1092，69×39=**2691** token；max_pixels=1280·28² → 1316×728，**1222** token，缩放 1.459。
   - 3840×2160，max_pixels=16384·28² → 3836×2156，**10549** token；max_pixels=1280·28² → 1316×728，**1222** token，缩放 2.918，一个 token 对应原图约 82 px 见方，比 ScreenSpot-Pro 平均目标（约 76 px）还大。这一行就是「高分辨率 GUI grounding 难」的账。
   - A4 @200 DPI（1654×2339）→ 1652×2352，**4956** token；@300 DPI（2480×3508）→ **11125** token。

### D3. DeepSeek-OCR 的 token 账与压缩比

骨架（DeepSeek-OCR §3、表 1–3）：
1. DeepEncoder：SAM-base（80M，patch 16，window attention）→ 2 层卷积（kernel 3、stride 2、padding 1，通道 256→1024）做 16× token 下采样 → CLIP-large（300M，global attention）。
2. token 数 $= (H/16)(W/16)/16$：512²→1024→**64**；640²→1600→**100**；1024²→4096→**256**；1280²→6400→**400**。Gundam：$n\times100 + 256$（$n$ 个 640² 局部块 + 一个 1024² 全局视图，$n\in[2,9]$）。
3. padding 模式下有效 token：$N_\text{valid} = \lceil N_\text{actual}\cdot[1-\frac{\max(w,h)-\min(w,h)}{\max(w,h)}]\rceil$。例：A4 比例进 Base（256），有效约 182（我的计算）。
4. 压缩比定义 $\rho = T_\text{text}/T_\text{vision}$，$T_\text{text}$ 用 DeepSeek-OCR 自己的 tokenizer（约 129k 词表）计。
5. Fox 英文页（600–1300 文本 token，100 页）：见 §3 表。拐点：$\rho<10$ 时约 97%，$\rho\approx20$ 时约 60%。
6. 为什么前半用 window attention、后半才 global：激活显存随 token 数平方增长，先压 16× 再做全局注意力。可以跟站内 K3 第 6 篇的 MoonViT-V2「3584² → 16384 token」、DeepSeek-V4.1 第 7 篇的 3×3 pixel-unshuffle 放在一张表里比。
7. 反方（必须同篇讲）：*Bad Autoencoding*（2512.03643）在同等压缩比下用无参 mean pooling、13–100M 的层次化文本编码器做对照，重建与语言建模都不输视觉；语言建模任务上视觉路线在任何压缩比都没赢过直接截断（2.3× 时截断 PPL 4.97，视觉 5.03–5.05）。

### D4. 整页 vs 两阶段的计算账（文档解析）

骨架：
1. 整页原分辨率：A4@200DPI 约 5K 视觉 token（D2），LLM 前缀注意力 $O(N^2)$。
2. MinerU2.5：阶段 1 缩略图 1036×1036 → $37\times37=1369$ token（我的计算：1036/28=37）；阶段 2 每个区域原分辨率裁剪，像素上限 2048·28²（即 ≤2048 token/区域），区域间可 batch 并行。
3. 吞吐对照（MinerU2.5 论文）：A100-80G 2.12 页/s、2337 token/s；H200 4.47 页/s、4938 token/s；称是 MonkeyOCR-Pro-3B 的 4×、dots.ocr 的 7×。PaddleOCR-VL 论文：A100 1.22 页/s、1881 token/s。
4. 结论要点：两阶段把「全局版面」和「局部识别」的分辨率需求拆开，计算从一个大 $N^2$ 变成一个小 $N_0^2$ 加若干个 $N_i^2$。代价是误差传播（版面错了，后面全错）和跨区域上下文丢失。

### D5. OmniDocBench 的 Overall 公式

v1.5 起：$\text{Overall} = \frac{(1-\text{TextEdit})\times100 + \text{TableTEDS} + \text{FormulaCDM}}{3}$（README）。要讲清：TEDS 是树编辑距离相似度（表格 HTML 树），CDM 是渲染后字符级匹配（formula），reading order 单列不进 Overall。版本间分数不可比（v1.6 加 296 页难样本、改用 MGAM 匹配）。

### D6. OCR 解码为什么适合一步多 token

骨架：
1. 投机/多 token 解码的加速比 ≈ 每步期望接受长度 / (1 + 草稿开销)，引用站内「投机解码」调研笔记的推导，不重写。
2. OCR 的目标序列由图像几乎唯一决定（条件熵低），接受率高：GLM-OCR 平均 5.2 token/步；Youtu-Parsing token 并行 5–11×（表格结构 token 最受益）。
3. 区域级并行（query 并行）本质是把一页拆成多条独立序列做 batch 解码，和 D4 的两阶段是同一个思路。

### D7. GUI 轨迹的上下文预算

骨架：
1. 每步 token = 截图 token $S$ + thought + 动作字符串。
2. 保留最近 $N$ 张截图（UI-TARS-2：working memory 保留最近 N 步高保真，更早的压成 episodic 语义摘要；具体 N 待查正文）：上下文 ≈ $N\cdot S + T\cdot(\text{thought}+\text{action})$。
3. 代入 1080p、$S=2691$、$N=5$ → 截图约 13.5K token（我的计算）；KV 字节按站内「显存账本 / serving cache」公式换算。
4. 引出两个工程选择：截图降采样（Anthropic 建议 XGA，对应 999 token：1024×768 → 1036×756 → 37×27）与历史截图丢弃/摘要。

### D8. GUI grounding 的可验证奖励

骨架：
1. 二值奖励：$r = \mathbb{1}[(x,y)\in\text{bbox}]$；框任务用 IoU。
2. GUI-G² 高斯奖励：以元素中心为均值、方差随元素尺寸自适应的二维高斯作点奖励，外加预测分布与目标分布重叠的覆盖奖励（具体公式待对照 2507.15846 §3 抄写）。
3. 为什么连续奖励更好：二值奖励在远离目标时梯度信号为零（GRPO 组内全 0 时优势为 0）。这一句可链接站内 RL 相关内容。

### D9. UI-TARS-2 的多轮 PPO 稳定化

骨架（UI-TARS-2 §3）：
1. GAE：$\hat A_t = \sum_l (\gamma\lambda)^l\delta_{t+l}$。
2. Decoupled GAE：策略与 critic 用不同的 $\lambda$（$\lambda_\text{policy}$、$\lambda_\text{critic}$），避免长序列上价值估计衰减。
3. Length-adaptive GAE：$\lambda_\text{policy}$ 随序列长度 $l$ 调整，$\alpha=0.05$（形式应为 $\lambda = 1 - \frac{1}{\alpha l}$，来自 VAPO，需对照原文确认）。
4. Value pretraining：固定策略采样，用 $\lambda=1$（Monte Carlo 回报）把 critic 先训到收敛。
5. Clip higher：$\epsilon_\text{high}>\epsilon_\text{low}$。
6. 参数插值合并多个垂直 agent：$\theta = \sum_k \alpha_k\theta_k$，$\sum\alpha_k=1$。

### D10. Flow matching 动作专家（π0）

骨架（π0 §IV、附录 B/D；openpi `src/openpi/models/pi0.py`）：
1. 论文写法：$A^\tau = \tau A + (1-\tau)\epsilon$，$\mathcal{L} = \mathbb{E}\|v_\theta(A^\tau, o) - u(A^\tau|A)\|^2$，正文写 $u = \epsilon - A$，推理从 $\tau=0$（噪声）积分到 $\tau=1$，$A^{\tau+\delta} = A^\tau + \delta v_\theta$。按这个插值方向求导应得 $A-\epsilon$，正文与积分方向的符号对不上（这是我的解读）。
2. openpi 代码写法：$x_t = t\epsilon + (1-t)A$，$u_t = \epsilon - A$，$t\sim 0.999\cdot\text{Beta}(1.5,1)+0.001$，推理从 $t=1$ 积到 $t=0$，$dt=-1/\text{num\_steps}$，num_steps=10。代码注释写明采用「t=1 是噪声」的扩散文献惯例。文章里用代码写法推，脚注说明论文记号。
3. 注意力掩码分三块：[图像+语言] 块内双向；[本体状态] 单独一块（可缓存）；[动作 token] 看全部前缀、块内双向。
4. 推理开销：前缀（观测）只前向一次并缓存 KV，10 步积分每步只算动作后缀（H=50 个 token）。论文 4090 实测：图像编码 14 ms + 观测前向 32 ms + 10 步动作 27 ms ≈ 73 ms。
5. 实时性账：50 Hz、H=50 → 一个 chunk 覆盖 1 s；推理延迟 $d$ 期间机器人在执行旧 chunk，π0.7 训练时模拟 0–12 步延迟（50 Hz 下最多 240 ms）做 real-time chunking。
6. 时间条件注入：π0 用 MLP 拼接 time embedding；π0.5 起用 adaRMSNorm（openpi `pi05` 分支）。

### D11. FAST 动作 tokenizer

骨架（FAST §4、表 1）：
1. 为什么朴素分箱在高频失效：相邻时间步差异趋零，下一个 token 的边际信息量趋零，自回归训练的有效信号塌缩。
2. 步骤：按 1%/99% 分位数归一化到 $[-1,1]$ → 每维做 DCT $C_k = \sum_{n} a_n\cos[\frac{\pi}{N}(n+\frac12)k]$ → 乘 $\gamma$ 取整（高频系数大多变 0）→ 低频优先跨维展平 → BPE（词表 1024）。
3. 1 秒 chunk 的 token 数：BridgeV2（5 Hz、7 维）35→20；DROID（15 Hz、7 维）105→29；T 恤折叠（50 Hz、14 维）700→53。规律：约 30 token/臂，与频率无关。
4. 代价：自回归解码一个 chunk 约 750 ms，对比 π0 diffusion/flow 约 100 ms；收益：训练收敛快约 5×。这正是 π0.5 / KI 「预训练用 FAST 离散 token、动作专家用 flow matching」的动因。

### D12. 单目深度 → 度量 3D（SpatialVLM 数据管线）

针孔模型反投影：$X = (u-c_x)Z/f_x$，$Y=(v-c_y)Z/f_y$；两物体点云质心距离即「定量空间 QA」的答案。讲清误差来源：单目深度的尺度、相机内参估计。这是通用背景，一小节即可。出处：SpatialVLM §3（需对照原文看他们怎么估计内参）。

---

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| OCR 精度约 97% | 压缩比 <10×（文本 token / 视觉 token） | DeepSeek-OCR 摘要 |
| 约 60% | 压缩比约 20× | 同上 |
| 96.5% / 10.5×；98.5% / 6.7× | Fox 600–700 文本 token 页，64 / 100 视觉 token | DeepSeek-OCR Fox 表 |
| 79.3% / 16.5×；91.5% / 10.6× | 1000–1100 文本 token 页，64 / 100 视觉 token | 同上 |
| 59.1% / 19.7×；87.1% / 12.6× | 1200–1300 文本 token 页，64 / 100 视觉 token | 同上 |
| 64 / 100 / 256 / 400 token | Tiny 512² / Small 640² / Base 1024² / Large 1280² | DeepSeek-OCR 表 1 |
| 80M + 300M ≈ 380M | DeepEncoder = SAM-base + CLIP-large | DeepSeek-OCR §3 |
| 激活 6/64 路由专家 + 2 共享，约 570M 激活 | DeepSeek3B-MoE-A570M 解码器 | 同上 |
| 20 万页/天 | 单张 A100-40G 生产数据 | 同上 |
| OmniDocBench（v1.0）编辑距离 0.221 / 100 token；0.127 / 795 token；MinerU2.0 0.133 / 6790 token | Small / Gundam 模式对比 | DeepSeek-OCR 表 |
| 256–1120 token/图；Qwen2-0.5B 作编码器 | DeepSeek-OCR 2 DeepEncoder V2：视觉 token 双向注意力 + 等量 causal flow query 因果注意力 | DeepSeek-OCR 2 §3 |
| 91.09 vs 87.36；阅读顺序编辑距离 0.057 vs 0.085 | DeepSeek-OCR 2 vs DeepSeek-OCR，OmniDocBench v1.5 | DeepSeek-OCR 2 表（WebFetch 摘要，需对原表） |
| 3–4× 压缩；prefill 4.8×、decode 4.4×、SFT 约 2× | Glyph，GLM-4.1V-9B-Base | Glyph 摘要与 §4 |
| 8× 压缩 → 128K 模型处理 1M token 任务 | Glyph 极限设置 | 同上 |
| 约 1/2 | 文本渲染成图后解码器输入 token 减半而精度不降（RULER、CNN/DailyMail） | Text or Pixels 摘要 |
| PPL 4.97（截断）vs 5.03–5.05（视觉） | 2.3× 压缩、续写 1000 token | Bad Autoencoding 论文 |
| Overall 公式 | ((1−TextEdit)×100 + TEDS + CDM)/3 | OmniDocBench README |
| 96.91 / 96.47 / 96.34 / 95.75 / 95.22 | TeleOCR 1.2B / OvisOCR2 0.8B / PaddleOCR-VL-1.6 0.9B / MinerU2.5-Pro 1.2B / GLM-OCR 0.9B，OmniDocBench v1.6 | OmniDocBench README 榜单（2026-09-11 更新） |
| 92.91 / 92.62 / 89.78 / 86.59 / 84.53 | Gemini 3 Pro / Gemini 3 Flash / Qwen3-VL-235B / GPT-5.2 / Kimi K2.5，v1.6 | 同上 |
| 93.04 / 90.77 / 90.25 / 89.95 / 85.66 / 85.74 | MinerU2.5 / dots.ocr / DeepSeek-OCR 2 / HunyuanOCR / Mistral OCR / olmOCR，v1.6 | 同上 |
| 90.67 | MinerU2.5，OmniDocBench v1.5 | MinerU2.5 论文 |
| 92.56 | PaddleOCR-VL，v1.5 | PaddleOCR-VL 论文（DeepSeek-OCR 2 表里引用为 92.86，口径不一致，待核） |
| 94.5 | PaddleOCR-VL-1.5，v1.5 | PaddleOCR-VL-1.5 摘要 |
| 94.62 | GLM-OCR，v1.5 | 二手转述，未核实原表 |
| 95.69 | MinerU2.5-Pro，v1.6（榜单 95.75） | MinerU2.5-Pro 摘要 |
| 1.2B（675M NaViT + 0.5B Qwen2）；缩略图 1036²；区域上限 2048·28² 像素 | MinerU2.5 结构 | MinerU2.5 §3 |
| 2.12 页/s、2337 token/s（A100-80G）；4.47 页/s、4938 token/s（H200） | MinerU2.5 + vLLM | MinerU2.5 表 |
| 1.22 页/s、1881 token/s；43.7 GB | PaddleOCR-VL，单 A100，vLLM | PaddleOCR-VL 论文 |
| 29M 图文对（1280·28²）+ 2.7M 指令样本（2048·28²） | PaddleOCR-VL 两阶段训练 | 同上 |
| 5.2 token/步 | GLM-OCR MTP 平均 | GLM-OCR 报告（二手转述，需对原文） |
| 5–11×；再 2× | Youtu-Parsing token 并行（≤64 候选）；query 并行（≤5 框） | Youtu-Parsing 摘要 |
| 82.4 ± 1.1（+14.2） | olmOCR 2（7B，GRPO + 单元测试奖励），olmOCR-Bench | olmOCR 2 摘要 |
| 1024 + 128 | PaliGemma 位置 token 与掩码 token 数 | PaliGemma §3 |
| 32×32 = 1024 | Kosmos-2 location token | Kosmos-2 §2 |
| 4 token/框 vs 15 | Rex-Omni 特殊坐标 token vs 对比写法 | Rex-Omni |
| 0.07% vs 2.01% | 目标平均面积占比：ScreenSpot-Pro vs ScreenSpot | ScreenSpot-Pro §3 |
| 18.9 / 16.5 / 1.6 / 0.8 | OS-Atlas-7B / UGround-7B / Qwen2-VL-7B / GPT-4o 在 ScreenSpot-Pro | ScreenSpot-Pro 表 |
| 48.1 | ScreenSeekeR（GPT-4o 规划 + OS-Atlas-7B 级联搜索，无训练） | 同上 |
| 38.1 | UI-TARS-72B，ScreenSpot-Pro | UI-TARS 表 |
| 43.6 / 87.1 | Qwen2.5-VL-72B，ScreenSpot-Pro / ScreenSpot | Qwen2.5-VL 报告 |
| 44.6 | GUI-Actor-7B（Qwen2.5-VL 主干），ScreenSpot-Pro | GUI-Actor 摘要 |
| 60.8；45.0 | OpenCUA-72B，ScreenSpot-Pro；OSWorld-Verified | OpenCUA |
| 61.1 | MolmoPoint，ScreenSpot-Pro | MolmoPoint 摘要 |
| 81.5；79.5 | Qwen-UI-Agent，ScreenSpot-Pro；OSWorld-Verified | Qwen-UI-Agent 摘要（2026-07） |
| 14.8M + 2.5M + 1.1M + 7.5M | UI-TARS grounding 数据：web / mobile / desktop 开源 + 私有 | UI-TARS §4 |
| 约 50B token | UI-TARS 训练量 | UI-TARS |
| 47.5 / 50.6 / 73.3 / 88.2 | UI-TARS-2：OSWorld / WindowsAgentArena / AndroidWorld / Online-Mind2Web | UI-TARS-2 摘要 |
| 532M ViT + 23B 激活 / 230B 总参 MoE | UI-TARS-2 底座 | UI-TARS-2 §2（底座名称待核） |
| 56.7 | EvoCUA，OSWorld | EvoCUA 摘要 |
| 72.36% | OSWorld 人类成功率 | OSWorld 官网 |
| 108 任务；中位 1.6 小时；平均 318 次工具调用（OSWorld 1.0 约 30） | OSWorld 2.0 | OSWorld 2.0 摘要 |
| 20.6% 二值 / 54.8% 部分分 | OSWorld 2.0 最好设置（Claude Opus 4.8，max thinking） | 同上 |
| 15.3%（10.7% 误判 + 4.7% 坏任务） | 150 个失败样本中判定错误的比例 | Mis-Score 论文 |
| 1024×768 | Anthropic computer use 建议截图分辨率 | Anthropic 文档 |
| 1000×1000 网格 | Gemini 2.5 Computer Use 动作坐标 | Gemini API 文档（经第三方文档转述） |
| 67.5 | Cambrian-S-7B，VSI-Bench | Cambrian-S 摘要 |
| 95% | 无时序、无空间推理的 bag-of-words 基线（NoSense）在 VSI-SUPER Recall 上 | 2511.16655 |
| 42% → 0% | 重复视频后 Cambrian-S 在 VSC 的平均相对准确率 | 同上 |
| 60.0 / 52.5 / 69.9 | Qwen3-VL-235B-A22B：VSI-Bench / ERQA / RefSpatial | Qwen3-VL 报告 |
| 68.7 / 85.6 | SenseNova-SI-InternVL3-8B：VSI-Bench / MindCube | SenseNova-SI |
| 256 bin；1%–99% 分位数；7-DoF | OpenVLA 动作离散化 | OpenVLA §3 |
| 970k 演示；21,500 A100-hours；约 6 Hz（4090，bf16，15 GB） | OpenVLA | OpenVLA |
| 3.3B = PaliGemma 3B + 300M 动作专家 | π0 | π0 §IV |
| H = 50；10 步 Euler；最高 50 Hz；10,000+ 小时数据；7 种机器人构型 / 68 任务 | π0 | π0 |
| 14 + 32 + 27 ≈ 73 ms | π0 推理（4090）：图像编码 / 观测前向 / 10 步动作 | π0 附录 D |
| 35→20、105→29、700→53 | FAST 1 秒 chunk token 数（Bridge / DROID / 50Hz 双臂） | FAST 表 1 |
| BPE 词表 1024；训练快 5×；推理约 750 ms vs 100 ms | FAST | FAST |
| 约 5B = Gemma3 4B + 400M 视觉 + 860M 动作专家；RTC 模拟 0–12 步延迟 | π0.7 | π0.7 §架构 |
| 16 层 vs 32 层 DiT；Cosmos-Reason2-2B（Qwen3-VL 架构）；20K 小时人类视频；相对 EEF 动作 | GR00T N1.7 vs N1.6 | Isaac-GR00T README |

---

## 4. 代表模型做法对照表

### 4.1 坐标 / 位置输出写法

| 模型 | 写法 | 范围 | 单框 token | 出处 |
|---|---|---|---|---|
| Kosmos-2 | 专用 location token，`[短语](<loc_tl><loc_br>)` | 32×32 bin | 2（左上、右下 bin，待核） | 2306.14824 |
| PaliGemma | `<locYYYY>` 专用 token | 1024 bin | 4（顺序 y 先 x 后，待核） | 2407.07726 |
| Florence-2 | 专用 location token | 1000 bin；box / quad / polygon | 4（box） | 2311.06242 |
| Qwen-VL / Qwen2-VL | 普通文本数字 | 归一化 [0,1000) | 按数字逐位切，十几个 | Qwen-VL 报告（本次未逐篇核） |
| Qwen2.5-VL / UI-TARS-1.5 | 普通文本数字，JSON | **resize 后输入图的绝对像素** | 同上 | 2502.13923；UI-TARS README_coordinates |
| Qwen3-VL | 普通文本数字，JSON；另有 9-DoF 3D 框 | 归一化 [0,1000] | 同上 | 2511.21631 |
| Gemini API | `box_2d: [ymin, xmin, ymax, xmax]` | 0–1000，y 在前 | 文本 | Gemini 文档 |
| Molmo | `<point x="" y="" alt="">` 文本 | 0–100 百分比（一位小数） | 文本 | 2409.17146 |
| Rex-Omni | 特殊 token | 0–999 | 4 | 2510.12798 |
| GUI-Actor / MolmoPoint | 不写坐标，`<ACTOR>` / pointing token 对视觉 token 做注意力选择，再细化 | patch → 子 patch | 1–3 个特殊 token | 2506.03143；2603.28069 |

### 4.2 文档解析模型

| 模型 | 形态 | 规模 | 视觉侧 | 解码侧 | v1.6 Overall |
|---|---|---|---|---|---|
| GOT-OCR2.0 | 端到端（不出版面） | 580M | 1024² → 256 token | Qwen-0.5B | 未上榜 |
| DeepSeek-OCR | 端到端，多分辨率模式 | 380M 编码器 + 3B MoE（A570M） | SAM-base → 16× conv → CLIP-L | DeepSeek3B-MoE | 未在 v1.6 表；v1.0 见 §3 |
| DeepSeek-OCR 2 | 端到端，视觉 token 语义重排 | 3B（榜单标注） | SAM-base + conv + Qwen2-0.5B 作编码器（causal flow query） | 同上 3B MoE | 90.25 |
| dots.ocr | 单 VLM 同时出版面 + 内容 | 1.2B 视觉 + 1.7B LLM | 自研视觉编码器（细节待核） | 1.7B | 90.77 |
| MinerU2.5 | 解耦两阶段，同一个 VLM | 1.2B | 675M NaViT（Qwen2-VL 初始化），2×2 合并 | Qwen2-0.5B，M-RoPE | 93.04 |
| MinerU2.5-Pro | 同上，只改数据 | 1.2B | 同上 | 同上 | 95.75 |
| PaddleOCR-VL / 1.5 / 1.6 | 外置版面模型（PP-DocLayoutV2：RT-DETR + 6 层 pointer network 出阅读顺序）+ 区域 VLM | 0.9B | NaViT 式（Keye-VL 初始化），2 层 MLP、merge 2 | ERNIE-4.5-0.3B，3D-RoPE | 94.18 / 94.93 / 96.34 |
| GLM-OCR | 外置 PP-DocLayout-V3 + 区域 VLM | 0.9B | 0.4B CogViT | 0.5B GLM + MTP | 95.22 |
| HunyuanOCR | 端到端，多任务（含翻译、字幕） | 1B | Native ViT + MLP adapter | 轻量 LLM | 89.95 |
| olmOCR / olmOCR 2 | 端到端整页 → 文本 | 7B（Qwen2.5-VL 微调，待核） | — | — | 85.74（olmOCR） |
| Gemini 3 Pro / Qwen3-VL-235B / GPT-5.2 | 通用 VLM | — / 235B / — | — | — | 92.91 / 89.78 / 86.59 |

### 4.3 GUI agent

| 模型 | 底座 | 坐标 | 历史 / 上下文 | 训练 | 代表分数 |
|---|---|---|---|---|---|
| CogAgent | CogVLM 18B + 高分辨率 cross-attn 分支 | 文本 | — | SFT | — |
| SeeClick | Qwen-VL 9.6B（待核） | 文本，归一化 | — | grounding 预训练 | ScreenSpot 首发 |
| OS-Atlas-7B | Qwen2-VL | 文本 | — | 跨平台 grounding 预训练 | ScreenSpot-Pro 18.9 |
| UI-TARS-72B | Qwen2-VL | 归一化（论文） | 保留最近若干截图（N 待核） | 50B token SFT + 反思 DPO | ScreenSpot-Pro 38.1；OSWorld 24.6（50 步） |
| UI-TARS-1.5 | Qwen2.5-VL | 绝对像素（smart_resize 后） | — | 未公开论文 | — |
| UI-TARS-2 | Seed 系 MoE（23B 激活 / 230B） | — | working memory + episodic 摘要 | CT → SFT → 多轮 PPO → 参数插值合并 | OSWorld 47.5；AndroidWorld 73.3 |
| OpenCUA-72B | Qwen2.5-VL 系（待核） | — | — | 22.6K 人工任务 + reflective CoT | OSWorld-Verified 45.0；ScreenSpot-Pro 60.8 |
| GUI-Actor-7B | Qwen2.5-VL | 无坐标，注意力头 | — | SFT | ScreenSpot-Pro 44.6 |
| EvoCUA | 多尺度（待核） | — | — | 合成任务演化 + RL | OSWorld 56.7 |
| Qwen-UI-Agent | Qwen 系（待核） | — | >100 轮 | >10K 并发环境在线 RL；GUI+CLI 混合动作 | OSWorld-Verified 79.5；ScreenSpot-Pro 81.5 |
| Fara-1.5 | Qwen3.5 4B/9B/27B | 像素坐标（Fara-7B 如此，1.5 待核） | — | FaraGen1.5 合成 + 三种 verifier | Online-Mind2Web 63.4（9B）/ 72.3（27B） |
| Claude computer use | — | 缩放后截图上的像素 | — | 不公开 | 不引用聚合站分数 |
| Gemini 2.5 Computer Use | — | 1000×1000 网格 | — | 不公开 | — |

### 4.4 VLA

| 模型 | VLM 底座 | 动作表示 | 动作头 | 关键数字 |
|---|---|---|---|---|
| RT-2 | PaLI-X / PaLM-E（55B 级） | 256 bin 文本 token | 无（直接 LM 头） | — |
| OpenVLA | Llama 2 7B + DINOv2/SigLIP | 256 bin，覆盖最少用 token | 无 | 约 6 Hz |
| π0 | PaliGemma 3B | 连续 action chunk，H=50 | 300M flow matching 专家（独立权重，共享注意力） | 73 ms / chunk |
| π0.5 | PaliGemma 系 | 预训练 FAST 离散 token；后训练 flow | flow matching 专家 | — |
| π0.7 | Gemma3 4B | 连续，50 步 chunk；KI 训练（backbone 学 FAST） | 860M flow 专家，adaRMSNorm 注入时间 | 约 5B；RTC 0–12 步延迟 |
| GR00T N1 → N1.7 | Eagle-2 → Eagle-Block2A-2B → Cosmos-Reason2-2B（Qwen3-VL 架构） | 连续；N1.7 相对 EEF | flow matching DiT（N1.6 32 层，N1.7 16 层） | N1.7 3B |
| Gemini Robotics 1.5 | Gemini | 不公开 | 不公开 | Motion Transfer 跨本体 |

---

## 5. 常见误解与澄清

1. **「Qwen 系 grounding 一直是 0–1000 归一化」**。Qwen-VL / Qwen2-VL 是归一化；Qwen2.5-VL 改成 resize 后输入图上的绝对像素；Qwen3-VL 又改回 [0,1000]。解析输出前先确认模型版本，否则框整体偏移或缩放错。出处：2502.13923、2511.21631。
2. **「绝对坐标 = 原图像素」**。Qwen2.5-VL / UI-TARS-1.5 的绝对坐标是在 `smart_resize` 之后的图上，要乘 $w/w'$ 映射回原图（UI-TARS README_coordinates）。部署时改了 max_pixels，映射系数就变。
3. **「Gemini 的框是 [x1,y1,x2,y2]」**。是 `[ymin, xmin, ymax, xmax]`，y 在前，0–1000。
4. **「DeepSeek-OCR 证明视觉 token 存文本比文本 token 更高效」**。论文测的是 Fox 上 600–1300 token 英文页的 OCR 重建精度，不是语言建模或长上下文理解。反方：同等压缩比下 mean pooling / 层次化文本编码器不输（2512.03643）；VTCBench 显示多数 VLM 能读出压缩文本，却理解不了长上下文（2512.15649）。
5. **「通用大 VLM 做文档解析最好」**。OmniDocBench v1.6 上 0.8–1.2B 的专用模型（96.9–95.2）明显高于 Gemini 3 Pro（92.91）、Qwen3-VL-235B（89.78）、GPT-5.2（86.59）。
6. **「OmniDocBench 分数跨版本、跨论文可比」**。v1.0 按中英文分组、v1.5 改 Overall 公式、v1.6 加 296 页难样本并换 MGAM 匹配、v1.7 又更新。同一个 MinerU2.5：v1.5 论文 90.67，v1.6 榜单 93.04。PaddleOCR-VL 的 v1.5 分数在自家论文（92.56）和 DeepSeek-OCR 2 的表（92.86）里也不同。
7. **「端到端 = 一个模型一次出整页」**。PaddleOCR-VL、GLM-OCR 都外挂了检测式版面模型，严格说是 pipeline；MinerU2.5 是同一个 VLM 分两阶段调用。分类要按「版面由谁出、识别粒度多大」来分。
8. **「GUI grounding 就是目标检测」**。目标极小（ScreenSpot-Pro 0.07% 面积）、多为图标、靠指令语义区分；且在线任务的失败主要是验证/规划，不是点错（2607.28367）。
9. **「token 上限内分辨率越高越好」**。截图 token 随面积线性增长，历史截图叠加后上下文爆炸（D7）；反过来，压到 1280 token 时 4K 屏一个 token 覆盖约 82 px，比典型目标还大（D2）。实践是缩略图全局定位 + 局部放大（ScreenSeekeR、zoom-in 类方法）。
10. **「OSWorld 已超过人类，computer use 解决了」**。OSWorld 1.0 平均约 30 次工具调用；OSWorld 2.0 中位 1.6 小时任务，最好的设置二值成功率只有 20.6%。聚合站上的 OSWorld-Verified 「86.1%」之类数字没有一手出处，不引用。
11. **「VLA = VLM 直接输出动作 token」**。只对 RT-2 / OpenVLA 成立。π0 系、GR00T 用连续 flow matching / DiT 动作头；离散 token（FAST）在 π0.5 / KI 里只用于训 backbone。
12. **「π0 论文公式和 openpi 代码一致」**。论文：$\tau=0$ 是噪声、正文 $u=\epsilon-A$、从 0 积到 1；代码：$t=1$ 是噪声、$u=\epsilon-A$、$dt=-0.1$ 从 1 积到 0。照论文实现会出符号错误。
13. **「空间推理榜单分数高 = 空间理解强」**。VSI-SUPER Recall 能被 bag-of-words 基线做到 95%；视频重复播放后 Cambrian-S 计数崩到 0%（2511.16655）。ReVSI 指出点云标注伪影和稀疏采帧导致许多题实际不可答（2604.24300）。

---

## 6. 候选文章

> 「通用 vs 模型特有」判断：本专栏是知识类，所有篇目以通用机制为主线，具体模型只作例子。DeepSeek-OCR 不另开连载，作为「视觉-文本压缩」一篇的主案例。

### A1. 坐标就是文本：VLM 输出框和点的六种写法与各自的代价
- kind：generic；优先级 1
- 要点：Pix2Seq 起源；专用 location token（Kosmos-2 / Florence-2 / PaliGemma / Rex-Omni）vs 普通文本数字（Qwen 系 / Gemini / Molmo）；归一化 vs 绝对坐标与 resize 耦合（Qwen2.5-VL → Qwen3-VL 的来回）；多目标的输出顺序；掩码的两条路（PaliGemma VQ-VAE 码字 vs `[SEG]` + SAM 解码器）。
- 推导：D1 量化误差与 token 开销；D2 smart_resize 映射。
- 前置：tokenizer 与词表扩展；视觉 token 数公式（引用专栏编码器篇）。
- 资料：充足（论文 + 官方代码 + API 文档）；Kosmos-2 / PaliGemma 单框 token 数需对原文。

### A2. 不写坐标也能指：把定位做成对视觉 token 的注意力选择
- kind：generic；优先级 2
- 要点：文本坐标的三个毛病（GUI-Actor 总结：缺空间监督、单点监督过严、patch 粒度与像素坐标错配）；`<ACTOR>` 注意力头 + verifier；MolmoPoint 分层选择（patch → 子 patch）；RULER token 与 I-MRoPE（宽高维 RoPE 频率分配均衡）；LISA / Sa2VA / SAM 3 Agent 的「LLM 找、分割模型描边」分工。
- 推导：注意力选择的训练目标（对 patch 的交叉熵 / 多正例）；patch 粒度 28 px 与目标大小对比。
- 前置：A1；M-RoPE（引用站内 RoPE 笔记与编码器篇）。
- 资料：GUI-Actor、MolmoPoint 有论文与代码；RULER 只看了摘要，需精读。

### A3. 文档解析的两条路：版面 + 区域识别的流水线，和整页一次输出
- kind：lineage；优先级 1
- 要点：Donut / Nougat → GOT → dots.ocr / olmOCR（整页）→ MinerU2.5 / PaddleOCR-VL / GLM-OCR（两阶段）；版面输出格式（bbox、类别、旋转、阅读顺序）；阅读顺序怎么建模（pointer network vs 生成序号）；OmniDocBench 指标与版本；2026 榜单显示小专用模型胜出；MinerU2.5-Pro「只改数据」的启示。
- 推导：D4 计算账；D5 Overall 公式。
- 前置：A1（版面 bbox 也是坐标输出）；编码器篇的 NaViT / 原生分辨率。
- 资料：充足（论文 + OmniDocBench README 榜单 + 开源代码）。

### A4. 把文字渲染成图再读：视觉-文本压缩的账本与反方证据
- kind：generic（以 DeepSeek-OCR 为主案例）；优先级 1
- 要点：DeepEncoder 结构与 token 账；压缩比定义与 Fox 曲线；Gundam 多视图；「遗忘机制」设想；Glyph 的渲染参数搜索与 3–4×；Text or Pixels 的「减半」；反方三连（Bad Autoencoding、VTCBench、vision token 容量 scaling law）；DeepSeek-OCR 2 的 causal flow 重排。
- 推导：D3 全部；KV 节省 = $\rho\times$ 每 token KV（引用站内显存账本）。
- 前置：A3；站内 serving cache / KV 账本；K3 第 6 篇、DeepSeek-V4.1 第 7 篇的视觉 token 压缩对照。
- 资料：充足；scaling law 论文只读了摘要，需精读其公式。

### A5. OCR 为什么能一步解码多个 token：MTP、区域并行与单元测试奖励
- kind：generic；优先级 2
- 要点：OCR 输出低条件熵 → 投机/多 token 解码接受率高；GLM-OCR MTP；Youtu-Parsing token / query 并行；PTP；Unlimited OCR 的 R-SWA 恒定显存；olmOCR 2 的单元测试奖励（为什么二值测试比编辑距离更适合作 RL 奖励）。
- 推导：D6；GRPO 优势计算（引用站内 RL 内容）。
- 前置：站内投机解码调研笔记；A3。
- 资料：中等（GLM-OCR、Youtu-Parsing、PTP 需精读正文核实接受长度与实验设置）。

### A6. GUI agent 的一步：截图怎么变 token、动作怎么变字符串、历史怎么截断
- kind：generic；优先级 1
- 要点：统一动作空间（UI-TARS 表）；坐标系约定（Qwen2.5-VL 绝对、Qwen3-VL / Gemini 1000 网格、Anthropic XGA 缩放）；截图 token 账；历史截图保留与摘要（UI-TARS-2 working / episodic memory）；GUI+CLI 混合动作（UI-TARS-2 GUI-SDK、Qwen-UI-Agent）。
- 推导：D2、D7。
- 前置：A1；站内 serving cache（前缀复用对多轮截图的意义）。
- 资料：充足（论文 + UI-TARS 代码 + API 文档）；UI-TARS 历史窗口 N 需查正文。

### A7. GUI grounding 卡在高分辨率：从 ScreenSpot 的 2.01% 到 ScreenSpot-Pro 的 0.07%
- kind：generic；优先级 2
- 要点：两个 benchmark 的目标尺寸统计；token 上限下目标小于一个 token 的计算；三条解法：级联搜索 / zoom-in（ScreenSeekeR）、RL 奖励塑形（Visual-RFT IoU、GUI-G² 高斯奖励、GTA1 测试时扩展）、无坐标注意力头（链接 A2）；分数演进 0.8 → 18.9 → 38.1 → 44.6 → 60.8 → 81.5。
- 推导：D2 实算；D8 奖励设计。
- 前置：A1、A6。
- 资料：中等；GUI-G² 奖励公式、GTA1 需精读。

### A8. 从轨迹 SFT 到多轮 RL：computer-use agent 的训练配方怎么演进
- kind：lineage；优先级 2
- 要点：SeeClick → OS-Atlas / UGround（grounding 数据）→ Aguvis（grounding 与 planning 分阶段）→ UI-TARS（感知数据、ActRe 反向标注 thought、反思 DPO）→ UI-TARS-2（数据飞轮、PPO 稳定化、异步 rollout、参数插值）→ OpenCUA / EvoCUA / Qwen-UI-Agent（开源数据、合成任务演化、万级并发环境）。
- 推导：D9（GAE 解耦与长度自适应、value pretraining、clip higher、参数插值）。
- 前置：站内 PPO/GRPO 相关；K3 第 10 篇的 RL serving（沙箱 / rollout 系统部分可链接）。
- 资料：充足；UI-TARS-2 公式需对原文抄写；Qwen-UI-Agent 只读了摘要。

### A9. computer-use 基准该怎么读：OSWorld、AndroidWorld、ScreenSpot 各考什么，分数为什么会失真
- kind：generic；优先级 3（可并入 A8 末节）
- 要点：单步 grounding vs 在线任务；OSWorld 369 任务（待核）与人类 72.36%；OSWorld-Verified 与 OSWorld 2.0；评测器误判 15.3%；聚合站榜单为何不能引用。
- 推导：无重推导，给一张「任务长度 × 成功率」对照表。
- 资料：中等（OSWorld 官方榜单是动态加载，未抓到具体条目）。

### A10. VLM 的空间推理怎么补：合成 3D 问答、接几何编码器、还是直接输出 3D 框
- kind：generic；优先级 3
- 要点：SpatialVLM 的数据管线；VSI-Bench 的任务构成；Spatial-MLLM / VLM-3R 的双编码器（VGGT 主干）；Qwen3-VL 9-DoF 3D 框；SenseNova-SI 的数据 scaling；评测反思（NoSense、ReVSI）。
- 推导：D12 针孔反投影；9-DoF 框参数化。
- 前置：A1。
- 资料：中等；方法多、结论不稳，适合写成「问题 + 三条路线 + 证据强弱」结构。

### A11. 动作怎么变 token：从 256 个分箱到 DCT + BPE
- kind：generic（VLA 边界篇 1）；优先级 2
- 要点：RT-2 / OpenVLA 分箱与词表覆盖；高频下边际信息趋零；FAST 的 DCT 能量集中与 BPE；token 数对比；与音频 codec token 的类比（链接专栏音频篇）；离散化的推理代价（750 ms）。
- 推导：D11。
- 前置：A1（同为「连续量 → 离散 token」）；BPE。
- 资料：充足（论文 + openpi 里的 FAST tokenizer 代码）。

### A12. 给 VLM 挂一个 flow matching 动作专家：注意力掩码、KV 复用与知识隔离
- kind：generic（以 π0 系为主案例，VLA 边界篇 2）；优先级 2
- 要点：π0 结构（独立权重的动作专家，只在注意力层与 VLM 交互）；三块注意力掩码；前缀 KV 缓存 + 10 步只算后缀；论文与 openpi 的符号约定；π0.5 的离散预训练 → flow 后训练；Knowledge Insulation 的 stop-gradient；π0.7 的 RTC 与上下文条件；GR00T 的 DiT 头。和 omni 模型的「Thinker–Talker」、统一生成模型的 MoT 结构放一张图对比（链接专栏 omni / 生成篇）。
- 推导：D10。
- 前置：A11；扩散 / flow matching 基础（专栏生成篇）；站内 serving cache。
- 资料：充足（π0 论文 + openpi 代码）；π0.7 只看了架构节。

### A13. 动手：把 Qwen2.5-VL / Qwen3-VL 的框画回原图，算清每一步的 token
- kind：hands-on；优先级 2
- 要点：跑 `smart_resize`；同一张截图在不同 max_pixels 下的 token 数；分别解析绝对 / 归一化坐标并画框；实测一个框的 token 数；Gemini 的 y 在前格式转换。
- 推导：D1、D2 的代码版。
- 前置：A1。
- 资料：充足（HF processor 代码 + UI-TARS README 代码）。

---

## 7. 最该画的图

1. **同一个框的六种写法**（A1）：一张截图上一个框，列出 Kosmos-2 / PaliGemma / Florence-2 / Qwen2.5-VL / Qwen3-VL / Gemini / Molmo / Rex-Omni 的输出字符串和 token 数。回答：写法差在哪、各花多少 token。
2. **smart_resize 坐标映射**（A1、A6、A13）：原图 → resize 后的 28 px token 网格 → 模型输出的点 → 映射回原图，标出每一步的缩放系数。回答：绝对坐标为什么依赖 max_pixels。
3. **4K 截图在不同 token 上限下，一个 token 覆盖多大**（A7）：同一屏幕叠 28 px 网格（max 16384 vs 1280 token），把 ScreenSpot-Pro 平均目标（约 76 px）画上去。回答：高分辨率 grounding 难在哪。
4. **DeepEncoder 的 token 流水**（A4）：1024² → 4096 patch（window attn）→ 16× conv → 256（global attn）→ 3B MoE，每一级标 token 数与注意力类型。回答：为什么先局部再压缩再全局。
5. **压缩比–精度曲线**（A4）：Fox 表的 6 个点（64 / 100 token 两条线），旁边并排 Glyph 3–4×、Text or Pixels 2× 的工作点。回答：近无损的边界在哪。
6. **整页 vs 两阶段的计算流**（A3）：左边整页 5K token 一次前向；右边缩略图 1369 token + N 个区域并行。回答：两阶段省在哪、代价在哪。
7. **OmniDocBench v1.6 参数量–分数散点**（A3）：横轴参数量（对数），纵轴 Overall，专用模型与通用模型两种颜色。回答：小专用模型为什么能赢。
8. **GUI agent 单步循环 + 上下文增长**（A6）：截图 → token → thought → action → 执行器；下方堆叠条显示 T 步后上下文由哪些部分构成（保留 N 张截图）。回答：上下文花在哪。
9. **文本坐标 vs 注意力选择 head**（A2）：左边逐位生成数字；右边 `<ACTOR>` token 对 patch 网格的注意力热图 → 选 patch → 子 patch。回答：两种定位方式的输出空间差别。
10. **FAST 流程与 token 数柱状图**（A11）：动作曲线 → DCT 系数（大部分为 0）→ 展平 → BPE；旁边 35/105/700 vs 20/29/53。回答：为什么高频动作适合压缩后再离散。
11. **π0 注意力掩码块矩阵 + KV 复用时间线**（A12）：三块掩码；下方时间线：前缀一次、10 次后缀积分、chunk 执行与下一次推理重叠（RTC）。回答：动作专家每步算多少、延迟怎么藏。
12. **输出模态接口总图**（专栏总览可复用）：一个 LLM 主干，输出端分别接文本头、坐标 token、`[SEG]` → SAM、动作 token、flow 动作专家。回答：「输出不是文字」时各家怎么接。

---

## 8. 2025H2–2026 新进展（按时间）

- 2025-07-21 GUI-G² 高斯奖励（2507.15846）；2025-07-08 GTA1（2507.05791）。
- 2025-08-12 OpenCUA（2508.09123），OSWorld-Verified 45.0、ScreenSpot-Pro 60.8。
- 2025-08 dots.ocr 开源（论文 2512.02498 于 2025-12 挂出）。
- 2025-09 MinerU2.5（2509.22186）；UI-TARS-2（2509.02544）；2025-09-25 OmniDocBench v1.5。
- 2025-10 PaddleOCR-VL（2510.14528）；Rex-Omni（2510.12798）；RULER / I-MRoPE（2510.03230）；Gemini Robotics 1.5（2510.03342）；Gemini 2.5 Computer Use；2025-10-21 DeepSeek-OCR（2510.18234）；Glyph（2510.17800）；Text or Pixels（2510.18279）；olmOCR 2（2510.19817）。
- 2025-11 Cambrian-S（2511.04670）及反驳（2511.16655）；SenseNova-SI（2511.13719）；π*0.6 / RECAP（2511.14759）；SAM 3（2511.16719）；HunyuanOCR（2511.19575）；Qwen3-VL 技术报告（2511.21631，坐标改回 0–1000）；G2VLM（2511.21688）；Fara-7B。
- 2025-12 *Optical Context Compression Is Just (Bad) Autoencoding*（2512.03643）；VTCBench（2512.15649）；FASTer（2512.04952）。
- 2026-01 Molmo2（2601.10611）；LightOnOCR（2601.14251，1B 端到端，未细读）；EvoCUA（2601.15876，OSWorld 56.7）；Youtu-Parsing（2601.20430）；DeepSeek-OCR 2（2601.20552）；PaddleOCR-VL-1.5（2601.21957）；GR00T N1.6（NVIDIA 称 CES 2026 发布；也有报道称 CoRL 2025 公布，日期待核）。
- 2026-01-28 vision token 识别极限 scaling law（2602.02539）；2026-02-27 AgenticOCR（2602.24134，只看到标题）。
- 2026-03 GLM-OCR（2603.10910）；Qianfan-OCR（2603.13398）；PTP 并行解码（2603.15206）；MolmoPoint（2603.28069）。
- 2026-04 MinerU2.5-Pro（2604.04771）；2026-04-10 OmniDocBench v1.6；2026-04-16 π0.7（2604.15483）；ReVSI（2604.24300）；2026-04-30 OmniDocBench v1.7。
- 2026-05 MolmoAct2（2605.02881）；Qwen3-VL-Seg（2605.07141）。
- 2026-06 PaddleOCR-VL-1.6（2606.03264，v1.6 96.33）；Fara-1.5（2606.20785）；World Action Models 综述（2606.20781）；Unlimited OCR（2606.23050）；2026-06-26 OSWorld 2.0 上线，论文 2606.29537（2026-07）。
- 2026-07 OvisOCR2（2607.13639，0.8B，v1.6 96.47）；Qwen-UI-Agent（2607.28227）；Mis-Score 审计（2607.28367）。
- 2026-08 SPIRAL（2608.02109，ACM MM 2026 Oral）；TeleOCR（2608.12898，v1.6 96.91，ICDAR 2026 Sci-ImageMiner 第一）。
- 2026-09 Efficient GUI Agents 系统综述（2609.02309，EMNLP 2026 workshop）；2026-09-11 OmniDocBench 榜单加入 TeleOCR、OvisOCR2、Unlimited-OCR。
- GR00T N1.7（Isaac-GR00T 仓库 GA 版本，Cosmos-Reason2-2B 底座、20K 小时人类视频、相对 EEF；发布日期未核实）。

趋势归纳（我的解读）：
1. 文档解析进入「数据工程 + 后训练」阶段：结构不变，靠数据与 RL 拉分（MinerU2.5-Pro、PaddleOCR-VL-1.6）；0.8–1.2B 专用模型全面压过通用旗舰。
2. 解码效率成为 OCR 新战场：MTP、token / query 并行、恒定显存注意力。
3. grounding 从「写坐标」向「选 token」迁移（GUI-Actor → MolmoPoint），坐标格式在 Qwen 内部又回到归一化。
4. computer use 训练靠万级并发环境的在线 RL；评测转向长时程（OSWorld 2.0）并开始审计评测器本身。
5. VLA 的共识结构是「VLM + 连续动作专家 + 离散 token 训 backbone」；2026 年分出 World Action Model 支线。

---

## 9. 待确认 / 没查到的点

- **Mistral OCR 3 / 4**：官方旧页面标注已被 Mistral OCR 4 取代，但 OCR 3/4 的发布日期、指标、是否开权重均未查到（本次搜索配额用尽）。
- **OSWorld-Verified 当前榜首**：官方页面数据动态加载，没抓到。聚合站（benchlm.ai 等）的「86.1% / 85%」无一手出处，不可引用。OSWorld 1.0 任务数 369 未在本次核实。
- **Kosmos-2**：一个框用几个 location token、GrIT 数据规模，需对原文 §2。
- **PaliGemma**：四个 loc token 的坐标顺序（y 先 x 后）需对原文。
- **Pix2Seq**：bin 数等量化超参未核实。
- **Shikra**：归一化小数的精度位数未核实。
- **Qwen-VL / Qwen2-VL / InternVL 的坐标格式**：按印象是 0–1000 归一化，本次未逐篇核实原文。
- **UI-TARS**：发布规模（2B/7B/72B）、历史截图保留张数 N；UI-TARS-2 底座的正式名称（WebFetch 摘要给的是 Seed-thinking-1.6，需对原文）。
- **DeepSeek-OCR 2**：OmniDocBench v1.5 对比表的各家数字来自 WebFetch 摘要，PaddleOCR-VL 92.86 与其自家论文 92.56 不一致，写文前需对原表。
- **GLM-OCR**：5.2 token/步、v1.5 94.62 来自二手转述，需对报告原文。
- **dots.ocr**：视觉编码器与 LLM 的初始化来源未核实。
- **olmOCR / olmOCR 2**：底座（Qwen2.5-VL-7B？）未核实。
- **GUI-G² 奖励公式、UI-TARS-2 的 length-adaptive λ 公式**：只读了摘要 / 二手摘要，需逐式对原文。
- **Gemini Computer Use 坐标网格**：来自第三方集成文档转述，需对 Google 官方文档。Anthropic 对 2026 新模型是否放宽 XGA 建议未核实。
- **GR00T N1.6 / N1.7 发布日期**：来源互相矛盾（CoRL 2025 vs CES 2026），N1.7 日期未查到。
- **π0 论文 v1 vs 后续版本**：符号问题是否在后续 arXiv 版本修正，未核实（本次核的是 v1 PDF）。
- **RoboBrain 2.5、AgenticOCR、LightOnOCR、Qianfan-OCR、OvisOCR2、FASTer**：只看到标题或摘要，内容未精读。
- 本次 WebSearch 配额（200 次）在调研中途耗尽，以上缺口需在 `/research-topic` 精读阶段用 WebFetch 或直接读 PDF 补齐。
