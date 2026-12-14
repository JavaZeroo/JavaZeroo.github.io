# VLM 训练配方、数据与评测

> 调研日期 2026-10-02。一手资料以 arXiv 原文为准，PDF 文本缓存在 scratchpad `vlmtrain/` 与 `papers/`（会话结束即失效，正文写作前按需重新下载）。所有「我的推算」「这是我的解读」都单独标出。
> 与兄弟调研的边界：编码器预训练与 token 数公式见 `vision-encoder.md`；坐标写法、OCR/文档解析模型见 `docs-grounding-agents.md`；视频帧预算与视频 benchmark 细节见 `video.md`；omni/语音见 `omni.md`、`audio-speech.md`。多模态 RL（GRPO/GSPO/奖励设计）只在本篇作为「训练阶段之一」出现，不展开。

## 0. 这一块回答 LLM 开发者的什么问题

LLM 开发者熟悉「预训练 → SFT → RL」和 Chinchilla 账本。换到 VLM，他会问五件事：

1. **阶段怎么排。** 一个现成的 LLM 和一个现成的 ViT，中间加个 projector，要分几段训？每段冻谁、喂什么、多少 token、多长序列？为什么 2023 年是两段、2025 年变成四五段、2026 年又在说「原生多模态、从头混」？
2. **loss 怎么算。** 图像 token 在不在 loss 里？「训练了 4.1T token」里有多少是有监督的？长短回答混在一起时 token 平均还对不对？packing 以后怎么归一化？
3. **数据从哪来、配多少。** caption 为什么要重写、交错图文为什么重要、OCR/图表/grounding 数据怎么造、长尾怎么补；文本数据要混多少才不掉 MMLU，为什么不同论文给出 5% 到 90% 的不同答案。
4. **长上下文怎么扩。** 从 8K 到 256K 的序列长度课程、长短数据回放比例。
5. **分数可信吗。** MMMU、MMBench、OCRBench 各测什么、怎么打分；不看图也能答、答案抽取、judge 模型、数据污染各让分数偏多少。

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 训练阶段的演化

| 子主题 | 核心机制 | 代表工作（全名 / arXiv / 年份 / 代码） |
|---|---|---|
| 两阶段：对齐 + 指令微调 | Stage 1 只训 projector（冻 ViT 与 LLM），用 caption 当「描述这张图」的回答；Stage 2 训 projector + LLM，ViT 始终冻结 | *Visual Instruction Tuning*（LLaVA），[2304.08485](https://arxiv.org/abs/2304.08485)，2023；CC3M 过滤成 595K 对、Instruct-158K；代码 `haotian-liu/LLaVA` |
| 两阶段 + 学术数据 + 格式提示 | 558K 对齐 + 665K 指令；在短答 VQA 后加 "Answer the question using a single word or phrase." 解决长短答冲突 | *Improved Baselines with Visual Instruction Tuning*（LLaVA-1.5），[2310.03744](https://arxiv.org/abs/2310.03744)，2023；单机 8×A100 约 1 天（约 6h 预训练 + 20h 指令微调） |
| 三阶段：中间插一段「高质量知识」 | Stage-1 对齐（558K）→ Stage-1.5 全参训高质量知识数据（4M，99.8% 为合成）→ Stage-2 单图 3.2M → OneVision 1.6M | *LLaVA-OneVision: Easy Visual Task Transfer*，[2408.03326](https://arxiv.org/abs/2408.03326)，2024 |
| 三阶段 + 渐进放大 LLM | Stage 1 MLP warmup → Stage 1.5 ViT 增量学习（小 LLM 上训好的 ViT 复用到大 LLM，大模型可跳过）→ Stage 2 全参指令微调；78B 只训约 120B token | *Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling*（InternVL 2.5），[2412.05271](https://arxiv.org/abs/2412.05271)，2024；代码 `OpenGVLab/InternVL` |
| 多阶段大规模预训练（「ViT 先行」） | ViT 单训 → 全参多模态预训练 → 长上下文预训练；token 数到 T 级 | Qwen-VL [2308.12966](https://arxiv.org/abs/2308.12966)；Qwen2-VL [2409.12191](https://arxiv.org/abs/2409.12191)（600B+800B=1.4T）；Qwen2.5-VL [2502.13923](https://arxiv.org/abs/2502.13923)（1.5T+2T+0.6T=4.1T） |
| 多阶段 + 冷却 + 长上下文激活 | ViT 2T+0.1T → joint pre-training 1.4T → joint cooldown 0.6T → long-context activation 0.3T（8K→128K） | *Kimi-VL Technical Report*，[2504.07491](https://arxiv.org/abs/2504.07491)，2025 |
| 多阶段 + 分域 scaling law | Stage 0 只训 MLP（16B）→ Stage 1 全参 3T → Stage 2 全参 240B、131K 序列 | *Seed1.5-VL Technical Report*，[2505.07062](https://arxiv.org/abs/2505.07062)，2025 |
| 多阶段 + 预训练末段灌 long-CoT | projector warmup 300B → ViT+projector 167B → 全参 1.4T → long-context SFT 550B（32K），共 2.4T | *MiMo-VL Technical Report*，[2506.03569](https://arxiv.org/abs/2506.03569)，2025 |
| 多阶段 + 推理中心的 RL | 8K 序列、全局 batch 1536、120K 步预训练 → 32K 长上下文 10K 步 → long-CoT SFT → RLCS | *GLM-4.5V and GLM-4.1V-Thinking*，[2507.01006](https://arxiv.org/abs/2507.01006)，2025 |
| 四段预训练 + 平方根归一化 | S0 只训 merger 67B → S1 全参 ~1T（8K）→ S2 ~1T（32K，提高纯文本占比）→ S3 100B（262,144） | *Qwen3-VL Technical Report*，[2511.21631](https://arxiv.org/abs/2511.21631)，2025-11 |
| 「原生多模态预训练」（单阶段联合，仍从预训练 LLM 初始化） | 一个预训练阶段同时喂纯文本和多模态数据，取代「先对齐再微调」；LLM 用 Qwen2.5/InternLM3 的 base 初始化 | *InternVL3*，[2504.10479](https://arxiv.org/abs/2504.10479)，2025-04（~200B token，文本:多模态=1:3）；*InternVL3.5*，[2508.18265](https://arxiv.org/abs/2508.18265)，2025-08（~250B token，1:2.5） |
| 原生多模态（LLM 预训练阶段就混视觉） | Llama 4「early fusion」，>30T token 混文本/图像/视频，最多 48 张图 | Meta 博客 *The Llama 4 herd*，2025-04-05（无论文） |
| 联合文本-视觉预训练（固定预算下早混、低比例） | 在 K2 基础上续训 ~15T 视觉+文本 token；消融：同等预算下早注入 10% 优于晚注入 50% | *Kimi K2.5: Visual Agentic Intelligence*，[2602.02276](https://arxiv.org/abs/2602.02276)，2026-02 |
| 原生多模态的 scaling law | 457 个从零训练的模型；early fusion（无编码器）与 late fusion 的 compute 指数几乎相同 | *Scaling Laws for Native Multimodal Models*，[2504.07951](https://arxiv.org/abs/2504.07951)，2025-04（Apple） |
| 多模态预训练的「物理」 | 早统一优于晚对齐，晚对齐出现 vision laziness；L70/U25/G5 配比 | *Towards Physics of Multimodal Pretraining*，[2608.05000](https://arxiv.org/abs/2608.05000)，2026-08（Meta FAIR） |
| 冻结与解冻的取舍 | 冻 LLM 不掉 0-shot 但伤 in-context learning；交错数据比 caption 对少掉 MMLU | *VILA: On Pre-training for Visual Language Models*，[2312.07533](https://arxiv.org/abs/2312.07533)，2023 |
| 架构 × 冻结 | 冻结骨干时 cross-attention 更好；解冻时 fully autoregressive 更好；解冻会发散，LoRA 稳定 | *What matters when building vision-language models?*（Idefics2），[2405.02246](https://arxiv.org/abs/2405.02246)，2024 |

### 1.2 训练目标、loss mask、归一化、packing

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 只对回答算 loss | 图像位置的 label 设为 `IGNORE_INDEX=-100`；system/user 回合同样 mask | LLaVA 式 (3)；代码 `llava/constants.py`（`IGNORE_INDEX=-100`、`IMAGE_TOKEN_INDEX=-200`），`llava/model/llava_arch.py:263` 给图像特征位置填 `IGNORE_INDEX`；Qwen2-VL §2.2 原文「tokens 包含图像 token，但只监督文本 token」 |
| 长短样本的 loss 权重 | token 平均（$w=N^0$）偏长回答；样本平均（$w=N^{-1}$）偏短回答；平方根平均（$w=N^{-0.5}$）折中 | InternVL 2.5 §4（square averaging）；InternVL3 式 (6)(7)；InternVL3.5 式 (2)；Qwen3-VL「从 per-sample loss 改为 square-root-normalized per-token loss」；Molmo2 对视频 caption 固定权重 0.1、pointing 0.2，其余按 $\sqrt{n}$ 启发式 |
| 梯度累积下的归一化 | 正确做法：所有 micro-batch 的 loss 求和除以全局非 padding token 数，而不是各 micro-batch 均值的均值 | HF 博客 *Fixing Gradient Accumulation*，2024-10-16 |
| 多模态 packing | 把多个短样本拼成一条长序列，块对角注意力，样本间不可见 | InternVL 2.5 §4.2（select/search/pack/maintain）；Qwen2.5-VL（按 LLM 输入长度动态打包到 8192/32768）；Eagle 2（balance-aware greedy knapsack，packing 提速 2–3×）；LLaVA-OV-1.5（离线并行 packing，85M 样本 11× 压缩）；Molmo2（DP 求解二维装箱 + message tree，15× 训练效率）；Open-Qwen2VL（多模态 sequence packing 到 4096） |
| 视觉侧负载均衡 | 按每张图 FLOPs 降序贪心分配到当前最轻的 GPU，组内（128–256 GPU）均衡 | Seed1.5-VL §5.1.2 |

### 1.3 数据

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 重写 caption（dense caption） | 用强 VLM 生成长描述，再蒸馏出 captioner 扩量 | *ShareGPT4V*，[2311.12793](https://arxiv.org/abs/2311.12793)：GPT-4V 100K（平均 942 字符）→ Share-Captioner 1.2M；*DenseFusion-1M*，[2407.08303](https://arxiv.org/abs/2407.08303)：把 OCR/检测/tagging 等视觉专家结果喂给 GPT-4V 得 100K，再扩到 1M；*CapsFusion*，[2310.20550](https://arxiv.org/abs/2310.20550)；*What If We Recaption Billions of Web Images with LLaMA-3?*，[2406.08478](https://arxiv.org/abs/2406.08478)；LLaVA-OV 用 LLaVA-NeXT-34B 重写 3.5M |
| 人工口述 caption（避免蒸馏闭源模型） | 标注员口述 60–90 秒 | *Molmo and PixMo*，[2409.17146](https://arxiv.org/abs/2409.17146)：PixMo-Cap 712K 图；*PerceptionLM*，[2504.13180](https://arxiv.org/abs/2504.13180)：2.8M 人工标注视频样本，不用闭源蒸馏 |
| 交错图文 | 网页/书/PDF 中图文按顺序排列；比 caption 对更接近纯文本分布 | *Multimodal C4*（MMC4），[2304.06939](https://arxiv.org/abs/2304.06939)：101.2M 文档、571M 图、43B token，图按 CLIP 相似度插入句子；*OBELICS*，[2306.16527](https://arxiv.org/abs/2306.16527)：141M 网页、353M 图、115B token，保留原文结构；*OmniCorpus*，[2406.08418](https://arxiv.org/abs/2406.08418)：8.6B 图、1,696B 文本 token；*MINT-1T*，[2406.11271](https://arxiv.org/abs/2406.11271)：1T 文本 token、3.4B 图，含 PDF 与 arXiv |
| 长尾与概念均衡 | 按类/概念上限截断或逆频率加权 | Seed1.5-VL §3.1.1（BioTrove 沙盒实验，低于均值 50% 的域复制 alt-text）；LLaVA-OV-1.5（MetaCLIP 500K 概念嵌入 top-k 近邻 + 逆频率采样得 85M）；Cambrian-1 每源上限 t=250k–350k |
| OCR / 文档 / 图表 | 合成渲染、PDF 解析、HTML 结构化目标、代码驱动合成 | Qwen2.5-VL「QwenVL HTML」格式（`data-bbox`、表格、图表、公式、乐谱、化学式）；Qwen3-VL OCR 30M in-house + 29 种语言 + 3M PDF + 4M 内部文档；GLM-4.1V OCR 220M 图；*CoSyn*，[2502.14846](https://arxiv.org/abs/2502.14846)（让 LLM 写渲染代码造文本密集图）；MiniCPM-V 4.5，[2509.18154](https://arxiv.org/abs/2509.18154)（对文档文字区域加不同强度的破坏，统一 OCR 与知识学习） |
| grounding / 计数 | 坐标写成文本 token | Qwen2-VL 归一化 [0,1000)；Qwen2.5-VL 绝对像素坐标；Qwen3-VL 回到归一化 [0,1000]（理由：对分辨率与宽高比变化更鲁棒）；GLM-4.1V 40M 自然图 grounding + 140M+ GUI QA；Seed1.5-VL grounding 48M 样本 / 41B token |
| 指令数据集合 | 汇总数百个公开数据集、统一格式、清洗、去重、去污染 | LLaVA-665K；The Cauldron（Idefics2，50 个数据集）；Cambrian-7M（[2406.16860](https://arxiv.org/abs/2406.16860)）；LLaVA-OV 3.2M+1.6M；MAmmoTH-VL 12M（[2412.05237](https://arxiv.org/abs/2412.05237)）；Infinity-MM（[2410.18558](https://arxiv.org/abs/2410.18558)）；*FineVision*，[2510.17269](https://arxiv.org/abs/2510.17269)：24.3M 样本、200+ 源、对 66 个 benchmark 去污染；*Bee / Honey-Data-15M*，[2510.13795](https://arxiv.org/abs/2510.13795)：15M QA + 短/长双层 CoT；LLaVA-OV-1.5-Instruct 22M |
| 数据质量 | 少量噪声数据就会导致重复输出；LLM 打分 + 规则过滤 | InternVL 2.5 §4.3；*20/20 Vision Language Models*，[2605.11405](https://arxiv.org/abs/2605.11405)（固定架构与算力只改数据，20 个 benchmark 平均 +11.7pp） |
| 不丢纯文本能力 | 混文本数据、冻 LLM、加文本 SFT、单独「文本恢复」阶段 | DeepSeek-VL（[2403.05525](https://arxiv.org/abs/2403.05525)，语言:多模态≈7:3）；MM1（[2403.09611](https://arxiv.org/abs/2403.09611)，caption/交错/文本 = 45/45/10）；NVLM（[2409.11402](https://arxiv.org/abs/2409.11402)，高质量文本 SFT 后文本数学/代码平均 +4.3）；Llama 3 vision（[2407.21783](https://arxiv.org/abs/2407.21783)，冻结 LLM、只训 cross-attention）；Nemotron Nano V2 VL（[2511.03929](https://arxiv.org/abs/2511.03929)，SFT Stage 3 只用代码推理数据 1M 样本 / 15B token 恢复 LiveCodeBench） |

### 1.4 长上下文多模态训练

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 序列长度课程 | 8K → 32K → 128K/256K，逐段加长视频、长文档、长 agent 轨迹 | Qwen2.5-VL（8192→32768）；Qwen3-VL（8K→32K→262,144）；Kimi-VL（8K→128K）；Seed1.5-VL（32,768→131,072）；K2.5（4K→32,768→262,144） |
| 长短回放 | 长数据只占一部分，其余回放短数据 | Kimi-VL：每个子阶段 25% 长数据 + 75% 回放；Nemotron Nano V2 VL：Stage 2 复用 25% Stage 1 数据 |
| 视觉位置压缩 | 视觉 token 的位置步长 $\delta<1$ | InternVL3 V2PE：$\delta\in\{1,\tfrac12,\dots,\tfrac1{256}\}$ 训练时随机、推理时按长度选（与 llm 专栏 PI 的关系见 §5） |
| 长上下文 post-training | 信息优先采样（先保全文本，再自适应降视觉）+ 渐进加长 | *Eagle 2.5*，[2504.15271](https://arxiv.org/abs/2504.15271)；*LongVILA*，[2408.10188](https://arxiv.org/abs/2408.10188)（MM-SP，256 GPU 训 2M 上下文） |

### 1.5 评测

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 综合 / 学科 | 大学水平多学科多选 + 开放题 | *MMMU*，[2311.16502](https://arxiv.org/abs/2311.16502)：11.5K 题、30 学科、183 子领域；*MMMU-Pro*，[2409.02813](https://arxiv.org/abs/2409.02813)：滤掉纯文本可答题、选项增到 10 个、加 vision-only 截图设置，共 3,460 题 |
| 能力维度 + 鲁棒打分 | 20 个叶子能力；CircularEval；LLM 选项抽取 | *MMBench*，[2307.06281](https://arxiv.org/abs/2307.06281)：3,217 题 |
| 视觉依赖的精选集 | 人工筛 1,500 题，提出 MG/ML 指标 | *MMStar*（Are We on the Right Way for Evaluating LVLMs?），[2403.20330](https://arxiv.org/abs/2403.20330) |
| 数学 | 6,141 例（testmini 1,000）；GPT-4 答案抽取 | *MathVista*，[2310.02255](https://arxiv.org/abs/2310.02255)；MATH-Vision [2402.14804](https://arxiv.org/abs/2402.14804) |
| OCR / 文档 / 图表 / 图解 | ANLS、relaxed accuracy | *OCRBench*，[2305.07895](https://arxiv.org/abs/2305.07895)（1000 题、5 类任务、29 个数据集）；*OCRBench v2*，[2501.00321](https://arxiv.org/abs/2501.00321)（10,000 题、31 场景、私有集 1,500 图）；*DocVQA*，[2007.00398](https://arxiv.org/abs/2007.00398)（50,000 题 / 12,000+ 图，ANLS）；*ChartQA*，[2203.10244](https://arxiv.org/abs/2203.10244)（9.6K 人写 + 23.1K 生成，数值 5% 容差）；*AI2D*（A Diagram Is Worth A Dozen Images），[1603.07396](https://arxiv.org/abs/1603.07396)（5,000+ 图、15,000 QA）；CharXiv [2406.18521](https://arxiv.org/abs/2406.18521) |
| 视频 | 900 视频、2,700 QA，短 <2min / 中 4–15min / 长 30–60min，可加字幕 | *Video-MME*，[2405.21075](https://arxiv.org/abs/2405.21075)（细节归 `video.md`） |
| 幻觉 | POPE：是/否轮询，random/popular/adversarial 三种负采样；HallusionBench：346 图、1,129 题，aAcc/fAcc/qAcc | *POPE*，[2305.10355](https://arxiv.org/abs/2305.10355)；*HallusionBench*，[2310.14566](https://arxiv.org/abs/2310.14566) |
| 视觉中心 | 不看图答不出 | MMVP（*Eyes Wide Shut?*，[2401.06209](https://arxiv.org/abs/2401.06209)）；BLINK [2404.12390](https://arxiv.org/abs/2404.12390)；CV-Bench（Cambrian-1，2,638 题） |
| 评测工具 | 生成式评测 + 规则匹配失败后用 LLM 抽取选项 | *VLMEvalKit*，[2407.11691](https://arxiv.org/abs/2407.11691)，代码 `open-compass/VLMEvalKit`；*LMMs-Eval*，[2407.12772](https://arxiv.org/abs/2407.12772)，代码 `EvolvingLMMs-Lab/lmms-eval`（50+ 任务；Lite 子集；LiveBench 防污染） |
| 评测的坑 | 不看图可答、MCQ 猜测、标签错误、污染、judge 不稳 | MMStar；Cambrian-1 §3.1；*DatBench*，[2601.02316](https://arxiv.org/abs/2601.02316)；*Both Text and Images Leaked!*（MM-Detect），[2411.03823](https://arxiv.org/abs/2411.03823)；FineVision §2.4 与 App. A.5；*VLM Judges Can Rank but Cannot Score*，[2604.25235](https://arxiv.org/abs/2604.25235)；*Do VLMs See or Guess?*，[2606.10400](https://arxiv.org/abs/2606.10400)；LLaVA-Critic [2410.02712](https://arxiv.org/abs/2410.02712)（开源 judge） |

## 2. 值得在文章里推导的东西

### D1. VLM 的训练目标：哪些位置有 loss（出处：LLaVA 式 (3)；InternVL3.5 式 (1)；Qwen2-VL §2.2）

骨架：

1. 一条样本是混合序列 $x=(x_1,\dots,x_L)$，其中一部分位置是图像 token（projector 的输出向量，**不在词表里**），一部分是文本 token。
2. 图像位置没有「下一个 token 的 id」可预测，所以 label 只能是 ignore。LLaVA 代码在拼接时给 `cur_image_features.shape[0]` 个位置填 `IGNORE_INDEX`（`llava_arch.py:263`）。
3. 对话样本里 system/user 的文本也 mask，只对 assistant 回答和结束符算 loss（LLaVA Table 2「only green tokens」；Kimi-VL SFT「supervision only on answers and special tokens」；InternVL3.5「for conversation samples, only response tokens」）。
4. 写成 $\mathcal{L}=-\sum_{i\in\mathcal{S}} w_i\log p_\theta(x_i\mid x_{<i})$，$\mathcal{S}$ 是被监督的位置集合。预训练阶段的 caption 数据，$\mathcal{S}$ 就是 caption 文本；交错数据，$\mathcal{S}$ 是所有文本段。
5. 反例（放进对照框）：Chameleon（[2405.09818](https://arxiv.org/abs/2405.09818)）这类离散图像 token 的生成模型，图像 token 也算 loss。本专栏的生成侧另讲。

### D2. token 账本：「训练了 X T token」里有多少有监督

1. Qwen2-VL §2.2 原文：累计 1.4T token「encompass not only text tokens but also image tokens…we only provide supervision for the text tokens」。K2.5 说「15T vision-text tokens」。
2. 每步 token 数 = seq_len × global batch（假设打满）。GLM-4.1V：$8192\times1536=12{,}582{,}912$ token/步，× 120,000 步 ≈ **1.51T** 个位置；长上下文段 $32768\times1536\times10{,}000\approx0.50$T。**我的推算**，论文只给步数与 batch；packing 有空位时是上界。
3. Seed1.5-VL Table 4：Stage 1 预算 3T、batch 71M token → 约 **42,250 步**；Stage 0 16B / 8.4M ≈ 1,900 步；Stage 2 240B / 71M ≈ 3,380 步（**我的推算**）。
4. 算力：LLM 部分按 $6N(T_{\text{text}}+T_{\text{img}})$ 计（图像 token 不算 loss，但前向反向照做），再加 ViT 的 FLOPs（公式见 `vision-encoder.md` §2.3）。有监督比例 $\rho=|\mathcal{S}|/L$；caption 数据里 $\rho$ 很低（一张图几百到上千 token，caption 几十 token）。这是「同样的 token 数，VLM 学到的文本信号比 LLM 少」的直接原因。
5. 链接 llm 专栏显存账本 / scaling law 笔记（`drafts/llm-arch/refs/scaling-laws.md` §2.2 的 $C\approx6ND$）。

### D3. 长短样本的 loss 权重：token 平均、样本平均、平方根平均（出处：InternVL 2.5 §4 公式；InternVL3 式 (7)；Qwen3-VL §1；Molmo2 §3）

骨架：

1. batch 内样本 $s$ 有 $N_s$ 个被监督 token，逐 token loss $\ell_{s,i}$。统一写法（InternVL 2.5）：
   $$\mathcal{L}=\sum_s\sum_{i=1}^{N_s}\frac{w_s}{\sum_{s'}N_{s'}w_{s'}}\,\ell_{s,i},\qquad w_s=N_s^{-\alpha}.$$
   （InternVL 原文写 $\frac{w_i}{\sum_j w_j}\mathcal{L}_i$，$i,j$ 遍历 token；这里把同一样本的 token 权重合并，是同一个式子。）
2. 样本 $s$ 的总权重 $\propto N_s\cdot N_s^{-\alpha}=N_s^{1-\alpha}$：
   - $\alpha=0$（token 平均）：总权重 $\propto N_s$，长回答主导；
   - $\alpha=1$（样本平均）：每个样本等权，长回答里每个 token 被稀释；
   - $\alpha=0.5$（square averaging）：总权重 $\propto\sqrt{N_s}$。
3. 任务 $k$ 的采样比例 $p_k$、平均长度 $n_k$ 时，其梯度份额约为 $\dfrac{p_k\,n_k^{1-\alpha}}{\sum_j p_j\,n_j^{1-\alpha}}$。示例（**数字是我构造的**）：MCQ 占 60%（$n=1$）、caption 35%（$n=500$）、视频 caption 5%（$n=4000$）：
   - $\alpha=0$：MCQ 0.16%，caption 46.6%，视频 53.3%；
   - $\alpha=0.5$：MCQ 5.2%，caption 67.5%，视频 27.3%；
   - $\alpha=1$：60% / 35% / 5%。
   这正是 Molmo2 说的「长输出样本即使很少被采样，也会成为 loss token 的大多数，拖累短答和选择题」，所以它对视频 caption 固定 0.1、pointing 0.2，其余按 $\sqrt n$ 启发式。
4. 推论：「数据配比按样本数」与「按 loss token 数」是两回事，论文的配比表要看口径（InternVL 2.5 的 4.92% 是 token 口径；Qwen2.5-VL SFT 的 50% 是条目口径）。
5. 归一化必须是全局的：梯度累积 / 数据并行时，分母要用所有 micro-batch、所有 rank 的权重和（HF *Fixing Gradient Accumulation*：先 `reduction="sum"` 再除以全局 `num_items`）。packing 后同一条序列里有多个样本，$N_s$ 按样本算，不按序列算。
6. 注意区分：GLM-4.1V 说「per-sample loss 比 per-token 更稳定」是 RL 阶段的结论（§5），和 SFT/预训练的这组权重不是同一个问题。

### D4. 多模态 packing 是二维装箱（出处：Molmo2 App.；Eagle 2 §2.3；InternVL 2.5 §4.2）

1. padding 浪费：batch 内 $B$ 条、最长 $L_{\max}$，有效率 $\eta=\sum_b L_b/(B\,L_{\max})$。图文混合时长度跨两三个数量级（纯文本几百，视频 16K+），$\eta$ 很低。Eagle 2：packing 提速 2–3×；LLaVA-OV-1.5：离线 packing 在 85M 样本上 11× 压缩。
2. VLM 有两个容量：LLM 的 token 数和 ViT 的 crop/patch 数。Molmo2 的目标：在 $T\le16384$、$I\le128$ 下最大化 $T+w_I\cdot I$（$w_I=30$），池子 $M=48$，DP 求解，长度按 32 取整量化；长上下文段放宽到 36,864 token / 384 图。
3. 贪心装箱的副作用：LLaMA-Factory 的朴素贪心把长样本和短样本分到不同包，配合 token 平均会让 loss 权重进一步失衡；Eagle 2 先按最少包数开箱，再每次放进当前最轻的箱（balance-aware greedy knapsack，附代码）。
4. 注意力：块对角 mask，用 varlen kernel 的 `cu_seqlens` 实现（FlashAttention 细节见 `drafts/llm-perf/refs/flash-attention.md`）；位置 id 每个样本重置；M-RoPE 的三维位置也要每样本各自算。
5. message tree（Molmo2）：同一视觉输入的多条标注当作分支，线性化后用 mask 禁止分支互看；平均 4 条标注，16,348 token 序列里装 3.8 个样本，15× 训练效率。

### D5. 文本数据比例：固定预算下的注入时间（出处：Kimi K2.5 Table 1）

1. 设总 token 预算 $B$ 固定，其中视觉 token 占 $v$。若前 $s$ 比例只训文本，此后视觉比例为 $r$，则 $v B=r(1-s)B\Rightarrow s=1-v/r$。
2. Table 1 三组：Early 10%:90%、Mid 20%:80%、Late 50%:50%。若 $v=10\%$，则 $s=0,\ 0.5,\ 0.8$（**我的推算**：论文只说「先训一段专门算好的纯文本 token 再引入视觉」，没给 $v$；三组比例与 $v=10\%$ 自洽）。
3. 结果：Early 在视觉知识 25.8 vs 24.2、视觉推理 43.8 vs 39.0、OCR 65.7 vs 61.5、文本知识 45.5 vs 43.1 上都优于 Late。结论原话：「early fusion with a lower vision ratio yields better results given a fixed total vision-text token budget」。
4. 对照：Meta FAIR 2608.05000 的 Finding 5「vision laziness」——语言预热越长，视觉通路越不投入；1T token 网格搜索后定 L70/U25/G5。DeepSeek-VL 在 1.3B 上扫比例后取语言:多模态≈7:3。三者方向一致：**语言占大头、视觉从早期以中低比例持续混入**。
5. 但 Seed1.5-VL Stage 1 只用约 5% 纯文本也能保住文本能力，MM1 用 10%。差别在阶段性质：Seed/MM1 是在已训好的 LLM 上做较短的多模态续训；K2.5 是 15T 量级的续训，文本必须占大头才不改变 LLM 的数据分布。这是**我的解读**，需要在文章里明确标出。

### D6. 分域 scaling law 与「多少数据才能把某项能力的 loss 再降一截」（出处：Seed1.5-VL §3.3 式 (1)–(3)）

1. 从 $\hat L\sim A/N^\alpha+B/D^\beta$ 出发；Stage 1 内 $N$ 固定 → $\hat L\sim B/D^\beta$ → $\log\hat L\approx -a\log D+b$。
2. 拟合：$\log\hat L_{\text{ocr}}\approx-0.1817\log D-0.7011$；$\log\hat L_{\text{grounding}}\approx-0.0785\log D-0.0745$。
3. 推：把 loss 降到原来的 $1/k$ 需要 $D_2/D_1=k^{1/a}$。OCR 减半需约 $2^{5.50}\approx45\times$ 数据；grounding 减半需 $2^{12.7}\approx6{,}800\times$。只降 10%：OCR 约 1.79×、grounding 约 3.83×（**我的推算**）。说明 grounding 靠堆同分布数据收益很慢，要换数据形态或靠 RL。
4. 第二步：下游指标与该子类 loss 在局部近似 log-linear（ChartQA、InfoVQA、RefCOCO 的拟合斜率见 Fig. 3），所以「看子类训练 loss」可当作预训练期的廉价指标。
5. 对照 Apple NMM scaling law：early fusion $L\propto C^{-0.0492}$，late fusion $C^{-0.0494}$；$N^*\propto C^{0.526}$、$D^*\propto C^{0.473}$，与 Chinchilla（a=0.46、b=0.54）接近但更偏向加参数。算力 ×10 时最优参数 ×3.36、数据 ×2.97（**我的推算**）。推导骨架直接引用 llm 专栏 scaling law 笔记 §2.6。

### D7. 长尾重采样（出处：Seed1.5-VL Table 3；LLaVA-OV-1.5 §3.1）

1. Seed 沙盒：1.1B 激活参数模型、固定 12B token；Random-46M：常见 78.92 / 稀有 10.46；Max1k-46M（每种最多 1,000 张）：79.17 / 44.85；Max100-15M（3 epoch）：60.31 / 89.41。
2. 推：每类上限 $c$ 时，第 $k$ 类实际样本数 $\min(f_k,c)$；在固定 token 预算下，稀有类的有效 epoch 数随 $c$ 下降而上升，常见类的多样性随之下降。两头都要：常见概念保多样、稀有概念保重复次数。
3. 逆频率采样（MetaCLIP 风格）：图像 $i$ 指派 top-$k$ 概念，权重 $\propto\sum_{c\in\text{top-}k(i)}1/\text{freq}(c)$（具体聚合方式论文未写全，**待核代码**），归一化后采样得 85M。

### D8. 评测指标的公式与随机基线

1. **CircularEval**（MMBench §4.3）：$N$ 个选项循环移位跑 $N$ 次，全对才算对。随机猜的通过率 $(1/N)^N$，4 选项时 $1/256\approx0.39\%$（vanilla 是 25%）；永远答 "A" 的模型 vanilla 25%，circular 0%。若每次答对概率独立为 $p$，circular 准确率 $p^N$——它同时测能力和对选项顺序的一致性。
2. **MMStar 的 MG / ML**：$\text{MG}=S_v-S_{wv}$（看图与不看图的分差），$\text{ML}=\max(0,S_{wv}-S_t)$（多模态模型不看图的分数超过其 LLM 底座的部分，视作多模态训练引入的泄漏）。
3. **POPE**：正负 1:1，报告 accuracy/precision/recall/F1 和 yes 比例。永远答 yes 的模型：accuracy 0.5、precision 0.5、recall 1、F1 $=2\cdot0.5\cdot1/1.5\approx0.667$（**我的推算**）——所以只看 F1 会奖励 yes 偏置，要同时看 yes ratio。
4. **ANLS**（DocVQA 用，定义来自 ST-VQA [1905.13648](https://arxiv.org/abs/1905.13648)）：$\text{ANLS}=\frac1N\sum_i\max_j s(a_{ij},o_i)$，$s=1-\text{NL}(a,o)$ 若 $\text{NL}<\tau$，否则 0，$\tau=0.5$。
5. **ChartQA relaxed accuracy**：数值答案在金标 5% 以内算对，非数值要求精确匹配（沿用 PlotQA）。
6. **HallusionBench**：aAcc（全部题）、fAcc（同一图上所有问题都答对才算这张图对）、qAcc（同一问题在所有图变体上都答对才算这道题对）。
7. **MMMU-Pro**：选项 4→10，随机基线 25%→10%；各模型比 MMMU 掉 16.8%–26.9%；GPT-4o (0513) 在扩选项后掉 10.7%，vision-only 设置再掉 4.3%。

### D9. 去污染的阈值与效果（出处：FineVision §2.4、App. A.5 Table 4）

1. 用 SSCD（self-supervised copy detection）对训练图和 66 个 lmms-eval 测试集的图算嵌入，余弦相似度 $\ge\tau=0.95$ 记为疑似污染。
2. 污染率：Cauldron 3.05%、LLaVA-OneVision 2.15%、Cambrian-7M 2.29%、FineVision 1.02%。
3. 去掉疑似样本重训后平均分下降：2.8 / 2.7 / 3.7 / 1.6 pp。可推：污染样本只占 1–3%，却贡献 1.6–3.7pp 的分数，说明 benchmark 同源图对分数的边际贡献远大于平均样本。

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 595K / 158K | LLaVA 对齐对数 / 指令数；对齐 1 epoch lr 2e-3 bs 128，指令 3 epoch lr 2e-5 | 2304.08485 §4、§5 |
| 558K / 665K；~1 天 8×A100 | LLaVA-1.5 两阶段数据 | 2310.03744 |
| 558K → 4M → 3.2M → 1.6M | LLaVA-OV 四段样本数；Stage-1.5 数据 99.8% 合成 | 2408.03326 Table 1、§4.1 |
| 85M / 22M；11×；$16,000；128×A800 3.7 天 | LLaVA-OV-1.5 中训数据 / 指令数据；packing 压缩比；预算；中训耗时 | 2509.23661 §3、§4.2 |
| 600B + 800B = 1.4T | Qwen2-VL 两段预训练；只监督文本 token | 2409.12191 §2.2 |
| 1.5T / 2T / 0.6T = 4.1T；8192/8192/32768 | Qwen2.5-VL 三段 | 2502.13923 Table 2 |
| ~2M 条，50% 纯文本 | Qwen2.5-VL SFT（条目口径） | 2502.13923 |
| 67B / ~1T / ~1T / 100B；8K/8K/32K/262,144 | Qwen3-VL S0–S3 | 2511.21631 Table 1 |
| ~1.2M，1/3 纯文本；long-CoT 冷启动 VL:文本≈1:1；~30K RL query | Qwen3-VL post-training | 2511.21631 §4 |
| ~120B | InternVL2.5-78B 总训练 token（Table 3：Stage 1 ~76B + Stage 2 ~44B，78B 跳过 Stage 1.5——列对应关系是我按「76+44=120」与正文推断的） | 2412.05271 §1、Table 3 |
| 4.92% | InternVL 2.5 SFT 数据中纯文本占 token 比；单图 45.92%、多图 9.37%、视频 39.79% | 2412.05271 §4 |
| ~200B（50B 文本 + 150B 多模态），1:3 | InternVL3 原生预训练 | 2504.10479 §2.2 |
| 21.7M | InternVL3 SFT 样本 | 2504.10479 §2.3 |
| ~116M 样本 / ~250B token，1:2.5，32K | InternVL3.5 预训练 | 2508.18265 §2.2 |
| ~56M 样本 / ~130B token，1:3.5；MMPR-v1.2 ~200K 对；MMPR-Tiny ~70K（准确率 0.2–0.8 筛） | InternVL3.5 SFT 与 Cascade RL | 2508.18265 §2.3 |
| 2T + 0.1T；1.4T；0.6T；0.3T（25% 长 + 75% 回放） | Kimi-VL 各段 | 2504.07491 |
| ~1T（ViT）；15T（4K 序列）；500B→200B（32K→262K） | Kimi K2.5 三段 | 2602.02276 |
| 10%:90% vs 50%:50% | K2.5 固定预算下早注入低比例优于晚注入高比例（Table 1） | 2602.02276 |
| MMLU-Pro 84.7→86.4，GPQA-Diamond 84.3→86.4，LongBench v2 56.7→58.9 | K2.5 视觉 RL 前后的文本分数 | 2602.02276 Table 2 |
| 16B / 3T / 240B；32,768/32,768/131,072；batch 8.4M/71M/71M token | Seed1.5-VL 三段（Table 4） | 2505.07062 |
| ~5% | Seed1.5-VL Stage 1 加少量纯文本即可保住纯文本能力 | 2505.07062 §3.2 |
| 1.3M GPU 小时 | Seed1.5-VL 预训练总耗时 | 2505.07062 §5.1 |
| a=0.1817（OCR）、0.0785（grounding） | Seed 分域 loss 幂律斜率 | 2505.07062 §3.3 |
| 300B / 167B / 1.4T / 550B = 2.4T | MiMo-VL 四段 | 2506.03569 Table 1 |
| 680 → 2.5K | MiMo-VL Stage 4 每题回答 token 数随 long-CoT 合成数据增长 | 2506.03569 |
| 8192 × 1536 × 120,000 步；32,768 × 1536 × 10,000 步 | GLM-4.1V 预训练与长上下文 | 2507.01006 §3 |
| 220M / 40M / 140M+ / 50M | GLM-4.1V OCR 图、自然图 grounding、GUI QA、指令样本 | 2507.01006 |
| >30T；最多 48 张图 | Llama 4 预训练 | Meta 博客 2025-04-05 |
| ≥70%；最终 7:3 | DeepSeek-VL 语言数据占比下限与最终比例 | 2403.05525 §3.2.2 |
| 45/45/10；5:5:1 | MM1 caption/交错/纯文本 | 2403.09611 §3.3 |
| −17.2% vs ~−5% | VILA：caption 对预训练 vs 交错数据预训练后的 MMLU 下降 | 2312.07533 §3.2 |
| +4.3 | NVLM-D 72B 多模态训练后文本数学/代码平均提升 | 2409.11402 |
| 1M 样本 / 15B token | Nemotron Nano V2 VL 的「文本恢复」SFT 阶段（只用代码推理数据） | 2511.03929 §3.4 |
| L70/U25/G5 | Meta 多模态预训练物理：语言/理解/生成配比；13.5B MoE、2T token 验证 | 2608.05000 |
| $C^{-0.0492}$ vs $C^{-0.0494}$；$N^*\propto C^{0.526}$，$D^*\propto C^{0.473}$ | NMM early vs late fusion | 2504.07951 |
| 42.9% / 43.6% | GeminiPro / Sphinx-X-MoE 不看图做 MMMU | 2403.20330 |
| <5% | SQA-I、MMMU、MathVista、AI2D 开/关视觉的分差 | Cambrian-1 §3.1 |
| 91.5%；65% | GPT-4 作选项抽取器与人工一致率；VisualGLM 规则匹配成功率 | 2307.06281 §4.2 |
| >99.5% | GPT-4 在 200 例上的答案抽取准确率 | MathVista §3 |
| 70% / 42% / 35% / 20% | DatBench：不看图可答最多 70%（VQA-v2）、错标最多 42%、MCQ 改生成式最多掉 35%、OLMo3 开发中近 20% 算力用于评测 | 2601.02316 |
| 1.02% vs 2.15–3.05%；1.6 vs 2.7–3.7pp | FineVision 与基线数据的污染率与去污染后掉分 | 2510.17269 App. A.5 |
| +11.7pp；~17×/~87× 更少算力 | 20/20 VLM：只改数据的平均提升；2B 模型对 InternVL3.5-2B / Qwen3-VL-2B 的算力比 | 2605.11405 |
| 2–3× | Eagle 2：packing 加速 | 2501.14818 |
| 3.8 样本 / 16,348 token，15× | Molmo2 message tree + packing | 2601.10611 §3 |
| 0.1 / 0.2 | Molmo2 视频 caption 与 pointing 的固定 loss 权重 | 2601.10611 §3 |

## 4. 代表模型做法对照表

| 模型 | 阶段与可训模块 | 总 token / 最长序列 | 纯文本数据 | loss 归一化 | 其他值得写的选择 |
|---|---|---|---|---|---|
| LLaVA-1.5 (2310.03744) | ① projector ② projector+LLM，ViT 冻 | 558K+665K 样本 / 2K 级 | 665K 中含过滤后的 ShareGPT 纯文本对话约 40K（附录数据表） | 未说明 | 格式提示解决短答冲突 |
| LLaVA-OV-1.5 (2509.23661) | ① projector（558K）② 全参 85M 中训 ③ 全参 22M + FineVision；之后 RL 两段（answer-only 19.9K → CoT 49.2K） | 8K 中训 | 未说明 | 未说明 | 概念均衡采样；离线 packing 11×；RICE-ViT |
| Qwen2.5-VL (2502.13923) | ① 只训 ViT 1.5T ② 全参 2T ③ 全参 0.6T；SFT/DPO 时冻 ViT | 4.1T / 32K | SFT 50% 条目 | 文中未明说；Qwen3-VL 称之前是 per-sample | 动态 packing；绝对像素坐标；QwenVL HTML 文档目标 |
| Qwen3-VL (2511.21631) | S0 只训 merger 67B → S1 全参 1T → S2 1T → S3 100B；SFT → long-CoT 冷启动 → strong-to-weak 蒸馏（纯文本）→ RL（SAPO） | ~2.2T / 262,144 | S1 混入；S2 提高比例；SFT 1/3 | square-root-normalized per-token | 坐标回到 [0,1000]；Megatron + ZeRO-1，最多 10,000 GPU |
| InternVL3 / 3.5 (2504.10479, 2508.18265) | 单阶段原生预训练（全参）→ SFT → MPO（3）/ Cascade RL: MPO→GSPO（3.5）→ ViCO（3.5-Flash） | ~200B / ~250B；32K | 1:3 / 1:2.5（SFT 1:3.5） | square averaging $N^{-0.5}$ | V2PE；InternEVO/解耦 ViT 与 LLM 切分；DvD 部署 |
| Kimi-VL (2504.07491) | ViT 2T+0.1T → joint pre-train 1.4T → cooldown 0.6T → long-context 0.3T → SFT（32K 1 epoch + 128K 1 epoch）→ long-CoT SFT → RL | ~4.4T / 128K | 「所有更新 LLM 的阶段都是联合训练」 | 未说明 | format-aware packing；25% 长 / 75% 回放 |
| Kimi K2.5 (2602.02276) | ViT ~1T → 联合预训练 15T → 长上下文 mid-training 500B→200B → zero-vision SFT → 联合文本-视觉 RL | ~16.7T / 262K | 视觉约 10%（早注入，见 D5） | 未说明 | zero-vision SFT；视觉 RL 抬文本分 |
| Seed1.5-VL (2505.07062) | Stage 0 只训 MLP 16B → Stage 1 全参 3T → Stage 2 全参 240B（恒定 lr，接续优化器状态）；后训：拒绝采样 + 在线 RL 迭代 | 3.26T / 131K | Stage 1 约 5% | 未说明 | 分域 scaling law；长尾重采样；Stage 1 混少量指令数据使评测稳定；不先训 ViT+MLP（作者认为 ViT 会去补偿冻结的 LLM） |
| MiMo-VL (2506.03569) | projector 300B → ViT+projector 167B → 全参 1.4T → long-context SFT 550B（32K）→ MORL | 2.4T / 32K | Stage 3 混入 | 未说明 | 预训练末段大量合成 long-CoT |
| GLM-4.1V / 4.5V (2507.01006) | 预训练 120K 步（8K）→ 长上下文 10K 步（32K；4.6V 另 2K 步到 131K）→ long-CoT SFT → RLCS | ~2T（推算上界）/ 32K–131K | 预训练混纯文本；SFT 加高质量文本长回答 | RL 用 per-sample | 答案用 `<|begin_of_box|>` 特殊 token 包住以便抽取；评测统一用 GPT-4o (2024-11-20) judge |
| Llama 4（博客） | early fusion 联合预训练 → mid-training → 轻 SFT → 在线 RL → 轻 DPO | >30T | 主体 | 未公开 | ViT 基于 MetaCLIP，配合冻结的 Llama 单独训练；按 judge 删掉 >50%「简单」数据 |
| Nemotron Nano V2 VL (2511.03929) | Stage 0 只训 MLP → SFT 16K（32.5M 样本 / 112.5B，含 6.5M 文本推理 / 40B）→ 49K 扩展（复用 25%）→ 49K 文本恢复（代码 1M / 15B）→ 300K 扩展 | 311,296 | 显式文本恢复阶段 | 未说明 | 在线 packing（数千样本 buffer） |
| DeepSeek-VL (2403.05525) | 适配器预热 → 联合 VL 预训练（冻 ViT）→ SFT | — | 语言:多模态 ≈ 7:3 | 未说明 | 1.3B 上扫配比；预训练混 SFT 数据让生成式指标稳定 |

（各模型的「没写」不等于没做，文章里写「论文未说明」，不要推断。「总 token」一列里 Kimi-VL ~4.4T、K2.5 ~16.7T、Qwen3-VL ~2.2T、Seed ~3.26T 是我把各段相加的结果，GLM 的 ~2T 是 seq×batch×步数的上界。）

## 5. 常见误解与澄清

1. **「训练了 4.1T token」= 4.1T 个有监督 token。** 不是。Qwen2-VL 明说累计 token 包括图像 token，只有文本 token 被监督。caption 数据的有监督比例很低。见 D2。
2. **「原生多模态」= 从零训练 / 不要视觉编码器。** 至少三种用法：(a) Apple NMM scaling law 的 early fusion 指没有图像编码器、patch 直接进 LLM；(b) InternVL3 的 native 指单个预训练阶段混文本与多模态数据，但 LLM 仍从 Qwen2.5/InternLM3 base 初始化（§2.2 原文 "initialized solely from pre-trained base models"）、ViT 仍是 InternViT；(c) Llama 4、Qwen3.5 model card 的 early fusion 指 LLM 预训练阶段就混视觉 token，仍有 ViT。K3 的 MoonViT-V2 从零用 NTP 训是第四种。写文章时先定义再比较。
3. **加视觉必然掉文本。** 取决于配方：VILA 里 caption 对预训练让 MMLU 掉 17.2%，换交错数据只掉约 5%，再加文本 SFT 可完全恢复；NVLM 加高质量文本 SFT 后文本数学/代码反而 +4.3；K2.5 视觉 RL 后 MMLU-Pro/GPQA 上升。反过来也有坑：Nemotron Nano V2 VL 即使混了文本推理数据，LiveCodeBench 仍明显下降，需要单独的恢复阶段。
4. **「VL 模型的文本分数超过同尺寸 LLM」证明多模态训练提升了文本能力。** 不能这么推。Qwen3-VL 与 Qwen3 的 post-training 不同（Qwen3-VL 做了纯文本的 strong-to-weak 蒸馏），比较混入了后训练差异。要证明「多模态帮文本」需要 K2.5 Table 2 那种同一模型 RL 前后的对照。
5. **存在一个普适的文本比例。** 公开数字从 5%（Seed Stage 1）到 70%（DeepSeek-VL）到约 90%（K2.5）。差别在于阶段长度和是否改变 LLM 的数据分布；K2.5 的实验说明固定预算下「何时混」比「混多少」更关键。见 D5。
6. **token 平均天然正确。** 长度异质时 token 平均让长回答主导梯度，样本平均让短回答主导；平方根是折中，不是最优解。归一化还必须在梯度累积和 DP 上全局做。见 D3。
7. **冻结 LLM 最稳，所以应该冻。** 冻结保文本（Llama 3 vision、NVLM-X 的 cross-attention 路线），但 VILA 发现冻 LLM 伤 in-context learning；Idefics2 发现解冻时 fully autoregressive 比 cross-attention 好、但需要 LoRA 防发散；Seed1.5-VL 发现 Stage 0 同时训 ViT 不如只训 MLP。
8. **数据越多越好。** InternVL 2.5：少量噪声数据就会导致重复输出；Seed 沙盒：重采样后的 15M 在稀有类上远超随机 46M；20/20 VLM：只做数据策划就能 +11.7pp。
9. **SFT 必须用多模态数据。** K2.5 的 zero-vision SFT 只用文本 SFT 就激活视觉推理与工具调用，作者称 text-vision SFT 反而更差；Qwen3-VL 用纯文本蒸馏提升多模态推理。前提是预训练阶段的跨模态对齐足够强。
10. **MMMU 主要测视觉。** Cambrian-1：MMMU、MathVista、AI2D、SQA-I 开关视觉分差 <5%；MMStar：GeminiPro 不看图 MMMU 42.9%。MMMU 更像「知识 + 推理」测试。
11. **不同论文的同名 benchmark 分数可以直接比。** 抽取方式（精确匹配 vs GPT 抽取，抽取模型版本）、CircularEval 与否、prompt 模板、解码参数（GLM 的 8,192 max tokens、K2.5 的 temperature 1.0）、thinking 预算都不同。InternVL 2.5 特意注明自己的分数是本地测、前代是 leaderboard 取的。
12. **POPE F1 高 = 幻觉少。** yes 偏置会抬 F1（永远答 yes 得 0.667）。要看 yes ratio，或用 HallusionBench 的 fAcc/qAcc 这种一致性指标。
13. **V2PE 和 LLM 的 PI 是一回事。** 形式上都是缩小位置步长，但 V2PE 只缩视觉 token、训练时随机 $\delta$、推理按长度选；PI 是对整段位置统一缩放后微调。文章里可以把 llm 专栏的 PI 推导摆出来对照（这是我的解读）。

## 6. 候选文章

### C1. VLM 的训练阶段从两段变成五段，又变回一段：每一段在解决什么问题（lineage，优先级 1）
- 要点：LLaVA 两段（对齐 = 给冻结 LLM 训一个视觉 tokenizer）→ LLaVA-1.5 格式提示 → LLaVA-OV 插入高质量知识段 → InternVL2.5 ViT 增量学习与渐进放大 → Qwen/Kimi-VL/Seed/MiMo/GLM 的 T 级多段预训练（ViT 先行、冷却、长上下文、long-CoT 进预训练）→ InternVL3 单阶段原生 → K2.5/Llama 4/Qwen3.5 在 LLM 预训练期就混视觉。每段落到「冻谁、喂什么、多少 token、多长序列」四列。
- 推导：D2 的 token 账本（GLM 1.51T、Seed 42K 步）。
- 前置：LLM 预训练/SFT/RL；llm 专栏 scaling law 笔记。
- 通用 vs 模型特有：通用谱系；K3 第 6 篇（MoonViT-V2 + 原生多模态）和 V4.1 第 7 篇（DeepSeek-ViT 两阶段）只引用，不重讲。
- 资料：充足（8+ 篇技术报告都有阶段表）。

### C2. 图像 token 不算 loss：VLM 的训练目标、loss mask 与 token 账本（generic，优先级 1）
- 要点：混合序列的 label 怎么构造；system/user mask；caption 与交错数据的监督位置；「T 级 token」里多少有监督；图像 token 的算力照算；与生成式模型（图像 token 也算 loss）对照。
- 推导：D1、D2。
- 前置：next-token prediction、`ignore_index`。
- 通用。资料充足（LLaVA 代码路径、Qwen2-VL 原文、InternVL3.5 式 (1)）。
- 可与 C3 合并成一篇长文，看篇幅。

### C3. 长短回答怎么平衡：token 平均、样本平均与平方根平均的推导（generic，优先级 1）
- 要点：$w=N^{-\alpha}$ 统一式；样本总权重 $N^{1-\alpha}$；任务梯度份额公式与数值例；配比口径（条目 vs token）；全局归一化与梯度累积 bug；Molmo2 的固定权重；GLM 的 RL per-sample 是另一回事。
- 推导：D3 全部。
- 前置：交叉熵、梯度累积、数据并行。
- 通用（严格说是 LLM 通用知识，但 VLM 的长度异质让它成了刚需，首发也在 InternVL2.5）。资料充足。
- 范围判断见 scope_judgments。

### C4. VLM 的 packing 是二维装箱：注意力掩码、位置 id 与装箱算法（generic / hands-on，优先级 2）
- 要点：padding 效率 $\eta$；LLM token 与 ViT crop 双约束（Molmo2 目标函数）；朴素贪心 vs balance-aware（Eagle 2 代码）；离线 vs 在线（LLaVA-OV-1.5 11×、Nemotron buffer、InternVL2.5 四步）；块对角 mask、`cu_seqlens`、M-RoPE 位置重置；message tree。
- 推导：D4；可给一个可运行的小脚本对比三种装箱的 $\eta$ 和长度分布（hands-on 部分）。
- 前置：C3、FlashAttention varlen。
- 通用。资料：论文充足，代码需核（Molmo2、InternVL packing 实现位置待查）。

### C5. 加视觉不掉文本：文本比例、注入时机、冻结与文本恢复（generic，优先级 1）
- 要点：DeepSeek-VL「模态竞争」与 7:3；MM1 45/45/10；VILA 交错数据与文本 SFT；NVLM 文本 SFT；Seed 5%；InternVL3/3.5 1:3、1:2.5；K2.5 固定预算的注入时机实验；Meta 的 vision laziness 与 L70/U25/G5；Nemotron 文本恢复阶段；冻结路线（Llama 3 vision、NVLM-X）；反向迁移（K2.5 视觉 RL 抬文本）；如何正确做对照（误解 4）。
- 推导：D5（$s=1-v/r$）。
- 前置：C1。
- 通用；V4.1 的 `bias_vl` 分模态负载均衡作为「MoE 层面的模态竞争」一句话链接。资料充足。

### C6. 「原生多模态」的四种意思与 scaling law：early fusion 到底比 late fusion 好在哪（generic，优先级 2）
- 要点：先定义四种 native（误解 2）；Apple NMM：457 个模型、指数几乎相同、小模型 early 占优、MoE 学出模态专属权重；Chameleon 式离散 token；InternVL3 单阶段；K2.5/Llama 4/Qwen3.5；Meta 物理论文的早统一；Rosetta 的组合式扩展（[2607.00293](https://arxiv.org/abs/2607.00293)）。
- 推导：D6 第 5 步（$N^*\propto C^{0.526}$），直接引用 llm 专栏 scaling law 笔记的 Chinchilla 推导。
- 前置：llm 专栏 scaling law；`vision-encoder.md` 篇 G（encoder-free）。
- 通用；与 K3 第 6 篇的「原生多模态」段落重叠，K3 只讲 K3 的做法，这篇讲谱系。资料：中等（Llama 4、Qwen3.5 只有博客/model card，无论文）。

### C7. 预训练数据：重写 caption、交错图文与长尾重采样（generic，优先级 1）
- 要点：alt-text 的问题；ShareGPT4V（蒸馏 captioner）、DenseFusion（专家先验）、PixMo（口述、不蒸馏）、LLaVA-OV 自举重写；交错数据四代（MMC4 CLIP 插图 vs OBELICS 原结构 → OmniCorpus → MINT-1T 含 PDF）；MM1 Lesson 1/4（交错管 few-shot 与文本、caption 管 zero-shot、合成 caption 只占 7% 也有效）；Seed 长尾沙盒 + 逆频率；LLaVA-OV-1.5 概念均衡；Seed 分域 scaling law（D6 前 4 步）。
- 推导：D6、D7。
- 前置：CLIP/SigLIP 基础（`vision-encoder.md`）。
- 通用。资料充足。

### C8. OCR、文档、图表与 grounding 数据从哪来：渲染、解析、代码合成与坐标格式（generic，优先级 2）
- 要点：合成渲染（SynthDog 类）、PDF 解析、QwenVL HTML 结构化目标、CoSyn 代码驱动、MiniCPM-V 4.5 文字破坏梯度；规模（Qwen3-VL、GLM 220M、Seed 48M/41B）；grounding 坐标的三次变化（Qwen2 → 2.5 → 3）只点到，细节链接 `docs-grounding-agents.md` A1。
- 推导：较少；可放 Seed 的 OCR loss 幂律与 ChartQA/InfoVQA 的 log-linear 关系。
- 通用。资料：中等（各家数据管线多为文字描述，少代码）。
- 与 docs-grounding-agents 重叠较大，可降级为 C7 的一节。

### C9. 指令数据的规模化与清洗：从 LLaVA-665K 到 FineVision 24M（generic，优先级 2）
- 要点：格式提示与「answer machine」现象（LLaVA-1.5、Cambrian 系统提示）；集合类数据集（Cauldron、Cambrian-7M、LLaVA-OV、MAmmoTH-VL、FineVision、Honey-15M、LLaVA-OV-1.5-Instruct）；清洗（InternVL2.5 重复输出、LLM 打分；FineVision 四维 1–5 分评级；SSCD 去重与去污染）；「diversity first, then quality」（Eagle 2）；数据策划单变量实验（20/20 VLM）；zero-vision SFT 作为反例。
- 推导：D9（污染率 vs 掉分）。
- 通用。资料充足。

### C10. 长上下文多模态训练：长度课程、长短回放与位置压缩（generic，优先级 3）
- 要点：各家 8K→32K→128K/256K 的课程与 token 数；Kimi-VL 25/75 回放、Nemotron 25% 复用；Qwen3-VL S2 提高文本比例；V2PE 对照 PI；Eagle 2.5 信息优先采样；LongVILA MM-SP。系统侧（大图上下文并行、ViT 塞流水线气泡）链接 K3 第 7、8 篇。
- 推导：V2PE 位置公式；长度课程的 token 预算表。
- 前置：llm 专栏 RoPE 与长度外推。
- 通用。资料：中等。与 `video.md` 的长视频章节有重叠，需协调。

### C11. VLM benchmark 各测什么、怎么打分：从 MMMU 到 POPE 的构造与公式（generic，优先级 1）
- 要点：按能力分组（Cambrian 的 General / Knowledge / Chart&OCR / Vision-Centric 四簇）；每个 benchmark 的规模、构造、指标（ANLS、relaxed accuracy、CircularEval、aAcc/fAcc/qAcc、POPE 三种负采样）、随机基线。
- 推导：D8。
- 通用。资料充足。

### C12. VLM 分数为什么不可信：不看图可答、答案抽取、judge 与污染（generic，优先级 1）
- 要点：不看图可答（MMStar MG/ML、Cambrian 开关视觉、DatBench 70%、MMMU-Pro 过滤、*Do VLMs See or Guess*）；MCQ 猜测与位置偏置（CircularEval、DatBench MCQ→生成式掉 35%）；答案抽取（VLMEvalKit 两步法、MMBench GPT-4 一致率 91.5%、MathVista 抽取器、GLM 的 box token）；judge 不稳（VLM judge 只能排序不能打分，区间覆盖 40%–70% 分值范围）；污染（MM-Detect 单模态/跨模态、FineVision SSCD 数字）；评测成本（DatBench 13× 加速）；复现清单。
- 推导：D8 第 1–3 步、D9。
- 通用。资料充足。

### C13. 动手：用 VLMEvalKit 和 lmms-eval 测同一个模型，分数差在哪（hands-on，优先级 3）
- 要点：同一 checkpoint（如 Qwen3-VL-8B）在两个工具上跑 MMBench、MMMU、OCRBench、POPE；逐项切换：prompt 模板、精确匹配 vs LLM 抽取、CircularEval、max tokens、thinking 开关；记录分差。
- 推导：无，主要是实验表。
- 前置：C11、C12。
- 资料：工具开源，但需要 GPU 与 judge API；工作量大。

### C14. 七个开源 VLM 的训练配方逐项对照（model-case 汇总，优先级 2）
- 要点：§4 表格展开：Qwen3-VL、InternVL3.5、Kimi-VL/K2.5、Seed1.5-VL、MiMo-VL、GLM-4.5V、LLaVA-OV-1.5；每列给出处；「论文未说明」照写。
- 推导：token 账本（D2）。
- 通用（对照）；单个模型的改动不展开，链接各自连载（若有）。资料充足。可作为 C1 的附录或专栏的索引页。

## 7. 最该画的图

1. **训练阶段泳道图（C1 主图）**：横轴是阶段，纵向每个模型一行；每格标「可训模块（ViT / projector / LLM 三个色块）+ token 数 + 序列长度」。回答：各家在哪一步解冻谁、token 花在哪。token 用对数长度条。
2. **混合序列的 loss mask 图（C2）**：一条 packed 序列，色块区分 system / user 文本 / 图像 token / assistant 回答 / 下一个样本；下面一行画 label（数字或 ignore）；右侧画块对角注意力矩阵。回答：哪些位置贡献梯度、样本之间为什么互不可见。
3. **样本总权重曲线（C3）**：横轴 $N$（对数），纵轴 $N^{1-\alpha}$，三条线 $\alpha=0,0.5,1$；旁边一组堆叠条，展示 D3 数值例里三类任务的梯度份额随 $\alpha$ 变化。回答：为什么长回答会吃掉短答任务。
4. **二维装箱示意（C4）**：同一批样本在朴素贪心与 balance-aware 两种装法下的箱内长度分布；箱子有两个刻度（LLM token、ViT crop）。回答：为什么 VLM packing 比 LLM 多一个约束、长短混装为什么影响 loss 权重。
5. **文本比例散点 / 条形（C5）**：各模型/论文的文本占比（DeepSeek-VL 70%、K2.5 ~90%、MM1 10%、Seed 5%、InternVL3 25%、InternVL3.5 ~29%、Meta L70），标注口径（token / 样本 / 文档）与阶段。回答：数字为什么差一个数量级。
6. **K2.5 注入时机示意（C5）**：横轴训练进度 0–100%，三条带子分别在 0%、50%、80% 处开始出现视觉色块，色块高度 10%/20%/50%，面积相同；旁边附 Table 1 分数。回答：同样的视觉 token 总量，早少混为什么比晚多混好。
7. **分域 loss 幂律（C7）**：log-log 两条直线（OCR 斜率 −0.1817、grounding −0.0785），标出「loss 减半需要多少倍数据」的水平线与交点。回答：哪类能力靠堆数据划算。
8. **评测流水线与误差来源（C12）**：生成 → 规则匹配 → LLM 抽取 → 打分 → 聚合，每一步旁边标对应的坑（prompt、抽取模型版本、judge、CircularEval、污染、不看图可答）。回答：同一个模型为什么在两篇论文里分数不同。
9. **开关视觉分差条形图（C12）**：每个 benchmark 一条，长度是「看图 − 不看图」分差（Cambrian Fig. 3 数据），按大小排序。回答：哪些 benchmark 真的在测视觉。
10. **CircularEval 示意（C11）**：一道 4 选项题循环移位 4 次，一次答错即判错；旁边写随机基线 25% → 0.39%。

## 8. 2025H2–2026 新进展

| 日期 | 工作 | 本子领域相关的新东西 |
|---|---|---|
| 2025-08-25 | InternVL3.5，[2508.18265](https://arxiv.org/abs/2508.18265) | 原生预训练 ~250B token、文本:多模态 1:2.5、32K；SFT 56M / 130B、1:3.5；Cascade RL（MPO 离线 → GSPO 在线）；ViCO 让视觉 token 砍半保持近 100% 性能 |
| 2025-08 / 2025-12 | GLM-4.5V / GLM-4.6V（[2507.01006](https://arxiv.org/abs/2507.01006) 新版本；HF transformers `glm46v` 文档） | 4.6V 把长上下文段扩到 131,072（额外 2,000 步，出自 2507.01006 新版）；106B-A12B 与 9B Flash、原生工具调用（据搜索摘要转述的 HF 文档，未逐字核对） |
| 2025-09-16 | MiniCPM-V 4.5，[2509.18154](https://arxiv.org/abs/2509.18154) | 对文档文字区域加不同程度破坏，同一份数据在 OCR 与知识推理之间切换，减少对外部 PDF 解析器的依赖 |
| 2025-09-29 | LLaVA-OneVision-1.5，[2509.23661](https://arxiv.org/abs/2509.23661) | 全开源：85M 概念均衡中训数据、22M 指令、离线 packing 11×、$16K 预算 |
| 2025-10-15 | Bee / Honey-Data-15M，[2510.13795](https://arxiv.org/abs/2510.13795)（ICLR 2026） | 15M QA 清洗 + 短/长双层 CoT；HoneyPipe / DataStudio 管线开源 |
| 2025-10-20 | FineVision，[2510.17269](https://arxiv.org/abs/2510.17269) | 24.3M 样本、200+ 源；SSCD 去重与对 66 个 benchmark 去污染；比 Cauldron / Cambrian-7M / LLaVA-OV 平均高 10.8 / 5.1 / 13.8pp（460M SmolVLM 上） |
| 2025-11-06 | Nemotron Nano V2 VL，[2511.03929](https://arxiv.org/abs/2511.03929) | 显式的「文本恢复」SFT 阶段；在线 packing；311,296 最长序列 |
| 2025-11-26 | Qwen3-VL 技术报告，[2511.21631](https://arxiv.org/abs/2511.21631) | 四段预训练到 262K；平方根归一化 per-token loss；坐标改回 [0,1000]；纯文本 strong-to-weak 蒸馏提升多模态推理 |
| 2026-01-05 | DatBench，[2601.02316](https://arxiv.org/abs/2601.02316) | 系统量化评测失效：不看图可答最多 70%、错标最多 42%、MCQ 转生成式掉最多 35%；33 个数据集的清洗版与 13× 加速子集 |
| 2026-01-15 | Molmo2，[2601.10611](https://arxiv.org/abs/2601.10611) | 不蒸馏闭源模型的 7 个视频 + 2 个多图数据集；token 权重策略；DP 二维 packing + message tree（15×）；视觉 token 间双向注意力 |
| 2026-02 | Kimi K2.5，[2602.02276](https://arxiv.org/abs/2602.02276) | 15T 联合预训练；固定预算下早注入低比例最好；zero-vision SFT；视觉 RL 提升文本 benchmark |
| 2026-02 | Qwen3.5（HF model card `Qwen/Qwen3.5-397B-A17B`，无技术报告，未核实博客正文） | model card：「Early fusion training on multimodal tokens achieves cross-generational parity with Qwen3 and outperforms Qwen3-VL」；不再单独发 VL 版本，config 里 vision_config 仍是 27 层 ViT、patch 16、2×2 merge |
| 2026-04-28 | *VLM Judges Can Rank but Cannot Score*，[2604.25235](https://arxiv.org/abs/2604.25235) | 用 conformal prediction 量化 VLM judge 的分数不确定度：美学/自然图区间约覆盖 40% 分值范围，图表与数学约 70% |
| 2026-05-12 | *20/20 Vision Language Models*，[2605.11405](https://arxiv.org/abs/2605.11405)（DatologyAI） | 固定架构与算力只改数据：20 个 benchmark +11.7pp；2B 模型以约 17× 更少算力超过 InternVL3.5-2B |
| 2026-05-25 | LLaVA-OneVision-2，[2605.25979](https://arxiv.org/abs/2605.25979) | 约 8M 重写的视频 caption 用于预训练、4M 空间数据用于微调（视频编码细节归 `video.md`） |
| 2026-05-25 | *Toward Native Multimodal Modeling: A Roadmap*，[2605.25343](https://arxiv.org/abs/2605.25343) | 给「原生」下形式定义：区分 mid-fusion、early-fusion 与非原生；按输入输出分三类 |
| 2026-06-09 | *Do Vision-Language Models See or Guess?*，[2606.10400](https://arxiv.org/abs/2606.10400) | 同图四种问法控制文本先验；去图后开源模型掉到 1–9% |
| 2026-07-01 | *Rosetta: Composable Native Multimodal Pretraining*，[2607.00293](https://arxiv.org/abs/2607.00293) | 新模态加入导致遗忘：共享专家 + 模态插件专家，用动量做正交投影消除冲突梯度 |
| 2026-08-05 | *Towards Physics of Multimodal Pretraining*，[2608.05000](https://arxiv.org/abs/2608.05000)（Meta FAIR） | 早统一优于晚对齐；vision laziness；共享注意力与 norm、模态专属 FFN 促进协同；L70/U25/G5；13.5B MoE、2T token 验证 |

## 9. 待确认 / 没查到的点

1. **Qwen3.5 的训练细节**：qwen.ai 博客 WebFetch 只拿到空页面；model card 只有一句 early fusion。视觉数据比例、是否仍有对齐阶段都未核实。
2. **Llama 4 的 LMArena 实验版本争议**（用于「评测陷阱」一节的例子）：本次没取到一手资料，未核实，不要写进正文，除非补到 Meta 或 LMArena 的原始说明。
3. **Molmo2 的 $\sqrt n$ 权重的确切形式**：PDF 文本里是「4 / √n」排版断开，是「每个 token 权重 $1/\sqrt n$」还是「每个样本乘 $4/\sqrt n$」需要看 `allenai/molmo` 代码确认。
4. **InternVL 2.5 Table 3 的列与阶段对应**：78B 的 ~76B + ~44B = ~120B 是我按正文推断的，需对照 PDF 表头。
5. **LLaVA-OV-1.5 的代码仓库名**：搜索结果显示 `EvolvingLMMs-Lab/LLaVA-OneVision-2` 的描述是「Fully Open Framework for Democratized Multimodal Training」（1.5 的论文标题），疑似仓库改名，未核实。
6. **逆频率概念采样的聚合方式**（LLaVA-OV-1.5）：论文只说「weight each image by the inverse frequencies of its concepts」，多概念如何合并未写。
7. **Qwen2.5-VL 的 loss 归一化**：Qwen3-VL 说「从 per-sample 改为 square-root per-token」，但 Qwen2.5-VL 报告本身没写，「之前是 per-sample」只能引 Qwen3-VL 的说法。
8. **Kimi K2.5 Table 1 的视觉总占比 $v$**：论文未给，D5 的 $v=10\%$ 是自洽性推断。
9. **各家「文本比例」的口径**：token / 样本 / 文档混用（MM1 是文档口径，InternVL3 是 token，Qwen2.5-VL SFT 是条目），文章里逐条注明，未能统一换算。
10. **Seed1.5-VL 的后训练数据量与 RL 细节**、**Llama 4 的视觉数据量**：未查。
11. **VLMEvalKit 与 lmms-eval 的默认抽取模型与版本**：论文写 ChatGPT / gpt-4-0125，代码当前默认值未核（C13 动手前要看仓库）。
12. **GLM-4.6V 的独立技术报告**：只看到 2507.01006 新版本和 HF 文档提到 4.6V，没有单独论文；131,072 长度来自 2507.01006 的更新版。
