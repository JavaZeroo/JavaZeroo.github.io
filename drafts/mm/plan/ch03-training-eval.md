# 多模态笔记 PLAN §1 每篇要点：第 3 章 训练与评测

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 3 章 训练与评测

### mm-sequence-loss-packing（order 0｜B1｜P1）一条 VLM 训练序列的构造：图像 token 不算 loss、二维装箱的掩码与位置 id
前置：`mm-image-tokens`、`mm-input-sequence`、`mm-mrope`、`llm-memory-ledger`、`llm-packing-loss`†（一维 packing 与回合掩码的回顾框放本篇）、`llm-flash-attention`†（回顾框在 native-resolution-vit）｜站内相关：无｜并入：VT#1、VT#3｜survey：vlm-training §1.2、D1、D2、D4、C2、C4
- 开头放第 3 章的「本章地图 + 固定问题」框。
- 回顾框（`llm-packing-loss`† 发布前唯一一处）：SFT 的回合掩码（system / user 回合不算 loss，只监督回答与结束符）；一维 packing 的块对角掩码与 padding 效率 $\eta=\sum L_b/(B\cdot L_\max)$。正文只推多模态多出来的部分。
- label 构造的多模态部分（本专栏图像位置 loss mask 的唯一主场）：在 `mm-input-sequence` 的序列上，图像 placeholder 位置填 IGNORE_INDEX；caption 数据与交错数据的监督位置不同。$\mathcal L=-\sum_{i\in S}w_i\log p(x_i\mid x_{<i})$。
- 「训练了 X T token」≠ X T 有监督 token：Qwen2-VL §2.2 明说累计 1.4T token（600B + 800B）既含文本也含图像 token、只监督文本；Qwen2.5-VL 的 4.1T（1.5T + 2T + 0.6T，Table 2）若要并列，先在报告里找到同一口径的原句，找不到只用 1.4T 的例子。有监督比例 $\rho=|S|/L$。图像 token 不算 loss 但前向反向照算，算力按 $6N(T_\text{text}+T_\text{img})$ 加 ViT FLOPs（引用 `mm-image-cost`）；对照 Chameleon 类离散生成模型，图像 token 也算 loss。
- packing 是二维装箱（本专栏多模态 packing 的唯一主场）：LLM token 与 ViT crop 两个约束（Molmo2 在 T ≤ 16384、I ≤ 128 下最大化 T + 30·I）；离线 vs 在线（LLaVA-OV-1.5 离线 11×、InternVL2.5 的 select / search / pack / maintain）；Eagle 2 balance-aware knapsack。
- 同一张图多组问答：Molmo2 的 message tree 把同一视觉输入的多条标注当分支，线性化后用掩码禁止分支互看；平均 4 条标注，16,348 token 的序列装 3.8 个样本，训练效率 15×（2601.10611 §3）。
- ViT 侧和 LLM 侧各有一套 `cu_seqlens`；位置 id 与 M-RoPE 按样本重置（三行位置号各自从 0 开始）。
- 结尾留下的问题：朴素贪心把长短样本分进不同的箱，再配合 token 平均，会加剧权重失衡，引出下一篇。
- 图：`LossMaskStrip`（色块区分 system / user / 图像 / 回答 / 下一样本，下方画 label；message tree 的分支掩码另画一行）+ `AttnMaskGrid`（块对角）；三种装箱算法的 η 与箱内长度分布。

### mm-loss-normalization（order 1｜B2｜P1）长短回答的 loss 怎么平衡：token 平均、样本平均与平方根平均是同一个式子的三个取值
前置：`mm-sequence-loss-packing`、`llm-dp-zero`、`llm-packing-loss`†（全局分母的回顾框放本篇）｜站内相关：无｜并入：VT#2｜survey：vlm-training D3、C3；landscape-2026 D8
- 从 InternVL2.5 的 $L=\sum_i \frac{w_i}{\sum_j w_j}L_i$ 推到统一式 $w_s=N_s^{-\alpha}$，样本总权重 $\propto N_s^{1-\alpha}$；α = 0 / 0.5 / 1 分别是 token 平均、平方根平均、样本平均（本专栏 α 族的唯一主场）。
- 任务梯度份额 $p_kn_k^{1-\alpha}/\sum_jp_jn_j^{1-\alpha}$；数值例：MCQ 采样占 60%，在 token 平均下只占 0.16% 的梯度。
- 配比口径：条目 vs token（Qwen2.5-VL SFT 的 50% 是条目，InternVL2.5 的 4.92% 是 token）。
- 回顾框（`llm-packing-loss`† 发布前唯一一处）：梯度累积与 DP 下，分母必须是全局权重和；mean-of-means 与全局 token 均值的差（HF 2024-10 梯度累积修复）。正文只补多模态的一句：α ≠ 0 时「全局分母」是全局 $\sum w$，不是全局 token 数。这也是 `mm-load-balance`「重排样本不改结果」的前提。
- 各家的选择：InternVL2.5 square averaging、Qwen3-VL 平方根归一、Molmo2 视频 caption 固定 0.1、pointing 0.2、其余按 √n（是 per-token 还是 per-example，动笔前看 allenai/molmo 代码）；GLM 在 RL 里的 per-sample 是另一个问题。
- 图：$N^{1-\alpha}$ 三条曲线（对数横轴）+ 三类任务的梯度份额堆叠条。

### mm-training-stages（order 2｜B2｜P1）VLM 训练从两段变成五段又变回一段：每一段在解决什么问题
前置：`mm-connector`、`mm-fusion-entry`、`mm-native-multimodal`、`mm-sequence-loss-packing`、`mm-mrope`（PI / YaRN 回顾框）｜站内相关：`kimi-k3-06`、`kimi-k3-07`、`kimi-k3-08`｜并入：VT#0、VT#11、VT#12（末尾表）｜survey：vlm-training §1.1、§1.4、C1、C10、C14；vlm-rl-reasoning §1.1–1.3（冷启动）
- 按 overview.md 写：开头放阶段演化流程图，每条边标「加了什么」，节点可点到对应 h2；每种阶段形态占一个 h2，回答四列：冻谁、喂什么、多少 token、多长序列。本篇只讲阶段演化，不定义 loss mask（链 `mm-sequence-loss-packing`），也不定义「原生多模态」（链 `mm-native-multimodal`）。
- LLaVA 两段：Stage 1 只训 projector，相当于给冻结的 LLM 训一个视觉 tokenizer；Stage 2 训 projector + LLM，ViT 始终冻结；LLaVA-1.5 用格式提示解决长短答冲突。
- 插进来的段：LLaVA-OV Stage-1.5 高质量知识段（4M，99.8% 合成）；InternVL2.5 的 ViT 增量学习与渐进放大 LLM。
- T 级多段预训练：Qwen2.5-VL、Kimi-VL、Seed1.5-VL、MiMo-VL（末段灌 long-CoT，每题回答从 680 增到 2.5K token）、Qwen3-VL 四段到 262K（S0 只训 merger 67B → S1 约 1T、8K → S2 约 1T、32K → S3 100B、262,144）。
- 长上下文段（VT#11，本专栏长上下文多模态训练的唯一主场）：各家 8K → 32K → 128K / 256K 每段的 token 数；Kimi-VL 25% 长 + 75% 回放、Nemotron 复用 25%、Qwen3-VL S2 提高文本比例；Eagle 2.5 信息优先采样（先保全文本再降视觉）与渐进加长；V2PE（位置步长 δ 从 1 到 1/256）与 PI 的对照，PI 引用 `mm-mrope` 的回顾框。系统侧（K3 的动态 CP）只链 K3 第 7、8 篇。
- 变回一段：InternVL3 / 3.5 单阶段（仍从 LLM base 初始化）；Llama 4、Qwen3.5 在 LLM 预训练期就混视觉（只有博客 / model card，标出）；K2.5 从接近训完的 K2 checkpoint 续训 15T 图文 token；K3 从零 NTP 训 ViT 只链接。
- 预训练之后：SFT、长 CoT 冷启动与纯文本蒸馏（一个阶段形态 h2，四列照填）：Qwen3-VL 的 SFT（约 1.2M，1/3 纯文本）→ 长 CoT 冷启动（VL:文本 ≈ 1:1）→ 纯文本 strong-to-weak 蒸馏 → RL（SAPO）；Kimi-VL 的 32K / 128K SFT 各 1 epoch → long-CoT SFT；GLM-4.1V 的 long-CoT SFT → RLCS。冷启动数据怎么造在 `mm-rl-recipes` 的「冷启动」一节（向后指针）。「SFT 必须用多模态数据」不成立：K2.5 的 zero-vision SFT、Qwen3-VL 的纯文本蒸馏都提升了多模态推理。
- token 账本：seq × batch × 步数（GLM-4.1V 约 1.51T 个位置；Seed Stage 1 约 42,250 步，标为推算）。
- 末尾讲主流框架怎么表达阶段：开源训练脚本里冻结参数组的开关（各仓库的字段名动笔前核实）；最后放七个开源 VLM 训练配方的逐列对照表，论文没写的照写「未说明」，不推断。

### mm-keep-text（order 3｜B2｜P1）加视觉不掉文本能力靠四个可调的量：文本比例、注入时机、冻结与文本恢复
前置：`mm-training-stages`、`mm-native-multimodal`｜站内相关：`deepseek-v41-07`｜并入：VT#4；LS#6（K2.5 的证据）｜survey：vlm-training D5、C5；landscape-2026 MC7
- 推导核心（回应评审「只有一个推导」）：(1) 口径换算：样本比例 $r_s$ 换成 token 比例 $r_t=r_s\bar L_t/(r_s\bar L_t+(1-r_s)\bar L_\text{mm})$，论文没给的均长留作变量；再把各家公开数字按 token / 样本 / 文档三种口径列成一张可比的表，换不了的照写。(2) K2.5 固定预算实验：Table 1 直接给出三组的注入时间 s = 0% / 50% / 80% 与视觉比例 r = 10% / 20% / 50%，由此推出三组的视觉总占比都是 $v=r(1-s)=10\%$（这一步是「我算的」）——固定的是视觉总量，比的只是注入时机。注意这 15T 是从 K2 文本 checkpoint 出发的续训（§4.3）。(3) 什么样的对照才算证明：同底座、同后训练、只改视觉数据。
- DeepSeek-VL 的模态竞争：只喂多模态时语言指标骤降，扫配比后取 7:3。公开的文本占比从 5%（Seed）到约 90%（K2.5），口径各不相同，不存在普适比例。
- VILA：caption 让预训练 MMLU 掉 17.2%，交错约 5%，文本 SFT 可恢复；NVLM 文本 SFT 后数学 / 代码 +4.3。
- 注入时机：K2.5 固定预算下早注入 10% 优于晚注入 50%；Meta 物理论文的 vision laziness 与 L70/U25/G5。冻结路线（Llama 3 vision、NVLM-X）与 VILA 发现的 in-context learning 代价。
- 文本恢复：Nemotron Nano V2 VL 单独的代码 SFT 阶段；回放比例（Kimi-VL 75% 回放）链 `mm-training-stages` 的长上下文段；MoE 层面的对策链接 V4.1 第 7 篇的 `bias_vl`；K2.5 的 zero-vision SFT 与视觉 RL 反哺文本（MMLU-Pro 84.7 → 86.4）作为证据写在这里（是否另写 K3 补篇见 §7）。
- 反向迁移的证明标准：VL 模型的文本分超过同尺寸 LLM，不能证明多模态训练有益，因为后训练不同。`mm-speech-lm-training` 讨论「加音频掉不掉文本」时引用这一节的标准。
- 如果第一条的推导核心做不出来，本篇并进 `mm-training-stages` 作为一个 h2（§7）。图：口径换算表 + 各模型文本占比条形图（标口径与阶段）；注入时机示意（同面积视觉色块在 0% / 50% / 80% 处开始）。

### mm-vlm-data（order 4｜B3｜P1）VLM 数据的四类做法：重写 caption、收集交错图文、长尾重采样与合成文本密集图
前置：`mm-training-stages`、`mm-contrastive-encoder`｜站内相关：无｜并入：VT#6、VT#9、VT#10｜survey：vlm-training §1.3、D6、D7、C7–C9；docs-grounding-agents §1.1
- alt-text 的问题与 caption 重写：ShareGPT4V（GPT-4V 100K → Share-Captioner 1.2M）、DenseFusion（视觉专家先验）、PixMo（口述、不蒸馏）、LLaVA-OV 自举重写 3.5M。
- 交错数据四代：MMC4（CLIP 插图）→ OBELICS（保留原结构）→ OmniCorpus（8.6B 图）→ MINT-1T（含 PDF / arXiv）；MM1 的结论：交错数据管 few-shot 与文本能力，caption 管 zero-shot。
- 长尾重采样：Seed 的 Max100-15M 在稀有类上 89.41，随机 46M 只有 10.46；推每类上限 c 下稀有类有效 epoch 与常见类多样性的权衡；LLaVA-OV-1.5 用 MetaCLIP 概念做逆频率采样（多个概念的权重怎么合并论文没写）。
- Seed 分域 scaling law：$\log L=-a\log D+b$，loss 减半需要 $2^{1/a}$ 倍数据；OCR 斜率 0.1817 → 约 45×，grounding 0.0785 → 约 6,800×（我算的），相差两个数量级。
- 文本密集图与坐标数据（本专栏自然图像、文档的 OCR / grounding 数据的唯一主场）：合成渲染、PDF 解析、HTML 结构化目标、CoSyn 让 LLM 写渲染代码、MiniCPM-V 4.5 的文字破坏梯度；规模：Qwen3-VL OCR 30M+、GLM 220M OCR 图、Seed grounding 48M。多语言数据的语种覆盖一句话链 `mm-doc-parsing` 的多语言一节。GUI 截图的 grounding 数据与轨迹数据在 `mm-gui-agent-training`。
- 指令数据集合与清洗：LLaVA-665K → Cauldron → LLaVA-OV → FineVision 24.3M；少量噪声就会导致重复输出；diversity first；SSCD 去重。去污染对分数的影响链到 `mm-vlm-eval`（同章后一篇，指针）。
- 图：分域 loss 幂律双直线与「减半」水平线；交错数据集规模对照；文本密集图合成流水线。

### mm-vlm-eval（order 5｜B2｜P1）VLM 分数怎么读：benchmark 的构造与随机基线，以及不看图可答、答案抽取、judge、污染四种失真
前置：`mm-image-tokens`｜站内相关：无｜并入：VT#7、VT#8、VI#6、VT#13（:::details 动手）｜survey：vlm-training §1.5、D8、D9、C11–C13；video §1.8、P7
- 由「一个分数从模型输出到最终数字经过哪些环节」引出全篇：prompt → 解码 → 抽取 → judge → 聚合，每一步的误差来源（这张流程图是全篇骨架）。questions 方案的 benchmark 目录篇与可信度篇合成这一篇，避免写成目录。
- 构造与随机基线（本专栏随机基线的唯一主场）：按能力分簇（Cambrian 的 General / Knowledge / Chart&OCR / Vision-Centric，加一个视频簇），不逐个介绍 benchmark。推导：CircularEval 随机通过率 $(1/N)^N=0.39\%$（4 选项），能力 p 时为 $p^N$；ANLS 定义与 τ = 0.5；POPE 永远答 yes 时 F1 ≈ 0.667（幻觉指标怎么读在 `mm-hallucination`）；MMMU-Pro 用 10 选项把随机基线从 25% 压到 10%。
- 不看图可答（本专栏「不看图 / 单帧可答」的唯一主场）：MMStar（GeminiPro 不看图 MMMU 42.9%），$MG=S_v-S_{wv}$、$ML=\max(0,S_{wv}-S_t)$；Cambrian 开关视觉分差 < 5%；DatBench：不看图可答的题在部分评测里最多占 70%（VQA-v2）。视频的同类偏置：VideoEval-Pro（2505.14640）发现 Gemini-1.5-Pro 只看随机一帧，在 Video-MME 上超过 50%；21 个视频 LMM 换成开放式短答后掉分超过 25%；Apollo 的 video / image / text 三档对照。
- 选择题的猜测与位置偏置：DatBench 把 MCQ 改成生成式最多掉 35%，错标最多 42%。答案抽取与 judge：VLMEvalKit 先精确匹配再 LLM 抽取；MMBench 的 GPT-4 抽取与人一致 91.5%；GLM 用 box 特殊 token 包住答案；VLM judge 能排序不能打分，不同论文的 judge 版本不同。
- 污染（本专栏主场）：MM-Detect 的单模态 / 跨模态检测；FineVision 用 SSCD ≥ 0.95，基线数据集污染 2.15–3.05%，去掉后掉 2.7–3.7 pp。
- 复现清单 + :::details 动手：同一 checkpoint 在 VLMEvalKit 与 lmms-eval 上逐项切换（prompt 模板、抽取器、解码参数、thinking 预算、帧数与字幕、本地测还是榜单），记录每一项的分差；两个工具当前的默认抽取 / judge 模型版本待核实。
- 末尾放各 benchmark 的规模、指标、随机基线速查表（含 HallusionBench 346 图、1,129 题，指标定义链 `mm-hallucination`）；文档与 GUI 的专项分数分别在 `mm-doc-parsing`、`mm-gui-agent-step`，语音问答与音频理解的评测在 `mm-speech-lm-training`，生成质量指标在 `mm-diffusion-basics`。图：评分流水线误差来源图；各 benchmark 随机基线与盲答分数对照条形图。
