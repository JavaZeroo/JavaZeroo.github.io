# 多模态笔记 PLAN §1 每篇要点：第 5 章 框、文档与界面

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 5 章 框、文档与界面

### mm-coordinates（order 0｜B3｜P1）VLM 输出框和点的七种写法：专用坐标 token 与文本数字，各自的量化误差与 token 开销
前置：`mm-image-tokens`｜站内相关：无｜并入：DG#0、DG#4、DG#10（动手）｜survey：docs-grounding-agents §1.2、D1–D2、A1/A2/A13
- 开头放第 5 章的「本章地图 + 固定问题」框。Pix2Seq 的起源：把检测改写成语言建模。
- 七种写法（`BoxTokens` 并排）：专用 location token（Kosmos-2 每轴 32 bin、Florence-2 1000 bin、PaliGemma 1024 loc + 128 seg、Rex-Omni 0–999 特殊 token，一个框 4 个 token）；普通文本数字（Qwen 系；Gemini 的 [ymin, xmin, ymax, xmax]、0–1000、y 在前；Molmo 的 0–100 百分比）。Kosmos-2、PaliGemma 的单框 token 数与坐标顺序动笔前对原文。
- 推导：量化误差 Δ = W/N，单轴最大误差 Δ/2；单框 token 开销：特殊 token 4 个 vs 文本数字逐位切分。
- 坐标系的来回（本专栏坐标约定的唯一主场）：Qwen2.5-VL / UI-TARS-1.5 用 smart_resize 之后那张图上的绝对像素，映射回原图 $x=x_m\cdot w/w'$，改了 max_pixels 系数就变；Qwen3-VL 改回 0–1000。多目标的输出顺序（Molmo 自上而下、自左而右）；掩码的两条路：VQ-VAE 码字 vs [SEG] 接 SAM（SAM 3 Agent：LLM 负责找，分割模型负责描边，mask decoder 内部不展开）。Qwen3-VL 的 9-DoF 3D 框只提一句（§5）。
- 不写坐标也能指（DG#4）：GUI-Actor 的 `<ACTOR>` 注意力头 + verifier、MolmoPoint 分层选 patch。
- 动手（DG#10）：跑 smart_resize，分别解析绝对坐标与归一化坐标并画回原图，实测一个框占几个 token。
- 图：`BoxTokens`；`CoordMap`（交互，移植自 pipeline：原图 → smart_resize 后的图 → 0–1000 网格，拖 max_pixels 看换算系数）。数据从哪来链 `mm-vlm-data`，奖励链 `mm-rl-visual-rewards`。

### mm-doc-parsing（order 1｜B3｜P1）文档解析有两条路：版面检测加区域识别的流水线，和整页一次输出
前置：`mm-coordinates`、`mm-native-resolution-vit`、`llm-speculative-decoding`†（不放框，暂链 V4.1 第 6 篇折叠块）｜站内相关：`kimi-k3-06`｜并入：DG#1、DG#9｜survey：docs-grounding-agents §1.1、D4–D6、A3/A5
- 按 overview.md 写：两条路的流程图，每条边标「加了什么」，节点可点到 h2。谱系：Donut / Nougat → GOT-OCR2.0 → dots.ocr / olmOCR（整页一次输出）→ MinerU2.5 / PaddleOCR-VL / GLM-OCR（两阶段）。先排除：「端到端」不等于一个模型一次出整页。
- 两条路各占一个 h2，每节回答同一组问题：输出写成什么、一页多少 token、误差在哪、代表模型。
  - 版面检测加区域识别：版面输出格式（bbox、类别、旋转、阅读顺序）；阅读顺序的两种建模（pointer network vs 直接生成）；计算账：缩略图 1036² → 1369 token + 每个区域 ≤ 2048 token。
  - 整页一次输出：整页原分辨率约 5K token；与上一条路比 $O(N^2)$ 注意力项。
- OmniDocBench：Overall = ((1 − TextEdit) × 100 + TEDS + CDM)/3；v1.0 / 1.5 / 1.6 / 1.7 的公式和样本都变过，同一个 MinerU2.5 在 v1.5 是 90.67、v1.6 是 93.04；v1.6 上 0.8–1.2B 的专用模型胜过 Gemini 3 Pro。论文自己也会改分：PaddleOCR-VL 在 v1.5 上，arXiv v1 写 92.56，v4 修订为 92.86。分数跨版本不能比，引用时注明 benchmark 版本与论文 arXiv 版本。
- OCR 为什么能一步解码多个 token（DG#9）：输出的条件熵低；GLM-OCR 训练时每步预测 10 个 token、推理平均每步 5.2 个，吞吐约 +50%（2603.10910）；Youtu-Parsing 的 token / query 并行、Unlimited OCR 的 R-SWA 让显存恒定、olmOCR 2 用单元测试当 RL 奖励。「MTP 三义」写一句：这里的 MTP 指 OCR 一步出多个 token，和 `mm-multicodebook-generation` 的 Depth Transformer 补码本、DeepSeek / K3 的 MTP 草稿都不是一回事；投机解码的接受规则暂链 V4.1 第 6 篇的折叠块。
- 多语言（需补调研）：dots.ocr、PaddleOCR-VL 主打多语言，语种数与 OmniDocBench 中英子集的分数动笔前核对；Meta CLIP 2 讨论过的多语言诅咒一句话。
- 数据决定上限：MinerU2.5-Pro 只改数据就涨分，合成方法链 `mm-vlm-data`。
- 末尾讲主流框架怎么表达：两阶段流水线的调用方式与整页模型在 vLLM 里的部署方式（仓库细节动笔前核实）。图：两条路流程图；OmniDocBench 各版本公式与同一模型分数的变化。

### mm-visual-text-compression（order 2｜B3｜P1）把文字渲染成图再读能省多少 token：DeepSeek-OCR 的压缩账与反方证据
前置：`mm-image-tokens`、`mm-image-cost`、`mm-doc-parsing`、`llm-inference-compute`†（回顾框在 image-cost）｜站内相关：`deepseek-v41-07`｜并入：DG#2、LS#2｜survey：docs-grounding-agents D3、A4；landscape-2026 MC3、D6
- 本篇是 DeepSeek-OCR 的唯一主场，必须和反方证据同篇（不开 DeepSeek-OCR 连载，理由见 §3）。
- DeepEncoder 的串联：SAM-base 80M 窗口注意 → 16× 卷积压缩 → CLIP-L 300M 全局注意；为什么这样排：窗口注意与全局注意在高分辨率下的激活显存账。
- 五种模式 Tiny 64 / Small 100 / Base 256 / Large 400 / Gundam 的 token 数都由 (H/16)(W/16)/16（即 ℓ = 64）推出；padding 下的 $N_\text{valid}=\lceil N(1-(\max-\min)/\max)\rceil$。
- 压缩比 ρ = 文本 token / 视觉 token；Fox 上 ρ < 10 约 97%、ρ ≈ 20 约 60%。它测的是 OCR 重建，不是长上下文理解。
- ρ 随语言变：Fox 是英文页（每页 600–1300 文本 token），ρ 的分子依赖 tokenizer 和文字体系。同样版面的中文页，字数和每字 token 数都不同，「ρ < 10 时约 97%」不能直接搬到中文（中文页的分子用 tokenizer 实测，标「我算的」）。
- DeepSeek-OCR 2：用 Qwen2-0.5B 当编码器，视觉 token 双向、causal flow query 因果（式 1 的分块注意力掩码）；每图 256–1120 token；OmniDocBench 87.36 → 91.09（对比表里 PaddleOCR-VL 是 92.86，即其论文 v4 修订后的值；v1 写 92.56）。
- 同方向：Glyph 3–4×、Text or Pixels 约省一半、LensVLM。反方：Bad Autoencoding（mean pooling 和层次化编码器不输视觉方案，语言建模上连截断都没赢）、VTCBench、vision token 容量 scaling law（只读了摘要）。KV 节省 = ρ × 每 token KV（引用 `mm-image-cost`）。检索场景下「先 OCR 成文本」还是「直接存页面图」的取舍在 `mm-visual-retrieval`。
- 图：DeepEncoder 串联方块图；压缩比-精度曲线叠加反方结果；OCR 2 的注意力掩码分块图（`AttnMaskGrid`）。

### mm-visual-retrieval（order 3｜B4｜P2，有条件）整页截图当检索单元：单向量 embedding 与多向量 late interaction 的存储与召回账
前置：`mm-contrastive-encoder`、`mm-doc-parsing`｜站内相关：无｜并入：无（批评意见新增）｜survey：无，需补调研（ColPali 系、VLM 当 embedding / reranker 的论文与 MTEB 类多模态检索 benchmark）
- 开写条件：补调研后，每页向量数、维度、召回分数都能对回论文表格；对不上就撤回本篇，在 §5 写明理由。
- 先排除：多模态 RAG 不一定要先 OCR。两条路：OCR 成文本后走文本检索；直接把页面图编码成向量检索。
- 单向量：CLIP 本身就是 embedding 模型（链 `mm-contrastive-encoder`）；用 VLM 的隐状态做单向量 embedding 与 reranker。
- 多向量 late interaction：每个 query token 对页面的每个 patch 向量取最大相似度再求和，$s(q,d)=\sum_i\max_j q_i\cdot d_j$（MaxSim）；推每页存储 = 向量数 × 维度 × 字节，和单向量、OCR 文本索引对比（ColPali 的每页向量数与维度动笔前核对）。
- 和 `mm-visual-text-compression` 的账接上：页面 token 数 ℓ 决定多向量索引的大小。
- 图：每页存储账条形图（单向量 / 多向量 / OCR 文本）；MaxSim 打分示意。

### mm-gui-agent-step（order 4｜B3｜P1）GUI agent 的一步：截图变多少 token、动作写成什么字符串、历史截图留几张
前置：`mm-coordinates`、`mm-image-tokens`、`mm-image-cost`、`llm-serving-cache`、`llm-inference-compute`†（回顾框在 image-cost）｜站内相关：无｜并入：DG#3、DG#5、DG#12｜survey：docs-grounding-agents §1.3、D7–D8、A6/A7/A9
- UI-TARS 的统一动作空间；GUI + CLI 混合动作。坐标约定只引用 `mm-coordinates`：Qwen2.5-VL / UI-TARS-1.5 绝对像素、Qwen3-VL / Gemini 1000 网格。Anthropic computer use（标快照日期，出处 platform.claude.com 的 computer-use-tool 文档）：Claude 4.7+ 截图长边 ≤ 2576 px、≤ 4784 个视觉 token（⌈w/28⌉×⌈h/28⌉），1080p 不缩放、2691 token；更早的模型长边 ≤ 1568 px；超出上限由应用侧缩图并把坐标换算回去；通用桌面任务文档建议 1024×768 或 1280×720。
- 截图 token 账：1920×1080 在 max_pixels = 16384·28² 下 → 1932×1092，69×39 = 2691 token；max_pixels = 1280·28² 下 → 1316×728，1222 token，缩放 1.459。
- 轨迹上下文 ≈ N·S + T·(thought + action)；1080p、S = 2691、N = 5 时截图约 13.5K token（我算的），KV 字节用 `mm-image-cost` 回顾框的公式换算。
- 高分辨率下目标比一个 token 还小（DG#5）：ScreenSpot 目标平均占 2.01% 面积，ScreenSpot-Pro 只占 0.07%（3840×2160 上约 5806 px²，若为正方形边长约 76 px，与每 token 像素面积比较）。三条解法：zoom-in 级联搜索（ScreenSeekeR）、RL 奖励塑形（GUI-G² 高斯奖励、GTA1，公式对原文）、无坐标注意力头（链 `mm-coordinates`）。
- 历史截图的保留与摘要：UI-TARS-2 的 working / episodic memory；UI-TARS 历史窗口 N 待查正文。
- 截图里的文字也是输入：GUI agent 的 prompt injection（需补调研）。网页和截图里的指令会被当成用户指令执行；威胁模型、已有的评测与防御写前补一手资料；与 `mm-thinker-talker` 的「解耦后可插安全过滤」互链。
- 怎么读 computer-use 分数（DG#12）：单步 grounding 与在线任务的区别；OSWorld 人类成功率 72.36%、OSWorld-Verified；OSWorld 2.0（2606.29537）108 个任务、中位 1.6 小时、平均 318 次工具调用，最好的设置二值成功率只有 20.6%（部分分 54.8%），所以「OSWorld 已超过人类」只对 OSWorld 1.0 的某些设置成立；评测失真：Mis-Score（2607.28367）审计 5 个基准的 150 条 FAIL 轨迹，15.3% 判错（10.7% 是评测器假阴性，4.7% 是任务本身坏掉）。聚合站榜单一律不引用。训练配方在 `mm-gui-agent-training`（向后指针）。
- 图：一步的数据流（截图 → token → thought → 动作字符串 → 执行）；`TrajBudget`（轨迹上下文随步数增长与截断点）；ScreenSpot vs ScreenSpot-Pro 的目标面积分布。
