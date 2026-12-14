# 多模态笔记 PLAN 附录 A、B 与 §9 修订记录

> 总表与索引见 [`../PLAN.md`](../PLAN.md)。节号沿用 PLAN 全文的编号，正文里的「§x.y」照旧可查。

## 附录 A：51 个 priority=1 候选的归宿

| 候选 | 标题（调研原名） | 归宿 |
|---|---|---|
| VE#0 | 一张图变成多少个 token：patch、合并与分辨率预算的账本 | mm-image-tokens |
| VE#1 | 对比学习的编码器学到了什么：从 InfoNCE 到 SigLIP 的 sigmoid 损失 | mm-contrastive-encoder |
| VE#2 | 为什么对比学习的编码器会漏小字：目标、分辨率、数据、层位置四个原因 | mm-encoder-blind-spots |
| VE#3 | 原生分辨率的 ViT：NaViT 打包、2D RoPE 与位置嵌入插值 | mm-native-resolution-vit |
| CF#0 | 视觉向量怎么变成 LLM 的 token：投影、合并与重采样 | mm-connector |
| CF#1 | 视觉 token 从哪进 LLM：输入拼接、交叉注意力与 DeepStack 的账本 | mm-fusion-entry |
| CF#2 | M-RoPE：把一个位置号拆成时间、高、宽三个 | mm-mrope |
| VT#0 | VLM 的训练阶段从两段变成五段，又变回一段：每一段在解决什么问题 | mm-training-stages |
| VT#1 | 图像 token 不算 loss：VLM 的训练目标、loss mask 与 token 账本 | mm-sequence-loss-packing |
| VT#2 | 长短回答怎么平衡：token 平均、样本平均与平方根平均的推导 | mm-loss-normalization |
| VT#4 | 加视觉不掉文本：文本比例、注入时机、冻结与文本恢复 | mm-keep-text |
| VT#6 | 预训练数据：重写 caption、交错图文与长尾重采样 | mm-vlm-data |
| VT#7 | VLM benchmark 各测什么、怎么打分：从 MMMU 到 POPE 的构造与公式 | mm-vlm-eval |
| VT#8 | VLM 分数为什么不可信：不看图可答、答案抽取、judge 与污染 | mm-vlm-eval |
| RL#0 | 多模态 RL 配方两年演化：从 R1 式复现到文本-视觉联合 RL | mm-rl-recipes |
| RL#1 | 视觉任务的可验证奖励：IoU、匈牙利匹配、编辑距离各自被怎样钻空子 | mm-rl-visual-rewards |
| RL#2 | 哪些题会让 GRPO 学不到东西：零优势概率、过滤窗口与不看图也能答的题 | mm-rl-question-filtering（原 mm-rl-zero-advantage） |
| RL#3 | CoT 越长越不看图：视觉注意力稀释的推导、诊断与补救 | mm-rl-cot-less-seeing |
| RL#4 | thinking with images 的 RL：工具调用让 MDP 多了观察 token、上下文预算和截断 | mm-thinking-with-images |
| VI#0 | 一段视频进模型变成多少 token：帧采样、时间 patch 与预算公式 | mm-video-tokens |
| VI#1 | 模型怎么知道第几秒：帧序号、绝对时间 MRoPE 与文本时间戳 | mm-video-time |
| VI#2 | 长视频 token 压缩的四个落点：像素、编码器、连接器、LLM | mm-visual-token-compression（原 mm-video-compression，范围扩到图像，位置扩到五个） |
| AS#0 | 一秒音频变成几个 token：log-mel、下采样与上下文预算 | mm-audio-tokens |
| AS#1 | 语义 token 和声学 token 是两种东西：从 HuBERT k-means 到有监督 FSQ | mm-speech-semantic-tokens |
| AS#2 | 为什么 codec 要多个码本：RVQ 的码率账本 | mm-rvq-codec |
| AS#3 | 多码本怎么让 LLM 生成：flatten、delay、depth transformer 与 MTP 模块 | mm-multicodebook-generation |
| OM#0 | 首包延迟由六段串行时间组成：用 Qwen3-Omni、MinMo、Freeze-Omni 的表逐项对账 | mm-omni-latency（单路部分；并发部分在 mm-omni-serving） |
| OM#1 | Thinker–Talker：文本与语音分给两个解码器，中间传的是 hidden state 还是 token | mm-thinker-talker |
| OM#2 | 文本和语音怎么排在一条时间线上：固定比例、逐帧叠加与 ARIA 的速率账 | mm-text-speech-timeline |
| OM#3 | Moshi 拆解：两路音频流、inner monologue 和 160 ms 理论延迟的来历 | mm-full-duplex（Moshi 按机制拆到四篇，见 §2） |
| OM#4 | 全双工的轮次判断可以放在四个位置：外部 VAD、hidden 分类头、token 序列、共享表示 | mm-full-duplex |
| GE#0 | 生成用的视觉 tokenizer 要能解码回像素：VQ、LFQ、FSQ、IBQ 的目标函数与码本坍缩 | mm-gen-tokenizer |
| GE#1 | 重建分数不决定生成质量：latent 空间的维度、结构与语义对齐 | mm-gen-latent |
| GE#2 | 给 LLM 开发者的扩散最小集：从 DDPM 的噪声预测到 rectified flow 的速度场 | mm-diffusion-basics |
| GE#3 | DiT 与 MMDiT：一张图在扩散 Transformer 里是多少个 token、每步多少 FLOPs | mm-dit |
| GE#4 | 自回归画图有三条路：raster 逐 token、next-scale 与连续 token 的 diffusion loss | mm-ar-image-gen |
| GE#5 | 统一模型的设计空间：同时看图和画图要做的四个选择 | mm-unified-design-space |
| GE#6 | 把扩散塞进 LLM：Transfusion 的混合损失、注意力掩码与 BAGEL 的 MoT | mm-diffusion-in-llm（原 mm-transfusion-bagel） |
| DG#0 | 坐标就是文本：VLM 输出框和点的六种写法与各自的代价 | mm-coordinates |
| DG#1 | 文档解析的两条路：版面 + 区域识别的流水线，和整页一次输出 | mm-doc-parsing |
| DG#2 | 把文字渲染成图再读：视觉-文本压缩的账本与反方证据 | mm-visual-text-compression |
| DG#3 | GUI agent 的一步：截图怎么变 token、动作怎么变字符串、历史怎么截断 | mm-gui-agent-step |
| SY#0 | 一张图的成本账：从像素到 ViT FLOPs、KV 与传输字节 | mm-image-cost（KV 公式本身归 llm-inference-compute†，框在本篇） |
| SY#1 | 编码器在训练中放哪：stage 0、复制到每张卡、独立 GPU 组三种布局各在等什么 | mm-encoder-placement |
| SY#2 | 多模态数据让每个 micro-batch 的计算量都不同：LPT 均衡、组内重排与 packing | mm-load-balance |
| SY#3 | vLLM 里一张图走过的路：processor、哈希、encoder 预算与 chunked prefill | mm-vllm-media-path |
| SY#5 | EPD 分离：把编码器从 prefill 里拿出来，多花几张卡换什么 | mm-epd |
| SY#6 | omni 模型怎么服务：Thinker、Talker、Code2Wav 三段流水线与首包延迟账 | mm-omni-serving |
| LS#0 | Qwen3-VL 到 Qwen3.5：ViT 没换，LLM 侧的接法换了三次 | 卫星 qwen-vl（原题「ViT 没换」只对 Qwen3-VL 之后成立，见 §3.2） |
| LS#1 | Qwen3-Omni 与 Qwen3.5-Omni：Thinker–Talker 从 MoE 换到混合注意力 | 卫星 qwen3-omni（Qwen3-Omni 部分）；Qwen3.5-Omni 部分作为例子写进 audio-tokens、video-time、text-speech-timeline、omni-serving |
| LS#2 | DeepSeek-OCR 1 与 2：把文本渲染成图，能省多少 token、损失多少精度 | mm-visual-text-compression |

全部 125 个候选的归宿已用脚本核对：116 个进正文文章（其中 P1 49 个），4 个进卫星连载（LS#0、LS#1、OM#6、VI#9），LS#3 进可选卫星，LS#4、LS#5 不开连载只作例子，GE#17、DG#11 不讲（§5）。修订后的变动：RL#6 改归 `mm-hallucination`，DG#6 改归 `mm-gui-agent-training`，VT#11 改归 `mm-training-stages`；GE#12 是唯一被拆成两半的候选，前一半（AR 与扩散的推理账、roofline）在 `mm-ar-image-gen`，后一半（内嵌扩散、复用文本前缀 KV）在 `mm-diffusion-in-llm`，两半内容不重叠。新增的 `mm-input-sequence`、`mm-visual-retrieval`、`mm-speech-lm-training` 来自批评意见，不对应调研候选。

## 附录 B：合成记录（评审意见怎么处理的）

> 以下是合成阶段的记录，文件名与章名按当时的写法。修订后的改名与处理见 §9。其中「谱系文都符合 overview.md」一条，修订时发现 thinker-talker、doc-parsing、rl-recipes 并没有做到「一个机制占一个 h2」，已按 §9 改正；「KV 每 token 公式只在 image-cost 推一次」一条已改为「公式归 llm-inference-compute†，回顾框放 image-cost」。

**基底选择**。三位评审各推荐了一个不同的基底（questions、modality、case-anchored），推荐数打平；按三位评审的总分取最高者：questions 21.5、modality 21、case-anchored 19.5、pipeline 19。questions 的依赖图最干净，评审三也把它列为第二参考，所以取 questions 为骨架。

**移植（grafts）**：
- 评审一：audio-tokens 移到第 1 章并改章名（pipeline）；未发布 llm 背景的回顾框与编号写法（modality、pipeline）；GRPO 回顾框只放 rl-zero-advantage 一处（modality）；image-tokens 的动手框（modality）；入口篇的两条实算走查与标注约定（case-anchored）；ConfigCard 降级为「本篇用到的 config 字段」卡片，只在四篇账本类文章用（case-anchored）；「一小时」短路径（case-anchored）；「MTP 三义」（modality）；独立的 early fusion 定义篇 native-multimodal（modality / case-anchored）；RL 动手内容并入 rl-recipes 末节（modality，可选项按评审三意见不独立）；入口篇的五格快照标日期、先发后回填（pipeline）。
- 评审二：mm-landscape-2026 谱系文，编码器初始化路线移入（case-anchored）；首包延迟与 omni 服务分两篇（questions 已拆）；EPD 独立成篇（questions 已有）；卫星开写门槛（pipeline）；llm 前置记账（pipeline）；loss mask 不进谱系文（questions 已满足）；视频 RL 放进 RL 章（questions 已满足）；视频 benchmark 偏置并入 vlm-eval；LongCat 卫星可选（case-anchored / questions）；依赖分层重算（本稿脚本核对）。
- 评审三：语义 token 与 RVQ 分两篇（questions 已拆）；模态专家并入 fusion-entry，Chameleon 稳定性移到 ar-image-gen（pipeline）；V4.1 的 1302² → 961 / 994 写法（modality）；章内入口框（pipeline）；入口的 DAG 图与「先排除误解」（questions、modality、pipeline）；EPD 的编码池利用率推导（pipeline）、视频请求分解放 vllm-media-path；CoordMap 交互图（pipeline）；PPO clip vs log-ratio 掩码图与 Cascade RL 散点（questions）；Qwen 卫星收纳只在 config / 代码可见的改动（questions / modality）。未采纳：把 rl-zero-advantage 并进 rl-visual-rewards（评审一要求 GRPO 框放在最早发的 RL 篇、从 P0 推起，保留为短篇）。

**must_fix 的处理**：
- TMRoPE 隐性前向依赖：audio-tokens 移到第 1 章并列为 video-time 的前置。
- omni-latency 隐性依赖：第 7 章顺序改为 thinker-talker → omni-latency，prerequisites 补上 multicodebook-generation、speech-detokenize、thinker-talker，去掉反向依赖；omni-latency 与两者同在 B2，B1 的语音路径止于 multicodebook-generation，依赖闭合。
- GRPO 无着落：回顾框放进 rl-zero-advantage，建议 llm 补 llm-grpo。
- prerequisites 不指向 drafts：改为计划中的 llm 编号 +「未发布」+ 回顾框（§0.4）；attention-lineage.md 的文件名已核。
- 章结构对齐 llm 惯例：取消「总览」章，入口进第 1 章 order 0；`llm-series-intro` 是 draft，入口改列 5 篇已发布 llm 文章。
- 发布顺序与阅读顺序一致：rl-recipes 不再当入口，章地图放在最早发的 rl-zero-advantage。
- speech-detokenize 的向后引用：diffusion-basics 提到 B1，正文 OT-CFM 框自足，语音路径标选读。
- 移植后重跑依赖检查：脚本按 prerequisites × 章序 × 批次核对，只剩 detokenize → diffusion-basics 一处向后前置，无批次倒挂。
- EPD 移出视频章、单独成篇，统一「V4.1 第 8 篇只有一句」的表述；V4.1 第 8 篇三处训练侧改动只链接。
- V4.1 数字按第 7 篇：1024 是位置上限，1302² → 961 / 994，1344² → 1058 超限。
- video-time 只留时间编码与时序定位输出；Qwen 视频演化移到卫星，视频 RL 在 rl-cot-less-seeing。
- 谱系文不承担定义：training-stages 不定义 loss mask 与原生多模态；七模型表留在末尾。
- K2.5 的处理交作者决定，默认写进 keep-text（§7）。
- Qwen 卫星加门槛，config / 代码可见的结论不写成原因。
- 重复吸收：「一张图的成本账」只归 image-cost（传输字节一节移交 epd，候选本身只被 image-cost 吸收）；「音频编码器从哪来」只归 audio-tokens；landscape 不吸收 model-case。
- early fusion 只有 native-multimodal 一个主场。
- 过重的篇减负：native-multimodal 移出 MoT 与 Chameleon 稳定性；unified-design-space 把统一 tokenizer 交给 gen-tokenizer，外接扩散压成一节；mrope 把 tile 布局交给 connector；rl-recipes 把奖励尺度对齐交给 rl-visual-rewards。
- KV 每 token 公式只在 image-cost 推一次。
- 第一批里的待核实数字列入 §6.3，动笔前先核。
- 谱系文符合 overview.md：training-stages、thinker-talker、doc-parsing、rl-recipes、encoder-placement、unified-design-space、landscape 都写明流程图边上标「加了什么」、每个阶段 / 形态占一个 h2、末尾讲框架怎么表达、表格只放末尾。
- keep-text 补了推导核心，给出兜底方案（§7）。
- 锚定模型的写法约束（§0.5）；ConfigCard 随 B1 提交。
- 短篇确认：rl-zero-advantage、flow-grpo 标为短篇，按「推导折叠 + 一张图」写。

## 9. 修订记录

### 9.1 结果

- 篇数 54 → 59，章数 9 → 10。新增单篇章「全景」；第 6 章改名「偏好对齐与强化学习」，第 9 章改名「生成与动作」。
- 新增 5 篇：`mm-input-sequence`（第 2 章，B1）、`mm-hallucination`（第 6 章，B3）、`mm-speech-lm-training`（第 7 章，B3）、`mm-gui-agent-training`（第 6 章，B4）、`mm-visual-retrieval`（第 5 章，B4，有补调研门槛）。
- 改名 4 个文件：`mm-rl-zero-advantage` → `mm-rl-question-filtering`；`mm-video-compression` → `mm-visual-token-compression`；`mm-transfusion-bagel` → `mm-diffusion-in-llm`；`mm-landscape-2026` → `mm-landscape`。另有 17 篇文件名不变、只改标题。
- 批次：B1 11 → 12、B2 16、B3 15 → 17、B4 12 → 14。
- §0.4 的 llm 背景从 8 行增到 11 行：新增 `llm-inference-compute`†、`llm-packing-loss`†、`llm-dpo`†，`llm-rope`† 多一个 PI / YaRN 框（放在 `mm-mrope`）。
- 依赖核对脚本落到 `drafts/mm/depcheck.py`：59 篇，没有向后的前置，没有批次倒挂，七条阅读路径（一小时速览除外）按前置核对通过。
- 卫星 `qwen3-omni` 从 4 篇减到 3 篇，开写时间从 B2 之后改到 B3 之后。

### 9.2 逐条处理

批评者一（覆盖面）：

| # | 严重度 | 意见 | 处理 |
|---|---|---|---|
| 1 | high | 「一条带图的消息怎样变成 input_ids」与多图输入没有主场 | 采纳。新增 `mm-input-sequence`（第 2 章 order 1，B1）；mrope 加「多图的位置号」一节；§2 加主场行，注明与 packing、vLLM 链路的分工；路径 2、4 插入；§6.3 加调研项 |
| 2 | high | RL#6 的推导无处可写，视觉幻觉没有主场，缺 DPO 回顾框 | 采纳。新增 `mm-hallucination`（第 6 章 order 2，B3），RL#6 全部推导移入；§0.4 加 `llm-dpo`†；vlm-eval 速查表列 HallusionBench；§6.2 加两条误解；rl-recipes 只留 MPO 的位置 |
| 3 | medium | 后训练 SFT 与长 CoT 冷启动没有主场 | 采纳。training-stages 加「预训练之后」h2；冷启动数据构造的主场定为 rl-recipes 的「冷启动」h2；§6.2 加「SFT 必须用多模态数据」的反例 |
| 4 | medium | 语音 LLM / omni 怎么训没有一篇讲 | 部分采纳。新增 `mm-speech-lm-training`，Moshi 损失权重移入，§2 与路径 3 已改；位置放第 7 章末尾而不是紧跟 thinker-talker（理由见 9.3） |
| 5 | medium | 线性注意力混合主干里图像 token 的位置无处讲 | 采纳。mrope 加末节；image-cost 注明 $L_\text{full}$ 与线性层状态；fusion-entry、vllm-media-path 各补一句；§6.2 加误解；卫星 qwen-vl 02 改为只列 config 并链接 |
| 6 | medium | DG#6 塞进 thinking-with-images，丢了数据与配方；OSWorld 2.0 缺失 | 采纳。新增谱系篇 `mm-gui-agent-training`；thinking-with-images 只留 MDP 机制；gui-agent-step 补 OSWorld 2.0 与评测失真；§6.2 加误解；路径 5、7 挂上 |
| 7 | medium | 生成与语音的评测指标没人定义 | 部分采纳。diffusion-basics 加「生成质量怎么量」；§0.6 第 9 章加「怎么评」；speech-detokenize 加「语音输出怎么评」；语音问答与音频理解的评测放 speech-lm-training（不放 vlm-eval 或 thinker-talker，理由见 9.3） |
| 8 | medium | 「理解与生成必然互相促进」与像素空间路线缺失 | 采纳。unified-design-space 加受控实验 h2、表征轴加像素空间一行、总表补 SenseNova-U1 与 PixelUMM；§6.2 加误解 |
| 9 | medium | 安全与越狱 0 条，也没写不讲的理由 | 部分采纳。gui-agent-step 加 prompt injection 一节并与 thinker-talker 互链；§5 写明不开专篇的理由；§7 第 11 问。不新开 `mm-safety`（理由见 9.3） |
| 10 | medium | 多模态检索与 embedding 缺席 | 采纳，加门槛。新增 `mm-visual-retrieval`（第 5 章 order 3，B4），补调研后数字对不上就撤篇；§7 第 12 问 |
| 11 | low | VT#11 放在流式视频篇，读文档、多图的人看不到 | 采纳。移入 training-stages 的「长上下文段」，V2PE vs PI 一起移；long-streaming-video 只留序列并行与流式 |
| 12 | low | 剪枝主场标题只写视频 | 部分采纳。改名 `mm-visual-token-compression`，标题覆盖图像与视频；connector 加指针；路径 2 挪进主线末尾。篇本身留在第 4 章（理由见 9.3） |
| 13 | low | 音频编码器来源缺 Gemma 4 的两个点 | 采纳。audio-tokens 来源列表与 RateLadder 各加两行；native-multimodal 补音频侧；§6.3 加核对项 |
| 14 | low | 端侧小模型没有专门角度 | 采纳。image-cost 加端侧 h2，ViT 量化附注移入；landscape 总表加「端侧档」一列 |
| 15 | low | 多语言 / 中文 OCR 为 0 | 采纳。visual-text-compression 加「ρ 随语言变」；doc-parsing 加多语言一节；blind-spots 补 CJK；标需补调研 |
| 16 | low | 七个 P2 候选并入时丢了要点 | 采纳。推理账拆到 ar-image-gen 与 diffusion-in-llm 两篇并补 roofline；dit 补参考图三条路；packing 补 message tree；vllm-media-path 补位置无关复用与碰撞界；blind-spots 补 CLIP Fig. 2；long-streaming-video 补 LiveCC 与连续 RoPE；thinker-talker 补 RelayS2S 数字。roofline 的回顾放进 `llm-inference-compute`† 的框，没有新开 llm 行（理由见 9.3） |
| 17 | low | 路径 7 跳过数据与评测的主场 | 采纳。插入 vlm-data、vlm-eval 的相应节，挂上 visual-retrieval 与 gui-agent-training |
| 18 | low | RL 章全是视觉，范围没写 | 采纳。rl-cot-less-seeing 加 MGRD 一段；第 6 章引言写明范围；§5 写明不开音频 RL 专篇的理由 |

批评者二（结构与写法）：

| # | 严重度 | 意见 | 处理 |
|---|---|---|---|
| 1 | high | KV 每 token 公式与 chunked prefill 是 llm 背景，却被定为 mm 主场 | 采纳。§0.4 新增 `llm-inference-compute`†，回顾框在 image-cost（KV、chunked prefill、算术强度）；§2 主场改为 llm†；删去「本专栏唯一主场」；§7 第 4 问把它列进先写的 llm 篇 |
| 2 | high | multicodebook-generation 标题把「MTP 模块」当成类别，自相矛盾 | 采纳。标题改用标准类别；「MTP 模块」只在正文作为 Depth Transformer 的实例；CodebookGrid 去掉 `mtp`；§2 行去掉 |
| 3 | medium | 知识篇把 K3 / V4 / V4.1 连载列为前置，方向反了 | 采纳。每篇第一行拆成「前置｜站内相关｜并入｜survey」，模型连载全部移到「站内相关」；DepDag 与 depcheck.py 只读前置 |
| 4 | medium | Qwen 特有细节在多处重复 | 部分采纳。13 vs 12.5 Hz 只在 audio-tokens 完整写；intro、video-time 改用变量；thinker-talker 只写变量，层号、`tts_pad`、源码跟踪移到卫星 02，图去掉层号；qwen-vl 02、03 只链接。帧率出入的主场留在 audio-tokens、K = 16 留作代入值（理由见 9.3） |
| 5 | medium | rl-zero-advantage 的 P0 推导与在线补救与模态无关 | 采纳。P0 推导并入 GRPO 回顾框；正文只留 VLM 的过滤窗口、不看图可答、感知题饱和；改名 `mm-rl-question-filtering` 与新标题；rl-recipes 删掉 log-ratio 掩码图，只留一句加链接。保留短篇与 P0Curve |
| 6 | medium | 一维 packing、SFT 回合掩码、全局分母是通用训练知识 | 采纳。§0.4 新增 `llm-packing-loss`†，两个回顾框分放 sequence-loss-packing 与 loss-normalization；§2 两行改写；正文只推多模态部分 |
| 7 | medium | Moshi 160 ms 与 RTF / 并发各有两个主场 | 采纳。80(1 + τ) 只在 multicodebook-generation；RTF 定义与 80 ms 预算只在 omni-latency；并发行与 vLLM-Omni 数字全部移到 omni-serving；omni-latency 标题加「单路」；§2 改写 |
| 8 | medium | 七个标题与正文或结论矛盾 | 采纳。rvq-codec、speech-semantic-tokens、coordinates、text-speech-timeline（五种）、视觉 token 压缩（五个位置）、vlm-data（四类做法）改标题；blind-spots 的初始化路线措辞与 §2 行改写 |
| 9 | medium | 单模型的名字当通用类别 | 采纳。omni-serving 限定「Thinker–Talker 类」并改标题；timeline 用「前缀比例约束下的交错」，ARIA 作例子；`mm-transfusion-bagel` 改名 `mm-diffusion-in-llm` |
| 10 | medium | 「五样东西」与「五个格子」两套切分，自造术语多，M-RoPE 写法不一 | 采纳。统一为「五个设计维度」加系统章；替换声码链、落点、定额、格子、注意力质量；M-RoPE、TMRoPE 统一；§0.5 加术语表 |
| 11 | medium | 阅读路径跳过多处前置 | 采纳。全部路径用 depcheck.py 核过，补上前置或改为「只读某节」；一小时路径声明为跳读，DepDag 不上色 |
| 12 | low | detokenize → diffusion-basics 的向后前置 | 采纳。改为指针，OT-CFM 框只摆结论；§0.4 改为「没有向后的前置」 |
| 13 | low | landscape 不属于生成章，文件名带年份 | 采纳。单独成第 10 章「全景」，第 9 章改名，文件改 `mm-landscape`，日期写进标题 |
| 14 | low | 三篇谱系文没有按 overview.md 一个机制一个 h2 | 采纳。thinker-talker 五种形态各一个 h2；doc-parsing 两条路各一个 h2；rl-recipes 按配方要素分 h2，时期只作颜色；附录 B 加更正说明 |
| 15 | low | 引用了不存在的 PI / YaRN 回顾框 | 部分采纳。§0.4 的 llm-rope 行加 PI / YaRN 框，放在 mrope 而不是 long-streaming-video（理由见 9.3） |
| 16 | low | encoder-placement 标题直接用「各自在等什么」 | 采纳。标题写出每种放法的代价 |
| 17 | low | qwen3-omni 03 不满足门槛，02 早于对应知识篇 | 采纳。删 03，Qwen3.5-Omni 要点散入知识篇，有权重后单开；开写时间改为 B3 之后 |

批评者三（第 1–5 章事实）全部采纳：

| # | 严重度 | 意见 | 处理 |
|---|---|---|---|
| 1 | medium | Qwen3.5-Omni 是文本时间戳与 TMRoPE 叠加；GLM-4.1V 早于 Qwen3-VL | video-time、text-speech-timeline、§2、§3.1、入口篇、landscape 统一改为「叠加」 |
| 2 | medium | Anthropic「缩到 XGA」是旧口径 | gui-agent-step 改为现行 computer-use 文档的上限与建议值，标快照日期；image-tokens 补上限 |
| 3 | medium | PaddleOCR-VL 92.56 / 92.86 是论文版本差 | visual-text-compression、doc-parsing 改写，并当作「分数跨版本不能比」的例子；§6.3 删去 |
| 4 | medium | K2.5 的注入时间是 Table 1 原值 | keep-text 的推导方向反过来：由 s、r 推 v = r(1 − s) = 10%；§6.3 删去 |
| 5 | medium | 4.1T 与 Qwen2-VL 的原句拼在一起 | sequence-loss-packing 改用 Qwen2-VL 的 1.4T；4.1T 要并列须先找到原句 |
| 6 | medium | SparseVLM 的 +2.8% 漏了比较对象 | 改为相对 FastV，补 2502.11501 |
| 7 | medium | K2.5「约 4×」与并列公式对不上 | 改为逐帧注意力的 4 倍、Qwen τ = 2 tube 的 8 倍 |
| 8 | low | EVS 不全在进 ViT 前 | 压缩位置图两处都标，注明 vLLM 实现的是 embedding 版 |
| 9 | low | DatBench 是「最多 70%」 | vlm-eval、§6.2 改 |
| 10 | low | 随机一帧 > 50% 出自 VideoEval-Pro | vlm-eval 改出处与对象，§0.2、§8 补 2505.14640 |
| 11 | low | 15.3% 不是 OSWorld 评测器误判率 | gui-agent-step 改为 Mis-Score 的审计口径，补 2607.28367 |
| 12 | low | resampler FLOPs 随 $N_v$ 增长 | connector 改为「输出长度与分辨率无关」 |
| 13 | low | `longest_edge` 已按代码核实 | video-tokens 写结论；§6.3 只留「v5.22 默认值是否已改」 |
| 14 | low | GLM-OCR 的 5.2 token/步已能确认 | doc-parsing 写一手数字；§6.3 只留 94.6 / 94.62 |
| 15 | low | K2.5 不是在 LLM 预训练期从头混入视觉 | native-multimodal、training-stages、keep-text、§3.4、§6.2 改为「从 K2 checkpoint 续训 15T 图文 token」 |

批评者四（第 6–9 章事实）全部采纳：

| # | 严重度 | 意见 | 处理 |
|---|---|---|---|
| 1 | high | 卫星 qwen-vl 00「ViT 没换」不成立 | 改为 Qwen2.5-VL → Qwen3-VL 换过一次 ViT；01 注明只适用于 Qwen3-VL 及以后；附录 A 的 LS#0 加注；§6.2 加误解 |
| 2 | medium | Qwen3-Omni 不是「唯一」资料齐全的开源 omni | §3.1 删「唯一」，改写开连载的理由 |
| 3 | medium | MinMo 式 (1) 与 Table 21 混写 | omni-latency 拆成 350 + 250 = 600（理论）/ 约 800（实测）；§0.2 补 Table 21；LatencyWaterfall 把 250 ms 归到轮次判定列 |
| 4 | medium | zero-RL「aha」不只在 2B 上复现 | rl-recipes、§6.2 补 MM-Eureka-Zero-38B，§8 补两个编号 |
| 5 | medium | vLLM-Omni 并发 64 的数字出自博客，且行没对齐 | omni-serving 改为博客的逐项数字；§0.2、§8 补博客 |
| 6 | low | 「DDPO 2312.00849」是 RLHF-V | §8 改名并补 LLaVA-RLHF、mDPO、MPO 的编号 |
| 7 | low | HunyuanImage 3.0 生成头已可核实 | diffusion-in-llm 写结论；§6.3 删去 |
| 8 | low | BAGEL GenEval 已核实，能力顺序缺编辑 | diffusion-in-llm 写 0.82 / 0.88 与 2.64T，注明口径；§6.3 删去 |
| 9 | low | LongCat-Audio-Codec 编号 | 填入 2510.15227，§3.3、§8、rvq-codec 都已写 |
| 10 | low | RT-2 与 OpenVLA 的分箱混写 | vla-actions 分开写；§6.2 加一条 |
| 11 | low | 编码器规模的例外只举了 InternVL | landscape 补 Mage-ViT 4B 与 Step 系 PE ViT |
| 12 | low | 「只用 1D」不准确 | landscape、connector、mrope 改为「1D 或不加旋转」 |
| 13 | low | [24,20,20] 与 [11,11,10] 的作用层写混 | 卫星 02 与 mrope 拆成两句 |
| 14 | low | 奖励演化与 k1.5 的时间顺序 | rl-visual-rewards 注明按机制排序并给出时间顺序；rl-recipes 时期名改为「2025 年的工业配方（2025-01 到 2025-08）」 |
| 15 | low | 索引漏掉若干给了数字的来源 | §8 补齐 15 个编号与两篇博客 |

### 9.3 没采纳或部分采纳的意见及理由

没有整条拒绝的意见；high 全部采纳。以下几条换了放置位置或做法：

1. **`mm-speech-lm-training` 放第 7 章末尾**（批评者一第 4 条建议紧跟 thinker-talker）。交错预训练要用 text-speech-timeline 的排法，Moshi 的损失权重要先知道语义码本与声学码本，放末尾就不需要向后指针。
2. **语音问答与音频理解的评测放 `mm-speech-lm-training`**（批评者一第 7 条建议放 vlm-eval 或 thinker-talker）。vlm-eval 是图像与视频分数的主场，加音频簇会把它拉成目录；thinker-talker 讲结构。训练与评测放在一起，和第 3 章的写法对称。
3. **不新开 `mm-safety`**（批评者一第 9 条把它列为可选）。11 份 survey 里没有一条安全方面的一手资料，现在列篇目写不出有出处的要点。先在 gui-agent-step 写 prompt injection 一节，专篇交作者决定（§7 第 11 问）。
4. **`mm-visual-token-compression` 留在第 4 章**（批评者一第 12 条的出发点是图像读者找不到它）。压缩率的例子和引擎里的 EVS / VidCom2 都以视频为主，篇内要用 video-tokens 的计数公式；挪到第 2 章会多出一条向后前置。可发现性靠新标题、connector 的指针和路径 2 解决。
5. **roofline 不新开 llm 行**（批评者一第 16 条建议链 llm-perf 的 roofline 调研）。`inference-compute.md` 已经推了 decode 的算术强度，并进 `llm-inference-compute`† 的同一个回顾框，全专栏少一个框。
6. **Qwen3-Omni 的帧率出入留在 `mm-audio-tokens`，K = 16 留作代入值**（批评者二第 4 条建议卫星开后整段移走）。卫星发布后再删已发布知识篇的内容，会造成反复改稿；audio-tokens 的 ConfigCard 本来就列 Qwen3-Omni 的 audio_config，按 §0.5「知识篇只代入数字」的规则可以留。卫星 01 只补源码跟踪。K = 16 是 Depth Transformer 步数和首包账要用的数，同样按代入值处理；层号 24 / 48、`tts_pad` 与源码跟踪按建议移到卫星 02。
7. **`mm-rl-question-filtering` 保留为独立短篇并保留 `P0Curve`**（批评者二第 5 条的备选是并进 rl-visual-rewards）。GRPO 回顾框要放在最早发的 RL 篇；图的主体是各家 VLM 的过滤窗口，P0 推导本身在框里。
8. **PI / YaRN 回顾框放 `mm-mrope`**（批评者二第 15 条建议放 long-streaming-video）。VT#11 已移到 training-stages，long-streaming-video 不再是最大的用户；mrope 在 B1，和 1D RoPE 框同属一组，「交错分配为什么和 YaRN 兼容」本身就要用这个框。
