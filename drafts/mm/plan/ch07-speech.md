# 多模态笔记 PLAN §1 每篇要点：第 7 章 语音输出与实时对话

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 7 章 语音输出与实时对话

本章前四篇是 token 账（离散化、语义 token、多码本生成、还原成波形），中间四篇是延迟账（谁来生成、首包、时间线、全双工），最后一篇讲语音 LLM 怎么训和评。理解侧的音频输入已在第 1 章 `mm-audio-tokens` 讲完。

### mm-rvq-codec（order 0｜B1｜P1）离散语音输出的基础：VQ 的训练技巧与 RVQ 多码本的码率账
前置：`mm-audio-tokens`｜站内相关：无｜并入：AS#2｜survey：audio-speech §1.4、§2.2–2.4、A4
- 开头放第 7 章的「本章地图 + 固定问题」框。为什么很多模型在输出侧离散：LLM 的 softmax 头需要一个有限词表；理解侧连续、输出侧多数离散的不对称，呼应 `mm-audio-tokens` 开头的排除项。连续 latent 的输出路线也存在（`mm-speech-semantic-tokens` 末节），离散还是连续仍未收敛。
- VQ 基础（本专栏向量量化的唯一主场，语义 token 篇与生成章引用）：最近邻量化；straight-through $z_q=z_e+\mathrm{sg}(e-z_e)$；$\mathcal L=\mathcal L_\text{rec}+\|\mathrm{sg}[z_e]-e\|^2+\beta\|z_e-\mathrm{sg}[e]\|^2$（β = 0.25）；码本坍缩的成因与对策（EMA、k-means 初始化、dead code 重置、factorized + L2 归一化）；FSQ 的隐式码本 $|C|=\prod L_i$，index 按 (2K+1) 进制展开。
- SoundStream 的推导：6 kbps、75 Hz 下每帧 80 bit，单个 VQ 需要 $2^{80}$ 个码字，存不下；拆成 8 层 RVQ，每层 1024 个码字。RVQ 前向与 quantizer dropout（同一个 codec 支持可变码率）。
- 码率 $R=f_r\sum\log_2N_q$，帧率 $f_r=f_s/\prod\text{stride}$：Mimi 24000/1920 = 12.5 Hz、EnCodec 75 Hz、DAC 86 Hz；GLM-4-Voice 表 1 折算每帧 bit 数 12 / 12 / 14 / 16：帧率越低，码本越大。
- codec 横向对照（EnCodec、DAC、Mimi、SNAC、XCodec2、WavTokenizer、BiCodec、LongCat-Audio-Codec 2510.15227），以及单码本路线能走多远。「码率越高越适合 LLM」不成立：同样 50 token/s，单层 DAC 的 WER 74.55，XCodec2 2.47。
- 图：RVQ 逐层残差示意；`QuantGeometry`（VQ 与 FSQ 的几何对照，生成章复用）；codec 码率-帧率散点（标 WER 或重建质量）。

### mm-speech-semantic-tokens（order 1｜B2｜P1）语音 token 按训练目标分语义和声学两端：从 HuBERT k-means、有监督 FSQ 到 split RVQ
前置：`mm-rvq-codec`｜站内相关：无｜并入：AS#1、AS#5、AS#9（:::details 动手）｜survey：audio-speech §1.4、§2.6、§2.9、A3/A5/A10
- 先排除：语义 token 不是文本 token，也不是音素；「语义 token 没有声学信息、codec token 没有语义」只是程度问题，两者在同一条连续谱的两端。
- HuBERT 迭代聚类（写出 k-means 目标）：第一轮 MFCC 聚 100 类，第二轮用第 6 层特征聚 500 类。AudioLM 表 I：语义 token 250 bps（25 Hz × 10 bit）时 ABX 6.7、ViSQOL 1.1；声学 token 6 kbps 时 ABX 17.8、ViSQOL 3.9。
- 有监督语义 token：CosyVoice 在 ASR 编码器里插 VQ（4096）→ CosyVoice 2 改成 FSQ（D = 8、L = 3，$3^8=6561$，码本利用率 23% → 100%）→ CosyVoice 3 用 MinMo 做多任务；GLM-4-Voice 12.5 Hz、175 bps。
- 语义 token 不带音色，所以 TTS 要靠 prompt 或 speaker embedding 补回来。
- 把语义塞进第一层码本（AS#5）：SpeechTokenizer 的 HuBERT 蒸馏、Mimi 的 split RVQ（语义一个 VQ + 声学 7 层 RVQ）、X-Codec、XY-Tokenizer、Qwen-TTS-Tokenizer-12Hz。2026 年的分化：MOSS-Audio-Tokenizer 不用教师、靠规模；连续 latent 路线（VibeVoice、Ming-UniAudio、VoxCPM2）。离散还是连续仍未收敛，照写为开放问题。
- :::details 动手（AS#9）：同一段语音过 Mimi、XCodec2、S3Tokenizer，量码率、看码本利用率、逐层去掉 RVQ 码本听重建（尚未在 GPU 上实测）。
- 图：语义-声学连续谱散点（ABX × 重建质量）；split RVQ 结构图。

### mm-multicodebook-generation（order 2｜B1｜P1）多码本语音 token 有四种生成顺序：展平、并行与 delay、首层自回归加其余非自回归、Depth Transformer 沿码本维自回归
前置：`mm-rvq-codec`、`llm-speculative-decoding`†（不放框，「MTP 三义」一句暂链 K3 第 6 篇、V4 第 6 篇）｜站内相关：`kimi-k3-06`、`deepseek-v4-06`（两篇的 MTP 一节）｜并入：AS#3、OM#5｜survey：audio-speech §1.5、§2.5、A6；omni §1.4、D4、P2-a
- 用 MusicGen 的 pattern 记号统一 flatten、parallel、delay、coarse-first：$P_s=\{(s-k+1,k)\}$；三种分解的概率式与自回归步数 T·K、T、T + K − 1。MusicGen 表 4：flatten 6000 步 FAD 0.86 优于 delay 1500 步 0.96，delay 不是精确分解。
- 首层自回归加其余非自回归：VALL-E 第 1 层码本 AR，后 7 层 NAR。
- Depth Transformer 沿码本维自回归（本专栏多码本自回归的唯一主场）：RQ-Transformer 的大 Temporal 模型每帧跑一次，小 Depth 模型沿码本维跑 K 次；每秒音频 FLOPs ≈ $2P_\text{big}f_r+2P_\text{small}f_rK$。Moshi 的 acoustic delay 与理论延迟 80(1 + τ) ms 只在这里推（τ = 1 时 160 ms；Moshi 的两路流在 `mm-full-duplex`）。Qwen3-Omni 所谓「MTP 模块」是这一类的实例：5 层约 80M，固定 15 步补残差码本（K = 16），固定 KV 便于 batch（`code_predictor_config`，config 可见）。
- 「MTP 三义」写一句（移植自 modality）：Qwen3-Omni 的「MTP 模块」和 DeepSeek / K3 的 MTP（预测未来 token，再当投机解码草稿，见 V4 第 6 篇、K3 第 6 篇）不是一回事，和 OCR 一步出多个 token（`mm-doc-parsing`）也不是一回事。
- 其他做法：Baichuan-Omni-1.5 的 3 层 depth + 8 个分类头；LongCat 的 4 个 head 错开一步；MiMo-Audio 的 patch encoder 4 帧 → 6.25 Hz 加 patch decoder delay 0–7（上下文长度 = G + max D = 4 + 7 = 11）；MOSS-TTS 在同一个 tokenizer 下比较 delay 与 local transformer（少有的同条件实验，结论偏「delay 更简单，local transformer 学得更快」）。
- 图：`CodebookGrid`（T × K 网格上 flatten / parallel / delay / coarse-first / depth 的生成顺序）；Temporal / Depth 两个方向的计算量条。

### mm-speech-detokenize（order 3｜B2｜P1，由 P2 升级：首包延迟篇依赖它）token 变回声音有两条路：flow matching 生成 mel 再过声码器，或因果 codec decoder 直接出波形，各自给首包加多少延迟
前置：`mm-multicodebook-generation`｜站内相关：无｜并入：AS#6｜survey：audio-speech §1.7、§2.8、A7
- 两条路：token → flow matching → mel → 声码器；token → codec decoder 直接出波形。
- OT-CFM 结论框（只摆结论，不推导）：速度场、$\mathcal L_\text{CFM}$ 的形式、ODE 步数，写到不看生成章也能读懂；完整推导在 `mm-diffusion-basics`（指针，不是前置）。
- 流式改造：CosyVoice 2 的 chunk-aware causal CFM（look-ahead 卷积、训练时 mask 掉末尾 70–100% 的帧）；Kimi-Audio 每个 chunk 后看 4 个 token；Qwen2.5-Omni 滑窗 DiT 的感受野为 4 个 block（DiT `block_size` 的文档默认 64 与代码默认 24 不一致，标出）。
- Qwen3-Omni 换成约 200M 的因果 ConvNet；config 里 ConvNeXt 上采样之前还有 8 层滑窗（72 帧）因果 Transformer，只看左侧，仍可单帧流式（config 可见）；Code2Wav 的输出采样率论文没写清，查代码确认。
- 延迟账：look-ahead 帧数 × 帧长 = 声码端的最小延迟。RTF 的定义与每帧 80 ms 的预算在 `mm-omni-latency`，这里只给这一段的最小延迟。
- 整句非自回归 TTS（F5-TTS、E2 TTS）为什么不适合流式对话。
- 语音输出怎么评（本专栏 TTS / 语音输出质量指标的唯一主场，需补调研）：用 ASR 回转写后算 WER（内容对不对）、UTMOS 等 MOS 预测器（自然度）、说话人相似度 SIM（音色）；各指标依赖的 ASR / 评分模型版本不同，跨论文不能直接比。
- 图：两条路的方块图与各段延迟；chunk-aware causal mask（`AttnMaskGrid`）。

### mm-thinker-talker（order 4｜B2｜P1）语音对话模型从级联走到 Thinker–Talker：文本和语音分给谁生成，中间传 hidden state 还是 token
前置：`mm-audio-tokens`、`mm-multicodebook-generation`、`llm-moe`†（暂链 `deepseek-v4-05-moe`）、`llm-inference-compute`†（chunked prefill 回顾框在 image-cost）｜站内相关：无｜并入：OM#1、OM#9、AS#8、OM#8｜survey：omni §1.1–1.2、§1.6、P1-b/P2-d/P3-a；audio-speech §8、A9
- 按 overview.md 写：五种形态的谱系流程图（OM#9 + AS#8 合成一张），每条边标「加了什么」，节点可点到 h2。音频 LLM 2023–2026 的趋势（从零训编码器、进 LLM 的帧率 25 → 12.5 → 6.25 Hz、多码本 + Depth Transformer、音频推理与 RL）标在边上。先排除：「端到端 = 不经过文本」不成立。
- 五种形态各占一个 h2，每节回答同一组问题：输入表示、输出表示、帧率、文本能力靠什么保住。
  - 级联：ASR → LLM → TTS。
  - 对齐式：LLaMA-Omni、Freeze-Omni、MinMo，冻结或少动 LLM，语音头接在 LLM 后面。
  - 原生交错：GLM-4-Voice、Kimi-Audio、Step-Audio 2，语音 token 进词表（交错比例在 `mm-text-speech-timeline`）。
  - Thinker–Talker（本篇主体）：分成两个解码器的理由是避免语音训练干扰文本能力。Qwen2.5-Omni 的双轨输入（高层表示 + 采样文本的 embedding），以及为什么光有 hidden 不够；Qwen3-Omni 的文本只走 token embedding，多模态位置走 Thinker 第 l 层 hidden。Talker 每步输入 = 上一帧 K 个码本 embedding 之和 + 文本 embedding；Thinker 与 Talker 异步 chunked prefill 的时序；「Talker 要等 Thinker 写完整段」不成立。Qwen3-Omni 的 l、总层数、文本用完后的补位 token 与源码单步跟踪归卫星 `qwen3-omni` 02，本篇只写变量。对照「LLM + 小语音 LM」：MinMo（最终层 hidden + 文本）、Freeze-Omni（hidden 进 prefix KV）、MiniCPM-o 4.5（hidden 与文本 embedding 相加）。
  - 全双工：一段话加指针，内容在 `mm-full-duplex`。
- 解耦之后能做的事（OM#8）：插 RAG、function call、安全过滤（与 `mm-gui-agent-step` 的 prompt injection 一节互链），Thinker 与 Talker 用不同 system prompt；快慢两层：KAME 把后端 LLM 的文本实时注入、MoshiRAG 异步检索、DuplexOmni 的交互层 + 思考层；RelayS2S 的快路径先投机说一个前缀、慢路径接着说、校验器决定是否交接，合成对话上 P90 首块延迟 81 ms，级联基线 1,006 ms（不含 TTS 与网络，2603.23346 摘要），推快慢两路的延迟与正确率权衡。多为 2026 年新论文，写前读正文。
- 末尾讲框架怎么表达：transformers 里 Qwen3-Omni 的 thinker / talker / code2wav 三个子模块与 generate 的串法；vLLM-Omni 的 stage 抽象只提一句（细节在 `mm-omni-serving`）。图：谱系流程图；Thinker → Talker 数据流（第 0 层 embedding 与第 l 层 hidden、ΣK 码本 + 文本、Depth Transformer K − 1 步、声码器单帧），图上不写具体层号。

### mm-omni-latency（order 5｜B2｜P1）单路请求的语音首包延迟由六段串行时间组成：用 Qwen3-Omni、MinMo、Freeze-Omni 的表逐项对账
前置：`mm-audio-tokens`、`mm-multicodebook-generation`、`mm-speech-detokenize`、`mm-thinker-talker`、`llm-serving-cache`、`llm-inference-compute`†（chunked prefill 回顾框在 image-cost）｜站内相关：无｜并入：OM#0｜survey：omni D1–D2、P1-a；audio-speech §2.7；mm-systems §2.8；landscape-2026 D5
- 先排除：「234 ms 首包 = 用户说完到听到」不成立。Qwen3-Omni 的账从尾包预处理算起，不含端点检测和网络；各论文口径不同（是否含端点、GPU 型号、并发数、冷启动），不能横向比。级联 Voice Mode 2.8 s / 5.4 s 的来源（Hello GPT-4o 博客），对照 GPT-4o 的 232 / 320 ms（测量口径未公开）。
- 总式（本专栏首包延迟分解的唯一主场，只算单路请求）：T = 端点检测 + 尾包编码 + Thinker 尾包 prefill 与前 k 个文本 token + Talker 前 w 个语音单位 + 首块波形 + 网络；chunked prefill 让 prefill 只剩尾包一项。每一项的机制链到前四篇，本篇只算时间。PD 分离一句指向 `mm-epd`。
- Qwen3-Omni Table 2 的单并发行逐项复现：音频 234 = 72 + 88 + 57 + 14 + 3，视频 547 = 160 + 160 + 210 + 14 + 3。并发 4 / 6 的行在 `mm-omni-serving`。
- 其他模型：MinMo 要拆开写——§3.2 式 (1) 是语音解码器的理论延迟，只含 5 个文本 token + 15 个语音 token + token2wav 三段，150 + 70 + 130 = 350 ms；再加全双工预测器的判定时间 250 ms，才是 §4.5 Table 21（2×L20、BF16）的 600 ms 理论值，论文同时写实测约 800 ms。Freeze-Omni 统计延迟 745 ms、实际约 1.2 s；LLaMA-Omni 2 231 + 166 + 186 = 583；GLM-4-Voice 首包前要解 13 + 10 = 23 步。k、w 对照：GLM-4-Voice 13/10、MinMo 5/15、LLaMA-Omni 2 3/10、Qwen3-Omni 1/1。
- 端点检测往往是最大的一段（LongCat 600–700 ms）；投机式 prefill → decode 切换。
- 流式不卡顿的条件（本专栏 RTF 定义的唯一主场）：$RTF=T_\text{gen}/T_\text{audio}$，12.5 Hz 下每帧有 80 ms 的预算，单并发时 RTF = (t_Thinker + t_Talker + t_Depth + t_codec)/80 ms，复现 Qwen3-Omni 单并发的 0.47；Qwen3.5-Omni 的 RTF ≈ Talker TPOP / 80 ms（推算，由此反推 Talker 仍是 12.5 Hz 也只是推算）。并发上来以后的 RTF 在 `mm-omni-serving`。
- 图：`LatencyWaterfall`（多个模型的单路分段，端点检测单列，MinMo 的 250 ms 归到「端点 / 轮次判定」列）；每 80 ms 帧的 RTF 预算条（单并发）；`ConfigCard`（Qwen3-Omni：码本数 K = 16、Depth Transformer 层数与步数、帧率，各标来源）。

### mm-text-speech-timeline（order 6｜B3｜P1）文本和语音排在一条时间线上有五种办法：固定比例交错、逐帧叠加、时间对齐的文本流、并行头与前缀比例约束下的交错
前置：`mm-thinker-talker`、`mm-speech-semantic-tokens`｜站内相关：无｜并入：OM#2、AS#7｜survey：omni §1.3、D3、P1-c；audio-speech §1.6、A8
- 为什么输出要同时带文本：文本先行能借上 LLM 的知识（Moshi 的 inner monologue）。
- 速率梯子：文本每秒 3–4 token，语音 12.5–50 帧/秒、1–16 个码本；Qwen 输入侧 25 → 12.5 → 6.25 Hz，10 小时音频 = 225k token；码率 = $f\sum\log_2V_q$（Mimi 1.1 kbps；GLM-4-Voice 175 bps 对应 14 bit 码本，推算）。
- 五种办法各占一个 h2：
  - 固定比例交错与文本领先条件 $Nf/M\ge r$：GLM-4-Voice 13:26、MinMo 5:15、LLaMA-Omni 2 3:10、CosyVoice 2 5:15；Step-Audio 系的比例 survey 里记录不一致（Step-Audio 2 没有具体数），动笔前核实；LLaMA-Omni 2 的 R / W 消融。
  - 逐帧叠加：Qwen3-Omni 每帧文本与语音 embedding 相加。
  - 时间对齐的文本流：Moshi 的 PAD / EPAD，PAD 约占 65%；DSM：文本延迟就是 ASR，音频延迟就是 TTS（Voxtral Realtime 480 ms）。
  - 并行头 + blank：Kimi-Audio 在音频 token 前放 6 个 blank（两个 head 的相对延迟没有具体数）；Fun-Audio-Chat 5 Hz 主干、25 Hz 输出头。
  - 前缀比例约束下的交错：约束 $n_s/n_t\le N_s/N_t$，针对编码效率低的语言；例子是 Qwen3.5-Omni 的 ARIA，具体调度算法论文没写，正文标注。
- 音视频输入侧的时间对齐（TMRoPE，以及 Qwen3.5-Omni 在 TMRoPE 上叠加文本时间戳）只链 `mm-video-time`。
- 图：同一句话在五种排法下的 token 排布对照；`RateLadder`（各模型输入、输出帧率）。

### mm-full-duplex（order 7｜B3｜P1）全双工的轮次判断可以放在四个位置：外部 VAD、分类头、token 序列与共享表示
前置：`mm-omni-latency`、`mm-text-speech-timeline`、`mm-multicodebook-generation`｜站内相关：无｜并入：OM#3、OM#4｜survey：omni §1.5、D4–D6、P1-d/P1-e
- 先排除：全双工不等于能被打断。半双工 + VAD 也能停播；全双工指边生成边消费输入，由模型自己决定开口、停下、附和。
- L0–L3 分层（全双工综述 2606.19453）；L1：Freeze-Omni 三态头（只在 chunk 最后一帧有标签）、MinMo Full Duplex Predictor；推分类头与 NTP 的多任务损失。
- L2 双流以 Moshi 为主例（本专栏 Moshi 双流结构的主场；Moshi 不写成模型拆解，按机制拆到四处：RQ-Transformer、acoustic delay 与 80(1 + τ) 的推导在 `mm-multicodebook-generation`，PAD / EPAD 在 `mm-text-speech-timeline`，损失权重在 `mm-speech-lm-training`，其余在这里）：Helium 7B + Mimi（12.5 Hz、8 × 2048、语义层蒸馏自 WavLM；码率 12.5 × 8 × 11 = 1100 bps）；17 条流（文本 + Moshi 语义 + 7 条延迟声学 + 用户 8 条）；展平是每秒 100 步，RQ-Transformer 压回每秒 12.5 步；理论延迟 160 ms（τ = 1，推导见 `mm-multicodebook-generation`），L4 上实测约 200 ms；后续 PersonaPlex、Hibiki。
- L2 的其他做法：SyncLLM 先估计用户下一块、SALMONN-omni 的 `<think>` / `<shift>`、MiniCPM-o 4.5 的 Omni-Flow + `[listen]`、DuplexOmni 480 ms 时间片、BayLing-Duplex 只加几个特殊 token。
- 时间片预算：Moshi 80 ms / SyncLLM 160 ms / DuplexOmni 480 ms / MiniCPM-o 4.5 1 s；时间片序列格式 [v_k, a_k, o_k 或 [listen]]；反应延迟下界：最坏 t + 计算，平均约 t/2 + 计算；MiniCPM-o 4.5 消融中 0.1–0.2 s 的片明显变差。
- 全双工的数据从哪来：Moshi 四阶段训练里用 Fisher 学重叠说话、约 4,000 小时人–人对话、合成的 Writer–Director 对话。
- 评测与 2026 年的新问题：Full-Duplex-Bench v1–v3、TurnBench；state inertia、说出的与播出的不一致；DuplexPO 把「何时说」与「说什么」拆开做 RL（2607.07148，第 6 章引言链到这里）。闭源产品（GPT-Realtime、Gemini Live、Seeduplex）只写有日期、有官方出处的行为描述。
- 图：L0–L3 层级图（每层挂代表模型）；`CodebookGrid`（Moshi 17 条流 × 帧，标 τ = 1 的错位与 Temporal / Depth 两个方向）；不同片长的时间片序列图。

### mm-speech-lm-training（order 8｜B3｜P2）语音 LLM 的训练与评测：交错预训练、模态配比、多码本损失权重，以及语音回答怎么打分
前置：`mm-speech-semantic-tokens`、`mm-multicodebook-generation`、`mm-thinker-talker`、`mm-text-speech-timeline`｜站内相关：无｜并入：无（批评意见新增；AS#8 的数据规模趋势从 thinker-talker 移来）｜survey：omni 第 31–32 行与关键数字表（第 213–247 行）；audio-speech 关键数字表（第 245–250 行）、§8
- 本篇是语音 LLM 训练与评测的唯一主场，和第 3 章的 VLM 训练对称。先排除：语音 LLM 不是从零训的，多从文本 LLM 初始化；2504.02398 的 scaling 分析显示，从文本 LM 初始化再做语音–文本交错，比无文本的语音 LM 更省算力（拟合形式与 Chinchilla 同形，回顾框在 `mm-native-multimodal`，指针）。
- 语音–文本交错预训练：GLM-4-Voice 1T token 交错预训练；交错的排法链 `mm-text-speech-timeline`，这里只讲配比与规模。
- 模态配比：Qwen3.5-Omni 预训练 S2 约 4T token（文本 0.92、音频 1.99、图像 0.95、视频 0.14、音视频 0.29）；LongCat Stage-1 文本:音频 token = 2:1、5.1T token；音频数据规模从 13M 小时（Kimi-Audio）、20M / 40M 小时（AuT）到 100M+ 小时（MiMo-Audio）。口径（token、小时、样本）照 `mm-keep-text` 的换算表标出。
- 多码本损失权重：LongCat Stage-1 的 a / b / c / d = 1.75 / 0.25 / 1.5 / 0.1（每个权重对应哪类 token 动笔前对 §3.2.2）；Moshi 语义码本 100、声学码本 1（从 `mm-full-duplex` 移来）。用 `mm-loss-normalization` 的梯度份额式算各码本实际拿到的梯度比例（我算的）。
- Talker 怎么训：Qwen2.5-Omni / Qwen3-Omni 的 Talker 训练阶段（需补调研，读两篇报告的训练节）。
- 加音频后文本和视觉掉不掉：Qwen3-Omni 声称与同尺寸单模态模型相比没有退化（对照条件动笔前核实），按 `mm-keep-text` 的证明标准判断这个对照够不够。
- 训完怎么评（需补调研）：语音问答的打分方式（ASR 转写后用 LLM judge，还是直接对音频打分）、音频理解 benchmark 的构造与随机基线；TTS 质量指标在 `mm-speech-detokenize`。
- 图：各模型模态配比的堆叠条（标口径）；各码本损失权重与梯度份额条。
