# Omni 模型与实时语音交互

调研日期 2026-10-02。一手资料的本地副本（arXiv HTML 转文本、HF config、transformers 源码）在本次会话的 scratchpad 里，没有放进仓库；下面每条结论都给了 arXiv 号、章节、表号或 config 字段，可以对回原文。
「推算」= 我用论文数字算出来的，论文没有直接写；「未核实」= 只有二手来源或没有查到。

---

## 0. 这一块回答 LLM 开发者的什么问题

熟悉 LLM 的读者看 omni 模型，卡住的地方通常不在「语音怎么变 token」（那是 speech tokenizer 子领域），而在下面这些问题：

1. **用户说完话，多久能听到第一个音节？这段时间花在哪？** 首包延迟由哪几段组成，各段和 TTFT、TPOT 是什么关系，哪几段能靠 chunked prefill 藏起来、哪几段藏不掉。
2. **文本和语音谁先生成？由谁生成？** 一个解码器交错输出两种 token，还是 Thinker 出文本、Talker 出语音？两者之间传的是 hidden state、token embedding，还是文本？
3. **文本 token 和语音 token 的速率不一样，怎么排在一条时间线上？** 文本每秒约 3–4 个 token（英文），语音 codec 每秒 12.5–50 帧、每帧 1–16 个码本。固定比例交错（13:26、5:15、3:10）、逐帧加一个文本 embedding、按前缀比例约束（ARIA）分别在解决什么。
4. **「全双工」到底改了模型的什么？** 轮次判断（该不该开口、该不该停）放在外部 VAD、放在 LLM hidden state 上的分类头，还是放进 token 序列本身？时间片多长？
5. **服务起来和纯文本 LLM 有什么不同？** 三级流水线（Thinker → Talker → Code2Wav）怎么拆分部署、怎么按 chunk 异步传递；RTF < 1 的条件怎么算。

一句话：**这一块讲「端到端语音对话模型的生成侧与交互侧」：延迟账本、Thinker–Talker 分工、文本–语音交错、全双工轮次判断，以及它们在服务端的形态。**

---

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 级联 vs 端到端的起点

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 级联语音对话的延迟问题 | ASR → LLM → TTS 三个模型串行，延迟逐段叠加 | OpenAI, *Hello GPT-4o*（2024-05-13，https://openai.com/index/hello-gpt-4o/ ；页面对 WebFetch 返回 403，以下数字经搜索摘要核实）：旧 Voice Mode 平均延迟 2.8 s（GPT-3.5）/ 5.4 s（GPT-4），「a pipeline of three separate models」 |
| 端到端 omni 的公开事实 | 同一个网络处理所有输入输出 | *GPT-4o System Card*，arXiv 2410.21276（2024-10-25）：「trained end-to-end across text, vision, and audio」；音频输入的响应「as little as 232 milliseconds, with an average of 320 milliseconds」。测量口径（是否含端点检测、网络）未公开 |
| 「对齐式」语音 LLM：文本 LLM + 外挂语音解码器 | LLM 先出文本或 hidden state，另一个小模型据此出语音 token | LLaMA-Omni（arXiv 2409.06666，Llama-3.1-8B + 2 层 NAR 流式解码器 + CTC，延迟「as low as 226ms」，L40）；LLaMA-Omni 2（2505.02625，Qwen2.5 0.5B–14B + CosyVoice2 式 AR TTS LM，Read-R-Write-W）；Freeze-Omni（2411.00774，LLM 完全冻结）；MinMo（2501.06282，Qwen2.5-7B + CosyVoice2 的 voice token LM） |
| 「原生」语音 LLM：语音 token 进词表 | 扩词表，文本与语音 token 在同一序列里 | GLM-4-Voice（2412.02612，12.5 Hz 单码本，1T token 交错预训练）；Spirit LM（2402.05755）；Step-Audio（2502.11946）/ Step-Audio 2（2507.16632）；Kimi-Audio（2504.18425）；Baichuan-Omni-1.5（2501.15368） |
| 交错预训练的 scaling | 从文本 LM 初始化 + 语音–文本交错，比无文本 SLM 更省算力 | *Scaling Analysis of Interleaved Speech-Text Language Models*，2504.02398 |

### 1.2 Thinker–Talker 一脉（Qwen-Omni 系列）

| 版本 | Thinker → Talker 传什么 | Talker 输出 | 波形还原 | 出处 |
|---|---|---|---|---|
| Qwen2.5-Omni（2025-03） | 「both high-level representations and embeddings of the text tokens sampled by Thinker」；Talker 是「dual-track autoregressive Transformer」，受 Mini-Omni 启发 | qwen-tts-tokenizer 单码本（config `num_embeds`=8193） | Flow-Matching DiT（滑窗块注意力，感受野 4 块：回看 2、前看 1）→ 改造的 BigVGAN | arXiv 2503.20215 §2.3（Talker 输入）、§2.4（滑窗 DiT，Fig.4） |
| Qwen3-Omni（2025-09） | 论文：「Talker no longer consumes the Thinker's high-level text representations and conditions only on audio and visual multimodal features」。代码：多模态位置取 Thinker 第 24 层 hidden（`accept_hidden_layer`=24，Thinker 共 48 层），文本位置取 Thinker 的输入 embedding（第 0 层），各过一个 ResizeMLP | 16 码本 RVQ、12.5 Hz（`num_code_groups`=16，`codebook_size`=2048）。主干每步出第 0 码本，MTP 模块（5 层 dense）补出其余 15 个 | Code2Wav：论文称「lightweight causal ConvNet」，约 200M；config 显示前面还有 8 层滑窗（72 帧）因果 Transformer，再接 ConvNeXt 上采样与因果转置卷积，总上采样 8·5·4·3·2·2 = 1920，24 kHz / 1920 = 12.5 Hz | arXiv 2509.17765 §2.1、§2.4、Table 1；HF `Qwen/Qwen3-Omni-30B-A3B-Instruct/config.json`；transformers `modeling_qwen3_omni_moe.py` |
| Qwen3.5-Omni（2026-04） | Talker「conditioned on … historical text tokens, multimodal representations, and the streamed text of the current turn」；新增 Talker 专用 system prompt（声音克隆、可控）；用 ARIA 把双轨输入改成单流交错 | RVQ 多码本 + MTP（码本数、帧率未公开） | 因果 ConvNet | arXiv 2604.15804 §2.1、§2.4、§2.5 |

### 1.3 文本–语音交错 / 并行生成的几种排法

| 排法 | 机制 | 代表 |
|---|---|---|
| 先文后音（整句） | 先生成完整文本 A_t，再生成语音 A_s。首包要等整句文本 | GLM-4-Voice 论文 §3.3 作为反例提到 |
| 固定比例分块交错 | 每 N 个文本 token 后接 M 个语音 token | GLM-4-Voice 13:26（「Streaming Thoughts」）；MinMo 5:15（来自 CosyVoice 2）；LLaMA-Omni 2 的 R:W，消融选 3:10 |
| 逐帧叠加（双轨相加） | Talker 每步输入 = 上一帧各码本 embedding 之和 + 一个文本 embedding；文本用完后加 `tts_pad` | Qwen3-Omni（transformers 代码 `trailing_text_hidden`，「The talker consumes one entry of `trailing_text_hidden` per step」）；Mini-Omni「text-delay parallel decoding」（2408.16725） |
| 前缀比例约束的单流交错 | 「for any prefix of the generated sequence, the cumulative speech-to-text token ratio must not exceed the corresponding item-level global ratio」 | Qwen3.5-Omni 的 ARIA（2604.15804 §2.4） |
| 时间对齐的文本流（inner monologue） | 文本按词级时间戳对齐到 12.5 Hz 帧，空位填 PAD / EPAD；文本流作为语义 token 的前缀 | Moshi（2410.00037 §3.4.4），英文对话里 PAD 约占 65% |
| 并行 head | 共享底层 Transformer，上面分文本 head 和音频 head；训练时短的一侧补 blank 对齐长度 | Kimi-Audio（2504.18425 §2.3、§4.1） |
| 双分辨率 | 输入侧把 25 Hz 语音 token 每 5 个拼成一组（5 Hz）喂主干；输出侧 Speech Refined Head 再还原 25 Hz | Fun-Audio-Chat（2512.20156 §2，DRSR，来自 DrVoice） |
| 连续 latent 输出 | 不用离散语音 token，0.5B 音频 head（Qwen2.5）自回归预测 flow-matching head 的条件，12.5 Hz VAE latent | Ming-Flash-Omni（2510.24821 §2） |

### 1.4 多码本语音的自回归方式（Talker 的输出头）

| 方式 | 每帧主干步数 | 代表 |
|---|---|---|
| 展平 | Q 步（K 码本 × 帧） | Moshi 论文的反面例子：Q=8 时每秒 100 步，5 分钟 30,000 步 |
| delay pattern | 1 步，但第 q 层晚 q 帧 | MusicGen；Moshi 消融 [0,1,…,7] 带来 8 帧 = 640 ms 理论延迟 |
| RQ-Transformer（Temporal + Depth） | 主干 1 步 + 小 Depth Transformer K 步 | Moshi（Depth 6 层、dim 1024、每个 k 独立参数）；Baichuan-Omni-1.5 音频 head（3 层 depth transformer + 8 个分类头） |
| MTP 模块 | 主干 1 步出第 0 码本 + 小模型固定步数补残差码本 | Qwen3-Omni（MTP 80M、5 层，15 步）；Qwen3.5-Omni |
| 多 head + 一步偏移 | 主干同时出文本、语义、声学 token，语义与声学错开一步 | LongCat-Flash-Omni（4 码本、16.67 Hz，2511.00279 §2.2、§3.2.2） |

### 1.5 全双工与轮次判断

按「决策放在哪一层」分（这个分法取自 2026 年的综述 *A Survey of Full-Duplex Spoken Dialogue Systems*，arXiv 2606.19453 §4 的 L0–L3）：

| 层级 | 机制 | 代表 |
|---|---|---|
| L0 外部模块 | 声学 VAD（静音阈值）或语义 VAD / 轮次检测小模型，决定何时把输入交给 LLM、何时停播 | Silero VAD（Freeze-Omni 用它找起点）；OpenAI Realtime 的 `server_vad` / `semantic_vad`（`eagerness` 参数）；Easy Turn（2509.23938）；SoulX-Duplug（2603.14877）；FlexDuo（2502.13472）；Kyutai Unmute（基于 DSM，2509.08753）；VITA 1.0 的「两个模型同时跑，一个生成、一个监听」（2408.05211 §3.4） |
| L1 hidden state 上的分类器 | 在 LLM hidden 上加小分类头，按 chunk 预测「继续听 / 打断并回答 / 不打断」 | Freeze-Omni（三态：0 继续收音，1 打断并开始新一轮生成，2 结束但不打断；只在 chunk 最后一帧有标签）；MinMo（Full Duplex Predictor：1 层 Transformer + softmax，用 4,000 小时人–人对话单独训练） |
| L2 token 级同步 | 模型持续消费输入流，每个时间片自己决定输出语音 / 文本还是静默 token | dGSLM（2203.16502，双塔）；Moshi（两路音频流，不显式建模轮次）；SyncLLM（2409.15594，160 ms 块，先估计用户下一块再生成）；OmniFlatten（2410.17799，分块展平单流）；LSLM（2408.02622）；SALMONN-omni（2505.17060，无 codec 注入，`<think>` / `<shift>`）；MiniCPM-o 4.5（2604.27393，Omni-Flow，`[listen]` token）；DuplexOmni（2606.09186，480 ms 时间片）；BayLing-Duplex（2606.14528，只加几个特殊 token） |
| L3 共享表示 | 综述认为目前没有系统 | 2606.19453 §4.6 |

评测：Full-Duplex-Bench（2503.04721，四个维度：pause handling、backchanneling、smooth turn-taking、user interruption；backchannel 定义为时长 < 1 s 且少于两个词）及 v1.5（2507.23159，overlap）、v2（2510.07838，多轮自动考官）、v3（2604.04847，工具调用 + 口语不流畅）；Talking Turns（2503.01174）；FD-Bench（2507.19040）；MTR-DuplexBench（2511.10262）；TurnBench（2608.25218，Sesame）；HumDial（ICASSP 2026 challenge，2604.21406）。

### 1.6 快慢两层：实时交互接上推理与工具

| 机制 | 代表 |
|---|---|
| Thinker 的文本可被外部模块截获（RAG、function call、安全过滤），再交给 Talker | Qwen3-Omni §2.1 给出的解耦理由 |
| 前端 S2S 模型负责实时，后端 LLM 的文本实时注入 | KAME（2510.02327，Sakana）；MoshiRAG（2604.12928，Kyutai，异步检索） |
| 快路径先说一个前缀，慢路径（ASR→LLM）接着说，校验器决定是否交接 | RelayS2S（2603.23346）：合成对话 P90 首块延迟 81 ms（不含 TTS 与网络），级联基线 1,006 ms |
| 交互层 + 可插拔思考层，异步并行 | DuplexOmni（2606.09186，交互层由 Qwen3-Omni 初始化）；Realtime-Venus（2609.13814，两个 9B 模型 + Harness 异步执行工具） |
| 把「何时说」和「说什么」拆开做 RL | DuplexPO（2607.07148，GRPO 式目标 + Factorized Conversational Dynamics Reward） |

### 1.7 服务形态

| 机制 | 代表 |
|---|---|
| 三级流水线拆分部署：Thinker / Talker / Code2Wav 各自一个 stage，各自的显存份额与副本数 | vLLM-Omni（arXiv 2602.02204；GitHub vllm-project/vllm-omni，2025-11 发布） |
| 异步分块（async chunk）：Talker 攒够 `initial_codec_chunk_frames` 就交给 Code2Wav，不等整段 | vLLM 博客 *Experience and Lessons Learned from Serving Multi-Stage Qwen3-Omni in vLLM-Omni*（2026-07-01） |
| Thinker / Talker 异步 chunked prefill：Thinker 处理完一个 chunk 立刻拿去预填 Talker | Qwen3-Omni §2.5 |
| 模块解耦部署 + 投机式 prefill→decode 切换（VAD 静音未结束就开始 decode，用户继续说就回滚） | LongCat-Flash-Omni §6（2511.00279） |
| 训练侧：按模态解耦并行 | LongCat-Flash-Omni 的 modality-decoupled parallelism（§5.1，保持纯文本训练 90% 以上吞吐） |

---

## 2. 值得在文章里推导的东西

### D1. 首包延迟账本（半双工、单请求）

**问题**：用户说完话（真实端点 $t_e$）到第一个音频包播出，中间有哪些串行段？

**骨架**：

$$
T_{\text{first}} = \underbrace{T_{\text{endpoint}}}_{\text{VAD/轮次判断}} + \underbrace{T_{\text{tail}}}_{\text{尾包编码}} + \underbrace{T_{\text{prefill}}^{\text{Thinker}}(\text{tail}) + k\cdot t^{\text{Thinker}}_{\text{dec}}}_{\text{Thinker 出前 }k\text{ 个文本 token}} + \underbrace{T_{\text{prefill}}^{\text{Talker}} + w\cdot t^{\text{Talker}}_{\text{dec}}}_{\text{Talker 出前 }w\text{ 个语音单位}} + \underbrace{T_{\text{voc}}(w)}_{\text{首块波形}} + T_{\text{net}}
$$

关键变量是 $k$（开口前要几个文本 token）和 $w$（第一块波形要几个语音 token），各家的设计其实都在压这两个数和 $T_{\text{voc}}$ 的感受野。chunked prefill 让除尾包以外的输入都在用户说话期间算完，所以 prefill 只剩尾包一项。

**实例（每个都能对回论文表格）**：

| 模型 | 分段 | 合计 | 出处 |
|---|---|---|---|
| Qwen3-Omni，1 并发，音频输入 | 尾包预处理 72 + Thinker TTFT 88 + Talker TTFT 57 + MTP 每 token 14 + Codec 每 code 3 | **234 ms**（逐项相加正好） | 2509.17765 Table 2 |
| Qwen3-Omni，1 并发，视频输入 | 160 + 160 + 210 + 14 + 3 | **547 ms** | 同上 |
| Qwen3-Omni，4 / 6 并发，音频 | 94+468+145+16+5 = 728；100+673+376+18+5 = 1172 | 728 / 1172 ms | 同上（6 并发视频按行相加为 2287，表中写 2284，差 3 ms） |
| MinMo（2×L20，BF16） | 全双工预测器判定 250 + 前 5 个文本 token 150 + 前 15 个语音 token 70 + Token2Wav 首包 130 | **600 ms** | 2501.06282 §4.5「Full Duplex System Latency」Table 21 |
| MinMo 语音解码器理论式 | $\text{Latency}=5d_{llm}+15d_{lm}+15d_{syn}$ | — | 2501.06282 §3.2 式 (1) |
| Freeze-Omni（PyTorch BF16） | LLM 被打断→首个文本 chunk 478 + 文本 chunk→语音解码器 prefill 15 + →首个语音 token chunk 237 + →首个 PCM chunk 11 | 统计延迟均值 745 ms；另有「非统计延迟」1–2 个编码器 chunk（160–320 ms），网络 200–300 ms，实际约 1.2 s | 2411.00774 §3.5 Table 4 |
| LLaMA-Omni 2-7B（R=3, W=10） | LLM 前 3 个 token 231.16 + TTS 前 10 个语音 token 165.83 + FM+Vocoder 首块 185.93 | **582.91 ms** | 2505.02625 附录 B Table 6 |
| GLM-4-Voice | $T_{\text{total}}=T_{\text{tokenize}}(t_{\text{block}})+T_{\text{prefill}}(12.5\cdot T_{\text{user}})+T_{\text{decode}}(13+10)+T_{\text{speech\_decode}}(10)$：首包前要解 13 个文本 + 10 个语音 = 23 步 | 只给公式，没给毫秒 | 2412.02612 §3.3 |
| LongCat-Flash-Omni | VAD 端点检测 600–700 ms 与 prefill 重叠；端点后 100 ms 内收到回答 | — | 2511.00279 §6.2 |
| Moshi（全双工，无端点） | 帧长 80 ms + 声学延迟 τ×80 ms，τ=1 → 160 ms 理论；L4 上实测约 200 ms | — | 2410.00037 摘要、§5.3；kyutai-labs/moshi README |

**推导要点**：
1. Qwen3-Omni 的 234 ms 从「尾包」开始算，不含端点检测和网络。LongCat 给出的 VAD 端点检测是 600–700 ms，比整个模型侧还长。所以半双工系统里最大的一段往往是 $T_{\text{endpoint}}$，这也是投机式 prefill→decode 切换（LongCat）、语义 VAD、全双工模型要解决的事。
2. $k, w$ 的对照：GLM-4-Voice $k=13, w=10$；MinMo $k=5, w=15$；LLaMA-Omni 2 $k=3, w=10$；Qwen3-Omni $k=1, w=1$（Talker 收到第一个文本 embedding 就能出第一帧，MTP 补全 16 码本，Code2Wav 单帧即可解码，见 Table 2 的「MTP Module Time Cost Per Token」「Codec Decoder Time Cost Per Code」两行）。
3. Qwen2.5-Omni 的 $T_{\text{voc}}$ 受 DiT 前看 1 块限制，必须等到下一块的 code 生成才能解当前块；Qwen3-Omni 换成只看左侧上下文的 Code2Wav 后，这一项变成每 code 3 ms（论文 §2.5「Unlike Qwen2.5-Omni that requires waiting for sufficient block-context」）。

### D2. 流式不卡顿的条件：生成 RTF

**问题**：首包之后，每 80 ms 音频要求系统在 80 ms 内产出下一帧。

$$
\text{RTF} = \frac{t^{\text{Thinker}}_{\text{tok}} + t^{\text{Talker}}_{\text{tok}} + t_{\text{MTP}} + t_{\text{codec}}}{80\ \text{ms}} < 1
$$

Qwen3-Omni Table 2 用的就是这个式子（§2.5 原文：「dividing the sum of … by 80ms」），代入可复现：

- 1 并发：1000/75 + 1000/140 + 14 + 3 = 13.33 + 7.14 + 17 = 37.5 ms → 0.47（表 0.47）
- 4 并发：15.87 + 8.00 + 16 + 5 = 44.9 ms → 0.56（表 0.56）
- 6 并发：18.87 + 9.09 + 18 + 5 = 51.0 ms → 0.64（表 0.66，差 0.02，未查到原因）

注意式子隐含「每帧消耗一个 Thinker token」，即 Thinker 吞吐至少 12.5 token/s，与 transformers 实现里 Talker 每步消费一个 `trailing_text_hidden` 一致。

Qwen3.5-Omni Table 2（2604.15804）的 RTF 与「Talker TPOP / 80 ms」吻合（推算）：Flash 1 并发 14.2/80 = 0.178（表 0.178），4 并发 16.9/80 = 0.211（表 0.211），8 并发 20.5/80 = 0.256（表 0.257）；Plus 14.9/80 = 0.186（表 0.187）。由此可推出 Qwen3.5-Omni 的 Talker 仍是每帧 80 ms（12.5 Hz），且 RTF 没计入 Thinker 与 codec（论文未写明，属推算）。论文同时说明 ARIA 下「Overall Latency cannot be obtained by simply summing several row values」。

### D3. 速率与码率账：每秒多少 token，进上下文多少，交错比例怎么定

**码率**：$\text{bitrate} = f_{\text{frame}}\cdot\sum_{q=1}^{Q}\log_2 V_q$
- Mimi：12.5 × 8 × log₂2048 = 12.5 × 8 × 11 = 1100 bps = 1.1 kbps（2410.00037 §3.3 原文 1.1 kbps）
- GLM-4-Voice：175 bps / 12.5 Hz = 14 bit → 码本 16384（推算；论文只给 175 bps 与 12.5 Hz）
- Qwen3-Omni Talker 输出：12.5 × 16 × 11 = 2.2 kbps（推算，按 config `codebook_size`=2048）

**上下文账**（Thinker 输入侧，每秒音频的 token 数）：Qwen2.5-Omni 25（40 ms/帧）→ Qwen3-Omni 12.5（80 ms）→ Qwen3.5-Omni 6.25（160 ms，「downsampled 16 times using 4 Conv2D blocks」）。核对：10 小时音频 × 3600 × 6.25 = 225,000 token，小于 256k 上下文，和论文「10 hours of audio」对得上（推算）；Qwen3-Omni 的 40 分钟 = 2400 × 12.5 = 30,000 token。MiniCPM-o 4.5：Whisper-medium 50 帧/s，MLP 压 5 倍 → 10 token/s（2604.27393 §2）。

**输出侧步数**：Moshi 有 $K=2Q+1=17$ 条流；展平是每秒 12.5 × 17 = 212.5 步，RQ-Transformer 把大模型步数压回每秒 12.5 步，每帧再跑至多 17 步小 Depth Transformer（§3.4.1）。

**固定比例交错要满足「文本始终领先」**（推导骨架，我的整理）：设语音帧率 $f$，每组 $N$ 个文本 token 后接 $M$ 个语音 token。一组语音覆盖 $M/f$ 秒，这段时长里的说话量约为 $r\cdot M/f$ 个文本 token（$r$ 为口语中每秒文本 token 数）。要让文本不被语音追上，需要 $N \ge r\,M/f$，即 $N f/M \ge r$：
- GLM-4-Voice：13 × 12.5 / 26 = 6.25 token/s（论文：「This 1:2 ratio is chosen to ensure that text generation is consistently faster than speech」）
- MinMo（CosyVoice 2 的 25 Hz token）：5 × 25 / 15 = 8.3 token/s
- LLaMA-Omni 2（25 Hz）：3 × 25 / 10 = 7.5 token/s
- Qwen3-Omni（逐帧 1 个文本 embedding）：12.5 token/s
- 参照：英文口语约 3–4 text token/s（Moshi README、2410.00037 §3.4.1）；Fun-Audio-Chat 摘要给「approximately 3Hz」

$r$ 随语言和分词器变化，这正是 ARIA 的动机（「languages with relatively low encoding efficiency」）。ARIA 的约束可写成：对每个前缀，$n_s/n_t \le N_s/N_t$（$N_s, N_t$ 为该条样本的语音、文本 token 总数）。这是逐样本自适应的比例，不是全局常数。具体的调度算法论文没写，「满足约束就出语音、否则出文本」的贪心排法是我的解读，待核实。

### D4. Moshi 的联合分布与 160 ms

- 序列定义（2410.00037 §3.4.4 式 (6)）：$V_{s,1}=W_s$（对齐文本），$V_{s,2}=A_{s,1}$（Moshi 语义 token），$V_{s,1+q}=A_{s-\tau,q}$（延迟 τ 的声学 token，$1<q\le Q$），用户流同理，共 $K=2Q+1=17$ 条。
- RQ-Transformer：Temporal Transformer 每帧一步产出 $z_s$；Depth Transformer 以 $z_s$ 与 $V_{s,1..k-1}$ 预测 $V_{s,k}$。Temporal 步数始终是 $S$，Depth 每帧至多 $K$ 步。
- 延迟：Mimi 帧长 = 步长 = 80 ms，所以理论延迟 = 80 ms × (1 + τ)。τ=1 → 160 ms；delay pattern [0,1,…,7] → 640 ms；[0,2,…,2] → 240 ms（§5.3、Table 5）。预训练用 τ=2，微调用 τ=1。
- 损失权重：文本 token 与全部音频 token 同等重要，语义 token α=100，声学 token α=1（§4.4）。PersonaPlex（2602.06053）沿用这一思路：非语义音频 token 权重 0.02，PAD 文本 token 权重 0.3。
- 把文本流相对音频流的延迟调成正或负，同一套建模就成了流式 ASR 或流式 TTS（§3.4.4 末尾），Kyutai 后来把它推广成 Delayed Streams Modeling（2509.08753）。

### D5. 全双工的时间片预算

**问题**：模型在每个长度为 $t$ 的时间片里，要先吃进这一片的输入、再决定并生成这一片的输出。

- 反应延迟下界：决策只发生在片边界，最坏 $t$ + 计算，平均约 $t/2$ + 计算（我的推导）。Freeze-Omni 实测的「非统计延迟」为 1–2 个编码器 chunk（160–320 ms），与此一致。
- 算力约束：每片的「输入 prefill + 输出 decode」必须在 $t$ 内完成，否则积压。
- 各家的 $t$：Moshi 80 ms（每帧一步）；SyncLLM 160 ms（25 Hz HuBERT → 每块 4 token）；DuplexOmni 480 ms（每片 6 帧 12.5 Hz codec）；MiniCPM-o 4.5 默认 1 s（Table 1 消融了 1.0 / 0.2 / 0.1 s，1.0 s 在 AlpacaEval、IFEval、SDQA、MMLU 上明显更好）；LongCat 每个请求包 1 s 音频 + 2 帧视频。
- MiniCPM-o 4.5 的序列格式：第 $k$ 片 = $[\mathbf v_k, \mathbf a_k, \mathbf o_k]$，不输出时 $\mathbf o_k$ 只有 `[listen]`；消融了 LS（先出二元控制 token）与 LT（`[listen]` 与文本共享输出空间）两种控制方式。

### D6. 轮次判断作为分类问题

- Freeze-Omni：LLM 最后一层、每个 chunk 最后一帧的 hidden 上加分类层，三态交叉熵，与 LLM 的 NTP 损失多任务训练（§2.4）。
- MinMo：输入 LLM hidden，1 层 Transformer + softmax，判断「是否回应」「是否停止当前播报」（§3.1 架构，§3.4 的 Duplex Interaction Alignment 阶段单独训练）。
- VITA 1.0：状态 token `<1>` 有效问句、`<2>` 噪声、`<3>` 文本问句（2408.05211 §3.4）。
- SALMONN-omni：每个时间块先吃环境流（用户语音、噪声、自身回声），再生成；显式 thinking 在输入里混入 `<think>` / `<shift>`（2505.17060 §3.3），并首次用 RL（DPO）优化对话动态。
- 推导点：这些标签只在片边界有效，样本里正类（换轮点）稀少，所以需要专门的数据（MinMo 4,000 小时人–人对话；Moshi 用 Fisher 学真实重叠）。

### D7. 三级流水线的服务账

- vLLM-Omni 博客（2026-07-01）在 Qwen3-Omni-30B-A3B-Instruct、3 张 GPU、并发 64 下逐项叠加优化：Batch 基线 2.2 req/s、TTFP 5,884 ms、RTF 1.15 → +CUDA Graph 8.6 / 2,790 / 0.59 → +async chunk 9.3 / **655** / 0.63 → +async output 11.3 / 631 / 0.47 → +stage 副本 ×2 11.7 / 632 / 0.47。可推的点：RTF 1.15 > 1 时播放会断；首包的大头是 stage 之间「整段交付」的屏障，不是算力。
- 副本配比：负载上来后 Talker 与 Code2Wav 先饱和，所以开 2×Talker + 2×Code2Wav、1×Thinker（同一博客）。

---

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 2.8 s / 5.4 s | GPT-4o 之前 Voice Mode 平均延迟（GPT-3.5 / GPT-4 级联） | Hello GPT-4o（2024-05-13） |
| 232 ms / 320 ms | GPT-4o 音频输入最短 / 平均响应 | GPT-4o System Card 2410.21276 |
| 160 ms / ~200 ms | Moshi 理论 / L4 实测 | 2410.00037 摘要；moshi README |
| 12.5 Hz、8 码本 × 2048、1.1 kbps | Mimi | 2410.00037 §3.3 |
| 65% | Moshi 英文对话文本流中 PAD 占比 | 2410.00037 §3.4.4 |
| 7B / 2.1T token | Helium 参数 / 预训练 token | 2410.00037 §3.2 |
| 226 ms | LLaMA-Omni 最低响应延迟（L40） | 2409.06666 摘要 |
| 582.91 ms | LLaMA-Omni 2-7B，R=3、W=10 | 2505.02625 Table 6 |
| 745 ms（≈1.2 s 含网络） | Freeze-Omni 统计延迟均值 | 2411.00774 Table 4、§3.5 |
| 600 ms（理论）/ 800 ms（实际） | MinMo 全双工延迟；S2T 约 100 ms | 2501.06282 §1 贡献列表 |
| 1.4M 小时 | MinMo 训练语音数据 | 2501.06282 §1 |
| 13:26、175 bps、1T token | GLM-4-Voice 交错比例、码率、预训练量 | 2412.02612 §3 |
| 4 s → 1.5 s | VITA-1.5 端到端交互延迟 | VITA GitHub README |
| 30B-A3B / 3B-A0.3B / 80M / 200M / 650M | Qwen3-Omni Thinker / Talker / MTP / Code2Wav / AuT | 2509.17765 Table 1 |
| 20M 小时 | AuT 训练数据（Qwen3-Omni） | 2509.17765 §2.2 |
| 234 / 547 ms | Qwen3-Omni 1 并发首包（音频 / 视频） | 2509.17765 Table 2 |
| RTF 0.47 / 0.56 / 0.66 | Qwen3-Omni 1 / 4 / 6 并发 | 同上 |
| 48 层、128 专家 top-8 | Qwen3-Omni Thinker | HF config `thinker_config.text_config` |
| 20 层、128 专家 top-6、hidden 1024 | Qwen3-Omni Talker | HF config `talker_config.text_config` |
| 16 码本 × 2048 | Qwen3-Omni 输出 codec | HF config `num_code_groups`、`codebook_size` |
| mrope_section [24, 20, 20] | Qwen3-Omni TM-RoPE 时间 / 高 / 宽的旋转角数 | 2509.17765 §2.3；HF config |
| 235 / 426 ms（Flash），435 / 651 ms（Plus） | Qwen3.5-Omni 1 并发首包（音频 / 视频） | 2604.15804 Table 1、Table 2 |
| 40M 小时、6.25 Hz | Qwen3.5-Omni AuT 训练数据、输出帧率 | 2604.15804 §2.2 |
| 256k、10 小时音频、400 s 720P@1FPS | Qwen3.5-Omni 上下文 | 2604.15804 §1 |
| 113 / 36 | Qwen3.5-Omni 语音识别 / 合成支持的语言与方言数 | 2604.15804 §1、Table 3 |
| ~4T token（文本 0.92、音频 1.99、图像 0.95、视频 0.14、音视频 0.29） | Qwen3.5-Omni 预训练 S2 | 2604.15804 §3 |
| 560B / 27B 激活 | LongCat-Flash-Omni | 2511.00279 §1 |
| 4 码本、16.67 Hz | LongCat-Audio-Codec | 2511.00279 §2.2 |
| 600–700 ms | LongCat 部署中 VAD 端点检测耗时 | 2511.00279 §6.2 |
| 损失权重 a=1.75, b=0.25, c=1.5, d=0.1；文本:音频 token = 2:1；5.1T token | LongCat 语音–文本预训练阶段（Stage-1） | 2511.00279 §3.2.2 |
| 9B、<12 GB 内存 | MiniCPM-o 4.5 全双工端侧运行 | 2604.27393 摘要 |
| 3–4 步 / 秒 vs 约 25 步 / 秒 | 主干只出文本 vs 直接出语音 token 时每秒的解码步数 | 2604.27393 §2 |
| 480 ms、6 帧 | DuplexOmni 时间片 | 2606.09186 §3.1.2 |
| 72.6% ToR、0.506 s | DuplexOmni 在 Full-Duplex-Bench 的轮次接管率与响应延迟 | 2606.09186 §4.4 |
| 92% / 100% | BayLing-Duplex 在 InstructS2S-Eval 的轮次成功率 / 打断成功率 | 2606.14528 摘要 |
| 5 Hz / 25 Hz、约 50% GPU 小时 | Fun-Audio-Chat 主干 / 输出头帧率，训练节省 | 2512.20156 摘要 |
| 100B-A6.1B、12.5 Hz VAE | Ming-Flash-Omni 主干、连续语音 latent | 2510.24821 §1–2 |
| 13M 小时 | Kimi-Audio 预训练音频 | 2504.18425 §3.1 |
| 655 ms | vLLM-Omni 上 Qwen3-Omni 并发 64 的平均 TTFP（async chunk 后） | vLLM 博客 2026-07-01 |
| 81 ms vs 1,006 ms | RelayS2S vs 级联基线 P90 首块延迟（不含 TTS、网络） | 2603.23346 摘要 |
| 约 250 ms / 约 300 ms | Seeduplex 相对半双工：端点延迟、打断响应延迟的降低 | ByteDance Seed 博客（2026-04-09） |

---

## 4. 代表模型做法对照表

| 模型 | 主干 | 音频输入 | 语音输出表示 | 文本–语音如何耦合 | 波形还原 | 轮次 / 双工 | 首包延迟（论文口径） |
|---|---|---|---|---|---|---|---|
| Moshi（2410.00037） | Helium 7B（Temporal）+ Depth 6 层 | Mimi 12.5 Hz × 8（用户流也是 codec token） | Mimi 12.5 Hz × 8，语义层蒸馏自 WavLM | inner monologue：对齐文本流（PAD / EPAD）作语义 token 前缀 | Mimi 解码器（因果，80 ms 帧） | L2，两路音频流，不显式建模轮次 | 160 ms 理论 / ~200 ms L4 |
| GLM-4-Voice（2412.02612） | GLM-4-9B，扩词表 | 12.5 Hz 单码本（Whisper-large-v3 + VQ，块因果） | 同一 tokenizer | 单流交错 13 文本 : 26 语音 | CosyVoice 式 flow matching + HiFi-GAN | 无（外部 VAD） | 公式，首包前 23 步解码 |
| Freeze-Omni（2411.00774） | Qwen2-7B-Instruct（冻结） | 自训流式编码器 350M，12.5 Hz | TiCodec 单码本 40 Hz | LLM hidden → NAR prefix 解码器的 KV；文本 token → NAR 解码器 → AR 解码器 | TiCodec 解码器 | L1：三态分类头 + Silero VAD | 745 ms 统计 / ~1.2 s 实际 |
| MinMo（2501.06282） | Qwen2.5-7B-Instruct（LoRA） | SenseVoice-large 编码器 | CosyVoice 2 的 25 Hz 语音 token | LLM 最终 hidden + 采样文本 → voice token LM，5:15 交错 | CosyVoice 2 flow matching + vocoder，15 token 一块 | L1：Full Duplex Predictor | 600 ms（含 250 ms 判定） |
| Kimi-Audio（2504.18425） | Qwen2.5-7B 初始化，底层共享 + 文本 / 音频两个 head | 12.5 Hz 语义 token + Whisper 连续特征（50→12.5 Hz） | GLM-4-Voice 的 12.5 Hz 语义 token | 并行 head，blank 对齐 | MoonCast 式 flow matching（1 s chunk + look-ahead）+ vocoder | 无 | 未给毫秒 |
| Qwen2.5-Omni（2503.20215） | Qwen2.5-7B Thinker + Talker（24 层、hidden 896，HF config） | Qwen2-Audio 编码器，40 ms/帧，2 s 块注意力 | qwen-tts-tokenizer 单码本 | Talker 收 Thinker 高层表示 + 采样文本 token embedding，双轨 | 滑窗块 DiT（回看 2、前看 1）+ BigVGAN | 无 | 未给总数 |
| Qwen3-Omni（2509.17765） | 30B-A3B Thinker + 3B-A0.3B Talker | AuT 0.6B，12.5 Hz，1–8 s 动态窗口 | 16 码本 RVQ 12.5 Hz | 用户段：多模态位置用 Thinker 第 24 层 hidden，文本位置用 embedding；回答段：每步加 1 个文本 embedding | MTP 补残差码本 + Code2Wav 单帧流式 | 无（外部 VAD）；DuplexOmni 在其上做成全双工 | 234 / 547 ms |
| Qwen3.5-Omni（2604.15804，仅 API） | Hybrid Attention MoE（含 Gated DeltaNet），Plus / Flash | AuT，6.25 Hz，40M 小时 | RVQ 多码本 + MTP（细节未公开） | ARIA 单流交错 + Talker system prompt | 因果 ConvNet | 「semantic interruption through native turn-taking intent recognition」，机制未公开 | 235 / 426（Flash）、435 / 651（Plus） |
| LongCat-Flash-Omni（2511.00279） | LongCat-Flash ScMoE 560B-A27B | 流式 FSMN 编码器，80 ms/帧，后 6 层前看 1 帧 | LongCat-Audio-Codec 4 码本 16.67 Hz | 文本与音频 embedding 相加；4 个音频 head，语义与声学错开 1 步 | codec 解码器直出波形 | L0：VAD + 投机式 prefill→decode | 端点后 100 ms（VAD 600–700 ms 另计） |
| MiniCPM-o 4.5（2604.27393） | Qwen3-8B，共 9B | Whisper-medium，10 token/s | CosyVoice 2 S3 token | 主干 hidden（MLP）与文本 token 相加，送入约 0.3B Llama 语音解码器 | 流式 flow matching | L2：Omni-Flow 时间片 + `[listen]` | 未给单一数字 |
| Step-Audio 2（2507.16632） | LLM 解码器（参数少于 Step-Audio 130B，具体未写） | 25 Hz 编码器（冻结）+ 2× 下采样到 12.5 Hz | CosyVoice 2 tokenizer | 固定比例交错，末尾补齐 | Flow matching（加 CNN 层）+ HiFi-GAN | 无 | 未给 |

---

## 5. 常见误解与澄清

1. **「234 ms 首包延迟 = 用户说完到听到回答」**。Qwen3-Omni 的账从尾包预处理算起，不含端点检测和网络（2509.17765 Table 2 的各行）。半双工部署里 VAD 的静音阈值本身就要几百毫秒，LongCat 给出 600–700 ms（2511.00279 §6.2）。不同论文的「延迟」口径（是否含端点、GPU 型号、并发数、冷启动）不一样，不能横向比。
2. **「端到端 omni 就是不经过文本」**。主流做法都先出文本或同时出文本：Qwen 的 Thinker、MinMo、GLM-4-Voice 的 Streaming Thoughts、Moshi 的 inner monologue。Moshi 的消融显示文本流在纯语音到语音的设定下也能提升质量（§5.3）。完全无文本的是 dGSLM 等少数工作。
3. **「Thinker–Talker 要等 Thinker 写完整段文本」**。不用。Qwen3-Omni 的 Talker 每生成一帧就消费一个文本 embedding（transformers 实现），首包只需要 1 个文本 token。
4. **「Talker 接的是 Thinker 最后一层 hidden」**。Qwen2.5-Omni 接「高层表示 + 采样文本 token 的 embedding」。Qwen3-Omni 的文本只走 token embedding（论文理由：文本的离散 token 与 embedding「information-equivalent」），多模态位置走第 24 层（中间层）hidden。这个层号只在 config 里看得到。
5. **「全双工 = 能被打断」**。半双工系统配 VAD 也能停播（L0）。全双工指模型在生成的同时持续消费输入，并由自己决定开口、停下、附和；L1 与 L2 的区别在于这个决定是旁路分类头做的，还是序列里的 token 做的（2606.19453 §4）。
6. **「16 个码本就要跑 16 次大模型」**。主干每帧只跑一步，残差码本由 80M 的 MTP（Qwen3-Omni）或 6 层 Depth Transformer（Moshi）补齐。也要和投机解码里的 MTP 区分：这里的 MTP 不做 draft，也不验证。
7. **「Qwen3-Omni 的 Code2Wav 是纯卷积」**。论文写「lightweight causal ConvNet」，config 里还有 8 层滑窗（72 帧）因果 Transformer 放在 ConvNeXt 上采样之前（`code2wav_config.num_hidden_layers`=8、`sliding_window`=72）。它仍然只看左侧上下文，所以能单帧流式。
8. **「帧率越低越好」**。低帧率减少主干步数，代价是每帧要更多码本（Qwen3-Omni 16 个）或更强的解码器。MiniCPM-o 4.5 的消融显示时间片太短（0.1–0.2 s）质量明显下降（Table 1）。
9. **「RTF < 1 就一定流畅」**。RTF 随并发上升（Qwen3-Omni 0.47 → 0.66；vLLM-Omni 基线在并发 64 时是 1.15），而且首包大小和 stage 间交付方式决定第一段能不能连上（vLLM-Omni 的 async chunk）。
10. **「全双工模型一定比级联聪明 / 笨」**。2026 年的工作把它当成「交互动态」与「智能」两个可以分开优化的东西：DuplexPO 认为这两者的此消彼长并非必然（2607.07148），KAME / RelayS2S / DuplexOmni 把推理交给异步的慢层。

---

## 6. 候选文章

### P1-a　首包延迟由六段串行时间组成：用 Qwen3-Omni、MinMo、Freeze-Omni 的表逐项对账
- 类型：generic（以多模型的表作例子）
- 要点：级联 2.8/5.4 s 的来源；D1 的分段式；$k,w$ 两个变量；chunked prefill 让 prefill 只剩尾包；Qwen3-Omni 234 = 72+88+57+14+3 逐项复现；MinMo 600、Freeze-Omni 745、LLaMA-Omni 2 583 的分段；端点检测是最大的一段（LongCat 600–700 ms）及投机式 prefill→decode 切换；D2 的 RTF 式子与 Qwen3-Omni Table 2 复现；Qwen3.5-Omni RTF ≈ Talker TPOP/80 ms 的推算。
- 推的公式：D1 总式、MinMo 式 (1)、GLM-4-Voice 的四段式、D2 的 RTF 式。
- 前置知识：TTFT / TPOT、chunked prefill（链到「大模型笔记」的 serving cache 与 PD 分离调研笔记）。
- 资料充足度：高。四篇论文都有分段表；Qwen3-Omni 的表可逐行复现。
- 优先级：1

### P1-b　Thinker–Talker：文本与语音分给两个解码器，中间传的是 hidden state 还是 token
- 类型：lineage（Qwen2.5 → 3 → 3.5）+ generic（对比 MinMo、Freeze-Omni、LLaMA-Omni 2、MiniCPM-o 4.5 的「LLM + 小语音 LM」）
- 要点：为什么要分（文本能力不被语音训练拖垮，2503.20215 §1 的「interference」）；Qwen2.5-Omni 的双轨输入及其理由（高层表示带语气，但语义相近、发音不同的词 hidden 也相近，所以还要采样 token）；Qwen3-Omni 的「文本只走 embedding、多模态走第 24 层 hidden」与解耦后可插 RAG / 安全过滤；Talker 每步输入 = 16 码本 embedding 之和 + 1 个文本 embedding（代码）；Qwen3.5-Omni 的 ARIA 与 Talker system prompt；对照 MinMo（最终层 hidden + 文本）、Freeze-Omni（hidden 进 prefix KV）、MiniCPM-o 4.5（hidden 与文本 embedding 相加）。
- 推的公式：Talker 输入构造式（从代码抄出）；Thinker 与 Talker 的异步 chunked prefill 时序。
- 前置知识：MoE（链 llm-arch/refs/moe-generic）、M-RoPE 基础（链位置编码篇）。
- 通用 vs 特有：Thinker–Talker 是通用模式，Qwen 的层号、码本数属模型特有，要标「config / 代码可见」。
- 资料充足度：高（论文 + HF config + transformers 源码）；Qwen3.5-Omni 没有权重，只能写论文所述。
- 优先级：1

### P1-c　文本和语音怎么排在一条时间线上：固定比例、逐帧叠加与 ARIA 的速率账
- 类型：generic
- 要点：文本约 3–4 token/s，语音 12.5–50 帧/s；D3 的「文本领先」条件 $Nf/M \ge r$，代入 GLM-4-Voice 13:26、MinMo 5:15、LLaMA-Omni 2 3:10、Qwen3-Omni 逐帧；LLaMA-Omni 2 的 R/W 消融（R=3、W=10 时 ASR-WER 最低，UTMOS 主要由 W 决定）；Moshi 的时间对齐文本流与 65% PAD；Kimi-Audio 的并行 head + blank；Fun-Audio-Chat 的 5 Hz 分组；ARIA 的前缀约束。
- 推的公式：码率式、上下文账、文本领先条件、ARIA 前缀不等式。
- 前置知识：语音 tokenizer 的帧率与码本（链到 speech tokenizer 子领域的文章）。
- 资料充足度：高；ARIA 的具体调度算法未公开，需标注。
- 优先级：1

### P1-d　Moshi 拆解：两路音频流、inner monologue 和 160 ms 理论延迟的来历
- 类型：model-case
- 要点：Helium + Mimi + RQ-Transformer；式 (6) 的 17 条流；为什么展平不可行（每秒 100 步）；acoustic delay τ 与 640/240/160 ms 三档；inner monologue 的 PAD/EPAD 对齐算法；调文本延迟得到流式 ASR/TTS（→ DSM）；四阶段训练（无监督预训练、对话者分离模拟多流、Fisher、合成指令）；损失权重 α；后续：PersonaPlex、MoshiRAG、Unmute、Hibiki。
- 推的公式：RQ-Transformer 的条件分解；延迟 = 80(1+τ) ms；Mimi 码率。
- 前置知识：RVQ（链 tokenizer 篇）。
- 资料充足度：高（论文 + 开源代码 + README）。
- 优先级：1

### P1-e　全双工的轮次判断可以放在四个位置：外部 VAD、hidden 分类头、token 序列、共享表示
- 类型：generic
- 要点：半双工 + VAD 的局限（静音阈值、误打断）；L0–L3 分层（2606.19453）；L1：Freeze-Omni 三态头、MinMo 预测器；L2：Moshi 双流、SyncLLM 的「先估用户下一块」、SALMONN-omni 的 `<think>/<shift>`、MiniCPM-o 4.5 的 Omni-Flow 与 `[listen]`、DuplexOmni 480 ms 时间片、BayLing-Duplex 只加特殊 token；D5 的时间片预算与 MiniCPM-o 4.5 的片长消融；数据从哪来（Fisher、4,000 小时人–人对话、合成 Writer–Director）；评测（Full-Duplex-Bench 四维度、TOR）；2026 新问题：state inertia（2606.11386）、说出的 vs 播出的不一致（Self-Listening，2609.05592）、DuplexPO 的 RL。
- 推的公式：时间片序列格式；反应延迟下界；分类头的多任务损失。
- 前置知识：P1-a 的延迟账。
- 资料充足度：高（论文多），但闭源产品（GPT-realtime、Gemini Live、Seeduplex）只有行为描述。
- 优先级：1

### P2-a　多码本语音的四种自回归方式：展平、delay pattern、Depth Transformer、MTP
- 类型：generic
- 要点：每帧主干步数、理论延迟、参数量的对比表；Moshi 的 delay 消融；Qwen3-Omni MTP 固定 15 步、固定 KV 空间便于 batch；Baichuan 3 层 depth + 8 head；LongCat 4 head + 一步偏移；与投机解码 MTP 的命名区分。
- 资料充足度：高。
- 范围提醒：若 speech tokenizer / 语音生成子领域已经覆盖，这篇并过去，omni 专栏只链接。
- 优先级：2

### P2-b　实操：在 transformers 里单步跟踪 Qwen3-Omni 的 Talker
- 类型：hands-on
- 要点：`_get_talker_user_parts` / `_get_talker_assistant_parts` 的输入构造；`trailing_text_hidden` 每步一个；code predictor `max_new_tokens = num_code_groups - 1`；Code2Wav `chunked_decode(chunk_size=300, left_context_size=25)`；用 vLLM-Omni 跑出 TTFP 并与 Table 2 对比。
- 资料充足度：高（代码公开）；需要 GPU 实测。
- 优先级：2

### P2-c　omni 服务是三级流水线：stage 拆分、异步分块与 RTF 预算
- 类型：generic（以 vLLM-Omni + Qwen3-Omni 为例）
- 要点：Thinker / Talker / Code2Wav 的计算特征不同；vLLM-Omni 的五步优化与 TTFP 5,884 → 655 ms；副本配比；LongCat 的模块解耦部署与投机 prefill→decode；与 DeepSeek-V4.1 第 8 篇的 EPD、「大模型笔记」PD 分离的关系。
- 资料充足度：中高（博客数字详细；vLLM-Omni 论文 2602.02204 本次未精读）。
- 优先级：2

### P2-d　快慢两层：实时语音模型怎么接上推理与工具
- 类型：generic
- 要点：前端快、后端深的张力；KAME 的实时注入、MoshiRAG 的异步检索、RelayS2S 的投机前缀 + 校验、DuplexOmni / Realtime-Venus 的交互层 + 思考层；Qwen3-Omni「解耦文本后可插外部模块」；闭源侧 GPT-Realtime-2（GPT-5 级推理）、Gemini Live 的 extended-thinking 变体。
- 资料充足度：中（多为 2026 新论文，数字少）。
- 优先级：2

### P3-a　从级联到全双工：语音对话系统的五种形态（总览）
- 类型：lineage / 总览，按 post-style 的 overview 规范写（每类给机制、代表、延迟数字）
- 要点：级联 → 对齐式（LLaMA-Omni、Freeze-Omni、MinMo）→ 原生交错（GLM-4-Voice、Kimi-Audio、Step-Audio 2）→ Thinker–Talker omni → 全双工 + 异步思考。
- 资料充足度：高。适合当专栏 omni 部分的入口，但应在 P1 各篇写完后再写。
- 优先级：3

### P3-b　音视频流怎么同步进一条序列：TMRoPE、2 秒块交错和文本时间戳
- 类型：generic
- 要点：Qwen2.5-Omni 每 40 ms 一个时间 ID + 2 s 块内先视觉后音频；Qwen3-Omni 改 80 ms、去掉固定 2 s 块；Qwen3.5-Omni 改为文本时间戳（理由：长视频的时间 ID 太稀疏）；LongCat 的文本时间戳 + 稀疏 / 稠密采样。
- 范围提醒：与位置编码子领域重叠大，建议并入那边的 M-RoPE 文章，这里只写流式需求。
- 优先级：3

---

## 7. 最该画的图

1. **首包延迟瀑布图**（横轴时间，每行一个模型）：Qwen3-Omni 音频、视频，MinMo，Freeze-Omni，LLaMA-Omni 2；最前面单独画一段「端点检测 600–700 ms（LongCat）」。回答：毫秒花在哪，哪段最该先压。
2. **Thinker → Talker 数据流图**（Qwen3-Omni）：Thinker 48 层，第 0 层 embedding 与第 24 层 hidden 分别经 ResizeMLP；Talker 每步输入 = Σ16 码本 embedding + 1 个文本 embedding；MTP 15 步；Code2Wav 单帧。回答：两个解码器之间到底传了什么。
3. **交错排法对照图**：同一句话在 GLM-4-Voice（13:26）、MinMo（5:15）、Qwen3-Omni（逐帧）、Moshi（时间对齐 + PAD）、Kimi-Audio（并行 head + blank）下的 token 排布。回答：文本与语音如何共享一条时间线。
4. **Moshi 的 17 条流网格**：纵轴流（文本、Moshi 语义、7 条延迟声学、用户 8 条），横轴帧，τ=1 的错位；标出 Temporal / Depth 方向。回答：160 ms 和「两路流」长什么样。
5. **全双工决策层级图**（L0–L3），每层挂代表模型。回答：「全双工」这个词在不同论文里指什么。
6. **时间片序列图**：第 $k$ 片 $[\mathbf v_k,\mathbf a_k,\mathbf o_k\ \text{或}\ \texttt{[listen]}]$，对比 Moshi 80 ms、SyncLLM 160 ms、DuplexOmni 480 ms、MiniCPM-o 4.5 1 s。回答：片长决定了什么。
7. **每 80 ms 帧的 RTF 预算条**：Thinker 1 token + Talker 1 token + MTP + codec，1 / 4 / 6 并发三根。回答：为什么并发上去会卡。
8. **三级流水线 Gantt 图**：整段交付 vs async chunk，标 TTFP 5,884 → 655 ms。回答：首包为什么被 stage 屏障卡住。
9. **速率梯子**：text 3–4 Hz、5 Hz（分组）、6.25、12.5、16.67、25、40、50 Hz 上标出各模型的输入与输出。回答：为什么大家都往 12.5 Hz 靠。

---

## 8. 2025H2–2026 新进展（按日期）

| 日期 | 事件 | 出处 |
|---|---|---|
| 2025-09-22 | Qwen3-Omni 技术报告：MoE Thinker / Talker、AuT、16 码本 + MTP、Code2Wav，首包 234 ms | arXiv 2509.17765 |
| 2025-09-23 | `gemini-2.5-flash-native-audio-preview-09-2025` 上线 Live API | ai.google.dev Gemini API changelog |
| 2025-09 | Kyutai Delayed Streams Modeling（Unmute 的 STT / TTS 底座） | arXiv 2509.08753 |
| 2025-09 | 全双工综述 *From Turn-Taking to Synchronous Dialogue* | arXiv 2509.14515 |
| 2025-10-15 | InteractiveOmni（4B–8B，音视频多轮、长期记忆） | arXiv 2510.13747 |
| 2025-10 | Ming-Flash-Omni（100B-A6.1B，连续 latent 语音生成）；2.0 版 2026-02-11 开源（HF 仓库 inclusionAI/Ming-flash-omni-2.0，日期来自搜索摘要，未逐字核实） | arXiv 2510.24821（v3 2026-03-26） |
| 2025-10 | Full-Duplex-Bench v2 | arXiv 2510.07838 |
| 2025-11 | LongCat-Flash-Omni（560B-A27B） | arXiv 2511.00279 |
| 2025-11 | vLLM-Omni 开源 | GitHub vllm-project/vllm-omni README |
| 2025-11-19 | Step-Audio-R1（音频推理，MGRD） | arXiv 2511.15848 |
| 2025-12-12 | `gemini-2.5-flash-native-audio-preview-12-2025` | Gemini API changelog |
| 2025-12 | Fun-Audio-Chat（DRSR，含全双工变体）；MiMo-Audio（1 亿小时预训练）；X-Talk（模块化系统） | arXiv 2512.20156、2512.23808、2512.18706 |
| 2026-01-05 | HyperCLOVA X 8B Omni（any-to-any，开源权重） | arXiv 2601.01792 |
| 2026-01/02 | PersonaPlex（NVIDIA，基于 Moshi，角色 + 声音克隆 system prompt） | arXiv 2602.06053 |
| 2026-02-02 | vLLM-Omni 论文 | arXiv 2602.02204 |
| 2026-02 | Covo-Audio（Tencent 7B，含全双工 Covo-Audio-Chat-FD） | arXiv 2602.09823 |
| 2026-03-16 | SoulX-Duplug（即插即用流式状态预测） | arXiv 2603.14877 |
| 2026-03-24 | RelayS2S（快慢双路投机生成） | arXiv 2603.23346 |
| 2026-03-26 | `gemini-3.1-flash-live-preview`（audio-to-audio） | Gemini API changelog |
| 2026-04-06 | Full-Duplex-Bench v3（工具调用 + 口语不流畅） | arXiv 2604.04847 |
| 2026-04-09 | Seeduplex（字节，原生全双工，上线豆包 App） | seed.bytedance.com 博客 |
| 2026-04 | MoshiRAG（异步检索） | arXiv 2604.12928 |
| 2026-04-21 | Qwen3.5-Omni：Hybrid Attention MoE、ARIA、6.25 Hz AuT、256k，仅 API | arXiv 2604.15804 |
| 2026-04-23 | ICASSP 2026 HumDial 全双工挑战赛总结 | arXiv 2604.21406 |
| 2026-04-30 | MiniCPM-o 4.5（9B，Omni-Flow 全双工 omni，端侧 < 12 GB） | arXiv 2604.27393 |
| 2026-05-05 | MiniMind-O（0.1B 级开源 Thinker–Talker，可当教学样例） | arXiv 2605.03937 |
| 2026-05-07 | OpenAI GPT-Realtime-2 / Realtime-Translate / Realtime-Whisper | OpenAI 开发者社区公告 |
| 2026-05-20 | DuplexSLA（语音、语言、动作同步） | arXiv 2605.20755 |
| 2026-06-08 | DuplexOmni（交互层 + 思考层，480 ms 时间片，Qwen3-Omni 初始化） | arXiv 2606.09186 |
| 2026-06-09 | State inertia 分析与 activation steering | arXiv 2606.11386 |
| 2026-06-12 | BayLing-Duplex（GLM-4-Voice 起步，400K 全双工样本 + DPO） | arXiv 2606.14528 |
| 2026-06-17 | 全双工综述（L0–L3 分层、决策状态机） | arXiv 2606.19453 |
| 2026-07-01 | vLLM 博客：Qwen3-Omni 在 vLLM-Omni 上的多 stage 优化 | vllm.ai/blog/2026-07-01-qwen3-omni-optimization |
| 2026-07 | gpt-realtime-2.1 / 2.1-mini（来自第三方新闻，未核实官方原文） | datanorth.ai（二手） |
| 2026-07-08 | DuplexPO（「何时说」与「说什么」解耦的 RL） | arXiv 2607.07148 |
| 2026-08 | SeedRealtime（音视频全双工；来自搜索摘要，未核实） | 二手 |
| 2026-08-25 | TurnBench（Sesame） | arXiv 2608.25218 |
| 2026-09-04 | Self-Listening（把实际播出的语音回灌为输入） | arXiv 2609.05592 |
| 2026-09-14 | 全双工模型的流式用户转写 | arXiv 2609.15759 |
| 2026-09-15 | `gemini-3.8-live` 与 `-extended-thinking` GA | Gemini API changelog |
| 2026-09 | Realtime-Venus（inclusionAI，两个 9B 模型 + 异步 Harness） | arXiv 2609.13814 |
| 2026-09 | vLLM-Omni 0.30：围绕 engine 持有 session 的统一全双工服务框架（MiniCPM-o 4.5） | vllm-omni README |

**趋势归纳（我的解读）**：
1. 帧率继续下探、码本加多：输入侧 25 → 12.5 → 6.25 Hz（Qwen 系列），输出侧单码本 → 16 码本 + MTP；也有走连续 latent 的（Ming-Flash-Omni）。
2. 波形还原从「flow matching + vocoder、按块」改成「因果 codec 解码器、单帧」（Qwen3-Omni、LongCat）。
3. 全双工从 L1 分类头走向 L2 token 级（MiniCPM-o 4.5、DuplexOmni、BayLing-Duplex），并开始用 RL 优化对话动态。
4. 「实时交互」与「深度推理 / 工具」拆成快慢两层异步协作，成为 2026 年 omni 系统的主流结构。
5. 服务侧出现专门的多 stage 框架（vLLM-Omni），全双工 session 进入推理引擎。

---

## 9. 待确认 / 没查到的点

1. Qwen3.5-Omni 的 Talker codec 帧率、码本数、Thinker / Talker 参数量都未公开；「仍是 12.5 Hz」只是由 RTF 反推的结论。权重未开源（论文写 API 可用）。
2. ARIA 的具体调度算法（训练时如何按约束构造交错序列、推理时如何选择下一个 token 的模态）论文只给了约束本身。
3. Qwen2.5-Omni 的 qwen-tts-tokenizer 帧率论文没写；config 里 DiT `repeats`=2、BigVGAN 上采样 240（mel 约 100 Hz），据此推得约 50 Hz，未核实。transformers 的 DiT `block_size` 文档字符串写默认 64，代码默认 24，不一致。
4. Qwen3-Omni Table 2 中 6 并发 RTF（0.66 vs 按式 0.64）与视频总延迟（2284 vs 2287）有小差异，原因未查。
5. GPT-4o 232 / 320 ms 的测量口径；OpenAI Realtime `server_vad` 的 `silence_duration_ms` 默认值（印象中是 500 ms，未核实）。
6. gpt-realtime（2025-08）、gpt-realtime-2.1（2026-07）、SeedRealtime（2026-08）、MiMo-V2-Omni（2026-03-18）的日期与细节只来自搜索摘要或第三方，未见官方原文。
7. vLLM-Omni 论文（2602.02204）本次未精读，只用了博客与 README。
8. LongCat-Audio-Codec 的独立技术报告（论文引用 Zhao et al., 2025a）arXiv 号未核实。
9. Step-Audio 2 的交错比例、Kimi-Audio 推理时文本 head 与音频 head 的相对延迟，论文未给具体数。
10. Seeduplex、Gemini Live、GPT-Realtime 的架构完全不公开，文章里只能写行为与官方数字。
11. MiniCPM-o 2.6 的 TDM 时间片长度在 HF model card 里没找到。
12. VITA-1.5「4 s → 1.5 s」来自 GitHub README，论文正文没找到对应数字。

---

## 附：范围判断（给专栏规划用）

- **speech tokenizer / codec 设计**（Mimi 的语义蒸馏、CosyVoice 的 S3、RVQ / FSQ、码率–重建质量）归语音 tokenizer 子领域；本块只用帧率、码本数、码率三个数。
- **音频编码器**（Whisper、AuT、SenseVoice 的训练）归音频理解子领域；本块只关心「能否按块流式」与输出帧率。
- **TMRoPE / M-RoPE** 归位置编码子领域（站内已有 RoPE 调研笔记）；本块只讲流式输入为什么需要绝对时间。
- **flow matching / DiT vocoder 的细节**归语音生成子领域；本块只讲感受野如何影响首包。
- **图像生成**（Ming-Omni 的 Ming-Lite-Uni、MiniMax H3 的音视频生成）不进本块。
- **闭源产品**只写有日期、有官方出处的事实，不推测架构。
