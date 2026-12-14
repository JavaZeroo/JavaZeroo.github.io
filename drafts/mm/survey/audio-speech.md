# 音频理解与语音离散化（audio-speech）

> 调研日期 2026-10-02。所有论文 PDF 已用 curl 拉到 scratchpad 并抽文本逐条 grep 核对；HF config 直接读 `config.json`。
> 标注约定：「论文」= 原文可见；「config」/「代码」= 只在 HF config 或代码里能看到；「我的推算」= 我用论文给的数字算出来的；「仅读摘要」= 只看了 arXiv 摘要；「未核实」= 没找到一手出处。

## 0. 这一块回答 LLM 开发者的什么问题

熟悉 LLM 的读者对音频的困惑集中在三件事上：

1. **声音怎么进 LLM**：一段 30 秒的 16 kHz 波形是 48 万个采样点，进到 LLM 时变成多少个 position？中间经过 log-mel、卷积下采样、pooling、adapter 各砍了多少倍？一个 32K 上下文能装多长的音频？
2. **LLM 怎么说话**：输出侧必须是离散 token（或连续 latent），这些 token 从哪来？「语义 token」和「声学 token」有什么区别？为什么 codec 要多个码本（RVQ），多码本又怎么塞进一个只会 next-token prediction 的模型（delay pattern、depth transformer、MTP 模块、patch decoder）？
3. **token 怎么变回声音、多快**：flow matching + vocoder 与因果 ConvNet codec decoder 的两条路线；首包延迟由哪几段加起来。

本子领域只讲**通用机制**（前端、编码器、量化、多码本生成、detokenizer）。各家模型的做法以对照表的形式出现，作为「同一机制的不同参数」。全双工对话、Thinker-Talker 系统编排、TMRoPE 这类跨模态位置编码，应归到 omni 子领域（见 §6 的范围判断）。

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 音频前端（waveform → 特征帧）

| 机制 | 要点 | 代表工作 / 出处 |
|---|---|---|
| log-mel 频谱 | 16 kHz 重采样，25 ms 窗、10 ms hop → 每秒 100 帧；80 或 128 个 mel bin | Whisper：*Robust Speech Recognition via Large-Scale Weak Supervision*，arXiv [2212.04356](https://arxiv.org/abs/2212.04356)，2022（论文 §2.2：80-channel，25 ms window，stride 10 ms）。large-v3 改成 128 bin（HF `openai/whisper-large-v3` config：`num_mel_bins=128`；large-v2 为 80） |
| 卷积 stem 下采样 | Whisper：两层 Conv1d（filter width 3，GELU），第二层 stride 2 → 50 Hz；30 s → 1500 个 position | Whisper 论文 §2.2；config `max_source_positions=1500` |
| 二维卷积下采样 | AuT：filter bank 经 Conv2D 块下采样 8 倍 → 12.5 Hz；Qwen3.5-Omni 的 AuT 用 4 个 Conv2D 下采样 16 倍 → 6.25 Hz | Qwen3-Omni [2509.17765](https://arxiv.org/abs/2509.17765) §2.2；Qwen3.5-Omni [2604.15804](https://arxiv.org/abs/2604.15804) §2.2。代码：`modeling_qwen3_omni_moe.py` 中 `conv2d1/2/3` 均为 `Conv2d(·,·,3,2,padding=1)` |
| 帧拼接（frame splicing） | LongCat-Flash-Omni 的音频编码器用 Pre-FFN 把 Fbank 序列按 8 倍拼帧 → 每帧 80 ms | LongCat-Flash-Omni [2511.00279](https://arxiv.org/abs/2511.00279) |
| 直接吃波形 | codec 侧（SoundStream/EnCodec/DAC/Mimi/CAT）直接吃 24 kHz 或 44.1 kHz 波形，用 strided conv 或 patchify 下采样 | 见 §1.4 |

### 1.2 音频编码器（特征帧 → 连续表示）

| 来源 | 核心机制 | 代表工作 |
|---|---|---|
| 有监督 ASR（弱监督） | encoder-decoder Transformer，预测转写；encoder 拿出来当音频编码器 | Whisper（680k 小时，论文摘要）；Qwen-Audio [2311.07919](https://arxiv.org/abs/2311.07919) 用 Whisper-large-v2 初始化；Qwen2-Audio [2407.10759](https://arxiv.org/abs/2407.10759) 用 Whisper-large-v3 初始化 |
| 有监督 ASR，从零训练、大数据 | AuT：attention-encoder-decoder（AED），20M 小时有监督音频（80% 中英伪标注 ASR、10% 其他语种 ASR、10% 音频理解），flash attention 动态窗口 1–8 s，约 0.6B | Qwen3-Omni §2.2（表 1 写 650M）；Qwen3-ASR [2601.21337](https://arxiv.org/abs/2601.21337)（AuT 300M/180M，约 40M 小时伪标注）；Qwen3.5-Omni（40M 小时，6.25 Hz） |
| 自监督（masked prediction） | HuBERT：k-means 伪标签 + 掩码预测，迭代聚类（MFCC 100 类 → 第 6 层 500 类）；wav2vec 2.0 对比学习；WavLM 加去噪 | HuBERT [2106.07447](https://arxiv.org/abs/2106.07447)；wav2vec 2.0 [2006.11477](https://arxiv.org/abs/2006.11477)；WavLM [2110.13900](https://arxiv.org/abs/2110.13900)；w2v-BERT [2108.06209](https://arxiv.org/abs/2108.06209) |
| 通用声音（非语音） | BEATs：用声学 tokenizer 的离散标签做掩码预测；CLAP：音频-文本对比 | BEATs [2212.09058](https://arxiv.org/abs/2212.09058)；LAION-CLAP [2211.06687](https://arxiv.org/abs/2211.06687) |
| 双编码器 | SALMONN：Whisper（语音）+ BEATs（非语音）拼接，window-level Q-Former 接 Vicuna-13B | SALMONN [2310.13289](https://arxiv.org/abs/2310.13289) |
| 统一编码器 | AF-Whisper：在 Whisper 上用音频-caption 对继续训，覆盖语音/声音/音乐，128 mel，30 s 非重叠窗口 | Audio Flamingo 3 [2507.08128](https://arxiv.org/abs/2507.08128)；Audio Flamingo Next [2604.10905](https://arxiv.org/abs/2604.10905)（沿用 AF-Whisper，30 分钟音频，RoTE） |

### 1.3 Adapter（编码器 → LLM embedding 空间）

| 形式 | 例子 |
|---|---|
| 平均池化 stride 2 | Qwen-Audio / Qwen2-Audio：每帧约 40 ms（25 Hz）（论文）；AF3：AF-Whisper 50 Hz → pooling stride 2（论文 §3.1） |
| MLP 下采样 | Voxtral [2507.13264](https://arxiv.org/abs/2507.13264)：MLP adapter 4× → 12.5 Hz，扫过 1×/2×/4×/8× 的消融（§5.2）；Step-Audio 2 [2507.16632](https://arxiv.org/abs/2507.16632)：adaptor 2×，25 Hz → 12.5 Hz |
| window-level Q-Former | SALMONN：每 L=17 帧（≈0.33 s）出 N=1 个 query，30 s 音频 → 88 个 token（论文 §4） |
| 连续 + 离散相加 | Kimi-Audio [2504.18425](https://arxiv.org/abs/2504.18425)：12.5 Hz 离散语义 token 的 embedding + Whisper 特征（50 Hz 经 adaptor 降到 12.5 Hz）逐帧相加 |
| DeepStack 跨层注入 + 时间标记 | MOSS-Audio [2606.01802](https://arxiv.org/abs/2606.01802)：12.5 Hz 编码器，多层特征注入 decoder，音频流中插 timestamp marker（仅读摘要） |

### 1.4 语音离散化：语义 token vs 声学 token

| 类别 | 核心机制 | 代表工作 |
|---|---|---|
| 自监督语义 token | SSL 中间层特征做 k-means，单码本 | GSLM [2102.01192](https://arxiv.org/abs/2102.01192)（HuBERT units）；AudioLM [2209.03143](https://arxiv.org/abs/2209.03143)（w2v-BERT 25 Hz、K=1024 → 250 bps） |
| 有监督语义 token | 在 ASR 编码器中间插 VQ/FSQ，用 ASR 损失训练 → token 与文本对齐 | CosyVoice [2407.05407](https://arxiv.org/abs/2407.05407)（Conformer ASR 前 6 层后插 VQ，单码本 4096）；CosyVoice 2 [2412.10117](https://arxiv.org/abs/2412.10117)（SenseVoice-Large 中插 FSQ，25 Hz，6561）；CosyVoice 3 [2505.17589](https://arxiv.org/abs/2505.17589)（MinMo 编码器 + FSQ，多任务：ASR/LID/SER/AED/SA，25 Hz）；GLM-4-Voice [2412.02612](https://arxiv.org/abs/2412.02612)（Whisper-large-v3 + pooling + VQ，12.5 Hz，175 bps） |
| 声学 codec（RVQ-GAN） | 卷积 encoder + RVQ + decoder + 判别器，重建波形 | SoundStream [2107.03312](https://arxiv.org/abs/2107.03312)；EnCodec [2210.13438](https://arxiv.org/abs/2210.13438)；DAC [2306.06546](https://arxiv.org/abs/2306.06546)（factorized code + L2-normalized code 解决码本塌缩） |
| 多尺度 RVQ | 不同层码本在不同时间分辨率上量化 | SNAC [2410.14411](https://arxiv.org/abs/2410.14411)（speech 版 12/23/47 Hz，984 bps） |
| 语义蒸馏进第一层 | 第一层 RVQ 输出对齐 SSL 特征（cosine），其余层补声学 | SpeechTokenizer [2308.16692](https://arxiv.org/abs/2308.16692)（HuBERT 第 9 层或平均层）；Mimi（Moshi [2410.00037](https://arxiv.org/abs/2410.00037)，WavLM，split RVQ）；Qwen-TTS-Tokenizer-12Hz（Qwen3-TTS [2601.15621](https://arxiv.org/abs/2601.15621)，WavLM 教师，1 语义 + 15 层 RVQ） |
| 语义特征拼接 + 语义重建损失 | 量化前拼接 SSL 特征，量化后加语义重建 loss | X-Codec [2408.17175](https://arxiv.org/abs/2408.17175)；XCodec2（Llasa [2502.04128](https://arxiv.org/abs/2502.04128)，w2v-BERT + 声学 encoder，FSQ 单码本 65536，50 Hz） |
| 双塔 / 解耦 | 语义塔 + 声学塔，减少共享参数 | XY-Tokenizer [2506.23325](https://arxiv.org/abs/2506.23325)（12.5 Hz，8×1024，1 kbps）；LongCat-Audio-Codec [2510.15227](https://arxiv.org/abs/2510.15227)（16.67 Hz，1 语义码本 8192 + 声学 AGRVQ） |
| 单码本 codec | 扩大码本、加注意力，单层 VQ 承载全部信息 | WavTokenizer [2408.16532](https://arxiv.org/abs/2408.16532)（40 或 75 token/s，4096）；BiCodec（Spark-TTS [2503.01710](https://arxiv.org/abs/2503.01710)，50 TPS 语义 token + 32 个定长 global token）；XCodec2；TaDiCodec [2508.16790](https://arxiv.org/abs/2508.16790)（6.25 Hz，87.5 bps，扩散解码 + 文本引导） |
| 端到端大 tokenizer | 纯 Transformer、不用预训练教师，靠规模同时拿语义与重建 | MiMo-Audio-Tokenizer（MiMo-Audio [2512.23808](https://arxiv.org/abs/2512.23808)，1.2B，25 Hz，20 层 RVQ，LLM 用前 8 层）；MOSS-Audio-Tokenizer / CAT [2602.10934](https://arxiv.org/abs/2602.10934)（1.6B，3M 小时，12.5 Hz，32 层 RVQ，0.125–4 kbps） |
| 连续 latent（不量化） | VAE latent + 扩散头 / flow matching | VibeVoice [2508.19205](https://arxiv.org/abs/2508.19205)（7.5 Hz，3200× 压缩，next-token diffusion）；Ming-UniAudio [2511.05516](https://arxiv.org/abs/2511.05516)（MingTok-Audio 连续统一 tokenizer）；VoxCPM2 [2606.06928](https://arxiv.org/abs/2606.06928)（AudioVAE 16k 编码 / 48k 重建，仅读摘要）；Qwen-Audio-VAE [2607.11738](https://arxiv.org/abs/2607.11738)（仅读摘要）；DashengTokenizer [2602.23765](https://arxiv.org/abs/2602.23765) |

量化器本身：VQ（VQ-VAE codebook/commitment loss、EMA 更新、k-means 初始化、dead code 重置）、RVQ、FSQ（*Finite Scalar Quantization: VQ-VAE Made Simple*，[2309.15505](https://arxiv.org/abs/2309.15505)）、factorized + L2-normalized VQ（DAC）、quantizer dropout（SoundStream，用来支持可变码率）。

### 1.5 多码本 token 的生成方式

| 方式 | 机制 | 代表 |
|---|---|---|
| Flatten | 把 T 帧 × K 码本拉成 T·K 长的序列，精确分解 | MusicGen [2306.05284](https://arxiv.org/abs/2306.05284) §2.2（实验最好，但步数 ×K） |
| Parallel | 每步 K 个头同时出同一帧的 K 个码本，假设条件独立 | EnCodec 论文附带的 LM（§3.3：「neglect potential mutual information between the codebooks」） |
| Delay pattern | 第 k 个码本延迟 k−1 步，一步出 K 个 token，总步数 T+K−1 | MusicGen 式 (6)；MiMo-Audio patch decoder（`delay_pattern=0-1-...-7`，config）；MOSS-TTS [2603.18090](https://arxiv.org/abs/2603.18090) 主模型 |
| AR + NAR 两阶段 | 第 1 层码本 AR，2–8 层 NAR 逐层预测 | VALL-E [2301.02111](https://arxiv.org/abs/2301.02111) |
| RQ-Transformer / depth transformer | 大 Temporal Transformer 每帧跑一次，小 Depth Transformer 沿码本维 K 步 | Moshi（Depth 6 层 d=1024）；MOSS-TTS-Local-Transformer；StepAudio 3 Gen [2609.12945](https://arxiv.org/abs/2609.12945)（仅读摘要：骨干出第 1 层，轻量因果 Transformer 补 15 层） |
| 「MTP 模块」 | Qwen 系叫法，实质是 depth transformer：骨干 linear head 出第 0 层，MTP 模块自回归补剩余残差码本 | Qwen3-Omni（MTP 约 80M，config `code_predictor_config.num_hidden_layers=5`，16 个 code group）；Qwen3-TTS-12Hz；Qwen3.5-Omni |
| Patch encoder/decoder | 先把 G 帧 RVQ token 压成一个 patch 进 LLM，再由 patch decoder 带 delay 还原 | MiMo-Audio（G=4，25 Hz → 6.25 Hz） |
| 双分辨率 | LLM 在分组后的 5 Hz 上跑，Speech Refined Head 出 25 Hz token | Fun-Audio-Chat [2512.20156](https://arxiv.org/abs/2512.20156) |
| 多尺度 RVQ 直接拉平 | 每帧 1+2+4 个 token 按固定顺序展开 | SNAC 被 Orpheus 等 TTS 使用（未核实，无论文） |

### 1.6 文本与语音 token 的组织（输出侧）

| 方式 | 代表 |
|---|---|
| 固定比例交织 | CosyVoice 2 流式模式 N:M = 5:15（论文 §2.3）；Step-Audio 双码本 2:3（linguistic 16.7 Hz : semantic 25 Hz）；Step-Audio 2 文本与音频 token 按固定比例交织 |
| 文本先行（streaming thoughts） | GLM-4-Voice：文本与语音 token 交替输出 |
| 并行头 + 延迟 | Kimi-Audio：共享层后分 text head 与 audio head，音频 token 前置 6 个 blank 延迟 |
| 时间对齐多流 + 延迟 | Moshi Inner Monologue；DSM（*Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling*，[2509.08753](https://arxiv.org/abs/2509.08753)）：文本延迟即 ASR，音频延迟即 TTS；Voxtral Realtime [2602.11298](https://arxiv.org/abs/2602.11298) 基于 DSM，480 ms 延迟追平 Whisper |
| 自适应比例单通道 | Qwen3.5-Omni ARIA：任意前缀里累计「语音/文本 token 比」不超过全句比例 |

### 1.7 Detokenizer（token → 波形）

| 路线 | 代表 |
|---|---|
| token → flow matching → mel → GAN vocoder | CosyVoice 系（OT-CFM，chunk-aware causal，50 Hz mel）；Kimi-Audio（12.5 Hz token → 50 Hz mel → BigVGAN，chunk 1 s + 后看 4 token）；Qwen2.5-Omni（sliding-window DiT，感受野 4 block：后看 2、前看 1）；Step-Audio 2（FM + HiFi-GAN） |
| codec decoder 直接出波形 | Mimi decoder；Qwen3-Omni Code2Wav（因果 ConvNet，约 200M）；MOSS / MiMo tokenizer decoder |
| 非自回归 TTS（整句 flow matching） | Voicebox [2306.15687](https://arxiv.org/abs/2306.15687)；E2 TTS [2406.18009](https://arxiv.org/abs/2406.18009)；F5-TTS [2410.06885](https://arxiv.org/abs/2410.06885)（DiT + ConvNeXt 文本、filler token 补齐、Sway Sampling，RTF 0.15，Emilia 约 95K 小时） |
| 声码器 | HiFi-GAN [2010.05646](https://arxiv.org/abs/2010.05646)；BigVGAN [2206.04658](https://arxiv.org/abs/2206.04658)；Vocos [2306.00814](https://arxiv.org/abs/2306.00814) |

### 1.8 代码仓库

- Whisper：github.com/openai/whisper；Mimi/Moshi：github.com/kyutai-labs/moshi；DSM：github.com/kyutai-labs/delayed-streams-modeling
- CosyVoice：github.com/FunAudioLLM/CosyVoice；S3Tokenizer（社区复现，CosyVoice 采用）：github.com/xingchensong/S3Tokenizer（`model_v2.py`：`project_down = Linear(dim, 8)`，`level=3`，`n_codebook_size = 3**8`）
- Qwen3-Omni：github.com/QwenLM/Qwen3-Omni；HF transformers `models/qwen3_omni_moe/modeling_qwen3_omni_moe.py`
- Kimi-Audio：github.com/MoonshotAI/Kimi-Audio；Step-Audio 2：github.com/stepfun-ai/Step-Audio2；MiMo-Audio：github.com/XiaomiMiMo/MiMo-Audio
- MOSS-TTS：github.com/OpenMOSS/MOSS-TTS；MOSS-Audio-Tokenizer：github.com/OpenMOSS/MOSS-Audio-Tokenizer
- Audio Flamingo：github.com/NVIDIA/audio-flamingo；Fun-Audio-Chat：github.com/QwenAudio/Fun-Audio-Chat；Ming-UniAudio：github.com/inclusionAI/Ming-UniAudio；Fish Speech：github.com/fishaudio/fish-speech

## 2. 值得在文章里推导的东西

### 2.1 帧率账本：一秒音频进 LLM 是几个 position

推导骨架：

1. log-mel 的帧率由 hop 决定：$f_\text{mel} = 1/\text{hop} = 1/10\,\text{ms} = 100$ 帧/秒（Whisper §2.2）。
2. 每一级下采样把帧率除以 stride：$f_\text{LLM} = f_\text{mel} / (s_\text{conv}\cdot s_\text{pool}\cdot s_\text{adapter})$。
3. 代入：
   - Whisper：100/2 = 50 Hz；30 s → 3000 mel 帧 → 1500 position（config `max_source_positions=1500`）。
   - Qwen2-Audio：再 pooling 2 → 25 Hz（每帧约 40 ms，论文）；30 s → 750 token（我的推算）。
   - Voxtral：50 Hz 再 MLP 4× → 12.5 Hz（论文）。Step-Audio 2：编码器 25 Hz 再 2× → 12.5 Hz（论文）。
   - AuT：100/8 = 12.5 Hz（每帧 80 ms，论文）；代码里按 1 s（100 帧）一个 chunk 独立过卷积，每 chunk 出 13 个 token（`_get_feat_extract_output_lengths`：`(input_lengths // chunk_len) * 13`）。
   - Qwen3.5-Omni AuT：100/16 = 6.25 Hz（每帧 160 ms，论文）。
4. 上下文预算：可放音频时长 $= L_\text{ctx}/f_\text{LLM}$。
   - Voxtral：32K / 12.5 = 2621 s ≈ 43.7 min，论文写「40 分钟」；同时论文给出反例：30 分钟音频在 50 Hz 下是 90k token（§2.2）。
   - Qwen3.5-Omni：10 h × 3600 × 6.25 = 225,000 < 256K（论文说支持 10 小时以上音频，我的推算对得上）。
   - VibeVoice：90 分钟 × 60 × 7.5 = 40,500 个语音 latent，放进 64K 上下文（论文）。
5. 与文本对比：英文语音约 3–4 个文本 token/秒（Moshi §3.4.1）；Fun-Audio-Chat 写「text tokens approximately 3Hz」。12.5 Hz 意味着一个音频 position 约等于 0.25–0.3 个文本 token 的信息量；Voxtral 的消融里 12.5 Hz 在 Llama QA 上比 50 Hz 高 1.5%，作者假设是「each audio-embedding encodes a similar amount of information as a text-embedding」。

### 2.2 为什么要多码本：SoundStream 的 80 bit 推导

出处：SoundStream §III-C。

1. 码率 $R$ 固定（例 6000 bps），encoder stride $M=320$，采样率 24 kHz → 帧率 $S = 24000/320 = 75$。
2. 每帧比特预算 $r = R/S = 6000/75 = 80$ bit。
3. 单个 VQ 要表示 80 bit 需要 $N = 2^{80}$ 个码字，存不下。
4. RVQ 把预算均分给 $N_q$ 层：每层 $r_i = r/N_q = \log_2 N$。取 $N_q=8$ → 每层 $N = 2^{10} = 1024$。
5. 一般式：$R = f_r \sum_{q=1}^{N_q} \log_2 N_q$（码本大小可以逐层不同）。

一组可以让读者自己算的例子（都能对回论文或 config）：

| codec | 帧率 | 码本 | 码率 | 来源 |
|---|---|---|---|---|
| EnCodec 24k | 75 Hz（stride 2·4·5·8=320） | 2/4/8/16/32 × 1024 | 1.5/3/6/12/24 kbps | EnCodec §3.2 |
| DAC 44.1k | 86 Hz（stride 512） | 9 × 1024 | 8 kbps（≈ 86·9·10 = 7.74k） | DAC 表 1 |
| Mimi | 12.5 Hz（24000/(4·5·6·8·2) = 24000/1920） | 8 × 2048 | 12.5·8·11 = 1100 bps | Moshi §3.3 |
| Qwen-TTS-Tokenizer-12Hz | 12.5 Hz | 16 × 2048 | 12.5·16·11 = 2200 bps（我的推算） | Qwen3-TTS 表 4 |
| MiMo-Audio-Tokenizer（LLM 用 8 层） | 25 Hz | 1024,1024,128×6 | 25·(10+10+6·7) = 1550 bps（我的推算） | MiMo-Audio 表 2 |
| MOSS-Audio-Tokenizer | 12.5 Hz | 1–32 × 1024 | 125–4000 bps | MOSS-TTS §3 |
| GLM-4-Voice | 12.5 Hz | 单码本 | 175 bps → 每帧 14 bit → 码本 16384（我的推算） | GLM-4-Voice 表 1 |
| CosyVoice 2 S3 | 25 Hz | 单码本 6561 | 25·log₂6561 ≈ 317 bps（我的推算） | CosyVoice 2 §2.2、表 4 |
| SNAC speech | 11.7/23.4/46.9 Hz | 3 × 4096 | (11.7+23.4+46.9)·12 ≈ 984 bps | SNAC §3 |
| LongCat-Audio-Codec | 16.67 Hz | 1 语义 8192 + 声学 | 0.43–0.87 kbps；13·16.67≈217 bps/码本 → 2 码本 433、4 码本 867（我的推算，与 LongCat-Flash-Omni「4 个码本」一致） | LongCat-Audio-Codec §4.1；LongCat-Flash-Omni |
| TaDiCodec | 6.25 Hz | 单码本 | 87.5 bps → 14 bit（我的推算） | TaDiCodec 摘要 |

GLM-4-Voice 表 1 还有一个值得指出的细节：50 Hz/600 bps、25 Hz/300 bps、12.5 Hz/175 bps、6.25 Hz/100 bps，折算每帧比特是 12、12、14、16。帧率降低时码本也随之放大（我的推算）。

### 2.3 RVQ 的前向与训练

- 前向（SoundStream Algorithm 1）：$\hat y \leftarrow 0$，$\text{res}\leftarrow y$；对 $i=1..N_q$：$\hat y \mathrel{+}= Q_i(\text{res})$，$\text{res} \mathrel{-}= Q_i(\text{res})$。
- 码本训练：EMA 更新 + 首批 k-means 初始化 + 长期未命中码字替换（SoundStream）；或 VQ-VAE 的 codebook/commitment loss + straight-through（DAC、MOSS）。
- quantizer dropout：训练时随机只用前 $n_q$ 层，得到可变码率（SoundStream；MOSS-Audio-Tokenizer 以概率 1.0 使用）。
- Mimi 的两个改动：50% 概率完全不量化（直接把连续 latent 给 decoder）；split RVQ——语义蒸馏只作用于一个普通 VQ，另外 7 层 RVQ 并行，两路输出相加（Moshi §3.3.2）。

### 2.4 FSQ：码本大小是乘出来的

出处：FSQ 论文 §1；CosyVoice 2 式 (1)(2)。

1. 投影到低维 $d$：$\bar h = \text{ROUND}(\text{Proj}_\text{down}(h))$，每维取值 $\{-K..K\}$（FSQ 原文写作 $z_i \mapsto \lfloor L/2\rfloor \tanh(z_i)$ 后取整）。
2. 隐式码本 $|C| = \prod_i L_i$，等长时 $L^d$。
3. index 是 $(2K+1)$ 进制展开：$\mu = \sum_{j=0}^{D-1} \bar h_j (2K+1)^j$。
4. CosyVoice 2：$D=8$，$L=3$（$K=1$）→ $3^8 = 6561$（S3Tokenizer 代码；论文只给 6561）。
5. 对照数字：同位置插 VQ（4096）只用到 963 个码字（23%），FSQ 用满 6561（100%），ASR 错误率也更低（CosyVoice 2 表 4）。

### 2.5 多码本生成的概率分解与步数

统一用 MusicGen §2.2 的记号：$Q\in\{1..N\}^{T\times K}$。

1. 精确分解（flatten）：$p(Q) = \prod_{t}\prod_{k} p(Q_{t,k}\mid Q_{<t,\cdot}, Q_{t,<k})$，自回归步数 $T\cdot K$。
2. parallel：$\prod_t \prod_k p(Q_{t,k}\mid Q_{<t,\cdot})$。只有当同一帧的 $K$ 个码本在给定过去时条件独立，才等于真分布（MusicGen 式 (3)(4) 后的论证）。
3. delay：$P_s=\{(s-k+1,k)\}$。第 $s$ 步预测第 $k$ 个码本时，同一帧的前 $k-1$ 个码本已经在之前的步里生成，模型能看到它们，只是同一步内的码本之间仍并行；步数 $T+K-1$。
4. 实测（MusicGen 表 4，K=4，30 s，50 Hz）：delay 1500 步 FAD 0.96；parallel 1500 步 FAD 2.58；flatten 6000 步 FAD 0.86；coarse-first 3000 步 FAD 1.98。
5. RQ-Transformer（Moshi 式 (1)–(3)）：$z_s = \text{Tr}_\text{Temp}(V_0..V_{s-1})$，$l_{s,1} = \text{Lin}(z_s)$，$l_{s,k} = \text{Tr}_\text{Depth}(z_s, V_{s,1..k-1})$。这是精确分解，但大模型只跑 $S$ 步，小模型每帧跑 $K$ 步。Moshi 还给 Depth Transformer 每个 $k$ 用独立参数。
6. 算力账（我的推算框架）：每秒音频 FLOPs $\approx 2P_\text{big} f_r + 2P_\text{small} f_r K$。代入 Qwen3-Omni：Talker 激活 0.3B × 12.5 + MTP 80M × 12.5 × 15。Moshi 的 Depth Transformer 参数量论文未直接给出（未核实）。
7. acoustic delay 与互信息：Moshi 式 (4) 把语义码本和声学码本错开 τ=1 或 2 步。理由引自 MusicGen 与 Lemercier et al.：错开之后，同一步内各子序列的依赖变弱，较弱的模型也能近似联合分布。
8. VALL-E：$p(c_{:,1}\mid x,\tilde C_{:,1})$ 用 AR；$c_{:,j}$（$j=2..8$）用 NAR，各层以前面层的 embedding 之和为条件。10 s 音频是 750×8 的矩阵（论文 §3）。前向次数约 $T + 7$。
9. MiMo-Audio 的 patch 账：25 Hz × 8 层 = 200 token/s；4 帧打一个 patch → 6.25 Hz 进 LLM；patch decoder 的上下文长度 $G+\max(D) = 4+7 = 11$（论文表 2 + config `delay_pattern=0-1-2-3-4-5-6-7`、`group_size=4`）。

### 2.6 语义 token 与声学 token 的取舍，用一张表说清

AudioLM 表 I（ABX 越低越好，ViSQOL 越高越好）：

| token | 码率 | ABX within/across | ViSQOL |
|---|---|---|---|
| 语义（w2v-BERT k-means） | 250 bps | 6.7 / 7.6 | 1.1 |
| 语义 | 6000 bps | 5.6 / 6.2 | 1.4 |
| 声学（SoundStream） | 2000 bps | 22.4 / 28.7 | 3.3 |
| 声学 | 6000 bps | 17.8 / 26.6 | 3.9 |

推导意义：语义 token 码率高 24 倍，重建也几乎不改善；声学 token 码率再高，音素可分性也追不上。所以要么分层建模（AudioLM 三阶段：语义 → 粗声学 → 细声学），要么把语义「蒸馏」进第一层码本（SpeechTokenizer、Mimi），要么在量化前拼接语义特征（X-Codec）。

语义 token 的计算：AudioLM 中 w2v-BERT 25 Hz、K=1024 → $25\times10 = 250$ bps（论文）。

### 2.7 流式首包延迟与 RTF 账本

Qwen3-Omni 表 2（并发 1，音频/视频输入）：Thinker-Talker 预处理 72/160 ms + Thinker TTFT 88/160 + Talker TTFT 57/210 + MTP 每 token 14 ms + codec decoder 每 code 3 ms = 234/547 ms。RTF = （Thinker+Talker 生成一个 token 的时间 + MTP + codec decoder）/ 80 ms（论文 §2.5）。对照：Qwen3-TTS-12Hz-0.6B 首包 97 ms；Qwen3-TTS-25Hz-1.7B 首包 150 ms（LM TTFP 125 + tokenizer decode 25，论文表）。Qwen3.5-Omni：音频输入首包 Plus 435 ms / Flash 235 ms（论文表 1）。

flow matching detokenizer 的延迟来源：CosyVoice 2 用 look-ahead 卷积（右 pad P）+ chunk-aware causal Transformer；Kimi-Audio 每 chunk 后看 4 个 token，因此首个 chunk 推迟 4 token；Qwen2.5-Omni 的 DiT 感受野限制在 4 个 block（后看 2、前看 1）。

### 2.8 flow matching 目标（只给骨架，详细推导交给生成子领域）

CosyVoice 2 式 (3)–(9)：$\phi_t = (1-t)X_0 + tX_1$，目标向量场 $X_1 - X_0$，L1 损失；条件为上采样后的 token、mask 后的 mel、speaker embedding；训练时 mask 掉末尾 70–100% 的帧；推理用 cosine schedule $t := 1-\cos(\tfrac{\pi t}{2})$。

### 2.9 语义蒸馏的对齐细节

Mimi：WavLM 在 16 kHz 输入上出 50 Hz、1024 维特征；对它做 stride 4、kernel 8 的平均池化，降到 12.5 Hz 作为蒸馏目标；损失是第一层量化输出与投影后 WavLM 特征的 cosine 距离（Moshi §3.3.2）。SpeechTokenizer 用 HuBERT 第 9 层，并提出「D-axis」cosine 损失（逐维、跨时间步）。

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 680k 小时 | Whisper 训练数据 | Whisper 摘要 |
| 80 / 128 mel bin | Whisper ≤ large-v2 / large-v3 | Whisper §2.2；HF config |
| 1500 position | Whisper encoder，30 s | HF config `max_source_positions` |
| Tiny 4 层 384 维 39M … Large 32 层 1280 维 20 头 1550M | Whisper 尺寸表 | Whisper 表 1 |
| 25 Hz（40 ms/帧） | Qwen-Audio / Qwen2-Audio / Qwen2.5-Omni 音频编码器输出 | 各论文 |
| 2 s block attention | Qwen2.5-Omni 音频编码器改为分块注意力 | Qwen2.5-Omni §2.4 |
| 20M 小时，0.6B（表 1 写 650M），12.5 Hz，窗口 1–8 s | AuT（Qwen3-Omni） | Qwen3-Omni §2.2、表 1 |
| 32 层、d_model 1280、20 头、128 mel、`n_window=50`、`n_window_infer=800` | Qwen3-Omni AuT 实现 | HF config |
| 40M 小时，6.25 Hz，160 ms/帧，16× 下采样 | Qwen3.5-Omni AuT | Qwen3.5-Omni §2.2 |
| AuT 300M/1024 维、180M/896 维 | Qwen3-ASR 1.7B / 0.6B | Qwen3-ASR |
| 16 个 code group × 2048，语义码本 4096，MTP 5 层，Code2Wav 上采样 8·5·4·3·2·2 = 1920 | Qwen3-Omni Talker / Code2Wav | HF config（`num_code_groups`、`codebook_size`、`semantic_codebook_size`、`upsample_rates`、`upsampling_ratios`） |
| 80M / 200M / 3B-A0.3B | Qwen3-Omni MTP / Code2Wav / Talker | Qwen3-Omni 表 1 |
| 234 ms / 547 ms | Qwen3-Omni 理论首包（音频/视频） | Qwen3-Omni 表 2 |
| 97 ms | Qwen3-TTS-12Hz-0.6B 首包 | Qwen3-TTS |
| 12.5 Hz，8 × 2048，1.1 kbps；stride 4·5·6·8·2 | Mimi | Moshi §3.3 |
| Temporal 32 层 4096 维；Depth 6 层 1024 维 16 头；acoustic delay 2（预训练）/1（后训练） | Moshi | Moshi 表 1 |
| 160 ms 理论、200 ms 实际 | Moshi 延迟 | Moshi 摘要 |
| 75 Hz，6 kbps 时 8 × 1024，10 s → 750×8 | VALL-E 使用的 EnCodec | VALL-E §3 |
| 60K 小时，3 s prompt | VALL-E | VALL-E 摘要 |
| 50 Hz，4 × 2048，stride 640，32 kHz | MusicGen 的 EnCodec | MusicGen §3.1 |
| delay 1500 步 FAD 0.96；flatten 6000 步 0.86；parallel 1500 步 2.58 | MusicGen 码本模式消融 | MusicGen 表 4 |
| VQ 4096 用 963（23%）vs FSQ 6561 用满 | CosyVoice 2 tokenizer | CosyVoice 2 表 4 |
| 5:15 | CosyVoice 2 流式交织比例 | CosyVoice 2 §2.3 |
| 50 Hz mel，token 上采样 2× | CosyVoice 2 flow matching | CosyVoice 2 §2.4 |
| 100 万小时、9 语种、18 方言 | CosyVoice 3 训练数据 | CosyVoice 3 |
| 175 bps，12.5 Hz 单码本；1T token 预训练 | GLM-4-Voice | GLM-4-Voice |
| 13M 小时 | Kimi-Audio 音频预训练数据 | Kimi-Audio |
| 6 个 blank、look-ahead 4 token、chunk 1 s | Kimi-Audio 生成侧 | Kimi-Audio §2.4 |
| linguistic 16.7 Hz/1024 + semantic 25 Hz/4096，2:3 交织，130B | Step-Audio | Step-Audio §3.1 |
| 8M 小时音频、1.356T token 继续预训练 | Step-Audio 2 | Step-Audio 2 §3.2 |
| 100M+ 小时（预训练），tokenizer 1.2B / 10M 小时，20 层 RVQ（前 2 层 1024，其余 128），LLM 用 8 层 | MiMo-Audio | MiMo-Audio §2.1 |
| 30 s 窗口、12.5 Hz、32K → 40 分钟；50/25/12.5/6.25 Hz 消融，6.25 Hz 时 FLEURS 法语掉 >1% | Voxtral | Voxtral §2.2、§5.2 |
| 640M / 25M（Mini adapter） | Voxtral 编码器 / adapter | Voxtral 表 1 |
| L=17、N=1、30 s → 88 token | SALMONN Q-Former | SALMONN §4 |
| 30 s 非重叠窗口，50 Hz → pooling 2 | AF3 | AF3 §3.1 |
| 5 Hz LLM / 25 Hz SRH，GPU 小时约减半 | Fun-Audio-Chat | Fun-Audio-Chat 摘要 |
| 7.5 Hz，3200×，64K → 90 分钟，4 说话人 | VibeVoice | VibeVoice |
| 1.6B，3M 小时，12.5 Hz，32 层 RVQ，0.125–4 kbps | MOSS-Audio-Tokenizer | MOSS-Audio-Tokenizer / MOSS-TTS |
| 16.67 Hz（60 ms/帧），语义码本 8192，0.43–0.87 kbps | LongCat-Audio-Codec | LongCat-Audio-Codec |
| 6.25 Hz，87.5 bps | TaDiCodec | TaDiCodec 摘要 |
| 3–12.5 Hz 动态帧率 | FlexiCodec（ICLR 2026） | FlexiCodec [2510.00981](https://arxiv.org/abs/2510.00981) |
| codec 对照（token rate / 码本 / 层数 / WER / UTMOS） | DAC、EnCodec、SpeechTokenizer、Mimi、X-codec、BigCodec、WavTokenizer、StableCodec、SemantiCodec、XCodec2 | Llasa 表 1（作者主张从 LLM 角度用 token rate 比 bitrate 直观）；Spark-TTS 表 1；Qwen3-TTS 表 4 |
| XCodec2：单码本 65536，50 Hz，WER 2.47，UTMOS 4.13；DAC 50 token/s 单层 WER 74.55 | 单码本能否承载语义 | Llasa 表 1 |

## 4. 代表模型做法对照表

### 4.1 理解侧（音频 → LLM）

| 模型 | 编码器 | mel | 进 LLM 帧率 | adapter | 长音频处理 | 出处 |
|---|---|---|---|---|---|---|
| Qwen2-Audio | Whisper-large-v3 初始化 | 128 | 25 Hz | pooling stride 2 | 30 s 窗（Whisper 继承） | 2407.10759 §2 |
| Qwen3-Omni | AuT（从零、20M h、AED） | 128 | 12.5 Hz | Conv2D 8× | 动态窗口 1–8 s | 2509.17765 §2.2 |
| Qwen3.5-Omni | AuT（40M h） | 128 | 6.25 Hz | Conv2D 16× | 256K 上下文，10 h+ 音频 | 2604.15804 §2.2 |
| Kimi-Audio | GLM-4-Voice 离散 token + Whisper 连续特征 | — | 12.5 Hz | Whisper 50→12.5 adaptor，与离散 embedding 相加 | 未核实 | 2504.18425 §2.2 |
| Step-Audio 2 / R1 | 自研编码器（mini 版用 Qwen2-Audio 编码器），冻结 | — | 12.5 Hz | 2× adaptor | 未核实 | 2507.16632；2511.15848 |
| Voxtral | Whisper-large-v3 | 128 | 12.5 Hz | MLP 4× | 30 s chunk 独立编码，保留 30 s padding（去掉会变差） | 2507.13264 §2、§5.1 |
| AF3 / AF-Next | AF-Whisper | 128 | 25 Hz | pooling 2 | 30 s 非重叠窗；AF-Next 用 RoTE（按绝对时间戳旋转），128K 上下文、30 分钟 | 2507.08128；2604.10905 |
| SALMONN | Whisper + BEATs | — | 约 2.9 token/s（88/30 s） | window Q-Former | 30 s | 2310.13289 |
| MiMo-Audio | MiMo-Audio-Tokenizer（离散 RVQ，输入输出同一表示） | — | 6.25 Hz（patch） | patch encoder 6 层 | 未核实 | 2512.23808 |
| LongCat-Flash-Omni | 自研流式编码器约 600M，Fbank | — | 12.5 Hz（80 ms） | Pre-FFN 帧拼接 8× | chunk 交织 | 2511.00279 |
| MOSS-Audio | 自研编码器 | — | 12.5 Hz | DeepStack + 时间标记 | 未核实（仅读摘要） | 2606.01802 |

### 4.2 生成侧（LLM → 语音）

| 模型 | 输出 token | 帧率 / 码本 | 多码本组织 | 文本-语音组织 | detokenizer | 出处 |
|---|---|---|---|---|---|---|
| VALL-E | EnCodec 声学 | 75 Hz × 8 × 1024 | 第 1 层 AR + 2–8 层 NAR | 音素前缀 | EnCodec decoder | 2301.02111 |
| CosyVoice 2 | S3（FSQ 语义） | 25 Hz × 1 × 6561 | 单码本 | 5:15 交织 | chunk-aware causal CFM → 50 Hz mel → HiFi-GAN 类 vocoder | 2412.10117 |
| GLM-4-Voice | 有监督语义 | 12.5 Hz × 1（175 bps） | 单码本 | streaming thoughts 交替 | flow matching decoder | 2412.02612 |
| Moshi | Mimi | 12.5 Hz × 8 × 2048 | RQ-Transformer（Depth 6 层），acoustic delay 1–2 | Inner Monologue 文本流 + 双人双流 | Mimi decoder | 2410.00037 |
| Kimi-Audio | GLM-4-Voice 语义 token | 12.5 Hz × 1 | 单码本 | 并行 text head / audio head，6 blank 延迟 | chunk flow matching + BigVGAN | 2504.18425 |
| Step-Audio | linguistic + semantic 双码本 | 16.7 Hz/1024 + 25 Hz/4096 | 2:3 时间交织 | — | 未核实 | 2502.11946 |
| Step-Audio 2 | CosyVoice 2 tokenizer | 25 Hz × 1 | 单码本 | 固定比例交织 | FM + HiFi-GAN | 2507.16632 |
| Qwen3-Omni / Qwen3-TTS-12Hz | Qwen-TTS-Tokenizer-12Hz 类（1 语义 + 15 RVQ） | 12.5 Hz × 16 × 2048 | 骨干出第 0 层，MTP 模块（5 层）补 15 层 | Thinker-Talker；Qwen3.5-Omni 加 ARIA | 因果 ConvNet Code2Wav | 2509.17765；2601.15621；config |
| MiMo-Audio | MiMo-Audio-Tokenizer | 25 Hz × 8（1024,1024,128×6） | patch decoder（16 层）+ delay 0..7 | 未核实 | tokenizer decoder + vocoder | 2512.23808 |
| Fun-Audio-Chat | S3Tokenizer | 25 Hz，LLM 内分组成 5 Hz | 单码本 + SRH 升回 25 Hz | 未核实 | CosyVoice 系 | 2512.20156 |
| VibeVoice | 连续 σ-VAE latent（声学）+ 语义 tokenizer | 7.5 Hz | 不量化；4 层扩散头逐 token 去噪 | 多说话人脚本 | tokenizer decoder | 2508.19205 |
| MOSS-TTS | MOSS-Audio-Tokenizer | 12.5 Hz × 最多 32 × 1024 | 主模型 delay pattern；另一版本 Local Transformer | 未核实 | tokenizer decoder | 2603.18090 |
| StepAudio 3 Gen | StepAudio Tokenizer | 12.5 Hz × 16 × 2048 | 骨干出第 1 层 + 轻量因果 Transformer 补 15 层 | 未核实 | 未核实（仅读摘要） | 2609.12945 |
| LongCat-Flash-Omni | LongCat-Audio-Codec | 16.67 Hz × 4（1 语义 + 3 声学） | LLM 直接出四码本 token，与文本并行 | 未核实 | 流式 audio decoder | 2511.00279 |

## 5. 常见误解与澄清

1. **「音频 LLM 的输入是离散 token」**。理解侧多数模型输入的是编码器的连续特征：Qwen2-Audio、Qwen3-Omni、Voxtral、AF3、Step-Audio 2 都是。只有生成侧必须离散，或者用连续 latent 加扩散头。Kimi-Audio 输入是「离散语义 token embedding + 连续 Whisper 特征」相加；MiMo-Audio 输入输出用同一套离散 RVQ。
2. **「语义 token 里没有声学信息，codec token 里没有语义」**。这是一个程度问题。AudioLM 表 I 给出了两端的极值；SpeechTokenizer、Mimi、X-Codec、XY-Tokenizer、MOSS-Audio-Tokenizer 都在两者之间取折中。有监督语义 token（S3）与文本对齐，但音色要靠 prompt 或 speaker embedding 补回：CosyVoice 1 用 x-vector，CosyVoice 2 的 LM 去掉了 speaker embedding，把它放到 flow matching 里。
3. **「码率越高，越适合 LLM」**。LLM 关心的是每秒 token 数，以及这些 token 能否预测。Llasa 主张用 token rate 而不是 bitrate 比较 codec。同样 50 token/s 的单层 DAC，WER 是 74.55；XCodec2 只有 2.47（Llasa 表 1）。
4. **「多码本意味着每帧要跑 K 次大模型」**。RQ-Transformer / MTP 模块里，大模型每帧只跑一次，小模型沿码本维跑 K 步。delay pattern 里，每步一次前向出 K 个 token，总步数 T+K−1。只有 flatten 是 T·K 次大模型前向。
5. **「delay pattern 是精确分解」**。它不是。同一步内的码本仍被当作条件独立，只是前面层的码本已经在更早的步出现过。MusicGen 表 4 里，flatten（6000 步）仍优于 delay（1500 步）。
6. **「Qwen3-Omni 的 MTP 就是 DeepSeek-V3 的 MTP」**。Qwen3-Omni 的 MTP 模块预测的是**同一帧**的残差码本，属于 depth 方向，结构上就是 RQ-Transformer 的 Depth Transformer。DeepSeek-V3 的 MTP 预测的是未来的 token。两者名字相同，含义不同。
7. **「Whisper encoder 能直接吃任意长度音频」**。它的感受野固定为 30 s（1500 position，正弦位置编码）。长音频要切 30 s chunk 独立编码再拼接（Voxtral、AF3）。Voxtral 试过去掉 30 s padding，FLEURS 法语 WER 变差约 0.5%，所以保留了 padding（§5.1）。
8. **「12.5 Hz 是采样率」**。12.5 Hz 是帧率（token rate），由采样率除以总 stride 得到：24000/1920 = 12.5。音频采样率仍是 16 kHz（理解侧）或 24 kHz（codec）。
9. **「HuBERT units 就是音素」**。k-means 簇与音素相关，但不是音素。HuBERT 第一轮用 MFCC 聚 100 类，第二轮用第 6 层聚 500 类。AudioLM 用 ABX 量化的是「音素可分性」，不是音素识别率。
10. **「bitrate 低 = 进 LLM 的序列短」**。进 LLM 的 position 数由帧率和码本的组织方式共同决定。MiMo-Audio 每秒 200 个 token，但打 patch 后每秒只占 6.25 个 position；Moshi 每秒 100 个 token，Temporal Transformer 只跑 12.5 步。
11. **「flow matching detokenizer 是 LLM 的一部分」**。它是独立模块，单独训练，延迟也单独计。Qwen3-Omni 把它换成因果 ConvNet，正是为了压首包延迟和并发开销。
12. **「frame rate 越低越好」**。Voxtral 的消融显示，6.25 Hz 时 ASR 开始掉点（FLEURS 法语 >1%），12.5 Hz 是 ASR 与理解的平衡点。Qwen3.5-Omni 敢用 6.25 Hz，前提是 40M 小时从零训练的 AuT。对低帧率造成的语义损失，FlexiCodec、*Probing Low Frame Rate Degradation in Neural Audio Codecs*（[2606.16969](https://arxiv.org/abs/2606.16969)，仅读标题）专门做了分析。

## 6. 候选文章

> 范围判断（详见 StructuredOutput 的 scope_judgments）：TMRoPE / RoTE 等「时间对齐的位置编码」放 omni 子领域，本块只用一句话带过；Thinker-Talker 编排、全双工、EPD 分离部署放 omni / serving；flow matching 的完整推导放生成子领域（图像生成那一侧大概率也要讲），本块只给目标函数骨架。

### A1. 「一秒音频变成几个 token：log-mel、下采样与上下文预算」（generic，优先级 1）
- 要点：log-mel 的来历（STFT、mel 滤波、取 log；25 ms 窗、10 ms hop）；Whisper conv stem；pooling、MLP adapter、Conv2D 8×/16×；token 数公式；32K/256K 上下文能放多长音频；与文本 3–4 token/s 的对比；Voxtral 50/25/12.5/6.25 Hz 消融；AuT 1 s chunk → 13 token 的实现细节。
- 推的公式：$f_\text{LLM} = 100/\prod s$；$T_\text{max} = L_\text{ctx}/f_\text{LLM}$；Whisper 30 s → 3000 → 1500 → 750。
- 前置知识：Transformer 上下文长度、KV cache 显存（引用 llm 专栏显存账本 / serving cache）。
- 通用：是。各模型数字作为例子。
- 资料：充足（Whisper、Qwen 系、Voxtral、VibeVoice、HF config 都已核对）。

### A2. 「音频编码器从哪来：Whisper、AuT 与自监督编码器的取舍」（generic，优先级 2）
- 要点：三种来源（弱监督 ASR、从零的大规模 AED、自监督 HuBERT/WavLM、声音侧 BEATs/CLAP）；为什么 LALM 基本选有监督 ASR 编码器（XY-Tokenizer 表 1：从 HuBERT/WavLM/Whisper 特征重建，Whisper 最好；Voxtral/Qwen 实践）；30 s 窗口的约束与 chunk 方案；AuT 的动态窗口 1–8 s 与流式 prefill；SALMONN 双编码器与 window Q-Former；AF-Whisper 统一语音、声音、音乐。
- 推的公式：HuBERT 掩码预测损失（$\mathcal{L}_m = \sum_{t\in M}\log p(z_t\mid\tilde X)$，需回原文核对式子）；Q-Former 的 token 数 $\lceil T/L\rceil\cdot N$。
- 前置知识：A1；encoder-decoder Transformer。
- 通用：是。
- 资料：较充足；AuT 的 decoder 规模、训练细节论文给得少（未核实）。

### A3. 「语义 token 和声学 token 是两种东西：从 HuBERT k-means 到有监督 FSQ」（generic，优先级 1）
- 要点：先排除混淆（语义 token ≠ 文本 token ≠ 音素）；HuBERT 迭代聚类；AudioLM 表 I 的两端取舍；有监督语义 token（CosyVoice VQ → FSQ，GLM-4-Voice）；FSQ 码本利用率；semantic token 不带音色，所以 TTS 要额外的 speaker 条件。
- 推的公式：k-means 目标；FSQ $|C| = \prod L_i$、$(2K+1)$ 进制 index；语义 token 码率 $f\log_2 K$。
- 前置知识：A1、VQ-VAE 基础（在 A4 中讲，或本篇先讲 VQ）。
- 通用：是。
- 资料：充足。

### A4. 「为什么 codec 要多个码本：RVQ 的码率账本」（generic，优先级 1）
- 要点：SoundStream 的 80 bit / $2^{80}$ 推导；RVQ 前向；码本训练（EMA、k-means 初始化、dead code、commitment loss、factorized + L2）；quantizer dropout 与可变码率；stride 乘积决定帧率；codec 横向表（EnCodec/DAC/Mimi/SNAC/XCodec2/WavTokenizer/MOSS）；单码本路线能走多远（XCodec2 65536、BiCodec、TaDiCodec）。
- 推的公式：$R = f_r\sum\log_2 N_q$；$f_r = f_s/\prod\text{stride}$；各 codec 码率逐个算。
- 前置知识：A3（或 VQ-VAE）。
- 通用：是。
- 资料：充足（三张 codec 对照表可直接引用：Llasa 表 1、Spark-TTS 表 1、Qwen3-TTS 表 4）。

### A5. 「把语义塞进第一层码本：SpeechTokenizer、Mimi 的 split RVQ 与 2026 年的端到端 tokenizer」（generic + lineage，优先级 2）
- 要点：语义蒸馏（cosine，T-axis vs D-axis）；Mimi 发现蒸馏与重建冲突 → split RVQ；X-Codec 的拼接 + 语义重建损失；XY-Tokenizer 双塔；Qwen-TTS-Tokenizer-12Hz（WavLM 教师 + 15 层 RVQ）；MOSS-Audio-Tokenizer 主张不用教师、靠规模；连续 latent 路线（VibeVoice、Ming-UniAudio、VoxCPM2、Qwen-Audio-VAE）。
- 推的公式：WavLM 50 Hz → 12.5 Hz 的池化（stride 4、kernel 8）；蒸馏损失；split RVQ 的求和。
- 前置知识：A3、A4。
- 通用：是。
- 资料：充足；2026 年的连续 VAE 系列有几篇只读了摘要。

### A6. 「多码本怎么让 LLM 生成：flatten、delay、depth transformer 与 MTP 模块」（generic，优先级 1，核心篇）
- 要点：用 MusicGen 的 pattern 记号统一 flatten / parallel / delay / coarse-first；VALL-E AR+NAR；RQ-Transformer（Moshi 式 (1)–(3)）；Qwen3-Omni 的「MTP 模块」= depth transformer（澄清它和 DeepSeek-V3 MTP 不同）；MiMo-Audio 的 patch encoder/decoder + delay；MOSS-TTS 同一 tokenizer 下 delay 和 local transformer 的对比；acoustic delay 与互信息；算力与步数账。
- 推的公式：三种分解的概率式与步数；$P_s = \{(s-k+1,k)\}$；FLOPs/秒 $\approx 2P_\text{big}f_r + 2P_\text{small}f_rK$；MiMo patch 上下文 $G+\max D = 11$。
- 前置知识：A4；自回归 LM、投机解码 / MTP（引用 llm 专栏投机解码调研）。
- 通用：是（模型数字作例子）。
- 资料：充足（MusicGen 表 4、Moshi §3.4、MiMo 表 2 + config、Qwen3-Omni config、MOSS-TTS §4）。

### A7. 「token 变回声音：flow matching 声码链与因果 codec decoder 的延迟账」（generic，优先级 2）
- 要点：两条 detokenize 路线；CosyVoice 2 chunk-aware CFM（look-ahead 卷积、mask 70–100%、cosine schedule）；Kimi-Audio chunk + look-ahead；Qwen2.5-Omni sliding window DiT；Qwen3-Omni 换 ConvNet；首包延迟分解与 RTF；F5-TTS 这类整句 NAR TTS 为什么不适合对话流式。
- 推的公式：OT-CFM 目标（骨架，详细推导链接到生成子领域）；首包 = 预处理 + TTFT + MTP + decoder；RTF 公式。
- 前置知识：A6；flow matching（链接）。
- 通用：是。
- 资料：较充足；vocoder 本身（HiFi-GAN、BigVGAN）只需引用。

### A8. 「文本 token 和语音 token 怎么排：交织、并行头、延迟流与 ARIA」（generic，优先级 2）
- 要点：为什么输出要同时出文本（文本先行能借 LLM 的知识，Moshi Inner Monologue）；固定比例交织（CosyVoice 2 5:15、Step-Audio 2:3）；并行头 + blank 延迟（Kimi-Audio）；DSM（ASR = 文本延迟，TTS = 音频延迟）与 Voxtral Realtime；ARIA 的前缀比例约束；Fun-Audio-Chat 双分辨率。
- 推的公式：交织比例与语速的关系（5:15 在 25 Hz 下 = 每 5 个文本 token 配 0.6 s 语音，我的推算）；ARIA 约束 $\frac{\#s(\text{prefix})}{\#t(\text{prefix})}\le\frac{\#s}{\#t}$。
- 前置知识：A6。
- 通用：是。但与 omni 子领域的全双工、Thinker-Talker 有重叠，需协调（见范围判断）。
- 资料：较充足。

### A9. 「音频 LLM 谱系 2023–2026：每家在输入表示、输出表示与帧率上怎么选」（lineage，优先级 2）
- 要点：§4 两张对照表展开；Qwen-Audio → Qwen2-Audio → Qwen2.5-Omni → Qwen3-Omni → Qwen3.5-Omni 的帧率 25 → 12.5 → 6.25 Hz；Kimi-Audio、Step-Audio 1/2/R1/2.5/3、MiMo-Audio、Fun-Audio-Chat、LongCat、Voxtral、AF 系；数据量 13M / 20M / 40M / 100M 小时；趋势：从零训编码器、低帧率、多码本 + depth、音频 RL / 推理（Step-Audio-R1 的 MGRD）。
- 推的公式：主要是帧率与上下文预算的复算（引用 A1）。
- 前置知识：A1–A8。
- 通用 vs 模型特有：谱系类总览。按 post-style 的 overview 规范写，每家只写「同一机制的参数选择」，不展开某个模型的私有改动。
- 资料：充足；2026 年的若干报告只读了摘要，需要补读。

### A10. 「动手：把一段语音过 Mimi、XCodec2、S3Tokenizer，量码率、听重建、看码本利用率」（hands-on，优先级 3）
- 要点：用 HF 上的 `kyutai/mimi`、XCodec2、S3Tokenizer 对同一段音频编码；数 token、算码率、统计码本直方图；逐层丢 RVQ 码本听重建（quantizer dropout 的直观体现）；对比 Whisper encoder 的 token 数。
- 推的公式：复用 A4 的码率公式。
- 前置知识：A3、A4。
- 资料：代码齐全，但需要 GPU 环境实测（未做）。

## 7. 最该画的图

1. **帧率阶梯图**（A1）：16 kHz 波形 → 100 Hz mel → 50 Hz（Whisper）→ 25 Hz（pooling）→ 12.5 Hz（adapter / AuT）→ 6.25 Hz（Qwen3.5 AuT / MiMo patch），每级标 stride，旁边标 30 s 和 1 h 分别是多少 token，再画一条文本 ≈3–4 token/s 的参考线。回答「每一步砍了多少、为什么停在 12.5」。
2. **上下文预算滑块**（A1，交互）：选上下文长度和帧率，显示能放多长的音频。回答「32K/256K 能放多少分钟」。
3. **RVQ 残差逼近**（A4）：二维平面上画一个目标向量，逐层画码字和残差，旁边标每层 bit 数与累计码率。回答「为什么多一层码本就多一份精度，以及码率怎么算」。
4. **codec 地图散点**（A4/A5）：横轴 token/s（进 LLM），纵轴 WER 或 UTMOS，点按「声学 / 语义蒸馏 / 单码本 / 连续」着色，数据取 Llasa 表 1 与 Qwen3-TTS 表 4。回答「同样的 token 预算，哪类 tokenizer 更好」。
5. **语义 vs 声学 2×2**（A3）：AudioLM 表 I 的 ABX 与 ViSQOL。回答「两类 token 各自擅长什么」。
6. **split RVQ vs 普通 RVQ + 蒸馏**（A5）：两路结构对照，标出蒸馏损失作用在哪。回答「Mimi 为什么要拆」。
7. **码本模式网格**（A6，交互，核心图）：时间 × 码本的格子，切换 flatten / parallel / delay / VALL-E / RQ-Transformer，高亮每一步预测哪些格子、能看到哪些格子，旁边显示步数。回答「各模式的条件依赖和步数差在哪」。
8. **Talker 单帧数据流**（A6）：骨干（每帧一次）→ 第 0 层码本 → MTP / Depth（15 步）→ Code2Wav，标出 Qwen3-Omni 的参数量与每 token 耗时。回答「MTP 模块在做什么、算力花在哪」。
9. **首包延迟瀑布**（A7）：Qwen3-Omni 表 2 的 72 + 88 + 57 + 14 + 3 ms 堆叠，并与 flow matching 路线（chunk + look-ahead）对比。回答「234 ms 怎么来的，换 ConvNet 省了哪段」。
10. **文本-语音排布时间线**（A8）：CosyVoice 2 5:15、Step-Audio 2:3、Kimi-Audio 并行头 + 6 blank、Moshi 多流 + delay、DSM 文本/音频延迟，五行对照。回答「文本和语音 token 谁先谁后、差几步」。

## 8. 2025H2–2026 新进展

| 日期（arXiv 提交） | 工作 | 要点 | 核实程度 |
|---|---|---|---|
| 2025-07-10 | Audio Flamingo 3（2507.08128） | AF-Whisper 统一编码器，on-demand thinking，10 分钟音频，全开源数据 | 论文 |
| 2025-07-17 | Voxtral（2507.13264） | Whisper-large-v3 + MLP 4× → 12.5 Hz；帧率与 padding 消融 | 论文 |
| 2025-07-22 | Step-Audio 2（2507.16632） | 连续输入、CosyVoice 2 token 输出、音频检索工具、8M 小时 | 论文 |
| 2025-08-22 | TaDiCodec（2508.16790） | 6.25 Hz、87.5 bps、单码本，扩散解码 + 文本引导 | 摘要 |
| 2025-08-26 | VibeVoice（2508.19205） | 7.5 Hz 连续 tokenizer，next-token diffusion，90 分钟多说话人 | 论文 |
| 2025-09-10 | DSM（2509.08753） | delayed streams：同一框架做流式 ASR 与 TTS | 论文（部分） |
| 2025-09-22 | Qwen3-Omni（2509.17765） | AuT 从零 20M 小时、12.5 Hz；16 码本 + MTP；ConvNet Code2Wav；首包 234 ms | 论文 + config |
| 2025-09（GitHub）/ 2025-12-29（arXiv） | MiMo-Audio（2512.23808） | 1.2B tokenizer、100M+ 小时、patch 6.25 Hz、few-shot 涌现 | 论文 + config；GitHub 发布时间据 Marktechpost 推文为 2025-09，未直接核实 |
| 2025-10-01 | FlexiCodec（2510.00981，ICLR 2026） | 动态帧率 3–12.5 Hz | 摘要 |
| 2025-10-17 | LongCat-Audio-Codec（2510.15227） | 16.67 Hz，语义 + AGRVQ 声学，0.43–0.87 kbps | 论文 |
| 2025-10-19 | U-Codec（2510.16718） | 5 Hz 超低帧率 codec | 标题 |
| 2025-10-31 | LongCat-Flash-Omni（2511.00279） | 560B omni；音频编码器约 600M（80 ms 帧）；输出 4 码本 16.67 Hz | 论文 |
| 2025-11 | Ming-UniAudio（2511.05516） | 连续统一 tokenizer MingTok-Audio，理解、生成、编辑一体 | 摘要 + 部分正文 |
| 2025-11-13 | Music Flamingo（2511.10289） | 音乐理解 | 标题 |
| 2025-11-19 | Step-Audio-R1（2511.15848） | MGRD：让音频推理链落到声学证据上；Qwen2.5-32B 骨干 | 论文（部分） |
| 2025-12-23 | Fun-Audio-Chat（2512.20156） | 双分辨率 5 Hz / 25 Hz；Core-Cocktail 防遗忘 | 论文（部分） |
| 2026-01-07 | IndexTTS 2.5（2601.03888） | 语义 codec 50 → 25 Hz | 摘要 |
| 2026-01-22 | Qwen3-TTS（2601.15621） | 25 Hz 单码本与 12.5 Hz 16 码本两套 tokenizer；首包 97 ms | 论文 |
| 2026-01-26 | VibeVoice-ASR（2601.18184） | 7.5 Hz 连续 latent，60 分钟单遍 ASR + 说话人 + 时间戳 | 论文（部分） |
| 2026-01-29 | Qwen3-ASR（2601.21337） | AuT 300M/180M、40M 小时伪标注、动态窗口 1–8 s | 搜索摘要 + 论文 |
| 2026-02-10 | MOSS-Audio-Tokenizer / CAT（2602.10934） | 1.6B 纯因果 Transformer，3M 小时，不用教师 | 论文（部分） |
| 2026-02 | Voxtral Realtime（2602.11298） | 基于 DSM 的原生流式 ASR，因果编码器，480 ms 追平 Whisper | 论文（部分） |
| 2026-02 | DashengTokenizer（2602.23765） | 冻结语义特征 + 注入声学，单层连续 | 摘要 |
| 2026-03-09 | Fish Audio S2（2603.08823） | 指令可控 TTS，SGLang 推理，首音 < 100 ms | 摘要 |
| 2026-03-18 | MOSS-TTS（2603.18090） | 同一 tokenizer 下比较 delay pattern 与 local transformer | 论文（部分） |
| 2026-03-29 | LongCat-Next（2603.27538） | DiNA：各模态共享离散空间的原生 AR | 摘要 |
| 2026-04-14 | Audio Flamingo Next（2604.10905） | RoTE（按时间戳的 RoPE），30 分钟音频，Temporal Audio CoT | 论文（部分） |
| 2026-04-17 | Qwen3.5-Omni（2604.15804） | AuT 6.25 Hz / 40M 小时；ARIA；10 小时音频 / 256K；Hybrid Attention MoE | 论文 |
| 2026-04-28 | Step-Audio-R1.5（2604.25719） | 音频推理后续 | 标题 |
| 2026-05-22 | StepAudio 2.5（2605.23463） | 统一 ASR/TTS/实时对话，以 RLHF 为后训练主轴 | 摘要 |
| 2026-05-29 | UniAudio-Token（2605.31521） | 语义 tokenizer 扩到通用音频感知 | 标题 |
| 2026-06-01 | MOSS-Audio（2606.01802） | 12.5 Hz 编码器 + DeepStack + 时间标记 | 摘要 |
| 2026-06-05 | VoxCPM2（2606.06928） | 层级扩散-自回归，AudioVAE 16k → 48k，2B / 2M 小时 | 摘要 |
| 2026-06-15 | Probing Low Frame Rate Degradation（2606.16969） | 分析低帧率 codec 的退化 | 标题 |
| 2026-07-13 | Qwen-Audio-VAE（2607.11738） | 5M 小时通用音频连续 VAE，32 分钟音频编码 541 ms | 摘要 |
| 2026-07-29 | Qwen-Audio-3.0-Gen-Preview（2607.27011） | 48 kHz 立体声 → 25 Hz VAE latent，DiT 生成混合场景 | 摘要 |
| 2026-09-07 | Qwen-Audio-3.0-ASR（2609.07549） | MoE LLM-ASR，数千万小时，30 语种 + 16 种方言 | 摘要 |
| 2026-09-11 | StepAudio 3 Gen（2609.12945） | 12.5 Hz、16×2048 RVQ；AR 出第 1 层 + 轻量因果 Transformer 补 15 层；离散 AR 对比 DiT 连续生成 | 摘要 |
| 2026-09-12 | StepAudio 3 Realtime（2609.14005） | Think-While-Speaking，全双工 | 摘要 |
| 2026-10-01 | Q-SPT（2610.01492） | learnable query 压缩的低帧率双流 tokenizer | 标题 |

趋势小结（我的解读）：
1. 理解侧的进 LLM 帧率持续下降：50 → 25 → 12.5 → 6.25 Hz。编码器从「借 Whisper」转向「从零在千万小时级有监督数据上训 AED」（AuT）。
2. 生成侧收敛到「12.5 Hz、1 个语义码本 + N 层 RVQ、骨干出第 0 层、小 depth 模块补剩余」：Qwen3-Omni、Qwen3-TTS、StepAudio 3 Gen、MOSS-TTS-Local。另一支走连续 latent + 扩散头：VibeVoice、VoxCPM2、Qwen-Audio-3.0-Gen。离散与连续之争到 2026-09 仍未定论。
3. tokenizer 走向「大参数、端到端、不依赖 SSL 教师」：MiMo 1.2B、MOSS 1.6B。

## 9. 待确认 / 没查到的点

- Qwen2.5-Omni 的 qwen-tts-tokenizer 帧率：论文未写。config 中 `token2wav.dit_config.num_embeds=8193`（推测码本 8192）、`repeats=2`、BigVGAN 上采样乘积 240、`position_id_per_seconds=25`；Qwen3-TTS 论文说其 25 Hz tokenizer 沿用 Qwen2.5-Omni 的 block-wise flow matching。帧率是否为 25 Hz，未核实。
- CosyVoice 1 的 token rate（社区普遍说 50 Hz）：所下载版本的论文正文中没找到，未核实。
- Qwen3-Omni Code2Wav 输出采样率是否为 24 kHz：由上采样乘积 1920 × 12.5 推得，config 里未直接写，未核实。
- Qwen3-Omni AuT 的 decoder 规模与训练目标细节、为何 1 s chunk 出 13 个 token 而不是 12.5：代码可见，论文未解释。
- Moshi Depth Transformer 的参数量：论文只给层数和维度，未核实。
- Kimi-Audio 所用 GLM-4-Voice tokenizer 的码本大小：由 175 bps 推得 16384，GLM-4-Voice 论文正文未直接写，未核实。
- MiMo-Audio 首发时间：arXiv 2025-12-29；GitHub/HF 发布据二手报道为 2025-09，未直接核实。
- Step-Audio 2 自研音频编码器的结构与参数：论文未给，未核实。
- Gemma 3n / Gemma 4（2607.02770）的音频编码器（USM 系）：未读。
- 2026 年多篇报告（StepAudio 2.5/3、Qwen-Audio-3.0 系列、MOSS-Audio、VoxCPM2、Fish Audio S2、LongCat-Next、UniAudio-Token、Q-SPT 等）只读了摘要或标题，写文章前需逐篇补读正文。
- Sesame CSM（Mimi + backbone + depth decoder）、Orpheus（SNAC）、Dia、Higgs Audio v2、Kyutai TTS 等开源模型没有论文，只能引 GitHub / model card，未核实。
- HuBERT 掩码预测损失的精确公式需回原文 §III 核对（本次只摘了聚类细节）。
- 本次 WebSearch 额度在调研中途用尽，之后改用 arXiv API（export.arxiv.org）检索标题和摘要。中文社区的二手解读没有覆盖，也不需要。
