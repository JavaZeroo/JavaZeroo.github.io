# 视频理解（Video Understanding）

> 调研日期 2026-10-02。一手资料本地缓存在 scratchpad `video/`（arXiv HTML 转文本、abs 页、HF 代码）。
> 代码版本：huggingface/transformers main @ `35924ec379eec682bbdca219886e16eff4df8b09`（2026-10-02）；QwenLM/Qwen3-VL @ `96588727e44c78b25ba03ea03b8e12f7e64fd0da`（2026-01-30，含 `qwen-vl-utils`）；pytorch/torchcodec @ `9d71eff786c7878652a04347a2956ab917a720f4`（2026-10-01）；transformers v4.51.0 作为旧实现对照。
> 本次 WebSearch 配额在调研中途耗尽，后半程只用 WebFetch / curl 读一手页面。凡是只在搜索摘要里见到、没打开原文的说法，都标了「未核实」。

## 0. 这一块回答 LLM 开发者的什么问题

熟悉 LLM 的开发者看视频模型，最先卡住的是这几件事：

1. **一段视频进模型变成多少 token？** 帧怎么采（固定帧数、固定 fps、动态 fps），每帧多大分辨率，时间维是否在 patch embedding 就合并（Qwen2-VL 的 temporal patch size 2），合并器再压多少。这决定了上下文能装几分钟视频、prefill 要算多少。
2. **模型怎么知道「第几秒」？** 文本的 1D 位置不够用：帧序号、绝对时间对齐的 MRoPE、文本时间戳（`<3.0 seconds>`）、TMRoPE（音视频对齐）各自的问题与取舍；RoPE 频率分给时间轴的方式（chunked vs interleaved）对长视频的影响。
3. **长视频装不下怎么办？** 两条路：压 token（池化、重采样、合并、剪枝、KV 稀疏化），或者扩上下文（长上下文迁移、序列并行、YaRN 外推）。各自丢掉了什么、省了多少。
4. **流式视频怎么做？** 视频没有结尾，模型要决定何时开口、记住什么、KV cache 怎么不随时间线性涨爆。
5. **时序定位（temporal grounding）怎么输出、怎么训、怎么评？** 时间戳是文本还是特殊 token，IoU 奖励怎么设计。
6. **benchmark 分数怎么读？** 单帧偏置、文本先验、多选题虚高、评测帧数与字幕设置不一致。
7. **系统开销在哪？** 视频解码与预处理、ViT 编码、LLM prefill 三段谁是瓶颈；EPD（encode-prefill-decode）分离。

这一块是「把 LLM 的 token 账本、位置编码、KV 账本、并行与 serving 知识迁移到时间维」，大量概念可以直接复用站内 llm 专栏。

---

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 帧采样与 token 预算

| 机制 | 说明 | 代表工作（出处） |
|---|---|---|
| 固定帧数均匀采样（uniform N frames） | 无论视频多长都取 N 帧；长视频等价于「快放」 | LLaVA-OneVision 每视频最多 32 帧、每帧 196 token（[2408.03326](https://arxiv.org/abs/2408.03326) 附录训练细节：「2×2 bilinear interpolation, resulting in 196 tokens per frame. We sample up to 32 frames」） |
| 固定 fps 采样 + 上限回退 | 按 fps 采，超过最大帧数再均匀 | Qwen2-VL 2 fps（[2409.12191](https://arxiv.org/abs/2409.12191) §2.1）；VideoLLaMA3 1 fps、超 180 帧均匀（[2501.13106](https://arxiv.org/abs/2501.13106) §3.3） |
| fps vs uniform 的消融 | fps 采样在训练和推理都优于 uniform；8–32 tokens/frame 最优区间 | Apollo（[2412.10360](https://arxiv.org/abs/2412.10360) §4.1，Fig. 4） |
| 动态 fps（训练时） | 训练时采不同 fps，配合绝对时间编码学习「速度」 | Qwen2.5-VL（[2502.13923](https://arxiv.org/abs/2502.13923) §2.1.2） |
| 动态帧-分辨率联合采样 | 总 token 预算固定，按时长在「帧数 × 每帧分辨率档位」间取舍 | Seed1.5-VL：默认 1 fps、细粒度任务 2 fps、计数/运动 5 fps；每视频 81,920 token；每帧档位 {640, 512, 384, 256, 160, 128}；最低档仍超预算则均匀抽帧（[2505.07062](https://arxiv.org/abs/2505.07062) §2.2） |
| 每帧 token 上限 + 总像素预算 | `qwen-vl-utils` 的 `smart_nframes` + `smart_resize`；HF processor 实现不完全一致 | Qwen3-VL 仓库 `qwen-vl-utils/src/qwen_vl_utils/vision_process.py`；transformers `video_processing_qwen3_vl.py` |
| SlowFast 两路 | 慢帧多 token、快帧少 token，交错排列 | SlowFast-LLaVA（[2407.15841](https://arxiv.org/abs/2407.15841)，training-free）；LLaVA-Video SlowFast（[2410.02713](https://arxiv.org/abs/2410.02713) §3 与附录 A.2，有 token 数公式）；SF-LLaVA-1.5（[2503.18943](https://arxiv.org/abs/2503.18943)）；Keye-VL 1.5 按 patch 相似度 >95% 判快帧、快帧预算为慢帧 30%、总预算约 75,000 token（[2509.01563](https://arxiv.org/abs/2509.01563) §2.2） |
| API 侧的 tokens/秒 | Gemini：默认 1 fps；Gemini 3 每帧 70 token（high 280），音频 25 token/s | Gemini API 文档 [video-understanding](https://ai.google.dev/gemini-api/docs/video-understanding)、[media-resolution](https://ai.google.dev/gemini-api/docs/media-resolution)（2026-10-02 读取） |
| 查询相关的选帧 | 用小模型或注意力分数选帧 | Q-Frame（[2506.22139](https://arxiv.org/abs/2506.22139)）；DAFS（[2607.15689](https://arxiv.org/abs/2607.15689)，2026-07，2B 选帧器、DP 分配帧数与每帧 token） |
| 「按需看」的 agentic 采样 | 模型先推理、再请求片段/转写，不按固定 fps 全量抽帧 | Gemini API `processing: "agentic"`（文档称「Up to 88% more token-efficient」，适用 3.8 Flash / 3.7 Flash / 3.6 Flash / 3.5 Flash Lite，上线日期未核实）；Deep Video Discovery（[2505.18079](https://arxiv.org/abs/2505.18079)）；FrameThinker（[2509.24304](https://arxiv.org/abs/2509.24304)）；VITAL（[2508.04416](https://arxiv.org/abs/2508.04416)） |

### 1.2 时间维 patch 与时间维压缩（在编码器内部）

| 机制 | 说明 | 代表工作 |
|---|---|---|
| 3D conv tube（temporal patch size 2） | patch embedding 的卷积核是 `[2, 14, 14]`（或 `[2,16,16]`），两帧拼成一个 tube；图片复制成两帧 | Qwen2-VL「3D convolutions with a depth of two」「each image is treated as two identical frames」（[2409.12191](https://arxiv.org/abs/2409.12191) §2.1）；GLM-4.1V/4.5V 同样 2× 时间下采样（[2507.01006](https://arxiv.org/abs/2507.01006) §2）；Nemotron 3 Nano Omni 的 Conv3D「compresses every two frames into one」（[2604.24954](https://arxiv.org/abs/2604.24954)） |
| ViT 注意力按时间片切段 | Qwen2-VL 系：每个 temporal patch 的 `h*w` 个 token 自成一个变长注意力段，ViT 内没有跨 temporal patch 的注意力 | transformers `vision_utils.py::get_vision_cu_seqlens`（`merge_temporal=False`：「each frame is its own attention segment … the qwen2_vl / glm4v convention」） |
| 多帧联合注意力 + 时间池化 | 4 帧打成一个时空块在 ViT 内联合注意力，合并器前对时间取平均，4× 时间压缩 | Kimi K2.5 MoonViT-3D（[2602.02276](https://arxiv.org/abs/2602.02276) §4.2）；transformers `kimi_k25`：`temporal_patch_size = 4`、`merge_temporal=True`、`merge_type = sd2_tpool`；Kimi K3 MoonViT-V2 沿用（站内 K3 第 6 篇已讲） |
| 时间平均池化（connector 侧） | 帧分组、组内 token 取平均 | NVILA「temporal averaging」4×/8×：256 帧 × 8× 压缩仍为 8,192 token，Video-MME 64.0（[2412.04468](https://arxiv.org/abs/2412.04468) §2.1.2 Table 2） |
| 3D Resampler | Perceiver 式 learnable query 同时压时空：6 帧 448² → 64 token（96×） | MiniCPM-V 4.5（[2509.18154](https://arxiv.org/abs/2509.18154) §2.1.1） |
| Mamba 时间编码器 + 池化 | 图像编码器与 LLM 之间加 Mamba 时序编码器，再做时空池化 | STORM（[2503.04130](https://arxiv.org/abs/2503.04130)） |

### 1.3 时间编码（位置编码 + 文本时间戳）

| 机制 | 说明 | 代表工作 |
|---|---|---|
| M-RoPE（帧序号） | 位置拆成 (t, h, w) 三分量；视频每帧 t 递增 1；`mrope_section = [16, 24, 24]`（chunked） | Qwen2-VL（[2409.12191](https://arxiv.org/abs/2409.12191) §2.1；HF config） |
| 绝对时间对齐 MRoPE | 时间 ID 间隔 = `tokens_per_second × second_per_grid_t`；`tokens_per_second = 2` | Qwen2.5-VL（[2502.13923](https://arxiv.org/abs/2502.13923) §2.1.3；`modeling_qwen2_5_vl.py::get_rope_index` docstring：`interval = tokens_per_second * temporal_patch_size / fps`） |
| TMRoPE / TM-RoPE（音视频对齐） | 音频与视频按绝对时间对齐：Qwen2.5-Omni 1 ID = 40 ms、2 秒切块交错；Qwen3-Omni 1 ID = 80 ms、去掉 2 秒固定切块、`[24,20,20]` interleaved；Qwen3.5-Omni 1 ID = 160 ms 且叠加文本时间戳 | [2503.20215](https://arxiv.org/abs/2503.20215) §2.2；[2509.17765](https://arxiv.org/abs/2509.17765)「Video and Multimodal Position Embedding (TM-RoPE)」；[2604.15804](https://arxiv.org/abs/2604.15804)「Audio-visual Timestamp」 |
| 文本时间戳（textual timestamps） | 每个 temporal patch 前插 `<3.0 seconds>`，训练时混用秒与 HH:MM:SS | Qwen3-VL（[2511.21631](https://arxiv.org/abs/2511.21631) §2.3，引 TimeMarker [2411.18211](https://arxiv.org/abs/2411.18211)）；Seed1.5-VL `[1.5 second]`；GLM-4.1V「time index token after each frame」；VideoLLaMA3 `Time: xxs`；Kimi K2.5 代码里是 `HH:MM:SS.mmm`（只在代码可见：`processing_kimi_k25.py`） |
| 频率分配：interleaved | t/h/w 轮流分配频率，每个轴都覆盖高低频 | MRoPE-I（[2510.23095](https://arxiv.org/abs/2510.23095)，ICLR 2026）；Qwen3-VL 采用（`mrope_interleaved: true`，`mrope_section [24,20,20]`） |
| 频率分配：低频给时间 | LTA + 对角布局 + 可调时间间隔 δ | VideoRoPE（[2502.05173](https://arxiv.org/abs/2502.05173)，ICML 2025）；HoPE（[2505.20444](https://arxiv.org/abs/2505.20444)） |
| 视觉 token 位置小步长 | 视觉 token 用更小的可变位置增量，延缓位置溢出 | V2PE（[2412.09616](https://arxiv.org/abs/2412.09616)），InternVL3 采用（[2504.10479](https://arxiv.org/abs/2504.10479) 摘要） |

### 1.4 长视频 token 压缩

按「在流水线哪一段动手」组织（这个分法与 2026-09 的综述 [2609.10355](https://arxiv.org/abs/2609.10355) 的四段式一致：frame sampling / modality encoding / connector-level token reduction / LLM prefill & decoding）：

| 阶段 | 方法 | 机制与数字 |
|---|---|---|
| 进 ViT 前（像素/码流） | VideoLLaMA3 DiffFP | 相邻帧像素空间 patch 的 1-norm 距离 < 0.1 则删（[2501.13106](https://arxiv.org/abs/2501.13106) §2.2） |
| | EVS | 每个空间位置算相邻 tubelet 余弦相异度，全局保留最不相似的 token，首个 tubelet 全留；TTFT 最多降 4×（[2510.14624](https://arxiv.org/abs/2510.14624)）；Nemotron 3 Nano Omni 512 帧：141k → 75k（Conv3D）→ 42k（+EVS q=0.5）（[2604.24954](https://arxiv.org/abs/2604.24954)） |
| | CodecSight | 用码流里的 motion vector、残差、I/P 帧类型在 ViT 前剪 patch、在 prefill 选择性刷新 KV（[2604.06036](https://arxiv.org/abs/2604.06036)，2026-04） |
| ViT 内 | 3D conv、4 帧时间池化 | 见 1.2 |
| connector | 平均池化 / bilinear | LLaVA-NeXT-Video、PLLaVA（[2404.16994](https://arxiv.org/abs/2404.16994)）、LLaVA-OneVision 196 token/帧 |
| | Perceiver Resampler | Apollo 消融里优于池化（[2412.10360](https://arxiv.org/abs/2412.10360) Table 1） |
| | 2 token/帧 | LLaMA-VID：context token（随指令）+ content token（[2311.17043](https://arxiv.org/abs/2311.17043)） |
| | ToMe 式合并 | ToMe（[2210.09461](https://arxiv.org/abs/2210.09461)）；Chat-UniVi（[2311.08046](https://arxiv.org/abs/2311.08046)）；InternVideo2.5 HiCo：8 帧 clip → 128 token（≈16 token/帧），NIAH 召回到 3,000 帧、可处理 10,000+ 帧（[2501.12386](https://arxiv.org/abs/2501.12386) §3.1, §3.5, §4.1） |
| | query 相关 + DINOv2 去重 | LongVU（[2410.17434](https://arxiv.org/abs/2410.17434)） |
| | 重建式压缩 | Video-XL-Pro ReCoT（[2503.18478](https://arxiv.org/abs/2503.18478)） |
| LLM 内（prefill） | FastV | 第 2 层后按注意力删一半视觉 token（[2403.06764](https://arxiv.org/abs/2403.06764)） |
| | DyCoke / PruneVid / FastVID | DyCoke 跨帧合并 + 动态 KV 剪枝（[2411.15024](https://arxiv.org/abs/2411.15024)）；PruneVid 删 80%+（[2412.16117](https://arxiv.org/abs/2412.16117)）；FastVID 在 LLaVA-OneVision-7B 删 90.3% token、FLOPs 到 8.3%、prefill 7.1×、保 98.0% 精度（[2503.11187](https://arxiv.org/abs/2503.11187)） |
| | VideoLLM-MoD | Mixture-of-Depths：每层让 ~80% 视觉 token 跳过计算（[2408.16730](https://arxiv.org/abs/2408.16730)） |
| | VisionZip | 图像侧先例（[2412.04467](https://arxiv.org/abs/2412.04467)） |
| KV 侧 | Video-XL VST | 每个区间插 Visual Summarization Token，用其 KV 概括区间；16× 压缩损失小（[2409.14485](https://arxiv.org/abs/2409.14485)） |
| | Video-XL-2 | chunk 内全注意力、chunk 间稀疏；解码时按相关性重载 dense/sparse KV；单 A100 处理 10,000+ 帧（[2506.19225](https://arxiv.org/abs/2506.19225)） |

### 1.5 长视频上下文工程

| 机制 | 代表工作 |
|---|---|
| 长上下文迁移：先把 LLM 文本上下文拉长，再只用图像数据对齐，推理时把视频当「很长的图」 | LongVA：UniRes 每帧 144 token，2000 帧 / 200K+ token 的 V-NIAH（[2406.16852](https://arxiv.org/abs/2406.16852) §3, 附录 B） |
| 多模态序列并行 MM-SP | LongVILA：两阶段切分（先按帧切给 ViT，再按 token 切给 LLM）、2D-attention（节点内 All2All + 节点间 P2P）；比 ring-style SP 快 2.1–5.7×，比 Megatron CP+TP 快 1.1–1.4×；256 GPU 上 ~2M 上下文；2048 帧训练、6000 帧 NIAH 99.8%（[2408.10188](https://arxiv.org/abs/2408.10188) §4.1–4.2, §5.1.1） |
| 长视频 RL 的序列并行 | LongVILA-R1 / Long-RL 的 MR-SP：SP + vLLM rollout + 缓存视频 embedding，RL 训练提速 2.1×，单视频 8,192 帧（[2507.07966](https://arxiv.org/abs/2507.07966)） |
| 长上下文分阶段 + YaRN 外推 | Qwen3-VL：S1 8K / S2 32K / S3 262,144；视频 NIAH 1 fps 30 分钟（256K）100%，YaRN 外推到 1M（约 2 小时）99.5%（[2511.21631](https://arxiv.org/abs/2511.21631) §3.1, §5.12.3） |
| 长上下文后训练 | Eagle 2.5：Automatic Degrade Sampling、Image Area Preservation，8B 512 帧 Video-MME 72.4（[2504.15271](https://arxiv.org/abs/2504.15271)） |
| 训练系统里的视觉负载均衡 | Kimi K2.5 Decoupled Encoder Process（多模态训练效率达纯文本 90%）（[2602.02276](https://arxiv.org/abs/2602.02276) §4.5.1）；K3 动态上下文并行切大图/长视频、ViT 塞进流水线气泡（站内 K3 第 7、8 篇） |

### 1.6 流式视频理解

| 机制 | 代表工作 |
|---|---|
| Streaming EOS：在帧 token 上学「此刻不说话」 | VideoLLM-online LIVE（[2406.11816](https://arxiv.org/abs/2406.11816) §3.1 Eq. 5；2 fps，每帧 1 或 1+3×3=10 token；A100 >10 FPS、5 分钟视频显存 <20 GB） |
| 视频-文本 duet 交互格式 | MMDuet（[2411.17991](https://arxiv.org/abs/2411.17991)） |
| 感知/决策/回答解耦、异步 | Dispider（[2501.03218](https://arxiv.org/abs/2501.03218)） |
| 记忆机制 | Flash-VStream（[2406.08085](https://arxiv.org/abs/2406.08085)）；StreamBridge round-decayed 压缩 + 独立激活模型（[2505.05467](https://arxiv.org/abs/2505.05467)） |
| ASR 词与帧按时间戳密集交错预训练 | LiveCC（[2504.16030](https://arxiv.org/abs/2504.16030)，Live-CC-5M） |
| 流式 token 丢弃 | TimeChat-Online DTD：删 82.8% 视频 token、StreamingBench 保 98%（[2504.17343](https://arxiv.org/abs/2504.17343)）；StreamingTOM：4-bit 在线量化记忆，KV 压缩 15.7×（[2510.18269](https://arxiv.org/abs/2510.18269)） |
| KV 检索与有界缓存 | ReKV：滑窗注意力 + KV 存 RAM/盘 + 按问题检索（[2503.00540](https://arxiv.org/abs/2503.00540)）；InfiniPot-V：长度无关的显存上限，峰值显存降 94%（[2506.15745](https://arxiv.org/abs/2506.15745)） |
| attention sink + 窗口 + 连续 RoPE | StreamingVLM：sink（文本）+ 最近 512 文本 token + 最近 16 秒视觉 token；淘汰后位置平移保持连续；训练用 24 秒 chunk、12 秒重叠的全注意力 SFT；H100 上 8 FPS；Inf-Streams-Eval（平均 2.12 小时）对 GPT-4o mini 胜率 66.18%（[2510.09608](https://arxiv.org/abs/2510.09608) §2.1–2.2，ICLR 2026） |
| 系统级流水 | ViCoStream：chunk 执行 + CUDA stream 重叠 + 有界视觉注意力，Qwen2.5-VL A100 上 134 FPS、TTFT <50 ms（[2606.19849](https://arxiv.org/abs/2606.19849)，2026-06） |
| 流式 benchmark | StreamingBench（[2411.03628](https://arxiv.org/abs/2411.03628)：18 任务、900 视频、4,500 QA）；OVO-Bench（[2501.05510](https://arxiv.org/abs/2501.05510)：backward / real-time / forward active responding，12 任务、644 视频）；ESTP-Bench（[2510.14560](https://arxiv.org/abs/2510.14560)） |

### 1.7 视频时序定位（temporal grounding）

| 机制 | 代表工作 |
|---|---|
| 时间戳感知帧编码 + 滑动 Q-Former | TimeChat（[2312.02051](https://arxiv.org/abs/2312.02051)） |
| 相对帧号输出：固定 100 帧，边界写成 `from 05 to 23` | VTimeLLM（[2311.18445](https://arxiv.org/abs/2311.18445) §3：「ranging from 00 to 99」） |
| 时间戳/分数/文本分开编码与解码头 | TRACE causal event modeling（[2410.05643](https://arxiv.org/abs/2410.05643)） |
| 时间分隔 token | TimeMarker（[2411.18211](https://arxiv.org/abs/2411.18211)） |
| RL：IoU 作可验证奖励 | Time-R1（v1 标题为 TimeZero，同一 arXiv 号 [2503.13377](https://arxiv.org/abs/2503.13377)；tIoU 奖励）；VideoChat-R1（[2504.06958](https://arxiv.org/abs/2504.06958)，grounding +31.8）；Video-OPD（on-policy distillation 替代 GRPO，[2602.02994](https://arxiv.org/abs/2602.02994)）；ArrowGEV（正反向视频，[2601.06559](https://arxiv.org/abs/2601.06559)）；TimeLens2（时间 Wasserstein 奖励，[2607.17423](https://arxiv.org/abs/2607.17423)） |
| 数据与评测质量 | TimeLens：重标三个常用 VTG benchmark，模型排名大幅变化（[2512.14698](https://arxiv.org/abs/2512.14698)，CVPR 2026）；TimeScope 任务导向定位（[2509.26360](https://arxiv.org/abs/2509.26360)） |
| 大模型原生能力 | Qwen2.5-VL-72B Charades-STA mIoU 50.9（[2502.13923](https://arxiv.org/abs/2502.13923) §3.3.4）；Qwen3-VL 评测时 Charades-STA 用 4 fps（[2511.21631](https://arxiv.org/abs/2511.21631) §5.9） |

### 1.8 Benchmark

| benchmark | 规模与时长 | 测什么 | 出处 |
|---|---|---|---|
| Video-MME | 900 视频、254 小时、2,700 QA；short <2 min、medium 4–15 min、long 30–60 min；带字幕/不带字幕两个设定 | 综合 | [2405.21075](https://arxiv.org/abs/2405.21075) |
| MLVU | 3 分钟到 2 小时以上，平均约 15 分钟；多任务（含计数、排序、摘要） | 长视频 | [2406.04264](https://arxiv.org/abs/2406.04264) |
| LongVideoBench | 3,763 视频（≤1 小时，带字幕）、6,678 多选题、17 类；referring reasoning | 长视频 + 交错字幕 | [2407.15754](https://arxiv.org/abs/2407.15754) |
| MVBench | 20 个「单帧不能解」的时序任务，static-to-dynamic 自动构造 | 短视频时序 | [2311.17005](https://arxiv.org/abs/2311.17005) |
| TempCompass | 构造「静态内容相同、时间属性不同」的冲突视频（速度、方向…） | 时间感知 | [2403.00476](https://arxiv.org/abs/2403.00476) |
| LVBench | 103 视频、117 小时，平均 4,101 秒 | 超长视频 | [2406.08035](https://arxiv.org/abs/2406.08035) |
| Video-MMMU | 300 专业视频、900 题，Δknowledge 指标 | 从视频学知识 | [2501.13826](https://arxiv.org/abs/2501.13826) |
| TOMATO | 1,484 题；Multi-Frame Gain、Frame Order Sensitivity 等原则 | 真·时序推理 | [2410.23266](https://arxiv.org/abs/2410.23266) |
| VideoEval-Pro | 开放式短答，指出 MCQ 虚高与先验 | 长视频（去偏） | [2505.14640](https://arxiv.org/abs/2505.14640) |
| HourVideo、VSI-Bench、MMVU、Video-Holmes、MINERVA、VideoReasonBench | 小时级 egocentric / 空间 / 专业 / 推理 | 见 abs | [2411.04998](https://arxiv.org/abs/2411.04998)、[2412.14171](https://arxiv.org/abs/2412.14171)、[2501.12380](https://arxiv.org/abs/2501.12380)、[2505.21374](https://arxiv.org/abs/2505.21374)、[2505.00681](https://arxiv.org/abs/2505.00681)、[2505.23359](https://arxiv.org/abs/2505.23359) |

### 1.9 视频推理与 RL

- Video-R1 T-GRPO：有序帧与打乱帧各采一组回答，有序组正确率 ≥ 打乱组时给正确回答加 α=0.3（[2503.21776](https://arxiv.org/abs/2503.21776) §3.2 Eq. 1–2）。训练时最多 16 帧、每帧 128×28×28 像素。
- VideoChat-R1（[2504.06958](https://arxiv.org/abs/2504.06958)）、Video-RTS（[2507.06485](https://arxiv.org/abs/2507.06485)）、LongVILA-R1（[2507.07966](https://arxiv.org/abs/2507.07966)）、TimeThink 步级时间过程奖励（[2607.05089](https://arxiv.org/abs/2607.05089)）。
- 「用视频思考」：模型调用取帧工具，多轮看视频——FrameThinker、VITAL、Deep Video Discovery、Gemini agentic 模式。

### 1.10 视频解码与预处理系统

- 解码库：`qwen-vl-utils` 后端优先级 torchcodec > decord > torchvision（`vision_process.py::get_video_reader_backend`）。
- torchcodec：`seek_mode="exact"` 建索引要扫全文件，`approximate` 读头部元数据更快但可能不精确；支持 NVDEC（`device="cuda"`），小分辨率时 PCIe 拷贝可能抵消收益（`examples/decoding/performance_tips.py`）。
- FlashCodec / UnifiedServe：「video decoding often dominates TTFT」，多数系统用 CPU 解码；单 A100 用满所有 NVDEC 引擎 2.8–4.4×、4 卡 5.7–9.1×（[2512.17574](https://arxiv.org/abs/2512.17574) §1–2.2）。
- CodecSight：InternVL3-14B / Qwen3-VL-32B 端到端延迟里传输最多 28%、视觉处理（预处理 + ViT）最多 31%、LLM prefill 最多 63%（[2604.06036](https://arxiv.org/abs/2604.06036) §2.2 Fig. 3）。
- vLLM：encoder cache；EPD 分离博客（2025-12-15，[vllm.ai/blog/2025-12-15-vllm-epd](https://vllm.ai/blog/2025-12-15-vllm-epd)，只测了图像负载）；长视频整段编码造成 prefill 前「dead time」的 issue [#22695](https://github.com/vllm-project/vllm/issues/22695)（2025-08-12，提议按 8–32 帧分块懒编码，已 closed as not planned）。
- MiMo-V2.5 推理优化报告提到 GPU 图像预处理、并行视频解码、多模态 cache 共享（[2607.13095](https://arxiv.org/abs/2607.13095)，摘要级，未见数字）。

---

## 2. 值得在文章里推导的东西

### 2.1 一段视频的 LLM token 数（Qwen 系 3D patch）

符号：视频时长 $D$ 秒，原始帧率 $f_0$，总帧数 $F = D f_0$；采样 fps $f_s$；temporal patch $\tau$（Qwen=2，Kimi K2.5=4）；空间 patch $p$（14 或 16）；空间合并 $m=2$。

**第 1 步：采几帧。** `smart_nframes`（`vision_process.py`）：

$$n_f = \Big\lfloor \min\big(\max(D f_s,\ n_{\min}),\ n_{\max},\ F\big) \Big\rfloor_{\tau}$$

$\lfloor\cdot\rfloor_\tau$ 表示向下取到 $\tau$ 的倍数；默认 $f_s=2$、$n_{\min}=4$、$n_{\max}=768$（`FPS`, `FPS_MIN_FRAMES`, `FPS_MAX_FRAMES`）。帧下标 `linspace(0, F-1, n_f).round()`。

**第 2 步：每帧多大。** `fetch_video` 里每帧像素上限

$$P_{\max} = \max\Big(\min\big(768\,(pm)^2,\ \tfrac{\text{total\_pixels}}{n_f}\cdot\tau\big),\ 1.05\,P_{\min}\Big),\quad \text{total\_pixels}=0.9\cdot \text{MODEL\_SEQ\_LEN}\cdot (pm)^2$$

然后 `smart_resize` 把 $H, W$ 缩放到 $pm$ 的整数倍且 $H'W' \le P_{\max}$。

**第 3 步：token 数。**

$$N_{\text{video}} = \frac{n_f}{\tau}\cdot\frac{H'}{pm}\cdot\frac{W'}{pm}$$

**推论（补）**：当「总像素」这条约束起作用时，$H'W' \approx \text{total\_pixels}\cdot\tau/n_f$，代回得

$$N_{\text{video}} \approx \frac{n_f}{\tau}\cdot\frac{\text{total\_pixels}\cdot \tau}{n_f (pm)^2} = 0.9\cdot\text{MODEL\_SEQ\_LEN}$$

即**视频 token 总数被钉在上下文的 90%，与时长无关**；视频越长每帧越糊。当每帧上限 $768$ 先起作用时，$N = 768\, n_f/\tau$，随时长线性涨。两段的分界：$n_f = 0.9\cdot \text{MODEL\_SEQ\_LEN}\cdot\tau/768$，默认 128K 时约 300 帧（2 fps 下 150 秒）。

**例（补）**：Qwen2.5-VL，1 分钟、2 fps、448×448：$n_f=120$，$N = 60\times16\times16 = 15{,}360$ token，即 256 token/秒。Qwen3-VL（$p=16$）在 512×512 下数字相同。

**每秒 token 数的一般式**：$r = \frac{f_s}{\tau}\cdot\frac{H'W'}{(pm)^2}$。这把「fps」「temporal patch」「分辨率」三个旋钮放在一个式子里，后面所有压缩方法都可以写成对 $r$ 的某一项打折。

**实现差异（只在代码可见）**：transformers 的 `Qwen3VLVideoProcessor` 默认把 `size.longest_edge` 当作 $t\cdot h\cdot w$ 的总像素上限（`smart_resize` 里 `t_bar * h_bar * w_bar > max_pixels`），HF 发布的 `video_preprocessor_config.json` 设 `longest_edge = 25165824`，于是 $N_{\max} = 25165824/(\tau (pm)^2) = 25165824/2048 = 12{,}288$ token；它默认**不**做 `qwen-vl-utils` 那种每帧封顶，docstring 说「a short clip can cost almost as many tokens as a long video」，计划在 v5.22 默认改为 `cap_pixels_per_frame=True`（`video_processing_qwen3_vl.py` 第 49–60 行）。写文时要提醒读者：同一模型、两套预处理，token 数可以差很多。

### 2.2 Seed1.5-VL 的「帧 × 档位」预算分配

预算 $B = 81{,}920$，档位 $L \in \{640, 512, 384, 256, 160, 128\}$（[2505.07062](https://arxiv.org/abs/2505.07062) §2.2）。

- 选最大的 $L$ 使 $n_f L \le B$；
- 若 $n_f \cdot 128 > B$，回退为均匀抽 $\lfloor B/128\rfloor = 640$ 帧。

**补**：1 fps 下，$D \le 128$ 秒可以用 640 档；$D \le 640$ 秒（10.7 分钟）还能保持 1 fps；更长的视频开始牺牲时间密度。可画「时长 → (帧数, 每帧 token)」的分段曲线，与 2.1 的 Qwen 曲线对照。

### 2.3 SlowFast 的 token 公式（LLaVA-Video）

配置 $\mathcal{V} = (T, M, s, p)$：最多 $T$ 帧、每帧 $M$ token、每 $s$ 帧取一个慢帧，慢帧 $p\times p$ 池化、快帧 $2p\times2p$ 池化（[2410.02713](https://arxiv.org/abs/2410.02713) §3，附录 A.2）：

$$\#\text{tokens} = \Big\lfloor \frac{T}{s}\Big\rfloor \Big\lfloor\frac{M}{p^2}\Big\rfloor + \Big(T - \Big\lfloor\frac{T}{s}\Big\rfloor\Big)\Big\lfloor\frac{M}{4p^2}\Big\rfloor$$

**补**：$s=1$ 退化为普通池化；同样 ~10K token 预算，$(T{=}64, s{=}1, p{=}2)$ 得 11,648，$(T{=}110, s{=}3, p{=}2)$ 得 9,882——多看 70% 的帧，token 反而更少。论文 Table 8 的结论：「更多帧 + 更少 token/帧」在总 token 更少（18,590 vs 21,632）时也更好，但帧数到 440、每帧 64 token 时掉点。

### 2.4 Gemini 的「每秒 token」账

文档给：默认 1 fps；Gemini 2.5 每帧 258（low 66），音频 32 token/s；Gemini 3 每帧 70（high 280），音频 25 token/s。

$$r = f_s\cdot t_{\text{frame}} + r_{\text{audio}},\quad D_{\max} = C / r$$

注意：video-understanding 页对「默认档」的表述前后不一（一处说 default/high 是 258/帧，另一处说「default (low)」约 100 token/s）；Gemini 3 以 media-resolution 页的表为准（unspecified 视频 = 70/帧）。

**补**：1M 上下文、258+32=290 token/s → 约 57 分钟；66+32=98 token/s → 约 2.8 小时；Gemini 3 默认 70+25=95 token/s → 约 2.9 小时。与文档「1 hour (high) or 3 hours (low)」一致。这是给读者「API 视角」的最短推导，可作为文章开头的钩子。

### 2.5 时间位置 ID：从帧序号到绝对时间

**Qwen2.5-VL**（`get_rope_index` docstring 与 v4.51 实现）：第 $k$ 个 temporal patch 的时间 ID

$$t_k = \Big\lfloor k\cdot \text{tokens\_per\_second}\cdot \frac{\tau}{f_s}\Big\rfloor$$

`tokens_per_second = 2`（HF config `vision_config.tokens_per_second`），$\tau=2$，$f_s=2$ → 每个 temporal patch 间隔 2，即 **1 个时间 ID = 0.5 秒**，与 fps 无关。换 $f_s=1$ 间隔变 4。这让不同 fps 采样的视频在位置空间里「同一秒落在同一 ID」。

**问题推导（补，配 RoPE 波长）**：RoPE 第 $i$ 对维度的波长 $\lambda_i = 2\pi\, b^{2i/d}$（站内 positional-encoding refs 已推）。Qwen2/2.5-VL `mrope_section=[16,24,24]`、$d=128$、$b=10^6$，时间轴占 $i=0..15$：

- 最快 $\lambda_0 = 2\pi \approx 6.3$；最慢 $\lambda_{15} = 2\pi\cdot 10^{6\cdot 30/128} \approx 160$。
- 时间轴所有维度的波长都不超过 ~160 个 ID。按 0.5 秒/ID，**80 秒以上的时间差在时间轴上全部「转过一圈以上」**，没有任何一个时间维度单调可分。VideoRoPE 用同一算式取 $i=16$ 得 $2\pi\cdot 10^{6\cdot 32/128}\approx 198.7$，据此每 200 帧插一个干扰项构造 V-NIAH-D（[2502.05173](https://arxiv.org/abs/2502.05173) §3）。
- 一小时视频的时间 ID 跨度 $3600\times 2 = 7200$，Qwen3-VL 报告把这叫「excessively large and sparse temporal position ids」（[2511.21631](https://arxiv.org/abs/2511.21631) §2.3）。

**Interleaved 修复（补）**：Qwen3-VL `mrope_section=[24,20,20]`、`mrope_interleaved=True`、$b=5\times10^6$。按 `recomposition_frequencies`（`modeling_qwen3_vl.py`）：下标 $i \bmod 3 = 1$ 且 $i<60$ 归 H，$i\bmod 3=2$ 且 $i<60$ 归 W，其余（含 $i=60..63$）归 T，共 24/20/20。时间轴现在拿到最低频 $i=63$：$\lambda_{63}\approx 2.5\times10^7$。这就是 MRoPE-I 的「full frequency utilization」。

**Qwen3-VL 的做法变了**：`get_rope_index` 先把视频 `grid_thw` 按帧拆成 $t=1$ 的多个网格（「Separate video grid thw into multiple grids because timestamps are used to separate videos」），每个 temporal patch 前由 processor 插入 `<{t:.1f} seconds>` + `<|vision_start|>` … `<|vision_end|>`（`processing_qwen3_vl.py::replace_video_token`）。时间戳取 temporal patch 内首末帧时间的平均（`_calculate_timestamps`）。于是位置 ID 只随 token 排布递增，「绝对时间」改由文本承担。代价：每个 temporal patch 多几个文本 token。

**TMRoPE（音视频）**：Qwen2.5-Omni 每 40 ms 一个时间 ID，视频帧按真实时间换算 ID，视频与音频按 2 秒切块、块内先视觉后音频（[2503.20215](https://arxiv.org/abs/2503.20215) §2.2）；Qwen3-Omni 80 ms/ID、去掉固定 2 秒切块、t/h/w interleaved 24/20/20（[2509.17765](https://arxiv.org/abs/2509.17765)）；Qwen3.5-Omni 160 ms/ID，并因「excessively sparse indices」又加文本时间戳（[2604.15804](https://arxiv.org/abs/2604.15804)）。可推：音频 token 率 $1/0.04=25$、$12.5$、$6.25$ token/s，与位置 ID 速率一致——位置 ID 的「时间分辨率」其实就是音频编码器的帧率。

### 2.6 ViT 侧的计算量：按帧分段 vs 多帧联合

设每个 temporal patch 的 ViT token 数 $S = (H'/p)(W'/p)$，视频有 $n_f$ 帧。

- **Qwen2-VL 系**（`merge_temporal=False`）：注意力段数 $n_f/\tau$，每段长 $S$：注意力 FLOPs $\propto \frac{n_f}{\tau} S^2$。
- **Kimi K2.5**（`merge_temporal=True`，4 帧一块，块内每帧各自 patch 化）：段数 $n_f/4$，每段长 $4S$：$\propto \frac{n_f}{4}(4S)^2 = 4 n_f S^2$。
- **补**：同样帧数，K2.5 的 ViT 注意力项约为「逐帧注意力」的 4 倍、是 Qwen 式 tube（$\tau=2$，段长 $S$、段数 $n_f/2$）的 8 倍；换来的是 ViT 内跨帧交互和 4× 的 LLM 侧 token 压缩。线性项（MLP、投影）都 $\propto n_f S$（K2.5）或 $\propto n_f S/\tau$（Qwen tube，两帧在 patch embed 就合并了）。这一推导解释了「为什么 tube 合并是最便宜的时间压缩」。

### 2.7 LLM prefill 与 KV 账本

- prefill 注意力 FLOPs $\propto N^2$，线性层 $\propto N$；由 2.1，$N \propto f_s$，所以 fps 翻倍在长视频下注意力项近 4×。链接 llm 专栏 roofline / FlashAttention。
- **KV 账（补，按 Qwen2.5-VL-7B config）**：28 层、4 KV head、head_dim 128、bf16：每 token $2\times28\times4\times128\times2 = 57{,}344$ B。2 fps、448² 时 $r=256$ token/s → 14.7 MB/s → **1 小时 52.8 GB**。
- **StreamingVLM 有界窗口（补）**：16 秒视觉窗 + 512 文本 + sink，约 $16\times256+512 = 4{,}608$ token（未计 sink），按同一 config 约 264 MB，与时长无关。窗口大小来自论文 §2.1，是否基于 Qwen2.5-VL-7B 以论文为准（未核实具体 base 模型配置）。
- **连续 RoPE**：被逐出 token 后，把后续 token 的位置整体平移，使保留下来的位置保持连续、落在训练分布内（[2510.09608](https://arxiv.org/abs/2510.09608) §2.1）。可与 StreamingLLM 的 sink 推导并列。

### 2.8 Streaming EOS 目标（VideoLLM-online Eq. 5）

$$\mathcal{L}=\frac{1}{N}\sum_{j=1}^{N}\Big(-\,l_{j+1}\log P_j[\text{Txt}_{j+1}] \;-\; w\, f_j \log P_j[\text{EOS}]\Big)$$

$l_{j}$ 指示该位置是否是语言建模目标，$f_j$ 指示该帧位置「应保持沉默」；$w$ 是权重（[2406.11816](https://arxiv.org/abs/2406.11816) §3.1）。要点：把「什么时候说话」变成帧 token 上的一个分类，推理时帧 token 预测 EOS 就继续读下一帧。符号的准确定义写文前需对照原文核实（此处由 WebFetch 摘录，未逐字核对排版）。

### 2.9 时序定位的指标与奖励

- IoU：$\text{IoU} = \frac{|[t_s,t_e]\cap[t_s',t_e']|}{|[t_s,t_e]\cup[t_s',t_e']|}$；R@1, IoU=m 与 mIoU。
- Time-R1 tIoU 奖励（[2503.13377](https://arxiv.org/abs/2503.13377) Eq. 3–4）：

$$r_{\text{tIoU}} = \text{IoU}\cdot\Big(1-\frac{|t_s-t_s'|}{t}\Big)\Big(1-\frac{|t_e-t_e'|}{t}\Big)$$

  动机：GT 覆盖全片 [0,30] 时，任何覆盖 >30% 的预测 IoU 都 >0.3，[10,25] 得 0.5 被高估。
- T-GRPO（[2503.21776](https://arxiv.org/abs/2503.21776) Eq. 1–2）：$r_t = \alpha\,[p \ge \tilde p]$，只加到正确回答上，$\alpha=0.3$，打乱组大小为有序组一半。
- TimeLens2 的一维 $W_1$ 奖励：多段区间并集上均匀分布之间的 Wasserstein-1 距离，可处理预测与 GT 段数不同（[2607.17423](https://arxiv.org/abs/2607.17423)，摘要级）。

### 2.10 压缩率账本（统一口径）

压缩率 = 「原始 ViT patch 数」/「进 LLM 的 token 数」：

- MiniCPM-V 4.5：$6\times(448/14)^2/64 = 96$（与论文「96×」一致，补算）。
- Qwen 系：$\tau\cdot m^2 = 8$（2 帧 × 2×2 合并）。
- Kimi K2.5：$4\cdot m^2 = 16$。
- InternVideo2.5 HiCo：8 帧 → 128 token。
- NVILA：$T$ 帧 8× 时间平均 + 空间池化。
- EVS（Nemotron 3 Nano Omni 512 帧）：141k → 75k → 42k。
- FastVID：保留 9.7% token。

写文时用同一张表把「在哪一段压、压多少、靠什么判断冗余（像素差 / 特征相似 / 注意力 / query）」对齐。

### 2.11 解码代价（补，这是我的解读）

H.264/H.265 中 P/B 帧依赖参考帧，随机取一帧需要从前一个关键帧（GOP 起点）解到目标帧。设 GOP 长 $g$ 帧，采样间隔 $\Delta = f_0/f_s$ 帧：

- $\Delta < g$：几乎每个 GOP 都要从头解，解码帧数 $\approx F$，**降低 fps 几乎不省解码**；
- $\Delta \gg g$：解码帧数 $\approx n_f\cdot \bar g$（平均要解半个 GOP）。

例：30 fps 源、2 fps 采样，$\Delta=15$；常见 GOP 数十到数百帧（torchcodec 示例 `g=50`），落在第一种情况。这一段需要找一手资料（FFmpeg / NVDEC 文档）补出处，或用 torchcodec 在本地实测后写成 hands-on。

---

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 2 fps、3D conv 深度 2、图片复制成 2 帧、每视频 ≤16,384 token | Qwen2-VL 训练 | [2409.12191](https://arxiv.org/abs/2409.12191) §2.1 |
| 评测每视频最多 768 帧 | Qwen2-VL / Qwen2.5-VL | §3.2.6 / §3.3.4 |
| 视频 token ≤ 24,576 | Qwen2.5-VL 评测 | [2502.13923](https://arxiv.org/abs/2502.13923) §3.3.4 |
| `tokens_per_second = 2`、`mrope_section=[16,24,24]`、ViT 32 层 4 层全注意力（7/15/23/31）、窗口 112 | Qwen2.5-VL-7B config | HF `Qwen/Qwen2.5-VL-7B-Instruct/config.json` |
| Charades-STA mIoU 50.9；Video-MME w/o sub 73.3；LVBench 47.3；MLVU 74.6；LongVideoBench 60.7 | Qwen2.5-VL-72B | [2502.13923](https://arxiv.org/abs/2502.13923) §3.3.4 Table 8 |
| `FPS=2`、`FPS_MAX_FRAMES=768`、`VIDEO_MAX_TOKEN_NUM=768`/帧、总像素 = 0.9×MODEL_SEQ_LEN(128000)×factor² | `qwen-vl-utils` | `vision_process.py` 顶部常量 |
| HF Qwen3-VL 视频 `longest_edge=25165824` → ≤12,288 token（补算） | `Qwen3-VL-8B-Instruct/video_preprocessor_config.json` | HF |
| `patch_size=16`、`mrope_section=[24,20,20]` interleaved、`rope_theta=5e6`、`deepstack_visual_indexes=[8,16,24]` | Qwen3-VL-8B config | HF |
| 评测 ≤2,048 帧、视频 token ≤224K、每帧 ≤640 token（VideoMMMU/MMVU 768）、Charades 4 fps、其余 2 fps；对手帧数 Gemini 2.5 Pro 512 / GPT-5 256 / Claude Opus 4.1 100 | Qwen3-VL | [2511.21631](https://arxiv.org/abs/2511.21631) §5.9 |
| 视频 NIAH：30 分钟（256K）100%；YaRN 到 1M（~2 小时）99.5%；1 fps | Qwen3-VL-235B-A22B | §5.12.3 |
| 长上下文阶段：8,192 → 32,768 → 262,144；S3 100B token | Qwen3-VL | §3.1 |
| fps 采样优于 uniform；8–32 tokens/frame；2–4B 模型的设计结论对 7B 的 $R^2>0.9$ | Apollo | [2412.10360](https://arxiv.org/abs/2412.10360) §3, §4.1 |
| 81,920 token/视频；档位 {640…128}；1/2/5 fps | Seed1.5-VL | [2505.07062](https://arxiv.org/abs/2505.07062) §2.2 |
| 快帧判据 patch 相似度 >95%；快帧预算 30%；总预算 ~75,000 | Keye-VL 1.5 | [2509.01563](https://arxiv.org/abs/2509.01563) §2.2 |
| 6 帧 448² → 64 token（96×）；最多 1080 帧、最高 10 fps；Video-MME 推理时间为 Qwen2.5-VL-7B 的 8.7%、显存 46.7% | MiniCPM-V 4.5 | [2509.18154](https://arxiv.org/abs/2509.18154) §2.1.1, 摘要 |
| 4 帧一块、4× 时间压缩；长视频评测 2048 帧 @448、短视频 128 帧 @896；Video-MME（带字幕）87.4、LongVideoBench 79.8、LVBench 75.9 | Kimi K2.5 | [2602.02276](https://arxiv.org/abs/2602.02276) §4.2, §5, 附录 |
| 32 帧 × 196 token | LLaVA-OneVision | [2408.03326](https://arxiv.org/abs/2408.03326) |
| SigLIP 每帧 729 token，100 帧 = 67,600；72B 在 128×H100 上只能放 8 帧 | LLaVA-Video | [2410.02713](https://arxiv.org/abs/2410.02713) 附录 A.2 |
| 2000 帧 / 200K+ token；144 token/帧 | LongVA | [2406.16852](https://arxiv.org/abs/2406.16852) |
| MM-SP 比 ring SP 快 2.1–5.7×；~2M 上下文 / 256 GPU；NVLink 900 GB/s vs IB 50 GB/s | LongVILA | [2408.10188](https://arxiv.org/abs/2408.10188) §4.1, §5.1.1 |
| 8 帧 → 162×8=2,048 token 基线；256 帧 + 8× 时间平均 = 8,192 token，Video-MME 64.0 | NVILA | [2412.04468](https://arxiv.org/abs/2412.04468) Table 2 |
| 512 帧：141k → 75k（Conv3D）→ 42k（+EVS q=0.5）；训练最多 64/256 帧 | Nemotron 3 Nano Omni | [2604.24954](https://arxiv.org/abs/2604.24954) |
| DTD 删 82.8% token，StreamingBench 保 98% | TimeChat-Online | [2504.17343](https://arxiv.org/abs/2504.17343) |
| 删 90.3% token、FLOPs 8.3%、prefill 7.1×、精度 98.0% | FastVID @ LLaVA-OneVision-7B | [2503.11187](https://arxiv.org/abs/2503.11187) |
| 16 秒视觉窗、512 文本窗；H100 8 FPS；对 GPT-4o mini 胜率 66.18%；LongVideoBench +4.30、OVOBench Realtime +5.96 | StreamingVLM | [2510.09608](https://arxiv.org/abs/2510.09608) |
| A100 >10 FPS，5 分钟视频 <20 GB | VideoLLM-online | [2406.11816](https://arxiv.org/abs/2406.11816) |
| 134 FPS，TTFT <50 ms（A100，Qwen2.5-VL-3B/7B） | ViCoStream | [2606.19849](https://arxiv.org/abs/2606.19849) |
| 1 fps；258 / 66 token/帧（2.5）；70 / 280（3）；音频 32 / 25 token/s；1M 上下文约 1 小时（high）/ 3 小时（low） | Gemini API | 官方文档（2026-10-02 读取） |
| NVDEC 协同解码单卡 2.8–4.4×、4 卡 5.7–9.1× | FlashCodec | [2512.17574](https://arxiv.org/abs/2512.17574) §2.2 |
| 传输 ≤28%、视觉处理 ≤31%、prefill ≤63% | CodecSight 测 InternVL3-14B / Qwen3-VL-32B | [2604.06036](https://arxiv.org/abs/2604.06036) §2.2 |
| Gemini-1.5-Pro 随机一帧在 Video-MME 上 >50%；开放式问答比 MCQ 掉 >25% | VideoEval-Pro | [2505.14640](https://arxiv.org/abs/2505.14640) |
| 评测 3B 模型跑完一组 benchmark 需 184 A100 GPU 小时；ApolloBench 省 41× | Apollo | [2412.10360](https://arxiv.org/abs/2412.10360) §2 |
| HourVideo：人类 85.0% vs Gemini 1.5 Pro 37.3% | HourVideo | [2411.04998](https://arxiv.org/abs/2411.04998) |
| T-GRPO α=0.3；训练 16 帧、128×28×28 | Video-R1 | [2503.21776](https://arxiv.org/abs/2503.21776) §3.2, §4 |
| VideoRoPE @64k：LongVideoBench 57.26 vs 54.35、MLVU 65.56 vs 61.10、Video-MME 61.33 vs 59.67 | VideoRoPE vs M-RoPE | [2502.05173](https://arxiv.org/abs/2502.05173) Table 2–3 |
| MRoPE-I：MLVU 65.46 vs 63.26、LVBench 40.54 vs 39.22、VideoMME 58.96 vs 58.22（Qwen2.5 7B，~2M SFT，32K） | MRoPE-I vs MRoPE | [2510.23095](https://arxiv.org/abs/2510.23095) Table 2 |

---

## 4. 代表模型做法对照表

| 模型 | 采样 | 时间维合并 | 进 LLM 的 token/时间单位 | 时间编码 | 上限 / 评测设置 | 出处 |
|---|---|---|---|---|---|---|
| Qwen2-VL | 2 fps | 3D conv τ=2；ViT 按 tube 分段注意力 | 每 2 帧 $(H/28)(W/28)$ | M-RoPE，t 每帧 +1 | ≤16,384 token；评测 ≤768 帧 | [2409.12191](https://arxiv.org/abs/2409.12191) |
| Qwen2.5-VL | 动态 fps（训练）；工具默认 2 fps | 同上；ViT 窗口注意力 | 同上 | 绝对时间 MRoPE，0.5 s/ID | 评测 ≤768 帧、≤24,576 token | [2502.13923](https://arxiv.org/abs/2502.13923) |
| Qwen3-VL | 2 fps（Charades 4 fps） | τ=2，patch 16；DeepStack | 每 2 帧 $(H/32)(W/32)$ | 文本时间戳 `<x.x seconds>` + interleaved MRoPE | 256K；评测 ≤2,048 帧、≤224K、≤640/帧 | [2511.21631](https://arxiv.org/abs/2511.21631) |
| Qwen3-Omni / Qwen3.5-Omni | 动态帧率（对齐音频） | τ=2 | 同 Qwen3-VL | TM-RoPE 80 ms/ID；3.5 为 160 ms/ID + 文本时间戳 | 3.5：256K，720P 1 fps 约 400 秒 | [2509.17765](https://arxiv.org/abs/2509.17765)、[2604.15804](https://arxiv.org/abs/2604.15804) |
| Kimi K2.5（K3 同族） | HF processor 默认 2 fps；评测均匀 2048 帧 | 4 帧块 ViT 联合注意力 + 时间平均 | 每 4 帧 $(H/28)(W/28)$ | 代码里 `HH:MM:SS.mmm` 文本 + ViT 内正弦时间嵌入（`init_pos_emb_time=4`） | 2048 帧 @448 | [2602.02276](https://arxiv.org/abs/2602.02276)；transformers `kimi_k25` |
| GLM-4.1V / 4.5V | 未在架构节给出 | 3D conv 2× | — | 每帧后插时间 index token（时间戳字符串）+ 3D-RoPE | 未核实 | [2507.01006](https://arxiv.org/abs/2507.01006) §2 |
| Seed1.5-VL | 1/2/5 fps 按任务 | 无时间合并（帧作为图像序列） | 档位 640…128/帧 | 帧前 `[1.5 second]` | 81,920/视频 | [2505.07062](https://arxiv.org/abs/2505.07062) §2.2 |
| Keye-VL 1.5 | — | SlowFast（相似度 >95% 判快帧） | 快帧 = 30% 慢帧预算 | 特殊 token + 绝对时间戳；3D RoPE | ~75,000 | [2509.01563](https://arxiv.org/abs/2509.01563) §2.2 |
| MiniCPM-V 4.5 | 最多 10 fps、1080 帧 | 3D-Resampler：6 帧 → 64 token | ~10.7 token/帧 | query 上加时间位置嵌入 | — | [2509.18154](https://arxiv.org/abs/2509.18154) |
| InternVL3.5 | 评测 16/32/48/64 帧取最好 | 无 | 每 448 tile 256（Flash 版 64，ViR 路由） | 无显式时间戳；V2PE 由 InternVL3 引入（[2504.10479](https://arxiv.org/abs/2504.10479) 摘要），3.5 报告 HTML 中未 grep 到 V2PE，是否沿用未核实 | — | [2508.18265](https://arxiv.org/abs/2508.18265) |
| LLaVA-OneVision / LLaVA-Video | 均匀 32 帧 / SlowFast | 无 | 196 / 慢快两档 | 无显式时间 | — | [2408.03326](https://arxiv.org/abs/2408.03326)、[2410.02713](https://arxiv.org/abs/2410.02713) |
| VideoLLaMA3 | 1 fps，>180 帧均匀 | DiffFP 像素差剪枝 + 2×2 bilinear | 动态 | `Time: xxs` | 180 帧 | [2501.13106](https://arxiv.org/abs/2501.13106) |
| Nemotron 3 Nano Omni | 训练 64/256 帧 | Conv3D 2× + EVS | — | 模态按时间交错 | 512 帧例：42k token | [2604.24954](https://arxiv.org/abs/2604.24954) |
| Gemini 3（API） | 默认 1 fps，可调；agentic 模式按需取片段 | 不公开 | 70/帧（high 280）+ 音频 25/s | 提示中用 MM:SS 引用 | 1M 上下文约 3 小时 | 官方文档 |

> DeepSeek-V4.1：`drafts/deepseek-v4/refs/v41-paper.txt` 中 grep `video|frame` 没有找到视频输入相关描述，DeepSeek-ViT 目前只见图像路径（未核实是否支持视频）。

---

## 5. 常见误解与澄清

1. **「Qwen2-VL 的 3D conv 让 ViT 做了时空注意力。」** 只有 patch embedding 把相邻 2 帧卷成一个 tube；ViT 的注意力按 temporal patch 分段，段与段之间不交互（transformers `get_vision_cu_seqlens`，`merge_temporal=False` 是「qwen2_vl / glm4v convention」）。跨时间的交互全在 LLM 里。Kimi K2.5 才是 4 帧块内联合注意力（`merge_temporal=True`）。K3 第 6 篇已指出 K3 论文与代码在这点上有出入。
2. **「fps=2 就是模型每秒看 2 帧。」** τ=2 时 LLM 侧每秒只有 1 组 token；Kimi 4 帧池化后每 2 秒 1 组。「采样 fps」和「LLM 看到的时间分辨率」差一个 τ。
3. **「均匀抽 N 帧就够了。」** Apollo 证明 fps 采样在训练和推理都更好，原因是均匀抽帧让「播放速度」随视频长度变（[2412.10360](https://arxiv.org/abs/2412.10360) §4.1）。但多数开源模型对超长视频最终仍会退回均匀采样（上限帧数），Kimi K2.5 评测也用均匀 2048 帧。
4. **「绝对时间 MRoPE 是时间编码的终点。」** Qwen3-VL、Qwen3.5-Omni 都因「位置 ID 稀疏、需要各种 fps 的均匀训练数据」改用文本时间戳（[2511.21631](https://arxiv.org/abs/2511.21631) §2.3；[2604.15804](https://arxiv.org/abs/2604.15804)）。另一方面 Omni 仍保留按绝对时间对齐的 TM-RoPE 以对齐音频。
5. **「MRoPE 的频率怎么分无所谓。」** chunked 分配把时间放在最高频，最慢时间波长仅 ~160 个 ID（补算）；VideoRoPE、MRoPE-I 都量化了收益。
6. **「帧越多 benchmark 越高。」** VideoEval-Pro 发现增帧不一定涨分，Gemini-1.5-Pro 随机一帧在 Video-MME 上 >50%（[2505.14640](https://arxiv.org/abs/2505.14640)）；Apollo 发现 NExT-QA、Perception Test 几乎单帧可解（§2.1）。TOMATO 指出很多题打乱帧序也能做。
7. **「Video-MME 的分数可以直接比。」** 要看是否带字幕（Kimi K2.5 的 87.4 是带字幕），以及评测帧数（Qwen3-VL 报告注明对手 Gemini 512 帧、GPT-5 256 帧、Claude 100 帧）。
8. **「token 剪枝省多少，端到端就快多少。」** 端到端还有解码、传输、ViT；CodecSight 测得视觉处理最高 31%、传输 28%，FlashCodec 说解码常主导 TTFT。只剪 LLM 侧 token 碰不到这几段。
9. **「同一模型的视频 token 数是确定的。」** `qwen-vl-utils` 与 transformers processor 的预算逻辑不同（每帧封顶 vs 总像素），vLLM 等框架又有自己的实现；写 benchmark 或估显存时要说清用的是哪个。
10. **「Video NIAH 100% 说明长视频理解解决了。」** NIAH 测的是检索插入帧，Qwen3-VL 的 NIAH 是 1 fps 且分辨率随长度调整；LVBench、HourVideo 上人与模型仍有大差距。
11. **「Charades-STA 等 grounding 分数可靠。」** TimeLens 重标后模型排名剧烈变化（[2512.14698](https://arxiv.org/abs/2512.14698)）。
12. **「TimeZero 和 Time-R1 是两篇论文。」** 同一 arXiv 号 2503.13377，v1 标题是 TimeZero（arXiv v1 PDF），现标题 Time-R1。
13. **「SlowFast-LLaVA 和 LLaVA-Video 的 SlowFast 一样。」** LLaVA-Video 附录 A.1 指出 SF-LLaVA 一类会让部分帧被表示两次，LLaVA-Video 改成慢帧、快帧不重叠、交错排列。

---

## 6. 候选文章

### P1. 一段视频进模型变成多少 token：帧采样、时间 patch 与预算公式（generic，优先级 1）
- 要点：fps / 均匀 / 动态 fps；`smart_nframes` 与 `smart_resize` 两步；τ 在 patch embed 合并两帧；token 数公式与「每秒 token」式；qwen-vl-utils 预算在长视频下钉在 0.9×上下文；HF processor 的差异；Seed1.5-VL 档位分配；SlowFast 公式；Gemini 每秒 token；Apollo 的 fps vs uniform 消融放在「为什么 fps 采样」处。
- 推导：2.1、2.2、2.3、2.4。
- 前置：llm 专栏的 token/上下文概念；图像侧 patch 与 2×2 合并（新专栏图像 tokenization 篇，若有）。
- 通用 vs 模型特有：通用机制；Qwen/Seed/Gemini 数字作为例子。
- 资料：充足（论文 + 代码 + config 齐）。
- 可做交互：时长/fps/分辨率 → token 数计算器（多模型对照）。

### P2. 模型怎么知道第几秒：帧序号、绝对时间 MRoPE 与文本时间戳（generic，优先级 1）
- 要点：M-RoPE 三分量；Qwen2.5-VL 时间间隔公式；chunked 频率下时间轴最慢波长 ~160 的推导与 V-NIAH-D；interleaved（MRoPE-I）、VideoRoPE（LTA、对角布局、δ）、HoPE、V2PE；Qwen3-VL 改文本时间戳的两条理由与代价；TMRoPE 与音频帧率的关系。
- 推导：2.5；引用站内 RoPE 波长推导。
- 前置：llm 专栏 RoPE/长度外推 refs（`drafts/llm-arch/refs/positional-encoding.md`）；本专栏的 2D-RoPE / MRoPE 基础篇（若由图像篇覆盖，这里只讲时间轴）。
- 通用：是。
- 资料：充足（代码 + 论文）；需在 HF main 与 v4.51 间核对视频后文本位置的行为（见第 9 节）。

### P3. 长视频 token 压缩的四个落点：像素、编码器、连接器、LLM（generic，优先级 1）
- 要点：按流水线阶段分类（2026-09 综述 [2609.10355](https://arxiv.org/abs/2609.10355) 的分法）；每类的冗余判据（像素差 / 码流 / 特征相似 / 注意力 / query）；统一压缩率口径；training-free 与需训练的区别；「剪 LLM token 不等于端到端加速」。
- 推导：2.6、2.10；FastV 类方法的 FLOPs 估算（$N^2$ 项）。
- 前置：P1；llm 专栏 FlashAttention、roofline。
- 资料：充足但分散，数字需逐篇对表格核实（本笔记多为摘要级数字）。

### P4. 长视频的上下文工程：长上下文迁移、序列并行与 KV 账本（generic，优先级 2）
- 要点：LongVA 长上下文迁移；LongVILA MM-SP 两阶段切分与 2D-attention（对照站内并行总览与 K3 动态 CP）；Qwen3-VL 分阶段到 256K、YaRN 到 1M 的 NIAH；1 小时视频 KV 账（52.8 GB 的推导）；长视频 RL 的 MR-SP 与 embedding 缓存。
- 推导：2.7；MM-SP 的负载均衡与通信量（需读 LongVILA §4 原文补公式）。
- 前置：llm 并行总览、显存账本、serving cache；K3 第 7、8 篇。
- 资料：中等（LongVILA §4 需精读才有公式）。

### P5. 流式视频理解：何时开口、记住什么、KV 怎么有界（generic，优先级 2）
- 要点：离线 vs 在线的三个差别（因果、累积、主动回答）；Streaming EOS 损失；duet 格式；Dispider 解耦；LiveCC 的 ASR 交错；StreamingVLM 的 sink + 窗口 + 连续 RoPE 与「训练模仿推理注意力」；ReKV / InfiniPot-V / StreamingTOM 的 KV 管理；OVO-Bench 三类问题；ViCoStream 的系统视角。
- 推导：2.7 后半、2.8。
- 前置：StreamingLLM attention sink（llm 专栏若无需补一节）；P2 的位置编码。
- 资料：中等偏充足；StreamingVLM 代码未读（待补）。

### P6. 视频时序定位：时间戳怎么输出、怎么训、怎么评（generic，优先级 2）
- 要点：输出形式（相对帧号 00–99、秒数文本、特殊 token / 回归头）；指标 R@1 IoU=m、mIoU；RL 奖励（IoU、tIoU、Wasserstein、正反向视频）；数据质量问题（TimeLens）；与文本时间戳输入的耦合。
- 推导：2.9。
- 前置：P2；llm 专栏 GRPO/RL（若有）。
- 资料：充足（论文为主，少代码）。

### P7. 视频 benchmark 在测什么：单帧偏置、文本先验与多选题虚高（generic，优先级 2）
- 要点：主流 benchmark 一表（规模、时长、任务）；Apollo 的 video/image/text 三档对照与相关性矩阵；TempCompass 冲突视频、TOMATO 三原则、VideoEval-Pro 开放式；读论文分数时要核对的四个设置（帧数、每帧 token、字幕、judge）。
- 推导：不多；可以推「随机猜 + 先验」下的期望准确率。
- 资料：充足。

### P8. 视频请求的系统开销：解码、预处理、编码器与 EPD（generic + hands-on，优先级 2）
- 要点：三段延迟构成（CodecSight 数字）；GOP 与采样间隔决定解码量（2.11，需实测）；torchcodec / decord / NVDEC 选择；vLLM encoder cache、EPD、长视频分块编码的 issue；训练侧 K2.5 DEP、K3 把 ViT 塞进气泡（只引用）。
- 推导：2.11（需实测或找一手出处）；EPD 的流水线吞吐模型。
- 前置：llm serving cache、PD 分离 refs；DeepSeek-V4.1 第 8 篇的 EPD。
- 资料：中等，适合做一次本地实测（torchcodec CPU vs CUDA、不同 GOP）。

### P9. 视频推理与 RL：打乱帧对照、时间线索奖励与「用视频思考」（generic，优先级 3）
- 要点：T-GRPO 的对照奖励；时间过程奖励；工具调用取帧（FrameThinker、VITAL、DVD、Gemini agentic）；长视频 RL 的系统问题（MR-SP）。
- 推导：2.9 的 T-GRPO 部分。
- 范围判断：若新专栏有「多模态 RL」篇，这里只留视频特有的奖励设计。
- 资料：中等。

### P10. Qwen-VL 系列的视频方案演化：2 fps 3D patch → 绝对时间 MRoPE → 文本时间戳 + interleaved（lineage，优先级 3）
- 要点：Qwen2-VL → 2.5-VL → 3-VL、Qwen2.5-Omni → 3-Omni → 3.5-Omni 的每一步改了什么、论文给的理由、代码里的落点。
- 范围判断：按 post-style，这是「谱系」类，需按 `references/overview.md` 的总览结构写；与 P2 的边界是 P2 讲机制、P10 讲一条产品线的取舍。可只做 P2 的一节而不单独成篇。
- 资料：充足。

---

## 7. 最该画的图

1. **视频 → token 的流水线计数图**（P1 主图）：解码 → 采样（$n_f$）→ resize（$H'W'$）→ 3D patch（$\tau\times p\times p$）→ ViT 分段 → 2×2 合并 → 插时间戳 → LLM。每一步标 token 数，例子用 1 分钟 / 2 fps / 448²。回答「token 在哪一步变少、各少多少」。
2. **时长 → token 数的分段曲线（交互）**：Qwen（qwen-vl-utils 与 HF 两条）、Seed1.5-VL、Gemini 3、Kimi K2.5，横轴时长、纵轴 token 与每帧 token。回答「为什么长视频每帧会变糊、拐点在哪」。
3. **三种时间位置布局对照**：Qwen2-VL 帧序号、Qwen2.5-VL 0.5 s/ID、Qwen3-VL「文本时间戳 + t=1 网格」，外加 TMRoPE 音视频交错。回答「时间信息放在位置里还是放在文本里」。
4. **RoPE 频率条带图**：64 个频率对按 chunked [16,24,24] 与 interleaved [24,20,20] 着色，标出时间轴最慢波长 160 vs 2.5×10⁷。回答「为什么 chunked 分配让长视频的时间维混叠」。
5. **压缩方法的流水线落点图**：在图 1 的流水线上标出 EVS / DiffFP / CodecSight（ViT 前）、3D conv / 4 帧池化（ViT 内）、池化 / Perceiver / 3D-Resampler / HiCo（connector）、FastV / DyCoke / MoD（LLM 内）、VST / Video-XL-2（KV）。回答「每个方法在哪儿省、省的是哪一段计算」。
6. **流式 KV 窗口图**：StreamingVLM 的 sink + 512 文本 + 16 秒视觉，逐出后位置平移。回答「无限视频下 KV 为什么有界、位置为什么不越界」。
7. **KV 随时间增长曲线**：全缓存 14.7 MB/s 线性 vs 有界窗口常数。回答「1 小时视频要多少显存」。
8. **IoU vs tIoU 示意**：GT 覆盖全片时 IoU 高估的例子。回答「为什么 grounding RL 不直接用 IoU」。
9. **解码量 vs 采样间隔 / GOP**（若做实测）：回答「降 fps 为什么不省解码」。

---

## 8. 2025H2–2026 新进展（按日期）

| 日期 | 进展 | 出处 |
|---|---|---|
| 2025-07-01（GLM-4.5V 后续加入） | GLM-4.1V-Thinking / GLM-4.5V：3D conv 2× + 每帧后插时间 index 字符串 | [2507.01006](https://arxiv.org/abs/2507.01006) |
| 2025-07-10 | LongVILA-R1 / Long-RL：长视频 RL，MR-SP，8,192 帧 | [2507.07966](https://arxiv.org/abs/2507.07966) |
| 2025-08-25 | InternVL3.5：ViR 视觉分辨率路由（256→64）、DvD 视觉与语言分卡部署 | [2508.18265](https://arxiv.org/abs/2508.18265) |
| 2025-09-01 | Keye-VL 1.5：按相似度的 SlowFast 编码 | [2509.01563](https://arxiv.org/abs/2509.01563) |
| 2025-09-16 | MiniCPM-V 4.5：3D-Resampler 96× | [2509.18154](https://arxiv.org/abs/2509.18154) |
| 2025-09-22 | Qwen3-Omni：TM-RoPE 80 ms/ID、interleaved 24/20/20、去掉 2 秒固定块 | [2509.17765](https://arxiv.org/abs/2509.17765) |
| 2025-09-29 | FrameThinker：多轮「取帧」动作 + RL | [2509.24304](https://arxiv.org/abs/2509.24304) |
| 2025-10-10 | StreamingVLM（ICLR 2026）：sink + 窗口 + 连续 RoPE，训练模仿推理注意力 | [2510.09608](https://arxiv.org/abs/2510.09608) |
| 2025-10-16 | EVS：时间静态 patch 剪枝，TTFT 最多 4× | [2510.14624](https://arxiv.org/abs/2510.14624) |
| 2025-10-21 | StreamingTOM：因果时间缩减 + 4-bit 在线记忆 | [2510.18269](https://arxiv.org/abs/2510.18269) |
| 2025-10-27 | MRoPE-I / MHRoPE（ICLR 2026），Qwen3-VL 采用 | [2510.23095](https://arxiv.org/abs/2510.23095) |
| 2025-11-06 | Nemotron Nano V2 VL：hybrid Mamba-Transformer + EVS | [2511.03929](https://arxiv.org/abs/2511.03929) |
| 2025-11-26 | Qwen3-VL 技术报告：文本时间戳、interleaved MRoPE、DeepStack、256K、视频 NIAH | [2511.21631](https://arxiv.org/abs/2511.21631) |
| 2025-12-15 | vLLM 编码器分离（EPD）博客，Qwen3-VL-4B 多图 goodput 2× | [vLLM blog](https://vllm.ai/blog/2025-12-15-vllm-epd) |
| 2025-12-16 | TimeLens（CVPR 2026）：VTG benchmark 重标 + TimeLens-100K | [2512.14698](https://arxiv.org/abs/2512.14698) |
| 2025-12-19 | FlashCodec + UnifiedServe：多 GPU NVDEC 协同解码 | [2512.17574](https://arxiv.org/abs/2512.17574) |
| 2026-01-10 | ArrowGEV：用正反向视频的 RL 奖励学时间方向 | [2601.06559](https://arxiv.org/abs/2601.06559) |
| 2026-02-02 | Kimi K2.5：MoonViT-3D 4 帧块 + 时间池化，2048 帧长视频评测，DEP | [2602.02276](https://arxiv.org/abs/2602.02276) |
| 2026-02-03 | Video-OPD：on-policy distillation 做 VTG 后训练 | [2602.02994](https://arxiv.org/abs/2602.02994) |
| 2026-04-07 | CodecSight：码流信号驱动 patch 剪枝与 KV 刷新 | [2604.06036](https://arxiv.org/abs/2604.06036) |
| 2026-04-17 | Qwen3.5-Omni：TM-RoPE 160 ms/ID + 文本时间戳；256K、720P 1 fps 约 400 秒 | [2604.15804](https://arxiv.org/abs/2604.15804) |
| 2026-04-27 | Nemotron 3 Nano Omni：Conv3D + EVS，512 帧 42k token | [2604.24954](https://arxiv.org/abs/2604.24954) |
| 2026-06-17 | 帧预算-时间距离的经验律：logit 准确率对 log 预算线性，指数随距离衰减 | [2606.20726](https://arxiv.org/abs/2606.20726) |
| 2026-06-18 | ViCoStream：流式 134 FPS | [2606.19849](https://arxiv.org/abs/2606.19849) |
| 2026-07-06 | TimeThink：步级时间过程奖励 | [2607.05089](https://arxiv.org/abs/2607.05089) |
| 2026-07-14 | MiMo-V2.5 推理全链路优化（含并行视频解码） | [2607.13095](https://arxiv.org/abs/2607.13095) |
| 2026-07-17 | DAFS：注意力选帧 + DP 分配预算，32 帧下 Video-MME 比均匀 +6.4 | [2607.15689](https://arxiv.org/abs/2607.15689) |
| 2026-07-19 | TimeLens2：多段区间、Wasserstein 奖励 | [2607.17423](https://arxiv.org/abs/2607.17423) |
| 2026-07-27 | Kimi K3（站内已有连载） | [2607.24653](https://arxiv.org/abs/2607.24653) |
| 2026-09-09 | 综述《Why Is Video Still So Expensive?》：按采样/编码/连接器/LLM 四段整理推理效率 | [2609.10355](https://arxiv.org/abs/2609.10355) |
| 日期未核实（2026 文档） | Gemini 3 `media_resolution`：视频 70/280 token/帧；`processing: "agentic"` 按需取片段 | Gemini API 文档 |

---

## 9. 待确认 / 没查到的点

1. **transformers main 的 Qwen2.5-VL `get_rope_index`**：视频后的文本起点写成 `current_pos += max(grid_h, grid_w) // spatial_merge_size`，而 v4.51.0 是 `st_idx = llm_pos_ids_list[-1].max() + 1`。视频时间 ID 乘了间隔后可能超过前者，是有意改动还是 bug 未核实；写 P2 时以论文描述「max + 1」和 v4.51 为准，并核对 main 的测试用例。
2. **Qwen3-VL flagship 的视频 benchmark 具体分数**：报告表格是图片，未提取；需从 PDF 或 HF model card 补。
3. **StreamingVLM 的 base 模型与代码**：未读仓库，KV 账里的「264 MB」是按 Qwen2.5-VL-7B config 的补算。
4. **VideoLLM-online Eq. 5 的符号**：由 WebFetch 摘录，排版可能有误，需对 PDF 核对。
5. **LongVILA MM-SP 的通信量公式**：只读到摘要级描述，§4.2 需精读。
6. **GOP / 解码量的一手出处**：2.11 是我的推导，缺 FFmpeg / NVDEC 官方文档引用或实测；搜索摘要里看到的「1 小时视频编码延迟 156 s → 23 s（并行解码）」来源不明，未核实。
7. **Gemini agentic 视频模式**的上线日期、机制细节（是否基于 tool call、帧率）未核实；「88% more token-efficient」只是文档说法。
8. **InternVL3.5 视频路径**是否用 ViR、每帧 token 数是否随帧数变，未细读。
9. **GLM-4.5V 的采样 fps 与上限**：论文架构节未给，未在代码里核对（可读 transformers `glm4v` video processor）。
10. **Kimi K3 与 K2.5 视频路径的差异**（K3 是否仍 4 帧一块、时间嵌入初始 4 帧）：站内 K3 第 6 篇有描述，本次未重读 K3 报告。
11. **DeepSeek-V4.1 是否支持视频**：本地论文文本里没找到视频相关描述。
12. **Qwen3.5（非 Omni）的视频方案**：只见 vLLM recipes 页面标题，未读。
13. **2026 年新 benchmark**（如 Video-MME 后续版本、TimeLens-Bench 细节）未展开。
14. **「帧预算律」论文**（[2606.20726](https://arxiv.org/abs/2606.20726)）的拟合形式只读了摘要，若用于 P7/P3 需精读。
