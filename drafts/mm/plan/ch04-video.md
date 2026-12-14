# 多模态笔记 PLAN §1 每篇要点：第 4 章 视频

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 4 章 视频

### mm-video-tokens（order 0｜B2｜P1）一段视频进模型变成多少 token：帧采样、时间 patch 与总预算
前置：`mm-image-tokens`｜站内相关：`kimi-k3-06`｜并入：VI#0｜survey：video §1.1–1.2、§2.1–2.4、P1
- 开头放第 4 章的「本章地图 + 固定问题」框；用加框结论摆出图像通式（链 `mm-image-tokens`），本篇只加时间维。
- 三种采样（fps、均匀、动态 fps）：均匀抽 N 帧会让「播放速度」随视频长度变化；Apollo 的消融：fps 采样更好，每帧 8–32 token 最优。
- qwen-vl-utils 的两步：`smart_nframes` 定帧数（n_f 的 clamp 与取整）、`smart_resize` 定每帧像素；temporal patch τ = 2 在 patch embed 就把两帧合并，但 ViT 注意力仍按 temporal patch 分段；K2.5 在 4 帧块内做联合注意力。
- 通式 $N=(n_f/\tau)(H'/\ell)(W'/\ell)$，每秒 token $r=(f_s/\tau)H'W'/\ell^2$；fps = 2 不等于 LLM 每秒看到 2 帧。
- 长视频下总 token 被钉在 0.9 × MODEL_SEQ_LEN，拐点约 300 帧。两套预算逻辑不同（已按代码核实，写明 transformers 版本与行号）：HF `Qwen3VLVideoProcessor` 的 smart_resize 用 $\bar t\cdot\bar h\cdot\bar w>$ max_pixels 判断，`longest_edge` 指全部帧的总像素，HF 配置的 25,165,824 对应上限 25165824/2048 = 12,288 个 token，默认不做每帧封顶（代码注释说计划在 v5.22 改为 `cap_pixels_per_frame=True`，动笔时看默认值是否已改）；qwen-vl-utils 是每帧封顶（768·(pm)²）。
- 其他预算方案：Seed1.5-VL 的 81,920 预算与 {640…128} 档位及回退阈值、LLaVA-Video 的 SlowFast 公式、Keye-VL 1.5 的快慢帧、Gemini $D_\max=C/(f_s t_\text{frame}+r_\text{audio})$（Gemini 音频是 25 还是 32 token/s，两页官方文档不一致，标出）。
- 视频 benchmark 怎么读只一句话链到 `mm-vlm-eval`。图：视频 → token 计数流水线（1 分钟、2 fps、448²）；`TokenCalc` 视频档（时长 → token 数的分段曲线，多模型）。

### mm-video-time（order 1｜B2｜P1）模型怎么知道第几秒：帧序号、绝对时间位置号、TMRoPE 与文本时间戳，以及怎样把时间说出来
前置：`mm-mrope`、`mm-video-tokens`、`mm-audio-tokens`｜站内相关：无｜并入：VI#1、CF#3、OM#10、VI#5｜survey：video §1.3、§1.7、§2.5、§2.9、P2/P6；connector-fusion §2.6、篇 4；omni P3-b
- 本篇是时间编码（含 TMRoPE）的唯一主场。只保留两件事：输入端的时间编码、输出端的时间戳格式。三轴拆分与频率分配引用 `mm-mrope`；视频 RL 在 `mm-rl-cot-less-seeing`；Qwen-VL 线的演化叙事（VI#9）在卫星连载。
- 三种时间编码的位置号公式：帧序号；绝对时间位置号 $t_k=\lfloor k\cdot\text{tokens\_per\_second}\cdot\tau/f_s\rfloor$（Qwen2.5-VL，1 个 ID = 0.5 秒）；文本时间戳。
- 频率与混叠：RoPE 波长 $\lambda_i=2\pi b^{2i/d}$ 代入 [16,24,24]，时间轴最慢波长约 160 个 ID，80 秒以上的时间差会混叠；VideoRoPE 与 V-NIAH-D；交错分配让时间轴拿到最低频（i mod 3 的归属规则）。
- TMRoPE：Qwen2.5-Omni 每个 ID 40 ms、2 秒块内先放视觉再放音频；Qwen3-Omni 改成每个 ID 对应一个音频 token 的时长、交错 24/20/20、取消固定 2 秒块。时间 ID 速率等于音频编码器帧率 $f_\text{LLM}$（论文值与代码值的出入只链 `mm-audio-tokens`，这里不重写）。
- 文本时间戳：Qwen3-VL 改用 `<3.0 seconds>` 的两条理由（ID 稀疏、需要各种 fps 的数据）与代码位置（视频网格拆成 t = 1、时间戳取 temporal patch 首末帧均值）。GLM-4.1V（2025-07，早于 Qwen3-VL）、LongCat 也用文本时间戳。Qwen3.5-Omni 是两者叠加：保留 TMRoPE（160 ms / ID），同时在每个视频或音视频 temporal patch 前加秒数文本，音频里随机间隔插时间戳（2604.15804 §2.3）。
- 模型怎么说出第几秒（时序定位输出格式的主场）：相对帧号 00–99（VTimeLLM）、秒数文本（TimeChat / Qwen）、专用头（TRACE）、分隔 token（TimeMarker）；R@1 IoU = m 与 mIoU；TimeLens 重标后排名剧变。tIoU 奖励在 `mm-rl-visual-rewards`。
- 图：三种时间位置布局对照（帧序号 / 0.5 s 每 ID / 文本时间戳 + TMRoPE 交错）；`FreqBands`（64 个频率对按块分配 vs 交错分配）；音视频交错示意。

### mm-visual-token-compression（order 2｜B3｜P1）图像和视频的视觉 token 压缩可以发生在五个位置：进 ViT 前、ViT 内、连接器、LLM 内与 KV cache，推理引擎只接受 token 数预先确定的压缩
前置：`mm-video-tokens`、`mm-connector`、`mm-image-cost`、`llm-flash-attention`†（回顾框在 native-resolution-vit）｜站内相关：无｜并入：VI#2、CF#8、SY#7｜survey：video §1.4、§2.6、§2.10、P3；connector-fusion §1.8、§2.8、篇 9；mm-systems §2.9、P8
- 开头说明范围：LLM 内剪枝的多数方法（FastV、SparseVLM、VisionZip、PDrop、DART）是在图像上提出和测的，本篇图像与视频一起讲，视频只多了时间维的冗余。
- 按流水线阶段分五个位置（压缩位置图，节点可点）：进 ViT 前（DiffFP、CodecSight、EVS 的 RGB 版）、ViT 内（3D 卷积、4 帧时间池化）、ViT 后到 LLM 前（池化、Perceiver、3D-Resampler、HiCo / ToMe、LLaMA-VID 2 token、EVS 的 embedding 版）、LLM 内（FastV、SparseVLM、VisionZip、PDrop、DART、DyCoke、PruneVid、FastVID、VideoLLM-MoD）、KV cache（Video-XL）。冗余判据分五类：像素差、码流、特征相似、注意力、query。EVS（2510.14624）两处都标：§3.1 在 RGB 空间、§3.2 在 ViT 输出后用余弦相似度，主实验 Table 5 用的是后者，vLLM `video_pruning_rate` 实现的也是后者。
- 压缩率统一口径：原始 ViT patch 数 / 进 LLM 的 token 数（Qwen 8×、Kimi 16×、MiniCPM-V 4.5 96× = 6·(448/14)²/64）。
- ViT 注意力 FLOPs：K2.5 4 帧联合注意力的注意力项是逐帧注意力的 4 倍、Qwen τ = 2 tube 的 8 倍（$(n_f/4)(4S)^2=4n_fS^2$ vs $n_fS^2$ vs $(n_f/2)S^2$）；线性项分别 ∝ $n_fS$ 与 $n_fS/\tau$；prefill 的 $N^2$ 项随 fps 的变化。
- LLM 内剪枝的账本与批评（本专栏视觉 token 剪枝的唯一主场）：FastV 观察到深层图像 token 的平均注意力只有 system prompt 的 0.21%（论文报的 45% 是什么口径，待核对）；RoPE 位置偏置会剪掉图像上半部；要拿注意力矩阵就和 FlashAttention 不兼容；常输给随机丢弃和池化。
- 剪 LLM token 不等于端到端加速：FLOPs ≠ 延迟——SparseVLM 比 FastV 只多 2.8% FLOPs，延迟却高 26.8%（LLaVA-NeXT-7B，2502.11501 Table 7），因为它在 4 层剪枝、要拿注意力矩阵，只能用普通注意力。推理引擎里 placeholder 数必须先定（`mm-input-sequence` 的展开在调度前完成），所以 vLLM 合入的是 token 数预先确定的 EVS / VidCom2，按注意力动态剪图像 token 的 PR 未合入。端到端还有解码、传输、ViT 三段（数字在 `mm-vllm-media-path`）。
- 资料提醒：survey 标「充足但分散」，多为摘要级数字，2026 年的剪枝论文只读了摘要，写前逐篇对表格。图：压缩位置图；统一口径压缩率条形图。

### mm-long-streaming-video（order 3｜B4｜P2）视频长到装不下时有三种办法：长上下文外推、序列并行与流式有界 KV
前置：`mm-video-tokens`、`mm-visual-token-compression`、`mm-image-cost`、`mm-mrope`（PI / YaRN 回顾框）、`llm-parallel-overview`、`llm-inference-compute`†（回顾框在 image-cost）｜站内相关：`kimi-k3-07`、`kimi-k3-08`｜并入：VI#3、VI#4｜survey：video §1.5–1.6、§2.7–2.8、P4/P5
- 长视频 KV 账：每秒 token × 时长 × 每 token KV（引用 `mm-image-cost`）；1 小时视频在 Qwen2.5-VL-7B 下约 52.8 GB。
- 长上下文外推：LongVA 与 V-NIAH；Qwen3-VL 从 256K 用 YaRN 外推到 1M 的视频 NIAH（YaRN 引用 `mm-mrope` 的回顾框）。长上下文怎么训（长度课程、回放、V2PE）在 `mm-training-stages`，这里只链接。
- 序列并行：LongVILA MM-SP 先按帧切给 ViT、再按 token 切给 LLM，节点内 All2All + 节点间 P2P（通信量公式精读 §4.2 后补）；背景链 `llm-parallel-overview`，K3 的动态 CP 只链 K3 第 7、8 篇。
- 流式：离线与在线的三处差别（因果、累积、主动回答）；何时开口（VideoLLM-online 的 Streaming EOS 式 (5)，符号对 PDF；MMDuet、Dispider）；怎么训（LiveCC 用 ASR 词和帧按时间戳交错预训练）；记住什么（StreamingVLM 的 sink + 512 文本窗 + 16 秒视觉窗、连续 RoPE 的位置平移，训练时模仿推理的注意力；有界 KV 264 MB 是按 Qwen2.5-VL-7B config 补算的；ReKV、InfiniPot-V）；和 `mm-full-duplex` 的对照。
- 评测：OVO-Bench 三类问题、StreamingBench。图：离线 vs 流式的序列形态对照；有界 KV 的窗口布局（sink、文本窗、视觉窗）；1 小时视频的 KV 账堆叠条。
