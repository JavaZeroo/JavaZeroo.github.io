# 多模态笔记 PLAN §1 每篇要点：第 8 章 系统

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 8 章 系统

本章先讲服务（B2 先发），再讲训练。通用的并行、ZeRO、PD 分离、前缀缓存、KV 与 chunked prefill 只引用 llm 专栏或 `mm-image-cost` 的回顾框；单图的 FLOPs 账在第 1 章 `mm-image-cost`。

### mm-vllm-media-path（order 0｜B2｜P1）一张图和一段视频在 vLLM 里走过的路：processor、哈希、encoder 预算、前缀缓存与 chunked prefill
前置：`mm-image-cost`、`mm-input-sequence`、`mm-video-tokens`、`mm-fusion-entry`、`llm-serving-cache`、`llm-inference-compute`†（回顾框在 image-cost）｜站内相关：无｜并入：SY#3、SY#4、VI#7｜survey：mm-systems §1.3、P5/P6；video §1.10、§2.11、P8
- 开头放第 8 章的「本章地图 + 固定问题」框。
- `BaseMultiModalProcessor` 展开 placeholder（规则与 HF processor 一致，链 `mm-input-sequence`）；`limit_mm_per_prompt` 的检查位置；processor 缓存 lru / shm，默认 4 GB × 进程数；API server 横向扩展与媒体线程。blake3 分帧哈希；`EncoderCacheManager` 以 mm_hash 为键跨请求复用。
- 多模态前缀缓存（SY#4）：所有图像 token 的 id 都一样，怎么区分两张图——vLLM 块哈希的 extra key `("mm", mm_hash, offset − start_token_idx)`，推导为什么块内偏移必须进键；SGLang 把 placeholder 改写为 1_000_000 + hash mod 2^30，推 2^30 空间里的碰撞概率（生日界，我算的）；encoder cache 与 KV 前缀缓存的命中条件不同；同一张图换了位置只能复用 encoder cache，要复用 KV 需要 MPIC（2502.01960）、Kamera（2606.23581）这类位置无关缓存（RoPE 重旋转 + 少量重算，两篇只读了摘要）。混合主干一句：线性注意力层的状态不能按块复用，vLLM 对混合模型的多模态前缀缓存怎么实现，待核实。
- 调度：`_try_schedule_encoder_inputs` 对编码器输入整项调度，放不下就把 token 截在图之前；encoder 计算预算 = max(max_num_encoder_input_tokens, 单项最大 token 数)，cache 大小同理。因果 LLM 的 placeholder 可以跨 chunk 切（chunked prefill 本身见 `mm-image-cost` 的回顾框）；prefix-LM（Gemma 4）与 TPU 必须整图（双向注意力的来历见 `mm-fusion-entry`；哪些模型强制 `disable_chunked_mm_input`，只确认了 encoder-decoder 与 Gemma 4）。
- encoder DP（+10% / +40%）、ViT CUDA Graph 的预算装箱、GPU 端 uint8 融合归一化（PCIe 传输 2 B/elem → 1 B/elem）。
- 视频请求多出的开销（VI#7）：传输 / 解码、视觉处理、prefill 三段（CodecSight 测 InternVL3-14B / Qwen3-VL-32B，各段最多 28% / 31% / 63%，是各自的上限，不能相加）；GOP 与采样间隔决定解码量，降 fps 不一定省解码（缺一手出处，需本地 torchcodec 实测）；FlashCodec 指出解码常主导 TTFT。
- 图：`MediaPath`（API server → scheduler 的两个预算 → worker 的 ViT、encoder cache、LLM chunk）；chunked prefill 切图与 prefix-LM 例外；块哈希 extra key 示意。资料锚定 vLLM commit 0154979 的 scheduler.py、encoder_cache_manager.py、hasher.py。

### mm-epd（order 1｜B2｜P1）EPD 分离把编码器从 prefill 里拿出来：每一跳传多少字节、三个池怎么配、什么负载才划算
前置：`mm-image-cost`、`mm-vllm-media-path`、`mm-fusion-entry`、`llm-pd-disaggregation`†（PD 分离回顾框放本篇）｜站内相关：`deepseek-v41-08`｜并入：SY#5｜survey：mm-systems §1.4、§2.7、P7
- 本篇是站内 EPD 的唯一主场。V4.1 第 8 篇关于 EPD 只有一句「论文说采用 Encoder–Prefill–Decode 分离」，全专栏不许写成「部署见 V4.1 第 8 篇」。
- colocate 的问题：编码器计算造成的队头阻塞与显存挤占。PD 分离回顾框：一段话讲 prefill 与 decode 分池和 KV 传输，llm-pd-disaggregation 发布后换链接。
- 每一跳传什么、传多少（本专栏传输字节账的主场，从 image-cost 移交过来）：E → P 传 embedding，每 token $d(1+n_\text{ds})b$ 字节（$n_\text{ds}$ 是 DeepStack 注入的层数）；P → D 传 KV（每 token 字节用 `mm-image-cost` 回顾框的公式）；字节比 $=d(1+n_\text{ds})/(2Ln_\text{kv}d_h)$。代入：Qwen3-VL-8B 含 3 层 DeepStack 每 token 32 KiB，一张 1024² 图 32 MiB vs KV 144 MiB；Qwen3.5 去掉 DeepStack 后每 token 8 KiB。
- 什么时候值得分离：三池吞吐匹配 $\lambda\le\min(\mu_Ek_E,\mu_Pk_P,\mu_Dk_D)$（本专栏这个式子的主场，`mm-omni-serving` 加框引用）；编码池利用率随每请求图片数的变化（移植自 pipeline）：图少时编码池闲置（EAServe）。
- 实测：vLLM 4×A100、Qwen3-VL-4B，1E3PD vs 4 卡 DP，每请求 4 张 640² 图时 goodput 6 → 12 QPS，单图只有 23 → 24；SGLang 2E1P TTFT 降 6–8×，但多用 50% 的卡。「EPD 总是更好」不成立。
- 实现与替代：vLLM ECConnector（0.11.1）；SGLang `--encoder-only`，一个请求的多张图分给多个编码器；InternVL3.5 DvD（加速表未拿到）；不分离的替代：RServe 让编码与 prefill 重叠，UnifiedServe 逻辑解耦、物理共享。
- 图：EPD 拓扑与每一跳的字节；colocate vs EPD 的请求时间线；`PoolMatch`（交互：调每请求图片数，看 E 池利用率与 QPS）。

### mm-omni-serving（order 2｜B3｜P1）Thinker–Talker 类 omni 模型的服务是三级流水线：LLM、语音 token 生成与声码器各成一个引擎，RTF 预算决定副本数
前置：`mm-omni-latency`、`mm-thinker-talker`｜站内相关：无｜并入：SY#6、OM#7｜survey：mm-systems P9；omni §1.7、D7、P2-c 与第 199 行（vLLM-Omni 博客）
- 范围：Thinker–Talker 这一类模型（Qwen3-Omni、Qwen2.5-Omni）。Moshi、MiniCPM-o、LongCat 没有这种三级结构，末尾各一句对照。三段的数据依赖：Thinker 的 hidden 逐步流向 Talker，codec token 流向声码器。单路首包分解只引用 `mm-omni-latency`，本篇讲并发（本专栏 omni 并发、副本与 RTF 随并发变化的唯一主场）。
- 每段独立引擎、独立 batching：vLLM-Omni 的 stage 抽象与 connector（5.49 ms / 0.53 ms，论文 2602.02204 只确认了这两个数）；把三段流水线看成 EPD 的推广，三池匹配式加框摆出，推导链 `mm-epd`（指针）。
- 并发上来以后：Qwen3-Omni Table 2 的并发 4 / 6 行（首包 728 / 1172 ms，RTF 0.56 / 0.66；6 并发 RTF 按式算 0.64、表写 0.66，视频总延迟按行加 2287、表写 2284，小差异照写）；Thinker 的 TTFT 先变长，Talker 与声码器先饱和，所以多开它们的副本。vLLM-Omni 博客（2026-07-01，Qwen3-Omni-30B-A3B、3 张 GPU、并发 64）逐项叠加优化：基线 TTFP 5,884 ms / RTF 1.15 → CUDA Graph 2,790 / 0.59 → async chunk 655 / 0.63 → async output 631 / 0.47。
- RTF < 1 的条件与副本配比：RTF 的定义引用 `mm-omni-latency`；各 stage 副本数与 RTF 的关系；Thinker → Talker 的异步 chunked prefill。
- LongCat 的模块解耦部署与投机式 prefill → decode；Qwen3.5-Omni 的混合注意力 Thinker / Talker（只有报告，没有权重，标注）；M*、Cornfigurator 的部署规划。
- 资料提醒：vLLM-Omni 论文未精读、`qwen3_omni_moe.yaml` 的 stage 配置未取到。图：三级流水线与 connector 拓扑；`LatencyWaterfall`（并发 1 / 4 / 6）；各 stage 副本数与 RTF 的关系。

### mm-encoder-placement（order 3｜B3｜P1）训练时编码器有四种放法：放进 stage 0 让首段过载、复制到每张卡重复计算、独立 GPU 组要跨组传输、塞进流水线气泡受气泡容量限制
前置：`mm-image-cost`、`llm-parallel-overview`、`llm-pipeline-1f1b`、`llm-dp-zero`｜站内相关：`kimi-k3-08`、`deepseek-v41-08`｜并入：SY#1、SY#10｜survey：mm-systems §1.1、§2.4–2.5、P2/P11
- LLM 的并行布局套给编码器的三种失配：TP 通信占比高（TP 通信/计算比 = (TP − 1)·b·F/(6·d·BW)，d = 1152 时 TP = 8 约 4.5，我的推导，写明 H100 F 与 NVLink BW 的取值，附脚本）、CP 用不上、PP 把编码器锁在 stage 0。
- 路线 A 复制到每张卡、单独做 DP：Seed1.5-VL ZeRO-DP、K2.5 DEP、LongCat MDP、Megatron colocated。V4.1「把视觉编码器拆到语言模型的参数树之外」只链 V4.1 第 8 篇。
- 路线 B 独立 GPU 组：DistTrain（T_warmup + T_steady 与凸资源分配；1172 vs 1176 GPU 的出入照写）、Megatron non-colocated（MIMO 代码路径未核实）、FlowTrain（2606.23087）、Mosaic（2605.18710）。
- 路线 C 填流水线气泡：Optimus（48% 空闲）、K3（只链 K3 第 8 篇，复用 `k3/PpTimeline`）、BigMac 的 O(1) 编码器激活；气泡容量 ≥ 编码器时间的条件（引用 1F1B 篇的 (P − 1)/(mV)）。编码器激活显存 O(M/P) vs O(P) vs O(1)。
- 路线 D 模态感知流水线：DIP（2504.14145）、Cornstarch（2503.11367）。
- 按 overview.md 写 2024–2026 训练系统谱系（SY#10）：两个轴（编码器放哪、负载怎么均衡），流程图每条边标「加了什么」，每个工作写清解决的是哪一段的等待；末尾讲 Megatron 等框架怎么表达异构并行。
- 图：四种布局的时间线对比（标出每种布局里等待发生在哪一段）；`k3/PpTimeline` 叠加 BigMac 激活驻留；训练系统谱系流程图。

### mm-load-balance（order 4｜B3｜P1）多模态让每个 micro-batch 的计算量都不同：DP 间 LPT 均衡、micro-batch 重排与数据管线
前置：`mm-image-cost`、`mm-sequence-loss-packing`、`mm-loss-normalization`、`llm-dp-zero`｜站内相关：`deepseek-v41-08`｜并入：SY#2、SY#8｜survey：mm-systems §1.2、§2.6、P3/P4
- 代价模型 c = αN + βN²（N² 来自 ViT 与 LLM 的注意力，引用 `mm-image-cost`）。
- DP rank 间：Seed1.5-VL 按 FLOPs 降序贪心、128–256 卡一组；推 LPT 最坏界 (4/3 − 1/(3m))·OPT；DistTrain Alg. 1；OrchMLLM。
- micro-batch 间：DistTrain Alg. 2（最小的 p − 1 个放最后）、Entrain；按网络拓扑分组重排：MegaScale-Omni（MFU「17.0% → 38.2%」的语义要读原图）；组大小与重分发流量的权衡。
- 重排不改训练结果的前提：loss 按全局权重和归一（引用 `mm-loss-normalization` 的回顾框；Megatron / XTuner 的 loss 实现要读代码核对）；packing 引用 `mm-sequence-loss-packing`；长视频的两阶段序列并行在 `mm-long-streaming-video`（B4 发布后补链接）。
- 数据管线不拖住 GPU（SY#8）：DistTrain 解耦 CPU 预处理（每样本约 120 MB）、MegaScale-Data（2504.09844）、Seed 的 PP 感知加载；V4.1 的长序列图像分片加载与 $\rho<(B_\text{IO}/B_\text{GPU})C$ 条件只链 V4.1 第 8 篇，不复述。
- 图：`LptDemo`（贪心 vs 随机分配下的最慢卡）；CPU 预处理与 GPU 计算的重叠时间线。
