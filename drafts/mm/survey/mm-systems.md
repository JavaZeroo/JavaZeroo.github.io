# 多模态训练与推理系统（KEY = mm-systems）

> 调研日期 2026-10-02。一手来源：arXiv 原文（abs/HTML）、vLLM main（commit `0154979`，2026-10-02）与 SGLang main（commit `d61a9c2`，2026-10-01）源码、HF config。
> 标「我的计算」「我的推导」的条目是自己按 config 算的，正文引用前要再核一遍。查不到的写「未核实」。
> 站内已有、只引用不重写：K3 第 7、8 篇（ViT 塞进流水线气泡、动态 CP 切大图，pubDate 2026-09-05）；V4.1 第 8 篇（EPD，规划中）；llm 专栏的 1F1B（气泡份额 $(P-1)/(mV)$）、DP/ZeRO、显存账本、serving cache（按块哈希的前缀缓存）；`drafts/llm-perf/refs/partial-pd-disaggregation.md`（Splitwise / DistServe / Mooncake 摘录）、`quantization.md`。

---

## 0. 这一块回答 LLM 开发者的什么问题

一个熟悉 LLM 训练和服务的人，第一次接手 VLM 或 omni 模型时会问：

1. **一张图到底贵在哪？** 它变成多少 LLM token、ViT 要算多少 FLOPs、占多少 KV、在 EPD 里要传多少字节。ViT 只有 0.4B，什么时候它的计算会超过 LLM 的 prefill？
2. **训练时编码器放哪、用什么并行？** LLM 的 TP/PP/CP 布局套到 ViT 上为什么亏；「复制到所有卡」「拆到单独的卡」「塞进流水线气泡」三条路各自的代价。
3. **为什么多模态训练的 MFU 掉得厉害？** 每个样本的图像 token 数差两三个数量级，DP rank 之间、micro-batch 之间都不均衡；数据解码和预处理会拖住 GPU。
4. **vLLM / SGLang 怎么处理一张图？** processor、哈希、encoder cache、encoder 预算、chunked prefill 能不能把图切开、前缀缓存怎么区分两张不同的图。
5. **EPD 分离什么时候值得？** 和 PD 分离相比多传了什么、多用了几张卡、换来什么。
6. **视觉 token 剪枝在真实 serving 里能省多少？** 为什么论文里的 FLOPs 降幅换不成同样的延迟降幅。
7. **omni 模型（Thinker/Talker）怎么部署？** 首包延迟由哪几段组成，流式音频要求什么。
8. **ViT 能不能量化？** 为什么官方 FP8 checkpoint 往往整段 ViT 保持 BF16。

---

## 1. 知识地图

### 1.1 训练：编码器与 LLM 的计算异构

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 异构的来源 | 小编码器 + 大 LLM；每个样本图像数与分辨率差几个数量级；编码器的 FLOPs 含 $N^2$ 注意力项 | LongCat-Flash-Omni Tech Report（arXiv [2511.00279](https://arxiv.org/abs/2511.00279)，2025）§5：每个 micro-batch LLM 平均 3531.32 TFLOPs、视觉 89.85、音频 3.29；MegaScale-Omni（[2605.08962](https://arxiv.org/abs/2605.08962)，2026）§2.2：ViT-1B / USM-2B / LLaMA-12B 在 16K 序列、batch 32 下 14.7K / 4.54K / 29.0K TFLOPs |
| LLM 布局套到编码器上的三种失配 | TP：小 $d$ 的 ViT 每层两次 all-reduce 占主导；CP：编码器序列长度由分辨率决定，不随 LLM 上下文变长；PP：编码器被锁在 stage 0，继承该 stage 的 TP，且 stage 0 负载随样本剧烈波动 | Heterogeneous Parallelism for MLLM Training（NVIDIA，[2605.27678](https://arxiv.org/abs/2605.27678)，2026-05）§2；Kimi K2.5 Tech Report（[2602.02276](https://arxiv.org/abs/2602.02276)，2026-02）§4.5.1 |
| 路线 A：编码器复制到所有卡，单独做 DP | ViT + adaptor 用 ZeRO-DP / HSDP，LLM 用 4D/5D 并行；在两者边界做一次数据重分发 | Seed1.5-VL（[2505.07062](https://arxiv.org/abs/2505.07062)，2025）§5.1.1；Kimi K2.5 DEP（§4.5.1）；LongCat-Flash-Omni MDP（§5.1.1）；Megatron-LM 异构并行的 colocated 模式（2605.27678） |
| 路线 B：编码器拆到独立 GPU 组 | 编码器 / LLM / 生成器各自一组卡、各自并行配置；凸优化分配卡数 | DistTrain（[2408.04275](https://arxiv.org/abs/2408.04275)，SIGCOMM'25）；Megatron 异构并行 non-colocated 模式；FlowTrain（[2606.23087](https://arxiv.org/abs/2606.23087)，2026-06，生产者-消费者 + 统一内存池）；Mosaic（[2605.18710](https://arxiv.org/abs/2605.18710)，2026-05，同卡按配额复用） |
| 路线 C：编码器计算填进 LLM 的气泡 | 编码器在每张卡上都有一份，前向/反向按依赖插进 PP/TP/DP 气泡；kernel 级切分填亚毫秒 TP 气泡 | Optimus（[2408.03505](https://arxiv.org/abs/2408.03505)，ATC'25）；K3 的 ViT 填气泡（站内 K3 第 8 篇，只引用）；BigMac（[2605.25451](https://arxiv.org/abs/2605.25451)，2026-05，嵌套流水线，编码器激活 $O(1)$）；HyperParallel-Mpipe（[2607.03229](https://arxiv.org/abs/2607.03229)，2026-07，Ascend 910C） |
| 路线 D：模态感知的流水线划分 | 把不同模态的计算分到连续的 PP 段；按模态把 micro-batch 再切成 sub-microbatch；按 batch 动态搜索调度 | DIP（原名 PipeWeaver，[2504.14145](https://arxiv.org/abs/2504.14145)，v2 2026-03，ASPLOS'26）；Cornstarch（[2503.11367](https://arxiv.org/abs/2503.11367)，v4 2026-05，ICML'26，modality parallelism + frozen-aware PP + token 负载均衡 CP）；DFLOP（[2603.25120](https://arxiv.org/abs/2603.25120)，SIGMOD'26）；Maestro（[2605.10501](https://arxiv.org/abs/2605.10501)，阿里/通义，section 图 + wavefront 调度） |
| 长视频 / 大图的序列并行 | 两阶段切分：编码阶段按帧均分到 SP 组，LLM 阶段按 token 均分；大图沿 patch 维切到多卡 | LongVILA MM-SP（[2408.10188](https://arxiv.org/abs/2408.10188)，§4.2）；MegaScale-Omni LSSP（长样本 Ulysses SP、短样本 DP）；K3 动态 CP（只引用） |
| 全模态训练框架 | FSDP + SP + EP，按模型给 recipe | VeOmni（[2508.02317](https://arxiv.org/abs/2508.02317)，字节，2025-08） |

### 1.2 训练：负载均衡、packing 与数据管线

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| DP rank 之间的视觉负载均衡 | 按 FLOPs 降序贪心（LPT）分配图像；只在 128–256 卡的组内均衡以减少重分发 | Seed1.5-VL §5.1.2；DistTrain Algorithm 1（intra-microbatch reordering）；OrchMLLM（[2503.23830](https://arxiv.org/abs/2503.23830)，Batch Post-Balancing）；MegaScale-Omni §5（按网络拓扑分组的 Karp 算法重排） |
| micro-batch 之间的不均衡 | 最小的 $p-1$ 个 micro-batch 放最后；按气泡区间大小选 micro-batch | DistTrain Algorithm 2（inter-microbatch reordering）；Entrain（[2605.27918](https://arxiv.org/abs/2605.27918)，2026-05，按宏观 batch 画像，静态并行配置 + 分层 micro-batch 分配） |
| packing | 变分辨率图像/视频拼到 max seq len；减少 padding | Megatron Energon（[文档](https://nvidia.github.io/Megatron-Energon/)）；InternVL3.5（[2508.18265](https://arxiv.org/abs/2508.18265)）XTuner FSDP + packing + FA3 varlen；FlowTrain 的 dynamic packing scheduler |
| 数据预处理拖住 GPU | 解码、resize、归一化放到独立 CPU 节点；PP 组内只有一个 rank 读数据再广播元数据；只把本 rank 需要的图搬上 GPU | DistTrain §5.1（一个样本 256 词文本 + 10 张 1024² 图 ≈ 120 MB，预处理秒级）；Seed1.5-VL §5.1.3 parallelism-aware data loading；MegaScale-Data（[2504.09844](https://arxiv.org/abs/2504.09844)，EuroSys'26） |

### 1.3 推理：引擎内部的多模态链路

| 子主题 | 核心机制 | 代表实现（源码路径） |
|---|---|---|
| processor 与 placeholder | HF processor 算出每张图的 token 数，把 `<image>` 展开成 N 个 placeholder；引擎只看 placeholder 的位置和长度 | vLLM `docs/design/mm_processing.md`、`vllm/multimodal/processing` |
| processor 输出缓存 | 同一张图不重复跑 HF processor；`mm_processor_cache_gb` 默认 4 GB，`lru` 或 `shm` 两种 | vLLM `vllm/config/multimodal.py`；`docs/configuration/optimization.md` |
| 多模态哈希 | 默认 blake3，对图像像素（或原始字节、EXIF ImageID）分帧编码后哈希 | vLLM `vllm/multimodal/hasher.py`（`mm_hasher_algorithm="blake3"`） |
| encoder cache | 以 `mm_hash` 为键在 GPU 上缓存 ViT 输出，跨请求复用；空间不够时在分配时淘汰无人引用的最旧项 | vLLM `vllm/v1/core/encoder_cache_manager.py`（PR #22711 把键从 `(req_id, input_id)` 改成 `mm_hash`） |
| 调度：encoder 预算 | 第二个预算 `max_num_encoder_input_tokens`；编码器输入「整项」调度；放不下就把本步的 decoder token 截在这张图之前 | vLLM `scheduler.py::_try_schedule_encoder_inputs`、`encoder_cache_manager.py::compute_mm_encoder_budget` |
| chunked prefill 与图像 | 因果 LLM：placeholder 可以被 chunk 切开，ViT 只算一次、输出从 encoder cache 分段取；prefix-LM（图内双向注意力，如 Gemma 4）：关掉 chunked mm input，单张图必须塞进一个 batch | vLLM `SchedulerConfig.disable_chunked_mm_input`；`arg_utils.py` 对 `is_mm_prefix_lm` 抬高 `max_num_batched_tokens` |
| 前缀缓存区分不同图 | vLLM：块哈希的 extra keys 加 `("mm", mm_hash, 块内起始偏移)`；SGLang：把 placeholder 的 token id 换成 `1_000_000 + hash mod 2^30`，radix 树直接按 id 区分 | vLLM `kv_cache_utils.py::_gen_mm_extra_hash_keys`；SGLang `schedule_batch.py::_compute_pad_value` |
| 编码器并行 | `mm_encoder_tp_mode="data"`：ViT 权重每卡一份、按图切 batch；TP=8 时吞吐与 TTFT 约 +10%，Conv3D patch embed 的模型再 +40% | vLLM 文档 optimization.md「Batch-level DP for Multi-Modal Encoders」 |
| ViT CUDA Graph | 按 token 预算（2 的幂级）预捕获多张图，运行时把图按输出 token 数贪心装箱 | vLLM `docs/design/cuda_graphs_multimodal.md`（PR #35963、#38061、#43586） |
| 位置不相关的多模态 KV 复用 | 同一张图出现在不同位置时复用 KV：RoPE 重旋转 + 少量重算 / 低秩补丁 | MPIC（[2502.01960](https://arxiv.org/abs/2502.01960)）；Kamera（[2606.23581](https://arxiv.org/abs/2606.23581)，2026-06） |

### 1.4 推理：分离式部署与调度

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| EPD 分离 | encode / prefill / decode 三池；E→P 传 embedding，P→D 传 KV | EPD Disaggregation（[2501.05460](https://arxiv.org/abs/2501.05460)，ICML'25，代码 [vbdi/epdserve](https://github.com/vbdi/epdserve)）；HydraInfer（[2505.12658](https://arxiv.org/abs/2505.12658)）；ModServe（[2502.00937](https://arxiv.org/abs/2502.00937)，SoCC'25）；ElasticMM（[2507.10069](https://arxiv.org/abs/2507.10069)，NeurIPS'25 Oral）；xLLM（[2510.14686](https://arxiv.org/abs/2510.14686)）；EPD-Serve on Ascend（[2601.11590](https://arxiv.org/abs/2601.11590)）；EAServe（[2609.31551](https://arxiv.org/abs/2609.31551)，PACT'26） |
| 工业实现 | vLLM ECConnector（0.11.1 起，2025-11 合入）；SGLang `--encoder-only` / `--language-only`（PR #12263，2025-12）；InternVL3.5 DvD | [vLLM blog 2025-12-15](https://vllm.ai/blog/2025-12-15-vllm-epd)、[vLLM docs](https://docs.vllm.ai/en/latest/features/disagg_encoder/)；[LMSYS blog 2026-01-12](https://www.lmsys.org/blog/2026-01-12-epd/)；InternVL3.5 §2.5 |
| 不分离也能重叠 | 同一请求内编码第 i 张图时 prefill 它前面的 token；逻辑解耦、物理共享 GPU | RServe（[2509.24381](https://arxiv.org/abs/2509.24381)）；UnifiedServe + FlashCodec（[2512.17574](https://arxiv.org/abs/2512.17574)） |
| 模态感知调度 | 视频/图片/文本分类、优先级与 aging，减少队头阻塞 | TCM-Serve（[2603.26498](https://arxiv.org/abs/2603.26498)）；ModServe 的模态感知 autoscaling |
| 视频解码 | GOP 级并行把一个视频分到多卡 NVDEC；vLLM 支持 opencv / torchcodec / PyNvVideoCodec / DeepStream 解码后端 | FlashCodec（2512.17574 §3）；vLLM `vllm/multimodal/video_decoders/` |
| 预处理搬运 | uint8 像素直接上 GPU，在 GPU 上做 rescale+normalize 融合仿射（PCIe 2 B/elem → 1 B/elem） | vLLM `mm_processing.md`「Fused Normalisation on the Device」，`mm_device_do_normalize` |

### 1.5 推理：token 剪枝、omni 服务、量化

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 剪枝的位置与引擎约束 | ViT 之前 / ViT 之后 LLM 之前 / LLM 层内；层内剪枝要注意力分数，和 FlashAttention 冲突；placeholder 数必须在 processor 阶段确定 | Token Pruning: Are We Solving the Right Problem?（[2502.11501](https://arxiv.org/abs/2502.11501)）；EVS（[2510.14624](https://arxiv.org/abs/2510.14624)，NVIDIA）；VidCom2（[2505.14454](https://arxiv.org/abs/2505.14454)）；vLLM `vllm/multimodal/video_prune/{evs,vidcom2}.py` |
| 训练出来的自适应压缩 | 路由器按语义丰富度给每个 tile 选 256 或 64 token | InternVL3.5 ViR（§2.1） |
| omni 多阶段服务 | Thinker（LLM）→ Talker（语音 token AR）→ Code2Wav（声码器）三段，每段独立引擎、独立 batching，段间 connector 流式传隐藏状态与 codec token | Qwen3-Omni（[2509.17765](https://arxiv.org/abs/2509.17765)）Table 2；vLLM-Omni（[2602.02204](https://arxiv.org/abs/2602.02204)，代码 vllm-project/vllm-omni）；M*（[2606.12688](https://arxiv.org/abs/2606.12688)）；Cornfigurator（[2512.14098](https://arxiv.org/abs/2512.14098)，any-to-any 部署规划） |
| ViT 量化 | 官方 FP8 checkpoint 只量化 LLM；ViT 注意力可单独 FP8（cuDNN） | Qwen3-VL-235B-A22B-Instruct-FP8 `config.json` 的 `ignored_layers`；vLLM `docs/features/quantization/fp8_vit_attn.md`；MBQ（[2412.19509](https://arxiv.org/abs/2412.19509)）；VLM 量化最佳实践（[2601.15287](https://arxiv.org/abs/2601.15287)）；MXFP PTQ benchmark（[2601.09555](https://arxiv.org/abs/2601.09555)）；RegCache（[2510.04547](https://arxiv.org/abs/2510.04547)） |

---

## 2. 值得在文章里推导的东西

### 2.1 一张图变成多少 token（Qwen2-VL 系的 smart_resize）

- 问题：给定原图 $H\times W$，LLM 看到多少 token、ViT 处理多少 patch。
- 骨架：patch 边长 $p$，空间合并 $m\times m$，时间 patch $t_p$。先把边长取整到 $p m$ 的倍数并夹在 `[shortest_edge, longest_edge]` 像素数之间：
  $H' = \mathrm{round}(H/(pm))\cdot pm$，$W'$ 同理；
  $N_\text{patch} = (H'/p)(W'/p)\cdot \lceil T/t_p\rceil$，$N_\text{tok} = N_\text{patch}/m^2$。
- 代入 Qwen3-VL（HF `Qwen/Qwen3-VL-8B-Instruct` config 与 `preprocessor_config.json`）：$p=16$、$m=2$、$t_p=2$，每 32×32 像素一个 LLM token；`shortest_edge=65536` 像素 → 至少 64 token，`longest_edge=16777216`（4096²）→ 至多 16384 token。单张图的 token 数可以相差 256 倍，这就是后面所有不均衡的源头。
- 对照：Qwen2.5-VL $p=14$、$m=2$（28 px/token）；DeepSeek-ViT 3×3 pixel-unshuffle、K3 MoonViT-V2 14×14 patch + 2×2 合并（只引用）。
- 出处：transformers `Qwen2VLImageProcessor.smart_resize`；ModServe Table 1 给了 896² 图在不同模型下的 token 数（Llama 3.2 Vision 4 tiles×1601 = 6404；LLaVA-OV 10×729 = 7290；InternVL-26B / NVLM-D-72B 5×256 = 1280）。

### 2.2 一张图的 prefill FLOPs：ViT 的 $N^2$ 项什么时候反超 LLM

- 骨架：
  $F_\text{ViT} = 2 P_\text{ViT} N_\text{patch} + 4 L_v d_v \sum_f n_f^2$，其中 $n_f$ 是每个注意力分组（Qwen3-VL 是每个时间 patch，即每 2 帧一组；`vllm/model_executor/models/qwen3_vl.py` 里 `cu_seqlens = repeat(patches_per_frame, t)`）的 patch 数；
  $F_\text{LLM} \approx 2 P_\text{LLM,active} N_\text{tok} + 2 L\, n_h d_h N_\text{tok}(2C + N_\text{tok})$，$C$ 是图前面已有的上下文长度。
- 我的计算（Qwen3-VL-8B：ViT 27 层、$d_v$=1152、FFN 4304，每层参数 15.22M，合计 411M；LLM 非嵌入参数 6.95B；只算图像 token 自身，$C=0$；merger 含 3 个 DeepStack merger）：

| 图像 | ViT patch | LLM token | ViT 线性 | ViT 注意力 | LLM 线性 | LLM 注意力 | ViT 占比 |
|---|---|---|---|---|---|---|---|
| 448² | 784 | 196 | 0.64 T | 0.08 T | 2.72 T | 0.01 T | 22% |
| 1024² | 4096 | 1024 | 3.37 T | 2.09 T | 14.22 T | 0.31 T | 28% |
| 1920×1080（→1920×1088） | 8160 | 2040 | 6.71 T | 8.28 T | 28.34 T | 1.23 T | 35% |
| 3840×2160（→3840×2176） | 32640 | 8160 | 26.8 T | 132.6 T | 113.4 T | 19.6 T | 55% |
| 4096²（上限） | 65536 | 16384 | 53.9 T | 534.4 T | 227.6 T | 79.2 T | 66% |

  结论（待正文复核）：ViT 的注意力项和 patch 数平方成正比，而 LLM 的主项和 token 数成正比；对 8B 量级的 LLM，4K 图的 ViT 计算就超过了 LLM prefill。这解释了 vLLM 为什么专门做 FP8 ViT attention、且文档说「收益主要在 QHD/4K 或多图请求」。LLM 换成 235B-A22B（激活约 22B）后同一张 4K 图的 ViT 占比会下降，按激活参数重算。
- 对照：Qwen2.5-VL 的 ViT 用 112 px 窗口注意力（8×8=64 patch）、只有第 7/15/23/31 层全局（HF config `window_size=112`、`fullatt_block_indexes`），$N^2$ 项被压到 4 层，这是「ViT 结构本身就在为 serving 成本让步」的例子。

### 2.3 一张图的 KV 与 embedding 字节

- KV：每 token $2\cdot L_\text{full}\cdot n_\text{kv}\cdot d_h\cdot b$。我的计算（BF16）：Qwen2.5-VL-7B 56 KiB/token；Qwen3-VL-8B 144 KiB/token；Qwen3-VL-235B-A22B 188 KiB/token；Qwen3.5-397B-A17B 只有 15 层全注意力（`layer_types` 每 4 层一层 `full_attention`，2 个 KV 头 × 256 维），30 KiB/token（另加每请求固定大小的线性注意力状态）。一张 1024² 图在 Qwen3-VL-8B 上占 144 MiB KV。
- embedding（EPD 里 E→P 要传的）：$N_\text{tok}\cdot d_\text{model}\cdot(1+n_\text{deepstack})\cdot b$。Qwen3-VL 的 vLLM 实现把主输出与 3 个 DeepStack 层输出在 hidden 维拼接（`qwen3_vl.py` 第 901 行注释 `[seq_len, hidden_size * (1 + depth_of_deepstack)]`），所以每 token 32 KiB，1024² 图 32 MiB；Qwen3.5 的 config 里 `deepstack_visual_indexes: []`，回到每 token 8 KiB。
- 推导要点：E→P 字节 / P→D 字节 = $d_\text{model}(1+n_\text{ds}) / (2 L_\text{full} n_\text{kv} d_h)$。Qwen3-VL-8B 是 32/144 ≈ 0.22，E→P 的传输量远小于 P→D；所以 EPD 的新增网络负担通常不是瓶颈，瓶颈在多出来的 GPU 和编码池的利用率（见 2.6）。

### 2.4 为什么 ViT 不该吃 LLM 的 TP：通信 / 计算比

- 我的推导（Megatron 式 TP，每层前向 2 次 all-reduce，ring 每卡流量 $2(\text{TP}-1)/\text{TP}\cdot N d b$）：
  $\dfrac{T_\text{comm}}{T_\text{comp}} = \dfrac{4(\text{TP}-1) N d b / (\text{TP}\cdot BW)}{24 d^2 N / (\text{TP}\cdot F)} = \dfrac{(\text{TP}-1)\, b\, F}{6\, d\, BW}$。
  比值只和 $d$ 成反比，和图大小无关（忽略 ViT 注意力 FLOPs，所以对大图是上界）。代入 H100 BF16 稠密 $F\approx 989$ TFLOPS、NVLink 单向 $BW\approx 450$ GB/s、$b=2$：$d$=1152（SigLIP2-So400m）时 TP=8 比值约 4.5；$d$=7168 的 LLM 约 0.7。
- 实测对照：vLLM 文档（TP=8 时 encoder 改 DP 约 +10%，Conv3D 再 +40%）；LMSYS EPD blog（TP 会让 ViT 变慢）；Megatron 异构并行论文 §2（TP all-reduce 抵消小编码器的收益）。

### 2.5 训练侧的三本账

1. **DistTrain 的迭代时间模型**（2408.04275 §4.2）：
   $T_\text{warmup} = M\cdot C_\text{lm}(TP_\text{lm}) + \frac{DP_\text{lm} M}{DP_\text{me}} C_\text{me}(TP_\text{me}) + \frac{DP_\text{lm} M}{DP_\text{mg}} C_\text{mg}(TP_\text{mg})$，
   $T_\text{steady} = \max\{\cdot\}\cdot\left(\frac{BS}{DP_\text{lm} M}-1\right)$；约束 $x+y+z\le N$ 与显存上限。固定 TP/DP 的候选集合后对 $(x,y,z)$ 是凸问题，1296 卡、batch 1920 时 922 ms 解完（Table 3）。正文可以从「三段串成一条流水线，稳态由最慢段决定」推出来。
2. **气泡容量 vs 编码器时间**：1F1B 气泡份额 $(P-1)/(mV)$（站内 1F1B 篇已推，引用）。Optimus 实测一步 5.12 s 里空闲约 48%：DP all-gather 3.3%、reduce-scatter 8.9%、PP warm-up 5.0%、cool-down 9.2%、PP 其他 8.7%、TP 11.2%（Table 1）；TP 气泡平均约 300 μs，所以要把编码器层拆成 kernel 序列去填。可推的条件：编码器前向+反向总时间 ≤ 可用气泡时间，且每个 micro-batch 的编码器前向必须在它的 LLM 前向之前完成、反向在 LLM 反向之后。
3. **编码器激活显存**（BigMac 2605.25451 §3.1）：Optimus 式解耦要同时留住 $M/P$ 份编码器激活，$O(M/P)$；DistTrain 式把编码器当 PP stage，$O(P)$；BigMac 把编码器 micro-batch 按 PP 度分成 unit，interleaved 1F1B（vpp≥2）下满足「LLM 用完 unit $i$ 后，在 $i$ 的梯度回来之前只再用 $i+1$、$i+2$」，所以只需 3 个 unit 的激活，$O(1)$。可以和站内显存账本对接。

### 2.6 负载均衡：LPT 贪心与它的界

- 问题：$n$ 张图分给 $m$ 张卡，最小化最慢那张卡的编码时间。代价模型 $c_i = \alpha N_i + \beta N_i^2$（线性层 + 注意力，2.2 已推）。
- Seed1.5-VL §5.1.2：按 FLOPs 降序扫描、每张给当前最轻的卡，这就是 Graham 的 LPT 规则，最坏 $\le (4/3 - 1/(3m))\cdot\text{OPT}$（Graham 1969，经典结论，正文引教材即可）；DistTrain Algorithm 1 同理，复杂度 $O(n\log n + mn)$。
- 只在组内均衡：Seed1.5-VL 组大小 128–256 卡；MegaScale-Omni 按网络局部性分组。可推的权衡：组越大越均衡，但重分发流量和元数据 all-gather 越大。
- 语义保持的条件：重排只改变梯度累加顺序（DistTrain §5.2、OrchMLLM 的核心论断）。**这是我的解读，需核对**：如果 loss 按每个 micro-batch 的 token 数归一化，样本换 rank 会改变权重；正文要写清楚前提是「全局 token 数归一化」。

### 2.7 EPD 何时划算

- 骨架：三池吞吐匹配 $\lambda \le \min(\mu_E k_E, \mu_P k_P, \mu_D k_D)$，$k$ 是各池卡数；colocate 时 $E$ 和 $P$ 在同一张卡上串行，TTFT 包含排在前面的所有编码时间（队头阻塞）。
- 实测锚点：
  - vLLM blog：4×A100、Qwen3-VL-4B，1E3PD vs 4 卡 DP；每请求 4 张 640² 图时 goodput 6→12 QPS，单图只有 23→24 QPS；长文本 2–2.5×。
  - LMSYS blog：8×H20、Qwen3-VL-235B-A22B-FP8，平均 4 张 1080p 图；2E1P（6 卡）vs colocate（4 卡），1 QPS 下 TTFT 低约 6–8×，吞吐约 2×；图少时编码池闲置。
  - EPD 论文：峰值显存最多降 15×、batch 最多 22×、每请求图数 10×、TTFT 最多 −71%。
- 可推的结论：EPD 的收益来自「把编码从 prefill 的关键路径和显存里拿走」；代价是多出的卡和编码池利用率（EAServe 说每请求执行时编码 GPU 严重闲置，需 micro-batching 与部分卸载回 prefill）。

### 2.8 omni 首包延迟账

- 骨架：$T_\text{first packet} = T_\text{pre} + T_\text{Thinker TTFT} + T_\text{Talker TTFT} + k\cdot T_\text{MTP} + T_\text{codec}$；实时性要求 RTF $= T_\text{gen}/T_\text{audio} < 1$。
- Qwen3-Omni Table 2（vLLM + torch.compile + CUDA Graph）并发 1 时音频/视频：预处理 72/160 ms、Thinker TTFT 88/160 ms、Talker TTFT 57/210 ms、MTP 每 token 14 ms、codec 每 code 3 ms，合计 234/547 ms；并发 6 时 1172/2284 ms，RTF 0.47→0.66。12.5 Hz 的 codec 意味着每 80 ms 音频一个 code，RTF<1 等价于每个 code（含所有残差码本）的生成时间 < 80 ms。
- Qwen3.5-Omni（[2604.15804](https://arxiv.org/abs/2604.15804)）Table 1/2：Flash 音频 235 ms、视频 426 ms；Plus 435 / 651 ms。

### 2.9 剪枝的 FLOPs 与延迟为什么对不上

- 2502.11501 Table 7：LLaVA-Next-7B 上 SparseVLM 的 FLOPs 只比 FastV 高 2.8%，延迟却高 26.8%；原因是 SparseVLM / MustDrop 在 4 层做剪枝，被迫用能吐注意力矩阵的普通 $O(N^2)$ 注意力，FastV 只在 1 层剪、其余层还能用 FlashAttention。
- 引擎约束（vLLM `video_prune/evs.py`、`vidcom2.py`）：保留 token 数必须用 `compute_retained_tokens_count(tokens_per_frame, num_frames, q)` 预先算出，`(1-q)` 比例、EVS 至少保留第一帧，「placeholders sized at prompt-processing time match exactly」。所以引擎里只能做「定额」剪枝，阈值式自适应剪枝会和 KV 预分配、placeholder、M-RoPE 位置冲突。

---

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 64–16384 token / 图 | Qwen3-VL，32 px/token，像素数夹在 65536–16777216 | HF `Qwen/Qwen3-VL-8B-Instruct/preprocessor_config.json` |
| 22% → 66% | 我的计算：Qwen3-VL-8B 单图 ViT 占 prefill FLOPs 比例，448² → 4096² | 本笔记 §2.2（config 来自 HF） |
| 144 KiB / 188 KiB / 30 KiB 每 token | Qwen3-VL-8B / Qwen3-VL-235B / Qwen3.5-397B 的 BF16 KV（我的计算） | HF config |
| 32 KiB 每 token | Qwen3-VL 编码器输出（含 3 层 DeepStack）BF16（我的计算） | vLLM `qwen3_vl.py`、HF config |
| 3531.32 / 89.85 / 3.29 TFLOPs | LongCat-Flash-Omni 每 micro-batch 平均：LLM / 视觉 / 音频 | 2511.00279 §5 |
| 14.7K / 4.54K / 29.0K TFLOPs | ViT-1B / USM-2B / LLaMA-12B，16K 序列、batch 32 | MegaScale-Omni 2605.08962 §2.2 |
| 79% / 65% | 图像编码占 TTFT：Llama3.2-11B / 90B（cross-attn） | ModServe 2502.00937 §3.1 |
| 25% / 54% | 图像编码占 TTFT：InternVL-26B / NVLM-D-72B（decoder-only） | 同上 |
| 10× | decoder-only 模型的 LLM prefill 延迟约为同规模 cross-attn 模型的 10 倍 | 同上 Insight 3 |
| 16× | 生产 trace 中视频服务每请求图像数是其他服务的 16 倍 | 同上 §3.2 |
| ~48% | Megatron-LM 训练 MLLM 一步中的 GPU 空闲比例（各类气泡合计） | Optimus 2408.03505 Table 1 |
| ~300 μs | TP 气泡平均长度 | Optimus §2.2 |
| 21.3% | ViT-22B + GPT-175B、3072 卡，迭代 5.87→4.87 s | Optimus §5.2.2 |
| ≤12% | Optimus 把编码器复制到每张卡的额外显存 | Optimus §5.3.1 |
| 54.7% MFU | DistTrain，72B MLLM，1176 GPU（摘要写 1172） | 2408.04275 §7.1 |
| 922 ms | DistTrain 资源分配凸优化求解时间，1296 卡、batch 1920 | 同上 Table 3 |
| ~120 MB / 样本 | 256 词文本 + 10 张 1024² 图；预处理秒级 → 解耦后毫秒级 | 同上 §2.3、§5.1 |
| 41.6% MFU、3.1× | OrchMLLM，84B 三模态 MLLM，2560 H100，对比 Megatron-LM | 2503.23830 |
| 128–256 卡 | Seed1.5-VL 视觉负载均衡的分组大小 | 2505.07062 §5.1.2 |
| 1.3M GPU 小时 | Seed1.5-VL 预训练（H800 归一） | 同上 §5.1 |
| 90% | K2.5 多模态训练效率相对纯文本 | 2602.02276 §4.5.1 |
| >90% | LongCat-Flash-Omni 多模态训练吞吐相对纯文本 | 2511.00279 §5.1 |
| $d_\text{inner\_dp}=d_\text{cp}\times d_\text{pp}$ | LongCat 编码器 inner DP 的大小 | 同上 §5 |
| 1/num_chunk | ModalityBridge 分块 gather/scatter 后的峰值显存 | 同上 §5.1.2 |
| +49.3% / +13.0% | Megatron 异构并行：colocated TFLOPS/GPU（1B+7B、64K、75% 视觉 token，4457→2973 ms）/ non-colocated token 吞吐（7.2B+120B、8K） | 2605.27678 |
| 1.08–1.9× | BigMac 对 Optimus / Megatron-DistTrain，128×H800，Qwen3-30B + 1.3B ViT（+20B MMDiT） | 2605.25451 §4.2 |
| 1.27–7.57× | MegaScale-Omni 对 Megatron-LM、Megatron-Dist、AutoParallel、Optimus | 2605.08962 §7.2 |
| up to 97.3% | DIP 对 SOTA 的吞吐提升，5 个 12B–94B LMM | 2504.14145 v2 |
| 2.1–5.7× / 1.1–1.4× | LongVILA MM-SP 对 ZigZag-RingAttn / Megatron CP+TP；2M 上下文 256 卡 | 2408.10188 §5.1.1 |
| ~+10% / +40% | vLLM encoder DP vs TP（TP=8）/ Conv3D patch embed 模型额外收益 | vLLM optimization 文档 |
| 4 GB | vLLM `mm_processor_cache_gb` 默认；总占用 = 4 GB ×（api_server_count + DP size） | `vllm/config/multimodal.py` |
| 8 线程 | vLLM 每个 API server 默认的媒体加载线程数 | vLLM optimization 文档 |
| 6→12 QPS | vLLM EPD 1E3PD vs 4 卡 DP，每请求 4 张图；单图 23→24 | vLLM blog 2025-12-15 |
| 6–8× TTFT | SGLang 2E1P vs colocate，Qwen3-VL-235B-FP8，8×H20，1 QPS | LMSYS blog 2026-01-12 |
| 15× / 22× / −71% | EPD 论文：峰值显存 / batch / TTFT | 2501.05460 |
| 3.3–5.5× 吞吐、25–41.3% 成本 | ModServe，128 GPU，生产 trace | 2502.00937 |
| 2.8–4.4× / 5.7–9.1× | FlashCodec 多 NVDEC 协同解码：1×A100 / 4×A100 | 2512.17574 §2.2 |
| 4.3× / 1.7× goodput | EAServe 对 NVIDIA Dynamo / vLLM | 2609.31551 |
| 54% / 78.5% | TCM-Serve TTFT 降幅（总体 / 延迟敏感请求） | 2603.26498 |
| 234 / 547 ms | Qwen3-Omni 首包延迟（音频/视频，并发 1） | 2509.17765 Table 2 |
| 235 / 435 ms | Qwen3.5-Omni Flash / Plus 音频首包 | 2604.15804 Table 1 |
| 5.49 ms / 0.53 ms | vLLM-Omni Thinker→Talker 隐藏状态 / Talker→Vocoder codec token 的共享内存传输 | 2602.02204 §4.2 |
| −91.4% JCT | vLLM-Omni 对 HF Transformers，Qwen3-Omni，2×80 GB GPU | 同上 |
| FLOPs +2.8%，延迟 +26.8% | SparseVLM vs FastV，LLaVA-Next-7B | 2502.11501 Table 7 |
| ~95% vs 89.8% | 75% 剪枝下 random/pooling vs vanilla FastV 的性能保持，LLaVA-1.5-7B | 2502.11501 Table 1 |
| up to 4× TTFT | EVS 推理时剪掉静态 patch | 2510.14624 |
| −8% / −13% / −17% TTFT | vLLM PR #38888 图像剪枝 30/40/50%（30 张图、视觉 token 占 43.5%）；**未合入**（2026-09 因不活跃关闭） | vllm-project/vllm PR #38888 |
| 50% token | InternVL3.5-Flash 用 ViR 减半视觉 token，性能约 100% | 2508.18265 |
| 整段 ViT BF16 | Qwen3-VL-235B-A22B-Instruct-FP8 的 `ignored_layers` 含全部 27 个 ViT block、merger、DeepStack merger、patch embed；LLM 线性层 FP8 block 128×128 | HF config |
| 16 项 / 1.5× | vLLM FP8 ViT attention 动态 scale 的 amax 环形缓冲长度 / 保存静态 scale 的安全系数 | `fp8_vit_attn.md` |

---

## 4. 代表模型做法对照表

| 模型 | 训练：编码器并行 / 放置 | 训练：均衡与数据 | 推理部署 | 出处 |
|---|---|---|---|---|
| Seed1.5-VL（532M Seed-ViT + 20B 激活 MoE） | ViT+adaptor 用 ZeRO-DP；LLM 用 EP + interleaved PP + ZeRO-1 + CP；明确不把 ViT 塞进 4D 并行 | 按 FLOPs 降序贪心分图，组大小 128–256 卡；PP 组内只有一个 rank 读数据、其余收元数据广播；只把本 rank 要的图搬上 GPU；prefetch 覆盖 IO | RL rollout 用 vLLM（推理部署细节未披露） | 2505.07062 §5 |
| Kimi K2.5（MoonViT-3D 约 400M） | DEP：ViT 复制到所有卡；三阶段＝全 batch 视觉前向（丢激活）→ 骨干前后向 → 视觉重算 + 反向；直接继承 K2 的并行策略 | 视觉前向按图像数均摊到所有卡 | 视频每 4 帧共享编码后在 patch 级时间平均，同上下文可放 4× 长的视频 | 2602.02276 §4.5.1 |
| Kimi K3（MoonViT-V2，0.4B） | ViT 前向/反向塞进 interleaved 1F1B 的头尾气泡；大图用动态 CP 切 patch | CP 子组间按负载分配大图 | （站内 K3 第 7、8 篇） | 只引用 |
| LongCat-Flash-Omni（560B） | MDP：视觉/音频编码器 HSDP + 全量激活重算；LLM 用 PP + ZeRO-1 + CP + EP；ModalityBridge 两级分块 gather/scatter，bitwise 对齐 | 数据加载按文本长度排序 micro-batch；编码器前向在 inner_dp（=CP×PP）内 BalanceData | 解耦的推理框架；音频输入 1 s chunk；回答期间视频 0.5 FPS、2 s chunk；默认 2 FPS；音频解码器 3 帧 look-ahead | 2511.00279 §5、§6 |
| Qwen3-VL（SigLIP2 + DeepStack） | Megatron-LM：TP/PP/CP/EP/ZeRO-1 混合，最多约 10000 卡；编码器具体放置**未披露** | 未披露 | vLLM / SGLang；vLLM 已支持 encoder DP、ViT CUDA Graph、FP8 ViT attention、EVS/VidCom2 视频剪枝 | 2511.21631；vLLM 源码 |
| InternVL3.5 | XTuner：FSDP + packing + FP8（DeepGEMM）+ FA3 varlen | packing 时在 rank 间平衡 token 计算 | DvD：ViT+MLP+ViR 放视觉服务器，BF16 特征经 TCP（可选 RDMA）传给语言服务器，异步三段流水；ViR 每 tile 选 256 或 64 token | 2508.18265 §2.5、§2.1 |
| Qwen3-Omni（Thinker 30B-A3B，Talker 3B-A0.3B） | 未披露 | — | Thinker / Talker / Code2Wav 三段；12.5 Hz 多码本，MTP 出残差码本；因果 ConvNet 从第一个 codec 帧开始合成；vLLM 上首包 234/547 ms | 2509.17765；vLLM-Omni 2602.02204 |
| Qwen3.5-Omni（Flash / Plus） | 未披露 | — | Thinker 与 Talker 都是混合注意力 MoE（GDN）；Thinker 分块流式输入；首包 235/435 ms（音频） | 2604.15804 |
| DeepSeek-V4.1 | （V4.1 第 7 篇讲 ViT 训练两阶段与分模态均衡 bias） | 分模态 `bias` / `bias_vl` | EPD 分离（V4.1 第 8 篇） | 只引用；vLLM 里另见 DeepSeek-V4 vision 的 mm_prefix 双向区间特殊处理（`gpu_model_runner.py`，代码可见细节） |
| Gemma 4 | 未查 | — | prefix-LM：图像内双向注意力，vLLM 关闭 chunked mm input 并抬高 `max_num_batched_tokens` 让单张图装进一个 batch；在 kernel 里把双向区间截到 sliding window | vLLM `arg_utils.py`、`gpu_model_runner.py` |

---

## 5. 常见误解与澄清

1. **「图像 token 不能被 chunked prefill 切开」** —— 对因果 LLM 不成立。vLLM 只把**编码器输入**当整体：一张图的 ViT 一次算完，输出进 encoder cache；LLM 侧的 placeholder 可以跨 chunk 切开，每个 chunk 从缓存里取对应那段 embedding（`_try_schedule_encoder_inputs` 的注释：编码器通常是双向注意力，所以编码器输入要一起算）。只有两种情况必须整图调度：`disable_chunked_mm_input=True`（最初为 TPU 避免变形状重编译，PR #15837），和 prefix-LM 模型（图内双向注意力，如 Gemma 4）。编码器预算或 encoder cache 放不下时，调度器把本步的 token 截到这张图之前。
2. **「ViT 才 0.4B，计算可以忽略」** —— 平均来看确实小（LongCat：视觉 89.85 vs LLM 3531 TFLOPs），但 ViT 有 $N^2$ 注意力项，高分辨率下单图 ViT 计算能超过 8B LLM 的 prefill（§2.2 我的计算：4K 图 55%）。训练里的问题也不在平均值，而在方差：一张大图让持有它的 rank 变成拖后腿的那个。
3. **「编码器跟着 LLM 用同样的 TP 最省事，也不亏」** —— 小 $d$ 的 ViT 每层两次 all-reduce，通信/计算比 $\propto (\text{TP}-1)/d$，TP=8 时通信能到计算的数倍（§2.4 我的推导）；vLLM 与 SGLang 都把编码器改成按图切的 DP，训练侧 Seed1.5-VL、K2.5、LongCat 都给编码器单独的 DP/ZeRO。
4. **「把样本在 DP rank 之间重排会改变训练结果」** —— 只改变梯度累加的顺序，结果等价（DistTrain、OrchMLLM）。前提是 loss 按全局 token 数归一化；按 micro-batch 内 token 数平均时，重排会改变样本权重（这是我的解读，写正文前核对各框架的 loss 归一化）。
5. **「EPD 分离总是更好」** —— 它多用卡。vLLM 实测单图请求 goodput 只从 23 到 24 QPS；SGLang 的 2E1P 比 colocate 多用 50% 的卡，图少时编码池闲置。收益集中在多图、高分辨率、图文混合流量。
6. **「多模态前缀缓存，把图片哈希一下就够了」** —— 还要把这张图在块内的起始偏移放进哈希（vLLM 的 extra key 是 `("mm", mm_hash, offset - start_token_idx)`），否则同一张图出现在两个块内不同位置时会撞键。哈希输入要无歧义地分帧（`hasher.py` 每个 chunk 前写长度、每个容器前写类型标签）。此外 KV 前缀缓存仍然是位置相关的：同一张图出现在不同上下文位置，只能复用 encoder cache，不能复用 KV；要复用 KV 需要 MPIC / Kamera 这类位置无关缓存。
7. **「剪掉一半视觉 token，prefill 就快一半」** —— 层内剪枝要拿注意力分数，和 FlashAttention 冲突（2502.11501 Table 7：FLOPs +2.8%、延迟 +26.8%）；引擎里 placeholder 数在 processor 阶段就定死，只能定额剪；vLLM 合入的是 ViT 之后、LLM 之前的视频剪枝（EVS、VidCom2），图像剪枝 PR #38888 未合入。另外 random / pooling 这类朴素基线在 75% 剪枝率下并不输（Table 1）。
8. **「FP8 checkpoint 就是整个模型 FP8」** —— Qwen3-VL-235B-A22B-Instruct-FP8 的 `ignored_layers` 列出了全部 ViT block、merger 与 patch embed，ViT 保持 BF16；vLLM 另有一个只量化 ViT 注意力 Q/K/V 的 FP8 选项（cuDNN，目前只支持 Qwen3 ViT 系），收益集中在 QHD/4K。ViT 到底多敏感，文献结论不一致（见 §9）。
9. **「omni 的 Talker 只是一个接在文本后面的 TTS」** —— Qwen3-Omni 的 Talker 以 Thinker 的多模态隐藏特征为条件；vLLM-Omni 在 Talker 每个解码步把 Thinker 的隐藏状态拼进输入（§4.2）。所以 Thinker 和 Talker 是两个有数据依赖的并发 AR 引擎，各自 batching，不能把 Talker 当无状态后处理。
10. **「多模态训练慢，主要是 ViT 算得慢」** —— Optimus 的测量里一步 48% 的时间是各类气泡；DistTrain 测到预处理在 colocated 时是秒级；Seed1.5-VL 专门做了 PP 组内单 rank 读数据。慢的来源是等待（不均衡 + 数据管线），不是编码器本身的 FLOPs。

---

## 6. 候选文章

> 「通用 vs 模型特有」：本专栏讲通用机制，模型的具体做法当例子用一句话带过并链接；K3、V4.1 已写或将写的内容只引用。

### P1. 一张图的成本账：从像素到 ViT FLOPs、KV 与传输字节
- kind: generic，优先级 1
- 要点：smart_resize 的取整与夹紧；token 数公式；ViT 线性项 vs $N^2$ 注意力项；LLM prefill；KV 每 token；EPD 的 embedding 字节（DeepStack ×4）；Qwen2.5-VL 窗口注意力、Qwen3.5 混合注意力怎么改账本。
- 推导：§2.1、§2.2、§2.3。
- 前置：站内显存账本、roofline（llm-perf refs）。
- 资料：充足（HF config、vLLM 源码、ModServe Table 1）。数字是自己算的，需要在正文给计算脚本。

### P2. 编码器在训练中放哪：stage 0、复制到每张卡、独立 GPU 组三种布局的等待账
- kind: generic，优先级 1
- 要点：LLM 布局套给编码器的三种失配（TP、CP、PP）；路线 A（Seed1.5-VL ZeRO-DP、K2.5 DEP、LongCat MDP、Megatron colocated）、路线 B（DistTrain、Megatron non-colocated、FlowTrain、Mosaic）、路线 C（Optimus、BigMac、K3 引用）、路线 D（DIP、Cornstarch）；各自在等什么、显存多付多少。
- 推导：§2.4 通信/计算比；§2.5 DistTrain 时间模型、Optimus 气泡表、BigMac $O(1)$ 显存。
- 前置：站内并行总览、1F1B、DP/ZeRO、K3 第 8 篇。
- 资料：充足（论文都有 HTML）；Megatron MIMO 代码路径未核实。

### P3. 多模态数据让每个 micro-batch 的计算量都不同：LPT 均衡、组内重排与 packing
- kind: generic，优先级 1
- 要点：DP rank 间（Seed1.5-VL、DistTrain Alg.1、OrchMLLM）、micro-batch 间（DistTrain Alg.2、Entrain）、按网络拓扑分组（MegaScale-Omni）；packing 与 loss 归一化的前提；长视频两阶段 SP（LongVILA）。
- 推导：§2.6 LPT 与 4/3 界；代价模型 $\alpha N+\beta N^2$；组大小的权衡。
- 前置：P1、站内 DP/ZeRO。
- 资料：充足；loss 归一化部分要读框架代码（Megatron / XTuner）核对。

### P4. 数据管线：解码、resize、归一化怎么不拖住 GPU
- kind: generic，优先级 2
- 要点：训练侧解耦预处理（DistTrain、MegaScale-Data）、PP 感知加载（Seed1.5-VL）、Energon packing；推理侧 processor 缓存、API server 横向扩展、uint8 上 GPU 的融合归一化、GPU 视频解码（FlashCodec GOP 并行、vLLM 的 PyNvVideoCodec / torchcodec 后端）。
- 推导：每样本字节账（120 MB 例子）；PCIe 2 B→1 B/elem；GOP 并行加速比上限。
- 前置：P1。
- 资料：中等（训练侧的 CPU 预处理吞吐数字少；Trident 2603.02075、Lakestream 2605.09994 未读）。

### P5. vLLM 里一张图走过的路：processor、哈希、encoder 预算与 chunked prefill
- kind: hands-on（源码走读），优先级 1
- 要点：`BaseMultiModalProcessor` 的 placeholder 更新；blake3 哈希的分帧；processor 缓存（lru/shm）；`EncoderCacheManager`（以 mm_hash 为键）；`_try_schedule_encoder_inputs` 的四个条件与回退；chunked prefill 切图的规则与 prefix-LM 例外；encoder DP、ViT CUDA Graph 的预算装箱；DeepStack 输入的缓冲。
- 推导：编码器预算 = max(`max_num_encoder_input_tokens`, 单项最大 token 数)；encoder cache 大小同理。
- 前置：站内 serving cache 篇。
- 资料：充足（源码在手，commit 0154979）。

### P6. 多模态前缀缓存：所有图像 token 的 id 都一样，怎么区分两张图
- kind: generic，优先级 2（可并入 P5）
- 要点：vLLM extra keys `(mm, hash, offset)` vs SGLang `pad_value = 10^6 + hash mod 2^30`；两级缓存（encoder cache / KV 前缀缓存）各自命中条件；位置相关性与 MPIC / Kamera 的位置无关复用。
- 推导：pad_value 碰撞概率（$2^{30}$ 空间、生日界）；为什么 offset 必须进键。
- 前置：站内 serving cache 篇。
- 资料：充足（两份源码）；MPIC / Kamera 只读了摘要。

### P7. EPD 分离：把编码器从 prefill 里拿出来，多花几张卡换什么
- kind: generic，优先级 1
- 要点：colocate 的队头阻塞；EPD 三池；E→P 传 embedding、P→D 传 KV 的字节对比；vLLM ECConnector（scheduler/worker 两个角色、Mooncake 传输）、SGLang 一请求多图拆给多个编码器；InternVL3.5 DvD；不分离的替代（RServe 重叠、UnifiedServe 共享）；何时不值得。
- 推导：§2.3 字节比、§2.7 吞吐匹配。
- 前置：llm-perf refs 的 PD 分离摘录；P1。
- 通用 vs 模型特有：V4.1 第 8 篇讲 DeepSeek 的具体 EPD，这里只链接。
- 资料：充足（两篇官方博客 + 多篇论文）；InternVL3.5 DvD 的加速表未拿到。

### P8. 视觉 token 剪枝在 serving 里的真实收益：为什么 placeholder 数必须先定
- kind: generic，优先级 2
- 要点：剪枝三个位置（ViT 前、ViT 后 LLM 前、LLM 层内）各和什么冲突（FlashAttention、KV 预分配、M-RoPE 位置、前缀缓存）；EVS / VidCom2 在 vLLM 的定额实现；PR #38888 的实测与未合入原因；ViR 这类训练出来的压缩。
- 推导：§2.9；TTFT 降幅与视觉 token 占比的关系（剪掉比例 × 视觉占比 × 线性项占比的上界）。
- 前置：P1、P5。
- 通用 vs 模型特有：剪枝算法本身归「视觉 token 压缩」子领域，这里只讲 serving 约束。
- 资料：中等（EVS 正文细节未读）。

### P9. omni 模型怎么服务：Thinker、Talker、Code2Wav 三段流水线与首包延迟账
- kind: generic（以 Qwen3-Omni 为例），优先级 1
- 要点：三段的数据依赖（隐藏状态逐步流向 Talker、codec token 流向声码器）；每段独立 batching；首包延迟分解；RTF<1 的条件；vLLM-Omni 的 stage 抽象与 connector；M*、Cornfigurator 的部署规划视角。
- 推导：§2.8。
- 前置：站内投机解码（MTP）refs、P7。
- 通用 vs 模型特有：音频 codec 结构归语音子领域，这里只用它的帧率与码本数。
- 资料：充足（Qwen3-Omni Table 2、vLLM-Omni 论文）；vllm-omni stage YAML 未取到。

### P10. 视觉编码器能不能量化：FP8 checkpoint 为什么不动 ViT
- kind: generic，优先级 3
- 要点：官方 FP8 checkpoint 的 `ignored_layers`；vLLM FP8 ViT attention（动态 vs 静态 scale、收益区间）；文献分歧（MBQ：视觉 token 在 LLM 里不敏感；2601.15287：ViT 与 LLM 同等重要；2601.09555：MXFP 下敏感度由 LM 主导；RegCache：ViT 激活离群值）。
- 推导：P1 的 FLOPs 账 → 量化 ViT 只在高分辨率下值得。
- 前置：llm-perf refs 的 quantization.md。
- 资料：中等（几篇只读了摘要）。

### P11（谱系，可选）. 多模态训练系统 2024–2026：从拆开到塞进气泡再到嵌套流水线
- kind: lineage，优先级 2
- 要点：按「编码器放哪 + 怎么均衡」两个轴排 DistTrain → Optimus → Cornstarch / DIP / OrchMLLM → K2.5 DEP / Seed1.5-VL / LongCat MDP → Megatron 异构并行 / BigMac / MegaScale-Omni / Entrain / FlowTrain。
- 推导：无新推导，引用 P2、P3。
- 需按 post-style 的 overview 规范写（先给主线问题，再给每个工作的「改了什么、解决哪种等待」）。
- 资料：充足。

---

## 7. 最该画的图

1. **单图成本随分辨率的堆叠柱**（ViT 线性 / ViT 注意力 / LLM 线性 / LLM 注意力，横轴 448²→4096²）：ViT 什么时候反超 LLM prefill。可做成交互：滑块调分辨率与 LLM 规模。
2. **三种编码器布局的时间线对比**（stage 0 / 复制到每卡的 DP / 独立 GPU 组），每种标出「谁在等谁」：为什么 LLM 布局套给编码器会亏。
3. **编码器塞进 1F1B 气泡 + BigMac 的 3-unit 滑动窗口**：复用站内 `PpTimeline`（K3 已有的「ViT 填气泡」视图），叠一层激活驻留数；回答「填气泡要多付多少显存」。
4. **LPT 均衡动画**：按 FLOPs 降序的图逐个落到最轻的卡；对比随机分配的最慢卡；回答「贪心能把 makespan 压到多少」。
5. **vLLM 请求链路图**：API server（processor、hash、processor cache）→ engine core（scheduler：token 预算 + encoder 预算）→ worker（ViT、encoder cache、LLM chunk）；回答「一张图在哪几处被缓存、在哪一步被计算」。
6. **chunked prefill 切图示意**：`TTTT|IIII|IIIIII|TT`，ViT 只在第一次碰到这张图时执行、后续 chunk 从 encoder cache 取；旁边画 prefix-LM 必须整图的情况。
7. **前缀缓存键的两种设计**：vLLM 块哈希 + extra key vs SGLang 改写 token id；回答「同一张图在不同位置时哪一级缓存还能命中」。
8. **EPD 拓扑与每一跳的字节**：E→P embedding（含 DeepStack）vs P→D KV，按 Qwen3-VL-8B 一张 1024² 图标 32 MiB / 144 MiB。
9. **omni 首包延迟瀑布图**：Qwen3-Omni Table 2 的五段，并发 1/4/6 三条；回答「并发上去以后哪一段先变长」（答案是 Thinker TTFT）。
10. **剪枝位置图**：三个剪枝点各自和 FlashAttention、KV 预分配、M-RoPE、前缀缓存的兼容性矩阵。

---

## 8. 2025H2–2026 新进展（按日期）

| 日期 | 进展 | 出处 |
|---|---|---|
| 2025-08-04 | VeOmni：全模态训练 recipe zoo，30B MoE 2800 tokens/s/GPU，128 卡 160K 上下文 | 2508.02317 |
| 2025-08-25 | InternVL3.5：DvD 视觉/语言分开部署 + ViR | 2508.18265 |
| 2025-09-22 | Qwen3-Omni：首包延迟分解表（Table 2） | 2509.17765 |
| 2025-09-29 | RServe：同请求内编码与 prefill 重叠 | 2509.24381 |
| 2025-10-16 | xLLM 技术报告：企业推理框架内的 EPD | 2510.14686 |
| 2025-10 | EVS 视频静态 patch 剪枝（随后进入 vLLM `video_pruning_rate`） | 2510.14624；vLLM 源码 |
| 2025-11 | vLLM 原生 EPD（ECConnector）合入，0.11.1 起可用；2025-12-15 官方博客 | vLLM blog |
| 2025-11 | LongCat-Flash-Omni：MDP 训练、流式音视频推理 | 2511.00279 |
| 2025-11-26 | Qwen3-VL 技术报告（Megatron 混合并行，约 10000 卡） | 2511.21631 |
| 2025-12 | SGLang EPD（PR #12263），2026-01-12 LMSYS 博客；sgl-router EPD 路由（PR #15683） | LMSYS blog；SGLang repo |
| 2025-12-16 | Cornfigurator：any-to-any 模型的部署规划器，goodput 1.12–6.32× | 2512.14098 |
| 2025-12-19 | FlashCodec + UnifiedServe：视频解码多卡 NVDEC、逻辑解耦物理共享 | 2512.17574 |
| 2025-12-27 | Modality Inflation：多模态推理能耗比纯文本高 17–94% | 2512.22695 |
| 2026-01-05 | EPD-Serve（Ascend） | 2601.11590 |
| 2026-01 | ViT 量化两篇：最佳实践（ViT 与 LLM 同等重要）、MXFP benchmark（LM 主导） | 2601.15287、2601.09555 |
| 2026-02-02 | vLLM-Omni 论文：stage 抽象、Qwen3-Omni JCT −91.4% | 2602.02204 |
| 2026-02 | Kimi K2.5 技术报告：DEP（K3 气泡调度的前身） | 2602.02276 |
| 2026-03 | DIP v2（ASPLOS'26）；DFLOP（SIGMOD'26，3.6×）；TCM-Serve；跨档 GPU 的异构多模态推理（2603.12707，未读） | 各 arXiv |
| 2026-04 | Qwen3.5-Omni：Thinker/Talker 都换成混合注意力 MoE | 2604.15804 |
| 2026-05-09 | MegaScale-Omni：生产级 MLLM 训练，LSSP + 分组重排，1.27–7.57× | 2605.08962 |
| 2026-05-11 | Maestro（阿里）：复合 LLM 训练（蒸馏、多模态），约省 40% GPU | 2605.10501 |
| 2026-05-18/24/25/26/27 | Mosaic；Cornstarch v4（ICML'26）；BigMac；Megatron 异构并行（开源为 Megatron-LM 扩展）；Entrain | 各 arXiv |
| 2026-06-10 | M*：模块化多模态服务（Qwen3-Omni TTS 吞吐 2.7×） | 2606.12688 |
| 2026-06-22 | FlowTrain（MFU >50%，1.7×）；Kamera（位置无关多模态 KV 复用） | 2606.23087；2606.23581 |
| 2026-07-03 | HyperParallel-Mpipe：Ascend 910C 上把编码器重映射进空闲流水线区域 | 2607.03229 |
| 2026-09 | vLLM PR #38888（Qwen VL 图像剪枝）因不活跃关闭；EAServe（PACT'26） | GitHub；2609.31551 |
| 截至 2026-10-02 | vLLM main 已有：ViT CUDA Graph（含 DeepSeek-OCR 双路径）、FP8 ViT attention、encoder DP、GPU 端融合归一化、四种视频解码后端、EVS / VidCom2、ECMooncakeConnector | vLLM 源码 commit 0154979 |

---

## 9. 待确认 / 没查到的点

- InternVL3.5 DvD 的加速数字表（论文 §3.15 消融），HTML 摘要里没拿到。
- Seed1.5-VL 之外，Qwen3-VL、Qwen3-Omni 的训练基础设施里编码器怎么放、怎么均衡：报告未披露。
- Megatron 异构并行（MIMO）开源代码的具体路径与 API（论文附录 B 提到 `module_parallelisms` / `ModuleParallelismConfig`，未核对仓库）。
- vLLM 里哪些模型会强制 `disable_chunked_mm_input`：只确认了 encoder-decoder 模型和 prefix-LM（Gemma 4 注释）；Gemma 3、DeepSeek-V4 vision 是否同样处理未逐个核对。
- vLLM 在 prefix-LM 下双向区间超过 sliding window 时跳过双向（`compute_mm_prefix_ranges`），对 Gemma 4 用 kernel 内截断：语义细节需读 kernel。
- Qwen3-VL 视频处理器 `longest_edge=25165824` 是单帧还是所有帧总像素：未核实。
- MegaScale-Omni 的 MFU 表述（「17.0% 到 38.2%」随序列长度）语义不清，需读原文图 16。
- DistTrain 摘要写 1172 GPU、正文实验写 1176 GPU，以正文表为准时需核对。
- 重排与 loss 归一化的关系（§2.6、误解 4）是我的解读，要读 Megatron / XTuner 的 loss 实现确认。
- 2.2、2.3、2.4 的数字全部是我的计算，需在正文附脚本；H100 的 $F$ 与 NVLink $BW$ 取值要标注。
- EVS 的相似度度量与保留位置的具体做法只读了摘要和 vLLM 实现的签名。
- MPIC、Kamera、Omni-Flow（2606.31093）、跨档 GPU 异构推理（2603.12707）、Ascend 实地研究（2607.08215）、Trident（2603.02075）、Lakestream（2605.09994）只看了摘要或标题。
- vllm-omni 仓库的 `qwen3_omni_moe.yaml` stage 配置 404，未取到；论文说 Qwen3-Omni 示例是 Thinker 跨两张 80 GB 卡 TP、Talker 在卡 1、Vocoder 在卡 0。
- Step-3 的 AFD 是 VLM 但摘要不涉及视觉部分的部署：未核实。
- Graham LPT 界是经典结论，未在本次调研中重新查原文。
