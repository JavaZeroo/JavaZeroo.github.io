# 多模态笔记 PLAN §6 小心的点

> 总表与索引见 [`../PLAN.md`](../PLAN.md)。节号沿用 PLAN 全文的编号，正文里的「§x.y」照旧可查。

## 6. 小心的点

### 6.1 与站内已发布文章对数（发布稿必须一致）

- **V4.1 的图像 token**：1024 是位置数上限，含换行符和起止符，不是视觉 token 上限。一张 $h\times w$ 个视觉 token 的图占 $h(w+1)+2$ 个位置。方图最大 1302² → 93×93 patch → 31×31 = 961 个视觉 token、994 个位置；1344² 是 32×33 + 2 = 1058 个位置，超限。pipeline 方案里的「1344² → 1024」不能带进来（`deepseek-v41-07` 第 59–76 行、第 293 行）。
- **V4.1 第 8 篇对 EPD 只有一句**（第 162 行：「部署上，论文说采用 Encoder–Prefill–Decode 分离」）。`mm-epd` 是站内唯一主场，全专栏不许写「部署见 V4.1 第 8 篇」。同篇「多模态训练的三处系统改动」只链接、不复述：对比阶段的通信隐藏 → `mm-contrastive-encoder`；视觉编码器拆到语言模型参数树之外 → `mm-encoder-placement`；图像分片加载与 $\rho<(B_\text{IO}/B_\text{GPU})C$ → `mm-load-balance`。
- **K3 第 6 篇**：MoonViT-V2 的 3584² → 16384 token（256×256 patch 经 2×2 合并）；K3 的 MTP 层 HF config 里 `num_nextn_predict_layers = 0`，以论文为准。K3 第 8 篇的「ViT 塞进气泡」与动态 CP 只引用。K3 的 MLA 不加旋转，写 `mm-mrope` 末节时与 K3 连载的写法对一遍。
- **站内 llm 专栏已发布的只有 5 篇**（parallel-overview、pipeline-1f1b、dp-zero、memory-ledger、serving-cache），`llm-series-intro` 是 `draft: true` 的占位稿。RoPE、FlashAttention、推理计算（KV、chunked prefill）、packing 与 loss、MoE、scaling law、GRPO、DPO、投机解码、PD 分离都没有发布稿，发布稿里不许链接 `drafts/` 路径。llm 调研笔记的实际文件名是 `attention-lineage.md`（不是 `attention.md`）、`inference-compute.md`。

### 6.2 易错事实与常见误解（正文里要先排除的）

- 原生多模态 / early fusion ≠ 没有编码器；Llama 4、Qwen3.5 的 early fusion 都带 ViT。K2.5 是从接近训完的 K2 文本 checkpoint 续训 15T 图文 token，不是在 LLM 预训练一开始就混入视觉。
- 理解侧音频 LLM 的输入多数是连续特征，不是离散 token（Kimi-Audio、MiMo-Audio 例外）。「12.5 Hz」是 token 帧率，不是采样率。
- 视觉 token 数 ≠ patch 数；「原生分辨率」也会取整和夹紧；token 越少 ≠ 越省（算力往 ViT 转）；所有图像位置在 input_ids 里是同一个 placeholder id。
- 窗口注意力不让 ViT 变线性（Qwen2.5-VL 保留 4 层全局层）；「ViT 才 0.4B，可以忽略」错在只看平均、不看方差，而且 LLM 很小时编码器是大头（端侧 R 可以到 2–8）。
- Q-Former / Perceiver 的 FLOPs 随 $N_v$ 线性增长；与分辨率无关的只是输出长度 $N_q$。
- LLM 里不一定要有 2D / 3D RoPE：Qwen3.5 只在 1/4 的层上有 RoPE，GLM-5.3-Flash、K3 的 MLA 不加旋转，二维结构由 ViT 保留。
- Qwen2.5-VL → Qwen3-VL 换过 ViT（自研 675M、patch 14 → SigLIP2-So400m 续训、patch 16）；只有 Qwen3-VL 之后的几代 ViT 形状不变。
- Qwen3.5-Omni 没有用文本时间戳替代 TMRoPE，是两者叠加；GLM-4.1V（2025-07）用文本时间戳早于 Qwen3-VL。
- 234 ms 首包从尾包预处理算起，不含端点检测和网络；各论文的延迟口径不能横向比。MinMo 式 (1) 的 350 ms 是声码器端的理论值，600 ms 还加了 250 ms 的全双工预测器判定。
- Qwen3-Omni 的「MTP 模块」是 Depth Transformer，不是 DeepSeek 的 MTP；OCR 的一步多 token 是第三个意思。
- 全双工 ≠ 能被打断；thinking with images ≠ 模型画图。
- 统一理解与生成的模型多数不是纯自回归，也不是「一个共享的视觉 tokenizer」；用 VLM 当条件编码器的（Qwen-Image、FLUX.2）不算统一模型；「理解与生成必然互相促进」没有定论（UniSandbox、2609.01607 与 Manzano 的结论相反）。
- 「flow matching 和扩散是两类模型」不成立；CFG 不只属于扩散；VAR 的 $O(n^6)$ 对比只在不用 KV cache 时成立；rFID 低不代表 gFID 低；ImageNet 类条件 FID 与文生图分数不能比。
- Wan 论文里的「1M token」是讨论的极端长度；81 帧 720p 按公式是 75,600。
- DeepSeek-OCR 的压缩比测的是 OCR 重建，不是长上下文理解，必须和反方证据同篇；「ρ < 10 时约 97%」是在英文 Fox 页上测的，不能直接搬到中文。
- FastV 一类的 LLM 内剪枝常输给随机丢弃和池化；FLOPs ≠ 延迟（SparseVLM 比 FastV 只多 2.8% FLOPs，延迟高 26.8%）；推理引擎只接受 token 数预先确定的压缩。
- EPD 不总是更好：vLLM 单图 23 → 24 QPS，SGLang 2E1P 多用 50% 的卡。
- Qwen2.5-VL 的 grounding 用 smart_resize 之后那张图上的绝对像素，不是原图像素，也不是 0–1000；Qwen3-VL 改回 0–1000；Gemini 的 y 在前。Anthropic computer use 不再要求缩到 XGA：Claude 4.7+ 接受长边 2576 px。
- 「训练了 X T token」含图像 token，不等于有监督 token（Qwen2-VL 的 1.4T 明确如此）；文本比例有 token / 样本 / 文档三种口径，Qwen2.5-VL SFT 的 50% 是条目，InternVL2.5 的 4.92% 是 token。
- 「SFT 必须用多模态数据」不成立：K2.5 的 zero-vision SFT、Qwen3-VL 的纯文本 strong-to-weak 蒸馏都提升了多模态推理。
- POPE F1 高 ≠ 幻觉少（永远答 yes 得 0.667）；多模态 DPO 可以完全不用图（mDPO）。
- VLM 上的 zero-RL「aha」只在单一任务域上复现过（VisualThinker-R1-Zero 2B 空间推理、MM-Eureka-Zero-38B K12 数学）；工业配方都有冷启动。
- 「OSWorld 已超过人类」不成立：OSWorld 2.0 最好的二值成功率 20.6%；评测器本身也会判错（Mis-Score 审计里 15.3% 的 FAIL 判错）。
- DatBench 的盲答比例是「最多 70%」，不是「超过 70%」；「随机一帧在 Video-MME 上 > 50%」是 VideoEval-Pro 对 Gemini-1.5-Pro 的测量，不是 Video-MME 论文的结论。
- CodecSight 的 28% / 31% / 63% 是三段各自的上限，不能相加。
- RT-2 是每维均匀分 256 bin，按 1%–99% 分位数截断的是 OpenVLA。

### 6.3 待核实项（按阻塞哪一篇、哪一批排）

批评者已用一手资料结项的条目（Qwen3VLVideoProcessor 的 `longest_edge`、K2.5 的注入时间、GLM-OCR 的 5.2 token/步、PaddleOCR-VL 92.56 / 92.86、HunyuanImage 3.0 的生成头、BAGEL GenEval 0.82 / 0.88、LongCat-Audio-Codec 的编号）已从表中删去，结论写进 §1 对应篇。

| 待核实 | 阻塞 | 批次 | 怎么核 |
|---|---|---|---|
| Qwen3-Omni 时间分辨率：代码每秒 13 个时间 ID 的来历（`_get_feat_extract_output_lengths` 与 `get_rope_index`） | audio-tokens、卫星 qwen3-omni 01 | B1 | 读 `modeling_qwen3_omni_moe.py`，按代码写数字，论文值并列 |
| Qwen 模板的 `add_vision_id` 与「Picture k:」文本；多图时 max_pixels 按单张还是总量；各家图像标记 token；vLLM `limit_mm_per_prompt` 的检查位置 | input-sequence、vllm-media-path | B1 / B2 | 读 transformers `processing_qwen3_vl.py`、chat template、vLLM 文档与代码，写 `drafts/mm/refs/input-sequence.md` |
| Qwen3-VL 是否用 spatial-reset（HF 代码里 h / w 仍加了 start_position） | mrope | B1 | 对官方仓库或 vLLM 实现 |
| transformers main 里 Qwen2.5-VL `get_rope_index` 视频后文本起始位置的改动（`max(h,w)/merge` vs v4.51 的 `max+1`）是不是 bug | mrope、video-time | B1 / B2 | 对 git blame 与 issue |
| Qwen3.5、GLM-5.3-Flash 的层类型与 RoPE 字段（`[11,11,10]`、`qk_rope_head_dim: 0`、KDA / MLA 层数） | mrope、landscape | B1 | 重新取 HF config 到 `drafts/mm/refs/` |
| Qwen2.5-VL ViT intermediate size：论文 3456，config 3420 | image-cost | B1 | 以 config 为准，正文注明 |
| MiniCPM-V 4.6 的编码器与 LLM 参数、两档压缩率对应的 s²；Gemma 4 小编码器档的参数量 | image-cost、landscape | B1 / B4 | 读 HF config 与 Gemma 4 报告，R 标「我算的」 |
| Gemma 4 音频编码器：USM Conformer 从 680M 降到 305M、训练时冻结；12B 的原始波形投影 | audio-tokens、native-multimodal | B1 / B2 | 读 Gemma 4 §2.2–2.3 |
| FID、GenEval 的原始定义；CFG 对 FID 的影响要引哪张表 | diffusion-basics | B1 | 补读原文 |
| Qwen2.5-VL 的 4.1T 是否明说含图像 token | sequence-loss-packing | B1 | 读 2502.13923 预训练节，找不到只用 Qwen2-VL 的 1.4T |
| Molmo2 的 √n 权重是 per-token 还是 per-example（PDF 排版断开为「4 / √n」） | loss-normalization | B2 | 读 allenai/molmo 代码 |
| SigLIP 正文公式与 Algorithm 1 中 b 的符号不一致 | contrastive-encoder | B2 | 对 PDF 原图 |
| `Qwen3VLVideoProcessor` 默认值在 v5.22 是否已改为每帧封顶 | video-tokens | B2 | 看动笔时的 transformers 版本 |
| Gemini 音频是 25 还是 32 token/s（两页官方文档不一致） | video-tokens | B2 | 写明两处出处并列 |
| VLMEvalKit 与 lmms-eval 当前默认的抽取 / judge 模型版本 | vlm-eval | B2 | 读两仓库配置 |
| InternVL3.5 DvD 的加速表（§3.15）未拿到 | epd | B2 | 补读论文附录 |
| vLLM 对混合注意力模型的多模态前缀缓存实现 | vllm-media-path | B2 | 读 vLLM 源码 |
| 解码代价（GOP vs 采样间隔）缺一手出处 | vllm-media-path | B2 | 本地 torchcodec 实测 |
| Kosmos-2、PaliGemma 的单框 token 数与坐标顺序；Pix2Seq 的 bin 数 | coordinates | B3 | 对原文 |
| OmniDocBench v1.5 上 GLM-OCR 的报告值是 94.6（报告只给一位小数，94.62 无法确认）；dots.ocr、PaddleOCR-VL 的语种数与中英子集分数 | doc-parsing | B3 | 对一手报告 |
| 中文页的 ρ：同版面中文页的文本 token 数 | visual-text-compression | B3 | 用 tokenizer 实测 |
| GLM-4.1V Table 1 IoU 奖励的分母是预测框还是 GT 框 | rl-visual-rewards | B3 | 对原文 |
| 各家对感知题单独设窗口或降采样的做法 | rl-question-filtering | B3 | 对 survey §1.5 的出处 |
| R1V2 的 SFT 幻觉率（18.4% vs 12.1%） | hallucination | B3 | 以 Table 3 为准 |
| Mini-o3 组内均值与方差是否包含被掩掉的样本 | thinking-with-images | B3 | 读代码 |
| UI-TARS 历史截图保留几张（N）；GUI-G² 奖励公式；GUI agent prompt injection 的威胁模型与评测 | gui-agent-step | B3 | 对原文；prompt injection 补调研 |
| Step-Audio 系的文本 / 语音交错比例（Step-Audio 2 无具体数） | text-speech-timeline | B3 | 对报告 |
| LongCat Stage-1 的 a / b / c / d 各对应哪类 token；Qwen2.5-Omni / Qwen3-Omni 的 Talker 训练阶段；Qwen3-Omni「无退化」的对照条件；语音问答与音频理解的评测 | speech-lm-training | B3 | 读 2511.00279 §3.2.2、2503.20215、2509.17765；评测部分补调研 |
| TTS 质量指标（WER 用哪个 ASR、UTMOS 版本、SIM 用哪个说话人模型） | speech-detokenize | B2 | 补调研 |
| Step-Audio-R1 的 MGRD 机制 | rl-cot-less-seeing | B3 | 读 2511.15848 正文 |
| vLLM-Omni 论文未精读、`qwen3_omni_moe.yaml` stage 配置未取到 | omni-serving | B3 | 补读 |
| Megatron MIMO 代码路径；DistTrain 1172 vs 1176 GPU；MegaScale-Omni MFU「17.0% → 38.2%」的语义；重排与 loss 归一的关系 | encoder-placement、load-balance | B3 | 读代码与原图 |
| ColPali 的每页向量数与维度、VLM embedding / reranker 的代表工作与 benchmark | visual-retrieval | B4 | 补调研；对不上就撤篇（§7） |
| UI-TARS-2 长度自适应 λ 的形式；多轮 rollout 的框架写法 | gui-agent-training | B4 | 对原文与框架文档 |
| EasyR1 dummy ViT 前向的动机 | rl-recipes | B4 | 找 commit 或 issue |
| LlamaGen tokenizer rFID 0.94 vs 2.19；Show-o GenEval 0.53 vs 0.68 | gen-tokenizer、ar-image-gen | B4 | 对表头与版本 |
| FLUX.2 VAE 的 f8c32 是推断；FLUX.1 Kontext 的 RoPE 偏移写法 | gen-latent、dit | B4 | 读全文与代码 |
| π0 后续 arXiv 版本有没有修正符号；GR00T N1.6 发布时间 | vla-actions | B4 | 对原文 |
| Qwen3.5 删 DeepStack 的原因、Qwen3.5-Omni 是否开源与是否真有 Slow-Fast 视频编码 | 卫星 qwen-vl、landscape、§3.1 | B4 / 卫星 | 等报告；没有就标「只在代码里可见」 |
| 自算的成本账与 TP 通信 / 计算比（H100 F 与 NVLink BW 的取值）、Step3 ViT 约 4.3B | image-cost、encoder-placement、landscape | B1 / B3 | 附脚本，写明取值 |

### 6.4 写作约束

- 资料「中等」或「只读了摘要」的论文（VGPO、PVM、MoCA、2026 年的剪枝论文、vision token scaling law、快慢两层的几篇、MPIC / Kamera、Step-Audio-R1），写前读正文，否则只在正文列名不给数字。
- 标「需补调研」的篇与节（`mm-input-sequence`、`mm-visual-retrieval`、`mm-speech-lm-training` 的 Talker 训练与评测、`mm-speech-detokenize` 的指标一节、`mm-diffusion-basics` 的指标一节、`mm-gui-agent-step` 的 prompt injection、`mm-doc-parsing` 的多语言一节），先按 `/research-topic` 写 refs，再动笔。
- 只在 config 或代码里能看到的结论（Qwen3.5 清空 DeepStack、partial rotary [11,11,10]、GLM-5.3-Flash `qk_rope_head_dim: 0`、Gemma 3 图像 token 双向注意力、Kimi 系 LLM 侧 1D RoPE 或不加旋转）一律标出，不写成原因。
- 2026 年的 omni / 生成发布有一部分只来自二手来源，调研时 WebSearch 配额用尽，可能还有遗漏；写 B3、B4 前补查一次。
- 调研时下载的 31 份 HF config（Qwen3-VL / 3.5 / 3.8、Qwen3-Omni、Kimi-K3、GLM-5.3-Flash、MiMo-V2.5、Gemma 4 等）已存到 `drafts/mm/refs/configs/`（2026-10-02 快照）。processor / video processor 的 config 没存，引用前回 HF 核对最新版本。
- 改了前置或阅读路径就重跑 `python3 drafts/mm/depcheck.py`，输出 `errors 0` 才算过。
