# 连接器、融合方式与多模态位置编码

> 一手资料调研笔记（2026-10-02），供多模态专栏规划用，不是正文。
> 出处约定：论文写「简称 + arXiv 号 + §节 / Eq. / Table」，代码写「仓库 路径 函数名」，config 写「HF repo config.json 字段」。论文没写、我自己推的标「**（我的推算）**」或「**（我的解读）**」。只在代码或 config 里能看到的细节标「**（仅代码）**」「**（仅 config）**」。
> 本地缓存（session scratchpad，可能被清）：论文文本 `scratchpad/cf/*.txt`（PyMuPDF 转出，含 `=====PAGE n=====` 页标记），HF config `scratchpad/cfg/*.json`，transformers 代码 `scratchpad/code/`（main 分支，2026-10-02 拉取：`modeling_qwen2_vl.py`、`modeling_qwen3_vl.py`、`modeling_qwen3_5.py`、`modeling_qwen2_5_omni.py`、`modeling_qwen3_omni_moe.py`、`modeling_gemma3.py`、`image_processing_qwen2_vl.py`；InternVL3.5 的 `modeling_internvl_chat.py` 取自 HF repo）。
> 与兄弟调研 `drafts/mm/survey/vision-encoder.md` 的分工：token 数基本公式（patch/merge/分辨率预算）、ViT 内部 2D RoPE、encoder-free 的编码器侧归它；本文管「编码器输出之后、到 LLM 内部」这一段：连接器算子、视觉 token 进 LLM 的位置与方式、LLM 侧的多模态位置编码、LLM 内部的 token 剪枝。

## 0. 这一块回答 LLM 开发者的什么问题

读者懂 decoder-only LLM。编码器吐出一串向量以后，下面五个问题他答不上来：

1. **视觉向量怎么变成 LLM 能吃的 token，要不要压缩、用什么算子压。** 线性/MLP 投影、2×2 合并（pixel unshuffle）、可学习 query 的 cross-attention 重采样（Q-Former、Perceiver Resampler）、卷积式（C-Abstractor、LDP）。为什么 2024 年以后主流从 Q-Former 走回了「合并 + MLP」。
2. **视觉 token 从哪进 LLM。** 拼在输入序列里（decoder-only / 「late fusion」的主流形态）、走插进来的 cross-attention 层（Flamingo、Llama 3.2 Vision、2026 年的 MOSS-VL）、多层注入（DeepStack）、用模态专属参数处理（CogVLM visual expert、MoMa、Mixture-of-Transformers）。每种的 FLOPs 和 KV cache 账本不同，这是 LLM 开发者最能接上的部分。
3. **「early fusion / native multimodal」到底指什么。** 同一个词在 Chameleon、Shukor 的 scaling law、Llama 4 / Qwen3.5、Kimi K2.5 里是三种不同的意思。
4. **1D RoPE 怎么扩到图像和视频。** M-RoPE 把一个位置号拆成 (t, h, w) 三个，把频率槽分给三个轴；分法（连续切块 vs 交错）、位置号规则（图后文字从哪接着数）、时间轴怎么对齐真实时间（MRoPE 绝对时间、TMRoPE、文本时间戳）、以及 V2PE / VideoRoPE / HoPE / Circle-RoPE / MHRoPE 这些变体各改了哪一处。读者已经懂 1D RoPE 和 YaRN，这是最省力也最值钱的一章。
5. **视觉 token 太多时，能不能在 LLM 里面丢掉一部分。** FastV 一类方法的 FLOPs 账，以及它为什么常输给随机丢弃（RoPE 长程衰减造成的位置偏置、和 FlashAttention 不兼容）。

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 投影层（不压缩）

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 线性投影 | $H_v = W\cdot Z_v$，$Z_v$ 取 CLIP ViT 最后一层前后的 grid feature；stage 1 只训 $W$ | Liu et al., *Visual Instruction Tuning* (LLaVA), arXiv 2304.08485 (2023) §4.1 Eq.(1)，§4.2；github.com/haotian-liu/LLaVA |
| 两层 MLP | 线性换成 2 层 MLP（GELU），CLIP-ViT-L-336px → 24×24 = 576 token | Liu et al., *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5), arXiv 2310.03744 (2023) §3.3 |
| MLP + 归一化 | Qwen3-VL merger：LayerNorm → Linear(4·1152→4·1152) → GELU → Linear(→LLM hidden)；DeepStack 用的 merger 是 postshuffle norm（先拼 4 个再 LN） | transformers `models/qwen3_vl/modeling_qwen3_vl.py` `Qwen3VLVisionPatchMerger`（仅代码） |

### 1.2 token 压缩型连接器

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 空间合并 / pixel unshuffle（space-to-depth） | 相邻 $k\times k$ 个 patch 向量沿通道拼接，token 数 ÷ $k^2$，维度 × $k^2$，再接 MLP。业内叫「pixel shuffle」，实际是 PyTorch 的 `pixel_unshuffle` 方向 | InternVL 1.5：Chen et al., *How Far Are We to GPT-4V?*, arXiv 2404.16821 (2024) §3.1（448² tile → 1024 → 256）；InternVL `modeling_internvl_chat.py` `pixel_shuffle(x, scale_factor=0.5)`；Qwen2-VL：Wang et al., arXiv 2409.12191 (2024) §2.1（2×2 → 1，MLP）；Idefics3：Laurençon et al., arXiv 2408.12637 (2024) §2.1（364² → 169）；DeepSeek-VL2：Wu et al., arXiv 2412.10302 (2024) §2（27×27 → 14×14）；Kimi-VL：arXiv 2504.07491 (2025) §2（2×2）；DeepSeek-V4.1 3×3（站内 V4.1 第 7 篇） |
| 平均池化 | Gemma 3：896² → 64×64 = 4096 → 4×4 AvgPool → 256；LLaVA-OV 视频帧 2×2 双线性 → 196；Seed1.5-VL 2×2 平均池化 | Gemma Team, *Gemma 3 Technical Report*, arXiv 2503.19786 (2025) §2.1；transformers `modeling_gemma3.py` `avg_pool`；LLaVA-OneVision arXiv 2408.03326 附录 |
| Q-Former | 32 个可学习 query（32×768）与冻结 ViT 输出（257×1024）做 cross-attention，188M 参数，两阶段预训练（表示学习 + 生成学习），输出再线性投到 LLM | Li et al., *BLIP-2*, arXiv 2301.12597 (2023) §3.1；github.com/salesforce/LAVIS |
| Perceiver Resampler | 固定 64 个 latent query 通过若干 Transformer 层 cross-attend 视觉特征（含时间维），把变长特征压成定长；消融里优于同参数的 MLP 和普通 Transformer | Alayrac et al., *Flamingo*, arXiv 2204.14198 (2022) §2.1、§3.3 Table 3 row (vi)、附录 A.1.1；Idefics2 用 64 latent（arXiv 2405.02246 §3.3） |
| 单层 cross-attn 重采样 | Qwen-VL：256 个 query + 2D 绝对位置编码，单层 cross-attention；Aria：128 / 256 个 query 的 cross-attn + FFN | Bai et al., *Qwen-VL*, arXiv 2308.12966 (2023) §2.1；Li et al., *Aria*, arXiv 2410.05993 (2024) §2.2；HF `rhymes-ai/Aria` config `projector_patch_to_query_dict: {1225: 128, 4900: 256}`（仅 config） |
| 3D Resampler | 把相邻视频帧一起压：6 帧 448² → 64 token（常规 1536 = 6×256） | Yu et al., *MiniCPM-V 4.5*, arXiv 2509.18154 (2025) §2 |
| 卷积式（保局部性） | C-Abstractor：L 个 ResNet block → adaptive avg pool → L 个 ResNet block；D-Abstractor：deformable attention。论点：resampler 缺局部性，线性投影缺灵活性 | Cha et al., *Honeybee*, arXiv 2312.06742 (2023) §3 Fig.4a；MM1 最终也选 C-Abstractor（arXiv 2403.09611 §3.2） |
| 轻量下采样 | LDP：PW→GELU→PW，再两段 DW(stride 1/2)+PW+LN 残差，token ÷4；LDPv2：PW→2×2 AvgPool→PEG（DW 卷积）残差 | Chu et al., *MobileVLM*, arXiv 2312.16886 (2023) §3.4 Eq.(3)；*MobileVLM V2*, arXiv 2402.03766 (2024) §3.2 |
| 结构化视觉词表 | Ovis：每个 patch 先变成对视觉词表的概率分布，再查表加权得到嵌入，模仿文本 embedding 的「查表」结构 | Lu et al., *Ovis*, arXiv 2405.20797 (2024) §3；Ovis2.5 arXiv 2508.11737 (2025) |
| 多编码器 + 空间感知聚合 | SVA：每个 query 只聚合对应空间窗口内多个编码器的特征，并在 LLM 多层重复聚合 | Tong et al., *Cambrian-1*, arXiv 2406.16860 (2024) §4 |
| 内容自适应压缩率 | ViR：每个 448 tile 由 router 决定走 1/4（256 token）还是 1/16（64 token）的 pixel shuffle，用一致性蒸馏（ViCO）训 | Wang et al., *InternVL3.5*, arXiv 2508.18265 (2025) §2.1、§2.3 |
| 极端压缩 | LLaVA-Mini：在 LLM 前用 modality pre-fusion 把信息灌进文本，再只给 1 个视觉 token；Matryoshka：同一模型支持多级池化粒度 | Zhang et al., arXiv 2501.03895 (2025)；Cai et al., *Matryoshka Multimodal Models*, arXiv 2405.17430 (2024) |
| encoder-free 的连接器 | 连接器退化成一个大 matmul：Gemma 4 12B 把 48×48×3 RGB patch 直接投到 LLM（35M 参数），加 2D 坐标位置嵌入后 LayerNorm | Gemma Team, *Gemma 4 Technical Report*, arXiv 2607.02770 (2026-06) §2.3（编码器侧细节见 vision-encoder 调研篇 G） |

### 1.3 融合位置：视觉 token 从哪进 LLM

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 输入端拼接（decoder-only，自注意力融合） | 视觉 token 替换文本序列里的占位符，与文本一起走每层 self-attention 与 FFN | LLaVA 系；Qwen-VL 系；InternVL 系；NVLM-D（Dai et al., *NVLM*, arXiv 2409.11402 (2024) §4.2） |
| gated cross-attention 层 | 在冻结 LM 层之间插 GATED XATTN-DENSE：$y \leftarrow y + \tanh(\alpha_{xattn})\cdot \mathrm{Attn}(q{=}y, kv{=}x)$，$y \leftarrow y + \tanh(\alpha_{dense})\cdot \mathrm{FFW}(y)$，$\alpha$ 初始化为 0；文本 token 只看「最近的前一张图」 | Flamingo arXiv 2204.14198 §2.2、Fig.4 伪代码、附录 A.1.3 |
| 大规模 cross-attn 适配器 | Llama 3 视觉：每 4 层 self-attn 后插一层 cross-attn（GQA），405B 上 cross-attn 层约 100B 参数；图像编码器 ViT-H/14 630M + 8 层 gated self-attn = 850M，取第 4/8/16/24/31 层 + 最后层特征拼成 7680 维 | Llama Team, *The Llama 3 Herd of Models*, arXiv 2407.21783 (2024) §7.2；Llama 3.2 Vision 即此方案的发布版（模型卡受限未直接核对 config，未核实） |
| decoder-only vs cross-attn 的系统对比 | NVLM-D / NVLM-X / NVLM-H 三种同底座对比；X 每 6（34B）/ 8（72B）层插一层，共 10 层；H 把缩略图走 self-attn、tile 走 cross-attn | NVLM arXiv 2409.11402 §4.3–4.5，Table 3 |
| 冻结 vs 解冻下的对比 | Idefics2 Finding 2：冻结单模态骨干时 cross-attn 更好；训练骨干时 fully autoregressive 更好（即使参数更少） | Laurençon et al., *What matters when building vision-language models?*, arXiv 2405.02246 (2024) §3.2 |
| cross-attn 的 2026 回潮（流式） | MOSS-VL：Qwen3-8B 的 36 层 self-attn + 12 层 tanh 门控 cross-attn（每 4 层一层），视觉 token 不进解码序列；新帧只追加到 cross-attn cache；提出 XRoPE 给 cross-attn 加位置；TTFT 相对同底座 Qwen3-VL-8B 的优势随视觉上下文从 2.8× 涨到 5.1× | MOSS-VL Technical Report, arXiv 2608.15045 (2026-08) §2 |
| 多层注入（DeepStack） | 原版：高分辨率图的 token 按空间 dilation 分成 n 组，与全局 token 等长，残差加到 LLM 前 n 层的视觉位置上：$H^V_i = P^V_i(H^V_{i-1}) + X^{stack}_i$；不增加序列长度 | Meng et al., *DeepStack*, arXiv 2406.04334 (2024) §3.2 Eq.(4)(5)、Algorithm 1 |
| DeepStack 的 Qwen3-VL 变体 | 不用多尺度输入，改取 ViT 第 8/16/24 层特征，各过一个独立 merger，残差加到 LLM 第 0/1/2 层输出的视觉位置；15B-A2B 内部模型 200B token 预训练消融 AVG 74.7 → 76.0 | Qwen Team, *Qwen3-VL Technical Report*, arXiv 2511.21631 (2025-11) §2.2、§5.12.2 Table 12；HF `Qwen/Qwen3-VL-8B-Instruct` config `deepstack_visual_indexes: [8,16,24]`；`modeling_qwen3_vl.py` `_deepstack_process`（仅代码：注入发生在第 `layer_idx` 层输出之后） |
| DeepStack 被拿掉 | Qwen3.5 / 3.6 / 3.8 的 config 里 `deepstack_visual_indexes: []`，`modeling_qwen3_5.py` 里没有 deepstack 路径 | HF `Qwen/Qwen3.5-397B-A17B`、`Qwen/Qwen3.6-35B-A3B`、`Qwen/Qwen3.8-27B` config（仅 config；官方未见解释，未核实原因） |
| 图像 token 的注意力掩码 | Gemma 3：同一张图内的 token 双向注意力，图与图之间仍因果（仅代码，报告未写）；ZAYA1-VL、NEO 也在 LLM 内对图像 token 双向 | transformers `modeling_gemma3.py` `get_block_sequence_ids_for_mask`；ZAYA1-VL arXiv 2605.08560 (2026-05) 摘要；NEO arXiv 2510.14979 (2025) §3 |

### 1.4 早融合 / 原生多模态

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 离散 token 早融合 | 图像 VQ tokenizer：512² → 1024 个离散 token，码本 8192，与文本共享 65,536 词表；所有权重跨模态共享导致 logit 范数「竞争」，靠 QK-Norm、norm reordering、z-loss 稳住 | Chameleon Team, *Chameleon*, arXiv 2405.09818 (2024) §2.1、§2.3；Emu3 arXiv 2409.18869 (2024)；Emu3.5 arXiv 2510.26583 (2025-10，IBQ tokenizer，f=16，码本扩到 131,072，>10T token 交错数据) |
| 原生多模态 scaling law | 457 个模型：early fusion（只有一个线性 patchify 层）与 late fusion（ViT + decoder）的 loss–compute 指数几乎相同（−0.0492 vs −0.0494）；early fusion 的 compute-optimal 更偏数据（$N/D \propto C^{0.053}$ vs $C^{0.076}$）；MoE 专家自发按模态特化，首尾层最明显；modality-agnostic 路由优于预设的 modality-aware 路由 | Shukor et al., *Scaling Laws for Native Multimodal Models*, arXiv 2504.07951 (2025) Fig.1、Table 2、§4 |
| 产品语境的「early fusion」 | Llama 4：「early fusion to seamlessly integrate text and vision tokens into a unified model backbone」，编码器仍是 MetaCLIP 改的 ViT；Qwen3.5：model card 写「Early fusion training on multimodal tokens」，config 仍有 27 层 1152 宽 ViT + 2×2 merger | Meta blog *The Llama 4 herd* (2025-04-05)；HF `Qwen/Qwen3.5-397B-A17B` model card + config（2026-02） |
| 训练时序意义上的「early fusion」 | Kimi K2.5：固定总视觉/文本 token 预算，比较「何时开始混入视觉、比例多少」：0% 时刻 10:90 混入优于 50% 时刻 20:80 与 80% 时刻 50:50 | Kimi Team, *Kimi K2.5*, arXiv 2602.02276 (2026-02) §2.1 Table 1 |
| 术语框架 | late / mid / early fusion 的形式定义（mid = 有共享主干但保留显式模态边界） | An et al., *Toward Native Multimodal Modeling: A Roadmap*, arXiv 2605.25343 (2026-05) §1 Fig.1 |
| 单体（monolithic）路线 | 视觉专家嵌进 LLM、冻结语言部分做增量训练；NEO 用 pre-Buffer + post-LLM 的统一原语 | Mono-InternVL arXiv 2410.08202 (2024)；Diao et al., NEO arXiv 2510.14979 (2025) |

### 1.5 模态专家

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| visual expert（硬路由，按 token 类型） | 每层给图像 token 一套与 LM 同形、从 LM 初始化的 QKV 和 FFN：$Q=\mathrm{concat}(X_I W_I^Q, X_T W_T^Q)$，注意力仍在全序列上算；语言参数冻结 | Wang et al., *CogVLM*, arXiv 2311.03079 (2023) §2.1 Eq.(1)–(5) |
| 模态分组 MoE | 专家分成文本组、图像组，组内学习路由：1.4B、4+4 专家、1T token 下 FLOPs 节省 3.7×（文本 2.6×、图像 5.2×），优于 8 个混合专家的 3× | Lin et al., *MoMa*, arXiv 2407.21770 (2024) 摘要、§2 |
| Mixture-of-Transformers | 按模态拆开所有非 embedding 参数（FFN、注意力投影、LayerNorm），全局 self-attention 共享；Chameleon 7B 设定下用 55.8% FLOPs 达到 dense 基线 | Liang et al., *Mixture-of-Transformers*, arXiv 2411.04996 (TMLR 2025) 摘要、§3 |
| 理解/生成两套专家 | BAGEL：两个 transformer expert（理解、生成），共享 self-attention，「bottleneck-free」 | Deng et al., *Emerging Properties in Unified Multimodal Pretraining* (BAGEL), arXiv 2505.14683 (2025) §2 |
| 模态无关 MoE 中涌现的特化 | Aria：66 专家（2 共享 + 6 路由激活），不做模态硬分配，统计显示多数层出现视觉特化专家 | Aria arXiv 2410.05993 §2.1、§4.2 Fig.1 |
| MoE 底座的 VLM | DeepSeek-VL2（DeepSeekMoE，`n_routed_experts=72`，`topk_method=noaux_tc`）；Kimi-VL（64 专家 6 激活）；Qwen3-VL-235B-A22B（128 专家 8 激活）。共同点：路由不看模态 | HF config（仅 config）；DeepSeek-VL2 arXiv 2412.10302；Kimi-VL arXiv 2504.07491 |
| 分模态负载均衡 | DeepSeek-V4.1：无辅助损失均衡的 bias 分文本 `bias` 和视觉 `bias_vl` 两套 | 站内 V4.1 PLAN 第 7 篇 |
| 2026 的路由研究 | Routing Distraction：图像输入在中间层把路由从「领域推理专家」拉开，导致「看见了但不推理」；SMoES：软模态分数 + 专家分箱对齐 EP 部署，EP 通信降 56.1%；ZAYA1-VL：不加专家，给 LLM 加 vision-specific LoRA | arXiv 2604.08541 (2026-04)；arXiv 2604.23996 (2026-04)；arXiv 2605.08560 (2026-05) |

### 1.6 多模态位置编码（LLM 侧）

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 1D 拉平 | 所有 token 一条线连续编号；InternVL、DeepSeek-VL2、Kimi-VL/K2.5（MLA 的 decoupled RoPE，`qk_rope_head_dim=64`）、LLaVA 系都是这种 | 各自 config（Kimi-VL/K2.5 text_config 是 DeepseekV3 结构，`rope_scaling` 为 null/yarn，无 mrope 字段，仅 config） |
| 所有图像 token 共享一个位置号 | CogVLM：图像 token 共享单个 position id，理由是 ViT 已编码空间位置、避免远距离衰减 | CogVLM arXiv 2311.03079 §2.1 「Position embedding」 |
| M-RoPE | 位置号拆成 (t, h, w)；文本三者相同 ⇒ 退化为 1D RoPE；图像 t 常数、h/w 取网格坐标；视频 t 按帧递增；下一个模态从上一个模态最大位置号 +1 开始；频率槽连续切块分给 t/h/w，Qwen2-VL `mrope_section=[16,24,24]` | Qwen2-VL arXiv 2409.12191 §2.1、§3.3.2 Table 8；HF config；`modeling_qwen2_vl.py` `apply_multimodal_rotary_pos_emb`（`freq.split(mrope_section)` 后 `m[i % 3]`） |
| 时间对齐到绝对时间 | Qwen2.5-VL：t 的间隔由真实时间决定（`tokens_per_second=2`），适配动态 FPS | Qwen2.5-VL arXiv 2502.13923 §2.1.3；HF config `vision_config.tokens_per_second: 2` |
| TMRoPE（音视频） | Qwen2.5-Omni：音频每 40ms 一个时间号（t=h=w），视频帧的时间号也按 40ms 换算；音视频按 2 秒切块，块内先视觉后音频交错 | Xu et al., *Qwen2.5-Omni*, arXiv 2503.20215 (2025-03) §2.2；HF config `position_id_per_seconds: 25`, `seconds_per_chunk: 2` |
| TM-RoPE（Qwen3-Omni） | 改为交错分配 24/20/20；每个时间号 80ms；取消固定 2 秒切块，直接按绝对时间号对齐 | Qwen3-Omni arXiv 2509.17765 (2025-09) §2.3；HF config `position_id_per_seconds: 13`（13/s ≈ 76.9ms，与论文 80ms 有出入，见 §9） |
| interleaved MRoPE（MRoPE-I） | 频率槽按 t,h,w,t,h,w… 轮转分配，每个轴都拿到高到低全频谱；配合 spatial-reset（每个视觉内容的 h/w 从 0 开始）；另一变体 MHRoPE 按注意力头分轴 | Huang et al., *Revisiting Multimodal Positional Encoding in Vision-Language Models*, arXiv 2510.23095 (ICLR 2026) §2.3–2.5；github.com/JJJYmmm/Multimodal-RoPEs |
| Qwen3-VL 的落地 | interleaved，`mrope_section=[24,20,20]`，`rope_theta=5e6`；视频放弃绝对时间 MRoPE，改每个时间片前插文本时间戳 `<3.0 seconds>`（训练时秒与 HMS 两种格式） | Qwen3-VL arXiv 2511.21631 §2.1、§2.3；`modeling_qwen3_vl.py` `recomposition_frequencies`、`get_rope_index` |
| Qwen3.5 的落地 | partial rotary：head_dim 256 × 0.25 = 64 维参与旋转，32 个频率槽按 `[11,11,10]` 交错；`rope_theta=1e7` | HF `Qwen/Qwen3.5-397B-A17B` config（仅 config）；`modeling_qwen3_5.py` |
| GLM-4.1V/4.5V | LLM 侧 3D-RoPE（config `mrope_section=[8,12,12]`，`partial_rotary_factor=0.5`）；视频每帧后插时间戳字符串 token（早于 Qwen3-VL） | Hong et al., *GLM-4.5V and GLM-4.1V-Thinking*, arXiv 2507.01006 (2025-07) §2；HF `zai-org/GLM-4.5V` config |
| V2PE | 视觉 token 的位置增量 $\delta<1$，$\delta$ 训练时每张图从 $\{1,1/2,\dots,1/256\}$ 随机取，推理时按长度选 | Ge et al., *V2PE*, arXiv 2412.09616 (2024) §3 Eq.(5)(6)；InternVL3 采用（arXiv 2504.10479 §2.1） |
| VideoRoPE | LTA：时间轴放最低频；DL：对角布局，帧中心块位置 (t,t,t)；ATS：视觉时间索引乘缩放 δ；提出带干扰的 V-NIAH-D | Wei et al., *VideoRoPE*, arXiv 2502.05173 (ICML 2025) §4 Eq.(7) |
| HoPE | 证明任意固定时间频率在足够长上下文下违反「semantic preference」（Thm 3.1）；空间 x/y 交错占前 96 维高频，最低频 32 维置零（NoPE）；动态时间缩放 DTS | Li et al., *HoPE*, arXiv 2505.20444 (2025) §3.2、§4.1 |
| Circle-RoPE | 定义 Per-Token Distance（PTD），PTD=0 消除跨模态位置偏置；把图像坐标映射到与文本轴正交的圆环上（锥形几何）；AGE 在层间交替 Circle-RoPE 与普通网格 | Wang et al., arXiv 2505.16416 (ICML 2026 版) |
| VRoPE | 对称重排消除空间注意力偏置 + 视频-文本过渡连续 | Liu et al., arXiv 2502.11664 (2025) |
| Native-RoPE（NEO） | 不切分 LLM 原有 head 维：T 用原 head 维，额外增加 H/W 的 Q/K head 维（约 +10% 参数），各自独立 base；文本 H/W 置零 | NEO arXiv 2510.14979 §3.1 Eq.(2) |
| XRoPE（cross-attn 位置） | 给 cross-attention 通道加 3 轴 RoPE：文本 $(x,x,x)$，帧 patch $(t, t+a, t+b)$ | MOSS-VL arXiv 2608.15045 §2 Eq.(1) |
| 不加位置编码的层 | Llama 4 iRoPE：交错使用无位置嵌入的注意力层 + 推理时注意力温度缩放；Gemma 4 全局层用 p-RoPE（p=0.25） | Meta Llama 4 blog (2025-04-05)；Gemma 4 arXiv 2607.02770 §2；p-RoPE 背景见站内 `drafts/llm-arch/refs/positional-encoding.md` §2.17 |

### 1.7 高分辨率策略（LLM 侧的序列布局）

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 切块起源 | LLaVA-1.5-HD：把图切成编码器原生分辨率的块分别编码，拼回特征图，再加一个下采样全图 | LLaVA-1.5 arXiv 2310.03744 §3.4 Fig.2 |
| AnyRes | LLaVA-NeXT：网格 {2×2, 1×{2,3,4}, {2,3,4}×1}，最高 672²/336×1344/1344×336；LLaVA-OV 给出 $L=(a\times b+1)\times T$ 与阈值 $\tau$ 下的双线性降采样 Eq.(2)，AnyRes-Max-9 最多 (1+9)×729 = 7290 | LLaVA-NeXT blog (2024-01-30)；LLaVA-OneVision arXiv 2408.03326 §3 Eq.(2)、附录 |
| 动态切块 + 缩略图 | InternVL 1.5：448² tile，训练 1–12 块（35 种宽高比），测试零样本到 40 块；宽高比按绝对差匹配，平局取「不超过原图面积两倍」的；加 448² 缩略图；训练 256–3328 token，测试最多 10,496 | InternVL 1.5 arXiv 2404.16821 §3.3 |
| tile 标记 | NVLM：1-D 文本 tile tag `<tile_1>…<tile_k><tile_global>`，OCRBench 806，优于 2-D grid tag 787、无 tag 728；Idefics3 每行 tile 后插 `\n` 并在 tile 前加位置文本；DeepSeek-VL2 用 `<tile_newline>` 与 `<view_separator>` | NVLM arXiv 2409.11402 §4.2 Table 1；Idefics3 arXiv 2408.12637 §2.1；DeepSeek-VL2 arXiv 2412.10302 §2 |
| 重叠切块 | Molmo：相邻 crop 重叠，重叠区不送进连接器 | Deitke et al., *Molmo and PixMo*, arXiv 2409.17146 (2024) §2 Fig.3 |
| 原生分辨率 | NaViT 打包 + 2D RoPE；Qwen2-VL `smart_resize` 把边长取整到 28 的倍数并夹在 min/max_pixels 之间（编码器侧细节归 vision-encoder 调研） | NaViT arXiv 2307.06304；`image_processing_qwen2_vl.py` `smart_resize` |
| Pan & Scan | Gemma 3：推理时可选的自适应裁剪，弥补固定 896² 编码器 | Gemma 3 arXiv 2503.19786 §2.1 |

### 1.8 LLM 内部的视觉 token 剪枝

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 按注意力分数在第 K 层丢 R% | FastV：第 K 层按「其他 token 给它的平均注意力」排序，丢掉最低的 R%；观察：LLaVA-1.5 第 2 层之后图像 token 平均注意力仅为 system prompt 的 0.21% | Chen et al., *An Image is Worth 1/2 Tokens After Layer 2* (FastV), arXiv 2403.06764 (ECCV 2024) §3、§4.1–4.2 |
| 分阶段金字塔丢弃 | PyramidDrop：前向分若干 stage，每段末按最后一个指令 token 的注意力丢 $(1-\lambda)$ | Xing et al., arXiv 2410.17247 (2024) §3 |
| 文本引导 + 回收 | SparseVLM：用与视觉相关的文本 token 做 rater，按注意力矩阵秩自适应决定每层丢多少，被丢的 token 聚合回收 | Zhang et al., arXiv 2410.04417 (2024) §3 |
| 进 LLM 之前剪 | VisionZip：用 ViT 的 [CLS]/注意力选 dominant token + 合并 contextual token；LLaVA-PruMerge | Yang et al., arXiv 2412.04467 (2024)；Shang et al., arXiv 2403.15388 (2024) |
| 对注意力打分的批评 | Feather：RoPE 长程衰减让离文本近的图像底部 token 得分高，早层剪枝几乎剪光图像上半部，定位任务掉得厉害；benchmarks 测不出来 | Endo et al., *Feather the Throttle*, arXiv 2412.13180 (2024) §3 |
| 「随机都比你强」 | 很多方法在 75%/87.5% 剪枝率下不如随机丢弃和第 2 层平均池化；注意力打分与 FlashAttention 冲突；提出去重比找「重要 token」更关键 | Wen et al., *Token Pruning in MLLMs: Are We Solving the Right Problem?*, arXiv 2502.11501 (2025)；DART：*Stop Looking for Important Tokens…*, arXiv 2502.11494 (2025) |
| 2026 走向 | 文本引导要推迟到中间层（2609.34861）；剔除高范数 sink token（SinkPruner 2609.01004）；在线自蒸馏让模型适应极少 token（LT-OPD，Qwen3.5-4B，2609.32353）；KV cache 剪枝（VisCache 2608.24063）；论文量极大（arXiv 9 月一个月就有数十篇） | 见 §8 |

## 2. 值得在文章里推导的东西

### 2.1 「2×2 合并 + Linear」就是 stride-2 的 2×2 卷积（连接器的统一视角）

骨架：
1. 设 ViT 输出网格特征 $f_{i,j}\in\mathbb{R}^{d}$。2×2 合并把 $(2u,2v),(2u,2v{+}1),(2u{+}1,2v),(2u{+}1,2v{+}1)$ 四个向量拼成 $x_{u,v}\in\mathbb{R}^{4d}$。
2. 接一个线性层 $W\in\mathbb{R}^{D\times 4d}$，按列分块 $W=[W_{00},W_{01},W_{10},W_{11}]$，则 $Wx_{u,v}=\sum_{a,b\in\{0,1\}} W_{ab} f_{2u+a,2v+b}$。
3. 这正是 kernel 2×2、stride 2、输入通道 $d$、输出通道 $D$ 的卷积。MLP 版本是这个卷积后面接逐点 GELU + Linear。
4. 对照：平均池化是 $W_{ab}$ 全相等的特例（$W_{ab}=\tfrac14 W'$），丢掉了「四个位置各自一套权重」的自由度；C-Abstractor 是在池化前后加 ResNet block；Q-Former/Perceiver 是把固定的空间分组换成学出来的软分组（注意力权重）。
5. 结论（**我的解读**）：「pixel shuffle」类连接器的表达力介于平均池化和 resampler 之间，并且保留了局部性和网格结构，这是它能配合 2D 位置编码（M-RoPE 的 h/w 坐标）的前提；resampler 的输出 query 没有网格坐标，M-RoPE 无处可用。
- 出处：InternVL `pixel_shuffle` 代码（`view`+`permute` 实现，`ps_version='v1'` 时 h/w 未换回、图像被转置，代码里有 warning，**仅代码**）；Qwen2-VL 的 merger 只做 `view(-1, hidden*4)`，之所以能直接 view，是因为 processor 已把 patch 按 `[grid_h/2, grid_w/2, 2, 2]` 顺序排好（`image_processing_qwen2_vl.py` `patchify` 的 `permute(0,2,5,3,6,1,4,7)`，**仅代码**）。

### 2.2 cross-attention 重采样的复杂度与「固定 token 数」

骨架：$N_q$ 个可学习 query、$N_v$ 个视觉特征、维度 $d$。单层 cross-attn 的 FLOPs ≈ $2N_q N_v d$（$QK^\top$）+ $2N_q N_v d$（乘 $V$）+ K/V 投影 $4N_v d^2$。输出长度恒为 $N_q$，与分辨率无关（BLIP-2：32；Flamingo：64；Qwen-VL：256；Aria：128/256）。
- 推出的取舍：分辨率翻倍 $N_v$×4，连接器开销线性涨，LLM 侧 token 数不变 ⇒ 对 OCR 这类「信息量随分辨率涨」的任务是硬瓶颈。Idefics3 正是因为 OCR 才把 64-token perceiver 换成 169-token pixel shuffle（arXiv 2408.12637 §2.1），MM1 的结论是「token 数与分辨率最重要，连接器类型影响很小」（arXiv 2403.09611 §3.2 VL Connector Lesson）。
- Flamingo 的初始化恒等：$\tanh(0)=0$ ⇒ 初始时每个 GATED XATTN-DENSE 块输出等于输入，模型等于原 LM。消融：去掉 0 初始化 tanh 门控总分降 4.2% 且训练不稳；每 4 层插一层比每层插训练快 66%、总分只降 1.9%（Flamingo §3.3）。

### 2.3 融合位置的 FLOPs 与 KV cache 账本（decoder-only vs cross-attn vs DeepStack）

记 LLM 层数 $L$、隐藏维 $d$、每层 dense 参数 $P$（FFN + 注意力投影）、视觉 token $N_v$、文本 token $N_t$、每 $k$ 层插一层 cross-attn。
1. decoder-only：每层 matmul $\approx 2P(N_v+N_t)$，注意力 $\approx 2(N_v+N_t)^2 d$（因果取半前为 $4(\cdot)^2d$）；KV cache 每层存 $N_v+N_t$ 个位置。
2. cross-attn：self-attn/FFN 只过 $N_t$；cross-attn 层数 $L/k$，每层 K/V 投影 $\approx 4N_v d\,d_{kv}$、注意力 $\approx 4N_t N_v d$；视觉 K/V 只在 $L/k$ 层存，并且对一张图只算一次。
3. 推出：decoder-only 的视觉开销 $\propto L\cdot N_v\cdot P$，cross-attn 的 $\propto (L/k)\cdot N_v\cdot d\,d_{kv}$。高分辨率（$N_v$ 大）时差距最大，这就是 Llama 3 §7 列的第 (4) 条理由「不必让全分辨率图像过 LLM 的 FFN」，也是 MOSS-VL 的 TTFT 优势随视觉上下文从 2.8× 增到 5.1× 的来源。
4. 代价：cross-attn 层是新增参数（405B 上约 100B，Llama 3 §7.2）；文本只能通过少数层「看」图，NVLM 的结论是 cross-attn 的 NVLM-X 在高分辨率下算得省，decoder-only 的 NVLM-D 在 OCR 上更准、多模态推理更统一（§1 贡献 1）。
5. 对数验证：NVLM 34B SFT 吞吐（128×H100）：NVLM-X 50.6 samples/s（LLM 序列 1024）、NVLM-D 28.8（1024 + 256×7 = 2816）、NVLM-H 36.2（1024 + 256 = 1280）（Table 3）。可让读者用上面的公式估比例：$2816/1024 \approx 2.75$ 倍序列，吞吐比 $50.6/28.8 \approx 1.76$（**我的推算**：差异来自 X 的 cross-attn 开销和非 LLM 部分的固定开销）。
6. DeepStack：序列长度不变，额外开销只是 3 个 merger 和 3 次逐位置加法；Qwen3-VL 的 3 个 deepstack merger 每个形状同主 merger（4·1152 → 4·1152 → $d$），**参数量可从 config 算出（我的推算）**。

### 2.4 M-RoPE 的推导：从 1D RoPE 到三轴位置号

前置：站内 `drafts/llm-arch/refs/positional-encoding.md` §2.3–2.4 已推出 $R_m^\top R_n=R_{n-m}$。
1. 1D RoPE：第 $j$ 个频率槽（$j=0,\dots,d/2-1$）的旋转角是 $p\,\theta_j$，$\theta_j=b^{-2j/d}$。
2. M-RoPE：给每个 token 三个位置号 $\mathbf{p}=(p^t,p^h,p^w)$，再给每个频率槽指定一个轴 $a(j)\in\{t,h,w\}$，旋转角改为 $p^{a(j)}\theta_j$。
3. 内积：$q^\top R(\mathbf p_m)^\top R(\mathbf p_n) k=\sum_j \mathrm{Re}\big[\tilde q_j \overline{\tilde k_j}\, e^{\,i(p_n^{a(j)}-p_m^{a(j)})\theta_j}\big]$，每个槽只依赖本轴的相对位置 ⇒ 相对性按轴成立。
4. 文本 $p^t=p^h=p^w=p$ ⇒ 每个槽的角度都是 $p\theta_j$，与 1D RoPE 逐位相等 ⇒ 纯文本行为不变（Qwen2-VL §2.1 的说法，这里给出一行证明）。
5. 位置号规则（Qwen3-VL `get_rope_index` / `get_vision_position_ids`，**仅代码**）：图像 $p^t=s$，$p^h=s+r$，$p^w=s+c$（$s$ 是起始号，$r,c$ 是合并后的行列）；图像结束后文本从 $s+\max(H',W')$ 接着数（代码 `current_pos += max(grid_h, grid_w) // spatial_merge_size`）。
6. 推出「位置号增长变慢」：1D 拉平时一张 $H'\times W'$ 的图消耗 $H'W'$ 个位置号，M-RoPE 只消耗 $\max(H',W')$。例：Qwen3-VL 1024² 图（patch 16、merge 2 ⇒ 32×32 = 1024 token），1D 消耗 1024，M-RoPE 消耗 32（**我的推算**）。这是 Qwen2-VL 说 M-RoPE「reduces the value of position IDs… extrapolate to longer sequences」的定量版；Qwen2-VL 训练每视频 16K token、推理到 80K 仍稳（§3.3.2 Fig.5）。
7. 代价（MHRoPE 论文 Eq.(3)(4)）：不做 spatial-reset 时视频里同一物体的相对位置是 $(\Delta t,\Delta t+\Delta h,\Delta t+\Delta w)$，时空耦合；spatial-reset 后变成 $(\Delta t,\Delta h,\Delta w)$。注意 Qwen3-VL 的 HF 代码里 h/w 仍加了 `start_position`，**没有** spatial-reset（**仅代码，我的解读**）。

### 2.5 频率分配：连续切块 vs 交错（为什么 Qwen3-VL 要改）

骨架（数字均为 **我的推算**，由 config 的 `rope_theta`、`head_dim`、`mrope_section` 代入 $\theta_j=b^{-2j/d}$）：
1. Qwen2-VL：$b=10^6$，$d=128$，`[16,24,24]` 连续切块 ⇒ t 拿槽 0–15（最高频，$\theta\in[0.039,1]$），h 拿 16–39（$\theta\in[2.2\times10^{-4},0.032]$），w 拿 40–63（$\theta\in[1.2\times10^{-6},1.8\times10^{-4}]$）。
2. 后果一：w 轴最高频的槽 $\theta_{40}\approx1.8\times10^{-4}$，一张 45 列的图横向最大相对旋转仅约 0.008 rad，h 轴是 1.42 rad ⇒ 宽、高两个空间轴的衰减速率完全不对称（MHRoPE §2.3.2 Fig.4a 的定性结论）。
3. 后果二：t 全在高频，时间方向衰减快，长视频差（VideoRoPE Fig.4、Qwen3-VL §2.1）。
4. 交错：槽 $j$ 分给 $j \bmod 3$ 对应的轴，Qwen3-VL `recomposition_frequencies` 里 h 取 `slice(1, 3·20, 3)`、w 取 `slice(2, 3·20, 3)`，其余给 t ⇒ t 得 24 个槽（含 60–63 四个最低频），h、w 各 20 个，每个轴都覆盖从约 0.6–1 到约 $10^{-6}$ 量级的全频带（$b=5\times10^6$）。
5. Qwen3.5：partial rotary 64 维 ⇒ 32 个槽，`[11,11,10]` ⇒ t 槽 {0,3,…,30}，h 槽 {1,4,…,31}，w 槽 {2,5,…,29}（**仅 config + 代码推算**）。
6. 交错的附带好处：频谱均匀，和 NTK-aware / YaRN 这类「按频率重缩放」的外推方法兼容（MHRoPE §2.3.3、附录 D.3）——可直接链接站内 RoPE 外推笔记 §2.9–2.13。
7. 变体对照只需写成「位置号设计 × 频率分配」两张表：VideoRoPE（t 放最低频 + 对角布局 + δ 缩放）、HoPE（最低频置零 = 对 t 用 NoPE；Thm 3.1：任何固定频率在超过临界长度 $L_c$ 后都违反 semantic preference）、MHRoPE（按头分轴）、Native-RoPE（加 head 维而不是切 head 维）、Circle-RoPE（图像坐标放到与文本轴正交的圆环，PTD=0）。

### 2.6 时间轴：三种做法的位置号公式

1. 帧序号：Qwen2-VL，$p^t$ 每帧 +1（两帧合成一个 temporal patch，`temporal_patch_size=2`）。
2. 绝对时间：Qwen2.5-VL / Omni，$p^t = \lfloor \text{秒} \times r \rfloor$。transformers 注释给的例子：`tokens_per_second=25`、`temporal_patch_size=2`、`fps=1` ⇒ 相邻 temporal patch 的 $p^t$ 间隔 $25\times2/1=50$（`modeling_qwen2_5_omni.py` `get_rope_index` docstring，**仅代码**）。Qwen2.5-Omni 每个时间号 40ms（25/s）；音频编码器每帧约 40ms，因此音频 token 与时间号一一对应（§2.2）。
3. 文本时间戳：Qwen3-VL 把视频按时间片拆成多段 grid（代码里 `video_grid_thw` 按 t 拆成 t 个 `t=1` 的 grid），每段前插 `<3.0 seconds>`；绝对时间方案被放弃的两条理由：长视频的 $p^t$ 又大又稀疏、需要各种 fps 的均匀采样数据（Qwen3-VL §2.3）。GLM-4.1V 更早（2025-07）就这么做（arXiv 2507.01006 §2）。
- 推导点：绝对时间方案下，1 小时视频 $p^t$ 最大 $3600\times r$；$r=25$ 时 90,000，远超图像 h/w 的几十量级——这就是「稀疏」的定量含义（**我的推算**）。
- TMRoPE 交错：2 秒块内「先视觉后音频」，块内视觉 token 的 $p^t$ 与音频 token 的 $p^t$ 在同一绝对时间刻度上；Qwen3-Omni 取消 2 秒块（§2.3）。

### 2.7 V2PE：分数位置增量

$p_i=p_{i-1}+\begin{cases}1 & x_i\text{ 是文本}\\ \delta & x_i\text{ 是视觉}\end{cases}$，$\delta\in\{1,\tfrac12,\dots,\tfrac1{256}\}$（V2PE Eq.(5)(6)）。推导点：一张 $N_v$ token 的图只消耗 $\delta N_v$ 个位置；$\delta=1/256$ 时一张 256-token 的 InternVL tile 只占 1 个位置单位。和 M-RoPE 的 $\max(H',W')$ 对照，两者都在解决「视觉 token 吃位置预算」，一个改步长、一个改维度（**我的解读**）。$\delta$ 是非整数，RoPE 角度 $p\theta_j$ 照算，不需要改核。

### 2.8 FastV 的 FLOPs 账本与位置偏置

1. 单层 FLOPs $\approx 4nd^2+2n^2d+2ndm$（$n$ token 数、$d$ 隐藏维、$m$ FFN 中间维）。
2. 第 $K$ 层后保留 $\hat n=(1-R)n$，总共 $T$ 层，FLOPs 降幅 $=1-\dfrac{K\,f(n)+(T-K)\,f(\hat n)}{T\,f(n)}$（FastV §4.2）。
3. 代入 LLaVA-1.5-7B（$d=4096,m=11008,T=32$）只算 576 个图像 token，$K=2,R=50\%$ 得约 47.6%；13B（$d=5120,m=13824,T=40$）约 48.1%（**我的推算**；论文报 13B 约 45%，口径含文本 token）。
4. 位置偏置的推导：RoPE 的远程衰减（站内 RoPE 笔记 §2.5、§2.17 已讲衰减并非严格成立，只是平均意义上）使最后一个文本 token 对「序列上更近」的图像 token 打分更高；1D 拉平下图像底部的 token 离文本最近 ⇒ 按注意力排序会系统性保留底部、剪掉顶部（Feather §3）。去掉 RoPE 再打分即可消除偏置（Feather §3）。
5. 系统层面：注意力打分需要显式的注意力矩阵，FlashAttention 不输出它（arXiv 2502.11501 §3）；站内 FlashAttention 笔记可引用。

### 2.9 DeepSeek-VL2 的序列长度公式（tile 布局的完整例子）

全局缩略图 14×14 加每行 1 个 `<tile_newline>` ⇒ $14\times15=210$；1 个 `<view_separator>`；$m\times n$ 个局部 tile 拼成 $(14m)\times(14n)$ 网格，每行末尾 1 个 newline ⇒ $14m(14n+1)$。总长 $210+1+14m(14n+1)$（DeepSeek-VL2 §2）。$m=n=2$ 时 $211+28\times29=1023$（**我的推算**）。同类：InternVL 训练时 $(k+1)\times256$，$k\le12$ ⇒ 256–3328（§3.3）；LLaVA-OV $(ab+1)T$ 与阈值降采样 Eq.(2)。

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| 576 token | LLaVA-1.5，CLIP-ViT-L/14 @336，线性/MLP 不压缩 | LLaVA-1.5 arXiv 2310.03744 §3.3（24² 为推算） |
| 32×768 vs 257×1024 | BLIP-2 Q-Former 输出 vs 冻结 ViT-g 输出；Q-Former 188M | BLIP-2 §3.1 |
| 64 | Flamingo Perceiver Resampler 输出 token 数 | Flamingo §2.1 |
| −4.2%、+66% 速度 / −1.9% | 去掉 0 初始化 tanh 门控；每 4 层插 xattn vs 每层 | Flamingo §3.3 |
| 每 4 层（9B）/ 每 7 层（80B） | Flamingo GATED XATTN-DENSE 插入频率 | Flamingo §3.3 |
| ≈100B | Llama 3 405B 的 cross-attn 层参数 | Llama 3 arXiv 2407.21783 §7.2 |
| 7680 = 1280×6 | Llama 3 图像编码器多层特征拼接维度（ViT-H 宽 1280 × 最后层 + 5 个中间层），256 patch | Llama 3 §7.2（1280×6 为推算） |
| 50.6 / 28.8 / 36.2 samples/s | NVLM-X / D / H 34B SFT 吞吐，128×H100 | NVLM Table 3 |
| OCRBench 806 / 787 / 728 | NVLM-D 1-D tile tag / 2-D tag / 无 tag（Yi-34B） | NVLM §4.2 Table 1 |
| 12 层 xattn / 48 层；2.8× → 5.1× | MOSS-VL 结构；TTFT 优势随视觉上下文增长 | MOSS-VL arXiv 2608.15045 §1–2 |
| 256 / tile；256–3328；10,496 | InternVL 1.5 每 448² tile；训练 1–12 tile + 缩略图；测试 40 tile | InternVL 1.5 §3.1、§3.3 |
| 35 种宽高比 | InternVL 1.5 训练时 1–12 tile 的全部组合 | InternVL 1.5 §3.3 |
| 169 | Idefics3 每 364² tile（26²/4） | Idefics3 §2.1 |
| 7290 = (1+9)×729 | LLaVA-OV AnyRes-Max-9 单图最大 token | LLaVA-OV 附录 |
| 66 token | Qwen2-VL 224² 图（16²/4 + 2 个特殊 token） | Qwen2-VL §2.1 |
| ≤1280 token（默认） | Qwen2-VL processor 默认 max_pixels = 28²×1280 | `image_processing_qwen2_vl.py`（仅代码） |
| 210 + 1 + 14m(14n+1) | DeepSeek-VL2 视觉序列长度 | DeepSeek-VL2 §2 |
| 256 | Gemma 3 每图 token（896² → 4096 → 4×4 池化） | Gemma 3 §2.1 |
| 64 vs 1536 | MiniCPM-V 4.5 3D-Resampler 6 帧 448² | MiniCPM-V 4.5 §2 |
| 50% token、≈100% 性能；4.05× 推理加速 | InternVL3.5-Flash（ViR）；InternVL3.5 相对 InternVL3（ViR + DvD 合计） | InternVL3.5 §2.1、§3.15 |
| [16,24,24]；θ=1e6 | Qwen2-VL / Qwen2.5-VL / Qwen2.5-Omni mrope_section | HF config |
| [24,20,20] interleaved；θ=5e6；256K | Qwen3-VL（8B、235B-A22B）；Qwen3-Omni 也是 [24,20,20] | HF config；Qwen3-VL §1 |
| [11,11,10]，partial 0.25，θ=1e7 | Qwen3.5 / 3.6 / 3.8 | HF config（2026-02 / 04 / 08） |
| [8,12,12]，partial 0.5 | GLM-4.5V LLM 侧 3D-RoPE | HF `zai-org/GLM-4.5V` config |
| ViT 层 [8,16,24] → LLM 层 0/1/2 | Qwen3-VL DeepStack | HF config + `modeling_qwen3_vl.py` |
| 74.7 → 76.0 | DeepStack 消融 AVG（15B-A2B，200B token 预训练，无后训练） | Qwen3-VL §5.12.2 Table 12 |
| 40ms / 2s 块 | Qwen2.5-Omni TMRoPE 时间分辨率、交错块长 | Qwen2.5-Omni §2.2；config `position_id_per_seconds=25` |
| 80ms | Qwen3-Omni TM-RoPE 时间分辨率；AuT 12.5Hz | Qwen3-Omni §2.2–2.3 |
| 2 | Qwen2.5-VL `tokens_per_second`（时间号/秒） | HF config |
| δ ∈ {1,…,1/256} | V2PE 视觉位置增量 | V2PE Eq.(6) |
| +2.67% MMMU | MRoPE-I 相对 vanilla RoPE | MHRoPE arXiv 2510.23095 §3.2 |
| 16K 训练 → 80K 推理 | Qwen2-VL-72B 视频，M-RoPE 外推 | Qwen2-VL §3.3.2 |
| 0.21% vs 50% | FastV：LLaVA-1.5 深层 vs 前两层，图像 token 平均注意力相对 system prompt | FastV §1 |
| 45% FLOPs↓ | FastV 在 LLaVA-1.5-13B 上几乎无损 | FastV 摘要 |
| >5× | Feather 在定位基准上相对 FastV 式早层剪枝的提升 | Feather 摘要 |
| 457 模型；−0.0492 / −0.0494；$N/D\propto C^{0.053}$ / $C^{0.076}$ | 原生多模态 scaling law，early / late fusion | Shukor arXiv 2504.07951 Fig.1、Table 2 |
| 3.7×（2.6× / 5.2×） | MoMa 1.4B 4+4 专家的预训练 FLOPs 节省（总 / 文本 / 图像） | MoMa 摘要 |
| 55.8% FLOPs | MoT 在 Chameleon 7B 设定下达到 dense 基线 | MoT 摘要 |
| 66 专家（2 共享 + 6 激活）；3.9B / 3.5B 激活 | Aria MoE；视觉 / 文本 token 激活参数 | Aria §2.1 |
| 8192 码本，512² → 1024 token | Chameleon 图像 tokenizer | Chameleon §2.1 |
| 10:90 @0% > 20:80 @50% > 50:50 @80% | Kimi K2.5 视觉注入时机与比例消融（固定总预算） | Kimi K2.5 Table 1 |
| 56.1% EP 通信↓，+12.3% 吞吐 | SMoES 模态引导专家分箱 | arXiv 2604.23996 摘要 |

## 4. 代表模型做法对照表

| 模型（时间） | 连接器 / 压缩 | 融合位置 | LLM 侧位置编码 | 高分辨率 / 视频时间 | 出处 |
|---|---|---|---|---|---|
| Flamingo (2022-04) | Perceiver Resampler，64 token | gated xattn，冻结 LM，每 4/7 层 | LM 原有（文本）；视觉无位置进入 LM | 固定分辨率；视频帧加时间嵌入 | arXiv 2204.14198 |
| LLaVA-1.5 / NeXT (2023-10 / 2024-01) | 2 层 MLP，不压缩（576/crop） | 输入拼接 | 1D RoPE | AnyRes 2×2 等网格 + 全图 | arXiv 2310.03744；LLaVA-NeXT blog |
| CogVLM (2023-11) | SwiGLU MLP | 输入拼接 + 每层 visual expert（QKV+FFN） | 图像 token 共享一个位置号 | 固定 490² | arXiv 2311.03079 |
| InternVL 1.5–3.5 (2024-04 → 2025-08) | pixel shuffle 0.5 + MLP（3.5-Flash 加 ViR 1/16 档） | 输入拼接 | 1D RoPE；InternVL3 起 V2PE | 448² 动态切块 + 缩略图 | arXiv 2404.16821 / 2504.10479 / 2508.18265 |
| Llama 3.2 Vision (2024-09) | 无压缩（256 patch/图，多层特征 7680 维） | 每 4 层 cross-attn，LM 冻结 | 文本 RoPE | 未核实分辨率细节 | arXiv 2407.21783 §7 |
| NVLM-D/X/H (2024-09) | pixel shuffle 1024 → 256 + 2 层 MLP | D 拼接 / X xattn / H 混合 | 1D；1-D tile tag | 448² 1–6 tile + 缩略图 | arXiv 2409.11402 |
| DeepSeek-VL2 (2024-12) | 2×2 pixel shuffle（27² → 14²）+ MLP | 输入拼接；MoE 路由不分模态 | 1D RoPE（MLA） | 384² tile + 全局图，`<tile_newline>` | arXiv 2412.10302 |
| Qwen2-VL / 2.5-VL (2024-09 / 2025-02) | 2×2 merge + MLP | 输入拼接 | M-RoPE [16,24,24]；2.5 时间号对齐绝对时间 | 原生分辨率 smart_resize；2.5 ViT 窗口注意力 | arXiv 2409.12191 / 2502.13923 |
| Kimi-VL / K2.5 (2025-04 / 2026-02) | 2×2 pixel shuffle + MLP；K2.5 加 4 帧时间池化（`merge_type=sd2_tpool`） | 输入拼接；K2.5「early fusion」= 训练早期低比例混入 | 1D（MLA decoupled RoPE） | NaViT 原生分辨率 | arXiv 2504.07491 / 2602.02276；HF config |
| Qwen3-VL (2025-11) | 2×2 merge + MLP；DeepStack 3 个额外 merger | 输入拼接 + DeepStack（ViT 8/16/24 → LLM 0/1/2） | interleaved MRoPE [24,20,20] | 原生分辨率；视频文本时间戳 | arXiv 2511.21631；HF config |
| GLM-4.1V / 4.5V (2025-07) | 2×2 + MLP | 输入拼接 | 3D-RoPE [8,12,12]，partial 0.5 | 原生分辨率；每帧后插时间戳 token | arXiv 2507.01006；HF config |
| Qwen2.5-Omni / Qwen3-Omni (2025-03 / 09) | 视觉同 Qwen2.5-VL / Qwen3-VL；音频编码器直接接 | 输入拼接（Thinker） | TMRoPE 40ms + 2s 交错块 → TM-RoPE 80ms、交错 24/20/20、无固定块 | 音视频按绝对时间对齐 | arXiv 2503.20215 / 2509.17765；HF config |
| Qwen3.5 系 (2026-02 →) | 2×2 merge + MLP，无 DeepStack | 输入拼接；model card 称「early fusion training」 | interleaved [11,11,10]，partial 0.25 | 原生分辨率 | HF config + model card |
| Gemma 4 (2026-06) | 小模型 ViT（16 patch）+ 池化；12B encoder-free：48² patch 单 matmul | 输入拼接 | 全局层 p-RoPE (p=0.25)；视觉位置在编码器/投影侧 | token 预算 70–1120 | arXiv 2607.02770 |
| MOSS-VL (2026-08) | Qwen3-VL 视觉编码器 + 投影 | 12 层 gated xattn，视觉不进解码序列 | XRoPE（cross-attn 三轴） | 流式帧追加到 xattn cache | arXiv 2608.15045 |
| K3 / DeepSeek-V4.1（站内） | 2×2 + 时间池化 / 3×3 pixel-unshuffle | 输入拼接，原生多模态预训练 | 见各自连载 | 3584² → 16384 / 1344² → 1024 | 站内 K3 第 6 篇、V4.1 第 7 篇 |

## 5. 常见误解与澄清

1. **「early fusion = 没有视觉编码器。」** 只在 Chameleon 和 Shukor 的定义下成立（只有一个线性 patchify 层）。Llama 4、Qwen3.5 的「early fusion」都带 ViT，意思是「视觉 token 从输入端进共享主干、从预训练起联合训练」；Kimi K2.5 的「early fusion」指训练时间线上视觉何时开始混入。写文章时先说清是哪种。
2. **「late fusion 比 early fusion 强，因为有预训练编码器。」** Shukor 的 457 个模型里两者 loss–compute 指数几乎一样，early fusion 在小参数量时略好、差距随规模缩小（arXiv 2504.07951 §3）。但那是 loss，不是下游任务；且早融合需要更多数据（$N/D$ 指数更小）。
3. **「pixel shuffle 就是 PyTorch 的 `pixel_shuffle`。」** VLM 里的操作是 space-to-depth（token 变少、通道变多），对应 `pixel_unshuffle`；InternVL 代码用 `pixel_shuffle(scale_factor=0.5)` 命名，DeepSeek-V4.1 写 pixel-unshuffle，说的是同一件事。InternVL `ps_version='v1'` 还会把图像转置（代码 warning）。
4. **「Q-Former / resampler 更先进，MLP 是简化版。」** MM1 的对照实验里连接器类型影响很小，token 数和分辨率才是主要变量（§3.2）；Idefics3 因 OCR 弃用 perceiver；2024 年后主流开源 VLM（Qwen、InternVL、DeepSeek、Kimi、GLM）都用「合并 + MLP」。resampler 仍活在需要极致压缩的地方（MiniCPM-V 3D-Resampler、Aria、视频时间聚合）。
5. **「cross-attention 融合已经被淘汰。」** Llama 3.2 Vision 用它（2024-09），2026 年的 MOSS-VL 又为流式交互用回它（视觉不进解码序列，帧到达只追加 cache）。它的优势在系统账本（FLOPs、KV cache、TTFT），劣势在需要细粒度视觉-文本交互的任务。
6. **「M-RoPE 改变了文本的位置编码。」** 文本 t=h=w，逐槽等于 1D RoPE（§2.4 第 4 步）。改变的是图像之后文本的起始号（跳 $\max(H',W')$，不是 $H'W'$），以及 partial-rotary 模型里哪些槽参与。
7. **「Qwen3-VL 的 interleaved MRoPE 让每轴拿到 1/3 的维度，所以和原版一样。」** 维度数接近，但频带不同：原版 w 轴只拿最低频，横向相对位置几乎旋转不到（§2.5 推算 0.008 rad）；交错让每轴都覆盖全频带。
8. **「Qwen3-VL 的视频时间也在 MRoPE 里。」** Qwen3-VL 把 Qwen2.5-VL 的绝对时间 MRoPE 换成了文本时间戳 token；代码里视频按时间片拆成多个 `t=1` 的 grid，t 轴在视频内部基本不再承担时间（**我的解读，仅代码**）。
9. **「DeepStack 就是多层特征拼接。」** 原版 DeepStack 是把高分辨率图的 token 分组、逐层残差注入 LLM，不用 ViT 中间层；Qwen3-VL 才改成取 ViT 中间层（§2.2 自己写明「Unlike the original DeepStack」）。另：Qwen3.5 起 config 里 DeepStack 被清空。
10. **「所有现代 VLM 都用 M-RoPE。」** Kimi-VL/K2.5、DeepSeek-VL2、InternVL、LLaVA 系在 LLM 侧都是 1D RoPE（InternVL3 加 V2PE），二维信息靠 ViT 内部的 2D RoPE 和合并保留的局部性。M-RoPE 主要是 Qwen 与 GLM 两家。
11. **「LLM 里剪视觉 token 是部署标配。」** 主流开源模型在连接器里定长压缩（2×2、3×3、ViR），而不是在 LLM 中间按注意力剪；注意力打分与 FlashAttention 冲突、有 RoPE 位置偏置、且常输给随机或池化基线（arXiv 2502.11501、2412.13180）。
12. **「visual expert 和 MoE 的模态路由是一回事。」** CogVLM / MoMa / MoT 是按 token 类型硬分配参数；DeepSeek-VL2、Kimi-VL、Qwen3-VL-MoE、Aria 的路由器不看模态，特化是涌现的；Shukor 发现不看模态的路由反而更好（Fig.11）。DeepSeek-V4.1 的 `bias_vl` 是第三种：路由不看模态，但负载均衡按模态分开统计。

## 6. 候选文章

> 专栏定位：通用机制，模型特有改动只作例子并链接到模型连载。每篇开头放「编码器 → 连接器 → LLM」总图，highlight 本篇模块。

### 篇 1：视觉向量怎么变成 LLM 的 token：投影、合并与重采样（kind: generic，优先级 1）
- 要点：线性 → MLP；2×2 合并 = stride-2 卷积的统一视角；平均池化、C-Abstractor、LDP 是同一谱上的点；Q-Former / Perceiver 的 learnable query 与固定输出长度；为什么主流回到「合并 + MLP」（MM1 lesson、Idefics3 换掉 perceiver、resampler 输出无网格坐标与 M-RoPE 不兼容）；resampler 仍适用的场景（视频时间聚合、极致压缩：MiniCPM-V 3D-Resampler、Aria）；InternVL3.5 ViR 的内容自适应压缩率；Ovis 的视觉词表作为旁支。
- 推的公式：§2.1 合并 + Linear = 卷积；§2.2 cross-attn 重采样的复杂度与固定长度；Flamingo 的 tanh(0) 恒等初始化。
- 前置：Transformer、cross-attention；ViT patch 化（链接 vision-encoder 篇 A）。
- 通用；模型例子只列连接器形状（Qwen3-VL merger、InternVL mlp1、DeepSeek-VL2 2×2）。
- 资料：充足（论文 + transformers / HF 代码）。

### 篇 2：视觉 token 从哪进 LLM：输入拼接、交叉注意力与 DeepStack 的账本（generic，优先级 1）
- 要点：三种融合位置的定义；Flamingo gated xattn 与只看前一张图的掩码；Llama 3 §7 的四条理由；NVLM D/X/H 同底座对比与吞吐表；Idefics2 Finding 2（冻结 vs 解冻）；DeepStack 原版与 Qwen3-VL 变体（ViT 8/16/24 → LLM 0/1/2）、消融 +1.3、Qwen3.5 拿掉；Cambrian SVA 的多层重复聚合；图像 token 在 LLM 内用双向注意力（Gemma 3 代码、ZAYA1-VL、NEO）；2026 年 MOSS-VL 为流式用回 xattn（XRoPE、TTFT 2.8×→5.1×）。
- 推的公式：§2.3 FLOPs 与 KV cache 账本，用 NVLM Table 3 核对；DeepStack Eq.(5)。
- 前置：KV cache 与 prefill/decode（链接站内 serving cache、显存账本）。
- 通用；DeepStack 的 Qwen 实现只作例子。
- 资料：充足；Llama 3.2 Vision config 受限未直接核对（论文足够）。

### 篇 3：M-RoPE：把一个位置号拆成时间、高、宽三个（generic，优先级 1）
- 要点：从 1D RoPE 出发；三轴位置号与频率槽分配；文本退化为 1D 的证明；位置号规则（图后文本从 $\max(H',W')$ 接着数，代码可证）；为什么这让位置号增长变慢（1024 vs 32）；连续切块的频谱问题（w 轴旋转 0.008 rad 的推算）；交错分配（MRoPE-I）与 Qwen3-VL 的 `recomposition_frequencies`；spatial-reset；partial rotary 下的 Qwen3.5 [11,11,10]；和 YaRN/NTK 的兼容性；不用 M-RoPE 的模型怎么办（1D + ViT 2D RoPE；CogVLM 共享位置号；V2PE 分数步长）。
- 推的公式：§2.4 全部；§2.5 频带计算；§2.7 V2PE。
- 前置：站内 RoPE 推导与长度外推（`drafts/llm-arch/refs/positional-encoding.md` 将成文的那篇），2D RoPE（vision-encoder 篇 E）。
- 通用。
- 资料：充足（Qwen2-VL / Qwen3-VL 论文、MHRoPE ICLR 2026、transformers 代码、多个 config）。

### 篇 4：视频和音频的时间轴：帧序号、绝对时间、TMRoPE 与文本时间戳（generic，优先级 2）
- 要点：三种时间编码的位置号公式（§2.6）；Qwen2.5-VL 绝对时间；Qwen2.5-Omni TMRoPE（40ms、2 秒块内先视觉后音频）→ Qwen3-Omni（80ms、取消固定块）；Qwen3-VL 与 GLM-4.1V 改用文本时间戳及其理由；VideoRoPE（LTA、对角布局、ATS、V-NIAH-D）；HoPE（Thm 3.1 + 最低频置零 + DTS）；VRoPE。
- 推的公式：$p^t$ 的换算与长视频上界；HoPE Thm 3.1 的直观（固定频率在长度超过 $L_c$ 后转满）；VideoRoPE Eq.(7)。
- 前置：篇 3。
- 通用；Omni 的音频编码器细节归 omni 子领域。
- 资料：较充足；Qwen3-Omni config 13/s 与论文 80ms 的出入需写清（§9）。

### 篇 5：多模态 RoPE 的设计空间：位置号设计 × 频率分配（generic / lineage，优先级 2）
- 要点：把 vanilla、V2PE、M-RoPE、VideoRoPE、HoPE、Circle-RoPE、MHRoPE、MRoPE-I、Native-RoPE、XRoPE、iRoPE/p-RoPE 放进「位置号设计（1D / 3D / 对角 / 圆环 / spatial-reset / 分数步长）× 频率分配（切块 / 交错 / 按头 / 加维 / 置零）」两维表；MHRoPE 的三条准则（positional coherence、full frequency utilization、preserve textual priors）作为评判标准；每个方法的失败模式（对角布局与生成文本位置重叠 → 重复输出；Circle-RoPE 无时间轴）。
- 推的公式：Circle-RoPE 的 PTD 定义与 PTD=0 ⇒ 等距；MHRoPE Eq.(3)(4) 解耦。
- 前置：篇 3。
- 通用；适合做成一张大对照表 + 若干小图。
- 资料：充足（论文都有代码）；2026 年的 RIG-RoPE（2608.05154）证据弱，只作脚注。

### 篇 6：「early fusion」的三种意思：Chameleon、原生多模态 scaling law 与训练时序（generic，优先级 2）
- 要点：Roadmap 论文的 late / mid / early 定义；离散 token 早融合（Chameleon VQ、QK-Norm 的原因是跨模态 logit 范数竞争、z-loss；Emu3/3.5）；Shukor scaling law（指数、$N/D$、MoE 特化）；产品语境（Llama 4、Qwen3.5 带 ViT）；Kimi K2.5 的注入时机消融；Llama 3 §7 当年选「组合式」的四条理由作为反方；encoder-free 连接器（Gemma 4 12B 的单 matmul）与 vision-encoder 篇 G 的分工。
- 推的公式：$L=E+A/N^\alpha+B/D^\beta$ 的 compute-optimal 推导到 $N/D\propto C^{c}$（站内 scaling law 笔记可引用）；softmax 平移不变性为什么导致范数竞争（Chameleon §2.3）。
- 前置：站内 scaling law 调研、norm/residual 调研。
- 通用。
- 资料：充足。

### 篇 7：模态专家：visual expert、模态分组 MoE 与 Mixture-of-Transformers（generic，优先级 2）
- 要点：CogVLM 公式；MoMa 分组路由与 FLOPs 节省；MoT 拆所有非 embedding 参数；BAGEL 理解/生成双专家；对照：不看模态的 MoE（Aria 涌现特化、Shukor modality-agnostic 更好）；分模态负载均衡（链接 V4.1 `bias_vl`）；2026：Routing Distraction（中间层路由被图像拉偏）、SMoES（专家分箱对齐 EP，通信 −56.1%）、vision LoRA（ZAYA1-VL）。
- 推的公式：硬路由时参数量 / FLOPs 账（每 token 激活参数不变、总参数 ×2）；模态比例失衡下的负载均衡统计（链接站内 MoE 调研的 aux-free 推导）。
- 前置：站内 MoE 调研。
- 通用；V4.1 的 `bias_vl` 只引用。
- 资料：较充足；Routing Distraction / SMoES 只读了摘要，正文需再读。

### 篇 8：高分辨率在 LLM 序列里怎么排：切块、缩略图、tile 标记与 AnyRes（generic，优先级 2；可与 vision-encoder 篇 A 合并）
- 要点：LLaVA-1.5-HD → AnyRes → InternVL 宽高比匹配算法（35 种、面积两倍规则）→ LLaVA-OV 阈值降采样；tile 之间的位置信息怎么告诉 LLM（1-D tile tag、`\n`、`<tile_newline>`、缩略图放头还是尾），NVLM 的 tag 消融；重叠切块；原生分辨率为什么最终取代切块（M-RoPE 需要整图网格坐标；切块会把跨 tile 的物体切断）。
- 推的公式：§2.9 序列长度公式（InternVL、DeepSeek-VL2、LLaVA-OV Eq.(2)）；宽高比匹配的目标函数。
- 前置：篇 1；vision-encoder 篇 A 的 token 数公式。
- 通用。
- 资料：充足。分工注意：token 数基本公式由 vision-encoder 篇 A 写，本篇只写「在 LLM 序列里怎么排」。

### 篇 9：在 LLM 里剪视觉 token：FastV 的账本与它为什么常输给随机（generic，优先级 3）
- 要点：FastV 现象与方法；FLOPs 公式；PDrop、SparseVLM、VisionZip、DART；三个批评（RoPE 位置偏置、FlashAttention 不兼容、随机 / 池化基线强）；2026 的方向（中层再用文本引导、剔除 sink、训练期自蒸馏适应少 token、KV 剪枝）；与连接器内定长压缩（篇 1）的取舍。
- 推的公式：§2.8。
- 前置：站内 FlashAttention、RoPE 衰减（§2.17 Round and Round）。
- 通用。
- 资料：论文很多但质量参差，需挑 5–6 篇精读；2026 论文只读了摘要。

### 篇 10（动手）：打印 Qwen3-VL 的 position_ids、频率槽归属与 DeepStack 注入点（hands-on，优先级 3）
- 要点：用 transformers 构造「文本 + 图 + 文本 + 视频」输入，打印 `get_rope_index` 的三行位置号、`recomposition_frequencies` 后每个槽属于哪个轴、`_deepstack_process` 改了哪些位置；对比 Qwen2-VL 的切块分配；在 1D 拉平下统计 FastV 式打分的上下偏置。
- 推的公式：无新公式，验证篇 3、篇 9 的推导。
- 前置：篇 3。
- 资料：充足（代码在 transformers main）。

## 7. 最该画的图

1. **连接器谱系图**（篇 1）：横轴「每个输出 token 的感受野是固定空间窗口还是学出来的软分组」，纵轴「输出长度随分辨率变 / 固定」，放线性、MLP、2×2 合并、平均池化、C-Abstractor、LDP、Q-Former、Perceiver、3D-Resampler、ViR。回答：这些连接器差在哪两个维度。
2. **合并 + Linear = 卷积的示意**（篇 1）：4 个 patch 向量拼接后与分块权重相乘，旁边画等价的 2×2 stride-2 卷积核。回答：为什么说 pixel unshuffle 连接器保局部性。
3. **三种融合位置的结构对照 + 账本条形图**（篇 2）：decoder-only / gated xattn / DeepStack 三列结构图，下方用 NVLM Table 3 的序列长度与吞吐画条形。回答：视觉开销落在 LLM 的哪些层、哪些算子上。
4. **DeepStack 注入示意**（篇 2）：ViT 27 层中第 8/16/24 层引出三条支路，各过 merger，加到 LLM 第 0/1/2 层输出的视觉位置。回答：DeepStack 怎么做到不增加序列长度。
5. **M-RoPE 位置号网格**（篇 3）：一条「文本–图–文本」序列，三行（t/h/w）位置号逐 token 写出，图后文本起始号标出 $\max(H',W')$。回答：图像占了多少位置号、文本从哪接着数。
6. **频率槽归属条带图**（篇 3）：64 个槽按频率从高到低排成一条，上行 Qwen2-VL 连续切块（t/h/w 三段），下行 Qwen3-VL 交错（t h w 轮转，尾部 4 个 t），第三行 Qwen3.5 的 32 槽。回答：每个轴拿到了哪段频带。
7. **各轴最大相对旋转角**（篇 3）：对 Qwen2-VL 与 Qwen3-VL，画 h、w 轴在 0–64 个位置内最高频槽的旋转角。回答：连续切块下 w 轴为什么几乎「看不见」横向距离。
8. **时间轴三方案**（篇 4）：同一段 4 帧视频 + 音频，分别画帧序号、绝对时间（TMRoPE 2 秒块内先视觉后音频）、文本时间戳三种 token 序列与 $p^t$。回答：三种方案下时间号从哪来。
9. **多模态 RoPE 设计空间二维表**（篇 5）：行 = 位置号设计，列 = 频率分配，格子里放方法名。回答：每个变体改了哪一处。
10. **early fusion 三义对照**（篇 6）：三栏：架构意义（无编码器）、产品意义（视觉进共享主干、联合预训练）、训练时序意义（注入时刻与比例），各配代表模型。回答：同一个词在不同论文里指什么。
11. **FastV 位置偏置热力图**（篇 9）：24×24 网格上标出按注意力保留的 token，示意底部多、顶部少（可用 Feather 的结论自行复现）。回答：为什么早层按注意力剪会剪掉图像上半部。

## 8. 2025H2–2026 新进展

| 日期 | 进展 | 出处 |
|---|---|---|
| 2025-07-01 | GLM-4.1V-Thinking / 4.5V：LLM 侧 3D-RoPE（[8,12,12]，partial 0.5），视频每帧后插时间戳字符串 token | arXiv 2507.01006；HF `zai-org/GLM-4.5V` config |
| 2025-08-25 | InternVL3.5：ViR（每 tile 自适应 256/64 token）+ DvD（视觉与语言分机部署），推理 4.05× | arXiv 2508.18265 |
| 2025-09-16 | MiniCPM-V 4.5：3D-Resampler，6 帧 448² → 64 token | arXiv 2509.18154 |
| 2025-09-22 | Qwen3-Omni：TM-RoPE 改交错 24/20/20、80ms/时间号、取消固定 2 秒块；DeepStack 同 Qwen3-VL | arXiv 2509.17765；HF config |
| 2025-10 | Qwen3-VL 权重上 HF（8B 等于 2025-10-11 创建）；技术报告 2025-11-26：interleaved MRoPE、ViT 多层 DeepStack、文本时间戳 | arXiv 2511.21631 |
| 2025-10-16 | NEO：Native-RoPE（为 H/W 新增 head 维）、图像 token 双向注意力、pre-Buffer | arXiv 2510.14979 |
| 2025-10-21 | DeepSeek-OCR：16× 卷积压缩器连接 SAM 窗口注意力与 CLIP 全局注意力，10× 文本压缩下 OCR 约 97% | arXiv 2510.18234 |
| 2025-10-27 | MHRoPE / MRoPE-I（ICLR 2026）：多模态 RoPE 的三条准则、spatial-reset、交错分配被 Qwen3-VL 采用 | arXiv 2510.23095 |
| 2025-10-30 | Emu3.5：离散 token 早融合扩到 >10T token 交错数据，码本 131,072 | arXiv 2510.26583 |
| 2026-02-02 | Kimi K2.5：MoonViT-3D（4 帧一组、patch 级时间平均）；「early fusion」注入时机消融（10:90 从头混入最好） | arXiv 2602.02276 |
| 2026-02-16 | Qwen3.5 发布：全系原生多模态（model card「early fusion training」），config 去掉 DeepStack，partial rotary 0.25 下 MRoPE [11,11,10]；后续 Qwen3.6（2026-04）、Qwen3.8（2026-08）沿用 | HF `Qwen/Qwen3.5-397B-A17B` 等 config 与 model card |
| 2026-04 | Routing Distraction（多模态 MoE 中间层路由被图像拉偏）；SMoES（模态引导专家分箱，EP 通信 −56.1%） | arXiv 2604.08541；arXiv 2604.23996 |
| 2026-05 | Native Multimodal Modeling Roadmap：late / mid / early fusion 的形式化定义；ZAYA1-VL：vision LoRA + 图像 token 双向注意力；Circle-RoPE 以 ICML 2026 版本更新（PTD 准则 + AGE） | arXiv 2605.25343；arXiv 2605.08560；arXiv 2505.16416 |
| 2026-06-19 | Gemma 4：12B encoder-free，48² patch 单 matmul（35M）+ 2D 坐标位置嵌入；全局层 p-RoPE (p=0.25) | arXiv 2607.02770 |
| 2026-06 | Keye-VL-2.0：仍是 MLP projector + mRoPE，Stage 0 只训 projector 的初始化阶段保留 | arXiv 2606.10651 |
| 2026-07 | Kimi K3：MoonViT-V2 从零 NTP 训练、原生多模态预训练（站内已写） | arXiv 2607.24653；站内 K3 第 6 篇 |
| 2026-08 | MOSS-VL：gated cross-attention 回潮用于流式（12/48 层，XRoPE，TTFT 优势 2.8×→5.1×） | arXiv 2608.15045 |
| 2026-08-31 | DeepSeek-V4-Flash-Vision-Exp 权重：config `vision_downsample_ratio: 3`（3×3）、`vision_max_n_token: 384`、`vision_min_pixels: 147456`（= 384²） | HF `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` config（仅 config，model card 无架构说明） |
| 2026-08–09 | LLM 内 token 剪枝论文井喷（arXiv 9 月就有数十篇）：中层再做文本引导（2609.34861）、剔除高范数 sink（SinkPruner 2609.01004）、在线自蒸馏适应极少视觉 token（LT-OPD，Qwen3.5-4B，2609.32353）、视觉 KV cache 剪枝（VisCache 2608.24063） | arXiv 摘要 |
| 2026-08 | RIG-RoPE：多图之间跨实例的空间坐标相减没有几何意义，提出实例局部几何；作者自述任务收益未确立 | arXiv 2608.05154 |

## 9. 待确认 / 没查到的点

1. **Qwen3.5 为什么去掉 DeepStack**：只有 config 和代码证据（`deepstack_visual_indexes: []`，`modeling_qwen3_5.py` 无该路径），没找到官方报告或博客说明。Qwen3.5 是否有技术报告未查到（兄弟调研提到「Qwen3.5-Omni 报告 Table 1」，未核实）。
2. **Qwen3-Omni 时间分辨率**：论文 80ms/ID，HF config `position_id_per_seconds: 13`（≈76.9ms）。是取整还是另有换算，未核实。
3. **Qwen3-VL 是否用 spatial-reset**：MHRoPE 论文把 spatial-reset 作为 MRoPE-I 的一部分，Qwen3-VL 报告只说采用交错；HF 代码里 h/w 仍加 `start_position`，看起来没有 reset。需要对照 Qwen 官方仓库（Qwen3-VL GitHub / vLLM 实现）再确认。
4. **Llama 3.2 Vision 的 config**：HF repo 需授权，未直接读到 config（cross-attn 层号、图像分辨率、tile 数）。论文 §7 的数字是 405B 实验版本，与发布的 11B/90B 是否完全一致未核实。
5. **Llama 4 的视觉连接器**：blog 只说「early fusion」和 MetaCLIP 编码器，HF config 需授权，未核实投影层形状、每图 token 数、iRoPE 中图像 token 是否走 NoPE 层。
6. **DeepStack merger 参数量**：只做了形状推算，未实际 count；Qwen3-VL 报告没给。
7. **NVLM-X 与 D 吞吐比的拆解**（2.75× 序列 vs 1.76× 吞吐）是我的推算，论文没给分项。
8. **FastV 45% 的口径**：论文图 1 为 LLaVA-1.5-13B，确切的 $n$（是否含 system prompt / 问题文本）未从正文核对到。
9. **HoPE 的 DTS 缩放集合与 VideoRoPE 的 δ 取值**：HoPE 说 VideoRoPE 实现里 δ=2，未在 VideoRoPE 正文核到；HoPE 的缩放集合未摘录。
10. **Routing Distraction、SMoES、2026 剪枝论文**只读了摘要，正文未精读；写篇 7、篇 9 前需挑几篇读全文。
11. **CogVLM2 / GLM-4V 是否沿用 visual expert**：未查（CogVLM2 arXiv 2408.16500，未核实）。
12. **Pixtral 的 `[IMG_BREAK]`/`[IMG_END]` 行分隔 token 与 RoPE-2D**：只 grep 到 RoPE-2D 与 block-diagonal mask，行分隔 token 名称未核实。
13. **Gemma 3 图像 token 双向注意力**只在 transformers 代码中看到（`get_block_sequence_ids_for_mask`），报告未写；是否与 Google 官方实现一致未核实。
14. **Kimi K2.5 / Kimi-VL LLM 侧位置编码**：从 config 推断是 1D（MLA decoupled RoPE），未在报告正文找到明说。
