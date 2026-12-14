# 视觉编码器与图像 token 化（理解侧）

> 调研日期 2026-10-02。一手资料全部在 scratchpad `papers/*.pdf → *.txt`（PyMuPDF 抽取，`getp.sh <arxiv_id> <name>` 可复现）。代码指针以 huggingface/transformers `main@35924ec379eec682bbdca219886e16eff4df8b09`（2026-10-02）为准。HF config 于 2026-10-02 直接 `curl .../resolve/main/config.json` 读取。
> 标记约定：**（补）** = 论文没写、我自己补的推导或计算；**（我的解读）** = 推断，不是论文结论；**（仅 config/代码）** = 论文正文没有、只在 config 或代码里能看到。

## 0. 这一块回答 LLM 开发者的什么问题

LLM 开发者对「token 进来之后」很熟，对「像素怎么变成 token」不熟。这一块要回答五个问题：

1. **一张图变成多少个 token，算力花在哪。** patch 化、2×2/3×3 合并、resize 规则共同决定 LLM 侧的 token 数；ViT 自己的 FLOPs 是 patch 数的平方项加线性项，窗口注意力就是为平方项准备的。
2. **视觉编码器是用什么目标训出来的，各自学到了什么。** 对比学习（CLIP/SigLIP）、生成式（CapPa/AIMv2/OpenVision 2）、纯视觉自监督（DINOv2/v3、Web-SSL）、从零 NTP（K3）、用 LLM 权重初始化（Penguin-VL、DeepSeek-OCR 2）。
3. **为什么对比学习的编码器会漏小字和版面。** 这是本专栏要讲透的一点。证据分四类：目标函数（log B 上界、bag-of-words 捷径）、分辨率（px/token）、数据（图里有没有字）、层位置（最好的特征不在最后一层）。
4. **原生分辨率和任意宽高比是怎么实现的。** NaViT 打包 + cu_seqlens、2D RoPE、可学习位置嵌入插值、NaFlex。这几个和 LLM 侧的 varlen attention、RoPE 外推一一对应，读者有现成的心智模型。
5. **编码器要不要、要多大。** 主流编码器 0.3–0.7B，与 LLM 规模基本脱钩；encoder-free 路线（Fuyu → EVE → Mono-InternVL → SAIL → NEO → Gemma 4 12B）把视觉参数挪进 LLM。

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 ViT 与 patch 化

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 图像切 patch | $N = HW/P^2$ 个 patch，线性投影（等价于 stride=P 的卷积）；1D 可学习位置嵌入；换分辨率时对位置嵌入做 2D 插值 | Dosovitskiy et al., *An Image is Worth 16x16 Words*, arXiv 2010.11929 (ICLR 2021)，§3.1 Eq.(1)、§3.2「2D interpolation of the pre-trained position embeddings」；附录 D.4 说手工 2D-aware 位置嵌入没有明显收益 |
| 可变 patch 尺寸 | 随机采样 patch size 训练；PI-resize 用伪逆 $\hat\omega = (B^T)^+\omega$ 改 patch embedding 权重 | Beyer et al., *FlexiViT: One Model for All Patch Sizes*, arXiv 2212.08013 (2022) Eq.(3) |
| register token | ViT 在背景区域产生高范数 token 拿来做内部计算；加几个可学习 register 解决 | Darcet et al., *Vision Transformers Need Registers*, arXiv 2309.16588 (2023) |

### 1.2 预训练目标：编码器从哪里学到东西

| 子主题 | 核心机制 | 代表工作（论文全名 / arXiv / 年份 / 代码） |
|---|---|---|
| 对比学习（softmax） | 对称 InfoNCE，B×B 相似度矩阵行、列各做一次 softmax；可学习温度 τ 初始 0.07，logit 缩放上限 100；batch 32,768；文本上限 76 token | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), arXiv 2103.00020 (2021)，§2.5（"capped at 76"、τ=0.07、clip 100、batch 32,768） |
| 对比学习（sigmoid） | 每对 (i,j) 独立做二分类，logit $= t\,x_i\!\cdot\!y_j + b$；$t'=\log 10$、$b=-10$ 初始化；chunked 实现把显存从 $|B|^2$ 降到 $b^2$；batch 32k 饱和 | Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), arXiv 2303.15343 (ICCV 2023)，§3.1–3.3、Algorithm 1、§4.8；代码 github.com/google-research/big_vision |
| softmax 也能分块 | 分 tile 计算 + ring 通信，不物化相似度矩阵，CLIP ViT-L/14 batch 4M/12M | Cheng et al., *Breaking the Memory Barrier: Near Infinite Batch Size Scaling for Contrastive Loss* (Inf-CL), arXiv 2410.17243 (2024) |
| SigLIP 2 | sigmoid + LocCa 解码器（captioning、referring expression、grounded captioning）等权；训练到 80% 时加 self-distillation（1 全局 + 8 局部视图）和 masked prediction（50% patch）；NaFlex 变体；B/L/So400m/g = 86M/303M/400M/1B；WebLI 10B 图、109 语言；batch 32k；文本长 64，Gemma tokenizer 256k；MAP head | Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features*, arXiv 2502.14786 (2025-02)，§2 |
| 规模化 CLIP | EVA MIM 初始化 + LAMB + 随机丢 token（FLIP 式）；EVA-02-CLIP-E/14+ 5.0B，9B 样本，IN-1k zero-shot 82.0% | Sun et al., *EVA-CLIP: Improved Training Techniques for CLIP at Scale*, arXiv 2303.15389 (2023)；Sun et al., *EVA-CLIP-18B: Scaling CLIP to 18 Billion Parameters*, arXiv 2402.04252 (2024) |
| 数据配方 | MetaCLIP 2：全球多语言数据的 curation，解决「多语言诅咒」 | Chuang et al., *Meta CLIP 2: A Worldwide Scaling Recipe*, arXiv 2507.22062 (2025-07) |
| 中间层才是最好的特征 | 仅用 CLIP 损失（加鲁棒预训练配方）训到 2B（PEcoreG）；OCR/VQA、空间任务的最优层都在中间；language alignment（PElang）和 spatial alignment（PEspatial，含 SAM 2 蒸馏）把特征拉到输出端 | Bolya et al., *Perception Encoder: The best visual embeddings are not at the output of the network*, arXiv 2504.13181 (2025-04)，§3 Fig. 8；代码 github.com/facebookresearch/perception_models |
| 生成式：captioning | 编码器 + 文本解码器，只用 captioning 损失；75% 样本用 parallel prediction（CapPa）；VL 任务超过 CLIP，ARO/SugarCrepe 上不再是 bag-of-words | Tschannen et al., *Image Captioners Are Scalable Vision Learners Too* (CapPa), arXiv 2306.07915 (NeurIPS 2023) |
| 生成式：自回归多模态 | 编码器用 prefix attention（前缀长度 $M\sim U\{1..I-1\}$），多模态因果解码器同时回归 patch 像素（normalized MSE）和预测 caption（CE），$L = L_{text} + \alpha L_{img}$，$\alpha=0.4$；SwiGLU + RMSNorm；300M–2.7B | Fini et al., *Multimodal Autoregressive Pre-training of Large Vision Encoders* (AIMv2), arXiv 2411.14402 (2024-11)，§2.1、Table 9；代码 github.com/apple/ml-aim |
| 生成式：caption-only | 去掉文本编码器和对比损失，只留 caption 损失；送解码器前随机遮掉约 2/3 视觉 token；ViT-L/14 训练时间 83h→57h、显存 24.5GB→13.8GB；扩到 1.01B、12.8B 对 | Liu et al., *OpenVision 2: A Family of Generative Pretrained Visual Encoders for Multimodal Learning*, arXiv 2509.01644 (2025-09)；前作 Li et al., *OpenVision*, arXiv 2505.04601 (2025-05) |
| 纯视觉 SSL | DINO + iBOT + KoLeo；ViT-g 1.1B；LVD-142M | Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv 2304.07193 (TMLR 2024) |
| 纯视觉 SSL 规模化 | ViT-7B（6.7B，40 层，dim 4096，patch 16，axial RoPE + RoPE-box jittering，registers）；LVD-1689M；Gram anchoring 修长训练下 dense 特征退化：$L_{Gram} = \|X_S X_S^\top - X_G X_G^\top\|_F^2$ | Siméoni et al., *DINOv3*, arXiv 2508.10104 (2025-08)，§4 |
| 语言无关的 SSL 能否追平 CLIP | 同在 MetaCLIP 2B 图上训 Web-DINO 与 CLIP，1B→7B；SSL 随规模不饱和；**只取 1.3% 文本密集图（图表/表格/文档）训练，OCR & Chart 反超同尺寸 CLIP +4.3%** | Fan et al., *Scaling Language-Free Visual Representation Learning* (Web-SSL), arXiv 2504.01017 (2025-04)，§3、Table 2、Fig. 8 |
| 区域级判别 | Region Transformer 层 + 区域聚类判别损失，同时覆盖物体与 OCR；450M 图、2.4B 候选区域 | *Region-based Cluster Discrimination for Visual Representation Learning* (RICE), arXiv 2507.20025 (2025-07)；被 LLaVA-OneVision-1.5（arXiv 2509.23661）采用 |
| 混合/聚合 | 多教师蒸馏成一个 backbone | AM-RADIO, arXiv 2312.06709；RADIOv2.5, arXiv 2412.07679 |
| 其他混合目标 | 生成式数据增广 + patch 级对比 + 重建正则 | Tang et al., *TULIP: Towards Unified Language-Image Pretraining*, arXiv 2503.15485 (2025-03)；*TIPS: Text-Image Pretraining with Spatial awareness*, arXiv 2410.16512 (2024-10) |

### 1.3 原生分辨率、可变宽高比与位置编码（编码器内部）

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| Patch n' Pack | 多张不同分辨率的图打包进一条序列，self-attention mask 隔开、masked pooling；factorized 位置嵌入 $\phi_x+\phi_y$（absolute 或 fractional）；连续 token dropping；padding token < 2% | Dehghani et al., *Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution*, arXiv 2307.06304 (NeurIPS 2023)，§2.1–2.2 |
| NaFlex | FlexiViT（多序列长度）+ NaViT（保宽高比）；训练时每个 batch 从 {128,256,576,784,1024} 采样序列长度；位置嵌入（16×16 网格）带抗混叠双线性 resize 到非方形网格 | SigLIP 2 §2.4 |
| 2D RoPE | Axial：head 维度一半给 h、一半给 w；Mixed：两轴频率可学习，能表达对角方向；对高分辨率外推有利 | Heo et al., *Rotary Position Embedding for Vision Transformer*, arXiv 2403.13298 (ECCV 2024) |
| 2D RoPE 落地 | Qwen2-VL 删掉 DFN ViT 的绝对位置嵌入、换 2D-RoPE；代码中 `Qwen2VLVisionRotaryEmbedding` 是 axial，频率按 `head_dim//4` 算，H、W 角度拼接后覆盖整个 head dim | Wang et al., *Qwen2-VL*, arXiv 2409.12191 (2024)，§2.1；transformers `models/qwen2_vl/modeling_qwen2_vl.py` L224–260 |
| 2D RoPE + 插值的绝对位置嵌入并存 | 保留预训练 ViT 的可学习绝对位置嵌入以保住能力，按网格插值；同时加 2D RoPE 负责细粒度位置 | Kimi-VL MoonViT（arXiv 2504.07491 §2）；GLM-4.1V（arXiv 2507.01006 §2，bicubic，Eq.(1)(2)）；Qwen3-VL（arXiv 2511.21631 §2，follow CoMP arXiv 2503.18931）；Gemma 4（arXiv 2607.02770 §2.1）；K3 MoonViT-V2（站内 K3 第 6 篇） |
| 窗口注意力 | Qwen2.5-VL ViT：32 层里只有 {7,15,23,31} 四层全局注意力，其余 112×112（8×8 patch）窗口；RMSNorm + SwiGLU；从零训（CLIP 预训练 → 对齐 → 端到端） | Bai et al., *Qwen2.5-VL Technical Report*, arXiv 2502.13923 (2025)，§2.1.1、Table 1 |
| 窗口 + 全局串联 | SAM-base（80M，window attention，patch 16）→ 2 层 stride-2 卷积 16× 压缩 → CLIP-L（300M，global attention） | Wei et al., *DeepSeek-OCR: Contexts Optical Compression*, arXiv 2510.18234 (2025-10)，§3.2 |

### 1.4 图像 token 化到 LLM：合并、切块、预算

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| 固定分辨率 + 线性/MLP 投影 | CLIP ViT-L/14 336 → 576 token；用倒数第二层特征（最后一层在 ScienceQA 上低 0.96%） | Liu et al., *Visual Instruction Tuning* (LLaVA), arXiv 2304.08485 §4.1、Table 8；LLaVA-1.5 arXiv 2310.03744 |
| AnyRes / 切块 | 448×448 tile → 1024 patch → pixel unshuffle → 256 token；按宽高比选 tile 网格 + 缩略图；LLaVA-OV AnyRes-9：(1+9)×729 = 7290 | InternVL 1.5/2.5（arXiv 2412.05271 §2.1）；LLaVA-OneVision（arXiv 2408.03326 §3） |
| 2×2 合并（原生分辨率） | 相邻 2×2 patch 拼成 4C 维再过 MLP；Qwen2-VL 224² → 64 + 2 个特殊 token = 66 | Qwen2-VL §2.1；transformers `PatchMerger`（L312） |
| 按语义选压缩率 | InternVL3.5-Flash 的 Visual Resolution Router：每个 tile 选 1/4 或 1/16 压缩（256 或 64 token），视觉 token 减 50% | Wang et al., *InternVL3.5*, arXiv 2508.18265 (2025-08)，§2 |
| 固定 token 预算的 resize | Gemma 4：$N_{max}\in\{70,140,280,560,1120\}$，按 $m=k\cdot p=48$ 向下取整，3×3 pooling | Gemma 4 Technical Report, arXiv 2607.02770 (2026-06)，§2.1、Algorithm 1 |
| 多层特征注入 | DeepStack：把视觉 token 分组送进 LLM 不同层；Qwen3-VL 取 ViT 第 8/16/24 层（仅 config）特征，加到 LLM 前三层 | Meng et al., *DeepStack*, arXiv 2406.04334 (2024)；Qwen3-VL §2.2 |
| 视觉文本压缩 | 把文本渲染成图，用视觉 token 存上下文：<10× 压缩时 OCR 精度 97%，20× 时约 60% | DeepSeek-OCR（arXiv 2510.18234）；Glyph（arXiv 2510.17800, 2025-10） |

### 1.5 编码器从哪来：初始化路线

| 路线 | 代表 | 出处 |
|---|---|---|
| 对比预训练直接用 | LLaVA（CLIP-L）、LLaVA-OV（SigLIP so400m）、Gemma 3/4（SigLIP 系，预训练时冻结） | 各自论文 |
| 对比初始化 + 续训（加 caption） | Kimi-VL MoonViT：SigLIP-so400m 初始化，$L = L_{siglip} + 2 L_{caption}$，2T token；加大 OCR 数据时 caption loss 出现涌现 | Kimi-VL, arXiv 2504.07491 §2 |
| 对比初始化 + 只用 caption 续训 | K2.5 MoonViT-3D：SigLIP 初始化，续训「不含对比损失，只有 caption CE」 | Kimi K2.5, arXiv 2602.02276 §4.2 |
| 从零自己训 CLIP | Qwen2.5-VL ViT（重设计后从零，CLIP 预训练阶段）；Qwen3-VL 的 Qwen3-ViT 是 SigLIP 2 续训 | Qwen2.5-VL §2.1.1；Qwen3-VL §5.12.1 Table 11 |
| MIM → 对比 → 全模态 | Seed-ViT 532M：EVA02-CLIP-E 作 teacher 的 MIM（75% mask，2D RoPE）→ 原生分辨率对比 → 视频-音频-文本 | Seed1.5-VL, arXiv 2505.07062 §2.1.2 |
| 对比 → 接 LLM 用 NTP 增量训 | InternViT-6B：先对比，后接 LLM 用 NTP 增量预训练 | InternVL 2.5 §2.2 Table 1 |
| 生成式预训练初始化 | GLM-4.1V/4.5V/4.6V：AIMv2-Huge 初始化 | GLM-4.5V & GLM-4.1V-Thinking, arXiv 2507.01006 §2 |
| 从零、只用 NTP | K3 MoonViT-V2：从零 NTP，理由主要是训练稳定（SigLIP 初始化的梯度范数持续偏高、频繁尖峰，Fig. 6） | Kimi K3, arXiv 2607.24653（站内 K3 第 6 篇已讲） |
| 用 LLM 权重初始化编码器 | Penguin-VL：Qwen3-0.6B 改双向注意力 + 2D-RoPE，warm-up 阶段加重建（蒸馏）损失；DeepSeek-OCR 2：DeepEncoder V2 用 Qwen2-0.5B 替换 CLIP，视觉 token 双向、causal flow query 因果 | Penguin-VL, arXiv 2603.06569 (2026-03)；DeepSeek-OCR 2, arXiv 2601.20552 (2026-01) |

### 1.6 Encoder-free / monolithic 路线

| 工作 | 做法 | 出处 |
|---|---|---|
| Fuyu-8B | decoder-only，图像 patch 线性投影直接进第一层，无图像编码器 | Adept blog「Fuyu-8B: A Multimodal Architecture for AI Agents」(2023-10)，adept.ai/blog/fuyu-8b（无论文） |
| EVE | 统一 decoder 里桥接视觉与语言 + 额外视觉监督；35M 公开数据追平同规模 encoder-based | Diao et al., *Unveiling Encoder-Free Vision-Language Models*, arXiv 2406.11832 (2024) |
| EVEv2 | 在一个模型内分解并层级关联视觉/语言，减少模态干扰 | Diao et al., *EVEv2: Improved Baselines for Encoder-Free Vision-Language Models*, arXiv 2502.06788 (2025) |
| Mono-InternVL / 1.5 | 冻结 LLM，嵌入一组视觉专家（多模态 MoE）；EViP 内生视觉预训练；首 token 延迟最多降 67% | arXiv 2410.08202 (2024)；arXiv 2507.12566 (2025-07) |
| HoVLE | 与 LLM 同构的因果 Transformer 作「整体嵌入」模块，先蒸馏视觉编码器特征和 LLM 文本嵌入 | arXiv 2412.16158 (2024-12) |
| SOLO | 单 Transformer | arXiv 2407.06438 (2024) |
| SAIL | 单 Transformer，图像 patch 双向、文本因果的 mixed attention；Mistral-7B 初始化，patch 14；数据扩到 512M 样本时接近模块化 MLLM | Lei et al., *The Scalability of Simplicity*, arXiv 2504.10462 (2025-04) |
| VoRA | 视觉能力以 LoRA 形式加进 LLM | *Vision as LoRA*, arXiv 2503.20680 (2025-03) |
| NEO | pre-Buffer + post-LLM 分区，Native 3D-RoPE（文本 H/W 索引为 0），32×32 patch，2.2B/9B，390M 图文对 | Diao et al., *From Pixels to Words – Towards Native Vision-Language Primitives at Scale*, arXiv 2510.14979 (2025-10) |
| Gemma 4 12B | 「从零训、统一、encoder-free」：48×48×3 RGB patch 经一个 35M 参数的 matmul 进 LLM，加 2D 坐标位置嵌入再 LayerNorm；音频 40ms 块直接投影 | Gemma 4 Technical Report, arXiv 2607.02770 §2.3 |

## 2. 值得在文章里推导的东西

### 2.1 token 数公式（所有模型通用的骨架）

设输入 resize 后为 $H\times W$，patch 边长 $p$，合并核 $m$（2×2 合并 $m=2$，3×3 pixel-unshuffle $m=3$）：

$$N_{patch} = \frac{H}{p}\cdot\frac{W}{p},\qquad T_{LLM} = \frac{N_{patch}}{m^2} + n_{special}$$

每个 LLM token 覆盖 $(pm)^2$ 个像素。**（补）** 实例（脚本复算）：

| 模型 | 输入 | $p$ | $m$ | patch 数 | LLM token | 每 token 像素 | 出处 |
|---|---|---|---|---|---|---|---|
| LLaVA-1.5 | 336² | 14 | 1 | 576 | 576 | 14² = 196 | arXiv 2310.03744 |
| SigLIP so400m-384 | 384² | 14 | 1 | 27² = 729 | 729 | 196 | LLaVA-OV §3（729） |
| Qwen2-VL | 224² | 14 | 2 | 256 | 64 + 2 = 66 | 28² = 784 | Qwen2-VL §2.1 |
| InternVL 2.5/3.5 tile | 448² | 14 | 2 | 1024 | 256 | 784 | InternVL2.5 §2.1 |
| Qwen3-VL / Qwen3.5 | 1024² | 16 | 2 | 4096 | 1024 | 32² = 1024 | HF config（patch 16、merge 2） |
| DeepSeek-ViT (V4.1) | 1344² | 14 | 3 | 96² = 9216 | 32² = 1024 | 42² = 1764 | 站内 V4.1 PLAN 第 7 篇 |
| K3 MoonViT-V2 | 3584² | 14 | 2 | 65536 | 16384 | 784 | 站内 K3 第 6 篇 |
| DeepSeek-OCR Base | 1024² | 16 | 卷积 16× | 4096 | 256 | 4096（=64²） | DeepSeek-OCR §3.2.1 |
| Gemma 4（31B 等） | 按预算 | 16 | 3×3 pool | — | ≤ 1120 | 48² = 2304 | Gemma 4 §2.1 |
| Gemma 4 12B（encoder-free） | 按预算 | 48 | 1 | — | ≤ 1120（推测同预算，未核实） | 2304 | Gemma 4 §2.3 |
| NEO | — | 32 | 1 | — | — | 1024 | NEO Fig. 1 |

一个值得在文章里点出的事实 **（我的解读）**：encoder-free 模型的 patch 边长（NEO 32、Gemma 4 12B 48）恰好等于 encoder-based 模型「patch × 合并核」后的有效边长（Qwen3-VL 32、Gemma 4 其他尺寸 48）。也就是说，两条路线在 LLM 侧每个 token 吃进的像素一样多，差别只在这 $(pm)^2\times 3$ 个数在进 LLM 前经过了多少层非线性。

### 2.2 resize 规则（「原生分辨率」并不等于不缩放）

**Qwen2-VL / 2.5-VL `smart_resize`**（transformers `models/qwen2_vl/image_processing_qwen2_vl.py` L63–89）：令 factor $=pm=28$，

1. $\bar h = \mathrm{round}(h/28)\cdot 28$，$\bar w$ 同理；宽高比 > 200 直接报错。
2. 若 $\bar h\bar w > \text{max\_pixels}$：$\beta=\sqrt{hw/\text{max\_pixels}}$，$\bar h=\lfloor h/\beta/28\rfloor\cdot 28$。
3. 若 $\bar h\bar w < \text{min\_pixels}$：$\beta=\sqrt{\text{min\_pixels}/hw}$，向上取整。

Qwen2.5-VL-7B `preprocessor_config.json`：min_pixels 3136 = 56²（4 个 token），max_pixels 12845056 = 16384×784（16384 个 token）。Qwen3-VL-8B / Qwen3.5-397B-A17B：`shortest_edge` 65536 = 256²（64 token），`longest_edge` 16777216 = 4096²（16384 token），patch 16、merge 2（仅 config）。

**Gemma 4 Algorithm 1**：$m=k\cdot p$（$k=3,p=16\Rightarrow m=48$），$T=N_{max}\cdot m^2$，$f=\sqrt{T/(HW)}$，$H_{target}=\lfloor fH/m\rfloor\cdot m$。例：572×1024、$N_{max}=10$ → 96×192 → 72 个 patch → 3×3 pool → 8 个 soft token（Gemma 4 Fig. 2）。

**InternVL 切块**：预定义宽高比集合（1:1 … 1:6, 2:3, 3:2 …），选最接近的网格切 448² tile，再加一张缩略图，token $=(n+1)\times 256$（InternVL3.5 Fig. 2：800×1300 → 2:3 网格 896×1344）。

**单张图在 Qwen 系里会被复制成两帧**：processor 里 `patches.unsqueeze(6).expand(..., temporal_patch_size, ...)`（L199–210），配合 3D patch embedding（temporal_patch_size=2）（仅代码）。GLM-4.1V 论文明说了同一做法（§2「For single-image inputs, the image is duplicated」）。

### 2.3 ViT 的 FLOPs 账本与窗口注意力

每层前向 FLOPs（$N$ 个 patch，宽度 $d$，层参数 $P_\ell$）：

$$F_\ell \approx \underbrace{2NP_\ell}_{\text{线性层}} + \underbrace{4N^2 d}_{QK^\top,\ AV}$$

窗口大小为 $w$ 个 patch 时注意力项变成 $4Nwd$。**（补）** 用 Qwen2.5-VL ViT（$d=1280$，32 层，约 675M，窗口 8×8=64 patch，4 层全局）在 $N=65536$（max_pixels 对应的 patch 数）算：

| 项 | FLOPs | 相对线性层 |
|---|---|---|
| 线性层 $2PN$ | 8.85e13 | 1.00 |
| 若 32 层都全局注意力 | 7.04e14 | 7.95 |
| 28 层窗口 + 4 层全局 | 8.86e13 | 1.00 |

结论：窗口注意力把注意力项压到和线性层同量级，但在最大分辨率下这部分几乎全由那 4 层全局注意力贡献。「窗口注意力让 ViT 变线性」只在全局层占比趋零时成立。对照 LLM 侧：7B LLM 处理 $N/4$ 个视觉 token 的线性层 FLOPs = 2.29e14，72B 为 2.36e15。

DeepSeek-OCR 的做法是同一账本的另一个解：先用 80M 的窗口注意力 SAM 吃 4096 个 patch，16× 卷积压到 256 个 token 后，才进 300M 的全局注意力 CLIP（§3.2.1）。

### 2.4 编码器与 LLM 的算力配比

**（补）** 只算线性层，单张图编码器 FLOPs $\approx 2P_{enc}N$，LLM 处理这张图的 token $\approx 2P_{act}N/m^2$，比值：

$$r = \frac{P_{enc}\, m^2}{P_{act}}$$

- Qwen2.5-VL-7B：$0.675\times4/7.6\approx0.36$；72B：$\approx0.04$。
- Qwen3.5-397B-A17B（编码器与 SigLIP2-So400m 同形状，约 0.4B，未核实精确参数量）：$0.4\times4/17\approx0.09$。
- InternVL3.5-241B-A28B（InternViT-6B，5.5B）：$5.5\times4/28\approx0.79$。

这解释了为什么编码器规模和 LLM 总参数脱钩：$m^2$ 把编码器的成本放大了 4–9 倍，而 MoE 的激活参数并不随总参数线性增长。也可以接上站内 V4.1 第 8 篇的 EPD 分离和 InternVL3.5 的 DvD（视觉与语言部署在不同 GPU）。

### 2.5 对比学习：InfoNCE、互信息上界、sigmoid 的推导

**(a) 对称 InfoNCE**（SigLIP §3.1 写出的 CLIP 目标）：

$$L_{softmax} = -\frac{1}{2|B|}\sum_{i=1}^{|B|}\Big(\log\frac{e^{t x_i\cdot y_i}}{\sum_j e^{t x_i\cdot y_j}} + \log\frac{e^{t x_i\cdot y_i}}{\sum_j e^{t x_j\cdot y_i}}\Big)$$

**（补）** 对 logit $s_{ij}=t x_i\cdot y_j$ 求导：图→文方向 $\partial L/\partial s_{ij} = (p_{ij}-\delta_{ij})/(2|B|)$，$p_{ij}$ 是第 $i$ 行 softmax。每个负例的梯度依赖整行的归一化项，所以要么 all-gather 全部 embedding、物化 $|B|\times|B|$ 矩阵，要么像 Inf-CL 那样分 tile 维护在线 log-sum-exp（和 FlashAttention 的 online softmax 同构，可链接站内 FlashAttention 调研）。

**(b) 互信息上界**（CPC，van den Oord et al., *Representation Learning with Contrastive Predictive Coding*, arXiv 1807.03748, §2.3；Poole et al., *On Variational Bounds of Mutual Information*, arXiv 1905.06922）：

$$I(X;Y) \ge \log |B| - L_{InfoNCE}$$

**（补）** CLIP 的 $|B|=32768$，$\log|B|\approx10.4$ nats（≈15 bit）。损失降到 0 时，这个目标最多「认证」15 bit 的图文互信息，够在 3 万张图里认出配对的那张。一段截图里的文字信息量远超这个数。**（我的解读）** 这不等于编码器只能存 15 bit，而是说：一旦 batch 内的配对能被认出来，目标就不再奖励多记细节。这和 ARO（arXiv 2210.01936）的论证一致：现有检索数据集上不用组合与词序信息就能做好检索，对比预训练优化的正是这种检索，所以模型没有动力学组合信息。

**(c) Sigmoid 损失**（SigLIP §3.2，以 Algorithm 1 为准）：

$$L_{sigmoid} = -\frac{1}{|B|}\sum_{i=1}^{|B|}\sum_{j=1}^{|B|}\log\sigma\big(z_{ij}(t\,x_i\cdot y_j + b)\big),\quad z_{ij}=\begin{cases}1 & i=j\\-1&i\ne j\end{cases}$$

（本地 PDF 抽取的正文公式里 $b$ 的符号与 Algorithm 1 `logits = dot(zimg, ztxt.T) * t + b` 不一致，写文章时对照 PDF 原图，以伪代码为准。）

**（补）为什么 $b=-10$。** 一个 batch 有 $|B|$ 个正对、$|B|^2-|B|$ 个负对，正对的先验比例约 $1/|B|$，先验 log-odds $=\log\frac{1}{|B|-1}$。$|B|=32\text{k}$ 时约 $-10.4$。初始化时随机 embedding 的 $x\cdot y\approx0$，logit $\approx b$，$b=-10$ 让模型一开始就输出先验，论文的说法是「starts roughly close to the prior」。反过来算 $b=0$ 的情形：每个负对贡献 $\log 2\approx0.69$，一行 32767 个负对合计约 2.27e4，正对只贡献 0.69，初期梯度几乎全在「把所有 logit 压低」上，这就是论文说的「massive over-correction」。

**（补）梯度为什么能分块。** $\partial L/\partial s_{ij} = -z_{ij}\,\sigma(-z_{ij}s_{ij})/|B|$，只依赖 $(i,j)$ 这一格。于是 §3.3 的 chunked 实现：每台设备先算本地 $b\times b$ 块（含正对），再用 collective permute 把文本 embedding 传给邻居，转 $D$ 圈；任一时刻只物化 $b^2$ 而不是 $|B|^2$；$D$ 次 permute 通常比两次 all-gather 快。

**数字**：sigmoid 与 softmax 都在 batch ≈32k 饱和（Fig. 2；小 batch 时 sigmoid 明显更好）；batch 16k 时有 268M 个负对、16k 个正对（§4.8）；SigLiT 只用 4 张 TPUv4（§4.4）。

### 2.6 位置嵌入插值与 2D RoPE

- **可学习绝对位置嵌入的插值**（GLM-4.1V Eq.(1)(2)）：网格 $H_p\times W_p$ 上整数坐标 $(w,h)$ 归一化到 $[-1,1]$：$g_{norm}=2\cdot\big(\frac{w+0.5}{W_p},\frac{h+0.5}{H_p}\big)-1$，再在原表 $P_{orig}$ 上 bicubic 采样。Kimi-VL/MoonViT 用的是同一思路（init 64×64，仅 config：`init_pos_emb_height/width = 64`），Qwen3-VL `num_position_embeddings = 2304 = 48²`（仅 config）。
- **Axial 2D RoPE**：把 head 维 $d_h$ 一分为二，前半按 $h$ 旋转、后半按 $w$ 旋转，每轴 $d_h/4$ 个频率（transformers `Qwen2VLVisionRotaryEmbedding.compute_axial_rope_parameters`：`spatial_dim = dim // 2`，`inv_freq = 1/base^(arange(0, spatial_dim, 2)/spatial_dim)`）。由 1D RoPE 的 $R_m^\top R_n = R_{n-m}$ 直接推出：$q$、$k$ 的内积只依赖 $(h_q-h_k, w_q-w_k)$。1D 推导链已在 `drafts/llm-arch/refs/positional-encoding.md` §2.3–2.4，引用即可。
- **RoPE-Mixed**（arXiv 2403.13298）：每个频率对同时有 $x$、$y$ 分量 $\theta_x, \theta_y$ 且可学习，能表达对角方向；axial 只能表达沿轴的频率。论文用 2D FFT 重建对比两者（§3.3）。
- **NaViT factorized**：$\phi_x(\cdot)+\phi_y(\cdot)$；fractional 形式 $\phi(r), r=p/\text{side}$ 与图大小无关，但宽高比只隐含在 patch 数里（§2.1）。

### 2.7 生成式目标为什么保细节

- **AIMv2 目标**（§2.1）：$P(S)=\prod_{j=1}^{I+T}P(S_j|S_{<j})$，图在前、文在后；$L_{img}=\frac1I\sum_i\|\hat x_i(x_{<i})-x_i\|_2^2$（只对非前缀 patch），$L_{text}=-\frac1T\sum_t\log P(x_t|x_{<t})$，$L=L_{text}+\alpha L_{img}$。
- **（我的解读）** captioning 的 CE 对 caption 里每一个 token 都要付出 $-\log p$，要把图里的字逐字说出来就得把字形信息一路保到编码器输出；对比损失只要求在 batch 里分得出来。两者在 IN-1k 分类上几乎一样（AIMv2 Table 9b：CLIP 16k 85.2 / AIMv2 85.6），但在 TextVQA 上差 11 分以上，这是「目标决定保留什么」最干净的一组对照。

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| TextVQA：CLIP 24.6（bsz 8k）/ 26.3（16k），CapPa 30.6，AIMv2 37.5；IN-1k 84.6 / 85.2 / 84.7 / 85.6 | 同架构（SwiGLU+RMSNorm）、同数据，冻结编码器接 LLM | AIMv2 arXiv 2411.14402 Table 9b |
| AIMv2 只用图像目标（AIMv1）TextVQA 12.7；caption-only bidir 34.4 / prefix 36.5 | 同上 | AIMv2 Table 9a |
| $\alpha$ = 0.2/0.4/0.6 时 TextVQA 37.4/37.5/37.4 | 像素损失权重 | AIMv2 Table 9c |
| Web-DINO ViT-2B 只用 1.3% 文本密集子集：OCR & Chart 比同尺寸 CLIP ViT-2B（全数据）高 +4.3%，平均 VQA 高 +0.7% | MetaCLIP 2B 图，均 2B 样本 | Web-SSL arXiv 2504.01017 Table 2 |
| Light filter（任何含文字图，保留 50.3%）：OCR & Chart +6.4%（相对全数据 Web-DINO） | 同上 | Web-SSL Table 2 |
| 重过滤后 ChartQA +24.2%、OCRBench +13.8% | 同上 | Web-SSL Table 2 下方正文 |
| MMVP CLIP-blind pair 判据：CLIP 余弦 > 0.95 且 DINOv2 余弦 < 0.6；9 类视觉模式 | — | MMVP arXiv 2401.06209 §2 |
| 最后一层特征比倒数第二层在 ScienceQA 上低 0.96%（89.96%） | LLaVA，CLIP ViT-L/14 | LLaVA arXiv 2304.08485 Table 8 |
| CLIP：400M 图文对，batch 32,768，τ 初值 0.07，logit 缩放上限 100，文本 ≤ 76 token | — | CLIP arXiv 2103.00020 §2 |
| SigLIP：$t'=\log 10$、$b=-10$；batch 32k 饱和；chunked 显存 $|B|^2\to b^2$ | — | SigLIP §3.2–3.3、§4 |
| SigLIP 2：LocCa 0–100%，self-distill + masked prediction 在 80% 加入；权重 1 与 0.25，再按 B/L/So400m/g 乘 0.25/0.5/1.0/0.5；NaFlex 序列长度 {128,256,576,784,1024} | — | SigLIP 2 §2 |
| PEcoreG 2B；水平翻转 TextCaps 检索只掉 0.1% | 鲁棒预训练含 hflip 增广 | PE §2.5 |
| Qwen2.5-VL ViT：hidden 1280，32 层，16 头，intermediate 3456（论文）/ 3420（HF config），patch 14，窗口 112，全局层 {7,15,23,31} | 3B/7B/72B 共用 | Qwen2.5-VL Table 1；Qwen2.5-VL-7B config.json |
| Qwen2-VL ViT 675M，三个尺寸共用；DFN ViT 初始化 | — | Qwen2-VL §2、§2.2 |
| Qwen3-VL：SigLIP2-So400m（2B/4B 用 SigLIP2-Large 300M）；depth 27、hidden 1152、patch 16、DeepStack 层 [8,16,24] | config 为 8B | Qwen3-VL §2；HF config |
| Qwen3-ViT vs SigLIP-2：InfoVQA 66.1 vs 58.7，OCRBench 78.7 vs 77.2，OmniBench 53.0 vs 50.1 | 同接 Qwen3-1.7B、1.5T token | Qwen3-VL Table 11 |
| Qwen3.5-397B-A17B 视觉塔：depth 27、hidden 1152、patch 16、`deepstack_visual_indexes: []` | 仅 config | HF config（2026-10-02 读） |
| InternViT-6B：5.9B（初版），48 层，hidden 3200，25 头，QK-Norm + RMSNorm | — | InternVL2.5 §2.2 |
| InternVL2.5-78B 用约 120B token，「不到 Qwen2-VL 1.4T 的 1/10」 | 作者归因于 6B 编码器 | InternVL2.5 §1、§3 |
| InternVL3.5：≤30B-A3B 用 InternViT-300M，38B 与 241B-A28B 用 InternViT-6B（5.5B）；Flash 版视觉 token 减 50% | — | InternVL3.5 Table 1、§2 |
| MM1：分辨率 224→336 各指标约 +3%；ViT-L→ViT-H 通常 < 1% | — | MM1 arXiv 2403.09611 §3「Encoder Lesson」 |
| Kimi-VL MoonViT：$L=L_{siglip}+2L_{caption}$，2T token CoCa 式训练 + 0.1T 对齐；Thinking-2506 单图 3.2M 像素 | — | Kimi-VL §2 |
| K2.5 早融合消融：vision:text = 10:90（早）vs 50:50（晚），OCR 65.7 vs 61.5 | 固定总 token | K2.5 arXiv 2602.02276 Table 1 |
| DeepSeek-OCR：DeepEncoder ≈380M（SAM-base 80M + CLIP-L 300M）；1024² → 4096 patch → 256 token；压缩比 < 10× 时 97%，20× 时约 60% | Fox benchmark | DeepSeek-OCR §1、§3.2 |
| DeepSeek-OCR 2：视觉 token 256–1120；Qwen2-0.5B 作编码器；OmniDocBench v1.5 比 v1 高 3.73% | — | DeepSeek-OCR 2 §1 |
| Gemma 4：视觉编码器 150M（E2B/E4B）/ 550M（26B-A4B、31B），patch 16；550M 形状 1152 / 4304 / 16 头 / 27 层；token 预算 70–1120；预训练中编码器冻结 | — | Gemma 4 §2.1、Table 1、Table 10 |
| Gemma 4 12B：48×48×3 patch，35M 参数 matmul 替代 550M 编码器 | — | Gemma 4 §2.3 |
| Seed-ViT 532M；MIM 阶段 75% mask，teacher EVA02-CLIP-E；三阶段 batch 55,296 / 32,768 / 1,024 | — | Seed1.5-VL §2.1、Table 2 |
| OpenVision 2（ViT-L/14）：83h→57h、24.5GB→13.8GB；TextVQA 59.0 vs 57.7 | res 224 | OpenVision 2 摘要、§4 |
| NaViT：packing 后 padding token < 2% | — | NaViT §2.2 |

## 4. 代表模型做法对照表

| 模型（时间） | 编码器 / 参数 | 初始化与训练目标 | patch / 合并 | 位置编码 | 分辨率策略 | 出处 |
|---|---|---|---|---|---|---|
| LLaVA-1.5 (2023-10) | CLIP ViT-L/14-336，~0.3B | OpenAI CLIP，冻结 | 14 / 无 | 1D 可学习 | 固定 336 | arXiv 2310.03744 |
| LLaVA-OneVision (2024-08) | SigLIP so400m-384 | SigLIP | 14 / 无（729/块） | 可学习 | AnyRes-9 | arXiv 2408.03326 |
| InternVL3.5 (2025-08) | InternViT-300M / 6B | 对比 → NTP 增量 | 14 / pixel shuffle 2×2（Flash 可选 4×4） | 可学习 | 448 tile + 缩略图 | arXiv 2508.18265 |
| Qwen2.5-VL (2025-02) | 自研 ViT ~0.67B | 从零：CLIP 预训练 → 对齐 → 端到端 | 14 / 2×2 MLP | 2D RoPE（无绝对 PE） | smart_resize，原生分辨率；窗口注意力 | arXiv 2502.13923 |
| Qwen3-VL (2025-09/11) | SigLIP2-So400m / Large | SigLIP 2 续训，动态分辨率 | 16 / 2×2 + DeepStack（3 层） | 2D RoPE + 插值绝对 PE（48²） | smart_resize（64–16384 token） | arXiv 2511.21631；HF config |
| Kimi-VL (2025-04) | MoonViT 400M | SigLIP-so400m 初始化，SigLIP + caption（λ=2） | 14 / 2×2 pixel shuffle | 2D RoPE + 插值绝对 PE（64²） | NaViT 打包 | arXiv 2504.07491 |
| Kimi K2.5 (2026-02) | MoonViT-3D | SigLIP 初始化，只用 caption CE 续训 | 同上 + 4 帧时间平均 | 同上 | NaViT 打包 | arXiv 2602.02276 |
| Kimi K3 (2026-07) | MoonViT-V2 0.4B，27 层 | **从零，NTP** | 14 / 2×2 + 时间池化 | 2D RoPE + 可学习 2D PE | 3584² → 16384 | 站内 K3 第 6 篇 |
| GLM-4.1V/4.5V (2025-07) | AIMv2-Huge | AIMv2 初始化 | 14 / 2×2；3D 卷积 | 2D RoPE + bicubic 插值 PE | 宽高比 > 200:1、>4K | arXiv 2507.01006 |
| Seed1.5-VL (2025-05) | Seed-ViT 532M | MIM → 原生分辨率对比 → 全模态 | — / 2×2 平均池化 | 2D RoPE | 原生分辨率 | arXiv 2505.07062 |
| DeepSeek-OCR (2025-10) | DeepEncoder 380M | SAM-base + CLIP-L 串联 | 16 / 卷积 16× | — | 多模式 64–400 token + Gundam 切块 | arXiv 2510.18234 |
| DeepSeek-V4.1 (2026) | DeepSeek-ViT | SigLIP 对比 47B 对 → 接 4B MoE 自回归 236B token | 14 / 3×3 pixel-unshuffle；线性 patch embedding（为 Muon） | 2D RoPE | 1344² → 1024 | 站内 V4.1 PLAN 第 7 篇 |
| Penguin-VL (2026-03) | Penguin-Encoder（Qwen3-0.6B 改） | LLM 权重初始化 + 重建蒸馏 + CE | — | 2D RoPE，双向注意力 | 原生分辨率 | arXiv 2603.06569 |
| Gemma 4 (2026-06) | 150M / 550M；12B 无编码器 | 预训练中冻结（来源未写明） | 16 / 3×3 pool；12B 为 48 直投 | axial 2D RoPE + 2D 绝对 PE | 固定 token 预算，保宽高比 | arXiv 2607.02770 |

## 5. 常见误解与澄清

1. **「SigLIP 比 CLIP 强，是因为 sigmoid 能开更大的 batch。」** 两者都在约 32k 饱和（SigLIP Fig. 2），SigLIP 的优势主要在小 batch 和工程上（无全局归一化、显存 $b^2$）。softmax 也可以分 tile 计算（Inf-CL arXiv 2410.17243 跑到 4M/12M batch）。准确说法：sigmoid 去掉的是「每个负例的梯度依赖整行归一化项」这个耦合。
2. **「对比学习编码器不会读字。」** 相对 SSL，CLIP 系反而更擅长 OCR（Web-SSL Fig. 3：CLIP 在 OCR & Chart 上领先；PE §2.5 称 SigLIP「known for good OCR performance」）。真正的差距是相对 captioning/自回归目标（AIMv2 Table 9b），以及低分辨率预训练。
3. **「SSL 学不会文字，因为没有语言监督。」** Web-SSL 显示主要是数据分布：只用 1.3% 文本密集图，Web-DINO 的 OCR & Chart 就反超同尺寸 CLIP（Table 2）。
4. **「最后一层特征最好。」** LLaVA 用倒数第二层（Table 8）；PE 的核心结论就是最好的特征在中间层（Fig. 8）；Qwen3-VL 用 DeepStack 取第 8/16/24 层。但 Qwen3.5 的 config 里 `deepstack_visual_indexes` 为空，DeepStack 被去掉了，原因没有公开（仅 config）。
5. **「视觉 token 数 = patch 数。」** 要除以 $m^2$ 再加特殊 token：Qwen2-VL 224² 是 256 个 patch，进 LLM 的是 66 个 token（§2.1）。
6. **「原生分辨率 = 不缩放。」** smart_resize 仍然把边长取整到 28/32 的倍数并夹在 min/max_pixels 之间；Gemma 4 按 48 向下取整到 token 预算。
7. **「窗口注意力让 ViT 的成本随 patch 线性增长。」** Qwen2.5-VL 还留着 4 层全局注意力；在 65536 个 patch 时，这 4 层的注意力 FLOPs 已与全部线性层相当（§2.3，补）。
8. **「有了 2D RoPE 就不需要绝对位置嵌入。」** Qwen2-VL/2.5-VL 是删掉了，但 MoonViT、GLM-4.1V、Qwen3-VL、Gemma 4、K3 都保留了可学习绝对 PE 再插值，理由是保住预训练编码器的能力（Kimi-VL §2、GLM-4.1V §2）。
9. **「LLM 越大，视觉编码器也要越大。」** Qwen2-VL 三个尺寸共用 675M；Qwen3.5-397B 用约 0.4B；Gemma 4 31B 用 550M。InternVL 是例外（6B），它「1/10 训练 token」的说法同时混着编码器复用、数据质量，不是受控对照。
10. **「Encoder-free 就是没有视觉参数。」** Mono-InternVL 加视觉专家、EVEv2 分模态权重、NEO 有 pre-Buffer、Gemma 4 12B 有 35M 的 patch 投影；它们是把视觉参数挪进了 LLM。
11. **「Qwen3.5 的视觉编码器里用了 Gated DeltaNet / MoE。」**（emergentmind 的 Qwen3.5 页面这样写）Qwen3.5-Omni 报告 Table 1 写视觉编码器是 SigLIP2，HF config 是 27 层、1152 宽的普通 ViT；GDN 和 Hybrid MoE 在 LLM 主干里。
12. **「K3 证明对比预训练没用。」** K3 的理由首先是训练稳定性（梯度范数），其次是 NTP 目标更贴近 LLM 需要；它说的是「在这个规模下不是必要的初始化」。同期 Qwen3-VL、Qwen3.5、Gemma 4 仍用 SigLIP 系初始化或冻结。

## 6. 候选文章

### 篇 A：一张图变成多少个 token：patch、合并与分辨率预算
- kind：generic；优先级 1
- 要点：$N=HW/p^2$、$T=N/m^2$；每 token 像素 $(pm)^2$ 这把尺子（196 → 784 → 1024 → 1764 → 2304）；三种 resize 规则（smart_resize、tile、Gemma 4 预算）；单图复制成两帧；ViT FLOPs 账本与窗口注意力（含 4 层全局层的账）；编码器/LLM 算力比 $r=P_{enc}m^2/P_{act}$；DeepSeek-OCR 的「先窗口后压缩再全局」作为另一个解。
- 推的公式：§2.1–2.4 全部。
- 前置：站内 roofline、FlashAttention 调研（varlen）、serving cache；K3 第 6 篇的 16384 token 例子。
- 通用 vs 模型特有：通用；各模型只当实例，K3/V4.1 的数字引用连载。
- 资料充足度：充足（论文 + HF config + transformers 代码）。

### 篇 B：对比学习的编码器学到了什么：从 InfoNCE 到 SigLIP 的 sigmoid 损失
- kind：generic；优先级 1
- 要点：CLIP 目标；梯度对整行归一化的依赖；InfoNCE 的 $\log|B|$ 上界；sigmoid 逐对二分类；$b=-10$ 从先验 log-odds 推出；chunked 实现的显存和通信账；batch 饱和；softmax 也能分块（Inf-CL）；SigLIP 2 在 sigmoid 上叠了什么（LocCa、80% 时加自蒸馏和 masked prediction、NaFlex）。
- 推的公式：§2.5 (a)(b)(c)。
- 前置：交叉熵、softmax；站内 FlashAttention 的 online softmax（类比 Inf-CL）。
- 通用。资料充足（SigLIP/SigLIP 2/CLIP/CPC/Inf-CL 原文都读过）。

### 篇 C：为什么对比学习的编码器会漏小字：目标、分辨率、数据、层位置
- kind：generic；优先级 1（用户点名的重点）
- 要点：四个原因各配一个受控实验——目标（AIMv2 Table 9b、CapPa、ARO 的 bag-of-words、$\log|B|$ 上界）；分辨率（px/token、MM1 的分辨率 > 模型大小）；数据（Web-SSL 1.3% 过滤、Kimi-VL 加 OCR 数据后 caption loss 涌现）；层位置（LLaVA 倒数第二层、PE 中间层、DeepStack）。最后用 MMVP 说明除了小字还漏什么（朝向、计数、视角）。收尾时用 K3 的说法回扣，并说明它的主理由是稳定性。
- 推的公式：互信息上界、caption CE 与对比损失的比较（§2.7）。
- 前置：篇 B。
- 通用。资料充足；注意每条证据的实验条件不同，文章要写清楚。

### 篇 D：生成式预训练的视觉编码器：CapPa、AIMv2、OpenVision 2
- kind：lineage；优先级 2
- 要点：CLIP 当年为什么选对比（CLIP Fig. 2：transformer LM 比 bag-of-words 预测慢 3×，对比再快 4×，衡量标准是 zero-shot ImageNet）；CapPa 的 parallel prediction；AIMv2 prefix attention + 像素回归 + caption；OpenVision 2 去掉文本编码器、遮 2/3 视觉 token；Kimi 系从「SigLIP + caption」到「只用 caption」再到「从零 NTP」。
- 推的公式：AIMv2 目标、prefix mask 的采样。
- 前置：篇 B。
- lineage；资料充足。

### 篇 E：原生分辨率的 ViT：NaViT 打包、2D RoPE 与位置嵌入插值
- kind：generic；优先级 1
- 要点：packing + block-diagonal mask（与 LLM 的 cu_seqlens varlen 一一对应）；factorized/fractional PE；可学习 PE 双线性/双三次插值（GLM-4.1V 公式）；axial 2D RoPE 从 1D 推出（引用站内 RoPE 调研）；RoPE-Mixed；为什么多数模型两种位置编码都留；NaFlex；Qwen2.5-VL 窗口注意力与 patch 重排（processor 先按 2×2 组排好，PatchMerger 才能直接 view）。
- 推的公式：2D RoPE 内积只依赖 $(\Delta h,\Delta w)$；插值坐标映射。
- 前置：站内 RoPE 与长度外推调研。
- 通用；LLM 侧的 M-RoPE / interleaved MRoPE 留给多模态位置编码那篇（见 scope）。资料充足（论文 + transformers 代码）。

### 篇 F：编码器从哪来、要多大：初始化路线与规模配比
- kind：lineage；优先级 2
- 要点：五条初始化路线（§1.5 表）；Qwen 系（DFN → 从零 CLIP → SigLIP2 续训）和 Kimi 系的演化；用 LLM 权重初始化（Penguin-VL、DeepSeek-OCR 2）；规模：多数 0.3–0.7B 与 LLM 脱钩，InternVL 例外；$r=P_{enc}m^2/P_{act}$；部署侧接 EPD/DvD。
- 推的公式：算力配比。
- 前置：篇 A、B。
- 通用为主；K3/V4.1 的部分只引用。资料：充足，但「编码器规模」缺受控实验（InternVL 的说法是混杂对照）。

### 篇 G：去掉视觉编码器：从 Fuyu 到 Gemma 4 12B
- kind：lineage；优先级 2
- 要点：encoder-free 要解决的三个问题（收敛慢、模态冲突、语言能力退化）；EVE 的额外视觉监督、Mono-InternVL 的视觉专家、SAIL 的 mixed attention、NEO 的 pre-Buffer 与 Native-RoPE、Gemma 4 12B 的 48×48 直投；用每 token 像素那把尺子对齐 encoder-free 与 encoder-based；Seed1.5-VL 明确不选 encoder-free 的理由（训练效率）。
- 推的公式：patch 投影参数量 $(48\cdot48\cdot3)\times d$ 的账（d 需从 config 核实）。
- 前置：篇 A。
- lineage；资料中等：Gemma 4 12B 只有一段描述，没有消融。

### 篇 H：动手：同一张截图在五个模型里各变成多少 token
- kind：hands-on；优先级 3
- 要点：用 transformers 的 image processor（Qwen2.5-VL、Qwen3-VL、InternVL、Gemma 4、Kimi-VL）对同一组截图/文档跑 resize 和 token 计数，画 px/token 与字号的关系；可选：用 PE/SigLIP 2 做分层 linear probe 看 OCR 特征在哪一层最好。
- 前置：篇 A。资料：需要本地跑，Gemma 4 processor 的实现未核实。

## 7. 最该画的图

1. **像素到 LLM token 的流水线图**：resize → patch 网格 → ViT（窗口/全局层标注）→ 2×2 合并 → LLM token，旁边一列标出各模型的每 token 像素（196/784/1024/1764/2304）。回答「一张图为什么是这么多 token、每个 token 管多大一块」。
2. **对比学习的 B×B 相似度矩阵**：左边 softmax（行、列各归一化，箭头表示每格依赖整行），右边 sigmoid（每格独立），下方 chunked 实现的设备环。回答「sigmoid 到底去掉了什么耦合、为什么能分块」。
3. **「目标决定保留什么」柱状图**：AIMv2 Table 9b 的 IN-1k 与 TextVQA 并排（CLIP 8k/16k、CapPa、AIMv2），配 Web-SSL 过滤实验。回答「为什么对比编码器分类不差、读字差」。
4. **分层特征曲线**：PE Fig. 8 式的「层号 vs 任务分数」示意（OCR/VQA、空间任务、分类各一条），标出 LLaVA 倒数第二层、DeepStack 取的层。回答「为什么不能只取最后一层」。
5. **NaViT 打包 + block-diagonal mask**：三张不同尺寸的图拼成一条序列，下方注意力 mask 与 cu_seqlens。回答「原生分辨率怎么批处理」，并与 LLM varlen 对照。
6. **axial 2D RoPE 的 head 维度分配**：$d_h$ 前一半给 h、后一半给 w，每轴 $d_h/4$ 个频率；对比 RoPE-Mixed。回答「2D RoPE 怎么从 1D 来」。
7. **编码器规模 vs LLM 激活参数散点**：Qwen 系、InternVL、Kimi、Gemma 4、Seed、GLM，标出 $r$ 的等值线。回答「编码器为什么不跟 LLM 一起变大」。
8. **初始化路线时间线**：CLIP → SigLIP → SigLIP+caption → caption-only → 从零 NTP → LLM 初始化 → encoder-free。回答「编码器的来源是怎么一步步变的」。

## 8. 2025H2–2026 新进展

| 日期 | 进展 | 出处 |
|---|---|---|
| 2025-07 | Meta CLIP 2：全球多语言 CLIP 配方 | arXiv 2507.22062 |
| 2025-07 | RICE：区域聚类判别，强化 OCR 与区域语义；LLaVA-OneVision-1.5（2025-09）采用 | arXiv 2507.20025；arXiv 2509.23661 |
| 2025-07 | GLM-4.1V/4.5V：AIMv2-Huge 初始化 + 2D RoPE + bicubic 插值 PE | arXiv 2507.01006 |
| 2025-07 | Mono-InternVL-1.5 | arXiv 2507.12566 |
| 2025-08 | DINOv3：7B SSL，Gram anchoring | arXiv 2508.10104 |
| 2025-08 | InternVL3.5：ViR 按语义选压缩率，DvD 视觉/语言分离部署 | arXiv 2508.18265 |
| 2025-09 | OpenVision 2：只用 caption 损失，扩到 1B | arXiv 2509.01644 |
| 2025-09 | Qwen3-VL 发布（技术报告 2025-11）：SigLIP 2 续训、DeepStack 取 ViT 中间层、interleaved MRoPE | arXiv 2511.21631 |
| 2025-10 | NEO：原生 VLM primitive，32×32 patch，390M 图文对 | arXiv 2510.14979 |
| 2025-10 | DeepSeek-OCR：上下文光学压缩，DeepEncoder | arXiv 2510.18234 |
| 2025-10 | Glyph：视觉-文本压缩扩上下文 | arXiv 2510.17800 |
| 2025-11 | TIE：按文本 query 条件化的图像编码器，DocVQA/InfoVQA 最多 +6，tile 数减半 | arXiv 2511.20770 |
| 2025-12 | VL-JEPA：预测文本 embedding 而非 token | arXiv 2512.10942 |
| 2026-01 | DeepSeek-OCR 2：Qwen2-0.5B 作视觉编码器，causal flow query 重排视觉 token | arXiv 2601.20552 |
| 2026-01 | The Spatial Blindspot of VLMs：CLIP 式编码器 + 1D 展平丢失空间结构，测试替代目标与 2D 位置编码 | arXiv 2601.09954 |
| 2026-02 | Kimi K2.5：MoonViT-3D 只用 caption 续训；早融合低视觉比例更好 | arXiv 2602.02276 |
| 2026-02 | Qwen3.5：原生多模态，视觉塔与 Qwen3-VL 同形状，DeepStack 关闭（仅 config） | HF Qwen/Qwen3.5-397B-A17B config.json |
| 2026-03 | Penguin-VL：用 Qwen3-0.6B 初始化视觉编码器，明确提出对比学习的「objective mismatch」 | arXiv 2603.06569 |
| 2026-04 | Qwen3.5-Omni：视觉编码器沿用 Qwen3.5（SigLIP2 架构） | arXiv 2604.15804 |
| 2026-06 | Gemma 4：150M/550M 编码器 + 固定 token 预算；12B 为 encoder-free（35M patch 投影） | arXiv 2607.02770 |
| 2026-07 | Kimi K3：MoonViT-V2 从零 NTP（站内已讲） | arXiv 2607.24653 |

## 9. 待确认 / 没查到的点

1. **SigLIP 正文公式里 $b$ 的符号**：本地 PDF 抽取所见与 Algorithm 1 不一致，需对照 PDF 原图（v4 修订说明里提到「t vs t' init」的澄清）。
2. **Qwen2.5-VL ViT intermediate size**：论文 Table 1 写 3456，HF config 是 3420，原因未核实。
3. **Qwen3.5 去掉 DeepStack 的原因**：只在 config 里看到 `deepstack_visual_indexes: []`，没有找到官方说明；Qwen3.5 自己的技术报告未找到（只找到 Qwen3.5-Omni 报告）。
4. **Gemma 4 550M 编码器**：形状与 SigLIP So400m 一致（1152/4304/16/27），参数量却报 550M，差额来源未核实；编码器的预训练方式论文没写，未核实。
5. **Gemma 4 12B 的 token 预算**：是否与其他尺寸同样 70–1120，未核实；35M matmul 对应的 $d$ 未从 config 核实。
6. **Penguin-VL 重建损失的 teacher**：是哪个视觉模型未核实。
7. **K3 MoonViT-V2「与 SigLIP 初始化基线持平」**：K3 论文给的是文字结论和 Fig. 6 梯度范数，具体评测数表未找到。
8. **DeepSeek-ViT 参数量**：V4.1 PLAN 里没写，需从 V4.1 refs 或 config 核实。
9. **「编码器规模 vs LLM 规模」缺受控实验**：InternVL2.5 的「1/10 token」是混杂对照；MM1 只比了 ViT-L vs ViT-H。没有找到 2025–2026 年专门做这件事的论文（未核实是否存在）。
10. **InfoNCE 上界在 sigmoid 损失下的对应量**：CPC 的 $\log|B|$ 界是对 softmax InfoNCE 的；sigmoid 损失没有直接对应的界，文章里只能定性说，或标「这是我的解读」。
11. **DeepSeek-OCR 2 里「Gemini-3 Pro 最大 1120 视觉 token」**：只是该论文的引述，无一手来源。
12. **Fuyu-8B**：只有博客，无论文，训练数据与细节未公开。
13. **emergentmind 的 Qwen3.5 视觉编码器描述**（GDN、MoE 在编码器里）与 config 不符，判为二手误读；如有官方 Qwen3.5 报告需再核。

## 附：与站内已有内容的接口

- **只引用不重写**：1D RoPE 推导与外推（`drafts/llm-arch/refs/positional-encoding.md`；该文 §末已写明「多模态位置编码若要展开应另起一篇视觉编码器的文章」）；FlashAttention / varlen（`drafts/llm-perf/refs/flash-attention.md`）；roofline；MoE；K3 第 6 篇 MoonViT-V2 的配置与「从零 NTP」理由；K3 第 7、8 篇的 ViT 上下文并行与流水线气泡；V4.1 第 7 篇 DeepSeek-ViT 与分模态负载均衡、第 8 篇 EPD。
- **本子领域独有**：对比/生成/SSL 目标对比、漏小字的四个原因、NaViT 打包、2D RoPE 落地、token 数账本、encoder-free 谱系。
