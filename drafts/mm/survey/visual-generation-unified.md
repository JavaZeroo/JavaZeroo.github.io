# 视觉生成与理解-生成统一模型

调研日期 2026-10-02。所有 arXiv 编号已用 arxiv.org/abs 页面逐个核对标题与提交日期（脚本抓 `citation_title` / `citation_date`）。数字后面标出处；标「计算」的是我按论文或 config 的定义自己算的；标「未核实」的是只在二手资料里见到、没对上一手出处的。

---

## 0. 这一块回答 LLM 开发者的什么问题

读者懂 Transformer、NTP、MoE、RL、并行与推理服务，但下面这些问题答不上来：

1. **图像怎么变成「可以被生成」的 token**：理解侧的 ViT patch 只需要能被读懂；生成侧的 token 还必须能被解码回像素。离散码本（VQ/LFQ/FSQ/IBQ）和连续 latent（VAE）各自怎么训、坏在哪、压缩多少。
2. **一张图要生成多少个 token、多少步**：raster 自回归是 N 次串行 decode；扩散是 S 步、每步一次全序列前向；next-scale 是 log 级步数。这本账直接决定推理系统怎么搭。
3. **扩散 / flow matching 最少要懂什么**：ε / x / v 三种预测目标怎么互换、rectified flow 的速度场、CFG、timestep shift。不懂这些读不了 2025–2026 任何一篇图像生成报告。
4. **一个模型同时看图和画图，要做哪几个设计选择**：视觉表征共享还是解耦、生成头放在 LLM 里还是外接扩散、参数共享 dense / MoT / MoE、注意力掩码怎么混。Chameleon → Janus → Transfusion → BAGEL → HunyuanImage 3.0 → SenseNova-U1 其实就是在这几个轴上取不同的点。
5. **LLM 侧的老工具怎么迁移过来**：GRPO 怎么用到确定性 ODE 采样器上（Flow-GRPO）、KV cache 怎么用在参考图上（FLUX.2 klein KV）、Context Parallel 怎么切百万 token 的视频序列（Wan）、蒸馏为什么能把 40 步压到 4 步（DMD）。

---

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 生成侧视觉 tokenizer（离散）

| 子主题 | 核心机制 | 代表工作（arXiv / 年份 / 代码） |
|---|---|---|
| VQ-VAE | 最近邻量化 + straight-through 梯度 + codebook loss + commitment loss（β=0.25） | Neural Discrete Representation Learning, [1711.00937](https://arxiv.org/abs/1711.00937), 2017 |
| VQGAN | VQ-VAE + perceptual(LPIPS) + patch GAN 判别器；f16 下采样 | Taming Transformers for High-Resolution Image Synthesis, [2012.09841](https://arxiv.org/abs/2012.09841), 2020; github.com/CompVis/taming-transformers |
| ViT-VQGAN | ViT 编解码、低维 + l2 归一化码本查找，提高码本利用率 | Vector-quantized Image Modeling with Improved VQGAN, [2110.04627](https://arxiv.org/abs/2110.04627), 2021 |
| 残差量化 RQ | 多级残差码本，一个位置多个码 | Autoregressive Image Generation using Residual Quantization, [2203.01941](https://arxiv.org/abs/2203.01941), 2022 |
| LFQ（MAGVIT-v2） | 每维取 sign，log2K 个二值维度直接拼出 index，无查表；熵惩罚保证利用率；因果 3D CNN 统一图像/视频 | Language Model Beats Diffusion -- Tokenizer is Key to Visual Generation, [2310.05737](https://arxiv.org/abs/2310.05737), 2023；开源复现 Open-MAGVIT2 [2409.04410](https://arxiv.org/abs/2409.04410) |
| FSQ | 每维 tanh 有界后取整，隐式码本 ∏L_i，无辅助损失、利用率≈100% | Finite Scalar Quantization: VQ-VAE Made Simple, [2309.15505](https://arxiv.org/abs/2309.15505), 2023 |
| BSQ | 投到单位超球面再二值化 | Image and Video Tokenization with Binary Spherical Quantization, [2406.07548](https://arxiv.org/abs/2406.07548), 2024 |
| 大码本 | VQGAN-LC（10 万码本 99% 利用率）、SimVQ（一层线性重参数化码本防坍缩） | [2406.11837](https://arxiv.org/abs/2406.11837)；[2411.02038](https://arxiv.org/abs/2411.02038), 2024 |
| IBQ | 对「特征·全部码字」的 softmax 做 straight-through，让所有码字都有梯度；2^18 码本 | Scalable Image Tokenization with Index Backpropagation Quantization, [2412.02692](https://arxiv.org/abs/2412.02692), 2024（Emu3.5 的 tokenizer 基于它） |
| 1D tokenizer | 可学习 latent token 读全图，不保 2D 网格；256² 图只要 32 个 token | TiTok: An Image is Worth 32 Tokens for Reconstruction and Generation, [2406.07550](https://arxiv.org/abs/2406.07550), 2024 |
| 多尺度残差 tokenizer | 共享码本 V=4096、K 个尺度残差量化，供 next-scale 预测 | VAR [2404.02905](https://arxiv.org/abs/2404.02905)；Infinity 的 bitwise 版 [2412.04431](https://arxiv.org/abs/2412.04431) |

### 1.2 生成侧视觉 tokenizer（连续 latent）与「可扩散性」

| 子主题 | 核心机制 | 代表工作 |
|---|---|---|
| SD-VAE / LDM | KL 正则 VAE，f8c4；扩散在 latent 上做 | High-Resolution Image Synthesis with Latent Diffusion Models, [2112.10752](https://arxiv.org/abs/2112.10752), 2021 |
| 16 通道 VAE | SD3 比较 d=4/8/16 选 16；FLUX.1 VAE 16 通道 | SD3 [2403.03206](https://arxiv.org/abs/2403.03206)；FLUX.1 Kontext [2506.15742](https://arxiv.org/abs/2506.15742) |
| 高压缩 AE | 残差 autoencoding（space-to-channel 捷径）+ 解耦高分辨率适配；f32/f64/f128 | DC-AE: Deep Compression Autoencoder, [2410.10733](https://arxiv.org/abs/2410.10733), 2024 |
| 重建-生成矛盾 | latent 维度越高重建越好、生成越差；对齐 DINOv2 的 VF loss | VA-VAE: Reconstruction vs. Generation, [2501.01423](https://arxiv.org/abs/2501.01423), 2025 |
| 表征对齐 | DiT 中间层对齐冻结 DINOv2 特征，收敛快 17.5× | REPA [2410.06940](https://arxiv.org/abs/2410.06940)；端到端联训 VAE 的 REPA-E [2504.10483](https://arxiv.org/abs/2504.10483) |
| 表征自编码器 RAE | 冻结 DINO/SigLIP/MAE 编码器 + 训练 ViT 解码器当 latent 空间 | Diffusion Transformers with Representation Autoencoders, [2510.11690](https://arxiv.org/abs/2510.11690), 2025-10；文生图扩展 Scale-RAE [2601.16208](https://arxiv.org/abs/2601.16208), 2026-01 |
| 无 VAE latent | 冻结 DINO 特征 + 轻量残差分支补细节 | SVG [2510.15301](https://arxiv.org/abs/2510.15301)；SVG-T2I [2512.11749](https://arxiv.org/abs/2512.11749) |
| 回到像素 | x-prediction 让大 patch 的纯 ViT 直接在像素上去噪 | JiT: Back to Basics: Let Denoising Generative Models Denoise, [2511.13720](https://arxiv.org/abs/2511.13720), 2025-11；PixelFlow [2504.07963](https://arxiv.org/abs/2504.07963)；DeCo [2511.19365](https://arxiv.org/abs/2511.19365) |
| 工业 VAE 新趋势 | f16c64（与 f8c16 同总瓶颈）、语义对齐损失、文本密集数据 | Qwen-Image-2.0 [2605.10730](https://arxiv.org/abs/2605.10730)；Qwen-Image-VAE-2.0 [2605.13565](https://arxiv.org/abs/2605.13565), 2026-05 |

### 1.3 语义 tokenizer vs 重建 tokenizer（统一 tokenizer）

| 工作 | 机制 | 出处 |
|---|---|---|
| VILA-U | VQ 训练同时加对比损失 | [2409.04429](https://arxiv.org/abs/2409.04429), 2024 |
| TokenFlow | 语义码本 + 像素码本双码本，共享 index：`i* = argmin(d_sem,i + w_dis·d_pix,i)` | [2412.03069](https://arxiv.org/abs/2412.03069), 2024 |
| QLIP | 文本对齐的视觉 tokenization | [2502.05178](https://arxiv.org/abs/2502.05178), 2025 |
| UniTok | 结论：瓶颈是离散 token 的表示容量，不是损失冲突；多码本量化 MCQ（8×4096） + 注意力分解 | [2502.20321](https://arxiv.org/abs/2502.20321), 2025 |
| Tar / TA-Tok | 码本从 LLM 词嵌入初始化，65,536 个视觉 token；可变 token 数 729/169/81 | Vision as a Dialect, [2506.18898](https://arxiv.org/abs/2506.18898), 2025 |
| X-Omni SigLIP-VQ | SigLIP2-g 上接 VQ（16384×2048 维），FLUX.1-dev 当解码器 | [2507.22058](https://arxiv.org/abs/2507.22058), 2025-07 |
| Manzano | 共享 ViT + 连续 adapter（理解）+ FSQ 64K 离散 adapter（生成） | [2509.16197](https://arxiv.org/abs/2509.16197), 2025-09（Apple） |
| Ming-UniVision | 统一连续 tokenizer | [2510.06590](https://arxiv.org/abs/2510.06590), 2025-10 |
| TUNA | VAE encoder 级联表征 encoder 得到统一连续表征 | [2512.02014](https://arxiv.org/abs/2512.02014), 2025-12 |
| UniCom | 压通道比压空间有效；注意力式语义压缩器 | [2603.10702](https://arxiv.org/abs/2603.10702), 2026-03 |
| LongCat-Next dNaViT | 任意分辨率的离散 tokenize/de-tokenize，层级离散 token | [2603.27538](https://arxiv.org/abs/2603.27538), 2026-03 |
| HYDRA-X | 单个 ViT 统一图像与视频 tokenization；帧级因果时间注意力 | [2606.13289](https://arxiv.org/abs/2606.13289), 2026-06 |

### 1.4 自回归图像生成

| 路线 | 机制 | 代表工作 |
|---|---|---|
| raster 离散 AR | 先 VQ 再 GPT；CFG 作用在 logits 上 | DALL-E [2102.12092](https://arxiv.org/abs/2102.12092)；Parti [2206.10789](https://arxiv.org/abs/2206.10789)；LlamaGen [2406.06525](https://arxiv.org/abs/2406.06525)（github.com/FoundationVision/LlamaGen） |
| masked 并行（离散扩散） | 随机 mask、按置信度逐步揭开，约 20 步 | MaskGIT [2202.04200](https://arxiv.org/abs/2202.04200)；Muse [2301.00704](https://arxiv.org/abs/2301.00704)；Show-o [2408.12528](https://arxiv.org/abs/2408.12528) |
| next-scale | 每步生成一整张更大尺度的 token map，块因果掩码 | VAR [2404.02905](https://arxiv.org/abs/2404.02905)（github.com/FoundationVision/VAR）；Infinity bitwise [2412.04431](https://arxiv.org/abs/2412.04431)；ERNIE 5.0 [2602.04705](https://arxiv.org/abs/2602.04705) |
| 连续 token + diffusion loss | AR 主干出条件向量 z，每个 token 用小 MLP 做去噪 | MAR [2406.11838](https://arxiv.org/abs/2406.11838)；Fluid [2410.13863](https://arxiv.org/abs/2410.13863)；NextStep-1 [2508.10711](https://arxiv.org/abs/2508.10711) |
| 从零训的纯 AR | 不借预训练组件，加推理时 scaling 与 speculative Jacobi | Lumina-mGPT 2.0 [2507.17801](https://arxiv.org/abs/2507.17801) |
| RL 修复离散 AR | GRPO + 多奖励，CFG-free | X-Omni [2507.22058](https://arxiv.org/abs/2507.22058) |

### 1.5 扩散 / flow matching 最小必要知识

| 概念 | 出处 |
|---|---|
| DDPM ε-预测，L_simple | Denoising Diffusion Probabilistic Models, [2006.11239](https://arxiv.org/abs/2006.11239), 2020 |
| 确定性采样 DDIM | [2010.02502](https://arxiv.org/abs/2010.02502) |
| SDE / probability-flow ODE 统一视角 | Score-Based Generative Modeling through SDEs, [2011.13456](https://arxiv.org/abs/2011.13456) |
| EDM 设计空间（预条件、噪声分布） | [2206.00364](https://arxiv.org/abs/2206.00364) |
| Classifier-free guidance | [2207.12598](https://arxiv.org/abs/2207.12598) |
| Flow Matching / Rectified Flow | [2210.02747](https://arxiv.org/abs/2210.02747)；[2209.03003](https://arxiv.org/abs/2209.03003) |
| SD3：rectified flow + logit-normal t 采样 + 分辨率 shift + MMDiT | [2403.03206](https://arxiv.org/abs/2403.03206) |
| DiT：patchify + adaLN-Zero，Gflops 决定 FID | [2212.09748](https://arxiv.org/abs/2212.09748) |
| 少步：Consistency Models / MeanFlow / Drifting | [2303.01469](https://arxiv.org/abs/2303.01469)；[2505.13447](https://arxiv.org/abs/2505.13447)；[2602.04770](https://arxiv.org/abs/2602.04770)（2026-02，Kaiming He 组，1-NFE ImageNet FID 1.54 latent / 1.61 pixel） |
| 线性注意力 DiT | SANA [2410.10629](https://arxiv.org/abs/2410.10629) |
| 扩散 RL | Flow-GRPO [2505.05470](https://arxiv.org/abs/2505.05470)；DanceGRPO [2505.07818](https://arxiv.org/abs/2505.07818)；MixGRPO [2507.21802](https://arxiv.org/abs/2507.21802)；SRPO [2509.06942](https://arxiv.org/abs/2509.06942) |

### 1.6 DiT 骨干与文本条件

| 形态 | 代表 | 出处 |
|---|---|---|
| cross-attention 注入文本 | Wan（umT5，512 token） | [2503.20314](https://arxiv.org/abs/2503.20314) |
| MMDiT 双流（文本/图像各自权重，联合注意力） | SD3、Qwen-Image（60 层，MSRoPE） | [2403.03206](https://arxiv.org/abs/2403.03206)；[2508.02324](https://arxiv.org/abs/2508.02324)；HF `Qwen/Qwen-Image/transformer/config.json` |
| 双流 + 单流混合 | FLUX.1（19 double + 38 single）、FLUX.2（8 double + 48 single） | github.com/black-forest-labs/flux `src/flux/util.py`；github.com/black-forest-labs/flux2 `src/flux2/model.py` |
| 纯单流 | Z-Image S3-DiT（6.15B，30 层）、ERNIE-Image 8B | [2511.22699](https://arxiv.org/abs/2511.22699)；[2605.25347](https://arxiv.org/abs/2605.25347) |
| 文本编码器 LLM/VLM 化 | T5 → Qwen2.5-VL-7B（Qwen-Image）→ Mistral-3 24B（FLUX.2）→ Qwen3-4B（Z-Image）→ Qwen3-8B（FLUX.2 klein 9B）→ Qwen3-VL（Qwen-Image-2.0） | 各自报告 / BFL 博客 |

### 1.7 统一模型（理解 + 生成）

按「生成头在哪 + 视觉表征怎么取」分：

| 类别 | 机制 | 代表工作 |
|---|---|---|
| A. 全离散 NTP（early fusion） | 图像 VQ 成 token 进同一词表，NTP 统一 | Chameleon [2405.09818](https://arxiv.org/abs/2405.09818)；Emu3 [2409.18869](https://arxiv.org/abs/2409.18869)；Lumina-mGPT [2408.02657](https://arxiv.org/abs/2408.02657)；Liquid [2412.04332](https://arxiv.org/abs/2412.04332)；Emu3.5 [2510.26583](https://arxiv.org/abs/2510.26583)；LongCat-Next [2603.27538](https://arxiv.org/abs/2603.27538) |
| B. 解耦视觉编码 + AR 离散生成 | 理解用 SigLIP，生成用 VQ | Janus [2410.13848](https://arxiv.org/abs/2410.13848)；Janus-Pro [2501.17811](https://arxiv.org/abs/2501.17811) |
| C. LLM 内嵌扩散 / flow | 同一 Transformer 对文本做 NTP、对图像 latent 做去噪 | Transfusion [2408.11039](https://arxiv.org/abs/2408.11039)；JanusFlow [2411.07975](https://arxiv.org/abs/2411.07975)；Show-o2 [2506.15564](https://arxiv.org/abs/2506.15564)；BAGEL [2505.14683](https://arxiv.org/abs/2505.14683)；Mogao [2505.05472](https://arxiv.org/abs/2505.05472)；HunyuanImage 3.0 [2509.23951](https://arxiv.org/abs/2509.23951) |
| D. 离散扩散 LLM 统一 | 文本与图像都做 masked diffusion | MMaDA [2505.15809](https://arxiv.org/abs/2505.15809)；Lumina-DiMOO [2510.06308](https://arxiv.org/abs/2510.06308)；Lavida-O [2509.19244](https://arxiv.org/abs/2509.19244)；LLaDA2.0-Uni [2604.20796](https://arxiv.org/abs/2604.20796) |
| E. MLLM + 外接扩散解码器 | MLLM（常冻结）输出 query / 隐状态 / 语义 token，扩散模型画 | Emu [2307.05222](https://arxiv.org/abs/2307.05222)；DreamLLM [2309.11499](https://arxiv.org/abs/2309.11499)；SEED-X [2404.14396](https://arxiv.org/abs/2404.14396)；MetaQuery [2504.06256](https://arxiv.org/abs/2504.06256)；BLIP3-o [2505.09568](https://arxiv.org/abs/2505.09568)；UniWorld-V1 [2506.03147](https://arxiv.org/abs/2506.03147)；OmniGen2 [2506.18871](https://arxiv.org/abs/2506.18871)；Ovis-U1 [2506.23044](https://arxiv.org/abs/2506.23044)；Bifrost-1 [2508.05954](https://arxiv.org/abs/2508.05954)；BLIP3o-NEXT [2510.15857](https://arxiv.org/abs/2510.15857)；InternVL-U [2603.09877](https://arxiv.org/abs/2603.09877) |
| F. 语义离散 AR + 扩散解码 | AR 预测语义 token，扩散解码器出像素 | X-Omni；Manzano [2509.16197](https://arxiv.org/abs/2509.16197)；Tar；ERNIE 5.0（next-scale + 级联扩散 refiner） |
| G. encoder-free / VAE-free 原生统一 | 像素 patch 直接进 MoT，像素空间 flow matching | SenseNova-U1 [2605.12500](https://arxiv.org/abs/2605.12500)；SenseNova-U1.5 [2609.11929](https://arxiv.org/abs/2609.11929)；PixelUMM [2609.38597](https://arxiv.org/abs/2609.38597)（NVIDIA，图像+视频） |
| 「条件生成器」型（严格说不统一） | VLM 只当条件编码器，生成由独立 MMDiT 完成 | Qwen-Image [2508.02324](https://arxiv.org/abs/2508.02324)；Qwen-Image-2.0 [2605.10730](https://arxiv.org/abs/2605.10730)；FLUX.2；Z-Image |
| 后训练 / 分析 | 自重建对齐、协同性分析 | RecA [2509.07295](https://arxiv.org/abs/2509.07295)；UniSandbox [2511.20561](https://arxiv.org/abs/2511.20561)；Synergy 研究 [2609.01607](https://arxiv.org/abs/2609.01607)；综述 [2505.02567](https://arxiv.org/abs/2505.02567)；NMM 路线图 [2605.25343](https://arxiv.org/abs/2605.25343) |

### 1.8 图像编辑

| 路线 | 机制 | 代表 |
|---|---|---|
| 通道拼接 | 源图 latent 与噪声 latent 在通道维拼接 | InstructPix2Pix [2211.09800](https://arxiv.org/abs/2211.09800) |
| 序列拼接 + RoPE 偏移 | 参考图 token 接在目标 token 后，3D RoPE 给参考图一个「虚拟时间步」偏移；loss 只算目标 | FLUX.1 Kontext [2506.15742](https://arxiv.org/abs/2506.15742)；Z-Image-Edit（时间维偏移 1） |
| VLM 语义 + VAE 重建双通道 | 输入图同时过 Qwen2.5-VL（语义）与 VAE（细节） | Qwen-Image-Edit（见 [2508.02324](https://arxiv.org/abs/2508.02324)） |
| in-context / 免训练 | 利用大 DiT 的上下文能力 | ICEdit [2504.20690](https://arxiv.org/abs/2504.20690) |
| 实用框架 / 数据 / 评测 | GEdit-Bench、ImgEdit、KontextBench、OmniContext | Step1X-Edit [2504.17761](https://arxiv.org/abs/2504.17761)；ImgEdit [2505.20275](https://arxiv.org/abs/2505.20275) |
| 参考图 KV 复用 | 参考图 KV 在第 0 步算好，后续步复用，最多 2.5× | FLUX.2 [klein] 9B KV（HF model card `black-forest-labs/FLUX.2-klein-9b-kv`） |
| 分层编辑 | 分解为图层 | Qwen-Image-Layered [2512.15603](https://arxiv.org/abs/2512.15603) |

### 1.9 闭源系统已公开的信息

| 系统 | 公开内容 | 出处 |
|---|---|---|
| GPT-4o image generation（2025-03-25） | 原话：「Unlike DALL·E, which operates as a diffusion model, 4o image generation is an autoregressive model natively embedded within ChatGPT」。没有公开 tokenizer、解码器、步数 | Addendum to GPT-4o System Card: Native image generation（cdn.openai.com PDF） |
| GPT Image 2（2026-04-21 API） | 1K/2K/4K 输出、最多 16 张参考图、先推理后画——**只见于二手页面** | 未核实（Wikipedia「GPT Image」与多篇第三方博客） |
| Gemini 2.5 Flash Image（2025-08） | 计价 $30/1M output tokens，**每张图 1290 output tokens**（$0.039/张） | Google Developers Blog「Introducing Gemini 2.5 Flash Image」 |
| Gemini 3 Pro Image / Nano Banana Pro | thinking 默认开启且不可关；thinking 中最多生成两张中间图，最后一张即输出；参考图上限（6 物体 + 5 人物） | ai.google.dev/gemini-api/docs/image-generation；每张图 1120（1K）～2000（4K）token 的说法来自 Vertex 文档的搜索摘要，未逐字核对 |
| Gemini 3.1 Flash Image（Nano Banana 2） | 参考图上限 10+4+3（同上文档）；有 arXiv 评测论文 [2604.03061](https://arxiv.org/abs/2604.03061) 提及。发布日期未核实 | 同上 |
| Seedream 3.0 / 4.0 | 有技术报告 [2504.11346](https://arxiv.org/abs/2504.11346)、[2509.20427](https://arxiv.org/abs/2509.20427)；4.5 / 5.0 未查到报告 | — |

### 1.10 视频生成（判断见 §6 末尾）

| 子主题 | 代表 | 出处 |
|---|---|---|
| 3D 因果 VAE + 时空 patch DiT | Wan 2.1（4×8×8，16 ch，patch 1×2×2）；Wan 2.2 TI2V-5B（VAE stride 4×16×16） | [2503.20314](https://arxiv.org/abs/2503.20314)；github.com/Wan-Video/Wan2.1、Wan2.2 configs |
| 工业报告 | HunyuanVideo [2412.03603](https://arxiv.org/abs/2412.03603)、HunyuanVideo 1.5 [2511.18870](https://arxiv.org/abs/2511.18870)、Movie Gen [2410.13720](https://arxiv.org/abs/2410.13720)、Step-Video-T2V [2502.10248](https://arxiv.org/abs/2502.10248)、Seedance 1.0 [2506.09113](https://arxiv.org/abs/2506.09113)、LTX-Video [2501.00103](https://arxiv.org/abs/2501.00103)、Open-Sora 2.0 [2503.09642](https://arxiv.org/abs/2503.09642)、LongCat-Video [2510.22200](https://arxiv.org/abs/2510.22200) | — |
| 音视频联合 | Seedance 1.5 pro（双分支 DiT）[2512.13507](https://arxiv.org/abs/2512.13507)；Seedance 2.0（4 种输入模态，4–15 s）[2604.14148](https://arxiv.org/abs/2604.14148)；Kling-Omni [2512.16776](https://arxiv.org/abs/2512.16776) | — |
| 自回归 / 流式视频 | Diffusion Forcing [2407.01392](https://arxiv.org/abs/2407.01392)；CausVid [2412.07772](https://arxiv.org/abs/2412.07772)；MAGI-1 [2505.13211](https://arxiv.org/abs/2505.13211)；Self Forcing [2506.08009](https://arxiv.org/abs/2506.08009)；LongLive [2509.22622](https://arxiv.org/abs/2509.22622) | — |
| 世界模型 / 视频即推理 | Cosmos [2501.03575](https://arxiv.org/abs/2501.03575)；Veo 3 零样本推理 [2509.20328](https://arxiv.org/abs/2509.20328)；Emu3.5 world exploration | — |
| 闭源 | Sora（2024-02 技术博文「spacetime patches」）、Sora 2、Veo 3、Kling：无架构论文 | 未核实细节 |

---

## 2. 值得在文章里推导的东西

### D1. VQ 的目标函数与 straight-through（出处：VQ-VAE 1711.00937 式 (3)；VQGAN 2012.09841）

推导骨架：
1. 问题：argmin 量化不可导。编码器输出 z_e，码本 {e_k}，k* = argmin_k ‖z_e − e_k‖。
2. Straight-through：前向用 z_q = e_{k*}，反向把 ∂L/∂z_q 原样给 z_e，实现上写成 `z_q = z_e + sg(e_{k*} − z_e)`。
3. 编码器拿到了重建梯度，但码本没有。于是加 codebook loss ‖sg[z_e] − e_{k*}‖²（把码字拉向编码器输出）。
4. 编码器输出可能无限漂移，于是加 commitment loss β‖z_e − sg[e_{k*}]‖²，论文 β=0.25（LlamaGen 也用 0.25，2406.06525）。
5. 合起来 L = L_rec + ‖sg[z_e] − e‖² + β‖z_e − sg[e]‖²；VQGAN 再加 LPIPS 和 GAN 项（LlamaGen：adv 权重 0.5，2 万步后开启）。
6. 码本坍缩的原因：只有被选中的码字有梯度（第 3 步），没被选中的码字与编码器分布越离越远，越来越选不上（IBQ 2412.02692 的分析）。
7. 三种修法的公式：
   - LFQ：q(z_i)=sign(z_i)，Index(z)=Σ_i 2^{i−1}·1{z_i>0}；熵惩罚 L_ent = E[H(q(z))] − H[E(q(z))]（2310.05737）。
   - FSQ：ẑ = round(⌊L/2⌋·tanh z)，隐式码本 ∏L_i；推荐档位 2^16 → [8,8,8,5,5,5]（2309.15505）。
   - IBQ：logits = z·E^T，Ind = Ind_hard − sg[Ind_soft] + Ind_soft，让全部码字都有梯度。
8. 收尾：每个 token 的信息量 = log2 K bit。16384 码本 = 14 bit；2^18 = 18 bit；UniTok 8×4096 子码本理论组合 4096^8 = 2^96（计算）。

### D2. 一张图 / 一段视频的 token 数公式（出处：DiT 2212.09748；VAR 代码；Wan 2503.20314）

- latent 扩散：N = (H / (f·p)) · (W / (f·p))，f 是 VAE 下采样，p 是 DiT patch。DiT 原文：T = (I/p)²，「p 减半 token 变 4 倍、Gflops 至少变 4 倍」。
- next-scale：N = Σ_k h_k·w_k。VAR 256² 的 patch_nums = (1,2,3,4,5,6,8,10,13,16)，N = 1+4+9+16+25+36+64+100+169+256 = **680**（计算；数组见 VAR `utils/arg_util.py`），比 raster 的 256 多 2.66 倍，但步数从 256 降到 10。
- 视频：Wan 论文给出 L = (1 + T/4) × H/16 × W/16（T 指首帧之后的帧数）。81 帧 1280×720 → 21 × 45 × 80 = **75,600**（计算）。
- 例子（全部可由 config 复算）：Qwen-Image 1328² → VAE f8 → 166²，patch 2 → 83² = **6889**（HF config `patch_size: 2`，`in_channels: 64 = 16×2×2`）；HunyuanImage 3.0 VAE f16 c32 无额外 patch，1024² → 4096（计算）；SenseNova-U1 32×32 像素 patch，2048² → 4096（论文直接给出）。

### D3. 扩散最小推导（出处：DDPM 2006.11239；SD3 2403.03206；CFG 2207.12598）

1. 前向：q(x_t|x_0) = N(√ᾱ_t x_0, (1−ᾱ_t)I)，即 x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε。
2. DDPM 的 L_simple = E‖ε − ε_θ(x_t, t)‖²；MAR 的 per-token diffusion loss 是同一个式子加条件 z（2406.11838）。
3. 三种预测目标互换：已知 x_t 与任一个，就能解出另两个（x̂_0 = (x_t − √(1−ᾱ_t) ε̂)/√ᾱ_t）。
4. Rectified flow：x_t = (1−t)x_0 + tε，速度 v = dx_t/dt = ε − x_0；L_CFM = E‖v_θ(x_t,t) − (ε − x_0)‖²。Qwen-Image 报告写作 v_t = x_0 − x_1（x_1 为噪声），符号约定相反，文章里要统一一次。
5. 采样：Euler 一步 x_{t−Δ} = x_t − Δ·v_θ；x̂_0 = x_t − t·v_θ（JiT 与 SenseNova-U1 反过来：网络直接出 x̂_0，再换算成 v 算损失）。
6. 训练时 t 的分布：logit-normal π(t;m,s) = 1/(s√(2π)) · 1/(t(1−t)) · exp(−(logit t − m)²/(2s²))，SD3 选 m=0, s=1。
7. 分辨率 shift：t_m = √(m/n)·t_n / (1 + (√(m/n) − 1)·t_n)，SD3 在 1024² 用 α=3.0。Qwen-Image 的 scheduler 用 `use_dynamic_shifting: true`，shift 随序列长度在 base_seq_len 256 → max 8192 之间插值（HF scheduler_config.json）。
8. CFG：ε̃ = ε_u + s(ε_c − ε_u)；LlamaGen 把同一公式用在 logits 上（ℓ_g = ℓ_u + s(ℓ_c − ℓ_u)）。代价：每步 batch 翻倍。

### D4. 统一模型的损失与掩码（出处：Transfusion 2408.11039；Show-o 2408.12528；BAGEL 2505.14683；HunyuanImage 3.0 2509.23951；Emu3.5 2510.26583）

- Transfusion：L = L_LM + λ·L_DDPM，λ=5；文本因果、同一张图内的 patch 双向；BOI/EOI 包住图像。
- Show-o：L = L_MTP + α·L_NTP（MTP 即 mask token prediction，离散扩散）。
- Show-o2：L = α·L_NTP + L_FM，阶段 1 α=0.2，阶段 2 α=1.0。
- Emu3：纯 NTP，视觉 token 的 loss 权重 0.5。
- BAGEL 一张图出三类 token：noisy VAE token（只算 rectified-flow MSE）、clean VAE token（给后续当条件）、ViT token（双向）。用这个例子推「训练时一张图在序列里出现几份、KV cache 存哪份」。
- HunyuanImage 3.0 的 Generalized Causal Attention：文本 token 只看前面；图像 token 看前面所有 token，加上同一图像段内的全部 token。
- Emu3.5 DiDA：每张图复制一份带噪副本；噪声 token 因果地看前面的干净 token，在同一图内双向；干净 token 保持原因果。把 raster 逐 token 解码换成并行预测，每张图快约 20×（1024² 从约 120 s 降到约 10 s，见 alphaxiv 概述；论文正文写「about 20×」）。

### D5. raster AR vs next-scale 的复杂度（出处：VAR 2404.02905 附录 B）

1. VAR 引理 B.1：raster AR 第 i 步重算全部 i 个 token 的注意力，代价 O(i²)，总和 Σ_{i=1}^{n²} i² = n²(n²+1)(2n²+1)/6 = O(n⁶)。
2. **这里假设了没有 KV cache**。有 KV cache 时第 i 步只算新 token 对 i 个旧 token，代价 O(i)，总和 O(n⁴)（这是我的解读，文章要明说）。
3. VAR 的总计算量也是 O(n⁴)，所以二者 FLOPs 同阶。VAR 真正省的是**串行步数**：O(n²) → O(log n)（256² 下 256 步 → 10 步）。
4. 落到系统上：decode 阶段是访存瓶颈，步数决定延迟。LlamaGen 用 vLLM 拿到 3.26×–4.14× 加速（2406.06525），说明 raster AR 的瓶颈与 LLM decode 相同。

### D6. Flow-GRPO：从确定性 ODE 造随机策略（出处：2505.05470）

1. 问题：GRPO 需要 π_θ(a|s) 的 log-prob 与随机采样；flow 模型的 ODE 采样是确定的。
2. 构造与 ODE 边缘分布相同的 SDE：dx_t = [v_t(x_t) + (σ_t²/(2t))(x_t + (1−t)v_t(x_t))]dt + σ_t dw，σ_t = a√(t/(1−t))。
3. Euler–Maruyama 离散后每一步是各向同性高斯，log-prob 有闭式；KL 也有闭式：D_KL = (Δt/2)·(σ_t(1−t)/(2t) + 1/σ_t)²·‖v_θ − v_ref‖²。
4. 训练用 T=10 步采样、推理用 40 步（Denoising Reduction，4× 以上加速）。
5. 结果：SD3.5-M 的 GenEval 63% → 95%；不加 KL 会出现画质下降与多样性坍缩。

### D7. 视频 DiT 的计算与显存账（出处：Wan 2503.20314 §4.3）

- 每层 FLOPs ∝ L(α·b·s·h² + β·b·s²·h)；非因果注意力 β=4（前向）/ 8（反向）。
- s 达到 1M 时注意力占端到端训练时间至多 95%。
- 激活显存系数 γ：LLM 约 34（引 Korthikanti），DiT 可超过 60；14B DiT、1M token、micro-batch 1 时激活超过 8 TB。
- 2D Context Parallel：外层 Ring Attention、内层 Ulysses；256K 序列、2 机 16 卡，通信占比从 Ulysses 的 10% 以上降到 1% 以下。
- 这一节可以直接链到站内「大模型笔记」的并行总览与显存账本，只补「双向注意力 + 无 KV cache + 多步」带来的不同。

### D8. 每张图的推理成本对比（需要自己整理，属于我的解读）

- raster AR：N 次串行 decode，每次一个 token，访存瓶颈；CFG 让 batch 翻倍。
- 扩散/flow：S 步 × 一次全序列前向（N 个 token 双向注意力），算力瓶颈；CFG 翻倍；蒸馏把 S 从 40 压到 4（Qwen-Image-2.0 DMD，2605.10730）或 8 NFE（Z-Image-Turbo，2511.22699；ERNIE-Image-Turbo，2605.25347）。
- 内嵌扩散的统一模型：prompt 走 prefill，图像走 S 步「只对图像段重算」，文本前缀的 KV 可以复用（BAGEL clean token 的设计、FLUX.2 klein KV 复用参考图 KV、最多 2.5×）。
- 闭源侧的定价锚点：Gemini 2.5 Flash Image 每张图按 1290 output tokens 计费。

### D9. 重建-生成的权衡（出处：VA-VAE 2501.01423；REPA 2410.06940；RAE 2510.11690）

- VA-VAE 表 2：f16d32 无 VF loss rFID 0.26 / gFID 22.62；加 DINOv2 VF loss rFID 0.28 / gFID 15.82。重建几乎不变，生成大幅变好。
- REPA：L = L_velocity + λ·L_REPA，L_REPA = −E[(1/N)Σ_n sim(y*[n], h_φ(h_t[n]))]，第 8 层、λ=0.5。
- 推导点：说明「latent 的总比特数（f, c）」与「latent 的结构」是两件事。Qwen-Image-2.0 的 f16c64 与 f8c16 每像素通道数相同（64/256 = 16/64 = 0.25 个浮点数/像素，计算），但 token 少 4 倍。

---

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| β = 0.25 | VQ commitment 权重 | VQ-VAE 1711.00937；LlamaGen 2406.06525 |
| 16384 码本、8 维、l2 归一化、利用率 97% | LlamaGen f16 tokenizer | 2406.06525 |
| rFID 0.94 | LlamaGen tokenizer，摘要所写；测试分辨率条件待核（正文表里另有 2.19 的条目，见 §9） | 2406.06525 |
| FID 2.18 | LlamaGen-3B（3.1B），ImageNet 256，CFG 1.65 | 2406.06525 |
| 256 / 576 / 1024 token | LlamaGen 256² / 384² / 512² | 2406.06525 |
| 2^18 = 262,144 | MAGVIT-v2 LFQ 词表 | 2310.05737 |
| FID 1.91 vs 2.65 | MAGVIT-v2 masked LM vs 扩散，ImageNet 512 | 2310.05737 |
| [8,8,8,5,5,5] = 64,000 | FSQ 对应 2^16 档 | 2309.15505 |
| 2^18 码本、256 维、利用率 84%、rFID 1.00 | IBQ | 2412.02692 |
| 32 token、rFID 2.21、gFID 2.77 | TiTok-L-32，256² | 2406.07550 |
| f64 rFID 0.22；UViT-H 推理 19.1× / 训练 17.9× | DC-AE，ImageNet 512，H100 | 2410.10733 |
| rFID 0.38、零样本 78.6% | UniTok 256² | 2502.20321 |
| 680 token、10 个尺度、V=4096 | VAR 256² | VAR 代码 `models/__init__.py` |
| FID 1.73、IS 350.2、2.0B | VAR-d30-re | 2404.02905 |
| N(d) = 73728·d³ | VAR 参数随深度 d | 2404.02905 |
| MLP 3 块 × 1024 宽；训练 1000 步、推理 100 步 | MAR diffusion head | 2406.11838 |
| FID 1.55（CFG）/ 2.35（无 CFG）、943M | MAR-H | 2406.11838 |
| 1024² 0.8 s，GenEval 0.73 | Infinity 2B | 2412.04431 |
| 14B + 157M（12 层 × 1536） | NextStep-1 AR 主干 + flow head | 2508.10711 |
| 512² → 1024 token、码本 8192、词表 65,536 | Chameleon | 2405.09818 |
| 约 9.2T token、2.1 epoch；z-loss 10⁻⁵·log²Z | Chameleon | 2405.09818 |
| 码本 32768、4×8×8 压缩、512² → 4096 token；8B、32 层、词表 184,622 | Emu3 | 2409.18869 |
| 34.1B（31.2B + 2.9B embedding）、64 层、hidden 5120、GQA 64/8 | Emu3.5 | 2510.26583 |
| 码本 131,072、f16、tokenizer 455M；词表 282,926 | Emu3.5 | 2510.26583 |
| 约 13T token（10T + 3T），约 6300 万视频 | Emu3.5 预训练 | 2510.26583 |
| DiDA 每张图约 20× | Emu3.5 | 2510.26583 |
| λ = 5；7B、2T token（1T 文本 + 692M 图约 5 epoch） | Transfusion | 2408.11039 |
| 34× 更少算力追平 Chameleon 的 T2I FID | Transfusion | 2408.11039 |
| 7B 激活 / 14B 总参；SigLIP2-so400m/14 最大 980²；FLUX VAE f8c16 + 2×2 patch | BAGEL | 2505.14683 |
| 预训练 2.5T + 续训 2.6T + SFT 72.7B token | BAGEL | 2505.14683 |
| 理解约 0.18T、生成约 0.68T token 饱和；智能编辑要 3.61T | BAGEL「涌现」 | 2505.14683 |
| GenEval 0.80、DPG 84.19、MMBench 79.2 | Janus-Pro-7B | 2501.17811 |
| 384² → 576 token（f16、16384 码本）；SigLIP-L 384 | Janus / Janus-Pro | 2410.13848 |
| N=256 query；24 层 connector；25M 图文对 | MetaQuery | 2504.06256 |
| 每张图 64 个 CLIP 特征向量；GenEval 0.84 | BLIP3-o 8B | 2505.09568 |
| 60 层、24 头 × 128、patch 2、joint_attention_dim 3584、RoPE axes [16,56,56] | Qwen-Image MMDiT（20B） | HF Qwen/Qwen-Image config |
| GenEval 0.87 / 0.91（RL 后）；GEdit 7.56 EN | Qwen-Image | 2508.02324 |
| f16c64 VAE；DMD 40 步 → 4 步；2048² | Qwen-Image-2.0 | 2605.10730 |
| 80B 总参 / 13B 激活；64 专家 top-8 + 1 共享；VAE f16 c32 | HunyuanImage 3.0 | 2509.23951 |
| 蒸馏到 4–8 NFE；剪枝 80B → 20B | HunyuanImage 3.0 | 2509.23951 |
| hidden 3072 / 24 头 / 19 double + 38 single / axes [16,56,56] | FLUX.1-dev | flux `src/flux/util.py` |
| hidden 6144 / 48 头 / 8 double + 48 single / in_channels 128 / context 15360 / axes [32,32,32,32] | FLUX.2 [dev]（32B） | flux2 `src/flux2/model.py`；README |
| 参考图 KV 复用最多 2.5× | FLUX.2 [klein] 9B KV | HF model card |
| 6.15B、30 层、hidden 3840；314K H800 GPU 小时；8 NFE | Z-Image | 2511.22699 |
| 1-NFE FID 1.54（latent）/ 1.61（pixel） | Drifting，ImageNet 256 | 2602.04770 |
| FID 1.51（无 guidance）/ 1.13（有 guidance） | RAE，ImageNet 256 | 2510.11690 |
| VAE 微调 64 epoch 后过拟合，RAE 256 epoch 仍稳定 | Scale-RAE 文生图 | 2601.16208 |
| 63% → 95% | Flow-GRPO 后 SD3.5-M 的 GenEval | 2505.05470 |
| GenEval 0.73 → 0.90，27 GPU 小时 | RecA 后训练 | 2509.07295 |
| 32×32 像素 patch；文本 RoPE θ=5,000,000、空间 θ=10,000；8B-MoT / A3B-MoT | SenseNova-U1 | 2605.12500 |
| 2.4T 参数；next-group-of-tokens；图像 next-scale + 级联扩散 refiner | ERNIE 5.0 | 2602.04705 |
| 4×8×8、16 通道；patch (1,2,2)；14B：40 层、dim 5120 | Wan 2.1 | 2503.20314；Wan2.1 config |
| 75,600 token | Wan 2.1，81 帧 1280×720（计算） | 由论文 L 公式 |
| 注意力占比可达 95%（1M token）；DiT 激活系数 γ>60 | Wan 训练 | 2503.20314 §4.3 |
| 1290 output tokens / 张，$0.039 | Gemini 2.5 Flash Image | Google Developers Blog |

---

## 4. 代表模型做法对照表

| 模型（日期） | 理解侧视觉输入 | 生成侧表征 | 生成目标 / 头 | 参数共享 | 注意力 / 位置 | 出处 |
|---|---|---|---|---|---|---|
| Chameleon（2024-05） | 与生成同一 VQ（8192） | 离散，512²→1024 | NTP | 全共享 dense 7B/34B；QK-Norm + z-loss 防发散 | 因果 | 2405.09818 |
| Emu3（2024-09） | 同一 VQ（32768，f8） | 离散，512²→4096 | NTP，视觉 loss ×0.5；DPO | dense 8B | 因果，RoPE base 1e6 | 2409.18869 |
| Janus-Pro（2025-01） | SigLIP-L 384 | VQ 16384，384²→576 | NTP + 独立生成 head | 共享 DeepSeek-LLM 1B/7B | 因果 | 2501.17811 |
| Show-o（2024-08） | MAGVIT-v2 离散（变体用 CLIP） | 离散 8192，256²→256 | mask token prediction | 共享 Phi-1.5 | omni-attention（文本因果 + 图像全） | 2408.12528 |
| Transfusion（2024-08） | 同一 VAE latent | 连续 32×32×8 + patch | L_LM + 5·L_DDPM | 共享 7B | 文本因果 + 图内双向 | 2408.11039 |
| Show-o2（2025-06） | Wan2.1 VAE latent + SigLIP 双路融合 | 连续 3D causal VAE | NTP + flow head（adaLN-Zero） | 共享 Qwen2.5 1.5B/7B | omni-attention | 2506.15564 |
| BAGEL（2025-05） | SigLIP2-so400m/14（NaViT） | FLUX VAE f8c16 + 2×2 | rectified flow | MoT：复制全部参数成理解/生成两个专家，按 token 类型硬路由 | 广义因果；noisy/clean VAE + ViT 三类 token | 2505.14683 |
| MetaQuery（2025-04） | 冻结 MLLM | Sana-1.6B latent | 256 个 query → 24 层 connector → 扩散 | MLLM 冻结 | — | 2504.06256 |
| BLIP3-o（2025-05） | 冻结 Qwen2.5-VL | 64 个 CLIP 特征 | flow matching DiT（Lumina-Next） | 冻结 + 1.4B DiT | — | 2505.09568 |
| Qwen-Image（2025-08） | Qwen2.5-VL-7B 末层隐状态 | Wan-2.1 VAE f8c16，patch 2 | flow matching MMDiT 20B | 不统一（VLM 当条件编码器） | MMDiT 联合注意力；MSRoPE | 2508.02324；HF config |
| HunyuanImage 3.0（2025-09） | ViT 特征 + VAE 特征拼接 | VAE f16 c32 | Transfusion 式扩散 | 共享 MoE：80B / 13B 激活 | 广义因果注意力；广义 2D RoPE；分辨率 token | 2509.23951 |
| Emu3.5（2025-10） | IBQ 离散（131072，f16） | 同左 | NTP；DiDA 并行；GRPO | dense 34.1B | 因果；DiDA 时图内双向 | 2510.26583 |
| X-Omni（2025-07） | SigLIP-VQ 语义离散 | 语义离散 + FLUX.1-dev 解码 | NTP + GRPO | Qwen2.5-7B + 图像专用块 | 因果 | 2507.22058 |
| Manzano（2025-09） | 共享 ViT + 连续 adapter | 共享 ViT + FSQ 64K adapter；DiT-Air 解码 | NTP | 300M–30B | 因果 | 2509.16197 |
| ERNIE 5.0（2026-02） | 未核实 | bitwise 多尺度离散；级联扩散 refiner | next-scale（NFSP） | 超稀疏 MoE 2.4T，模态无关路由 | 尺度内双向、尺度间因果 | 2602.04705 |
| SenseNova-U1（2026-05） | 像素 patch（conv stride 16+2 → 32×32） | 像素 | 像素空间 flow matching，x-prediction | MoT（8B / A3B） | Native RoPE（T 轴给文本，H/W 给图像） | 2605.12500 |

---

## 5. 常见误解与澄清

1. **「GPT-4o 是逐 token 自回归直接画出像素」**：OpenAI 只说了它是「natively embedded 的 autoregressive model」，没有公开 tokenizer、是否有扩散解码器、步数。文章里只能引原话，不能补架构（system card addendum）。
2. **「统一模型就是一个共享的视觉 tokenizer」**：强模型大多把理解和生成的视觉表征分开：Janus 用 SigLIP + VQ，BAGEL 用 SigLIP2 + FLUX VAE，HunyuanImage 3.0 用 ViT + VAE 拼接。共享 tokenizer 是 UniTok / TokenFlow / Manzano / TUNA 这条线想解决的问题，不是统一模型的定义。
3. **「自回归必须是离散 token」**：MAR 证明只要有能度量分布差异的损失和对应采样器就行，per-token diffusion loss 足够（2406.11838）。NextStep-1 把它放大到 14B。
4. **「VAE 重建越好，生成就越好」**：VA-VAE 表 2 显示 rFID 几乎不变时 gFID 可以差很多；高维 latent 重建更好但更难扩散（2501.01423）。RAE / Scale-RAE 进一步说明 latent 的语义结构比重建分数更重要。
5. **「码本越大越好」**：普通 VQ 码本变大后利用率掉、生成变差（FSQ 论文：VQ 在 2^11 时利用率已低于 50%）；LFQ / FSQ / IBQ 才让大词表同时改善重建和生成。
6. **「VAR 比 raster AR 少两个数量级计算」**：VAR 的 O(n⁶) 假设了 raster AR 不用 KV cache。用 KV cache 时两者 FLOPs 同为 O(n⁴)；VAR 省的是串行步数（O(n²) → O(log n)）。
7. **「flow matching 和扩散是两类模型」**：rectified flow 只是一种插值路径加速度参数化；SD3 把它和 ε/v 预测放在同一个框架里比较（2403.03206）。x / ε / v 三种预测可以互换，差别在损失加权与数值性质（JiT 的论点）。
8. **「CFG 是扩散独有的技巧」**：LlamaGen、Janus、Emu3 都在 logits 上做 CFG（2406.06525、2410.13848、2409.18869）。X-Omni 用 RL 后可以不用 CFG。
9. **「图像 token 数 = (分辨率 / patch)²」**：要乘上 VAE 下采样与 DiT patch 两层；next-scale 要对所有尺度求和；视频首帧单独算。同样 1024²：BAGEL 4096、HunyuanImage 3.0 4096、Qwen-Image 在 1024² 是 4096、在 1328² 是 6889（均为计算）。
10. **「MoT 就是 MoE」**：BAGEL 的 MoT 把 LLM 全部参数复制成两份，按 token 模态硬路由，没有可学习的 router；HunyuanImage 3.0 才是 MoE（64 专家 top-8，模态无关路由，深层自发出现图像专用专家）。
11. **「理解与生成一定互相促进」**：证据是混合的。BAGEL 报告了随数据量出现的能力；UniSandbox（2511.20561）发现推理生成与知识迁移存在明显 gap；2609.01607 发现两个目标被迫走同一条计算路径时一方会压制另一方，解耦视觉计算后才转为协同。
12. **「Qwen-Image / FLUX.2 是统一模型」**：它们把 VLM 当条件编码器，生成由独立 MMDiT 完成，VLM 不产生图像 token。放在「条件生成器」一类讨论更准确。
13. **「QK-Norm 是可有可无的稳定性小技巧」**：Chameleon 指出多模态共享权重下各模态互相抬高 norm，超出 bf16 范围后发散，QK-Norm 是必要条件（2405.09818）；BAGEL、Wan、Z-Image 都默认开。

---

## 6. 候选文章

> 专栏定位：知识类，讲通用机制。模型细节只作为例子出现；K3 的 MoonViT-V2、DeepSeek-ViT 属于理解侧编码器，只引用不重写。

### P1. 生成用的视觉 tokenizer 要能解码回像素：VQ、LFQ、FSQ、IBQ 的目标函数与码本坍缩
- 要点：理解侧 patch 与生成侧 token 的区别；VQ-VAE 三项损失与 straight-through；码本坍缩的成因；LFQ / FSQ / IBQ / BSQ 三种修法；每 token 比特数与压缩率；1D tokenizer（TiTok）打破 2D 网格；多尺度残差 tokenizer。
- 推导：D1 全部；压缩率账（256²×3×8 bit = 1,572,864 bit vs 256 token × 14 bit = 3,584 bit，约 439×，计算）。
- 前置：无（读者懂 embedding 与 argmax）。
- 通用 / 模型特有：通用。
- 资料：充足（论文齐全，LlamaGen / Open-MAGVIT2 / VAR 有代码）。
- 优先级：1。

### P2. 重建分数不决定生成质量：latent 空间的维度、结构与语义对齐
- 要点：SD-VAE f8c4 → 16 通道 → DC-AE 高压缩；VA-VAE 的矛盾；REPA / REPA-E；RAE 与 Scale-RAE；SVG；回到像素的 JiT；工业侧 f16c64（Qwen-Image-2.0）、f16c32（HunyuanImage 3.0）、FLUX.2 32 通道。
- 推导：D9；「每像素浮点数」与 token 数两本账；REPA 损失。
- 前置：P1、P3。
- 通用。资料：充足（2024–2026 论文齐全；Qwen-Image-VAE-2.0 细节需读全文）。
- 优先级：1。

### P3. 给 LLM 开发者的扩散最小集：从 DDPM 的噪声预测到 rectified flow 的速度场
- 要点：前向加噪；ε / x / v 三种预测与互换；rectified flow；logit-normal 采样与分辨率 shift；CFG；ODE 采样与步数；少步方法一览（consistency、DMD、MeanFlow、Drifting）。
- 推导：D3 全部；Euler 一步；shift 公式由「信噪比随 token 数变化」推出。
- 前置：概率基础。
- 通用。资料：充足。
- 优先级：1。

### P4. DiT 与 MMDiT：一张图在扩散 Transformer 里是多少个 token、每步多少 FLOPs
- 要点：patchify 与 token 公式；adaLN-Zero；cross-attn / MMDiT 双流 / 单流三种文本注入；文本编码器从 T5 换成 VLM；RoPE 的轴拆分（[16,56,56]、[32,32,32,32]、MSRoPE）；以 Qwen-Image、FLUX.1/2、Z-Image 的 config 走一遍。
- 推导：D2；每步 FLOPs = 2·参数量·N + 注意力项；CFG 翻倍；1328² 的 6889 token。
- 前置：P3；站内 attention / RoPE 调研（drafts/llm-arch/refs/positional-encoding.md）。
- 通用（配 config 动手）。资料：充足（Qwen-Image HF config 公开；FLUX 代码公开；FLUX HF config 需登录）。
- 优先级：1。

### P5. 自回归画图有三条路：raster 逐 token、next-scale 与连续 token 的 diffusion loss
- 要点：LlamaGen（CFG on logits、vLLM 加速）；MaskGIT / Show-o 的并行揭开；VAR 的尺度金字塔与块因果掩码；Infinity bitwise；MAR 的 per-token 去噪头；NextStep-1；X-Omni 用 RL 修复离散 AR。
- 推导：D5（含 KV cache 澄清）；680 token；MAR 损失。
- 前置：P1、P3。
- 通用。资料：充足。
- 优先级：1。

### P6. 统一模型的设计空间：同时看图和画图要做的四个选择（谱系/总览）
- 要点：四个轴——视觉表征（共享 / 解耦）、生成头（离散 NTP / LLM 内嵌扩散 / 外接扩散 / 离散扩散）、参数共享（dense / MoT / MoE）、注意力掩码；用 §4 的 16 个模型落点；时间线 2023–2026。
- 推导：不推公式，给每类的「训练时一张图的序列形态」图解。
- 前置：P1、P3。
- 通用（谱系类，需按 skill post-style `references/overview.md` 写）。资料：充足。
- 优先级：1。

### P7. 把扩散塞进 LLM：Transfusion 的混合损失、注意力掩码与 BAGEL 的 MoT
- 要点：L_LM + λ·L_DDPM；文本因果 + 图内双向；BOI/EOI；BAGEL 三类视觉 token 与 MoT 硬路由；HunyuanImage 3.0 的广义因果注意力 + MoE；Show-o2 的 flow head；训练与推理时 KV cache 存什么；BAGEL 的能力出现顺序。
- 推导：D4；「一张图在训练序列里出现几份」；Transfusion 对 Chameleon 34× 算力的比较条件。
- 前置：P3、P6。
- 通用（BAGEL 作主例）。资料：充足。
- 优先级：1。

### P8. 全离散的 early-fusion：从 Chameleon 的训练发散到 Emu3.5 的并行解码
- 要点：同一词表的 NTP；Chameleon 的 norm 增长与 QK-Norm / z-loss；Emu3 视觉 loss 加权；Liquid 的规模律观察；Emu3.5 的 13T 视频交错数据与 DiDA；ERNIE 5.0 next-scale + refiner；LongCat-Next dNaViT；离散路线 2025–2026 为什么又回来了（语义 tokenizer + RL）。
- 推导：DiDA 掩码；z-loss 形式；离散 token 的信息上限。
- 前置：P1、P5、P6。
- lineage。资料：充足（ERNIE 5.0 tokenizer 细节需读全文）。
- 优先级：2。

### P9. 冻结 MLLM 外接扩散：query、语义特征与 VLM 隐状态三种接口
- 要点：MetaQuery 的 learnable query；BLIP3-o 生成 CLIP 特征；Qwen-Image 用 VLM 末层隐状态做条件；Bifrost-1 patch 级 CLIP latent；OmniGen2 解耦解码；InternVL-U 的 MMDiT 头；UniCom 发现 transfusion 架构收敛优于 query 式。
- 推导：接口维度与 token 数对照；冻结带来的「理解不退化」论证。
- 前置：P4、P6。
- 通用。资料：充足。
- 优先级：2。

### P10. 语义 token 与像素 token 的矛盾：统一 tokenizer 的五种做法
- 要点：Janus 的解耦动机；VILA-U 对比损失；UniTok「容量不是损失冲突」+ MCQ；TokenFlow 双码本共享 index；TA-Tok 词嵌入初始化；Manzano 混合 adapter；TUNA / UniCom 连续统一表征；RecA 的自重建对齐。
- 推导：TokenFlow index 选择式；MCQ 的词表组合数；RecA 目标。
- 前置：P1、P2、P6。
- 通用。资料：充足。
- 优先级：2。

### P11. 图像编辑的关键是参考图走哪条路进模型
- 要点：通道拼接（InstructPix2Pix）、序列拼接 + RoPE 偏移（Kontext、Z-Image-Edit）、VLM 语义 + VAE 双通道（Qwen-Image-Edit）、统一模型直接条件化（BAGEL / Emu3.5）；多参考图与 KV 复用（FLUX.2 klein KV）；评测 GEdit / ImgEdit / KontextBench；数据引擎。
- 推导：序列拼接后的 token 与注意力代价（参考图数 × N）；KV 复用省掉的比例。
- 前置：P4。
- 通用。资料：中等（Qwen-Image-Edit 细节在主报告；闭源编辑无细节）。
- 优先级：2。

### P12. GRPO 用到图像生成：Flow-GRPO 怎样从确定性 ODE 里造出随机策略
- 要点：为什么 ODE 采样不能直接当策略；ODE→SDE 保边缘分布；每步高斯 log-prob；KL 闭式；训练少步推理多步；DanceGRPO / MixGRPO / SRPO；离散 AR 侧的 GRPO（X-Omni、Emu3.5）；DPO 在扩散上的形式（Qwen-Image）；reward hacking。
- 推导：D6 全部。
- 前置：P3；站内 RL 相关（K3 第 10 篇有 RL 内容可引）。
- 通用。资料：充足。
- 优先级：2。

### P13. 一张图的推理账：token 数、步数、CFG 与 KV 复用
- 要点：raster AR / next-scale / 扩散 / 内嵌扩散 / DiDA 五种推理形态的串行步数与每步工作量；蒸馏把 40 步压到 4–8 步；CFG 翻倍；统一模型 serving 时文本前缀 KV 复用；闭源定价锚点（1290 token/张）。
- 推导：D8；与站内 roofline / serving cache 的公式对接。
- 前置：P4、P5、站内 `llm-serving-cache`、roofline 调研。
- 通用（hands-on 风格）。资料：中等（多数是计算，需要自测或引第三方 benchmark）。
- 优先级：2。

### P14. 读 config 动手：Qwen-Image 从 1328² 到 6889 个 token
- 要点：HF diffusers 三个 config（transformer / vae / scheduler）逐字段解读；in_channels 64 的来历；RoPE axes；dynamic shifting；跑一次前向数 token、量显存。
- 推导：D2、D3 第 7 步的实例化。
- 前置：P3、P4。
- hands-on。资料：充足（权重与 config 公开，Apache-2.0）。
- 优先级：3。

### P15. 视频生成的 token 账：3D 因果 VAE、时空 patch 与百万级序列
- 要点：因果 3D 卷积为什么让首帧单独编码；Wan VAE 的 chunk + feature cache；L 公式；75,600 token；Wan 2.2 的 4×16×16；FLOPs 与激活账；2D Context Parallel；cross-attn 注入文本。
- 推导：D2 视频部分、D7。
- 前置：P3、P4；站内 `llm-parallel-overview`（CP 部分）、`llm-memory-ledger`。
- 通用。资料：充足（Wan 论文 + 代码）。
- 优先级：2。

### P16. 自回归视频与世界模型：Diffusion Forcing、Self-Forcing 与流式生成
- 要点：逐帧不同噪声级；训练-推理分布错位与 Self-Forcing；KV cache 在视频扩散里的用法（CausVid、LongLive）；MAGI-1；Emu3.5 / Cosmos 作为世界模型的说法边界。
- 推导：Diffusion Forcing 目标；Self-Forcing 的 rollout 损失。
- 前置：P3、P15。
- 通用。资料：中等。
- 优先级：3。

### P17（model-case，可选）. BAGEL 逐模块读：MoT、三类视觉 token 与 5T token 的训练配方
- 要点：把 P7 的通用机制落到一个开源模型的代码上（github.com/ByteDance-Seed/Bagel）。
- 优先级：3。资料：充足（论文 + 代码 + 权重）。

### P18（generic 收尾）. 闭源图像生成系统公开了什么、没公开什么
- 要点：GPT-4o / GPT Image、Gemini Image（thinking + 中间图）、Seedream；只列官方原话，其余标「未公开」。
- 优先级：3。资料：薄（官方只给产品级信息）。

**视频生成是否进专栏——判断**：进，但只写 2 篇通用机制（P15、P16），不按产品逐个写 Sora / Veo / Kling。理由：
1. 视频生成与图像生成共用 tokenizer（因果 3D VAE 同时编码图像和视频：MAGVIT-v2、Wan VAE、Emu3 tokenizer）、共用 DiT 与 flow matching；统一模型已直接把视频纳入（Emu3.5 用 63M 视频预训练，Show-o2 用 Wan VAE，HYDRA-X、PixelUMM、TUNA 同时做图像和视频）。完全不讲视频，统一模型那几篇会缺一块。
2. 视频是 LLM 开发者最熟悉的系统问题（百万级序列、CP、激活显存）在生成侧的翻版，跟站内并行文章能接上，增量大。
3. 闭源视频系统（Sora 2、Veo 3、Kling）没有架构论文，按产品写只能复述博客，违背「数字要有出处」。
4. 音视频联合生成（Seedance 1.5/2.0、Kling-Omni、Wan 的 1D 音频 VAE）归 omni 子领域，这里只交叉引用。

---

## 7. 最该画的图

1. **四种量化的几何图**（VQ 最近邻 / LFQ 二值超立方体顶点 / FSQ 网格 / IBQ 全码字 softmax）：回答「为什么 VQ 会坍缩而 LFQ / FSQ 不会」。
2. **token 数对照条形图**：Chameleon 1024@512、Emu3 4096@512、Janus 576@384、LlamaGen 256/576/1024、VAR 680@256（标出 10 个尺度）、TiTok 32@256、Qwen-Image 6889@1328、SenseNova-U1 4096@2048、Wan 75,600@81f720p：回答「同样一张图，不同路线的序列长度差多少」。
3. **统一模型设计空间网格**（横轴：生成头类型；纵轴：视觉表征共享或解耦；点的形状：dense / MoT / MoE）：回答「这十几个模型到底差在哪一个选择上」。
4. **注意力掩码并排图**：Transfusion / Show-o omni-attention、BAGEL（noisy / clean VAE + ViT）、HunyuanImage 3.0 广义因果、Emu3.5 DiDA、VAR 块因果：回答「一个序列里哪些 token 能看见哪些」。
5. **训练序列形态图**：同一个「文本 + 图 + 文本」样本在 Chameleon / Transfusion / BAGEL / MetaQuery 中分别展开成什么：回答「图像在序列里以什么形态出现、loss 打在哪」。
6. **ε / x / v 预测的向量图 + rectified flow 直线路径 vs DDPM 曲线路径**：回答「三种预测怎么互换、为什么直线路径少步更好」。
7. **三种文本注入方式的块图**（cross-attn / MMDiT 双流 / 单流）：回答「文本 token 与图像 token 在哪一层、用哪套权重交互」。
8. **VAR 尺度金字塔 + 串行步数对比**（raster 256 步 vs VAR 10 步，FLOPs 同阶）：回答「VAR 到底省了什么」。
9. **重建-生成权衡散点图**（VA-VAE 表 2 的 rFID / gFID 随维度变化）：回答「为什么重建好不代表能生成好」。
10. **编辑时参考图的三条路**（通道拼接 / 序列拼接 + RoPE 偏移 / VLM + VAE 双通道）：回答「参考图信息从哪进模型、代价多少」。
11. **Flow-GRPO 的 ODE 轨迹 vs SDE 分叉采样**：回答「确定性采样器怎么变成可探索的策略」。
12. **视频 token 账瀑布图**：81 帧 → 21 个 latent 帧 → 45×80 → 75,600，再到注意力 FLOPs 占比：回答「视频 DiT 的序列为什么天然是长上下文问题」。
13. **2023–2026 时间线**（按 §1.7 的 A–G 类上色）：回答「各路线什么时候出现、2026 年往哪边收敛」。

---

## 8. 2025H2–2026 新进展

| 日期 | 事件 | 出处 |
|---|---|---|
| 2025-07-29 | X-Omni：GRPO 让离散 AR 图像生成追上扩散，可不用 CFG | [2507.22058](https://arxiv.org/abs/2507.22058) |
| 2025-08-04 | Qwen-Image：20B MMDiT + Qwen2.5-VL 条件，中文文字渲染 | [2508.02324](https://arxiv.org/abs/2508.02324) |
| 2025-08-14 | NextStep-1：14B AR + 157M flow head，连续 token | [2508.10711](https://arxiv.org/abs/2508.10711) |
| 2025-08 | Gemini 2.5 Flash Image（Nano Banana），每图 1290 token 计费 | Google Developers Blog |
| 2025-09-08 | RecA：27 GPU 小时把 GenEval 0.73 → 0.90 | [2509.07295](https://arxiv.org/abs/2509.07295) |
| 2025-09-19 | Apple Manzano：混合 tokenizer，300M–30B 规模下理解与生成几乎无冲突 | [2509.16197](https://arxiv.org/abs/2509.16197) |
| 2025-09-24 | Seedream 4.0 | [2509.20427](https://arxiv.org/abs/2509.20427) |
| 2025-09-28 | HunyuanImage 3.0：80B MoE（13B 激活）原生多模态，Transfusion 式；开源 | [2509.23951](https://arxiv.org/abs/2509.23951) |
| 2025-10-07 / 10-08 | Lumina-DiMOO（离散扩散统一）；Ming-UniVision（统一连续 tokenizer） | [2510.06308](https://arxiv.org/abs/2510.06308)；[2510.06590](https://arxiv.org/abs/2510.06590) |
| 2025-10-13 | RAE：冻结表征编码器当 latent | [2510.11690](https://arxiv.org/abs/2510.11690) |
| 2025-10-17 | SVG（无 VAE 的 LDM）；BLIP3o-NEXT（AR + 扩散） | [2510.15301](https://arxiv.org/abs/2510.15301)；[2510.15857](https://arxiv.org/abs/2510.15857) |
| 2025-10-28 | Ming-Flash-Omni：100B MoE（6.1B 激活）统一感知与生成 | [2510.24821](https://arxiv.org/abs/2510.24821) |
| 2025-10-30 | Emu3.5：34B 全离散世界模型，DiDA 约 20× 提速 | [2510.26583](https://arxiv.org/abs/2510.26583) |
| 2025-11（日期未核实） | Gemini 3 Pro Image（Nano Banana Pro）：thinking + 中间图 | ai.google.dev 文档 |
| 2025-11-17 | JiT：像素空间 x-prediction 的纯 ViT | [2511.13720](https://arxiv.org/abs/2511.13720) |
| 2025-11-24 | HunyuanVideo 1.5；DeCo（频率解耦像素扩散） | [2511.18870](https://arxiv.org/abs/2511.18870)；[2511.19365](https://arxiv.org/abs/2511.19365) |
| 2025-11-25 | FLUX.2 [dev] 32B，Mistral-3 24B VLM 条件，最多 10 张参考图，新 VAE（Apache-2.0） | flux2 README；bfl.ai/blog/flux-2 |
| 2025-11-27 | Z-Image 6B 单流 DiT，314K H800 小时；Turbo 8 NFE | [2511.22699](https://arxiv.org/abs/2511.22699) |
| 2025-12-01 | TUNA：VAE + 表征编码器级联的统一连续表征 | [2512.02014](https://arxiv.org/abs/2512.02014) |
| 2025-12-08 | LongCat-Image 6B | [2512.07584](https://arxiv.org/abs/2512.07584) |
| 2025-12-15 / 12-18 | Seedance 1.5 pro（音视频联合）；Kling-Omni | [2512.13507](https://arxiv.org/abs/2512.13507)；[2512.16776](https://arxiv.org/abs/2512.16776) |
| 2026-01-15 | FLUX.2 [klein] 4B/9B，4 步蒸馏；9B KV 版复用参考图 KV | flux2 README；HF model card |
| 2026-01-22 | Scale-RAE：RAE 扩到文生图，优于 VAE | [2601.16208](https://arxiv.org/abs/2601.16208) |
| 2026-02-04 | ERNIE 5.0：2.4T 统一 AR，图像 next-scale + 扩散 refiner、音频 RVQ next-codec；Drifting：一步生成新范式 | [2602.04705](https://arxiv.org/abs/2602.04705)；[2602.04770](https://arxiv.org/abs/2602.04770) |
| 2026-02-10（发布）/ 2026-05-12（报告） | Qwen-Image-2.0：Qwen3-VL 条件 + MMDiT，f16c64 VAE，2048²，DMD 4 步，生成与编辑合一 | qwen.ai 博客；[2605.10730](https://arxiv.org/abs/2605.10730) |
| 2026-03-10 | InternVL-U：4B，MLLM + MMDiT 生成头 | [2603.09877](https://arxiv.org/abs/2603.09877) |
| 2026-03-11 | UniCom：压缩连续语义表征 | [2603.10702](https://arxiv.org/abs/2603.10702) |
| 2026-03-29 | LongCat-Next：DiNA 全离散原生多模态，dNaViT | [2603.27538](https://arxiv.org/abs/2603.27538) |
| 2026-04-15 | Seedance 2.0：文本/图/音/视频四种输入的音视频联合生成 | [2604.14148](https://arxiv.org/abs/2604.14148) |
| 2026-04-21（未核实） | GPT Image 2 上线 API | 仅二手资料 |
| 2026-04-22 | LLaDA2.0-Uni：MoE 离散扩散 LLM + SigLIP-VQ + 扩散解码器 | [2604.20796](https://arxiv.org/abs/2604.20796) |
| 2026-05-12 | SenseNova-U1：encoder-free、VAE-free，32×32 像素 patch，MoT | [2605.12500](https://arxiv.org/abs/2605.12500) |
| 2026-05-13 | Qwen-Image-VAE-2.0 | [2605.13565](https://arxiv.org/abs/2605.13565) |
| 2026-05-25 | NMM 路线图综述；ERNIE-Image 8B 单流 DiT | [2605.25343](https://arxiv.org/abs/2605.25343)；[2605.25347](https://arxiv.org/abs/2605.25347) |
| 2026-06-11 | HYDRA-X：单 ViT 统一图像 / 视频 tokenizer | [2606.13289](https://arxiv.org/abs/2606.13289) |
| 2026-09-01 | 理解-生成协同的受控研究：强制同一路径会单向压制 | [2609.01607](https://arxiv.org/abs/2609.01607) |
| 2026-09-10 | SenseNova-U1.5：原生 4K，encoder-free | [2609.11929](https://arxiv.org/abs/2609.11929) |
| 2026-09-29 | PixelUMM（NVIDIA）：像素空间统一图像与视频理解/生成，MoT | [2609.38597](https://arxiv.org/abs/2609.38597) |

**趋势小结（我的解读）**：
1. latent 空间从「重建优先」转向「可扩散 + 语义」：VA-VAE → REPA → RAE → Scale-RAE → f16c64 工业 VAE。
2. 一部分统一模型去掉 VAE 和视觉编码器，直接在像素上做 flow matching（JiT → SenseNova-U1 / U1.5 → PixelUMM）。
3. 原生统一模型的参数共享方式收敛到 MoT 或 MoE（BAGEL、SenseNova-U1、PixelUMM、HunyuanImage 3.0、ERNIE 5.0）。
4. 扩散模型的文本编码器全面换成 LLM / VLM（Qwen2.5-VL、Mistral-3、Qwen3、Qwen3-VL）。
5. 离散路线借语义 tokenizer + RL 回来（X-Omni、LongCat-Next、LLaDA2.0-Uni、ERNIE 5.0）。
6. 生成前先推理成为产品默认（Nano Banana Pro thinking、HunyuanImage 3.0 原生 CoT、NextStep-1 / WISE 上的 Self-CoT）。
7. 后训练标配 GRPO + DMD 蒸馏到 4–8 步（Qwen-Image-2.0、Z-Image、HunyuanImage 3.0、ERNIE-Image）。

---

## 9. 待确认 / 没查到的点

1. LlamaGen tokenizer 的 rFID：摘要写 0.94，正文表里另有 2.19 的条目，测试分辨率（256 / 384）未逐表核对。
2. Show-o 的 GenEval：Janus 论文引用 0.53，Show-o 论文后续版本给 0.68，版本差别未核对。
3. GPT-4o / GPT Image 系列的 tokenizer、解码器、每图 token 数：官方只给「autoregressive, natively embedded」，其余未公开；GPT Image 2 的发布日期与功能只见于二手页面。
4. Gemini 3 Pro Image 每张图 1120 / 2000 token：来自 Vertex 文档的搜索摘要，未打开原页核对；Nano Banana 2（Gemini 3.1 Flash Image）的发布日期未核实。
5. Seedream 4.5 / 5.0、GLM-Image：未查到一手技术报告（本次 WebSearch 配额用尽，未能继续搜）。
6. Qwen-Image-2.0 的参数量：第三方博客写「7B 扩散 + 8B Qwen3-VL」，技术报告摘要未披露层数与参数量；f16c64 VAE 后 DiT 的 patch 大小未知，因此 2048² 的 token 数无法确算。
7. FLUX.2 VAE 的空间下采样倍数：代码里 in_channels=128 与 32 通道 × 2×2 patch 一致，推断为 f8 c32，未在官方文档见到明文。
8. Wan 论文的「81 帧 720p」场景与「1M token」场景不是同一回事：按论文公式 81 帧 1280×720 为 75,600 token，1M 是作者讨论的极端长度；写文章时要分开引。
9. Wan 2.2 TI2V-5B 的默认 720p 尺寸（1280×704？）未核实，token 数先不写。
10. Emu3.5 SFT 规模：抓取摘要写「150 billion samples」，疑为 token，需读原文核对。
11. HunyuanImage 3.0 的 ViT 型号与分辨率、ERNIE 5.0 理解侧视觉编码与 tokenizer 比特数：摘要层面没有，需读全文。
12. MetaQuery 的主结果用 N=256 还是 64 个 query，不同表条件不同，需逐表核对。
13. BAGEL GenEval 0.82 与 0.88 哪个带 LLM rewriter：抓取摘要表述前后矛盾，需看原表。
14. Sora / Sora 2 / Veo 3 / Kling 的架构：无论文，只能写「未公开」。
