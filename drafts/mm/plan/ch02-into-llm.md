# 多模态笔记 PLAN §1 每篇要点：第 2 章 接进 LLM

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 2 章 接进 LLM

### mm-connector（order 0｜B1｜P1）视觉向量变成 LLM token 有三类算子：线性投影、空间合并与 query 重采样，切块的大图再靠 tile 标记排进序列
前置：`mm-image-tokens`｜站内相关：`deepseek-v41-07`、`kimi-k3-06`｜并入：CF#0、CF#7｜survey：connector-fusion §1.1–1.2、§1.7、§2.1–2.2、§2.9、篇 1/8
- 开头放第 2 章的「本章地图 + 固定问题」框。
- 线性 → 两层 MLP（LLaVA / LLaVA-1.5）。
- 2×2 合并（VLM 里叫 pixel shuffle，实际是 space-to-depth，即 PyTorch 的 `pixel_unshuffle`）+ Linear 等价于 stride-2 的 2×2 卷积，推导：分块权重求和；平均池化是四块权重相等的特例；C-Abstractor、LDP 在同一个谱上；InternVL `ps_version` v1 的转置。V4.1 的 3×3 与 K3 的 2×2 + 时间池化只链接。
- Q-Former / Perceiver Resampler：可学习 query 做 cross-attention，输出长度固定。FLOPs $=4N_vd^2+4N_qN_vd$，随 $N_v$ 线性增长；与分辨率无关的是输出长度 $N_q$（BLIP-2 32、Flamingo 64）。Flamingo 的 tanh(0) = 0 恒等初始化。
- 主流回到「合并 + MLP」的证据：MM1（连接器类型影响小，token 数和分辨率才是主要变量）、Idefics3 为 OCR 换掉 perceiver、resampler 的输出没有网格坐标，用不上 M-RoPE。resampler 仍适用的场景：MiniCPM-V 4.5 的 3D-Resampler（6 帧 → 64 token）。按内容选压缩率：InternVL3.5 ViR（每个 tile 选 256 或 64 个 token；推理时剪图像 token 的各种做法在 `mm-visual-token-compression`，这里一句话指过去）；Ovis 视觉词表是一条旁支。
- 切块的大图怎么排进序列（CF#7）：tile tag、换行 token、缩略图（AnyRes、InternVL 宽高比匹配、NVLM tag 消融 806 / 787 / 728）；DeepSeek-VL2 的序列长度公式作完整例子。DeepSeek、Kimi、Gemma 4 在 LLM 侧对图像 token 用 1D 编号或不加旋转，二维信息由 ViT 保留（主干没有多轴 RoPE 时的情况见 `mm-mrope` 末节）。
- 图：连接器谱系图（分组方式：固定空间窗口 / 学出来的软分组 × 输出长度：随分辨率变 / 固定）；合并 + Linear 与等价卷积核对照；tile 在 1D 序列里的布局。

### mm-input-sequence（order 1｜B1｜P1）一条带图的消息怎样变成 LLM 输入：chat template、placeholder 展开与多图编号
前置：`mm-image-tokens`、`mm-connector`｜站内相关：无｜并入：无（批评意见新增）｜survey：无，需补调研（写前按 `/research-topic` 读 transformers `processing_qwen3_vl.py`、Qwen3-VL 的 chat template、`modeling_qwen3_vl.py` 的 placeholder 掩码与 `masked_scatter`，以及 vLLM 多模态输入与 `limit_mm_per_prompt` 文档）
- 开头接上一篇：连接器输出了 N 个视觉向量，它们和文本 token 怎样排进同一条序列。先排除「图像 token 有自己的 id」：所有图像位置在 input_ids 里是同一个 placeholder id，区分靠位置和回填的向量。
- chat template 插入标记：Qwen 系的 `<|vision_start|><|image_pad|><|vision_end|>`；其他家的标记（InternVL、Gemma 等）对照一行，写前对各家模板。
- processor 把一个 pad 展开成 N 个：N 来自 `mm-image-tokens` 的通式，代码里由 `image_grid_thw` 算出 $N=t\cdot h\cdot w/s^2$；视频走 `<|video_pad|>`，计数在第 4 章。
- 模型侧回填：先用 embedding 表查出整条序列的文本向量，再按 placeholder 掩码用 `masked_scatter` 把视觉向量写进对应位置；placeholder 数与视觉向量数不相等时直接报错，这是「图被截断」类 bug 的常见来源。
- 多图与图文交错：图序号文本（Qwen 模板的 `add_vision_id` 插入「Picture k:」，写前核对模板）；每张图各自按 max_pixels 夹紧，还是共享一个总预算（图像按单张夹紧，视频的 `longest_edge` 是全部帧总像素，链 `mm-video-tokens`）；推理引擎的每请求多图上限（vLLM `limit_mm_per_prompt`）只讲语义，调度在 `mm-vllm-media-path`。
- 多张图各自拿什么位置号在 `mm-mrope` 的「多图的位置号」一节（向后指针）。训练时这条序列的 label 怎么填在 `mm-sequence-loss-packing`。
- 动手框：打印 Qwen3-VL processor 对「2 张图 + 1 段视频」交错消息的 input_ids、`image_grid_thw` / `video_grid_thw` 与 `masked_scatter` 写入的位置下标。
- 末尾讲主流框架怎么表达：transformers 的 processor（模板 + 展开）与 model（回填）分工；vLLM 的多模态 processor 走同一套展开规则（细节链 `mm-vllm-media-path`）。图：`PlaceholderExpand`（消息 → 模板字符串 → 展开后的 input_ids → 回填后的 inputs_embeds）；多图交错序列图。

### mm-fusion-entry（order 2｜B2｜P1）视觉 token 进 LLM 有三个位置：输入拼接、交叉注意力与 DeepStack，进去以后还可以走单独的模态参数
前置：`mm-connector`、`mm-input-sequence`、`mm-image-cost`、`llm-serving-cache`、`llm-inference-compute`†（回顾框在 `mm-image-cost`）、`llm-moe`†（暂链 `deepseek-v4-05-moe`）｜站内相关：`deepseek-v41-07`｜并入：CF#1、CF#6｜survey：connector-fusion §1.3、§1.5、§2.3、篇 2/7
- 三种融合位置：输入拼接（就是上一篇的 `masked_scatter`）、交叉注意力、多层注入（DeepStack）。本篇不用 early / late fusion 这对词，开头一句说明它在文献里有四种用法，定义在本章末篇 `mm-native-multimodal`。
- Flamingo gated xattn 与「只看前一张图」的掩码；Llama 3 §7 选组合式路线的四条理由，405B 上 cross-attn 层约 100B 参数。NVLM D / X / H 同底座：吞吐 28.8 / 50.6 / 36.2 samples/s；Idefics2：骨干冻结时 cross-attn 更好，解冻时 decoder-only 更好。
- FLOPs 与 KV 账：decoder-only 的视觉开销 $\propto L\cdot N_v\cdot P$，xattn $\propto (L/k)\cdot N_v\cdot d\cdot d_\text{kv}$；KV 用 `mm-image-cost` 的回顾框代入，再对 NVLM Table 3 的序列长度与吞吐核对（吞吐比的拆解是推算，标出）。
- DeepStack（本专栏主场）：原版把高分辨率 token 分组注入；Qwen3-VL 改成 ViT 第 8 / 16 / 24 层注入 LLM 第 0 / 1 / 2 层，消融 74.7 → 76.0；式 (5) 只在视觉位置做 $h_l\leftarrow h_l+\mathrm{MLP}(v_{k(l)})$。Qwen3.5 的 config 里 deepstack 为空，标「只在 config 和代码里可见」，原因未公开，不猜。
- 图像 token 在 LLM 内部用双向注意力：Gemma 3 代码（报告没写，标「只在代码里可见」）、NEO；它对 serving 的约束（prefix-LM 必须整图调度）链到 `mm-vllm-media-path`。线性注意力混合主干的限制补一句：因果递推的线性注意力层只靠掩码做不出图内双向，目前公开的混合主干都没有这样做（这是我的解读）。cross-attention 没有被淘汰：MOSS-VL（2026）为流式场景重新用 gated xattn，TTFT 优势从 2.8× 扩大到 5.1×。
- 模态专家（本专栏 MoT 与模态专家的唯一主场）：CogVLM visual expert（同一层按 token 类型选 QKV 与 FFN 权重，写出参数与 FLOPs 账）；MoMa 按模态分组路由（FLOPs 省 3.7×）；Mixture-of-Transformers（55.8% FLOPs 达到 dense 基线）。它们按 token 类型硬分配，和不看模态的 MoE 不是一回事：Aria 的专家自发特化，Shukor 发现不看模态的路由更好。V4.1 的 `bias_vl` 是第三种，只把负载均衡按模态分开统计，链接 V4.1 第 7 篇。
- 末尾讲主流框架里这些结构在哪：transformers 的 Qwen3-VL `_deepstack_process`、Mllama 的 cross-attention 层、CogVLM 的 expert。图：三种融合位置并排；FLOPs / KV 随 $N_v$ 变化的曲线（交互：调 $N_v$、k）；dense / visual expert / MoT / 模态无关 MoE 的参数路由对照。

### mm-mrope（order 3｜B1｜P1）M-RoPE：把位置号拆成时间、高、宽三个，再决定每个频率对归哪一轴
前置：`mm-native-resolution-vit`、`mm-input-sequence`、`llm-rope`†（1D 框在 native-resolution-vit；PI / YaRN 框放本篇）｜站内相关：`kimi-k3-06`、`deepseek-v41-07`｜并入：CF#2、CF#4、CF#9（动手框）｜survey：connector-fusion §1.6、§2.4–2.5、篇 3/5/10；landscape-2026 D3 与第 66 行
- 开头复述 `mm-native-resolution-vit` 的加框结论（2D 相对性），扩到三轴。
- M-RoPE：三轴位置号，每个频率对分给一个轴；证明文本 t = h = w 时与 1D RoPE 逐位相等；图后的文本从 max(H', W') 接着数，1024 token 的图只消耗 32 个位置号（对比按 H'W' 增长）。
- 多图的位置号：每张图各占 max(H', W') 个位置号，第二张图的 h / w 从前一段的末尾接着编，所以跨图的 h / w 相对位置没有几何意义，模型只能靠时间轴和文本区分图序（图序号文本见 `mm-input-sequence`）。
- 切块分配 [16,24,24] 的频谱问题：$\theta_j=b^{-2j/d}$ 代入 config，w 轴只分到最低频，45 列的图横向最大相对旋转约 0.008 rad（本专栏频率分配分析的主场，`mm-video-time` 复用组件、只算时间轴）。
- 交错分配：MRoPE-I 与 Qwen3-VL 的 Interleaved-MRoPE `[24,20,20]`（每层都是全注意力，head_dim 128，全维旋转）；spatial-reset（Qwen3-VL 是否使用待核实）。
- PI / YaRN 回顾框（`llm-rope`† 发布前全专栏唯一一处）：长度外推按频率决定插值多少，YaRN Eq. 7 的 $(g,h)$ 记号；由此说明交错分配为什么和 YaRN 兼容（每个轴都拿到完整的频谱，按频率缩放对每个轴都成立）。`mm-training-stages` 的长上下文段与 `mm-long-streaming-video` 链到这里。
- partial rotary 下的取值：GLM-4.6V 的 [8,12,12]（partial 0.5，head_dim 128）。不用 M-RoPE 的做法：CogVLM 让图像 token 共享一个位置号，V2PE 用分数步长。
- 主干只有部分层有 RoPE、或完全没有时，图像 token 的位置靠什么（config 可见的事实照列，机制解释标「这是我的解读」）：Qwen3.5 的 `[11,11,10]`（`partial_rotary_factor` 0.25，head_dim 256）只用在每 4 层一层的 gated attention 上，Gated DeltaNet 层没有 RoPE；GLM-5.3-Flash 是 34 层 KDA + 11 层 MLA，`qk_rope_head_dim: 0`；K3 的 MLA 不加旋转；K2.5、V4.1 在 LLM 侧用 1D。解读：因果线性注意力层的递推本身带顺序信息，图内二维结构由 ViT 的 2D RoPE 保留，LLM 侧不一定需要多轴 RoPE。
- 设计空间二维表：位置号设计 × 频率分配，用 MHRoPE 的三条准则评判；对角布局让图像与生成文本的位置号重叠，导致重复输出。
- 动手框：打印 `get_rope_index` 的三行位置号与每个频率槽的归属，对比 Qwen2-VL 与 Qwen3-VL，再放一个两张图的例子。图：`PosIdGrid`（文本–图–文本，以及文本–图–图–文本的三行位置号）；`FreqBands`（Qwen2-VL / Qwen3-VL / Qwen3.5 三行，Qwen3.5 标出只在 1/4 层生效）；h、w 轴最大相对旋转角对比。

### mm-native-multimodal（order 4｜B2｜P1，术语主场）「原生多模态」有四种意思：无编码器、单阶段联合、预训练期混入视觉、ViT 从零训
前置：`mm-connector`、`mm-fusion-entry`、`llm-scaling-law`†（回顾框放本篇）｜站内相关：`kimi-k3-06`、`deepseek-v41-07`｜并入：CF#5、VT#5、VE#6｜survey：connector-fusion §1.4、篇 6；vlm-training C6；vision-encoder §1.6、篇 G；landscape-2026 §1.1
- 本篇是「原生多模态 / early fusion」的唯一术语主场（移植自 modality 的独立定义篇），被 fusion-entry、training-stages、keep-text、ar-image-gen、diffusion-in-llm、unified-design-space 直接链接。先排除：Llama 4、Qwen3.5 说的 early fusion 都带 ViT，只在 Chameleon 和 Apple NMM 的定义下才等于没有编码器。
- 四种意思逐一定义：无编码器（Apple NMM、Fuyu、Gemma 4 12B、NEO）；单阶段联合但从预训练 LLM 初始化（InternVL3）；LLM 预训练期就混视觉、仍有 ViT（Llama 4、Qwen3.5 只有博客 / model card，标出；K2.5 单独注明：从接近训完的 K2 文本 checkpoint 出发，续训 15T 图文 token，视觉从续训一开始就以 10% 混入，2602.02276 §4.3）；ViT 从零用 NTP 训（K3，只链 K3 第 6 篇）。注入时机的证据在 `mm-keep-text`。
- 无编码器路线要解决三个问题：收敛慢、模态冲突、语言退化（EVE / EVEv2、Mono-InternVL、SAIL、NEO 的 pre-Buffer）。Gemma 4 12B 的 48×48×3 像素块经一次 35M 参数的矩阵乘直接进 LLM，音频侧同样不要编码器（40 ms 波形线性投影，细节在 `mm-audio-tokens`）；用每 token 像素数对齐两条路线：NEO 的 32、Gemma 4 12B 的 48 正好等于 encoder-based 模型的 p·s。「encoder-free 没有视觉参数」不成立，视觉参数挪进了 LLM。
- Apple NMM scaling law：457 个从零训练的模型，early 与 late 的 loss–compute 指数 −0.0492 / −0.0494 几乎相同；$N^*\propto C^{0.526}$、$D^*\propto C^{0.473}$ 与 Chinchilla 对照；小模型 early 占优；MoE 学出模态专属权重（模态专家本身在 `mm-fusion-entry`）。
- 反方：Llama 3 §7 选组合式路线的理由；Seed1.5-VL 不选 encoder-free 的理由是训练效率。
- Chameleon 式全离散 early fusion 只给定义一句，训练稳定性（QK-Norm、z-loss）在 `mm-ar-image-gen`。图：四种「原生」并排方块图（编码器在不在、视觉何时进、谁初始化）；NMM 指数对照。
