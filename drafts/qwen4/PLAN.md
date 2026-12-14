# Qwen4 架构连载：写作大纲

> 目标读者：手边开着 Qwen 的架构报告（arXiv 2608.30320）与 HF 上两档的 `config.json`，读过或愿意回查本站 Kimi K3、DeepSeek-V4 / V4.1 连载的人。
> 写法与那三个连载相同：每篇对应报告的一个小节，开头放总图并高亮本篇模块，公式从问题推出来，数字对回 config 或论文的表。
> **这个连载讲的是「Qwen4 架构」，不是某一个模型**：报告写的是 Qwen3.8-Flash-Next（125B-A6B，2026-08，架构预览），开源落地的是 Qwen4-35B-A3B（35B-A3B，2026-12-04）。两档共用一套算子（transformers 里 `qwen4_moe` 直接继承 `qwen4_exp`），所以正文以报告为主线，每篇末尾用一小节给出 Qwen4 那一档的对应数字。
>
> 精读笔记在 `drafts/qwen4/refs/`：[`sources.md`](refs/sources.md)（一手资料与**没拿到的东西**）、[`arch-overview.md`](refs/arch-overview.md)（两档字段对照、参数账、缓存账）、[`gdn-hybrid.md`](refs/gdn-hybrid.md)、[`qsa.md`](refs/qsa.md)、[`gated-residual.md`](refs/gated-residual.md)、[`ngram-ple.md`](refs/ngram-ple.md)、[`train-recipe.md`](refs/train-recipe.md)、[`checkpoint-audit.md`](refs/checkpoint-audit.md)（直接读权重头核出的 MTP / n-gram / GR 形状）、[`open-scores.md`](refs/open-scores.md)（官方分数转录与官方口径）。
> 一手快照：`refs/paper-2608.30320.txt`（报告正文）、`refs/paper-2602.06079-canzona.txt`（Canzona）、`refs/configs/`（两档 config + 上一代旗舰 `Qwen3.8-2.4T-A95B`）、`refs/cards/`（两张 model card + HF blog + `QwenLM/Qwen4` 与 FlashQLA 的 README）、`refs/code/`（transformers 的 `qwen4_exp` 实现、`qwen4_moe` 的 modular、MTP 张量清单）、`refs/figures/official-architecture.png`（官方架构图）。

## 0. 结论：8 篇，按报告的小节切

| # | 文件 | 标题 | 对应报告 | 主要图 | 状态 |
|---|---|---|---|---|---|
| 0 | `qwen4-00-overview` | 总览：一张图看懂 Qwen4 架构 | §1、§4 | `Qwen4ArchDiagram`、`Qwen4LayerStrip` | 未写 |
| 1 | `qwen4-01-gdn-hybrid` | 主干：3 层 GDN 配 1 层全局注意力 | §2.1.1 | GDN 算子图（复用 k3 的 KDA 图元）；层排布条 | 未写 |
| 2 | `qwen4-02-qsa` | 稀疏注意力：先把 key 压成微块，再打分 | §2.1.2 | 微块压缩与块因果打分图；indexer 延迟曲线 | 未写 |
| 3 | `qwen4-03-gated-residual` | 残差（上）：把一条流加宽成四条，再给它一个门 | §2.2 前半（式 21–34、Tab. 5/6） | 三代残差对照（pre-norm / HC / GR）；读写算子图 | 未写 |
| 4 | `qwen4-04-residual-paths` | 残差（下）：四条支路分别被用在哪 | §2.2 后半（式 35–37、Fig. 7、推理效率） | 跨层路径图（本连载最该画的一张）；份额按跨度重分布的柱图 | 未写 |
| 5 | `qwen4-05-ngram-ple` | 记忆：放在主机内存里的 51B 查表 | §2.3 | 16 头哈希查表流程；门控与空洞卷积的融合路径 | 未写 |
| 6 | `qwen4-06-train-recipe` | 配方：Muon 怎么用、超参为什么能往上推 | §3 全节 | 拆融合矩阵前后的 NS 作用范围；压力测试的 loss / 梯度范数双轴图 | 未写 |
| 7 | `qwen4-07-open-models` | 开源档：Qwen4-35B-A3B 相对预览版改了什么 | model card + config + 代码 | 两档字段对照表；参数与缓存账的条形图 | 未写 |

系列文件 `src/content/series/qwen4.md`，parts：总览 / 主干 / 残差 / 记忆 / 训练 / 开源档。颜色用 `var(--cat-amber)`（站内已用 cyan = K3、rose = V4.1、indigo = llm 与 V4；emerald 留给多模态专栏）。
图组件放 `src/components/qwen4/`，共用图元走 `src/components/figures/`。

## 1. 每篇要点

### 0 总览
- 开篇先把「哪个模型」说清楚：报告的对象是 Qwen3.8-Flash-Next，开源的是 Qwen4-35B-A3B，Qwen4-Max 的 2.4T / 71B 激活 / 328B n-gram 来自官方 blog 但页面抓不到正文（证据链见 `refs/sources.md`），正文里要写成「官方这么说、我没能亲自打开那一页」。官方 README [GH4] 明说开源档与 Max 同架构同训练方法，这句可以直接引。
- 四件事各一句：3 : 1 的 GDN–QSA 混合、四条残差流上的 GR、第 2 层的 n-gram 查表、Muon + 重拟合的超参。每句后面点到对应篇。
- 总图：四条残差流穿过 48 层，GDN ×3 + QSA ×1 一组，第 2 层挂 n-gram 表（画在显存外），右侧 MTP 一层。画之前对着 `refs/figures/official-architecture.png`（官方图）核一遍结构：每层有**两对** GR 读写（注意力一对、MoE 一对），LM head 前还有一次 GR Read，n-gram 层只挂在第 2 层。我们的图要比它多出三样：残差四条流的宽度、n-gram 表在主机内存、QSA 的选块。
- 三笔账（全部来自 `arch-overview.md`，标「补」）：参数 125.4B 的分项、1M 上下文 KV 约 25 GB、GDN 状态 113 MB / 序列。**「激活 6B 还是 3.8B」的口径差**放在这里讲清楚（算不算 embedding 与输出头）。
- 效果：[P Tab. 11] 的基座对照——14 项赢 8 项、输的最多差 2.6 分，而激活参数与训练 token 各 1/3、FLOPs 约 1/9。
- 方法论那条主线也在这篇立起来：报告把每个候选改动放在「loss + 下游、训练/prefill/decode 成本、对最优超参与稳定性的影响」三个轴上评，四个「只看预训练会做错决定」的例子分散在后面各篇。

### 1 GDN 混合主干
- 问题：全注意力 $O(n^2)$ 且 KV 线性增长；滑窗把窗外信息压给深度。
- 式 (1)–(5)：衰减 $\alpha_t$ 管寿命、delta 项只写残差误差。**推导不重写**，引 K3 第 1 篇的图和式子，只讲 Qwen 的三处差别：状态取转置、输出门 sigmoid（不是 SiLU）、zero-centered RMSNorm 用在全模型。
- 式 (6)–(11) 对回 config：`linear_conv_kernel_dim 4`、`linear_num_key_heads 16` 与 `linear_num_value_heads 48`（key 在头间共享的倍数要点出来）、`output_gate_type sigmoid`。
- 层排布的三条证据（[`gdn-hybrid.md`](refs/gdn-hybrid.md) §2）：1/4 的比例、全注意力层保留 RoPE（NoPE 在 post-training 后「停不下来」）、Tab. 1 的三选一消融。**1/4 没有消融**，这一点照实说。
- FlashQLA：相对 FLA Triton kernel 前向 2–3×、反向约 2×。
- 末节算账：decode 每步 GDN 状态访存 113 MB vs QSA 选中 KV 约 50 MB（补），引出第 2 篇。

### 2 QSA
- 问题承接 V4 连载：DSA 的 indexer 是 $O(n^2)$，上下文越长它自己越成瓶颈。先用一张图回顾 lightning indexer，再说 QSA 改哪。
- 式 (12)–(16)：MQA 形式的 indexer、$r=4$ 的平均池化、**压缩在 RoPE 之前**（避免把相位不同的 token 平均）、块因果条件 $p_b + r - 1 \le i$、$K_B = \lceil K/r\rceil$。
- 式 (19)：展开回 token + 尾块永远包含。[HB] 的「至多再多 3 个」就是尾块。
- 两阶段训练（式 17–18、20）：稠密蒸馏 1,000 步 / lr 1e-3 / 约 2B token，稀疏训练 8,000 步 / lr 2.5e-5 / 约 200B token；教师分布用 **max pooling** 对齐块级分数的理由。
- 效果三张表：Tab. 2 短上下文不掉（75.9→76.8）、Tab. 3 长上下文反而更好（MRCR 512K 30.66→40.53）、Tab. 4 MTP 接受长度不变。
- 消融：QSA 在相对 indexer 延迟 0.25 时追平全注意力，IndexShare 在 0.5 时仍低于基线 → **混合架构里层间相似度低，跨层共享下标不如层内压缩**。query 头数 4 够用。
- 延迟：1M 上下文下 indexer prefill 3.8× / decode 4.4×，整个注意力模块 7.6× / 4.9×（基线是 FlashInfer 的 paged GQA，chunked prefill 16K、decode batch 4 + next_n 4）。
- 代码里才有的三点：cos/sin 跟着 key 一起池化并取块首（多模态 MRoPE 的位置不等差）、打分有个 $1/\sqrt{d}$、`layer_types` 里的 `full_attention` 会被改写成 `indexed_attention`。

### 3 残差（上）
- 从 pre-norm 的问题讲起：每层读同一条流，早写进去的特征要和后面所有东西挤。
- 四步演进：只加宽（式 21–22，25B-A3B / 400B token 降 loss 0.01）→ HC 的三算子（式 23–28）→ Tab. 5 的五条观察 → GR（式 29–34）。**这一节适合做成开头的分步动画**（skill `post-step-player`）：pre-norm → 4 条支路 + 标量读写 → 逐通道读门 → 去掉 $H_{\rm res}$。
- mHC 的部分引 V4.1 第 4 篇，不重讲双随机约束。
- 重点讲清三件事：读的粒度比写的粒度重要（读逐通道、写每支路一个标量）；$H_{\rm res}$ 去掉不掉分，但省掉每 block 对整条残差状态的一次完整读；写门 $2\sigma(\cdot)$ 的期望是 1，所以不需要特殊初始化（补）。
- rank 对账：$r=d/8$ 给出 320 / 256，正好是 config 的 `hc_lowrank`。
- 与 AttnRes 的对比（Tab. 6）：Full AttnRes 与 GR 打平（1.762），48 层时 1.711 vs 1.707；GatedNorm 在每个设置上都降 loss。引 K3 第 4 篇。
- 术语坑单独一小节：transformers 里 GR 的字段全叫 `hc_*`、模块叫 `*_hyper_connection`，**不是 HC 原版**。

### 4 残差（下）
- 这篇的主角是式 (35)–(37) 的路径分解：没有支路混合，每条支路就是过去输出的纯累加器，于是能精确拆出「第 v 层读到的东西里有多少来自第 u 层」，误差 $3\times10^{-8}$。
- 结论按「一条长程 + 三条局部」讲：780 个有序对里 21 个 $\Delta\ge0.05$；第 0 层 GDN → 第 10–19 层注意力的份额稳定在 0.072–0.138（参考均分 0.03）；第 0 层 MLP 同时以不同强度送到第 2 层和第 15 层——**单条残差流做不到，因为它对每个 writer 只有一个衰减率**。
- 按跨度重分布：相邻 +0.96、长程（>12）+0.91、中程（2–12）−3.21，加权平均跨度几乎不变（3.97 vs 3.91）。一句话收口：跨层信息总量没变，GR 挑出少数路径放大。
- 读支路最重的子层主要是全局注意力层 → 和第 1 篇的「GDN 压掉长程、全局层当枢纽」接上。
- 推理成本一节：稀疏读写（预训练指标不变、post-training 掉，**否定**）、FP8 残差（采用，字节减半）、读写各融一个 kernel、`hyper_connection_mixer` 把 LM head 前的归一化也融进去。
- 这篇是整个连载里「loss 不等于能力」这条主线最该展开的地方。

### 5 n-gram / PLE
- 先排除混淆：Gemma 3n 的 PLE 是按层的一元 embedding，DeepSeek 的 Engram 是压缩词表 + 2/3/4-gram，Qwen 这层代码里叫 PLE、做的是 n-gram 哈希。Engram 的机制引 V4.1 第 5 篇。
- 放哪一层：Tab. 7 的十个设置都摆出来，结论是「哪一层都差不多，一层就够」，选第 2 层的理由是**让主机内存预取和第 1 层的计算重叠**——这是工程理由，不是效果理由。
- 表多大：Tab. 8（挤 MoE 预算，loss 在 25% 处最低但下游没赢基线 → 两条轴角色不同）、Tab. 9（纯加表，loss 单调降 1.585→1.526，下游饱和，只有中文一致变好）。
- 哈希的具体形式全部来自代码，单独标出：16 头 = 2 阶 × 8 头、每头一张质数行数的表、乘子按 splitmix64 从 seed 与层号导出、不跨 EOS、前两个 token 当 conv state 存。
- 融合：一个 value + 四个 key，门 = 残差流与 key 的点积经**带符号开方**后 sigmoid，再加一条 dilation = 3 / kernel 4 的空洞深度可分卷积。补：dilation 3 对齐 3-gram 的步长，卷积补的是 n-gram 之间的衔接。
- 参数复算：$16\times2\times10^7\times160 = 51.2$B 对上 card 的 51B；每 token 读 16 行 = 5 KB，prefill 批量搬运才是真开销（补）。

### 6 训练配方
- Muon 用在哪：二维线性映射用 Muon；router、GR 的两个低秩投影、embedding 与输出头用 AdamW，n-gram 表用 Adam 且关 weight decay。router 的理由（每维对应一个专家、彼此独立，没有共享线性结构可利用）要原样讲。
- 拆融合矩阵：正交化融合矩阵错在两处（混合无关子块的奇异方向、$\gamma(A,B)$ 用错形状）；qkv 与 GDN 输入投影按每头拆、fc1 拆 gate/up。NS 步数 8，Polar Express 系数。
- 工程两坑：Canzona（按 NS FLOPs 的 $\alpha$-balanced 划分 + Micro-Group 流水重建矩阵，保住 ZeRO-1 的 bucket 几何）、整个优化器步抓进一张 CUDA graph。
- 超参重拟合：batch 在小模型长训练上验（12.6M → 25.2M 降 loss 7.2e-3，再放大 1.5× 只退 4.3e-4，**低于预测陡升、高于预测平**）；学习率在大模型短预算上验（旧配方差 7.8e-3，最优点上下 $\sqrt{2}$ 都在噪声内）。Tab. 10 的七项下游。
- batch-size warmup 被证明不必要：两个变体都不改善，还多花 18.8% 优化器步；机制用 loss 曲线解释（小 batch 噪声大 → 达标后步数多短暂领先 → 衰减期被抹平）。
- 稳定性压力测试：恒定学习率 2× / 4× 最优；4× 时 AdamW 尖峰 183 次/万步、213/19932 步触发裁剪，两个 Muon 配置从未越阈值，带 GR 的那个零尖峰。门的单变量对照：尖峰 32.0 → 3.2 次/万步、裁剪 256 → 20 次。
- 机制那句话是全篇的收口：**高学习率下网络需要重标定；没有显式的门，它靠养大激活离群值来实现，于是很脆；乘性门直接把重标定给它。**
- 生产运行前 276B token：GR 降 loss 0.026、完整配方再降 0.032；梯度范数 p99.9 差 4.2 倍；全程没用 qk-clip / SwiGLU-clip。

### 7 开源档
- 两档字段逐项对照（`arch-overview.md` §1 的表直接搬）：48→40 层、2560→2048、512→256 专家、10→8 路由、640→512 中间维、GR rank 320→256、n-gram 2000 万→1000 万行、原生上下文 262,144→1,048,576。
- **indexer 的四个数一点没动**（4 query 头 / 1 key 头 / 预算 2048 / 压缩比 4），MRoPE 的三个数也没动。这是「架构定型」的最好证据。
- 参数与激活的口径差：card 的 3B vs [HB] 的 3.8B，差在 embedding 与输出头（补，附复算）。
- 官方分数（`refs/open-scores.md`，12 项全部转录）：对预览版六胜六负，**赢面输尖**——DeepSWE +3.1、HealthBench +12.6，但 FrontierCode −11.0、GPQA −4.8、AA-Briefcase −81 Elo；对上一代同代稠密 27B 十胜一平一负。评测设置官方没给，要注明。
- 和上一代旗舰的对照表（`refs/open-scores.md` §4，来自 [cfg38]）：3 : 1 的混合比例是上一代就定的，Qwen4 换的是那 1 层的内容、残差的形状、外挂的记忆和原生上下文。这张表适合放在第 7 篇开头或第 0 篇。
- MTP 的参数量按权重文件复算是 2.607B / 0.859B，card 的 4B / 2B 把共享的 embedding 与输出头也算进去了（`refs/checkpoint-audit.md` §2）。这正好和「激活 3B vs 3.8B」的口径差是**反过来**的，两处要一起讲。
- 许可与形态：Flash-Next 是 `qwen-community-1.0`，Qwen4-35B-A3B 是 Apache-2.0；HF 上 Qwen4 目前只有 35B-A3B 与它的 FP8 两个仓库，27B / Flash / Plus 没有。
- 推理生态：vLLM / SGLang 的 `qwen4` 镜像、MTP 投机解码的 `index_share_for_mtp_iteration`、`--qsa-indexer-dtype fp8_e4m3`、oMLX 把 PLE offload 到 SSD、llama.cpp 的 MTP draft。[HB] 的 H200 吞吐数字标明是 HF 自测。
- `reasoning_effort` 的四档（xhigh / high / low / off）与默认值在两档上的差别（Flash-Next 示例是 xhigh，Qwen4 默认 high）。
- 结尾留一个开放问题：官方 [GH4] 已经说开源档与 Qwen4-Max「shares the architecture and training techniques」，所以**结构同源**基本可定；真正不知道的是各项规模怎么放大（层数、专家数、n-gram 表、混合比例是否仍是 3 : 1）——**这部分不要猜**。

## 2. 和别的专栏的边界

- **背景知识归「大模型笔记」（series `llm`）**：delta rule 的推导（已在 K3）、Muon 的 NS 推导（已在 V4）、KV cache 每 token 字节（已在 llm）、MoE 路由与负载均衡（已在 V4 第 5 篇）、投机解码。本连载一句话带过并链接。
- **视觉塔归多模态专栏（series `mm`）**：两档的 `vision_config` 完全一样（27 层 / 1152 / patch 16 / 2×2 合并 / `deepstack_visual_indexes: []`），这些属于 Qwen 视觉谱系，放 `mm-landscape` 与 `mm-connector`，本连载只在总览里一句话提「视觉侧沿用 Qwen3.5 的形状」。
- **交叉引用的四篇**：K3 第 1/2 篇（delta rule）、K3 第 4 篇（AttnRes）、V4 第 2 篇（lightning indexer）、V4.1 第 4/5 篇（mHC、Engram）。写的时候按 `pubDate` 拼 `/YYYY/MM/DD/<文件名>/`，日期见 [`refs/sources.md`](refs/sources.md) 末表。

## 3. 动笔前要补的（2026-12-14 第二轮补完）

原来的六条里有四条已经关掉，下面标明怎么关的、剩下什么。

| # | 原问题 | 现状 |
|---|---|---|
| 1 | qwen.ai 的两篇 blog 正文抓不到 | **部分解决**。Flash-Next 那篇的主要口径由官方 README [GH4] 覆盖（125B / 51B / 6B、1M 上下文、1/9 训练成本、与 Max 同架构）。Max 那篇仍没抓到，但证据链补到四条（见 `refs/sources.md`），写的时候按「官方博客这么写、页面是前端渲染打不开」处理即可，不再是拦路的窟窿 |
| 2 | `score.png` 读不出分数 | **已解决**。图下下来读完，12 项分数转录在 `refs/open-scores.md`，附对预览版、对 27B、对 Inkling2 Mini 的差值 |
| 3 | FlashQLA 没核 | **已解决**。README、论文 arXiv:2611.32039 和仓库里的两份 benchmark 结果都核了（存在 `refs/code/benchmark_*_H200*.txt`），加速比口径与测法改写进 `refs/gdn-hybrid.md`（前向 1.7–3.1×、反向最高 4.4×，基线是 FLA Triton；表里的头数是 TP 后每卡的） |
| 4 | Canzona 论文没存 | **已解决**。arXiv:2602.06079，正文抽成 `refs/paper-2602.06079-canzona.txt`，要点写进 `refs/train-recipe.md`（1.57× 端到端、5.8× 优化器步，实验在 Qwen3 上） |
| 5 | MTP 参数量没复算 | **已解决**。读权重头算出 2.607B / 0.859B，card 的 4B / 2B 含共享 embedding 与输出头，见 `refs/checkpoint-audit.md` §2 |
| 6 | mm 的谱系快照停在 2026-10 | **不归本连载**，仍由 `mm-landscape` 负责。只有一条要转告：Flash-Next 的发布日期按官方 README 是 **2026-08-26**，mm 的时间线写的是 08-24 |

还剩下的：

1. **评测设置**：官方 12 项分数没写 `reasoning_effort` 档位、采样参数、是否多次平均。第 7 篇引分数时必须带上这一句。
2. **视觉塔的权重数值**：形状已经核过（333 个张量一一对应，只差 merger 最后一层投影的输出维，见 `refs/checkpoint-audit.md` §5.5），但没比对数值——那要下载两份 0.45B 的张量。本连载只在总览里一句话带过，到此为止够用。
