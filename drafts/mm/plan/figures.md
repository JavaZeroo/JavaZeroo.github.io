# 多模态笔记 PLAN §4 图的方案

> 总表与索引见 [`../PLAN.md`](../PLAN.md)。节号沿用 PLAN 全文的编号，正文里的「§x.y」照旧可查。

## 4. 图的方案

组件目录 `src/components/mm/`；共用图元仍在 `src/components/figures/`。约定按 skill post-figures：手绘 SVG、站点字体、CSS 变量配色；流程图一律用 `figures/FlowDiagram`；公式标签用 `SvgTex`；不用 mermaid，不用 `<foreignObject>`（Safari 漂移）；用 innerHTML 动态生成 SVG 的交互组件写 `<style is:global>`；每张图给 `label` 与 `caption`，`viewBox` 配 `minWidth`；交互只做「拖一个参数看一个问题的答案」。组件和引用它的文章一起提交，提交前 `git status` 核对 `src/components/mm/`。图里的标签按 §0.5 的术语表写。

### 4.1 跨篇复用的图元

| 组件 | 表达什么 | 主要 props | 用在 | 随哪批提交 |
|---|---|---|---|---|
| `MmPipeline` | 专栏总图：像素 / 帧 / 波形 → 编码器 → 连接器 → LLM → 文本 / 坐标 / 语音码本 / 图像 latent / 动作 → 服务；方块可点击跳文章 | `highlight`、`caption`；`LINKS` 表未写的篇为 `null` | 入口篇全图；每章第一篇高亮本章的段 | B1 |
| `ConfigCard` | 本篇用到的 config 字段与数值，每个字段标「config 可见 / 只在代码里可见 / 我算的」 | `model`、`fields[{key, value, source}]` | image-tokens、image-cost、audio-tokens、omni-latency | B1 |
| `TokenRuler` | ℓ 尺子：各模型每 token 像素边长与 1080p token 数 | `models` | image-tokens；landscape 复用 | B1 |
| `TokenCalc` | 交互计算器：分辨率（视频档再加时长、fps）× 模型 → token 数 | `mode: image \| video` | image-tokens、video-tokens | B1（视频档 B2） |
| `CostStack` | 单图成本堆叠柱：ViT 线性项、注意力项、LLM prefill、KV；可调分辨率与 LLM 规模，带端侧档 | `models` | image-cost；epd 静态复用 | B1 |
| `PlaceholderExpand` | 一条消息 → 模板字符串 → 展开后的 input_ids → 回填后的 inputs_embeds，多图时标图序号 | `images`、`video` | input-sequence；vllm-media-path 静态复用 | B1 |
| `AttnMaskGrid` | 通用注意力掩码网格：块对角打包、因果 + 图内双向、分块掩码、message tree 分支 | `segments`、`rule` | native-resolution-vit、sequence-loss-packing、speech-detokenize、visual-text-compression（OCR 2）、diffusion-in-llm（三家并排）、vla-actions（π0） | B1 |
| `FreqBands` | 频率槽按轴归属的条带图，可标最大相对旋转角或最慢波长，可标「只在部分层生效」 | `sections`、`interleaved`、`axis`、`layerFraction` | native-resolution-vit（2D）、mrope、video-time（时间轴）、dit | B1 |
| `PosIdGrid` | 文本–图–文本（及多图）的三行位置号网格 | `layout` | mrope；video-time 复用 | B1 |
| `LossMaskStrip` | 一条 packed 序列的色块与 label 行 | `segments` | sequence-loss-packing、thinking-with-images（观察 token） | B1 |
| `CodebookGrid` | T × K 网格上的生成顺序（flatten / parallel / delay / coarse-first / depth），可显示多条流与延迟 τ | `pattern`、`streams`、`tau` | multicodebook-generation、full-duplex（Moshi 17 条流）；ar-image-gen 的尺度金字塔可借用 | B1 |
| `QuantGeometry` | VQ 最近邻 / FSQ 网格 / LFQ 超立方体顶点 / IBQ softmax 的几何对照 | `kinds` | rvq-codec（VQ、FSQ）、gen-tokenizer（四种） | B1 |
| `RateLadder` | 帧率梯子：波形 → log-mel → conv → pool → adapter，及各模型输入 / 输出帧率；含 USM 与原始波形投影两行 | `models` | audio-tokens、text-speech-timeline | B1 |
| `DepDag` | 专栏依赖 DAG，按阅读路径分色高亮；只读「前置」列，一小时速览不上色 | `path` | series-intro | B1 |
| `LatencyWaterfall` | 首包延迟分段瀑布 / 时间线，可切并发数 | `models`、`concurrency` | omni-latency（单路）、omni-serving（并发 1 / 4 / 6）、full-duplex（反应延迟） | B2 |
| `MediaPath` | vLLM 请求链路：API server → scheduler 两个预算 → worker 的 ViT、encoder cache、LLM chunk | — | vllm-media-path | B2 |
| `PoolMatch` | EPD 三池容量匹配；拖每请求图片数看 E 池利用率 | `perRequestImages` | epd | B2 |
| `TrajBudget` | 多轮轨迹的上下文增长与截断点 | `perStepTokens`、`limit` | gui-agent-step、thinking-with-images | B3 |
| `BoxTokens` | 同一个框在七种写法下的 token 序列 | — | coordinates | B3 |
| `CoordMap` | 原图 → smart_resize 后的图 → 0–1000 网格的坐标换算，拖 max_pixels | `maxPixels` | coordinates；gui-agent-step 复用 | B3 |
| `P0Curve` | 零优势概率 $P_0(p,G)$ 曲线族与各家过滤窗口色带，G 可调 | `G` | rl-question-filtering | B3 |
| `LptDemo` | LPT 贪心 vs 随机分配下的最慢卡 | — | load-balance | B3 |

站内已有、直接复用的：`figures/FlowDiagram`（所有谱系流程图）、`k3/PpTimeline`（encoder-placement 的「塞进气泡」视图）、`k3/VisionPath` 与 `v41/VisionPath41`（connector、image-tokens 对照时只链接，不复制）、`llm/CpRing`（video-gen 的 2D CP 可借用）。

### 4.2 谱系流程图（全部用 FlowDiagram，边上标「加了什么」，节点可点到 h2）

`mm-training-stages`（阶段演化）、`mm-doc-parsing`（两条路）、`mm-thinking-with-images`（复现谱系）、`mm-rl-recipes`（配方要素，时期用颜色区分）、`mm-gui-agent-training`（GUI agent 配方）、`mm-thinker-talker`（五种形态）、`mm-encoder-placement`（训练系统 2024–2026）、`mm-unified-design-space`（2023–2026 统一模型）、`mm-landscape`（模型谱系）、`mm-connector`（连接器谱系）。

### 4.3 每篇主图

每篇的主图已列在 §0.2 总表的「主要图」一列与 §1 各篇最后一条。几条不在共用图元里、需要单独画的：
- 第 1 章：B×B logit 矩阵与 chunked 轮转（contrastive-encoder）；四原因 × 补法对照（encoder-blind-spots）。
- 第 2 章：三种融合位置并排 + FLOPs / KV 随 $N_v$ 的交互曲线（fusion-entry）；四种「原生」并排方块图（native-multimodal）；多图交错序列图（input-sequence）。
- 第 3 章：N^{1−α} 曲线与梯度份额堆叠条（loss-normalization）；评分流水线误差来源图（vlm-eval）；分域幂律双直线（vlm-data）。
- 第 4 章：压缩位置图（visual-token-compression）；离线 vs 流式序列形态（long-streaming-video）。
- 第 5 章：每页存储账条形图与 MaxSim 打分示意（visual-retrieval）。
- 第 6 章：视觉 token 注意力占比衰减曲线（rl-cot-less-seeing）；IoU / GIoU / 阈值奖励曲线（rl-visual-rewards）；偏好对构造对照与 POPE yes 比例条形图（hallucination）。rl-recipes 不再画 PPO clip vs log-ratio 掩码的梯度区域图（属于文本 RL 算法）。
- 第 7 章：L0–L3 层级图（full-duplex）；Thinker → Talker 数据流，不写具体层号（thinker-talker）；五种排法的 token 排布（text-speech-timeline）；模态配比堆叠条与码本损失权重条（speech-lm-training）。
- 第 8 章：四种编码器布局的时间线（encoder-placement）；三级流水线拓扑（omni-serving）。
- 第 9 章：ε / x / v 向量关系与 shift 曲线（diffusion-basics）；三种文本注入块图与参考图三条路（dit）；串行步数 × 每步工作量散点（ar-image-gen，diffusion-in-llm 补一个点）；ODE vs SDE 轨迹（flow-grpo）；设计空间网格（unified-design-space）。
