# 多模态笔记 PLAN §1 每篇要点：第 10 章 全景

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 10 章 全景

### mm-landscape（order 0｜B4｜P2）多模态模型的五个设计维度：2026-10 各家怎么选
前置：`mm-series-intro` 及各维度的主场（`mm-image-tokens`、`mm-image-cost`、`mm-connector`、`mm-mrope`、`mm-native-multimodal`、`mm-video-time`、`mm-thinker-talker`、`mm-unified-design-space`）｜站内相关：K3、V4.1 连载｜并入：VE#5｜survey：landscape-2026 §1、§4、§8；vision-encoder §1.5、篇 F
- 全专栏收尾的谱系篇（移植自 case-anchored）。文件名不带年份，快照日期写在标题和第一段，以后更新时 URL 不变。2025H2–2026 的新进展放在这里，不再全压在入口篇上。
- 按 overview.md 写：模型谱系流程图（Qwen2.5-VL → Qwen3-VL → Qwen3.5 / 3.8；InternVL3.5；Kimi K2.5 → K3；GLM-4.1V → 4.5V → 5V-Turbo → 5.3-Flash；DeepSeek-V4.1；Gemma 4；Qwen3-Omni → 3.5-Omni；BAGEL → Emu3.5），每条边标「加了什么」，节点可点到 h2。
- 五个设计维度各占一个 h2，每节回答同一组问题：主流选什么、分歧在哪、对 token / FLOPs 账的影响、代表模型、机制在哪篇讲。
- 编码器维度（VE#5 的主场，从 encoder-blind-spots 移来）：三派（沿用 SigLIP2-So400m 形状、自研从零训、无编码器）；五条初始化路线（直接用对比编码器 / 对比初始化后续训 / MIM → 对比 / 从零 NTP / 用 LLM 权重初始化，如 Penguin-VL、DeepSeek-OCR 2）；规模多数在 0.3–0.7B 且与 LLM 规模脱钩，例外有 InternViT-6B（InternVL3.5-38B / 241B）、Mage-ViT 4B、Step 系 PE ViT（1.8B 以上；Step3 约 4.3B 待核实），缺受控实验。
- 连接器维度：ℓ 从 28 px 到 64 px，ℓ 越大 LLM 越省、ViT 算力占比越高（R 的数值引用 `mm-image-cost`）。LLM 侧位置编码维度：M-RoPE 族（Qwen、GLM-4.xV、Keye）；1D 或无 RoPE：DeepSeek-V4.1、K2.5 用 1D（K2.5 带 YaRN），K3、GLM-5.3-Flash 的 MLA 不加旋转（config 可见）；线性注意力混合主干只在部分层有 RoPE（机制链 `mm-mrope` 末节）。时间编码维度：视频时间多数改用文本时间戳，Qwen3.5-Omni 是文本时间戳与 TMRoPE 叠加。输出端维度：只出文本 / 出语音（Thinker–Talker 定型）/ 出图（三条路未收敛）。
- 只在 config 和代码里可见的变化（Qwen3.5 清空 DeepStack、partial rotary [11,11,10]；GLM-5.3-Flash、MiMo-V2.5、Step-3.7-Flash、MiniMax-M3 只有 config，参数量来自二手报道）只写「config / 代码可见」，不写原因，数字链 `mm-mrope` 与 `mm-fusion-entry`。本篇不吸收 model-case：Qwen 各代的叙事归卫星连载，这里只做横向定位并链接。
- 末尾讲主流框架怎么表达：transformers 的 processor + model 拆分、vLLM 的多模态 processor 接口；最后一张五个维度的总表，加一列「端侧档」（MiniCPM-V 4.6、MiniCPM-o 4.5、Gemma 4 小档：编码器参数、LLM 参数、R，数字链 `mm-image-cost`）。
