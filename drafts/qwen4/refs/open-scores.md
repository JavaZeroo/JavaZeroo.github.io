# Qwen4-35B-A3B 的官方分数与官方口径（2026-12-14 核）

> 之前这块是空的：[C4] 的分数是一张 `score.png`，文本里读不出来。这次把图下下来读完了，12 张子图的数字全部转录在下面。
> 图地址 <https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png>（5400×3600，1.9 MB，model card 与 `QwenLM/Qwen4` 的 README 都引用它）。本仓库不存这张图，数字转录在此。

## 0. 一句话

同一张图里 Qwen4-35B-A3B 和预览版 Qwen3.8-Flash-Next **六胜六负**：赢在工程、办公、医疗、图表、视频，输在最难的编码与研究生级推理（FrontierCode −11.0、GPQA −4.8、AA-Briefcase −81 Elo）。对上一代同体量的稠密 27B 则是十胜一平一负。

## 1. 转录（粗体是官方在图里加粗的那一列）

| Benchmark | 考什么 | **Qwen4-35B-A3B** | Qwen3.8-Flash-Next | Qwen3.8-27B | Inkling2 Mini |
|---|---|---|---|---|---|
| DeepSWE v1.1 | Software Engineering | **61.8** | 58.7 | 42.2 | 48.2 |
| Terminal Bench 4.1 | Terminal Agent | **21.2** | 24.2 | 5.6 | 5.6 |
| FrontierCode-AA 2.0 | Software Engineering | **16.1** | 27.1 | 14.9 | 15.1 |
| NL2Repo | Repository Development | **51.7** | 48.1 | 42.3 | 41.8 |
| Work360 | Professional Work | **42.9** | 43.7 | 37.1 | 30.4 |
| APEX Agents v1.1 | Professional Agent Tasks | **59.0** | 61.0 | 47.5 | 50.9 |
| AA-Briefcase v1.1（Elo） | Professional Work | **1486** | 1567 | 1391 | 1263 |
| AutomationBench-AA | Task Automation | **57.9** | 55.9 | 48.2 | 41.8 |
| HealthBench Professional | Healthcare Reasoning | **47.4** | 34.8 | 29.8 | 45.7 |
| GPQA | Graduate-Level Reasoning | **86.9** | 91.7 | 89.2 | 86.9 |
| Chartography | Chart Understanding | **27.8** | 24.6 | 27.8 | 22.1 |
| VideoIndex | Video Understanding | **52.9** | 51.4 | 51.9 | 44.0 |

图里只有柱子和数字，没有评测设置（`reasoning_effort` 档位、采样参数、是否多次平均都没写）。引用时要带这一句。

## 2. 三条可以直接用的对比（补：差值是我算的）

- **对预览版（125B-A6B → 35B-A3B，主干 1/3.6、激活 1/2）**：赢 DeepSWE +3.1、NL2Repo +3.6、AutomationBench +2.0、Chartography +3.2、VideoIndex +1.5、HealthBench +12.6；输 FrontierCode −11.0、GPQA −4.8、Terminal Bench −3.0、APEX −2.0、Work360 −0.8、AA-Briefcase −81 Elo。**赢的是面，输的是尖**：越难、越长链条的任务差得越多。HealthBench 那一项差 12.6 分，大得不像参数量能解释的，更像后训练数据的差别（补）。
- **对上一代同代稠密 27B**：十胜一平一负（只输 GPQA 2.3 分，Chartography 打平）。激活参数 3B 对 27B。
- **对 Inkling2 Mini**：十一胜一平（GPQA 持平）。

## 3. 官方 README 里的口径（[GH4]）

`QwenLM/Qwen4` 的 README 是能直接抓到的一手页面（qwen.ai 的 blog 抓不到），几句话值得原样记下：

- 「The Qwen4 open model series **shares the architecture and training techniques of Qwen4-Max**」——官方自己把开源档和 Max 放在同一套架构下。第 7 篇结尾那个开放问题（Max 是不是同构放大）因此有了官方答案的一半：架构同源，但各项规模仍无一手数字。
- 原生上下文 **1,000,000 token**，理由写的是「混合线性注意力 + 稀疏注意力 + 大幅缩小的 cache」。
- n-gram embedding 的定位：「scale model capacity with very little extra computation；the embedding table can be offloaded to host memory and overlapped with model computation through asynchronous prefetching」——和 [P §2.3] 的说法一致。
- Flash-Next 的官方口径是「**125B** 主干 + 额外 **51B** n-gram embedding，每 token 激活 **6B**」。这里的 6B 不含词表 embedding 与输出头（我的复算是 5.73B，见 `arch-overview.md` §2）。
- 「training takes only about **1/9** as much」——相对 Qwen3.7-Plus 的训练成本，和 [P Tab. 11] 脚注的 1/9 FLOPs 对得上。
- 时间线：2026-08-26 发 Qwen3.8-Flash-Next 的 blog，2026-12-04 放 Qwen4-35B-A3B 的权重。注意 `drafts/mm/survey/landscape-2026.md` 的时间线写的是 08-24，以官方 README 的 08-26 为准。
- Flash-Next 的定位类比：它对 Qwen4 的作用等于 Qwen3-Next 对 Qwen3.5——先放架构、后面整代都建在上面。

## 4. 上一代旗舰做对照（[cfg38]）

`Qwen/Qwen3.8-2.4T-A95B` 的 config 是公开的，拿它当「Qwen4 之前的旗舰长什么样」：

| 字段 | Qwen3.8-2.4T-A95B | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|---|
| `model_type` | `qwen3_5_moe_text` | `qwen4_exp` | `qwen4_moe` |
| 层数 / 宽度 | 92 / 8192 | 48 / 2560 | 40 / 2048 |
| 专家 | 512 选 10 | 512 选 10 | 256 选 8 |
| 混合比例 | 3 : 1（`full_attention_interval: 4`） | 3 : 1 | 3 : 1 |
| 全局层是什么 | **全注意力**（带输出门） | **QSA**（压缩 + indexer） | QSA |
| 残差 | pre-norm | GR（4 路） | GR（4 路） |
| n-gram 表 | 无 | 51.2B | 20.5B |
| 原生上下文 | 262,144 | 262,144 | 1,048,576 |

这张表是第 0 篇和第 7 篇最省事的「改了什么」：**3 : 1 的 GDN 混合比例是上一代就定下的，Qwen4 换掉的是那 1 层的内容（全注意力 → QSA）、残差的形状（pre-norm → GR）、外挂的记忆（无 → n-gram），以及把原生上下文从 256K 推到 1M。** Qwen4-Max 被报道的「激活从 95B 降到 71B」里的 95B，正是这一档的 A95B。
