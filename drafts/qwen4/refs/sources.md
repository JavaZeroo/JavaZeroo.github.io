# Qwen3.8-Flash-Next / Qwen4 一手资料清单（2026-12-14 取）

本连载所有数字的出处。缩写在各篇笔记里复用。引用前按「怎么核」那一列重新对一次，HF 上的 config 和 model card 会被改。

| 缩写 | 资料 | 版本 / 日期 | 本地路径 | 怎么核 |
|---|---|---|---|---|
| [P] | Qwen Team, *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* | arXiv:2608.30320v1，页眉日期 2026-09-01，arXiv 戳 2026-08-31 | `paper-2608.30320.txt`（pypdf 抽的 28 页正文） | <https://arxiv.org/abs/2608.30320>。GitHub 上还有一份 `QwenLM/Qwen3.8-Flash-Next/tech_report.pdf`，页眉日期 2026-08-26，正文首页逐字相同、md5 不同，当同一篇的早一版 |
| [CF] | Qwen3.8-Flash-Next model card | HF 仓库 2026-12-14 取 | `cards/card-qwen3.8-flash-next.md` | <https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/README.md>。license `qwen-community-1.0`，不是 Apache |
| [C4] | Qwen4-35B-A3B model card | HF 仓库 2026-12-14 取，卡内注明 2026/12/07 换过 MTP 模块（主干权重未动） | `cards/card-qwen4-35b-a3b.md` | <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README.md>。license apache-2.0 |
| [HB] | Hugging Face blog *Welcome Qwen 4: Cutting-edge intelligence on-device* | 2026-12-04 | `cards/hf-blog-welcome-qwen4.md` | <https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md>。HF 员工与 Qwen 团队合写，架构段的措辞和 model card 不完全一致（见 `arch-overview.md` §4） |
| [cfg] | 两档的 `config.json` | 2026-12-14 取 | `configs/Qwen_Qwen3.8-Flash-Next.json`、`configs/Qwen_Qwen4-35B-A3B.json` | `https://huggingface.co/<repo>/raw/main/config.json` |
| [T] | transformers 实现 | `main` 分支 2026-12-14 取 | `code/modeling_qwen4_exp.py`、`code/modular_qwen4_moe.py`、`code/configuration_qwen4_moe.py` | `huggingface/transformers` 的 `src/transformers/models/qwen4_exp/`（Flash-Next，`model_type: qwen4_exp`）与 `qwen4_moe/`（Qwen4，`model_type: qwen4_moe`）。`qwen4_moe` 的 modular 直接继承 `qwen4_exp`，两档共用一套算子 |

## 没拿到的

- **qwen.ai 的两篇 blog 正文**：`qwen.ai/blog?id=qwen3.8-flash-next` 和 `?id=qwen4-max` 都是前端渲染，curl 和 WebFetch 只拿到 `<title>`（90 KB HTML 里 grep 不到 `2.4T`、`Gated DeltaNet` 等任何正文词）。引用 blog 的说法前要人工打开页面核对。
- **Qwen4 的技术报告**：没有。[C4] 只引 [P]，说 Qwen4 「built on the same architecture and training techniques」。
- **Qwen4-Max 的结构数字**（2.4T 总参 / 71B 激活 / 328B n-gram / 1M 上下文，2026-11-16 发布、只有云端 API）：全部来自搜索引擎转述的 qwen.ai blog 与第三方博客，**没有一手页面佐证**，写进文章前必须人工核。Wikipedia 另有一个「Qwen3.8-Max，2.4T，约 95B 激活」的说法，与 71B 冲突。
- **官方 benchmark 表**：[C4] 的分数是一张 `score.png`，读不出数字；[CF] 的分数在 model card 的 HTML 表里，可读（见 `arch-overview.md` §5）。
- **Qwen4 的其他开源档**：HF 上 `Qwen` 组织里 Qwen4 只有 `Qwen4-35B-A3B` 与 `Qwen4-35B-A3B-FP8` 两个仓库（均为 Image-Text-to-Text）。`Qwen/Qwen4-27B`、`Qwen/Qwen4-35B-A3B-Instruct` 的 `config.json` 返回 401，即不存在或未公开。第三方账号下的 Qwen4-27B 仓库是占位。

## 相关前作（站内已写，本连载只引用）

| 机制 | 站内文章 | 关系 |
|---|---|---|
| delta rule 与 chunkwise 并行 | [Kimi K3 第 1、2 篇](/2026/09/05/kimi-k3-01-kda-recurrence/) | GDN 的递推与 KDA 同源，本连载不重推 |
| AttnRes | [Kimi K3 第 4 篇](/2026/09/05/kimi-k3-04-attnres/) | [P Tab. 6] 拿 GR 和 AttnRes 对比 |
| lightning indexer / DSA | [DeepSeek-V4 第 2 篇](/2026/09/05/deepseek-v4-02-lightning-indexer/) | QSA 的出发点就是 DSA 的 indexer 仍是 $O(n^2)$ |
| mHC（双随机约束的 hyper-connections） | [DeepSeek-V4.1 第 4 篇](/2026/10/02/deepseek-v41-04-single-pass-mhc/) | GR 与 mHC 是同族，差别在把表达力花在哪 |
| Engram（n-gram 查表记忆） | [DeepSeek-V4.1 第 5 篇](/2026/10/02/deepseek-v41-05-engram/) | [P §2.3] 直接引 Engram；Qwen 的 n-gram 层是另一套哈希与门控 |
| Muon | [DeepSeek-V4 第 6 篇](/2026/09/05/deepseek-v4-06-muon/) | Newton–Schulz 与正交化的推导不重写 |
| KV cache 的每 token 字节 | [大模型笔记：注意力与 KV cache](/2026/10/22/llm-attention-kv-cache/) | 算缓存账时引用 |
