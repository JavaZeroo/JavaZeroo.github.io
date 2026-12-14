# 直接读权重：MTP、n-gram 表、GR 的真实张量形状（2026-12-14 核）

> 前面几篇笔记的数字来自 [P]、[cfg] 和 [T]。这篇换一条路：**不下载权重，只读 HF 仓库里 safetensors 文件的头**，把张量名和形状拿出来对账。
> 好处是它比 model card 和论文都硬——权重文件里写的是模型实际有什么。

## 0. 一句话

MTP 模块实际是 **2.607B（Flash-Next）/ 0.859B（Qwen4）**，不是 card 上的 4B / 2B；差额恰好等于词表 embedding 加输出头，说明 card 把这两份共享权重算进了 MTP 那一栏（补）。n-gram 表的形状 **128 片 × [2,500,012, 160]** 与 **128 片 × [1,250,028, 128]**，合计 51.20B / 20.48B，与 card 的 51B / 20B 对上。

## 1. 方法：读 safetensors 的头

每个 `.safetensors` 文件开头 8 字节是小端 `uint64`，表示紧随其后的 JSON 头长度；JSON 头里每个张量都有 `dtype`、`shape` 和 `data_offsets`。所以只要两个 HTTP Range 请求就能拿到一个分片里所有张量的形状，不必下载 113 GB 的权重。

```python
# 取某个前缀的全部张量形状：python3 hdr.py Qwen/Qwen4-35B-A3B mtp
idx  = GET f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json"
shards = {v for k, v in idx["weight_map"].items() if k.startswith(prefix)}
n    = struct.unpack("<Q", GET(url, Range="bytes=0-7"))[0]
head = json.loads(GET(url, Range=f"bytes=8-{8+n-1}"))
```

两档的 `model.safetensors.index.json` 另给了 `metadata.total_size`：Flash-Next **360.0 GB**、Qwen4-35B-A3B **113.6 GB**，BF16 下即 180.0B / 56.8B 参数。拿下面各项相加：125.4 + 51.2 + 2.61 = 179.2B，34.9 + 20.5 + 0.86 = 56.2B，差额 0.6–0.8B，与视觉塔的规模相当（补：没有逐张量核视觉塔）。

## 2. MTP：一层 QSA + 一层 MoE，不带自己的 embedding

`mtp.*` 一共 31 个张量，两档结构完全一样。按作用分组（数字是 Qwen4-35B-A3B）：

| 组 | 张量 | 形状 | 参数 |
|---|---|---|---|
| 入口 | `pre_fc_norm_embedding`、`pre_fc_norm_hidden`、`fc_embedding`、`fc_hidden` | `[2048]`、`[8192]`、`[2048, 2048]` ×2 | 8.4M |
| 注意力 | `self_attn.{q,k,v,o}_proj` + `q_norm`/`k_norm` | `q [8192, 2048]`、`k/v [512, 2048]`、`o [2048, 4096]` | 27.3M |
| indexer | `self_attn.indexer.index_qk_proj` + 两个 layernorm | `[640, 2048]` | 1.3M |
| MoE | `experts.gate_up_proj`、`experts.down_proj`、`gate`、`shared_expert.*` | `[256, 1024, 2048]`、`[256, 2048, 512]` | 808.5M |
| GR | `attn_hyper_connection.*`、`mlp_hyper_connection.*`、`hyper_connection_mixer.*` | `input_mix_weight_down [256, 8192]`、`up [8192, 256]`、`block_inject_weight [4, 8192]` | 12.6M |
| 合计 | 31 个 | | **0.8586B** |

Flash-Next 同构，合计 **2.6072B**（MoE 占 2.52B）。

三件能直接读出来的事：

1. **MTP 这一层是 QSA 层，不是 GDN 层**：它有 `self_attn` 和 `indexer`，没有 `linear_attn`。这和 [P §2.1.2] 说 MTP 复用主干 QSA 的 top-k 下标（`index_share_for_mtp_iteration`）对得上——要复用下标，这一层本身就得是同一种注意力。
2. **没有 `mtp.embed_tokens`、没有 `mtp.lm_head`**：输入 embedding 和输出头与主干共享，MTP 只多一个「把 embedding 和上一层 hidden 各自归一化后分别线性投影再相加」的入口（`fc_embedding` + `fc_hidden`，两个 $d\times d$，而不是一个 $2d\times d$）。
3. **口径（补）**：card 写 Flash-Next 多 4B MTP、Qwen4 多 2B MTP，而模块本体是 2.607B / 0.859B。差额 1.271B / 1.017B 正好等于 $2\times V\times d$（$V=248{,}320$），即词表 embedding 加输出头各一份。所以 card 的 MTP 那一栏应是「MTP 模块 + 它要用到的共享 embedding 与输出头」。注意这和 card 写激活参数时的口径相反——那边的 3B 不含 embedding 与输出头，[HB] 的 3.8B 才含（见 `arch-overview.md` §4）。同一张卡里两种口径，引用时要分别说明。

## 3. n-gram 表：按行切 128 片

| | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| 分片张量 | `…ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | 同 |
| 每片形状 | `[2500012, 160]` | `[1250028, 128]` |
| 合计行数 | 320,001,536 | 160,003,584 |
| 合计参数 | 128 × 2,500,012 × 160 = **51.200B** | 128 × 1,250,028 × 128 = **20.480B** |
| card 的说法 | 51B | 20B |

对上了 [T] 里的三个字段：`ngram_heads = (ngram_size - 1) * heads_per_ngram = (3-1) × 8 = 16` 个头，每头维度 `ple_embed_dim / 16` = 160 / 128，每头行数取 `ngram_vocab_size_base`（2000 万 / 1000 万）之后的第 $i$ 个质数；16 个头的行数相加再补齐到 `make_ngram_vocab_size_divisible_by` 的倍数，最后按 `split_ngram_parts: 128` 均分成 128 片。160,003,584 / 16 = 10,000,224 行/头，正是 1000 万出头。

切分方向也核实了：分片切的是**行**（dim 0），这解释了 `base_model_tp_plan` 为什么注明张量并行要按 dim 1 切——两种切法必须错开（见 `ngram-ple.md`）。

张量名里的层号是 `model.language_model.layers.1.ple.*`，零基的 1 即第 2 层，`ple_layer_ids: [2]` 是一基。这条之前只能从代码推，现在权重文件里直接写着。

## 4. GR：读写门的形状

MTP 那一层的 GR 张量（主干同构，只是维度随层宽变）：

| 张量 | 形状（Qwen4 / Flash-Next） | 读法 |
|---|---|---|
| `input_mix_weight_down.weight` | `[256, 8192]` / `[320, 10240]` | 从**加宽后的**残差（$4d$）降到低秩 $r$ = `hc_lowrank` |
| `input_mix_weight_up.weight` | `[8192, 256]` / `[10240, 320]` | 再升回 $4d$，得到逐通道的读门 |
| `hc_norm.weight` | `[8192]` / `[10240]` | GatedNorm，作用在 $4d$ 上 |
| `block_inject_weight.weight` | `[4, 8192]` / `[4, 10240]` | 写门：每条支路一个标量，由 $4d$ 的残差算出 |

两点确认：读门确实是**低秩但逐通道**（$4d \to r \to 4d$），写门确实是**每支路一个标量**（第一维就是 4）；`hyper_connection_mixer` 是一个独立模块，主干在 LM head 前有一份、MTP 入口也有一份。

## 5. 顺带核到的：注意力带输出门

`self_attn.q_proj` 的输出维是 `8192 = 16 × 256 × 2`（Flash-Next 是 `12288 = 24 × 256 × 2`），而 `o_proj` 的输入维只有 `4096 = 16 × 256`。多出来的一半是**输出门**：`config` 里的 `attn_output_gate: true`，q 投影一次算出 query 和门。Qwen3.8-2.4T-A95B 的 config 里同样有 `attn_output_gate`，这是 Qwen3-Next 以来一直带着的设计，不是 Qwen4 新加的。

## 5.5 视觉塔：两档只差最后一层投影

按同样的办法读 `model.visual.*`：两档各 **333 个张量，名字完全一一对应**，只有两个形状不同——

| 张量 | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| `visual.merger.linear_fc2.weight` | `[2048, 4608]` | `[2560, 4608]` |
| `visual.merger.linear_fc2.bias` | `[2048]` | `[2560]` |

2048 和 2560 就是各自语言侧的 `hidden_size`，4608 = 1152 × 4（2×2 合并后的维度）。塔本身（27 个 block、1152 宽、qkv `[3456, 1152]`、FFN `[4304, 1152]`）两档逐项一致，参数 0.4466B / 0.4489B，差的 2.3M 正是那一层投影。

所以「视觉塔沿用同一座」现在是**形状层面核实过**的，不再只是 config 字段相同的推断。还没做的是比对权重数值——那要真的下载两份 0.45B 的张量。

## 6. 复现

`code/mtp-tensor-shapes.txt` 存了两档 MTP 的完整张量清单（31 × 2 行，含 dtype 与形状）。重新跑一遍只需要 index.json 加每个分片两次 Range 请求。
