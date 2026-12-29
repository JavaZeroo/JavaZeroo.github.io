# TorchTitan 专栏审稿记录

2026-12-30 通过 agy 逐篇提交正文和直接引用的 Astro 图表组件源码。Carbon 复核语法、语句衔接、用词和缩写、推导、图表数量、图文对应及可读性。编辑按意见修订后再次提交，终稿模型为 `gemini-4-carbon-low`。目录导语记为 00。浏览器布局检查单独使用 Playwright。

审阅次数只统计有明确判定且未超时的报告。摘要按 UTF-8 对正文与组件计算 SHA-256。组件按去重后的相对导入路径排序，每项依次追加换行、文件名、换行和组件全文。可据此检查后续修改是否发生在审稿之后。

| 稿件 | 审阅次数 | 终稿 | 送审内容 SHA-256 |
|---|---:|---|---|
| [00](../../src/content/series/torchtitan.md) | 2 | PASS | `1ab1ad91f23855719df653c75835767f3c6ee3bd9cb59d1142253575190538c9` |
| [01](../../src/content/posts/torchtitan-01-override-and-transform.mdx) | 6 | PASS | `2fde0e1d374bbae2212bc32f549a018c4ccaa5bd2fb01b4d2fec1829d33a8aba` |
| [02](../../src/content/posts/torchtitan-02-config-and-recipes.mdx) | 3 | PASS | `5d4ce2366b604812c779ad88b015061e4c4ccf766cdd51cceafb1f38ae83f3a3` |
| [03](../../src/content/posts/torchtitan-03-training-engine.mdx) | 3 | PASS | `0a4b95f9ac8480e98995ec7c005e319a5fd742aaec073e0677230ed159925abb` |
| [04](../../src/content/posts/torchtitan-04-module-and-sharding.mdx) | 3 | PASS | `321d8d54593fb7b9da8abd63c1792cb2d1a443604442fc209fe0ffc8b1b1ae12` |
| [05](../../src/content/posts/torchtitan-05-mesh-tp-sp.mdx) | 2 | PASS | `95fc644ed38160fe4660dd435d9178ca587863a150f3131fb4207f8a89138065` |
| [06](../../src/content/posts/torchtitan-06-context-parallel.mdx) | 3 | PASS | `19b0bfec5f7c8f07fb7d9981ce64a38d90dcafdc5f70f2aea7e5fb629898cadd` |
| [07](../../src/content/posts/torchtitan-07-pipeline-parallel.mdx) | 2 | PASS | `a4bbddb56a669fe70d0f922009504ec76781a91e98c0343dfa381e6802bd68ca` |
| [08](../../src/content/posts/torchtitan-08-expert-parallel.mdx) | 2 | PASS | `443bda05b2d6a46286bf399fd0038bd35f9ca41b0566ef4c23abe5dd4b9dafa0` |
| [09](../../src/content/posts/torchtitan-09-fsdp-storage.mdx) | 2 | PASS | `847b4912c7a7cc513a5bea82e224921104ed04e329cdac8aa82e690c4321a920` |
| [10](../../src/content/posts/torchtitan-10-flex-shard.mdx) | 3 | PASS | `20b8d2a0bfe07278ae8565d9166c2575043653873056b80bd3baaca34dcd4368` |
| [11](../../src/content/posts/torchtitan-11-remat-and-loss.mdx) | 3 | PASS | `5563f455d296e8192750f3cd6081567c2b096cbee594387d2156067abc9579da` |
| [12](../../src/content/posts/torchtitan-12-compile-and-graphs.mdx) | 2 | PASS | `9b35f3aafc26aa25216f406f6e05d9d315b9d03567b1f16142ac0e5d1b3fbd66` |
| [13](../../src/content/posts/torchtitan-13-low-precision.mdx) | 2 | PASS | `bda383f4d4a60f4779d1c162c74ea507e81e0ac2725bb857297e0cfbbc47c919` |
| [14](../../src/content/posts/torchtitan-14-grain-packing.mdx) | 3 | PASS | `66fcd1219a662bb7a8530ea69f17041411aa97687772bc1cb330ea5d2a353da9` |
| [15](../../src/content/posts/torchtitan-15-optimizers.mdx) | 2 | PASS | `8b7e533def7e5367d9d8fd45b91cdc9dbd0e0ddb5c2e54b1cfccaefaeaee5b8a` |
| [16](../../src/content/posts/torchtitan-16-checkpoint.mdx) | 3 | PASS | `0f2eb9e2379d103536c98770dfbd3f5dcf39d794b4762528bf2b98384ee97e7d` |
| [17](../../src/content/posts/torchtitan-17-observability.mdx) | 3 | PASS | `40930953fa2bfdcb8c58fb54a013235aded25494b5a3cb9904818fb4a9195d00` |
| [18](../../src/content/posts/torchtitan-18-titanrl-controller.mdx) | 3 | PASS | `bfa8a113cda500cc347e857f4a036f3656721943b3916b4f298ec562784375f0` |
| [19](../../src/content/posts/torchtitan-19-titanrl-generation.mdx) | 2 | PASS | `6b837dd81660c580c83487cad085dc64eac51b069c29f4588d2e137b9e79e350` |
| [20](../../src/content/posts/torchtitan-20-titanrl-loss.mdx) | 3 | PASS | `f4f0829862c735781821fea8a03aa83c3cb268026d4ca43cfb902b50aefbd1f5` |
| [21](../../src/content/posts/torchtitan-21-titanrl-sync.mdx) | 2 | PASS | `d24eb924923302a2993bd3c9fc15a95087a8fba2ece79c9de5060a5b4729c5a1` |
| [22](../../src/content/posts/torchtitan-22-model-integration.mdx) | 2 | PASS | `01203eb5d09a8c093487dad3138610a8609acc27b64ef00340c79c16b04cb8e7` |
| [23](../../src/content/posts/torchtitan-23-graph-trainer.mdx) | 2 | PASS | `08ae9b4ed32d95b608dbd20c6af3a9e83bc59096656a39d3433938fa781cb442` |
| [24](../../src/content/posts/torchtitan-24-sft-lora.mdx) | 2 | PASS | `ed7f991a3162fb99c0254ac78ca526ef1c2004f865bb95b322c709533de60201` |
| [25](../../src/content/posts/torchtitan-25-torchft.mdx) | 4 | PASS | `f709c236d52b5293f2dc4953834503f74522e8c996727f65cfd7aaddc9cfc1f5` |
