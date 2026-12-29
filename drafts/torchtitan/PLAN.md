# TorchTitan 软件设计

本轮面向训练框架与设备后端开发者，沿 [pytorch/torchtitan 的 55ef5a1 快照](https://github.com/pytorch/torchtitan/tree/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3) 整理六章。25 篇均已写完，原文保留 2026-12-23 的链接。每篇通过 TitanMap 复用目录，序号、标题、站内链接由文章元数据和站点路由生成。

## 文章与配图

| 序号 | 章节 | 正文 | 机制图与演示 |
|---|---|---|---|
| 01 | 配置与扩展 | [给 TorchTitan 换一个昇腾算子，什么时候用 Transform，什么时候用 Override？](../../src/content/posts/torchtitan-01-override-and-transform.mdx) | ConfigEvolution、OverrideMechanism、TransformDag |
| 02 | 配置与扩展 | [把训练缩到 20 步，TorchTitan 的配方、命令行和 build 各管哪一段？](../../src/content/posts/torchtitan-02-config-and-recipes.mdx) | TracePath |
| 03 | 配置与扩展 | [一次更新要读几个微批？沿 Trainer 和 TrainingEngine 走完一个训练步](../../src/content/posts/torchtitan-03-training-engine.mdx) | BatchMeter、TracePath |
| 04 | 模块与并行 | [合并两次线性投影，TP 该切哪一维？读懂 TorchTitan 的 Module 和 ShardingConfig](../../src/content/posts/torchtitan-04-module-and-sharding.mdx) | ParallelTrace |
| 05 | 模块与并行 | [8 张卡为什么只读两份数据？跟着 DeviceMesh 看 DP、TP 和序列并行](../../src/content/posts/torchtitan-05-mesh-tp-sp.mdx) | MeshRanks、ParallelTrace |
| 06 | 模块与并行 | [长上下文拆给多张卡，注意力怎么读历史？从 AllGatherKV 到 Ulysses](../../src/content/posts/torchtitan-06-context-parallel.mdx) | CausalWork、ParallelTrace |
| 07 | 模块与并行 | [两张卡怎么跑四个流水线阶段？TorchTitan 的切层、调度与梯度累积](../../src/content/posts/torchtitan-07-pipeline-parallel.mdx) | ParallelTrace |
| 08 | 模块与并行 | [四个 token 发出八条路由，专家为什么忙闲不均？拆解 TorchTitan 的 MoE 与 EP](../../src/content/posts/torchtitan-08-expert-parallel.mdx) | ParallelTrace |
| 09 | 显存与性能 | [TorchTitan 的 FSDP2 怎样决定一层权重留多久](../../src/content/posts/torchtitan-09-fsdp-storage.mdx) | PerfBars、PerfLanes |
| 10 | 显存与性能 | [TorchTitan 里的两套 FlexShard 怎样管理分片和优化器计算](../../src/content/posts/torchtitan-10-flex-shard.mdx) | PerfBars、PerfLanes |
| 11 | 显存与性能 | [显存在哪一步见顶？从 TorchTitan 的激活重算查到分块损失](../../src/content/posts/torchtitan-11-remat-and-loss.mdx) | PerfBars、PerfLanes |
| 12 | 显存与性能 | [TorchTitan 开了编译，为什么还要捕获 CUDA 图](../../src/content/posts/torchtitan-12-compile-and-graphs.mdx) | PerfBars、PerfLanes |
| 13 | 显存与性能 | [TorchTitan 用 MXFP8 和 NVFP4 训练，哪些张量真的变小了](../../src/content/posts/torchtitan-13-low-precision.mdx) | PerfBars、PerfLanes |
| 14 | 训练与诊断 | [两个文档装进一个微批，TorchTitan 怎样避免把下一篇开头当作标签？](../../src/content/posts/torchtitan-14-grain-packing.mdx) | TracePath |
| 15 | 训练与诊断 | [前反向都跑完了，为什么第一次 AdamW 更新才爆显存？](../../src/content/posts/torchtitan-15-optimizers.mdx) | PerfBars、TracePath |
| 16 | 训练与诊断 | [明明存到了第 1200 步，为什么 TorchTitan 从第 1001 步继续？](../../src/content/posts/torchtitan-16-checkpoint.mdx) | TracePath |
| 17 | 训练与诊断 | [吞吐涨了，训练真的更快了吗？从 TorchTitan 日志追到时间线](../../src/content/posts/torchtitan-17-observability.mdx) | Throughput、TracePath |
| 18 | TitanRL | [TitanRL 为什么分开训练和采样？从六卡配方看懂异步调度](../../src/content/posts/torchtitan-18-titanrl-controller.mdx) | TitanRLFifo、TitanRLFlow |
| 19 | TitanRL | [TitanRL 怎样把多轮请求送到 vLLM 和 SGLang](../../src/content/posts/torchtitan-19-titanrl-generation.mdx) | TitanRLFlow、TitanRLRouting |
| 20 | TitanRL | [从两轮回答算到一次更新，TitanRL 的 GRPO 损失如何对齐](../../src/content/posts/torchtitan-20-titanrl-loss.mdx) | TitanRLClip、TitanRLFlow |
| 21 | TitanRL | [TitanRL 怎样同步分片权重，怎样验证训练和推理算出同一个概率](../../src/content/posts/torchtitan-21-titanrl-sync.mdx) | TitanRLFlow、TitanRLShards |
| 22 | 扩展实践 | [给 TorchTitan 接入新模型，从改宽三层前馈网络开始](../../src/content/posts/torchtitan-22-model-integration.mdx) | ParallelTrace |
| 23 | 扩展实践 | [GraphTrainer 怎样把前向、反向和通信放进同一张图](../../src/content/posts/torchtitan-23-graph-trainer.mdx) | PerfBars、PerfLanes |
| 24 | 扩展实践 | [图文问答微调怎样接入 TorchTitan？从 SLAKE 配方看 SFT 与 LoRA](../../src/content/posts/torchtitan-24-sft-lora.mdx) | TitanLoraPath、TitanRLFlow |
| 25 | 扩展实践 | [训练中途掉了一组卡，TorchFT 如何决定这一步算不算完成](../../src/content/posts/torchtitan-25-torchft.mdx) | TitanFTMesh、TitanRLFlow |

## 维护索引

- [训练主线](refs/training.md)覆盖第 1–3、14–17 篇。早期的 overview 与 override-and-transform 笔记记录旧版本 fc475e1，保留作版本对照。
- [并行与模型扩展](refs/parallel.md)覆盖第 4–8、22 篇。
- [性能优化](refs/performance.md)覆盖第 9–13、23 篇。
- [强化学习、微调与容错](refs/titanrl.md)覆盖第 18–21、24、25 篇。
- [Carbon 审稿记录](REVIEW.md)列出审阅版本。更换源码基线时同步核对各文中的行号、示例参数和图内约束。

本专栏聚焦工程实现。通用算法推导放在大模型笔记。文中手算例子、上游基准与需要在目标集群运行的验证步骤分别说明，避免把假设值当作实测。
