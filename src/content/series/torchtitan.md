---
title: "TorchTitan 软件设计"
description: "写给需要改模型、适配硬件和排查性能问题的开发者。从一份训练配方读到分布式执行引擎，用具体的卡数、张量形状和时间线拆解多维并行、显存优化、断点恢复与强化学习。"
parts:
  - "配置与扩展"
  - "模块与并行"
  - "显存与性能"
  - "训练与诊断"
  - "TitanRL"
  - "扩展实践"
color: "var(--cat-emerald)"
---

建议打开 [TorchTitan 源码快照](https://github.com/pytorch/torchtitan/tree/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3) 对照阅读。每篇开头都有完整导航，可以按任务选起点。

- **第一次读框架**，从[一次参数更新](/2026/12/29/torchtitan-03-training-engine/)看训练主循环，再回到[配方和启动参数](/2026/12/29/torchtitan-02-config-and-recipes/)。
- **接入模型和硬件**，先看[组件替换](/2026/12/23/torchtitan-01-override-and-transform/)和[张量布局](/2026/12/29/torchtitan-04-module-and-sharding/)，再做[新模型接入实验](/2026/12/29/torchtitan-22-model-integration/)。
- **排查显存和吞吐**，从[分析日志](/2026/12/29/torchtitan-17-observability/)定位瓶颈，再追踪[FlexShard 参数分片](/2026/12/29/torchtitan-10-flex-shard/)或[激活重算](/2026/12/29/torchtitan-11-remat-and-loss/)。
- **做后训练**，从[监督微调与低秩适配（LoRA）](/2026/12/29/torchtitan-24-sft-lora/)或[强化学习模块 TitanRL 的采样和训练流程](/2026/12/29/torchtitan-18-titanrl-controller/)开始。
- **处理任务中断**，先看[断点恢复](/2026/12/29/torchtitan-16-checkpoint/)，再了解[PyTorch 容错库 TorchFT 的实验](/2026/12/29/torchtitan-25-torchft/)。

分布式算法的基础推导见[大模型笔记](/series/llm/)。
