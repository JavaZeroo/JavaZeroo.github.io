---
title: "TorchTitan 软件设计"
description: "面向训练框架开发者与硬件后端适配同学（如 torchtitan-ascend）的架构拆解：从配置树驱动的 Transform 与 Override 扩展机制，到声明式并行协议、存储分片与训练引擎解耦，先把框架的设计哲学对齐再动手写 PR。"
parts:
  - "总览"
  - "配置与扩展"
  - "模块与并行"
  - "引擎与周边"
color: "var(--cat-emerald)"
---

这个专栏拆解 [pytorch/torchtitan](https://github.com/pytorch/torchtitan) 的软件架构，主要写给参与 `torchtitan-ascend` 或其他外部后端适配的同学。每一篇都对着上游源码讲清楚各层抽象的职责边界、扩展点开在哪里，以及最容易踩的设计反模式。分布式并行的通用算法原理在[大模型笔记](/series/llm/)里已经讲过，这里只讲代码怎么组织。
