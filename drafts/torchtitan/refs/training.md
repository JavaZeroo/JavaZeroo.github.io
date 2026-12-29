# 训练主线源码索引

## 0. 核心问题

从配方返回的对象出发，确定参数在什么时候切分、每次更新消费多少有效数据、哪些状态随断点保存，以及哪些指标可以比较。

## 1. 版本与入口

以下链接均锁定 pytorch/torchtitan 的 55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3。与旧笔记交叉核对时以当前源码为准。第 1 篇保留昇腾示意，实际配方切换为上游 Muse Glimmer 的两卡 Ulysses 例子。

## 2. 从配置到执行

- [ConfigLoader.load](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/config/loader.py) 在调用工厂之后写启动参数、重跑校验。`--print-config` 打印后退出。[Configurable](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/config/configurable.py) 的 `build` 用 `replace` 生成浅拷贝，同时拒绝运行时参数和配置字段重名。
- [模型变换](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/config/transform/apply.py) 复制外层对象后改写模型。[外部替换](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/config/override.py) 在原树收集命中再查冲突。归一化层在 [nn_modules.py](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/models/common/nn_modules.py)，`forward` 的入参名要与布局键一致。
- [Trainer](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/trainer.py) 先构造引擎取得数据并行组，再构造加载器并把加载器当作额外状态交回引擎。[TrainingEngine.initialize](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/training_engine.py) 顺序为模型、优化器、检查点、前反向。创建初始断点时跳过最后一项。

## 3. 数据、更新与可观测性

| 路径 | 追踪入口 | 核查重点 |
|---|---|---|
| [文本](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/data/text_datasets.py)、[装箱](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/data/packing.py) | TextProcessor、_DocumentAwareConcatThenSplitIterator | 标签按文档移位，保存余段时保留取样前的父状态 |
| [计数](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/models/common/mtp.py) | get_mtp_token_counts | 有标签的位置和非填充位置分开计数 |
| [参数分配](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/optim/optimizer.py)、[更新](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/optim/optim.py) | _build_param_group、Optim.step | 模型分段内按表达式顺序分配，先更新再推进调度器和 EMA |
| [恢复](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/checkpointer/base.py)、[DCP](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/checkpointer/dcp.py) | load、_find_load_step、_maybe_wait_for_staging | 分开检查目录、完成标记、暂存与写盘时序 |
| [HF 适配器](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/models/llama3/state_dict_adapter.py) | _permute、_reverse_permute | 检查 Q、K 每个头内部的行序和输入输出命名 |
| [性能](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/observability/metrics.py)、[重放](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/observability/SILENT_DATA_CORRUPTION.md) | compute_training_performance_metrics、SDCReplayer | 物理吞吐、有效标签吞吐分开报告，重放统计完整前反向 |

## 4. 手算检查

- 第 2 篇的 C4 容量估计来自 [c4_document_capacity](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan_recipes/data.py)，4096 个位置按至少 16 个槽位估计。
- 第 3 篇每组 4096 × 2 × 2 个位置，两组合计 32768。第 14 篇的两个微型文档只用于检查索引。
- 第 15 篇用 2 的 28 次方个本地元素算两份矩状态。第 17 篇用 65536 个位置、2 秒和 4 卡算吞吐。两组数字都是假设算例。
- 第 16 篇的 500、1000、1200 步目录示例来自[上游指南](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/components/checkpointer/README.md)。

## 5. 维护边界

第 4–13 篇展开模块布局与性能特性，第 18–21 篇讲强化学习如何复用执行逻辑。TracePath 只表示顺序，独立方案用表或比例图比较。BatchMeter 处理预算整除和无效配置，Throughput 分开展示物理位置与有效标签。没有在本机运行多卡或 NPU 性能实验。
