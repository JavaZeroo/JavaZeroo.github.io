# TorchTitan 多维并行和模型接入源码索引

## 0. 本组文章解决什么问题

给要移植新模型、通信原语和融合算子的开发者提供可追踪的输入、参数、输出、梯度与通信组对照，覆盖第 04 至 08 篇和第 22 篇。

## 1. 源码版本与范围

统一核对 [pytorch/torchtitan 55ef5a1](https://github.com/pytorch/torchtitan/tree/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3)，下表路径以该仓库根目录为基准。每篇正文链接到具体代码行。上游说明在以下三个场景需要和实现对读。

- [进程网格](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/distributed/PARALLELISM_CONTEXT.md)和 `distributed/parallelism_context.py` 的 `build_mesh`。
- [流水线设计](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/distributed/PIPELINE_PARALLEL.md)和 `distributed/pipeline_parallel.py` 的 `_build_pipeline_schedule`。
- [专家分片](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/models/common/moe/SHARDING.md)和 `models/common/moe/moe.py` 的 `_add_shared_experts_and_reduce_across_tp`。

## 2. 核心机制和推导

| 篇目 | 需要追踪的变化 | 源码依据 |
| --- | --- | --- |
| 04 | gate、up 堆叠为 [2,F,D]，第 1 维切 F。输出变为 [T,2,F]，分片维随之变为第 2 维 | `torchtitan/models/common/decoder_sharding.py` 的 `stacked_colwise_sharding_config`，`torchtitan/models/common/linear/linear.py` 的 `Linear.forward` |
| 05 | 逻辑 DP 为复制度乘分片度。SP 复用 TP 组，入口收齐 token、出口归约再分片 | `torchtitan/distributed/parallelism_context.py` 的 `build_mesh` 和 `torchtitan/models/common/linear/linear.py` 的 `maybe_gather_tp_input`、`RowParallelLinear.forward` |
| 06 | 先按原序列建元数据，再用同一置换切输入和标签。可按头交换或收齐 KV | `torchtitan/models/common/decoder.py` 的 `_cp_shard`，`torchtitan/models/common/attention/cp_attention.py` 的 `AllGatherKVVarlen.forward`、`UlyssesInnerAttention.forward` |
| 07 | 先确定每段模块名，再按 loop 或 v 映射分配到 rank。按微批组调用调度器 | `torchtitan/distributed/pipeline_parallel.py` 的 `_generate_llm_fqn_per_model_part`、`_get_pp_rank_to_stage_indices_mapping`，`torchtitan/training_engine.py` 的 `_pp_forward_backward_microbatch_group` |
| 08 | 本地路由条数等于 token 数乘 top-k。交换后每个进程的实际行数取决于目标专家 | `torchtitan/models/common/moe/token_dispatcher.py` 的 `_dispatch`、`_combine` 和 `torchtitan/models/common/moe/moe.py` 的 `RoutedExperts.forward` |
| 22 | 原生解码器逐层构造配置，FFN 中间宽度可逐层指定，接收权重的模型也须支持异构宽度 | `torchtitan/models/llama3/flavors.py` 的 `_debugmodel`、`_build_llama3_layers` 及 `torchtitan/models/common/feed_forward.py` 的 `DenseFeedForward` |

## 3. 关键断点和测试

| 篇目 | 断点或复核入口 |
| --- | --- |
| 04 | `torchtitan/models/base/module.py` 的 `_parallelize`、`_distribute_states`、`_maybe_wrap_with_local_region`、`_assert_output_type`。参考 `tests/unit_tests/gpu/models/common/test_distributed_linear.py` 的堆叠投影测试，后者实际调用异步原语 |
| 05 | `torchtitan/trainer.py` 中的 `dp_ranks`、`global_avg_loss`、`global_max_loss`。参考 `tests/unit_tests/gpu/models/common/test_tensor_parallel_feed_forward.py` 的 SP 开关数值对照 |
| 06 | `torchtitan/config/validation.py` 的 `validate_context_parallel`、`torchtitan/models/common/attention/cp_mla.py` 两种投影顺序、`cp_kda.py` 中对逆置换的处理。参考 `tests/unit_tests/cpu/config/test_context_parallel_validation.py` 和 `tests/unit_tests/cpu/models/common/test_cp_attention.py` |
| 07 | `torchtitan/distributed/pipeline_parallel.py` 的 `split_module`、`_disable_inplace_wgrad_accum`。参考 `tests/unit_tests/cpu/distributed/test_pipeline_parallel.py` 的镜像配对和驻留上限测试 |
| 08 | `torchtitan/models/common/moe/moe.py` 的 `register_moe_load_balancing_hook`。核对 `tests/unit_tests/cpu/models/common/test_moe.py` 中填充行的统计与分发，`torchtitan/config/transform/relations.py` 的变换冲突 |
| 22 | `torchtitan_recipes/tests/models/llama3.py` 的 `llama3_debugmodel`、`torchtitan/models/base/model.py` 的 `BaseModel.Config`、`torchtitan/experiments/transformers_modeling_backend/{model,parallelize}.py` 对共享权重与 FSDP2 的处理 |

## 4. 算例的来源和条件

文章中自选的尺寸用于手算，均不代表吞吐实测。

| 算例 | 计算依据 |
| --- | --- |
| 04 的 24 个参数 | 两卡均分 2 × 6 × 4。CPU 脚本用 torch.arange 填入不同权重，实测首个 token 的结果为 [[0,4,8],[24,28,32]] |
| 05 的 8 卡 | DP、CP、TP 各为 2，PP=1。每次累积迭代预算 4096 × 2，4 次更新前累积到 32768 token |
| 06 的 10、26 和 18、18 | 单篇文档的因果可见位置数为 1 到 8，首尾配对后为 1+2+7+8 与 3+4+5+6 |
| 07 的 4 段 | 10 个块加首尾各 1，合计 12。两卡默认交错调度每卡两段，每段等效 3 个块 |
| 08 的 5、3 | A 选 0 和 2，B 选 0 和 1，C 选 0 和 3，D 选 0 和 2。专家计数 [4,1,2,1] 按相邻两项相加 |
| 22 的 589824 | 上游 debugmodel 为 6 层，宽度 256。FFN 按 `compute_ffn_hidden_dim` 得到 768。手工改宽最后 3 层，每层 3 组投影各增加 256 × 256 |

## 5. 容易混淆的细节

- 单组权重为二维，堆叠权重为三维，列并行的输出特征轴随之移动。
- 普通 Ulysses 全注意力禁止置换，线性注意力 Ulysses 实现有额外的逆置换处理。部分 GQA 配置可以复制 KV 头，不能直接拿单条配方注释当作通用上限。
- 分发器与完整 Dist-MoE 计算后端的替换范围有重叠，不能叠加两个变换。
- 模型权重布局相同不保证数值相同，HF 后端对共享权重可能做独立复制。

## 6. 与其他文章的接口

并行算法原理引用 `llm-parallel-overview`、`llm-pipeline-1f1b`。参数存储策略、激活重算、底层编译、低精度分别交给第 09 至 13 篇。本组第 22 篇专注可复用接口，正常加载和恢复步骤参看第 16 篇。

## 7. 图示

`ParallelTrace` 逐步追踪局部形状、分片和通信。`MeshRanks` 允许读者切换观察进程和通信轴。`CausalWork` 固定全局行列编号，颜色与 rank 数字共同表示负责计算每一行的进程。

## 8. 验证范围

核对了固定版本的源码、示例推导及上游测试定义。04 的本地 CPU 示例已执行。实际多卡通信、硬件性能、22 的训练和 HF 模型转换需在对应 TorchTitan 环境验证，正文没有把这些结果写作实测。
