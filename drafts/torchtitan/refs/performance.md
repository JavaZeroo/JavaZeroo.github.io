# TorchTitan 性能与图训练源码索引

固定版本为 [pytorch/torchtitan 55ef5a1](https://github.com/pytorch/torchtitan/tree/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3)。下列目录相对于该仓库根目录。每篇正文的链接固定到这一版，另有注明版本的历史实验。示意图中的显存数字按张量尺寸计算，实验结果引用上游，未在本地复跑多卡训练。

## 09 FSDP2

- `torchtitan/models/base/model.py` 的 `parallelize` 决定编译、计算布局、重算与存储分片的顺序。再查 `torchtitan/models/common/decoder.py` 中的 `_apply_fsdp`。
- `torchtitan/distributed/fsdp.py` 的 `decoder_storage_sharding_units`、`resolve_fsdp_mesh` 和 `resolve_sparse_fsdp_mesh` 给出权重共享、堆叠 Linear 与专家布局分支。
- `torchtitan/distributed/storage_sharding/{protocol,fsdp}.py` 区分默认策略、显式预取与对称内存。`torchtitan/training_engine.py` 的 `_forward_backward_body` 区分副本同步和分片归约。
- 矩阵示例为 BF16，16384 × 8192 × 2 B = 256 MiB。TP 2 与 FSDP 4 各分一次，副本轴不再分摊。

## 10 FlexShard

- `torchtitan/distributed/storage_sharding/flex_shard.py` 对接外部 [meta-pytorch/flex_shard](https://github.com/meta-pytorch/flex_shard/tree/d6bb54635b00c55a271d60f45bff7ebef7a03bc4)，版本见 `.github/workflows/unit_test_gpu.yaml`。先看两处 validate，再查 `apply_to_decoder`、`_declare_expert_parallelism`、`_wrap_param_inits` 和 `_grad_norm`。
- `tests/unit_tests/gpu/distributed/test_flex_shard_fsdp.py` 先对齐单卡初始化切片，再复制 FSDP2 参数，最后逐步验证训练。两项对齐不可混为同种子测试。
- `torchtitan/distributed/flex_shard/README.md` 和 `_optimizer_reshard_schedule.py` 描述另一套供 DistMuon 调用的临时布局。两套入口在本版互斥。

## 11 激活重算和分块损失

- `torchtitan/distributed/activation_remat.py`、`ACTIVATION_REMAT.md` 与 `torchtitan/models/common/moe/moe.py` 对照，区分层名、区域名和强制保留的路由决策。
- `torchtitan/distributed/ACTIVATION_STORE.md` 明确卸载对象和事件。4 卡 GB300 的 8.4 GiB 数字出自 `torchtitan_recipes/models/llama3.py` 的 `llama3_8b_activation_offload`，有 CUDA 图、NUMA 绑定与每卡 8K token 前提。
- `torchtitan/training_engine.py` 移交输出层。`torchtitan/components/loss.py` 的 `ChunkedLossWrapper`、`GradAccumulator` 与 `_DecoderOutputGradientBackProp` 把分块反向接回 Decoder。`torchtitan/distributed/fsdp_lifecycle.py` 管理输出层跨块的权重驻留。

## 12 局部编译和设备图

- `torchtitan/distributed/local_compile.py` 的回调注册、异步通信输入等待和 `_compile` 是外部后端入口。对照 `torchtitan/models/llama3/model.py` 与 `torchtitan/models/common/rope.py`。
- `torchtitan/distributed/accelerator_graph.py` 的 `_unsupported_reason` 是实际设备门槛。`ACCELERATOR_GRAPH.md` 给出验证先捕获的顺序和共享池生命周期。
- `torchtitan/training_engine.py` 负责整步与逐组两条路径。`torchtitan/components/optim/optim.py` 区分优化器图和图外调度。`torchtitan/config/validation.py` 检查动态元数据和分发方式。

## 13 低精度

- `torchtitan/config/configs.py` 的 `PrecisionConfig` 与 `torchtitan/config/transform/{quantization,relations}.py` 分别决定训练精度和换层规则。
- `torchtitan/quantization/_fsdp_tensor.py` 在收齐后去填充，再建立计算数据。`mxfp8/tensor.py` 共用一份量化权重数值，`nvfp4/tensor.py` 分别生成两个方向。`nvfp4/linear.py` 检查本地行数与两个特征维度。
- `torchtitan_recipes/models/{llama3,deepseek_v3}.py` 给出输入保存范围和混合选择。`torchtitan/quantization/nvfp4/README.md` 的 64 卡 GB300 记录源自更早的 3c8add43，按表中达标步数和吞吐推算的相对时间约为 0.80，不能把简单的吞吐倒数当达标用时。

## 23 GraphTrainer

- `torchtitan_recipes/tests/graph_trainer/llama3.py` 是小模型入口。以下文件均在 `torchtitan/experiments/graph_trainer/` 下。
- `configs.py` 转换标准配置，`model.py` 应用 SimpleFSDP，`simple_fsdp.py` 用 DTensor 转换表示通信，`spmd_graph_builder.py` 用 `minimal_fx_tracer` 跟踪损失与显式梯度。
- `passes.py` 确定内存策略、卸载、重算、分页、分桶和额外变换的次序。另见 `memory_policy.py` 与 `registry.py`。
- `graph_pp/pipeline.py` 给出首尾通信和每微批通信的合法配对，以及流水线独立操作的时序。`trainer.py` 检查优化器跟踪、按组设备图等不支持的组合。
