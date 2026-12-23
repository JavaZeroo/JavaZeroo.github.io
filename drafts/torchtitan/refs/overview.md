# TorchTitan 总览：端到端训练流程与软件分层

## 0. 一句话：这篇要解决什么问题

给刚接触 TorchTitan 的 `torchtitan-ascend` 开发者建立全局心智模型：一次训练从 `train.py` 到 `train_step()` 怎么走完 6 个阶段，`Trainer`、`TrainingEngine`、`BaseModel`、`Configurable` 各自负责什么，以及硬件后端适配的 4 个标准扩展面分别开在哪里。

## 1. 一手资料清单

全部基于 `https://github.com/pytorch/torchtitan` 主分支 commit `fc475e1f87130d592c99ab3d42b7e216748ec310`：

1. `torchtitan/train.py`（全文，L1–L79）：主入口 `main()`、`ConfigLoader().load()`、`trainer = config.build()`、`trainer.train()`、seed checkpoint 与异常清理。
2. `torchtitan/trainer.py`（全文，L1–L587）：`Trainer` 职责边界、`Trainer.__init__`（L153–L300，deepcopy model、调用 `apply_overrides`、初始化 `TrainingEngine`、构建 metrics/tokenizer/dataloader/validator、调用 `engine.initialize`）、`train_step()`（L331–L490）、`train()`（L492–L574）。
3. `torchtitan/training_engine.py`（L1–L960）：`TrainingEngine` 职责边界、`_initialize_distributed_runtime()`（L354–L402）、`initialize()`（L404–L427）、`_initialize_model()`（L429–L535，meta 设备 build、parallelize/pipeline、to_empty、init_weights、ChunkedLossWrapper）、`_initialize_optim()`（L547–L562）、`_initialize_checkpointer()`（L564–L581）、`_initialize_forward_backward()`（L583–L723）、`forward_backward()`（L725–L775）、`_preprocess_microbatch_group()`（L789–L841）、`_forward_backward_body()`（L843–L923）。
4. `torchtitan/models/base/model.py`（全文，L1–L198）：`BaseModel` 接口、`preprocess_inputs()`、`pipeline()`、`parallelize()`（L157–L177：四步顺序 `local_compile.apply()` → `_parallelize()` → `activation_remat.apply()` → `_apply_fsdp()`）、`_apply_fsdp()`、`state_dict_adapter_cls`。
5. `torchtitan/config/README.md`、`torchtitan/config/configurable.py`、`torchtitan/config/loader.py`、`torchtitan/config/OVERRIDE.md`、`torchtitan/config/transform/README.md`：配置树驱动构建与扩展边界。

## 2. 核心架构与运行主线

### 2.1 为什么拆成 `Trainer` + `TrainingEngine` 两层

- **`Trainer`（应用编排层，`trainer.py:45`）**：管数据输入（`tokenizer`、`vision_processor`、`dataloader`）、梯度累积步数换算、验证（`validator`）、指标异步汇总（`metrics_processor`）、外层训练循环与全局 token 计数汇总。
- **`TrainingEngine`（共享分布式执行引擎，`training_engine.py:92`）**：管设备与分布式拓扑（`ParallelismContext` / `DeviceMesh`）、模型构建与并行切分（`model_parts`）、前向输入预处理（`preprocess_inputs`）、前反向与 Accelerator Graph 捕获、优化器更新（`Optim`）、DCP Checkpointer 与 `BaseStateDictAdapter`、Profiler、SDC Replay。
- **解耦目的**：预训练 `Trainer` 与 RL 训练（`torchtitan/rl/trainer/trainer.py`）共用同一个 `TrainingEngine` 与 `BaseModel` 协议，避免把分布式执行逻辑复制到多个训练入口。

### 2.2 端到端 6 阶段生命周期

1. **阶段 ① Recipe + `ConfigLoader.load()`**：导入 `--module` 并执行 `--config` 返回 `Trainer.Config`（内含 `build_model_config(..., parallelism=...)` + `apply_transforms()`），解析 `--override` 追加到 `override.imports`，应用 `--output-dir` / `--comm-backend` / `--resume-step`，执行 `__post_init__()`。
2. **阶段 ② `Trainer.__init__` 入口**：`deepcopy(config.model)`，若 `config.override.imports` 非空则调用 `apply_overrides(config.override, config)` 扫描整棵 `Trainer.Config` 完成替换，重跑 `__post_init__()`。
3. **阶段 ③ 分布式与数据初始化**：`TrainingEngine.__init__` 调 `_initialize_distributed_runtime()`（设本地设备、NUMA 绑定、batch-invariance、Ulysses NCCL 配置、`init_distributed`、建 `ParallelismContext` / `DeviceMesh`、设超时、建 GC、设确定性 RNG、建显存监控）；随后 `Trainer.__init__` 调 `.build()` 构建 `metrics_processor`、`tokenizer`、`vision_processor`、`dataloader`。
4. **阶段 ④ `engine._initialize_model()`**：
   - `self.loss_fn = config.loss.build()`。
   - 在 `with parallelism_context.activate_spmd(), torch.device("meta"), set_default_dtype(...):` 中零显存执行 `model = self.model_config.build()`。
   - 实例化 `state_dict_adapter`、统计参数量、构建 `flops_estimator`。
   - 调用 `model.parallelize(...)`（开启 PP 时调 `model.pipeline(...)`），内部严格按四步走（`models/base/model.py:157-177`）：
     1. `local_compile.apply()`
     2. `self._parallelize(parallelism_context)`（递归读取每个 `Module` 的 `ShardingConfig`，分布参数与 buffer，包裹 `spmd_types` 边界与 `local_spmd`）
     3. `activation_remat.apply(self, block_container_fqns=...)`
     4. `self._apply_fsdp(...)`
   - 随后 `model_part.to_empty(device=init_device)` 分配实际存储，`model_part.init_weights()` 初始化权重（若启用 `ChunkedLossWrapper` 则把 `lm_head` 移交给 loss 并置 `_skip_lm_head = True`）。
5. **阶段 ⑤ 优化器、Checkpointer 与前反向路径**：
   - `_initialize_optim()`：构建 `Optim`（optimizers / lr_schedulers / ema）并调 `model_cls._register_optimizer_hooks(...)`。
   - `_initialize_checkpointer()`：构建 DCP `CheckpointManager`，绑定 `model_parts`、`optimizers`、`lr_schedulers`、`ema`、`train_state`、`dataloader` 与 `state_dict_adapter`。
   - `_initialize_forward_backward()`：按需建 `dist_moe_runtime`、`sdc_replayer`，包装可选的 Accelerator Graph（whole-step 或 per-microbatch-group）。
6. **阶段 ⑥ `trainer.train()` → `train_step()` 主循环**：
   - `engine.load_checkpoint()` 恢复断点，启动 profiler。
   - 每步 `train_step()`：
     1. CPU 上从 `dataloader` 取 `gradient_accumulation_steps × num_pp_microbatches` 个 microbatch，跨 DP 汇总 `global_loss_token_counts` 与 `global_routing_token_counts`。
     2. `engine.forward_backward()`：GC + `zero_grad` → 在图捕获之外调 `model.preprocess_inputs()`（搬运到设备、建 mask、CP 切分、SPMD 标注、估算 FLOPs）→ 执行 `_forward_backward_body()`（非 PP 逐微批前向/loss/反向并控制 `defer_fsdp_gradient_reduction`；PP 走 pipeline schedule）。
     3. `engine.optim_step()`：优化器更新 + LR + EMA。
     4. 异步日志（`metrics_processor.log_async`）、保存 Checkpoint、按步跑 Validator；第 1 步完成后把进程组超时从 `init_timeout_seconds` 收窄到 `train_timeout_seconds`（`trainer.py:546-553`）。

## 3. 给硬件后端适配预留的 4 个标准扩展面

| 扩展面 | 对应阶段 | 机制与入口 | 典型用途（`torchtitan-ascend`） |
|---|---|---|---|
| 配置与配方 | 阶段 ① | Python Recipe + `ConfigLoader` | 维护集群专属并行组合、NPU recipe |
| 模型配置改写 | 阶段 ① | `ModelConfigTransform`（`apply_transforms`） | 复用 `ContextParallelTransform` 接 NPU CP Attention，或声明带顺序/冲突关系的模型改写 |
| 外部组件替换 | 阶段 ② | `@override`（`apply_overrides`） | 外部包注入 NPU 融合 RMSNorm / RoPE / SwiGLU / MoE 或定制优化器/DataLoader |
| 模块、并行与持久化协议 | 阶段 ④⑤ | `Module` / `ShardingConfig` / `BaseStateDictAdapter` | 声明参数分片与 `local_spmd=True`、实现 HF 权重格式转换 |
