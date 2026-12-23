# TorchTitan 的 Override 与 Transform 机制

## 0. 一句话：这篇要解决什么问题

给 `torchtitan-ascend` 的开发者讲清楚 TorchTitan 如何在「不改核心代码、不靠构造后 monkey-patch」的前提下，通过 `ModelConfigTransform` 与 `@override` 两套配置树改写机制扩展模型、并行策略和硬件算子，以及两套机制的边界、工作原理和 Context Parallelism（CP）的实际用法。

## 1. 一手资料清单

全部基于 `https://github.com/pytorch/torchtitan` 主分支 commit `fc475e1f87130d592c99ab3d42b7e216748ec310`：

1. `torchtitan/config/README.md`（全文）：Python recipe 配置哲学、CLI 最小化原则、配置校验与扩展方式。
2. `torchtitan/config/configurable.py`（全文）：`Configurable`、`Configurable.Config`、`__init_subclass__` 约束、`Config.traverse()`、`Config.build()`。
3. `torchtitan/config/loader.py`（全文）：`ConfigLoader.load()`、CLI `--override TARGET[=JSON]` 解析入口与启动参数校验顺序。
4. `torchtitan/config/OVERRIDE.md`（全文）：Override 机制的动机、非目标、核心原则、冲突规则、与 Transform 的对比、Checkpoint 与并行兼容性。
5. `torchtitan/config/override.py`（全文）：`OverrideConfig`、`parse_cli_imports`、`Override`、`@override`、`derive`、`_resolve_target`、`_resolve_active`、`_collect_claims`、`_check_node_conflicts`、`apply_overrides`。
6. `torchtitan/config/transform/README.md`（全文）：Model config transform 定位、使用方式、依赖方向、编写规范、排序与冲突规则。
7. `torchtitan/config/transform/base.py`、`apply.py`、`relations.py`（全文）：`ModelConfigTransform`、`convert_config_type`、`apply_transforms`、`transform_model_config_`、`TransformRelations`、`_BUILTIN_PRECEDES`、`_BUILTIN_CONFLICTS`、拓扑排序 `_ordered`。
8. `torchtitan/config/transform/context_parallel.py`（全文）：`ContextParallelTransform` 完整实现。
9. `torchtitan/config/transform/async_tensor_parallel.py`、`batch_invariance.py`、`dist_moe.py`、`lm_head_fp32.py`、`lora.py`、`quantization.py`、`token_dispatcher.py`、`disable_moe_load_balancing.py`：全部内置 Transform 的行为与边界条件。
10. `torchtitan/config/validation.py`（L290–L380）：`validate_context_parallel` 对 CP 与 `CPInnerAttention` 的强制校验。
11. `torchtitan/trainer.py`（全文）、`torchtitan/train.py`（全文）、`torchtitan/training_engine.py`（L1–L620）、`torchtitan/rl/controller/controller.py`（L425–L470）：完整 6 阶段训练生命周期（`ConfigLoader.load` + `apply_transforms` → `Trainer.__init__` + `apply_overrides` → `TrainingEngine.__init__` 建 `ParallelismContext` / `DeviceMesh` → `_initialize_model()` 在 `meta` 上 `model_config.build()` + `model.parallelize()` + `to_empty()` + `init_weights()` → `_initialize_optim` / `_initialize_checkpointer` / `_initialize_forward_backward` → `trainer.train()` 与 `train_step()`）。
12. `torchtitan/models/base/module.py`（L1–L120、L350–L480）：`Module` 协议、`ShardingConfig`、`_parallelize()` 对无 `sharding_config` 的报错与 `local_spmd` 边界包装。
13. `torchtitan/models/common/attention/cp_attention.py`（L1–L120、L330–L460）与 `torchtitan/distributed/context_parallel.py`（L1–L100）：`CPInnerAttention`、`AllGatherKVFlex`、`AllGatherKVVarlen`、`Ulysses`、`cp_all_gather_tensors`、`HeadTailCPLoadBalancer`。
14. `torchtitan_recipes/models/muse_glimmer.py`（L80–L169）与 `torchtitan_recipes/models/kimi_k3.py`（L385–L470）：真实 recipe 中 `ContextParallelTransform` 的用法（AllGatherKV、Ulysses、混合注意力 KDA+MLA、多 transform 组合）。
15. `torchtitan_recipes/overrides/fused_swiglu.py`、`higher_precision_rms_norm.py`、`fused_mla.py`：官方内置 override 样板（`exact=True`、`derive`、`custom_op`、`local_spmd=True`、`spmd.local_map`、与 `CPInnerAttention` 组合）。

## 2. 核心机制与设计逻辑

### 2.1 一切的前提：配置树先于模块实例（Config-driven build）

- TorchTitan 把组件实例化分成严格的两阶段：**构造纯 Python 配置树（`Configurable.Config`）** → **调用 `config.build()` 实例化对象与 `nn.Module`**。
- 每个组件继承 `Configurable`（`nn.Module` 组件继承 `Module(nn.Module, Configurable)`），内部定义嵌套类 `Config(Configurable.Config)`。
- `Configurable.__init_subclass__` 在类定义期做两件事（`torchtitan/config/configurable.py`）：
  1. 强制 `Config` 使用 `@dataclass(kw_only=True, slots=True)`，所有 init 字段必须 keyword-only。
  2. 自动绑定 `config_cls._owner = cls`，因此 `config.build(**kwargs)` 无需手写，直接调用 `self._owner(config=replace(self), **kwargs)`。
- 每个 `Configurable.Config` 自带 `traverse(config_cls, *, recurse=False)`，递归遍历 dataclass 字段与 list 元素，产出 `(fqn, cfg, parent, field_name)`。默认匹配到 `config_cls` 后停止向该子树继续下探（`recurse=False`）。
- 并行切分不再是「模型建完后写一堆模型专属的 `parallelize_llama3` 过程式代码」，而是把 `ShardingConfig` 挂在 `Module.Config` 上（`build_model_config(..., parallelism=parallelism)` 时填好），之后 `Module._parallelize()` 统一读取每个模块的 `_sharding_config` 完成参数分布与前向边界检查（`torchtitan/models/base/module.py`）。

**对软件设计的直接推论**：在 `build()` 之前，整棵训练配置树（模型结构、分片声明、优化器、dataloader、loss）都是纯 Python dataclass。改写配置树既不分配任何张量、也不依赖具体硬件进程组初始化，还能在实例化之前跑完 `__post_init__` 校验。

### 2.2 完整启动生命周期：Transform 与 Override 各自跑在什么时候

从 `torchtitan/train.py`、`loader.py`、`trainer.py`、`rl/controller/controller.py` 串联起来的严格时序：

1. **Recipe 执行（`ConfigLoader._load_config` 调用 `module.config_fn()`）**：
   - 声明 `ParallelismConfig`。
   - 调用 `build_model_config(..., parallelism=parallelism)` 生成带 `ShardingConfig` 的基础模型配置树。
   - **调用 `apply_transforms(config, [...])`（或 `transform_model_config_(model, [...])`）**，按依赖图排序并改写 `model` 配置树，随后重跑 `config.__post_init__()`。
2. **CLI 启动参数注入（`ConfigLoader.load`）**：
   - 将重复出现的 `--override TARGET[=JSON]` 经 `parse_cli_imports` 追加到 `config.override.imports`（注意：此时只解析字符串并追加列表，**尚未 import 任何 override 模块，也未执行替换**）。
   - 应用 `--output-dir`、`--comm-backend`、`--resume-step`。
   - 执行一次 `config.__post_init__()`。
   - 若指定 `--print-config`，此时打印并退出（注意：`--print-config` 在 `Trainer.__init__` 之前，看到的是 override 之前的 recipe 配置）。
3. **Trainer / RL Controller 初始化（`config.build()` → `Trainer.__init__`）**：
   - `config.model = copy.deepcopy(config.model)`（防止就地修改污染共享对象；RL 的 `Controller.Config.resolve_overrides()` 对 `trainer.model` 和 `generator.model` 分别 deepcopy）。
   - **若 `config.override.imports` 非空，调用 `apply_overrides(config.override, config)`**：遍历整棵 `Trainer.Config`（或 RL `Controller.Config`），导入目标模块、收集 claims、做节点级冲突检查、一次性替换节点、输出折叠日志、重跑 `config.__post_init__()`。
4. **引擎与组件构建（`TrainingEngine(...)`、`*.build()`、`Module._parallelize()`）**：
   - 此时配置树已定型，构建 `nn.Module`、分布式状态切分（按每个模块最终的 `sharding_config`）、初始化权重并进入训练循环。

### 2.3 Transform 机制：怎么工作

源码位置：`torchtitan/config/transform/{base,apply,relations}.py`。

- **接口**：继承 `ModelConfigTransform`（ABC），用 `@dataclass(kw_only=True, slots=True)` 声明参数，实现 `transform(self, model: Module.Config) -> Module.Config`。
- **两个入口函数**：
  - `apply_transforms(config, transforms)`：接收任意带 `.model` 字段且有 `__post_init__` 的 config（如 `Trainer.Config` 或 RL generator config）。先 `copy.deepcopy(config)`，再调 `transform_model_config_`，最后重跑 `working.__post_init__()`。任何步骤抛错都不污染原 `config`。
  - `transform_model_config_(model, transforms)`：原地改写 `Module.Config`，不拷贝、不跑 trainer 级校验。典型场景：在构造 `Trainer.Config` 之前就需要把 model 改好（因为 `Trainer.Config.__post_init__` 立刻就会校验 CP 和 graph-safe dispatch，见 `torchtitan_recipes/models/kimi_k3.py:424`）。
- **核心替换工具 `convert_config_type(existing, replacement)`**：
  - 要求 `issubclass(replacement.Config, type(existing))`！否则抛 `ValueError`。
  - 按 `fields(existing)` 复制全部字段构造 `replacement.Config`。
  - 这样设计是为了**保住前序 transform 已经挂上的字段或子类语义**；反过来，这也直接决定了为什么 `ContextParallelTransform` 必须跑在 `LoRATransform` 之前（LoRA 会动态生成 frozen 子类，不是原 config 类，`CPInnerAttention.Config` 不会继承那个动态类）。
- **依赖图与冲突检测（`TransformRelations`）**：
  - 内置关系集中在 `relations.py`：
    - **先后顺序（`_BUILTIN_PRECEDES`）**：
      - `ContextParallelTransform` → `LoRATransform`
      - `DistMoeTransform` → `LoRATransform`
      - `QuantizationTransform` → `LoRATransform`
      - `LMHeadFP32OutputTransform` → `LoRATransform`
      - `QuantizationTransform` → `LMHeadFP32OutputTransform`
    - **互斥冲突（`_BUILTIN_CONFLICTS`）**：
      - `AsyncTensorParallelTransform` ⊥ `LoRATransform`（async fused kernel 绕过 `_linear`，会静默跳过 LoRA）
      - `AsyncTensorParallelTransform` ⊥ `MXFP8LinearTransform` / `NVFP4LinearTransform`
      - `LoRATransform` ⊥ `LoRATransform`（不可重复套两次）
      - `DistMoeTransform` ⊥ `TokenDispatcherTransform`（Dist-MoE 自己接管 dispatch/combine）
  - **外部扩展钩子 `contribute_relations(cls, relations)`**：外部仓库（如 `torchtitan-ascend`）或含可选依赖的 transform 不能被 `relations.py` 反向 import，只需重写类方法 `contribute_relations` 调用 `relations.add_precedence(before=..., after=...)` 或 `relations.add_conflict(A, B)`。
  - 每次调用都基于内置表 + 本次传入 transform 类的 `contribute_relations` 动态建图；所有判定用 `isinstance`，因此基类规则（如 `QuantizationTransform`）自动覆盖所有子类。先 `_reject_conflicts`，再 `_ordered` 做稳定拓扑排序（无依赖关系的 transform 保持传入顺序；成环抛 `ValueError`），全部检查通过后才依次执行 `transform()`。
- **依赖方向铁律（`transform/README.md`）**：`torchtitan/config/transform` 可以 import 其他 `torchtitan` 包，但其他包**绝不能反向 import `transform`**。共享类型（如 `CPInnerAttention`）放在 `torchtitan/models/common/attention/`，transform 包里只放「安装它的改写逻辑」。

### 2.4 ContextParallelTransform：Transform 机制与 CP 的完整实战剖析

源码位置：`torchtitan/config/transform/context_parallel.py`、`torchtitan/config/validation.py`、`torchtitan/models/common/attention/cp_attention.py`。

- **职责切分**：
  - `build_model_config(..., attn_backend=...)` 负责选定**注意力算法与元数据格式**（`FlexInnerAttention` 用 `BlockMask`，`VarlenInnerAttention` 用 `cu_seqlens`，`MLAAttention`、`InnerKDA`）。
  - `ContextParallelTransform(inner_attention_map={...})` 负责把这些单卡内层注意力特化为对应的 `CPInnerAttention` 子类（如 `AllGatherKVFlexInnerAttention`、`UlyssesVarlenInnerAttention`、`UlyssesMLAAttention`、`ContextParallelInnerKDA`），**保持原注意力算法和元数据格式不变**，只叠加分布式通信与 rank-local 元数据准备（`CPInnerAttention.prepare_cp_metadata`）。
- **`ContextParallelTransform` 源码四步细节**：
  1. `__post_init__` 检查 `inner_attention_map` 非空，所有 key 是 `InnerAttention` 子类，所有 value 是 `CPInnerAttention` 子类。
  2. **刻意只遍历 `model.layers + (model.mtp_layers or [])`**，不遍历整棵 `model`！源码注释明确解释：避免把多模态模型中副本存储（replicated）的 `vision_encoder` 注意力误换成 token-sharded 的 decoder CP 后端。
  3. 对每一层调用 `layer.traverse(InnerAttention.Config)`，用 `traversed._owner` 查 `inner_attention_map`（漏配任何一种注意力直接报错，防止混合注意力模型静默漏转），再调用 `convert_config_type(traversed, cp_cls)`。
  4. **MLA 的特殊 sharding 修正**：普通注意力在 CP 通信之前做 QKV 投影，而 MLA 的 `wkv_b` 在 `AllGatherKVMLAFlexAttention` 里跑在 K/V all-gather 之后（CP 轴应为 `spmd.R`），在 `UlyssesMLAAttention` 里跑在 Ulysses all-to-all 之前（CP 轴应为 `spmd.S(0)`）。因此 transform 顺手用 `replace(converted, wkv_b=replace(..., sharding_config=mla_kv_projection_sharding_config(cp=cp)))` 修正 `wkv_b` 的 `sharding_config`。
- **配置校验闭环（`validate_context_parallel`，`validation.py:307-380`）**：
  - `cp > 1` 且存在非 `CPInnerAttention.Config` 的 `Attention` → 报错并提示调用 `ContextParallelTransform`。
  - `cp == 1` 却存在 `CPInnerAttention.Config` → 报错，防止单卡跑 CP 内核。
  - 若是 `Ulysses` 子类，强制校验 `n_heads % (tp * cp) == 0`，以及 `n_kv_heads` 与 `tp * cp` 的整除关系（`UlyssesInnerAttention` 允许 `n_kv_heads` 整除 `tp * cp` 且被 `tp` 整除，内部复制 KV 头）。
- **典型 recipe 用法**：
  - `muse_glimmer.py`：混合全注意力 + 滑窗注意力。AllGatherKV 模式配 `cp=8` + `HeadTailCPLoadBalancer.Config()`；Ulysses 模式配 `cp=2` + `load_balancer=None`（Ulysses 不支持 token 重排，且该模型只有 2 个 KV 头限制了 CP 度）。
  - `kimi_k3.py`：线性注意力 `InnerKDA` + `MLAAttention` 混合模型，把 `DistMoeTransform`、`MXFP8LinearTransform`、`ContextParallelTransform({InnerKDA: ContextParallelInnerKDA, MLAAttention: UlyssesMLAAttention})` 塞进同一个列表交给 `transform_model_config_`。
  - **关键坑点**：若 recipe 修改了影响 `sharding_config` 的并行度（如切换 attention backend 或 CP/TP/EP 度），必须用新的 `parallelism` 重新 `build_model_config`，因为 Transform **从不重算整棵模型的 `sharding_config`**，只保留或局部调整所换节点的 `sharding_config`。

### 2.5 Override 机制：怎么工作

源码位置：`torchtitan/config/override.py`、`torchtitan/config/OVERRIDE.md`。

- **定位与非目标**：
  - 为三类工作提供**免改核心仓**的扩展点：① 硬件专属内核（CUDA/Triton/AscendC 的 RoPE、RMSNorm、Attention 等），② 跨越多个子节点的大块融合区域（整块替换 `MoE.Config`），③ 团队低成本实验。
  - **明确非目标**：TorchTitan **不提供算子级（op-level）override API**。自定义硬件算子应走 PyTorch 原生路径：`torch.library.custom_op` / `triton_op` + `register_fake` + `register_autograd` + `opcheck`，再包成一个 `Module` 子类，通过 `@override` 在 `Configurable` 层面替换。
- **五大核心设计原则**：
  1. **显式 opt-in**：只有出现在 `override.imports`（或 `--override`）里的才生效；**绝不按检测到的硬件或已安装包自动激活**。
  2. **按函数粒度精确激活（provenance check）**：每个 target 必须是 `module.function`（最后一个 `.` 前是模块名，后是工厂函数名），只激活被点名的那一个 `@override`，而不是激活模块里注册的全部 override 或整个全局 `_REGISTRY`。
  3. **实例级定位（`fqns`）+ 节点级冲突检测**：`fqns` 支持 `fnmatch` 通配符（`*` 跨 `.`）。两个 override 即使目标类相同，只要命中的节点互不相交就能共存（例如按层 A/B 测试两个内核）；只有**同一节点**（按 `(id(parent), attr)` 判定）或**祖先-后代节点**（`b.fqn.startswith(a.fqn + ".")`）被不同 override 同时认领时才报错。
  4. **先收集全部 claims，再统一替换（顺序无关）**：`_collect_claims` 在任何修改发生之前遍历原始配置树，替换产物永远不会被二次遍历，彻底消除顺序依赖和级联副作用。
  5. **覆盖整棵 `Trainer.Config`（任意 `Configurable`）**：不仅能换模型里的 `RMSNorm`/`SwiGLU`/`MoE`，还能换 `OptimizersContainer`、`Loss`、`DataLoader`、`Validator` 甚至整个 `model`。
- **版本健壮构造工具 `derive(source, target_cls, **deltas)`**：
  - 共享字段按名浅拷贝自 `source`；仅目标类有的字段取 `deltas` 或默认值；仅源类有的字段丢弃；`deltas` 中出现目标类不存在的字段直接抛 `ValueError`。
  - 避免手写 `NewConfig(dim=cfg.dim, ...)`：上游给 `RMSNorm.Config` 或 `ComplexRoPE.Config` 加新字段（尤其是 `sharding_config`）时，手写拷贝会静默退回默认值，而子类继承 + `derive()` 自动透传。
- **每条目参数（per-entry kwargs）**：
  - Python 中写成 `("pkg.mod.fn", {"block_size": 256})`，CLI 中写成 `--override 'pkg.mod.fn={"block_size": 256}'`（`parse_cli_imports` 用第一个 `=` 切分并 `json.loads`）。这样既能给同一 override 传不同调优参数，又不必在核心仓增加任何厂商专属 Config 字段。
- **精确匹配 `exact=True`**：
  - 默认 `exact=False` 会匹配 `target` 及其所有子类。若替换内核只满足基类契约（如 `fused_swiglu` 目标 `SwiGLU.Config`、`higher_precision_rms_norm` 目标 `RMSNorm.Config`），必须设 `exact=True`，避免误伤已经特化的子类（如 `ClampedSwiGLU.Config` 或已经被 transform 转换过的量化 Linear）。
- **与 `spmd_types` / 并行 / Checkpoint 的协作**：
  - 自定义 NPU/Triton 算子对 `spmd_types` 类型传播是黑盒。参考 `higher_precision_rms_norm.py:591-594`：在工厂函数里将 `sharding_config = replace(sharding_config, local_spmd=True)`，让 `Module._parallelize()` 按该模块声明的输入输出布局自动包裹局部 SPMD 区域；或像 `fused_swiglu.py:345-356` 用 `spmd.local_map`。
  - 若替换模块带参数却丢失了 `sharding_config`，在开启 TP/EP 时 `Module._parallelize()`（`module.py:379-388`）会直接抛 `RuntimeError`，杜绝静默复制。
  - 原生 DCP checkpoint 直接存物理参数布局；对外格式（如 HF 权重名拆分/合并）统一放在模型级 `BaseStateDictAdapter`，不在模块上挂钩子硬拼拷贝。

### 2.6 Transform vs Override 选型决策（面向 `torchtitan-ascend`）

| 场景（`torchtitan-ascend` 常见 PR） | 正确落点 | 原因 |
|---|---|---|
| NPU 融合 RMSNorm / RoPE / SwiGLU / 融合 Router / 融合 MLA | `@override`（放外部包 `torchtitan_ascend`）+ `torch.library.custom_op` + `derive()` + `exact=True` + `local_spmd=True` | 硬件专属算子、可选加速、不能污染核心模型代码 |
| NPU 整块融合 MoE（融合 dispatch-compute-combine） | `@override(target=MoE.Config)` | 跨越多个子节点的硬件大融合区域 |
| 替换 Ascend 专用优化器 / DataLoader / Loss | `@override`（目标如 `OptimizersContainer.Config`） | Transform 只看 `model`，只有 Override 覆盖整棵 `Trainer.Config` |
| 新增 NPU CP Attention 实现（如 NPU Ring / Ulysses） | 继承 `CPInnerAttention`（及对应 `InnerAttention`），直接传给内置 `ContextParallelTransform(inner_attention_map=...)` | 复用核心 CP 校验与 `TransformRelations`（保证先于 LoRA 执行、不误伤 vision encoder），零改核心代码 |
| 需要改变模型级训练/并行语义，且必须与量化/LoRA/CP 声明先后顺序或互斥关系，或在 RL 中对 trainer/generator 差异化配置 | 自定义 `ModelConfigTransform` 子类 + 重写 `contribute_relations` | 需要 `TransformRelations` 拓扑排序、冲突拒绝或按角色（trainer vs generator）分别施加 |
| 在已有上游 recipe 上临时把已转好的 CP Attention 换成 NPU 版本（不改 recipe） | `@override(target=<具体 CPInnerAttention.Config>, exact=True)` | Override 跑在 Transform 之后，看到的是已转换为 CP 的配置树，且替换后会重跑 `validate_context_parallel` |

## 3. 代码落点速查表

- `torchtitan/config/configurable.py`：`Configurable.Config.traverse`（L82–L148）、`Configurable.Config.build`（L150–L173）、`Configurable.__init_subclass__`（L175–L194）
- `torchtitan/config/loader.py`：`ConfigLoader.load`（L39–L61）
- `torchtitan/trainer.py`：`Trainer.__init__`（L154–L165，deepcopy `model` 并调用 `apply_overrides`）
- `torchtitan/rl/controller/controller.py`：`Controller.Config.resolve_overrides`（L439–L446）
- `torchtitan/config/transform/base.py`：`ModelConfigTransform`（L24–L46）、`convert_config_type`（L49–L63）
- `torchtitan/config/transform/apply.py`：`_resolve_relations`、`_ordered`、`_reject_conflicts`、`transform_model_config_`、`apply_transforms`（L30–L125）
- `torchtitan/config/transform/relations.py`：`_BUILTIN_PRECEDES`（L32–L47）、`_BUILTIN_CONFLICTS`（L50–L66）、`TransformRelations`（L69–L103）
- `torchtitan/config/transform/context_parallel.py`：`ContextParallelTransform`（L30–L106）
- `torchtitan/config/validation.py`：`validate_context_parallel`（L307–L380）
- `torchtitan/config/override.py`：`OverrideConfig`（L65–L94）、`parse_cli_imports`（L97–L128）、`@override`（L169–L240）、`derive`（L243–L304）、`_collect_claims`（L379–L403）、`_check_node_conflicts`（L406–L439）、`apply_overrides`（L442–L520）
- `torchtitan/models/base/module.py`：`Module._parallelize`（L350–L405）
- `torchtitan_recipes/models/muse_glimmer.py`（L97–L169）& `kimi_k3.py`（L388–L430）：`ContextParallelTransform` 实战
- `torchtitan_recipes/overrides/fused_swiglu.py`（L310–L366）、`higher_precision_rms_norm.py`（L552–L605）、`fused_mla.py`（L1083–L1112）：`@override` 实战

## 4. 关键数字与硬约束

| 项目 | 约束 / 值 | 来源 |
|---|---|---|
| 内置 Transform 数量 | 8 个核心类（含 `QuantizationTransform` 下的 4 个量化子类，共 11 个具体类：`ContextParallelTransform`、`AsyncTensorParallelTransform`、`DistMoeTransform`、`TokenDispatcherTransform`、`DisableMoELoadBalancingTransform`、`BatchInvariantFlexTransform`、`LMHeadFP32OutputTransform`、`LoRATransform`、`MXFP8LinearTransform`、`MXFP8GroupedLinearTransform`、`NVFP4LinearTransform`、`NVFP4GroupedLinearTransform`） | `torchtitan/config/transform/__init__.py` |
| 内置先后规则数 | 5 条有向边（全部指向 `LoRATransform` 或 `LMHeadFP32OutputTransform`） | `torchtitan/config/transform/relations.py:32-47` |
| 内置互斥冲突对数 | 5 对（含 `LoRATransform` 自身互斥） | `torchtitan/config/transform/relations.py:50-66` |
| CLI 支持参数数 | 仅 7 个（`--module`、`--config`、`--override`、`--comm-backend`、`--output-dir`、`--resume-step`、`--print-config`），刻意不提供通用 `--section.option` | `torchtitan/config/loader.py:64-106` |
| Muse Glimmer 30B CP 示例度 | AllGatherKV 配 `cp=8`（带 `HeadTailCPLoadBalancer`），Ulysses 配 `cp=2`（2 个 KV 头限制，`load_balancer=None`） | `torchtitan_recipes/models/muse_glimmer.py:116-169` |
| `override.py` FQN 冲突判定复杂度 | 同节点检查 $O(N)$ 哈希表，祖先检查 $O(N^2)$ 双循环（节点数量级为百级） | `torchtitan/config/override.py:415-439` |

## 5. 常见误解与澄清

1. **误解一：「Override 就是新版的 Transform，以后什么都写 Override」**
   - 澄清：`OVERRIDE.md` 明确区分两者。Transform 负责核心、可组合、由框架担保不变量的改写（如 CP、量化、LoRA、Batch-Invariant），并且拥有 `TransformRelations` 的 DAG 排序与冲突检查；Override 负责免改核心仓的替代实现，框架**不保证**任意 override 之后核心性质仍成立。
2. **误解二：「在 `torchtitan-ascend` 里可以 import 时自动检测 NPU 然后把算子全替换了」**
   - 澄清：违背 `OVERRIDE.md` 第一条原则（Explicit opt-in & provenance check）。即使一个模块注册了多个 `@override`，也**只有**被显式列在 `override.imports` 里的 `module.function` 才会被 `_resolve_active` 选中执行。
3. **误解三：「Override 的 `fqns` 和 Transform 的 `fqns` 写法一样，都是 `layers.0...`」**
   - 澄清：不一样！Transform 遍历的是 `model: Module.Config`，所以 FQN 不带 `model.` 前缀（如 `layers.0.feed_forward`）；Override 遍历的是整棵 `Trainer.Config`（或 RL `Controller.Config`），FQN 从根开始（如 `model.layers.0.feed_forward` 或 `trainer.model.layers.0.feed_forward`），推荐用 `"*.layers.*"` 通配。注意 `override.py` L189 docstring 里仍残留了一句旧示例 `"layers.0.feed_forward"`，实际代码和 `OVERRIDE.md` 均以根路径为准。
4. **误解四：「两个 Override 目标类相同就会冲突」**
   - 澄清：冲突是**节点级**不是类级。两个针对 `RMSNorm.Config` 的 override 只要 `fqns` 互不相交（如偶数层 vs 奇数层）就可以共存；真正报错的是同节点或祖先-后代节点重叠。
5. **误解五：「开启 CP 只要把 `context_parallel_degree` 改成 8 就行了」**
   - 澄清：只改 degree 会被 `validate_context_parallel` 直接拦下！必须配合 `ContextParallelTransform(inner_attention_map=...)` 把每一层的 `InnerAttention` 映射成对应的 `CPInnerAttention`，并且保证 `build_model_config` 用的是新的 `parallelism`（让 `sharding_config` 一致）。
6. **误解六：「想加硬件自定义算子，直接调 TorchTitan 的 op override 接口或者在 `nn.Module` 建好后 monkey-patch」**
   - 澄清：TorchTitan 刻意不提供 op-level override API，也不鼓励构建后 patch `nn.Module`。标准链路是 `torch.library.custom_op`（配 fake + autograd）→ 封装为 `Module` 子类 → `@override` + `derive()` + `local_spmd=True` 在配置树阶段替换。

## 6. 与本专栏其他文章的接口

- 本篇是「TorchTitan 软件设计」新专栏的第 1 篇（`torchtitan-01-override-and-transform`）。
- 通用分布式并行原理（DP/ZeRO、TP/SP、PP、EP、CP 的 ring/zigzag/Ulysses 原理）已在「大模型笔记」专栏的 [并行总览](/2026/09/05/llm-parallel-overview/) 讲过，本篇讲 CP 时只做一句话带过并链接过去，聚焦 TorchTitan 如何用 `ContextParallelTransform` 把单卡注意力配置树改写成分布式 CP 配置树。
- 后续专栏篇目预留接口：
  - `Configurable` 与配置系统全貌（`ConfigLoader`、Python Recipe、校验体系）
  - `Module` 协议、`ShardingConfig` 与 `spmd_types` 声明式并行
  - `TrainingEngine`、FSDP/FlexShard 与激活重算（`ActivationRemat`）
  - Checkpoint（DCP、`BaseStateDictAdapter`）与多模态/RL 扩展

## 7. 图的建议

1. **专栏总架构图（`TorchTitanArchDiagram.astro`）**：从 CLI / Recipe → 配置树（`Configurable.Config` + `build_model_config`）→ `Transform`（模型配置树改写）→ `Override`（全配置树替换）→ `build()` 与 `Module._parallelize()`（`ShardingConfig` / `spmd_types`）→ `TrainingEngine` / Checkpoint 的完整软件分层图。支持 `highlight` prop，作为全专栏每篇开头的「你现在在这里」总图。
2. **Transform 与 Override 生命周期与作用域对照图（`ConfigPipeline.astro`）**：用 `FlowDiagram` 展示一条完整的启动流水线，清楚标出 `apply_transforms`（只改 `model`、DAG 拓扑排序、支持链式叠加）和 `apply_overrides`（遍历整棵 `Trainer.Config`、先收集再替换顺序无关、节点级冲突检查）各自落在哪个阶段、跑完后何时触发 `__post_init__()`。
3. **Transform 依赖与冲突图（`TransformDag.astro`）**：把 `relations.py` 里真实的 5 条先后边（全部汇总到 `LoRATransform` / `LMHeadFP32OutputTransform`）和 5 对互斥边画清楚，让读者一眼看懂为什么 CP/量化/Dist-MoE 必须在 LoRA 之前，以及为什么 Async TP 不能和 LoRA/量化同时开。
4. **`ContextParallelTransform` 改写配置树示意图（`CpTransformTree.astro`）**：展示一棵混合/多模态模型配置树（`vision_encoder` + `layers[0..L-1]` + `mtp_layers`），标出 `ContextParallelTransform` 刻意跳过 `vision_encoder`、遍历 decoder 层将 `InnerAttention` 按 `inner_attention_map` 替换为 `CPInnerAttention`、并对 MLA 额外修正 `wkv_b.sharding_config` 的全过程。

## 8. 待确认 / 没查到的点

- `torchtitan-ascend` 内部私有分支具体的包名或自定义目录结构无法访问（仅从公开资料见到 `torchtitan_ascend` / `torchtitan_ascend_recipes` 惯例），文中示例统一使用清晰标注的示意包名（如 `torchtitan_ascend.overrides.npu_rms_norm`），不虚构未确认的内部类名。
