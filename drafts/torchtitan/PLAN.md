# TorchTitan 软件设计专栏：写作大纲

> 目标读者：参与 `torchtitan-ascend`（或其他硬件后端适配、二次开发）的训练框架工程师。在动手写第一个 PR 之前，先对齐 TorchTitan 的软件分层与扩展哲学，避免把硬件判断、monkey-patch 或过程式补丁直接塞进核心代码。
> 代码基线：`https://github.com/pytorch/torchtitan` main 分支 commit `fc475e1f87130d592c99ab3d42b7e216748ec310`。
> 精读笔记：`drafts/torchtitan/refs/`。

## 0. 专栏定位与篇目规划

本专栏不重复讲解分布式并行的基础算法原理（DP/ZeRO、TP/SP、PP、EP、CP 的数学与通信原理已在「大模型笔记」专栏讲解，文内只链接），专注拆解 **TorchTitan 的软件工程设计**：每层抽象管什么、不该管什么、扩展点开在哪里、违反约束时会踩什么坑。

| # | 文件 | 标题 | 所属章节 | 对应源码目录 | 主要图 | 状态 |
|---|---|---|---|---|---|---|
| 0 | `torchtitan-00-overview` | 总览：从 `train.py` 到 `train_step()`，一张图看懂 TorchTitan 训练全流程 | 总览 | `train.py`、`trainer.py`、`training_engine.py`、`models/base/model.py` | `TorchTitanArchDiagram`、`TrainingLifecycle`、`TrainerEngineSplit` | 已写 |
| 1 | `torchtitan-01-override-and-transform` | Override 与 Transform：不改核心代码怎么改模型和算子 | 配置与扩展 | `config/{configurable,loader,override}.py`、`config/transform/`、`config/validation.py` | `TorchTitanArchDiagram`、`ConfigTreeBridge`、`TransformDag`、`CpTransformTree`、`OverrideMechanism` | 已写 |
| 2 | `torchtitan-02-config-and-recipes` | Python Recipe 与 `Configurable`：为什么删掉通用 CLI 参数 | 配置与扩展 | `config/{configurable,loader,configs,validation}.py`、`torchtitan_recipes/` | `Configurable` 生命周期与校验层次图 | 待写 |
| 3 | `torchtitan-03-module-and-sharding` | `Module` 协议、`ShardingConfig` 与 `spmd_types`：告别模型专属 `parallelize_fn` | 模块与并行 | `models/base/{module,sharding,model}.py`、`distributed/spmd_types.py` | `Module._parallelize()` 状态分布与边界检查图 | 待写 |
| 4 | `torchtitan-04-storage-sharding-and-remat` | 存储分片（FSDP / FlexShard）与激活重算（ActivationRemat） | 模块与并行 | `distributed/{fsdp,flex_shard,storage_sharding,activation_remat}` | 参数生命周期与 remat 区域匹配图 | 待写 |
| 5 | `torchtitan-05-engine-and-checkpoint` | `TrainingEngine` 解耦与 Checkpointer（DCP + `BaseStateDictAdapter`） | 引擎与周边 | `trainer.py`、`training_engine.py`、`components/checkpointer/`、`rl/` | Trainer / Engine / RL 复用边界与权重映射图 | 待写 |

## 1. 第 1 篇要点清单（`torchtitan-01-override-and-transform`）

全部对应 `refs/override-and-transform.md`：

1. **开篇动机与总图**：为什么 `torchtitan-ascend` 的 PR 容易「水土不服」——习惯在模型里加 `if is_npu` 或在 `nn.Module` 建好后 monkey-patch，而 TorchTitan 的第一条设计哲学是 **Config-driven build**：结构修改全部落在 `build()` 之前的纯 Python `Configurable.Config` 树上。放 `TorchTitanArchDiagram` 并高亮 `transform` 与 `override`。
2. **两套机制的全景定位（先分清边界再看细节）**：放 `ConfigPipeline` 图展示从 CLI / Recipe → `apply_transforms` → `ConfigLoader.load` → `Trainer.__init__` / `apply_overrides` → `build()` / `Module._parallelize()` 的完整时间线。用一张对比表讲透 Transform 与 Override 在定位、时机、作用域（`model` vs 整棵 `Trainer.Config`）、激活方式、顺序策略与不变量承诺上的 6 处核心差异。
3. **Transform 机制怎么工作**：
   - `ModelConfigTransform` 接口与 `apply_transforms`（深拷贝 + 拓扑排序 + `__post_init__`）vs `transform_model_config_`（原地改写，如 `kimi_k3.py` 在 `Trainer.Config` 构造前调用）。
   - `convert_config_type` 强制子类继承的设计意图：保护前序 transform 叠加的字段与包装。
   - `TransformRelations` 的 DAG 拓扑排序与互斥冲突检测（配 `TransformDag` 图展示 `relations.py` 里真实的 5 条先后边与 5 对冲突边），以及外部仓扩展钩子 `contribute_relations` 与单向依赖铁律。
4. **实战拆解：`ContextParallelTransform` 与 CP 用法**：
   - 职责切分：`build_model_config` 决定注意力算法与元数据格式，CP Transform 只负责特化为 `CPInnerAttention` 分布式执行。
   - 逐行拆解 `context_parallel.py` 四个关键设计：类型检查、只遍历 `layers + mtp_layers` 刻意跳过 `vision_encoder`、`convert_config_type` 强校验防止混合模型漏配、MLA 的 `wkv_b.sharding_config` 随 AllGatherKV（`spmd.R`）/ Ulysses（`spmd.S(0)`）自动修正（配 `CpTransformTree` 图）。
   - 真实 recipe 用法（`muse_glimmer.py` 的 AllGatherKV cp=8 vs Ulysses cp=2 与 `HeadTailCPLoadBalancer`；`kimi_k3.py` 混合 KDA+MLA 与多 transform 组合）与 `validate_context_parallel` 校验闭环。
   - 提醒一个易踩坑：改并行度时要重新 `build_model_config(..., parallelism=...)`，Transform 从不重算全模型 `sharding_config`。
5. **Override 机制怎么工作**：
   - 三类动机（硬件专属算子、跨节点大融合区域、团队低成本实验）与明确非目标（不提供 op-level override API，自定义算子走 `torch.library.custom_op` + fake + autograd + `Module` 包装）。
   - 核心原则：显式 opt-in（拒绝按硬件自动生效）、按 `module.function` 精确 provenance 激活、`fqns` 实例级选择与节点级冲突检测（同节点 / 祖先-后代冲突报错，互不相交的同类节点可共存）、先收集全部 claims 再一次性替换（顺序无关、不重遍历）。
   - `derive()` 的版本健壮性（为什么禁止手写逐字段拷贝）、`exact=True` 防误伤子类、per-entry kwargs（Python tuple 与 CLI `--override 'target={"k": v}'`）与 `fqns` 根路径差异（含 RL `trainer.model.*` / `generator.model.*` 双模型陷阱）。
   - 结合官方样板 `fused_swiglu.py`、`higher_precision_rms_norm.py`、`fused_mla.py` 讲透三个真实落地细节：`local_spmd=True` / `spmd.local_map` 过 SPMD 边界、与 `CPInnerAttention` 组合、Checkpoint 原生布局与 `BaseStateDictAdapter` 边界。
6. **给 `torchtitan-ascend` 同事的选型清单与 PR 红线**：
   - 什么时候用 `build_model_config`、什么时候用 `Transform`（以及 NPU CP Attention 如何直接复用 `ContextParallelTransform`）、什么时候用 `@override`。
   - 四条 PR 反模式红线与对应改法（附极简 Ascend RMSNorm override 与 NPU CP Attention 接入示例骨架）。

## 2. 图清单（组件放在 `src/components/torchtitan/`）

| 组件名 | 表达的机制 | 复用方式 |
|---|---|---|
| `TorchTitanArchDiagram.astro` | TorchTitan 软件分层总架构图（Recipe/Config → Transform → Override → `build()`/`_parallelize()` → Engine/Checkpoint），支持 `highlight` 与可点击 `LINKS` | 全专栏每篇开头复用 |
| `ConfigTreeBridge.astro` | `build()` 前纯 Python `Trainer.Config` 树到 `build()` 后 `nn.Module` 与 `Module._parallelize()` 的映射对照图 | 第 1 篇 |
| `TrainingLifecycle.astro` | 一次完整训练的 6 阶段端到端流程（`train.py` → `ConfigLoader` → `Trainer.__init__` → `TrainingEngine` → `_initialize_model` → `trainer.train()`），标出 Transform / Override 切入点与生效点 | 第 0 篇 |
| `TrainerEngineSplit.astro` | `Trainer` 与 `TrainingEngine` 职责拆分、`BaseModel.parallelize()` 严格四步顺序，以及单步 `train_step()` 内的数据流转 | 第 0 篇 |
| `TransformDag.astro` | `relations.py` 内置的 5 条先后边与 5 对互斥冲突边，展示 `TransformRelations` 如何自动排序与拒错（手绘 SVG） | 第 1 篇 |
| `CpTransformTree.astro` | `ContextParallelTransform` 遍历多模态/混合注意力配置树：跳过 `vision_encoder`、按表替换 `InnerAttention`、修正 MLA `wkv_b` 分片（手绘 SVG） | 第 1 篇 |
| `OverrideMechanism.astro` | `apply_overrides()` 四步流水线与节点级冲突检测三场景对照（同类不同节点共存 / 同节点报错 / 祖先-后代报错） | 第 1 篇 |

## 3. 本连载不讲什么

- 不重复推导标准并行算法（ZeRO、Ring Attention、1F1B 气泡公式等），统一链接「大模型笔记」专栏对应篇。
- 不贴冗长的全文件源码，每处代码摘录聚焦关键骨架，标明具体文件路径与函数名方便读者在本地仓库跳转对照。
- 不绑定某一个私有硬件 SDK 的内部 API 细节，以 TorchTitan 上游契约与公开扩展面为准。
