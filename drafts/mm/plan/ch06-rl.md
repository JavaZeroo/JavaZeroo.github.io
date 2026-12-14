# 多模态笔记 PLAN §1 每篇要点：第 6 章 偏好对齐与强化学习

> 总表、批次、依赖与回顾框、去重主场见 [`../PLAN.md`](../PLAN.md)；图的方案见 [`figures.md`](figures.md)，易错事实见 [`pitfalls.md`](pitfalls.md)。

## 第 6 章 偏好对齐与强化学习

本章主线：把 DPO 与 GRPO 搬到 VLM 上，优化器基本不变，要重新解决的是哪些题没有梯度、视觉奖励怎么写、偏好数据会不会让模型不看图、模型在长 CoT 和工具调用里是否真的在看图。文本 RL 与 DPO 算法本身不讲，GRPO 与 DPO 的回顾框各放一处。范围以视觉为主：音频与全双工的 RL（Step-Audio-R1 的 MGRD、DuplexPO）只在 `mm-rl-cot-less-seeing` 与 `mm-full-duplex` 里做对照并给链接。阅读顺序是机制五篇在前、两篇谱系收尾（overview.md：谱系文只链接、不重推），章地图放在第一篇。

### mm-rl-question-filtering（order 0｜B3｜P1，短篇）VLM 的 RL 题目要先筛掉两类：整组同分的题与不看图也能答的题
前置：`mm-vlm-eval`、`llm-grpo`†（全专栏唯一的 GRPO 回顾框放本篇）｜站内相关：无｜并入：RL#2｜survey：vlm-rl-reasoning §1.5、§2.1、篇 3
- 开头放第 6 章的「本章地图 + 固定问题」框。
- GRPO 回顾框（`llm-grpo`† 发布前唯一一处）：组内 advantage $A_i=(r_i-\mathrm{mean}(r))/\mathrm{std}(r)$；一组全对或全错时 advantage 为 0，零优势概率 $P_0=p^G+(1-p)^G$（G = 16、p = 0.9 时 18.5% 的组整组浪费）；OVS = P(1 − P) 就是 Bernoulli 方差。这些与模态无关，llm-grpo 发布后整框换成链接。`mm-rl-visual-rewards`、`mm-hallucination` 之后的 RL 各篇、`mm-flow-grpo`、`mm-gui-agent-training` 都链到这里。
- 第一类，整组同分的题：正文只列 VLM 论文里的数字，不重推。`P0Curve`（G = 8 / 16 / 24 可调）叠加各家过滤窗口色带：Seed 0 < acc ≤ 0.75、Qwen3-VL 删 > 0.9、InternVL3.5 保留 0.2–0.8、Step3 用 24 条 rollout 判断。在线补救列一张表，每行一句：GLM 的过采样系数 $1/(1-r)$ 取 EMA、VL-Rethinker 的 SSR、R1V2 的 SSB、MMR1 的 VAS（MMR1 的方差下界定理只给结论与链接）。
- 第二类，不看图也能答的题（多模态特有）：删掉只看文本就能解的题、选择题改开放式、k1.5 删掉不写 CoT 也能猜中的题；不看图基线的度量引用 `mm-vlm-eval`。
- 感知题的准确率饱和：grounding、OCR 类题目准确率很快到顶，整组同分的比例比推理题高，所以各家把感知题单独设窗口或降采样（各家的具体做法动笔前对 survey §1.5 的出处）。
- 篇幅：短篇，按「推导折叠 + 一张图」写。

### mm-rl-visual-rewards（order 1｜B3｜P1）视觉任务的可验证奖励怎么写：IoU、匈牙利匹配、编辑距离各自被怎样钻空子
前置：`mm-coordinates`、`mm-rl-question-filtering`｜站内相关：无｜并入：RL#1、RL#8、RL#10｜survey：vlm-rl-reasoning §1.4、§2.2、§2.6、篇 2/9/12；video §2.9
- 框的奖励按机制由简到繁排（不是时间顺序）：IoU → GIoU（MiMo-VL）→ 阈值计数（GLM）→ soft F1 + 匈牙利匹配（Perception-R1、K2.5）→ 重复框惩罚（Keye-VL-2.0 式 8）。按发表时间是 IoU → 匈牙利匹配（Perception-R1，2025-04）→ GIoU（MiMo-VL，2025-06）→ 阈值计数（GLM-4.1V，2025-07）→ soft-F1（K2.5）→ 重复框惩罚（Keye-VL-2.0），正文写清用的是哪种顺序。推导：IoU 与 GIoU 的定义，框不相交时 GIoU 仍给出方向；多目标奖励写成二分图最大权匹配；用 max(|预测|, |GT|) 作分母为什么能防刷框（GLM Table 1 的分母是预测框还是 GT 框，待核实）。
- 其他输出：OCR 用归一化编辑距离；计数用绝对差或精确匹配；点用高斯距离；分割把多边形转成 mask 再算 IoU；时序定位用 tIoU（时间戳的输出格式见 `mm-video-time`，指针）。
- 被钻空子的实例：GLM 的计数题回答「0 到 10 之间的某个正确数字」骗过 LLM 奖励模型；一个任务的奖励漏洞拖垮所有领域；刷框；选择题与易猜题的假阳性（k1.5 用 N = 8 判断）。
- 多任务混训时奖励怎么对齐尺度（RL#8）：奖励统一归一到 [0, 1]（MiMo 的 RaaS）；Seed1.5-VL 的共享 critic（两路奖励归一到 [0, 1]，按 prompt 类型设不同 KL）；回答长度冲突（MiMo-VL）。课程与分域放在 `mm-rl-recipes` 的谱系边上。
- 奖励模型与 rubric（RL#10）：Seed 的生成式 RM 比 Bradley-Terry 更稳、K2.5 多套 rubric 防 hack、V-Rubrics 把参考答案拆成原子命题、VisualPRM 的 Best-of-N（8B 过程奖励，InternVL2.5-78B 在 7 个基准平均 +5.9）。
- 自监督可验证任务当数据来源：Visual Jigsaw、ViCrit、SSL-R1、Vision-Zero、Seed 的找不同。Visual-RFT 置信度奖励在期望上的含义还需推严，标「这是我的解读」。
- 图：预测框平移时 IoU / GIoU / 阈值奖励的曲线；多刷框时召回式分母与 max 分母的得分对比。

### mm-hallucination（order 2｜B3｜P1）VLM 幻觉的来源、度量与补法：多模态偏好对齐在 RLHF / DPO 上改了四处
前置：`mm-vlm-eval`、`llm-dpo`†（全专栏唯一的 DPO 回顾框放本篇）｜站内相关：无｜并入：RL#6｜survey：vlm-rl-reasoning §1.8、§2.9；vlm-training 第 83、165、257 行（POPE / HallusionBench）
- 本篇是「幻觉度量与偏好对齐」的唯一主场。先排除两条：POPE F1 高 ≠ 幻觉少（永远答 yes 的 F1 ≈ 0.667 的推导在 `mm-vlm-eval`，这里引用结论，再加 yes 比例）；多模态 DPO 可以完全不用图（mDPO 的实验）。
- 幻觉从哪来：SFT 数据里图文不一致（LLaVA-RLHF Fig. 1）；语言先验（不看图也能答，度量链 `mm-vlm-eval`）；长 CoT 稀释视觉注意力（机制在下一篇 `mm-rl-cot-less-seeing`，这里一句话）。
- 怎么量：POPE 的三种负采样与 yes 比例；HallusionBench（346 图、1,129 题）的 aAcc、fAcc（同一张图上所有问题都答对才算这张图对）、qAcc（同一问题在所有图变体上都答对才算这道题对），一致性指标比单题准确率更能暴露幻觉；MMHal-Bench；R1V2 的幻觉率（同一篇里 SFT 的数字有 18.4% 与 12.1% 两处，以 Table 3 为准）。
- DPO 回顾框（`llm-dpo`† 发布前唯一一处）：DPO 损失 $-\log\sigma(\beta\log\frac{\pi_\theta(y_w)}{\pi_\text{ref}(y_w)}-\beta\log\frac{\pi_\theta(y_l)}{\pi_\text{ref}(y_l)})$ 与隐式奖励。
- 四处改动，每处一个 h2，回答「针对什么问题、改了损失或数据的哪一项、降了多少幻觉」：
  - 奖励模型看不到事实：LLaVA-RLHF 的 Fact-RLHF 让奖励模型额外看到 caption 或选择题标准答案（10K 人类偏好）。
  - 整句偏好太粗：RLHF-V 人工逐段改正幻觉，DDPO 把整句对数概率换成 $\frac1N[\sum_{y_u}\log p+\gamma\sum_{y_c}\log p]$，$N=|y_u|+\gamma|y_c|$，改正段权重 γ > 1；推导这个加权怎样改变梯度在两类片段上的分配。1.4K 数据使物体幻觉率降 34.8%。
  - 标注太贵：RLAIF-V 的去混杂候选生成（同条件多次采样）+ 分而治之（拆成原子 claim 打分），7B 物体幻觉降 80.7%、整体降 33.7%；POVID 用注入幻觉的回答和加噪图像造负样本。
  - DPO 不看图：mDPO 发现去掉所有图像做 DPO，MMHal-Bench 分数和带图差不多；推标准 DPO 的梯度里图像只作为条件出现，偏好对之间的差异能靠语言区分时模型不必用图（这是我的解读）；条件偏好 $\mathcal L_{CoPO}$ 回答固定、只换图（rejected 图是随机裁掉不到 20% 的原图），再加 reward anchor。
- 三项损失合用：MPO 把 DPO（偏好）、BCO（绝对质量）、SFT（生成）按 0.8 / 0.2 / 1 加权；这些方法今天的位置：RL 前的离线阶段（InternVL3.5 Cascade 第一段、Skywork R1V2）或降幻觉专项数据（MiniCPM-V 4.5 用 RLAIF-V），配方里的位置链 `mm-rl-recipes`。
- 图：偏好对构造对照（DPO 同图换回答 vs mDPO 同回答换图）；POPE 各模型的 F1 与 yes 比例并排条形图。

### mm-rl-cot-less-seeing（order 3｜B3｜P1）CoT 越长越不看图：视觉 token 注意力占比的稀释、诊断与五类补救
前置：`mm-rl-question-filtering`、`mm-hallucination`、`mm-video-tokens`｜站内相关：无｜并入：RL#3、RL#7、VI#8｜survey：vlm-rl-reasoning §1.6、§2.3–2.4、篇 4/5；video §1.9、P9
- 现象：推理模型的幻觉更多（RH-Bench）；推理到一半去掉图像只掉约 2%（TVC）；GRPO 模型 67% 的错误来自感知（PAPO，人工看 200 个错例）。上一篇 mDPO 的「DPO 可以不看图」是同一现象在偏好对齐里的样子。
- 推导：softmax 分母随文本历史增长，视觉 token 的注意力占比（attention mass）$a_v(L)=S_v/(S_v+S_t(L))$ 约按 1/L 衰减（这是我的推导，PVM 摘要给出同样结论）。诊断：遮图、去图、RH-AUC 的梯形积分定义。
- 补救五类：改目标（PAPO 的 $KL_\text{prcp}$ 用 k3 估计 $r-\log r-1\ge 0$，最大化无上界会被 hack，用 Double Entropy 修补；PEARL、MoCA、V-Rubrics）、改 advantage（VGPO）、改输入（TVC、NoisyRollout）、改结构（PVM）、改长度（Kimi-VL 长度奖励、Vision-R1 的 PTST、MiniCPM-V 4.5 长短混合）。VGPO、PVM、MoCA 只读了摘要，写前读正文。
- 感知任务不需要长思考（RL#7）：Perception-R1 发现不思考更好；Step3-VL 的感知任务回答随 RL 变短，收益来自熵下降（Pass@N 收敛成 Pass@1）；MiniCPM-V 4.5 的长短混合模式。「RL 提升的是感知还是只是 sharpen」仍是开放问题，照写。
- 视频一节（VI#8，本专栏视频 RL 的唯一主场）：T-GRPO 用打乱帧的回答做对照，和 PAPO 遮图是同一思路；时间线索奖励；按需取帧的工具形态一句话链到 `mm-thinking-with-images`。
- 同样的稀释在音频上：Step-Audio-R1 的 MGRD 让音频推理链落到声学证据上（2511.15848，survey 只读了部分，写前读正文），一段对照。
- 图：视觉 token 注意力占比随生成长度衰减的曲线（标实证位置）；PAPO 双前向示意（原图与遮掉 60% patch 的图）；推理 / 感知任务回答长度随 RL 步数的走向。

### mm-thinking-with-images（order 4｜B3｜P1）thinking with images 的 RL：工具调用给 MDP 加了观察 token、上下文预算与截断
前置：`mm-image-tokens`、`mm-sequence-loss-packing`、`mm-rl-question-filtering`｜站内相关：无｜并入：RL#4、RL#5｜survey：vlm-rl-reasoning §1.7、§2.5、篇 6/7
- 先排除：thinking with images 不是模型画图；o3 的公开描述和主流开源复现都是用工具变换输入图像。
- 复现谱系（RL#5，流程图，边标「加了什么」）：工具调用（DeepEyes、Mini-o3、Thyme、DeepEyesV2）、潜空间视觉 token（Mirage、LVR）、生成图像（MoTiF）；工业模型 Qwen3-VL、GLM-4.6V（无独立报告）、K2.5；视频上的按需取帧（FrameThinker、VITAL）。
- MDP 与 loss mask：环境返回的观察 token 不参与梯度，掩码构造引用 `mm-sequence-loss-packing`。token 预算：12,845,056 像素对应 16,384 token（N ≈ HW/28²）；Mini-o3 把每图上限降到 2M 像素以腾出轮数；V* 平均一张图约 4,532 token。
- 截断轨迹的两种处理：GLM 的 force answering 与 Mini-o3 的 over-turn masking $A'_i=M_iA_i$；推截断直接给 0 分为什么产生负 advantage 偏置（Mini-o3 组内均值与方差是否包含被掩掉的样本，待核实）。
- 工具奖励三种写法：DeepEyes 条件奖励、Pixel Reasoner 的 curiosity 奖励（约束优化经 Lagrangian 松弛得到修正奖励，式 1–5）、Qwen3-VL 的目标调用次数；温度与 off-policy（Thyme 的 GRPO-ATS）；评测诚实性（Self-Correction Mirage）。
- GUI agent 也是同一个 MDP（截图即观察、动作即工具调用），一句话指向 `mm-gui-agent-training`。
- 图：`TrajBudget`（一条轨迹的 token 账本时间线，标 32K 上限）；over-turn masking 前后的 advantage 对比。

### mm-rl-recipes（order 5｜B4｜P1）多模态 RL 配方由六个要素组成：从 R1 式复现到文本-视觉联合 RL，每个要素各加了什么
前置：`mm-training-stages`、`mm-vlm-eval`、`mm-rl-question-filtering`、`mm-rl-visual-rewards`、`mm-hallucination`、`mm-rl-cot-less-seeing`、`mm-thinking-with-images`｜站内相关：`kimi-k3-10`｜并入：RL#0、RL#9、RL#11｜survey：vlm-rl-reasoning §1.1–1.3、§1.9、§2.7–2.9、篇 1/10/11
- 本章收尾的谱系篇，不在阅读路径里当入口（章地图在 `mm-rl-question-filtering`）。按 overview.md 写：配方谱系流程图，每条边标「加了什么」，节点可点到 h2；时期只用流程图的颜色区分，不按时间分节。三个时期：2025-02–05 的 R1 式复现（Visual-RFT、Vision-R1、VL-Rethinker、Perception-R1、NoisyRollout）；2025 年的工业配方（2025-01 的 k1.5 到 2025-08 的 InternVL3.5：Seed1.5-VL、MiMo-VL、GLM-4.1V）；2025-11 起的文本-视觉联合 RL 加 agentic（Qwen3-VL、Step3-VL-10B、K2.5、GLM-5V-Turbo、Keye-VL-2.0）。
- 按配方要素分 h2，每节回答本章固定问题，推导只链前五篇：
  - 奖励构成：可验证奖励、奖励模型、rubric 怎么组合（机制链 `mm-rl-visual-rewards`）。
  - 筛题：窗口与在线补救（链 `mm-rl-question-filtering`）。
  - 冷启动（本专栏长 CoT 冷启动数据构造的唯一主场）：Vision-R1 用 DeepSeek-R1 做 modality bridging 造 200K 条，冷启动后出现「正确答案集中在短 CoT」的问题，用 PTST 逐步放宽长度上限；R1-OneVision 把图转成形式化文本描述；Open Vision Reasoner 先做大规模纯语言冷启动，再做近 1000 步多模态 RL；全开源配方 OpenMMReasoner（874K SFT + 74K RL）、MMR1（1.6M 冷启动）。冷启动在训练阶段里的位置链 `mm-training-stages`。zero-RL 出「aha」的公开复现有 VisualThinker-R1-Zero（Qwen2-VL-2B，SAT 空间推理，2503.05132）和 MM-Eureka-Zero-38B（InternVL2.5-Pretrained-38B，8K 张 K12 数学图文题，2503.07365v1），都限于单一任务域；工业配方都有冷启动。
  - 离线偏好阶段：MPO 在 InternVL3.5 Cascade RL 第一段的位置（机制链 `mm-hallucination`）。
  - KL 与熵：各家的取值；K2.5 的 token 级 log-ratio 掩码与 PPO clip 的区别属于文本 RL 算法，只写一句并链 `llm-grpo`†。
  - RL 阶段 ViT 是否冻结（只确认了 Step3-VL、R1V2 冻结，R1V3 有消融，其余写「未说明」）。
  - 课程、分域与文本-视觉联合：K2.5 按能力而不是按模态分域、Keye-VL-2.0 先训专家再蒸馏、GLM-5V 发现 RL 没覆盖的能力可能下降。
- 算力账：InternVL3.5 Cascade RL 的 GPU 时账（0.3K / 5.5K / 11.0K / 5.8K GPU·h 对应 56.3 / 57.3 / 58.2 / 60.3）与 GPU 时-分数散点。
- 末尾讲主流框架怎么表达（RL#9、RL#11，移植自 modality 的动手篇）：EasyR1 / verl 里 `multi_modal_data` 的路径（dataset → vLLM rollout，min/max_pixels 默认 262,144 / 4,194,304 → actor 前向重算 ViT）；纯文本 batch 也做一次 dummy ViT 前向（动机待找 commit 或 issue，正文标注）；GLM-5V-Turbo 的 ViT 重算加 offload 与按 ViT token 联合装箱；K3 第 10 篇的 co-located RL 只链接。配图：一张图在 RL 一步里经过的模块时序。
- 最后放十家配方对照表，列就是上面六个要素：算法、KL / 熵、奖励构成、筛题窗口、RL 阶段 ViT 是否冻结、冷启动。

### mm-gui-agent-training（order 6｜B4｜P2）GUI agent 的训练配方从 grounding 数据走到多轮 RL：每一步加了什么数据和训练阶段
前置：`mm-gui-agent-step`、`mm-thinking-with-images`、`mm-rl-question-filtering`｜站内相关：无｜并入：DG#6｜survey：docs-grounding-agents §1.3、D9、A8，以及第 59 行的多轮 RL 与环境规模表
- 本章第二篇谱系文。按 overview.md 写：配方流程图，每条边标「加了什么」，节点可点到 h2；每个配方要素占一个 h2，回答同一组问题：加了什么数据、什么训练信号、环境规模多大、用什么分数验证（分数怎么读链 `mm-gui-agent-step`）。
- grounding 数据：SeeClick（2401.10935）→ OS-Atlas（2410.23218）/ UGround（2410.05243）的 GUI 截图 grounding 数据（本专栏 GUI grounding 与轨迹数据的唯一主场；自然图像与文档的 grounding 数据在 `mm-vlm-data`）。
- 分阶段训 grounding 与 planning：Aguvis（2412.04454）。
- 思考与反思轨迹：UI-TARS 的感知数据、ActRe 反向标注 thought、反思轨迹 + DPO（DPO 回顾框链 `mm-hallucination`）。
- 多轮 RL：UI-TARS-2 的数据飞轮、Decoupled GAE 与长度自适应 λ（policy 与 critic 的 λ 解耦，形式对原文）、value pretraining、clip higher、异步 rollout、参数插值合并 $\theta=\sum_k\alpha_k\theta_k$。MDP 本身引用 `mm-thinking-with-images`。
- 合成任务与大规模环境：OpenCUA（2508.09123，AgentNet 22.6K 人工任务、3 个 OS、200+ 应用）、EvoCUA（2601.15876，合成任务 + 自动 validator 的演化循环，OSWorld 56.7）、Qwen-UI-Agent（2607.28227，GUI 与 CLI 交错的统一动作空间、超过 100 轮、超过 10,000 个并发环境的在线 RL）。
- 末尾讲主流框架怎么表达：多轮 rollout 与环境接口在 verl 等框架里的写法（动笔前核实）。
