# 多模态强化学习与视觉推理（thinking VLM）

> 调研日期 2026-10-02。文中 arXiv 编号与标题已用 arxiv.org/abs 页面的 `citation_title` 元数据逐个核对；正文里的数字来自论文 HTML/PDF 原文（下载后 grep），出处写到节号或表号。标「我的解读」的是我自己的推理，论文没有这么写。标「未核实」的没查到一手出处。
> 本笔记只覆盖「VLM 的 RL 后训练与推理」。视觉编码器、token 数公式见同目录 `vision-encoder.md`；视频、omni、图像生成侧的 RL（Flow-GRPO 等）不在这里展开。

## 0. 这一块回答 LLM 开发者的什么问题

读者会 GRPO/PPO/DAPO，会算 advantage，知道 KL、clip、length penalty。他们把 RL 搬到 VLM 上时会撞到这几件文本 RL 里没有、或者不突出的事：

1. **奖励从哪来。** 视觉任务的答案是框、点、多边形、字符串、数量，不是一个能 sympy 比对的数。IoU、编辑距离、匈牙利匹配各自怎么写成奖励，各自会被怎样钻空子（刷框、猜数字区间）。
2. **题怎么选。** 有一类题不看图也能答对（文本可解），有一类题模型 16 次全对或全错（advantage 恒为 0）。前者会强化「不看图」的捷径，后者浪费算力。各家都有过滤规则，数字可以对照。
3. **模型到底有没有在看图。** 长 CoT 让视觉注意力随长度衰减，幻觉被放大；感知任务做 RL 后回答反而变短；DPO 在多模态偏好数据上可以完全忽略图像。这一组问题是多模态 RL 特有的，也是 2025H2–2026 论文最集中的方向。
4. **多任务混训。** 推理任务让回答变长，grounding/计数让回答变短；一个任务的奖励写坏了能把所有任务一起拖垮（GLM-4.1V 的教训）。
5. **thinking with images。** 把裁剪、放大、跑代码当工具调用以后，轨迹里多了「环境返回的图像 token」：要 loss mask、要算上下文预算、要处理被截断的轨迹，还要防止模型学会「不调工具」或「乱调工具」。
6. **系统侧。** rollout 引擎要带图推理，actor 每次前向都要重跑 ViT，ViT 训不训、connector 训不训都会影响稳定性。

一句话：多模态 RL 的优化器骨架和文本 RL 一样（各家用的仍是 GRPO / PPO / GSPO / SAPO 的变体），差别集中在「奖励怎么写、题怎么选、怎么保证模型真的在用视觉证据」。

---

## 1. 知识地图：子主题 → 核心机制 → 代表工作

### 1.1 R1 式复现期（2025 年 2–5 月）：把 GRPO 直接套到 VLM 上

| 工作 | 机制要点 | 出处 |
|---|---|---|
| Visual-RFT | 检测任务的 IoU + 置信度奖励 $R_d=R_{IoU}+R_{conf}+R_{format}$；少样本检测 COCO two-shot +21.9 | *Visual-RFT: Visual Reinforcement Fine-Tuning*, arXiv:2503.01785 (2025-03), §3 |
| VisualThinker-R1-Zero | 在 Qwen2-VL-2B **base**（无 SFT）上直接 RL（SAT 数据），复现了回答变长与「aha」；CV-Bench 59.47% | *R1-Zero's "Aha Moment" in Visual Reasoning on a 2B Non-SFT Model*, arXiv:2503.05132 (2025-03) |
| Vision-R1 | 200K 冷启动 CoT（用 DeepSeek-R1 做 modality bridging）；冷启动后出现「正确答案集中在短 CoT」的 overthinking 优化问题，用 PTST（渐进放宽长度上限）解决 | arXiv:2503.06749 (2025-03), §3.3–3.4 |
| LMM-R1 | 两阶段：先纯文本规则 RL 增强推理，再多模态泛化（3B） | arXiv:2503.07536 (2025-03) |
| MM-Eureka | 规则 RL 在多模态数学上的复现与稳定性 | arXiv:2503.07365 (2025-03) |
| R1-OneVision | 「cross-modal formalization」：把图转成形式化文本描述来构造推理数据 | arXiv:2503.10615 (2025-03) |
| OpenVLThinker | SFT 与 RL 交替迭代 | arXiv:2503.17352 (2025-03) |
| VLM-R1 | grounding/REC 上的 R1 式训练，强调 OOD 泛化 | arXiv:2504.07615 (2025-04) |
| Perception-R1 | 感知任务 RL：**显式 CoT 对感知任务不必要，不思考版本更好**；多目标奖励用匈牙利匹配；COCO2017 val 31.9 AP | arXiv:2504.07954 (2025-04), §4.2, §5.2 |
| VL-Rethinker | 提出 vanishing advantages；Selective Sample Replay（按 advantage 绝对值的 α 次方 优先回放）；Forced Rethinking（在 rollout 末尾拼接反思触发词）；发布 ViRL39K | arXiv:2504.08837 (2025-04), §3.1–3.3 |
| ThinkLite-VL | 用 MCTS 迭代次数估计题目难度做样本选择 | *SoTA with Less: MCTS-Guided Sample Selection…*, arXiv:2504.07934 (2025-04) |
| NoisyRollout | 一半 rollout 用加噪图像生成，但梯度只在干净图像条件下算；噪声强度退火；只用 2.1K Geometry3K 样本 | arXiv:2504.13055 (2025-04) |
| Skywork R1V / R1V2 | R1V：冻结 InternViT-6B + MLP adapter + 推理 LLM（QwQ-32B），不做 SFT；R1V2：MPO + GRPO + Selective Sample Buffer | arXiv:2504.05599, arXiv:2504.16656 (2025-04) |

框架：**EasyR1**（veRL 的多模态 fork，`github.com/hiyouga/EasyR1`，我看的是 2026-09-19 的 commit `602a128`），支持 Qwen2/2.5/3-VL，算法有 GRPO、DAPO、Reinforce++、RLOO、GSPO、CISPO，examples 里有 `qwen2_5_vl_7b_geo3k_sapo.sh`。

### 1.2 工业配方期（2025 年 1–9 月）：多任务、多奖励、长 CoT

| 模型 | 报告 | RL 配方关键词 |
|---|---|---|
| Kimi k1.5 | *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, arXiv:2501.12599 | 文本+视觉联合长 CoT RL；online policy mirror descent；长度惩罚；去掉易猜题（无 CoT 猜 N=8 次能对就删）；Vision RL 数据三类：真实、合成视觉推理、文本渲染成图 |
| Kimi-VL-Thinking(-2506) | arXiv:2504.07491 | 同 k1.5 的 mirror descent；长度奖励；curriculum + prioritized sampling；2506 版输出长度降约 20% |
| Seed1.5-VL | arXiv:2505.07062 | PPO 变体 + 共享 critic；RLHF（生成式 RM）与 RLVR 混合；按 prompt 类型分 KL 系数；4 轮 RFT 迭代 |
| MiMo-VL | arXiv:2506.03569 | MORL：完全 on-policy 的 GRPO（每次 rollout 后只做一步更新、无 clip、无 KL）；Reward-as-a-Service 路由 |
| GLM-4.1V-Thinking / GLM-4.5V | arXiv:2507.01006 | RLCS（离线 pass@k + 人工难度 + 在线 pass@k 的课程采样）；去 KL（原文：VLM 的 KL 比纯文本模型涨得快，压住它会限制能力，§5.3.1）、去熵损失；top-p=1；超长思考时强制插入 `</think>` 让模型作答（force answering）；按领域写 verifier |
| Skywork-R1V3 | arXiv:2507.06167 | 关键 token 熵作为 checkpoint 选择指标；RL 中 connector 必须可训 |
| InternVL3.5 | arXiv:2508.18265 | Cascade RL：离线 MPO 热身 → 在线 GSPO；GPU 时只要纯 GSPO 两轮的一半左右 |
| MiniCPM-V 4.5 | arXiv:2509.18154 | 混合 RL：rollout 中随机切换短推理/长推理模式；RLPR（概率奖励）+ RLAIF-V |
| Keye-VL 1.5 / Ovis2.5 | arXiv:2509.01563 / arXiv:2508.11737 | 本次没读正文，RL 配方**未核实** |

### 1.3 联合文本-视觉 RL 与 agentic 期（2025-11 – 2026）

| 模型 | 报告 | 关键词 |
|---|---|---|
| Qwen3-VL | arXiv:2511.21631 (2025-11) | Reasoning RL（约 30K query，SAPO）+ General RL（指令遵循、偏好、反错误先验）+ thinking with images 两阶段 |
| Step3-VL-10B | arXiv:2601.09668 (2026-01) | PPO + GAE($\gamma=\lambda=1$)；RL 全程冻结编码器；RLVR 600 iter + RLHF 300 iter + PaCoRe 500 iter；感知任务「长度递减」 |
| Kimi K2.5 | arXiv:2602.02276 (2026-02) | zero-vision SFT（只用文本 SFT 激活视觉能力）→ outcome-based visual RL → 按能力（非按模态）组织的联合 RL；视觉 RL 反而提升文本基准 |
| GLM-5V-Turbo | arXiv:2604.26752 (2026-04) | 30+ 类任务联合 RL；统一 VLM RL Gym；奖励系统与训练代码解耦；按序列长度与 ViT token 数联合装箱 |
| Keye-VL-2.0 | arXiv:2606.10651 (2026-06) | GSPO；General RL → 各领域 Specialized RL 专家 → 蒸馏回主模型；grounding 奖励带重复框惩罚 |
| 开源配方 | OpenMMReasoner arXiv:2511.16334；MMR1 arXiv:2509.21268；Open Vision Reasoner arXiv:2507.05255 | 874K 冷启动 + 74K RL；Variance-Aware Sampling；大规模纯语言冷启动后多模态 RL 近 1000 步 |

### 1.4 视觉任务的可验证奖励

- **检测 / grounding**：IoU、GIoU、阈值后计数（IoU>τ 的框数 / 总框数）、soft F1 + 匈牙利匹配、重复框惩罚。代表：Visual-RFT §3、Perception-R1 §4.2、GLM-4.1V Table 1、MiMo-VL §3.2（GIoU、点在框内）、K2.5 §4.4.2、Keye-VL-2.0 式 (8)。
- **点 / 指向**：点在框内（MiMo-VL）、高斯加权距离 + 最优匹配（K2.5）、欧氏距离衰减（Step3-VL）。
- **分割**：多边形栅格化成 mask 后算 IoU（K2.5）。
- **OCR**：$1-d_{edit}/\max(|ans|,|gt|)$（GLM-4.1V Table 1；K2.5、Perception-R1 同类）。
- **计数**：绝对差（K2.5）、精确匹配（Keye-VL-2.0、MiMo-VL）。
- **STEM / 图表**：sympy 数值容差 + LLM judge 兜底（GLM-4.1V、Seed1.5-VL）；Math-Verify（MiMo-VL）；GPT-OSS-120B 四次独立判定全一致才保留（Step3-VL）。
- **视觉谜题 / 游戏**：Seed1.5-VL 合成 20K+ 视觉谜题、「找不同」输出框；K2.5 用 Kimi K2 当谜题 verifier。
- **自监督可验证任务（不需要标注）**：ViCrit（arXiv:2506.10128，给 caption 注入错误让模型找）、Visual Jigsaw（arXiv:2509.25190，打乱图块让模型输出排列）、SSL-R1（arXiv:2604.20705，把 SSL 任务改写成可验证谜题）、Vision-Zero（arXiv:2509.25541，「谁是卧底」式自博弈）、Keye-VL-2.0 的程序化编辑图像对。
- **Rubric 奖励**：V-Rubrics（arXiv:2608.25580）把参考答案拆成原子命题，按 Visual Faithfulness / Reasoning Consistency / Instruction Following 给部分分。

### 1.5 数据与采样：让每个 group 都有梯度

- **问题**：GRPO 的 advantage 在 group 内全对或全错时为 0。GLM-4.1V §5.3.1 特别指出：去掉熵损失和 KL 后，全对/全错的 prompt 不提供任何梯度，有效 batch 随之剧烈波动。VL-Rethinker 报告 Qwen2.5-VL-72B 训练中非零 advantage 的样本比例从约 40% 掉到 20% 以下（§3.1, Fig. 2）；Skywork R1V2 报告从约 60% 掉到 40% 以下（§3.3.2）。
- **离线过滤**：Seed1.5-VL 16 次采样保留 $0<acc\le 75\%$（§4.3.1）；Qwen3-VL 16 次采样丢掉通过率 >90%（§4.4.1）；InternVL3.5 保留 0.2–0.8（§2.3）；Step3-VL 24 次 rollout 保留 some-accept（§3.2）；DeepEyes 丢 0% 和 100%。
- **在线机制**：GLM-4.1V 的过采样系数 $1/(1-\text{not\_valid\_rate})$ 取 EMA，过采样后挑「对错数最接近」的样本；VL-Rethinker 的 SSR；R1V2 的 SSB；MMR1 的 VAS（$\text{OVS}=P(1-P)$ 加轨迹多样性）；Kimi-VL 的 curriculum + prioritized sampling。
- **防捷径过滤**：k1.5 去掉选择题、判断题、证明题，且对通用 QA「不写 CoT 猜 8 次」能对就删；Seed1.5-VL 选择题改填空、删掉「只看文本或文本+caption 就能答」的题；K2.5 只用「需要视觉才能答」的 STEM 题；Step3-VL 用早期模型评估图文相关性。

### 1.6 感知与推理的拉扯

- **现象**：长 CoT 放大幻觉（*More Thinking, Less Seeing?*, arXiv:2505.21523；提出 RH-AUC 与 RH-Bench）；推理到一半去掉图像，MathVista test-hard 只掉约 2%（TVC, arXiv:2503.13360, §2.1）；GRPO 训出的模型 67% 的错误来自感知（PAPO, arXiv:2507.06448, §2.2，人工看 200 个错例）；R1V2 观察到过度强调视觉推理会增加幻觉（§3.3.2）。
- **解释**：注意力 softmax 的分母随文本历史增长，视觉注意力被稀释（Persistent Visual Memory, arXiv:2605.00814 称之为 Visual Signal Dilution；VGPO, arXiv:2604.09349 称 temporal visual forgetting）。
- **补救**：
  - 改目标：PAPO 的 Implicit Perception Loss（最大化原图与遮挡图下的策略 KL）；PEARL（arXiv:2511.18437）先答感知 checklist，过了才更新推理；MoCA（*Bad Seeing or Bad Thinking?*, arXiv:2605.14054）用「蒙眼推理」验证感知步骤；V-Rubrics。
  - 改 advantage：VGPO 按视觉注意力激活重加权 token / 轨迹 advantage。
  - 改输入：TVC 在推理中途重新注入压缩后的图像；NoisyRollout 加噪图生成 rollout。
  - 改结构：PVM 在 FFN 旁加并行视觉检索分支。
  - 改长度：Kimi-VL 长度奖励；Vision-R1 PTST；MiniCPM-V 4.5 混合长短模式。
- **感知任务不需要长思考**：Perception-R1 §5.2；Step3-VL §5.2「Distinct Length Dynamics」写 RL 在感知任务上的收益来自熵下降，「把 Pass@N 收敛成 Pass@1」，回答变短；*Stop Thinking, Start Looking*（arXiv:2607.14682）发现开推理的模型在文档 grounding 上会自己压缩掉推理，最后比不推理的还差；*The Role of Entropy in Visual Grounding*（arXiv:2512.06726）专门分析 grounding 任务的熵。

### 1.7 Thinking with images：把看图变成动作

- **起点**：OpenAI *Thinking with images*（2025-04-16，openai.com/index/thinking-with-images/）：o3/o4-mini 在 CoT 中「用工具变换用户上传的图像」，可裁剪、放大、旋转等；V* 上 95.7%；列出的局限是工具调用冗余导致 CoT 过长、基础感知错误、可靠性。
- **前身（非 RL）**：V*/SEAL（arXiv:2312.14135，引导式视觉搜索，V* Bench 191 张 SA-1B 图，平均 2246×1582）；Visual Sketchpad（arXiv:2406.09403）；ZoomEye 等免训练方法。
- **RL 复现谱系**：

| 工作 | 动作空间 | RL 关键设计 | 出处 |
|---|---|---|---|
| DeepEyes | grounding 后裁剪 | 无冷启动端到端 GRPO；条件工具奖励 $\mathbb{I}_{R_{acc}>0}R_{tool}$；观察 token 做 loss mask；V* 90.1% | arXiv:2505.14362, §3, §4.3 |
| Chain-of-Focus | 自适应搜索 + 放大 | SFT + RL | arXiv:2505.15436 |
| GRIT | 推理中输出框（不真的裁剪） | grounded reasoning RL | arXiv:2505.15879 |
| OpenThinkIMG | 多种视觉工具 | V-ToolRL | arXiv:2505.08617 |
| Active-o3 | 主动感知（选区域） | 纯 RL | arXiv:2505.21457 |
| Pixel Reasoner | zoom-in、select-frame | 7.5K 冷启动轨迹；curiosity 奖励（由带约束优化的 Lagrangian 松弛得到） | arXiv:2505.15966, §4 |
| ViGoRL | 每步推理锚定到坐标 | grounded RL | arXiv:2505.23678 |
| Mini-o3 | 多轮裁剪，测试时可到几十轮 | VisualProbe 4K 训练集；6K 冷启动轨迹；over-turn masking；最大像素降到 2M 以腾出轮数 | arXiv:2509.07969, §3 |
| Thyme | 生成并执行 Python（裁剪、旋转、增强、计算） | 500K SFT；GRPO-ATS：代码 token 温度 0、文本温度 1 | arXiv:2508.11630, §4.3 |
| DeepEyesV2 | 代码执行 + 网页搜索 | 发现纯 RL（DeepEyes 式）在工具调用上不稳，需要冷启动；RealX-Bench | arXiv:2511.05271 |
| Qwen3-VL §4.5 | 视觉 agent（think→act→analyze→answer） | 10K 冷启动 → 32B 上多轮工具 RL → 蒸馏 120K 轨迹 → Qwen3-VL 上再 SFT+RL；三个奖励含「工具调用次数接近专家估计值」 | arXiv:2511.21631, §4.5 |
| GLM-4.6V | 原生多模态 function calling（图像可作为工具参数） | 2025-12-08 发布（媒体报道）；RL 细节**未核实** | VentureBeat / MarkTechPost 报道 |
| Gemini 3 Flash Agentic Vision | Think–Act–Observe，Python 代码执行 | 2026-01-27 Google 博客；称多数视觉基准提升 5–10%；训练细节未公开 | blog.google（agentic-vision-gemini-3-flash） |
| MAPO | 要求模型描述工具返回的图像，按描述与观察的语义一致性调 advantage | 解决「文字推理看着对、视觉动作做错」 | arXiv:2604.06777 (2026-04) |
| Foveated Reasoning | 低分辨率全图 + 按需取高分辨率区域，注入同一条解码轨迹 | RL 中惩罚「全都看」的平凡解 | arXiv:2604.21079 (2026-04) |

- **潜空间视觉推理**：Mirage（*Machine Mental Imagery*, arXiv:2506.17218）、*Latent Visual Reasoning*（arXiv:2509.24251）、DeepLatent（arXiv:2606.00562，并行生成 2D latent，嵌入空间里做连续动作 RL）。
- **生成图像来思考**：*Thinking with Generated Images*（arXiv:2505.22525）；MoTiF（arXiv:2606.12886）指出交错推理中的 Modal Isolation。这条线与「生成」子领域交叉。
- **综述**：*Thinking with Images for Multimodal Reasoning: Foundations, Methods, and Future Frontiers*, arXiv:2506.23918。
- **评测诚实性**：*Iterative Visual Thinking and the Self-Correction Mirage in VLM Grounding*（arXiv:2606.13156）：迭代修框的 +2.4pp Acc@0.5 来自「每条轨迹取离 GT 最近的一步」这个预言机，换成不看标签的停止规则后增益消失；自验证置信度与正确性相关系数约 0.22。

### 1.8 偏好对齐与幻觉（RLHF / DPO 系）

| 工作 | 机制 | 出处 |
|---|---|---|
| LLaVA-RLHF | Fact-RLHF：奖励模型额外看到图像 caption 或选择题标准答案，缓解 reward hacking；10K 人类偏好；MMHal-Bench | arXiv:2309.14525 |
| RLHF-V | 人工逐段改正幻觉；DDPO 给改正段加权 $\gamma>1$；1.4K 数据使物体幻觉率降 34.8% | arXiv:2312.00849, §3.1 |
| Silkie (VLFeedback) | GPT-4V 标注的偏好蒸馏 | arXiv:2312.10665 |
| POVID | 用注入幻觉的回答和加噪图像造负样本 | arXiv:2402.11411 |
| RLAIF-V | 去混杂的候选生成（同条件多次采样）+ 分而治之（拆成原子 claim 打分）；物体幻觉降 80.7% | arXiv:2405.17220 |
| mDPO | 发现**unconditional preference**：去掉所有图像做 DPO，MMHalBench 分数和带图差不多；加入只换图像的条件偏好对（随机裁掉 <20% 当 rejected 图）与 reward anchor | arXiv:2406.11839, §2.2, §3 |
| MPO (InternVL2-MPO) | DPO（偏好）+ BCO（绝对质量）+ SFT（生成）三项加权，$w_p=0.8, w_q=0.2, w_g=1$ | arXiv:2411.10442, 附录 |
| MM-RLHF | 大规模多模态偏好数据与 critique 奖励模型 | arXiv:2502.10391 |
| 奖励模型 | VisualPRM（8B 过程奖励，BoN 使 InternVL2.5-78B 在 7 个基准平均 +5.9，arXiv:2503.10291）；Skywork-VL Reward（arXiv:2505.07263）；VL-RewardBench（arXiv:2411.17451） | |

这些方法今天的位置：作为 RL 前的离线阶段（InternVL3.5 Cascade 第一段、Skywork R1V2）、或作为降幻觉的专项数据（MiniCPM-V 4.5 用 RLAIF-V）。

### 1.9 系统与框架

- EasyR1（见 1.1）。代码层面的多模态细节见 §2.12。
- GLM-5V-Turbo §2.4：统一 VLM RL Gym；规则 verifier 本地同步、模型 judge 异步 API；每个请求完成即回调算奖励；参考模型参数常驻 CPU、前向前异步预取；ViT/projector 单独做重算 + CPU offload；CP/TP 切分前移到数据加载阶段并与 downsample 组对齐；rollout 后按「序列长度 + ViT token 数」联合装箱；把大 Python 对象移出 GPU 通信路径省约 7 GB buffer。
- Seed1.5-VL §5.1.1：ViT 用 ZeRO 数据并行，LLM 用 4-D 并行（预训练侧，RL 侧未单列）。
- 站内已有：K3 第 10 篇（co-located RL、partial rollout、参考模型借用梯度缓冲、沙箱）；K3 第 7、8 篇（ViT 切大图、塞进流水线气泡）；K3 refs 中提到 K2.5 的 Decoupled Encoder Process；V4.1 第 8 篇 EPD 分离。

---

## 2. 值得在文章里推导的东西

### 2.1 GRPO 的零优势概率与各家过滤窗口

问题：一个 prompt 的通过率是 $p$，采 $G$ 条，group 内奖励全相同（advantage 全 0）的概率是多少？

$$P_0(p,G)=p^G+(1-p)^G$$

推导骨架：二值奖励下 $\hat A_i=(r_i-\bar r)/\text{std}$，全对或全错时分子为 0；两种情形互斥，相加。

| $p$ | $G=8$ | $G=16$ | $G=24$ |
|---|---|---|---|
| 0.05 / 0.95 | 0.663 | 0.440 | 0.292 |
| 0.10 / 0.90 | 0.431 | 0.185 | 0.080 |
| 0.20 / 0.80 | 0.168 | 0.028 | 0.005 |
| 0.25 / 0.75 | 0.100 | 0.010 | 0.001 |
| 0.5 | 0.008 | ≈0 | ≈0 |

（我自己算的。）对照各家窗口：Seed1.5-VL $G=16$ 保留 $0<acc\le 0.75$；Qwen3-VL $G=16$ 删 >0.9；InternVL3.5 保留 0.2–0.8；Step3-VL 用 24 条判 some-accept。可以看出：16 条采样下通过率 0.9 的题仍有 18.5% 的概率整组浪费，所以 0.9 是一个合理的上界。

延伸：
- MMR1 的 OVS $=P(1-P)$ 正是 Bernoulli 奖励方差，在 $P=0.5$ 取最大；MMR1 声称「奖励方差下界了期望策略梯度的大小」（§4.2 Variance–Progress Theorem，附录 A.2 用 Efron–Stein 下界证明）。文章里可以只推「梯度 $\propto \sum_i \hat A_i\nabla\log\pi$，方差为 0 时为 0」这一侧，下界留作结论框。
- GLM-4.1V 的过采样：若一批里无效样本比例是 $r$，要凑够同样多有效样本需要放大 $1/(1-r)$ 倍。$r=0.2,0.4,0.6$ 对应 1.25、1.67、2.5 倍。GLM 对它取 EMA 作为下一轮的过采样系数，再从过采样结果里挑对错数最平衡的样本（§5.3.1，原文 "expansion_ratio = 1/(1 − not_valid_sample_rate)"）。
- SSR 的回放概率 $P(j)=|\hat A_j|^\alpha/\sum_k|\hat A_k|^\alpha$（VL-Rethinker 式 (1)）——和 Prioritized Experience Replay 同形，可以一句话连到 PER。

### 2.2 grounding 奖励：从 IoU 到「反刷框」

- IoU：$\text{IoU}=|B\cap B^*|/|B\cup B^*|$；不相交时恒为 0，没有梯度方向信息（对 RL 而言是「所有错框同分」）。GIoU：$\text{GIoU}=\text{IoU}-|C\setminus(B\cup B^*)|/|C|$，$C$ 为最小外接框，范围 $[-1,1]$，不相交时仍区分远近。MiMo-VL 用 GIoU（§3.2）。
- 多目标：预测集合 $\{y_i\}_{i=1}^N$、GT 集合 $\{z_j\}_{j=1}^M$，奖励匹配写成二分图最大权匹配 $\hat\sigma=\arg\max_{\sigma\in\Omega_N}\sum_i\Phi(y_i,z_{\sigma(i)})$，用匈牙利算法求（Perception-R1 §4.2）。
- 为什么分母要用 $\max(|\hat{\mathcal B}|,|\mathcal B|)$：Keye-VL-2.0 式 (8)
  $$R_{perc}=\lambda_F F_{soft}+\lambda_I\frac{\sum_{m\in\mathcal M}u_m}{\max(|\hat{\mathcal B}|,|\mathcal B|)}-\lambda_D N_{dup}$$
  推导：若分母只用 $|\mathcal B|$（召回式），多输出框不会降低分子、也不增加分母，于是「多刷框」严格不亏；用 $\max$ 后，预测框数超过 GT 时分母随之增大，多余框直接摊薄得分。再加重复框惩罚 $N_{dup}$。GLM-4.1V 的「IoU>τ 的框数 / 总框数」同理要看分母取哪个（Table 1 写的是 "divided by total boxes"，是否是预测框总数**未核实**）。Keye 的 grounding 专家还用「最小 IoU 作门槛、平均 IoU 作连续信号」（§4.2.3）。
- Visual-RFT 的置信度奖励：匹配上的框奖励 $c_i$，没匹配上的奖励 $1-c_i$——等价于让置信度去拟合「是否匹配上」，可以推一下它在期望上对应一个对数似然以外的校准目标（这是我的解读，需要写的时候再推严）。
- OCR：$r=1-d_{edit}(ans,gt)/\max(|ans|,|gt|)$（GLM-4.1V Table 1）。同样是 $\max$ 分母，防止输出超长串。
- 计数：GLM-4.1V §5.2 记录的 hack——训练超过 500 iter 后，计数题回答「0 到 10 之间的某个正确数字」、相对论速度题回答「非常接近光速的速度」，骗过了部分基于 LLM 的奖励模型。可以用来说明「答案抽取」和「judge 的鲁棒性」本身都是 verifier 的一部分；GLM 因此要求用 `<|begin_of_box|>` 显式标出最终答案。

### 2.3 PAPO 的 Implicit Perception Loss

问题：怎么在不加标注的前提下奖励「回答依赖图像」？

1. 定义比值 $r^{prcp}(\theta)=\pi_\theta(o|q,I)/\pi_\theta(o|q,I_{mask})$，$I_{mask}$ 是随机遮掉约 60% patch 的图。比值大说明遮图后这条回答变得不可能，即回答依赖图像。
2. 目标里加 $+\gamma\,\mathbb D_{KL}[\pi_\theta\|\pi_\theta^{mask}]$，实现为 $r-\log r-1$（Schulman 2020 的 k3 估计器）。
3. 推导 $r-\log r-1\ge0$：由 $\log x\le x-1$ 直接得到；当 $r=1$ 时取 0。
4. 这个量**被最大化**且无上界——模型可以通过让 $\pi_\theta^{mask}$ 的概率塌到极小来刷高它，论文称 KL_prcp hacking，表现为两个分布的熵同时上升。
5. 因此加 Double Entropy Loss：$-\eta_1\mathcal H[\pi_\theta]-\eta_2\mathcal H[\pi_\theta^{mask}]$。
6. 代价：每步多一次遮图前向；3B 在 2 张 H100 上每步多 67.2 s，7B 在 4 张 H100 上多 108.6 s（附录 O, Table 10）。$\gamma$ 默认 3B 取 0.02、7B 取 0.01；去掉参考 KL 时要更保守（§5.3）。

对照：mDPO 的条件偏好（§2.9）是同一个思想在离线偏好学习里的版本——「只换图像，回答不变」做对比。

### 2.4 视觉注意力稀释：为什么 CoT 越长越不看图

我的推导（PVM 论文摘要给出了同样的定性结论）：设某一层某个 query 对 $n_v$ 个视觉 key 的打分和为 $S_v=\sum_{j\in V}e^{s_j}$，对已生成的 $L$ 个文本 key 的打分和 $S_t(L)=\sum_{j\le L}e^{s_j}\approx L\bar e_t$。视觉注意力总质量
$$a_v(L)=\frac{S_v}{S_v+S_t(L)}\approx\frac{1}{1+L\,\bar e_t/S_v}$$
在打分分布不变的假设下随 $L$ 近似按 $1/L$ 衰减。要维持 $a_v$，模型必须随长度提高视觉 key 的打分（等价于 VGPO 说的「后期提高视觉期望」）。经验证据：*More Thinking, Less Seeing?* §3.1–3.2 的注意力热图；TVC 推理到一半去图只掉约 2%。

RH-AUC 的定义可以作为配套公式：按推理长度 $T$ 得到 $(R_T,H_T)$，按 $R_T$ 升序后梯形积分 $\sum_i\frac{R_{T^{(i+1)}}-R_{T^{(i)}}}{2}(H_{T^{(i+1)}}+H_{T^{(i)}})$（arXiv:2505.21523 §4）。

### 2.5 Thinking with images 的 MDP、loss mask 与 token 预算

- **MDP**：状态 = prompt + 已生成 token + 环境返回的观察（裁剪图的视觉 token + 文本）；动作仍是下一个 token，但工具调用段会触发环境转移。DeepEyes §3「Rollout Formulation」、Mini-o3 §3。
- **loss mask**：观察 token 不是策略生成的，不应有 $\nabla\log\pi$。DeepEyes「token-wise loss mask to ignore loss on observation tokens」；Thyme「sandbox outputs do not participate in training or advantage estimation」。
- **token 预算账本**（Qwen2.5-VL：patch 14、merge 2，一个视觉 token 覆盖 28×28 像素；HF `preprocessor_config.json` 的 `max_pixels=12845056`）：
  $$N_{img}\approx\frac{H\cdot W}{28^2},\quad \frac{12{,}845{,}056}{784}=16{,}384$$
  Mini-o3 说默认约 12M 像素预算下 32K 上下文放不下多少轮，于是把每张图最大像素降到 2M（约 2,551 token）；V* 平均 2246×1582≈3.55M 像素≈4,532 token（我算的）。Qwen3-VL 是 patch 16、merge 2，32×32 像素一个 token，`longest_edge=16777216` 同样对应 16,384 token。这一段可以直接引用 `vision-encoder.md` §2.1 的通用公式。
- **截断轨迹的两种处理**：GLM-4.1V 的 force answering（思考超长被截断时插入 `</think>` 逼模型作答，再按答案给奖励，§5.3.1）；Mini-o3 的 over-turn masking（下述）。前者保住样本，后者丢掉样本的梯度。
- **over-turn masking**（Mini-o3 §3.3）：撞到轮数或上下文上限的轨迹奖励置 0，标准化后得到负 advantage，等于惩罚「多看几轮」。设 completion mask $M_i\in\{0,1\}$，用 $A_i'=M_iA_i$ 替换。推导要点：(1) 截断轨迹的正确性未知，给 0 是有偏标签；(2) 训练时轮数上限 6 很小，开训时超限比例 >20%，偏置强到让模型学会「早答」；(3) 掩掉后，测试时把上限放到 32 轮，准确率随上限单调上升。可画两组 advantage 的对比。注意 baseline 仍用全组均值（包括被掩样本的 0 奖励）还是只用完成样本，论文公式里需要再核对（**未核实**细节）。
- **工具奖励的三种写法**：
  1. DeepEyes：$R=R_{acc}+R_{format}+\mathbb I_{R_{acc}>0}R_{tool}$。消融：不给工具奖励，模型很快不再调用；无条件给，调用停在低水平；条件给，调用逐渐增加且准确率最高（§4.3, Table 4/5）。
  2. Pixel Reasoner：带约束优化 $\max\mathbb E[r]$ s.t. $\text{RaPR}(x)\ge H$、$n_{vo}(y)\le N$，Lagrangian 松弛成 $r'=r+\alpha\max(H-\text{RaPR}(x),0)\mathbf 1_{PR}(y)+\beta\min(N-n_{vo}(y),0)$（§4 式 (1)–(5)）。这是本子领域里推导最完整的一个奖励设计，适合整段推。
  3. Qwen3-VL：工具调用次数接近 Qwen2.5-VL-72B 离线估计的目标次数；原因是模型会退化成「只调一次工具」来刷另两个奖励（§4.5）。
- **采样温度与 off-policy**：Thyme 的 GRPO-ATS 对代码 token 用温度 0、文本 token 用温度 1。我的解读：温度 0 采出来的 token 不是从 $\pi_\theta$（温度 1）采样，重要性比率的分母应当是实际采样分布；论文没讨论这个偏差，写文章时要标出。NoisyRollout 同理：噪声 rollout 在 $\tilde I$ 下生成，却在 $I$ 下算 $\log\pi$（论文 §2 明说只在干净图像下更新），也是一种有意的 off-policy。

### 2.6 Seed1.5-VL：PPO + 共享 critic 的混合奖励

可以推/讲清的点（§4.4）：
- 奖励来源两路：生成式 RM（只看去掉 CoT 的最终解）与 verifier，都归一到 $[0,1]$，所以一个 critic 能同时拟合两种回报；critic 从 RM 初始化，先用 SFT rollout 预热 100 步。
- KL 按 prompt 类型分：通用 prompt $10^{-5}$，可验证 prompt 0。
- 每个 prompt 的 rollout 数不同：RM 类 1 条，verifier 类 4 或 8 条——因为 PPO 有 critic，不需要 group baseline，这和 GRPO 必须多采是不同的取舍（我的解读）。
- 超参：上下文 8,192、最大输出 16,384；每 episode 4,096 条 rollout；mini-batch 512；每 episode 8 步梯度；clip 0.2；actor lr $6\times10^{-7}$、critic lr $7.5\times10^{-7}$。

### 2.7 Kimi 系：mirror descent 的闭式解与 K2.5 的 log-ratio 掩码

- k1.5 §2.3.2：目标 $\max_\theta\mathbb E[r]-\tau\text{KL}(\pi_\theta\|\pi_{\theta_i})$ 有闭式解 $\pi^*=\pi_{\theta_i}\exp(r/\tau)/Z$，取对数得 $r-\tau\log Z=\tau\log(\pi^*/\pi_{\theta_i})$，据此构造平方损失；$\tau\log Z$ 用样本均值 $\bar r$ 近似；梯度是「均值基线的策略梯度 − $\frac\tau2\nabla(\log\frac{\pi_\theta}{\pi_{\theta_i}})^2$」。Kimi-VL-Thinking 直接沿用（arXiv:2504.07491 §2.4 Post-Training Stages 中的 RL 段，式 (1)）。这是文本 RL 的内容，多模态专栏里一句话带过、链接即可。
- K2.5 式 (1)：token 级比率落在 $[\alpha,\beta]$ 之外的 token 梯度直接置 0，**不看 advantage 符号**；用来压训练/推理框架之间的 off-policy 漂移；外加 $-\tau(\log\text{ratio})^2$。和 PPO clip 的对比可以画一张「哪些 token 有梯度」的二维图（ratio × advantage 符号）。

### 2.8 Cascade RL 的算力账（InternVL3.5 Table 16，8B）

| 阶段 | GPU 时 | Overall（7 个推理基准平均） |
|---|---|---|
| Instruct（SFT 后） | – | 53.6 |
| +MPO | ~0.3K h | 56.3 |
| +GSPO 1 epoch | ~5.5K h | 57.3 |
| +GSPO 2 epochs | ~11.0K h | 58.2 |
| +Cascade RL（MPO→GSPO） | ~5.8K h | 60.3 |

推导要点：离线阶段的 rollout 来自 MMPR-v1.2（约 200K 对），可以跨模型复用，把采样成本摊掉；在线阶段数据 MMPR-Tiny（约 70K query）就是用这些已有 rollout 算出 0.2–0.8 准确率筛出来的，筛选本身也不再额外采样（§2.3 Post-Training 的数据段）。GSPO 的序列级比率 $s_i=(\pi_\theta(y_i|x)/\pi_{old}(y_i|x))^{1/|y_i|}$ 读者若已熟悉可一句带过。

### 2.9 多模态 DPO 为什么会不看图：mDPO 的条件偏好

- 标准 DPO 最大化 $\sigma(r(m,q,y_w)-r(m,q,y_l))$，$m$ 在两边相同，梯度里图像只作为条件出现；偏好对之间的差异如果纯靠语言就能区分，模型不必用图（这是我对 §2.2「DPO (No Image) 与带图分数相近」实验的解读）。
- 条件偏好：$\mathcal L_{CoPO}=-\log\sigma\big(\beta\log\frac{\pi_\theta(y_w|m_w,q)}{\pi_{ref}(y_w|m_w,q)}-\beta\log\frac{\pi_\theta(y_w|m_l,q)}{\pi_{ref}(y_w|m_l,q)}\big)$，回答固定、只换图（$m_l$ 为随机裁掉 <20% 的原图）。
- RLHF-V 的 DDPO：把整句对数概率换成 $\frac1N\big[\sum_{y_u}\log p+\gamma\sum_{y_c}\log p\big]$，$N=|y_u|+\gamma|y_c|$，改正过的片段权重 $\gamma>1$（§3.1）。

---

## 3. 关键数字

| 数字 | 条件 | 出处 |
|---|---|---|
| V* 95.7% | OpenAI o3 thinking with images | openai.com/index/thinking-with-images（2025-04-16） |
| V* 90.1%（+18.9） | DeepEyes 7B，GRPO 80 iter，256 prompt × 16 rollout，最多 6 次裁剪，KL=0，最大回答 20,480 | arXiv:2505.14362 §4.1、训练细节 |
| VisualProbe-hard 48.0 / V* 88.2 | Mini-o3 7B，Avg@32；同表 DeepEyes 35.1 / 83.3，Pixel Reasoner 28.8 / 86.3 | arXiv:2509.07969 Table 1 |
| 6 轮 / 32K / 2M 像素 | Mini-o3 RL 时的轮数上限、上下文、每图像素上限；group 16，clip 0.20/0.30，batch 256，mini-batch 32，lr 1e-6，无 KL 无熵 | arXiv:2509.07969 §4.1 |
| >20% | Mini-o3 开训时超出轮数/上下文的轨迹比例 | arXiv:2509.07969 §3.3 |
| V* 93.7 / HRBench-4K 85.3 / 8K 82.3 | Qwen3-VL-235B-A22B 带工具 | arXiv:2511.21631 §5.6 |
| ~30K RL query | Qwen3-VL Reasoning RL；16 次采样全错的题丢掉、通过率 >90% 的题丢掉 | arXiv:2511.21631 §4.4.1 |
| 10K → 120K | Qwen3-VL thinking-with-images 冷启动 → 蒸馏轨迹规模 | arXiv:2511.21631 §4.5 |
| KL 1e-5 / 0 | Seed1.5-VL 通用 prompt / 可验证 prompt 的 KL 系数 | arXiv:2505.07062 §4.4 |
| 4,096 / 512 / 8 / 0.2 | Seed1.5-VL 每 episode rollout 数 / mini-batch / 每 episode 梯度步 / clip | 同上 |
| 0 < acc ≤ 75% | Seed1.5-VL STEM 题过滤窗口（16 次采样） | arXiv:2505.07062 §4.3.1 |
| >1M / 20K+ | Seed1.5-VL STEM 图像题 / 合成视觉谜题 | 同上 §4.3 |
| 4 轮 | Seed1.5-VL RL→RFT 迭代轮数 | §4.5 |
| 0.3K / 5.5K / 11.0K / 5.8K GPU h | InternVL3.5-8B 的 MPO / GSPO 1 ep / GSPO 2 ep / Cascade | arXiv:2508.18265 Table 16 |
| ~200K 对 / ~70K query / 0.2–0.8 | MMPR-v1.2 / MMPR-Tiny / 在线 RL 准确率窗口 | arXiv:2508.18265 §2.3 |
| +16.0% | InternVL3.5 相对 InternVL3 的整体推理提升 | arXiv:2508.18265 摘要 |
| $w_p,w_q,w_g=0.8,0.2,1$ | MPO 损失权重（原始 MPO 论文） | arXiv:2411.10442 附录 |
| 1,400 iter，编码器冻结 | Step3-VL-10B RL 全程；RLVR 600 iter（512 prompt × 16，24K）；RLHF 300 iter（512 × 8，32K）；PaCoRe 500 iter（64 × 16，64K） | arXiv:2601.09668 §3.2 |
| actor 2e-6 / critic 5e-6，TIS C=8 | Step3-VL PPO 超参 | 同上 |
| 84.7→86.4 / 84.3→86.4 / 56.7→58.9 | K2.5 视觉 RL 前后的 MMLU-Pro / GPQA-Diamond / LongBench v2 | arXiv:2602.02276 Table 2 |
| 40% → <20% | Qwen2.5-VL-72B 非零 advantage 样本比例（256 步内） | arXiv:2504.08837 §3.1 |
| ~60% → <40% | Skywork R1V2 不加 SSB 时有效样本比例 | arXiv:2504.16656 §3.3.2 |
| 67% / −30.5% | GRPO 模型错误中感知错误占比 / PAPO 后感知错误减少（相对） | arXiv:2507.06448 §1, §2.2 |
| 4.4%–17.5% / 8.0%–19.1% | PAPO 相对 GRPO/DAPO 的平均**相对**增益 / 视觉依赖子集 | 同上 |
| ~2% | 推理到一半去掉图像后 MathVista test-hard 的掉点 | arXiv:2503.13360 §2.1 |
| 34.8% | RLHF-V 用 1.4K 数据降低的物体幻觉率 | arXiv:2312.00849 |
| 80.7% / 33.7% | RLAIF-V 7B 物体幻觉 / 整体幻觉降低 | arXiv:2405.17220 |
| +5.9 | VisualPRM BoN 使 InternVL2.5-78B 在 7 个推理基准平均提升 | arXiv:2503.10291 |
| 18.4% / 12.1% → 8.7% | R1V2 报告的幻觉率（文中两处给 SFT 的数字不一致：18.4% 与 12.1%） | arXiv:2504.16656 §4 |
| +10.6% | GLM-4.5V RL 带来的最大提升 | arXiv:2507.01006 Fig. 1(B) |
| 64.6→66.7 / 87.0→90.4 | MiMo-VL SFT→RL 的 MMMU / CountBench | arXiv:2506.03569 Table 2/3 |
| 2.9K→2.4K / 5.8K→4.4K | Kimi-VL-Thinking-2506 在 MMMU-val / MathVision 的平均输出长度 | arXiv:2504.07491 §4.3 |
| 33.3% | MiniCPM-V 4.5 混合模式只需这么多长推理样本就达到纯长推理的峰值 | arXiv:2509.18154 摘要 |
| +2.4pp → 0 | 迭代修框的 Acc@0.5 增益在去掉预言机选择后消失；自验证置信度 r≈0.22 | arXiv:2606.13156 摘要 |
| 4.8% / 3.2% / 7.7% | GLM-5V-Turbo RL 相对 SFT 在 RefCOCO-avg / PointBench / CharXiv 的提升 | arXiv:2604.26752 §2.3 |
| ~7 GB | GLM-5V-Turbo 把大 Python 对象移出 GPU 通信路径省下的 buffer | 同上 §2.4 |
| N=8 | k1.5「不写 CoT 猜 N 次能对」就删的阈值 | arXiv:2501.12599 §2.1 |
| 12,845,056 px = 16,384 token | Qwen2.5-VL `max_pixels` | HF Qwen/Qwen2.5-VL-7B-Instruct preprocessor_config.json |

---

## 4. 代表模型做法对照表

| 模型 | 算法 | KL / 熵 | 奖励构成 | 题目筛选 | ViT 在 RL 中 | 特有做法 | 出处 |
|---|---|---|---|---|---|---|---|
| Seed1.5-VL | PPO 变体 + critic | 通用 1e-5，可验证 0 | 生成式 RM（只看最终解）+ verifier，统一 [0,1]；格式不合规奖励置 0 | 16 采样，0<acc≤75%；删文本可解题；选择题改开放式 | 未核实 | 共享 critic（RM 初始化，预热 100 步）；RM 类 1 条 rollout、verifier 类 4/8 条；4 轮 RFT | arXiv:2505.07062 §4 |
| MiMo-VL | 完全 on-policy GRPO，无 clip | 无 KL | RLVR（Math-Verify、GIoU、计数、视频时间 IoU）+ RLHF（文本/多模态两个 BT 奖励模型）；RaaS 路由并归一到 [0,1] | 动态采样、简单题过滤 | 未核实 | 观察到推理任务 CoT 变长、grounding/计数变短，多任务难以同步提升 | arXiv:2506.03569 §3 |
| GLM-4.1V/4.5V | GRPO | 去 KL、去熵损失 | 每领域独立 verifier（Table 1）；`<\|begin_of_box\|>` 标答案 | RLCS：离线 pass@k + 人工难度 + 在线 pass@k；EMA 过采样 | 未核实 | top-p=1；clip-higher；per-sample loss；force answering；格式在 SFT 学会，不在 RL 学 | arXiv:2507.01006 §5.1–5.3 |
| InternVL3.5 | MPO（离线）→ GSPO（在线） | GSPO 无参考模型 | MPO：DPO+BCO+SFT；GSPO：规则奖励 | 0.2–0.8 | 未核实 | Cascade 节省一半 GPU 时 | arXiv:2508.18265 §2.3 |
| Qwen3-VL | SAPO | 未写 | 统一奖励框架，任务提示代替格式奖励；语言混用惩罚；General RL 用规则 + Qwen2.5-VL-72B/Qwen3 judge | 16 采样，删全错、删 >90% | 未核实 | 「反先验」任务（反直觉计数、钟表）；thinking with images 两阶段 | arXiv:2511.21631 §4.4–4.5 |
| Kimi K2.5 | token 级 log-ratio 掩码的策略梯度 + 平方正则；MuonClip | 平方 log-ratio 项（τ） | 规则 + 预算控制奖励 + GRM；视觉：soft-F1 grounding、高斯点距、多边形 IoU、NED、计数绝对差、K2 做谜题 verifier | 只用需要视觉的 STEM 题 | 未核实 | zero-vision SFT；RL 按能力分域，文本与视觉 query 混在同一域 | arXiv:2602.02276 §2.2, §4.4.2 |
| Step3-VL-10B | PPO + GAE（γ=λ=1），TIS C=8 | 未写 | 感知：IoU/欧氏距离衰减；GPT-OSS-120B 判答；GenRM 对比教师回答；行为正则（语言一致、引用核验） | 4 次判定全一致；图文相关性；24 rollout some-accept | **冻结** | PaCoRe 并行协同推理 RL | arXiv:2601.09668 §3.2 |
| Skywork R1V2 | MPO + GRPO + SSB | 未核实 | Skywork-VL Reward + 规则 | SSB 回放非零 advantage | **冻结**（InternViT-6B） | 无 SFT，直接接推理 LLM | arXiv:2504.16656 §3 |
| Skywork-R1V3 | GRPO 系（未细读） | 未核实 | 规则 | 课程学习（发现分布漂移伤泛化） | 可训更好；connector 冻结则崩 | 关键 token 熵选 checkpoint | arXiv:2507.06167 §5 |
| Keye-VL-2.0 | GSPO | 未核实 | Qwen2.5-VL-72B 评格式/结果/过程/与参考一致；grounding 带重复框惩罚 | 过采样 + 丢零方差组 | 未核实 | General RL → 领域专家 RL → 蒸馏回主模型 | arXiv:2606.10651 §4.2 |
| DeepEyes | GRPO | KL=0 | 准确率 + 格式 + 条件工具奖励 | 去 0%/100%；感知效用过滤 | 未核实 | 无冷启动端到端 thinking with images | arXiv:2505.14362 §3 |

---

## 5. 常见误解与澄清

1. **「多模态 RL 就是把文本 GRPO 的输入换成带图的。」** 优化器确实没变，但奖励（框/点/字符串/数量）、筛题（文本可解题、易猜题）、感知是否被利用（注意力稀释、unconditional preference）、多任务长度冲突都是新问题。各家报告篇幅主要花在这些上（Seed1.5-VL §4.3、GLM-4.1V §5、MiMo-VL §5.3）。
2. **「长 CoT 对所有视觉任务都有帮助。」** 感知任务上不思考反而更好（Perception-R1 §5.2）；RL 在感知任务上让回答变短（Step3-VL §5.2；MiMo-VL §5.3）；推理模型更容易幻觉（arXiv:2505.21523）。MiniCPM-V 4.5、Qwen3-VL、Kimi-VL-2506 都保留或混合了短答模式。
3. **「可验证奖励不会被 hack。」** GLM-4.1V：计数题回答「0 到 10 之间的某个正确数字」，骗过基于 LLM 的奖励模型；一个多图 QA 奖励的漏洞让所有领域一起崩（§5.2, Fig. 5）。Qwen3-VL：模型退化成只调一次工具刷准确率与过程奖励（§4.5）。Keye-VL-2.0：刷框需要重复框惩罚。k1.5：选择题和易猜题会产生「过程错、答案对」的假阳性。
4. **「thinking with images 意味着模型生成图像。」** o3 的公开描述是用工具变换**输入图像**（裁剪、放大、旋转）；开源复现（DeepEyes、Mini-o3、Thyme）也是工具调用。生成图像来思考与潜空间视觉 token 是另外两条线。
5. **「RL 之后模型学会了看图。」** PAPO 统计 GRPO 模型 67% 错误仍是感知错误；TVC 显示推理后半段几乎不依赖图像；mDPO 显示多模态 DPO 可以完全不用图。是否「看图」需要专门的诊断（遮图、去图、RH-AUC）。
6. **「视觉 RL 会伤文本能力。」** K2.5 报告视觉 RL 后 MMLU-Pro、GPQA-Diamond、LongBench v2 都上升（Table 2）；InternVL3.5 称 Cascade RL 也提升文本推理（§3 文本评测段）。但 GLM-5V-Turbo 也写了「RL 没覆盖到的能力可能在后训练后下降」（§2.3）。结论是「看覆盖范围」，不是「必然伤」或「必然不伤」。
7. **「VLM 上也能直接 zero-RL 出 aha。」** 只在小模型、窄任务上复现过（VisualThinker-R1-Zero：2B、SAT 数据）。工业配方都有长 CoT 冷启动；DeepEyesV2 发现工具调用类任务纯 RL 不稳定，需要冷启动；Vision-R1 发现冷启动后反而要先压短再放长。
8. **「截断的轨迹给 0 分就好。」** 截断轨迹的正确性未知，给 0 等于惩罚长思考或多看几轮。GLM-4.1V 用 force answering 逼出答案再评分；Mini-o3 用 over-turn masking 掩掉这些轨迹的 advantage，测试时轮数可以外推到训练上限（6）的 5 倍以上（32）。
9. **「迭代自我修正在 grounding 上有效。」** 2026 年的 *Self-Correction Mirage* 指出常见报告方式用了预言机选择，换成可部署的停止规则后增益为 0。
10. **「RL 时 ViT 当然要冻结 / 当然要训。」** 两种做法都有：Step3-VL、R1V2 冻结；R1V3 的消融说 ViT 可训有额外收益，而 connector 冻结会直接训崩（§5.2）。EasyR1 默认 `freeze_vision_tower: false`。

---

## 6. 候选文章

### 篇 1：多模态 RL 配方两年演化：从 R1 式复现到文本-视觉联合 RL（lineage / 总览）
- 要点：三个阶段（§1.1–1.3）；每阶段回答了什么问题、留下了什么问题；十家配方对照表（§4）；明确「优化器不是重点，奖励/筛题/感知才是」。按 `references/overview.md` 的总览要求写，给出主线而不是罗列。
- 推哪些公式：GRPO advantage（一句话带过，读者已懂）；Seed1.5-VL 共享 critic 的奖励归一；K2.5 的 log-ratio 掩码 vs PPO clip（§2.7）。
- 前置：GRPO/PPO、长 CoT 冷启动。
- 通用 vs 模型特有：通用（谱系）；各模型细节只做表格行，不展开。
- 资料：充足（全部有原文）。
- 优先级：1（专栏这一部分的入口）。

### 篇 2：视觉任务的可验证奖励：IoU、匈牙利匹配、编辑距离各自被怎样钻空子（generic）
- 要点：IoU→GIoU→阈值计数→soft F1 + 匈牙利匹配→重复框惩罚；OCR NED；计数；点；多边形；答案抽取作为 verifier 的一部分；GLM-4.1V 的计数 hack 与「一个任务奖励坏掉拖垮全部」；Visual-RFT 置信度奖励；自监督可验证任务（Jigsaw、ViCrit、SSL-R1）作为数据来源。
- 推哪些公式：IoU/GIoU；二分图匹配目标；Keye 式 (8) 的 $\max$ 分母为什么防刷框（§2.2）；NED。
- 前置：目标检测基本概念（框格式、IoU）。
- 通用。
- 资料：充足（GLM Table 1、K2.5 §4.4.2、Keye §4.2、Perception-R1 §4.2、Visual-RFT §3）。
- 优先级：1。

### 篇 3：哪些题会让 GRPO 学不到东西：零优势概率、过滤窗口与「不看图也能答」的题（generic）
- 要点：$P_0=p^G+(1-p)^G$ 表格；各家窗口对照；在线机制（GLM 过采样、SSR、SSB、VAS）；防捷径过滤（文本可解、易猜、选择题改开放）。
- 推哪些公式：§2.1 全部；SSR 回放概率；OVS=P(1−P)。
- 前置：GRPO advantage。
- 通用。
- 资料：充足。
- 优先级：1。

### 篇 4：CoT 越长越不看图：视觉注意力稀释的推导、诊断与补救（generic）
- 要点：现象（RH-Bench、TVC 去图实验、PAPO 67%）；§2.4 的 softmax 分母推导；诊断工具（遮图、去图、RH-AUC）；补救四类：改目标（PAPO、PEARL、MoCA）、改 advantage（VGPO）、改输入（TVC、NoisyRollout）、改结构（PVM）、改长度（长度奖励、混合模式）。
- 推哪些公式：注意力质量 $a_v(L)$；PAPO 的 KL_prcp 与 $r-\log r-1\ge0$；Double Entropy Loss 为什么防崩；RH-AUC。
- 前置：注意力 softmax（站内 attention 谱系可引用）。
- 通用。
- 资料：充足；PVM、VGPO 只读了摘要，写之前要读正文。
- 优先级：1。

### 篇 5：感知任务不需要长思考：RL 让 grounding 和 OCR 的回答变短（generic）
- 要点：Perception-R1 的「不思考更好」；Step3-VL §5.2 的「长度先升后回落；推理任务长度上升、感知任务长度递减 = 熵下降，Pass@N→Pass@1」；MiMo-VL 的长度冲突；*Stop Thinking, Start Looking*；grounding 的熵分析（ECVGPO）；混合模式（MiniCPM-V 4.5、Kimi-VL-2506 每答约 180 token）。
- 推哪些公式：pass@k 与 pass@1 的关系（$\text{pass@}k=1-(1-p)^k$ 的近似）；熵下降与 sharpen 的直觉。
- 前置：篇 3、篇 4。
- 通用。
- 资料：中等（ECVGPO、Stop Thinking 只看了摘要）。
- 优先级：2（可并入篇 4 作为一节）。

### 篇 6：thinking with images 的 RL：工具调用让 MDP 多了观察 token、预算和截断（generic）
- 要点：o3 的公开描述与 V* 95.7%；MDP 与 loss mask；token 预算账本（Qwen2.5-VL 28×28、12.8M 像素 = 16,384 token、Mini-o3 降到 2M）；over-turn masking；三种工具奖励（条件奖励、curiosity 的 Lagrangian 推导、目标次数）；温度与 off-policy（Thyme、NoisyRollout）；DeepEyes 训练三阶段动态；评测诚实性（Self-Correction Mirage）。
- 推哪些公式：§2.5 全部；Pixel Reasoner 式 (1)–(5) 完整推一遍。
- 前置：篇 3；`vision-encoder.md` 的 token 公式。
- 通用（各模型只作为例子）。
- 资料：充足（DeepEyes、Mini-o3、Pixel Reasoner、Thyme、Qwen3-VL §4.5 都读了原文）；GLM-4.6V、Gemini Agentic Vision 只有新闻/博客。
- 优先级：1。

### 篇 7：从 o3 到 Agentic Vision：thinking with images 一年半的开源复现谱系（lineage）
- 要点：§1.7 表格按时间排；三条线（工具调用、潜空间、生成图像）；开源复现各自补了 o3 的哪一块（多轮、代码、搜索）；工业模型（Qwen3-VL、GLM-4.6V、K2.5、Gemini 3 Flash）。
- 推哪些公式：无新公式，引用篇 6。
- 前置：篇 6。
- 通用。
- 资料：充足（部分工业模型细节未公开）。
- 优先级：2（可与篇 6 合并，篇 6 写机制、篇 7 写谱系）。

### 篇 8：多模态偏好对齐降幻觉：Fact-RLHF、DDPO、RLAIF-V、mDPO 各改了 DPO/RLHF 的哪一项（generic / lineage）
- 要点：幻觉的来源（SFT 数据错配，LLaVA-RLHF Fig. 1）；四个改动分别针对「奖励模型看不到事实」「整句偏好太粗」「标注太贵」「DPO 不看图」；MPO 三项损失；今天它们在流水线里的位置（Cascade 第一段、降幻觉专项）。
- 推哪些公式：DDPO 加权对数概率；mDPO 条件偏好损失（§2.9）；MPO 三项加权。
- 前置：DPO（读者已懂）。
- 通用。
- 资料：充足。
- 优先级：2。

### 篇 9：多任务多模态 RL 的冲突：长度、奖励尺度与课程（generic）
- 要点：MiMo-VL 长度冲突；GLM「单任务奖励坏掉拖垮全部」与「mix-all 在 STEM、OCR & Chart、通用 VQA 三个领域优于单领域，但 grounding 和 GUI agent 不受益」（§6.3, Fig. 6）；GLM「冷启动多训 1000 步高 2 分，RL 后两者收敛到同一水平」（§5.3.1）；GLM-5V「RL 跨域干扰弱于 SFT」与「未覆盖能力会掉」；奖励归一化到 [0,1]（MiMo RaaS、Seed 共享 critic）；固定任务配比（Qwen3-VL）；按能力而非模态分域（K2.5）；专家 RL 再蒸馏（Keye-VL-2.0）。
- 推哪些公式：奖励尺度不一致时 GRPO 组内标准化为什么只部分缓解（组内标准化只在同一 prompt 内比较，跨任务的 advantage 方差仍不同——我的解读，写前需验证）；RLCS 的过采样比。
- 前置：篇 3。
- 通用。
- 资料：中等（多数是定性结论，缺消融数字）。
- 优先级：2。

### 篇 10：动手：用 EasyR1 在 Geometry3K 上跑一次 VLM GRPO，看图像在数据流里走了哪几步（hands-on）
- 要点：`multi_modal_data` 从 dataset → vLLM rollout（`_process_multi_modal_data`，min/max_pixels 默认 262,144 / 4,194,304）→ actor 前向重跑 ViT；纯文本 batch 时的 dummy ViT 前向 `inputs_embeds += 0.0 * image_embeds.mean()`（我的解读：保证 FSDP 下各 rank 都经过 ViT 参数的集合通信，否则会挂；需要在代码注释或 issue 里找证据）；`freeze_vision_tower`；`examples/reward_function/math.py` 的格式奖励正则与 `format_weight=0.1`；默认 rollout n=5、KL 1e-2。
- 推哪些公式：一个 step 的 token 账（prompt 图像 token + 回答 token）。
- 前置：篇 3。
- 通用（框架代码）。
- 资料：代码齐全（本地已 clone `602a128`）。
- 优先级：2。

### 篇 11：多模态 RL 的系统账：带图 rollout、ViT 重算与按视觉 token 装箱（generic，短篇）
- 要点：GLM-5V-Turbo §2.4 的四项改造；Step3-VL 冻结编码器省掉什么；与站内 K3 第 7、8、10 篇、V4.1 第 8 篇 EPD 的关系（只引用）。
- 推哪些公式：ViT 激活随图像数线性增长的显存账；联合装箱目标。
- 前置：站内并行与显存篇。
- 通用。
- 资料：偏少（只有 GLM-5V-Turbo 写得细）。
- 优先级：3（或作为篇 1/篇 10 的一节）。

### 篇 12：多模态奖励模型：判别式、生成式、过程式与 rubric（generic）
- 要点：VisualPRM（BoN +5.9）、Skywork-VL Reward、Seed1.5-VL 生成式 RM（比 BT 更稳）、K2.5 GRM 与多套 rubric 防 hack、Step3-VL GenRM 对比教师回答、V-Rubrics 的原子命题部分分。
- 推哪些公式：BT 损失 vs 生成式 RM 的概率读出；rubric 部分分的聚合。
- 前置：RLHF 奖励模型（文本）。
- 通用。
- 资料：中等（多家只给定性描述）。
- 优先级：3。

---

## 7. 最该画的图

1. **带图的 GRPO 一步数据流**：回答「图像在 RL 一步里出现在哪几处」。dataset → rollout 引擎（视觉编码 + 生成）→ 奖励（verifier / judge）→ actor 前向（再跑一次 ViT）→ 参考模型；多轮工具时环境返回的图像 token 用灰色标「loss mask」。篇 1、6、10 共用。
2. **零优势概率曲线**：横轴通过率 $p$，纵轴 $P_0$，$G=8/16/24$ 三条曲线，叠加 Seed（0–0.75）、Qwen3-VL（≤0.9）、InternVL3.5（0.2–0.8）的窗口色带。回答「为什么各家的过滤阈值长这样」。篇 3。
3. **grounding 奖励曲面对比**：同一 GT 框下，预测框平移时 IoU、GIoU、阈值奖励的变化；以及多刷框时召回式分母 vs $\max$ 分母的得分。回答「为什么要 GIoU、为什么要 $\max$ 分母」。篇 2。
4. **视觉注意力质量随生成长度衰减**：$a_v(L)=1/(1+cL)$ 理论曲线 + 标注 TVC「中途去图只掉 2%」、RH-Bench 的现象位置。回答「为什么 CoT 越长越不看图」。篇 4。
5. **PAPO 双前向示意**：同一条 rollout 在原图和遮 60% patch 的图下各算一次 log prob，KL_prcp 与两个熵项从哪来。回答「Implicit Perception Loss 在算什么」。篇 4。
6. **thinking-with-images 轨迹的 token 账本时间线**：横轴是 token 位置，色块分别是原图（≈16K 或 2.5K token）、思考、工具调用、裁剪图观察、答案；上方画 32K 上下文上限线。回答「为什么 Mini-o3 要把每图像素降到 2M」。篇 6。
7. **over-turn masking 前后的 advantage**：一个 group 8 条轨迹，其中 2 条被截断；左图截断给 0 后变成负 advantage，右图被掩掉。回答「为什么截断惩罚会让模型早答」。篇 6。
8. **工具奖励三种写法的训练动态示意**：无工具奖励 / 无条件 / 条件奖励三条「每条轨迹工具调用次数」曲线（按 DeepEyes Fig. 4 的定性趋势画，不编数字）。篇 6。
9. **配方时间线**：2025-01（k1.5）到 2026-08（V-Rubrics），三阶段分色，关键节点标模型/论文。篇 1、篇 7。
10. **Cascade RL 的 GPU 时-分数图**：InternVL3.5 Table 16 的 5 个点。回答「离线热身省在哪」。篇 1 或篇 8。
11. **DPO vs mDPO 的偏好对构造**：左边「同图不同答」，右边「同答不同图（裁掉 <20%）」。篇 8。
12. **PPO clip vs K2.5 log-ratio 掩码的梯度区域图**：横轴 ratio，纵轴 advantage 符号，标出哪些格子有梯度。篇 1。

---

## 8. 2025H2–2026 新进展（按时间）

| 日期 | 工作 | 一句话 | 出处 |
|---|---|---|---|
| 2025-07-01 | GLM-4.1V-Thinking（后续版本加入 GLM-4.5V） | RLCS 课程采样；按领域 verifier；奖励漏洞会拖垮全部领域 | arXiv:2507.01006 |
| 2025-07-07 | Open Vision Reasoner | 大规模语言冷启动 + 近 1000 步多模态 RL；行为迁移 | arXiv:2507.05255 |
| 2025-07-08 | PAPO | Implicit Perception Loss；67% 错误是感知 | arXiv:2507.06448 |
| 2025-07-08 | Skywork-R1V3 | 关键 token 熵；connector 在 RL 中必须可训 | arXiv:2507.06167 |
| 2025-08-15 | Thyme | 代码执行式 thinking with images；GRPO-ATS | arXiv:2508.11630 |
| 2025-08（v1 2508.18265） | InternVL3.5 | Cascade RL（MPO→GSPO） | arXiv:2508.18265 |
| 2025-09-09 | Mini-o3 | 多轮视觉搜索；over-turn masking；测试时轮数外推 | arXiv:2509.07969 |
| 2025-09-16 | MiniCPM-V 4.5 | 长短推理混合 RL；RLPR + RLAIF-V | arXiv:2509.18154 |
| 2025-09-25 | MMR1 | Variance-Aware Sampling；1.6M 冷启动 + 15K RL 数据开源 | arXiv:2509.21268 |
| 2025-09-29 | Vision-Zero / Visual Jigsaw / Latent Visual Reasoning | 自博弈、自监督可验证任务、潜空间视觉推理 | arXiv:2509.25541 / 2509.25190 / 2509.24251 |
| 2025-11-07 | DeepEyesV2 | 代码 + 搜索的 agentic 多模态；纯 RL 不稳需冷启动 | arXiv:2511.05271 |
| 2025-11-20 | OpenMMReasoner | 874K SFT + 74K RL 的全开源配方 | arXiv:2511.16334 |
| 2025-11-23 | PEARL | 感知 checklist 作奖励与门控 | arXiv:2511.18437 |
| 2025-11-25 | SAPO | 软门控替代硬 clip；Qwen3-VL 采用 | arXiv:2511.20347 |
| 2025-11-26 | Qwen3-VL 技术报告 | Reasoning RL + General RL + thinking with images | arXiv:2511.21631 |
| 2025-12-07 | ECVGPO | grounding 任务中熵的作用 | arXiv:2512.06726 |
| 2025-12-08 | GLM-4.6V 发布 | 原生多模态 function calling（新闻，论文细节未核实） | VentureBeat / MarkTechPost |
| 2026-01-14 | Step3-VL-10B | PPO+GAE、冻结编码器、1,400 iter RL、PaCoRe | arXiv:2601.09668 |
| 2026-01-27 | Gemini 3 Flash Agentic Vision | Think–Act–Observe + 代码执行（博客） | blog.google |
| 2026-02-02 | Kimi K2.5 | zero-vision SFT；视觉 RL 提升文本；按能力分域联合 RL | arXiv:2602.02276 |
| 2026-02-06 | SPARC | 感知与推理两阶段分离，各自做测试时扩展 | arXiv:2602.06566 |
| 2026-04-08 | MAPO | 要求描述工具返回图像，按一致性调 advantage | arXiv:2604.06777 |
| 2026-04-10 | VGPO | 视觉注意力补偿 + 双粒度 advantage 重加权 | arXiv:2604.09349 |
| 2026-04-22 | Foveated Reasoning / SSL-R1 | 按需取高分辨率区域；SSL 任务改写成可验证奖励 | arXiv:2604.21079 / 2604.20705 |
| 2026-04-29 | GLM-5V-Turbo | 30+ 任务联合 RL；多模态 RL 系统改造 | arXiv:2604.26752 |
| 2026-05-01 | Persistent Visual Memory | Visual Signal Dilution；FFN 旁并行视觉检索分支 | arXiv:2605.00814 |
| 2026-05-13 | MoCA（Bad Seeing or Bad Thinking?） | 蒙眼推理验证感知；模态感知的信用分配 | arXiv:2605.14054 |
| 2026-05-30 | DeepLatent | 并行潜空间视觉推理 + 嵌入空间连续 RL | arXiv:2606.00562 |
| 2026-06-09 | Keye-VL-2.0 | GSPO；领域专家 RL 再蒸馏；反刷框奖励 | arXiv:2606.10651 |
| 2026-06-11 | Self-Correction Mirage | 迭代修框增益来自预言机选择 | arXiv:2606.13156 |
| 2026-06-30 | Seed2.0 Model Card | 主要是评测；视觉 RL 细节未核实 | arXiv:2607.00248 |
| 2026-07-02 | VRRL | 前缀掩码 + 回放 roll-in 训练视觉 grounded 自我反思 | arXiv:2607.02490 |
| 2026-07-16 | Stop Thinking, Start Looking | 文档 grounding 上推理被 RL 自己压掉；不推理更好 | arXiv:2607.14682 |
| 2026-08-13 | PatternEval / PatternRL | 混合思考模型的 CoT 泄漏、重复等回答形态失败 | arXiv:2608.12781 |
| 2026-08-26 | V-Rubrics | rubric 奖励：视觉忠实、推理一致、指令遵循 | arXiv:2608.25580 |

趋势归纳（我的解读）：
1. 2025H1 是「把 GRPO 搬过来」，2025H2 是「把奖励和筛题做细」，2026 的重心转到「信用分配到感知步骤」（PAPO→PEARL→VGPO→MoCA→V-Rubrics）和「agentic 视觉」（工具、代码、搜索、30+ 任务联合 RL）。
2. 工业报告从「单独的视觉 RL」走向「文本与视觉同一个 RL」（Qwen3-VL、K2.5、GLM-5V-Turbo）。
3. 评测诚实性开始被单独讨论（Self-Correction Mirage、PatternEval）。

---

## 9. 待确认 / 没查到的点

1. **各家 RL 阶段 ViT 是否训练**：只确认 Step3-VL（冻结）、Skywork R1V2（冻结）、R1V3（消融）、EasyR1 默认可训。Seed1.5-VL、MiMo-VL、GLM-4.1V、Qwen3-VL、K2.5、InternVL3.5 未核实。
2. **GLM-4.1V grounding 奖励的分母**：Table 1 写 "divided by total boxes"，是预测框还是 GT 框未核实，需要看代码或 v3 原文措辞。
3. **Mini-o3 over-turn masking 的 baseline**：组内均值/方差是否包含被掩样本，需要看式 (2) 全文或代码。
4. **GLM-4.6V 与 GLM-5V-Turbo 的 thinking with images RL 细节**：GLM-4.6V 只有新闻稿；GLM-V 仓库 README 未读。
5. **Gemini 3 Flash Agentic Vision、OpenAI o3 的训练方式**：只有博客的行为描述，训练细节未公开，文章里只能写「公开描述」。
6. **Keye-VL 1.5、Ovis2.5、Intern-S1/Intern-S1-Pro、MiMo-VL-2508/Miloco、Seed2.0** 的 RL 细节没读正文。
7. **PVM、VGPO、MoCA、MAPO、DeepLatent、Foveated Reasoning、SSL-R1** 只读了摘要，具体公式与数字未核实。
8. **EasyR1 dummy ViT 前向的原因**：我推测是 FSDP 下保证各 rank 都触发 ViT 参数的通信；需在 commit 历史或 issue 中找到原始说明（本地 clone 是 depth 1，无法 `git log -S`）。
9. **Thyme 温度 0 的代码 token 与重要性比率**：论文未讨论偏差；veRL 系实现里 old log prob 是否在温度 1 下重算需看代码。
10. **R1V2 幻觉率**：同一篇里 SFT 的幻觉率出现 18.4% 与 12.1% 两个数字，以表格为准时需再看 Table 3。
11. **视频 RL（Video-R1 的 T-GRPO，arXiv:2503.21776）与 omni RL（Qwen3.5-Omni，arXiv:2604.15804）**：本笔记没展开，建议归到视频 / omni 子领域；如需在本专栏提及，T-GRPO 的「打乱帧顺序做对比」与 PAPO 的遮图是同一思路，可作为一句联系。
12. **站内 llm 专栏没有 GRPO/PPO/DAPO/GSPO 的独立文章**：任务描述假定读者已懂，但站内无可链接的文章；本专栏写到算法时只能链外部论文，或建议 llm 专栏补一篇「GRPO 家族」。
