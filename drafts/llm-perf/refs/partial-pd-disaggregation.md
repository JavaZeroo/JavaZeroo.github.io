# PD 分离：Splitwise / DistServe / Mooncake 的一手摘录（部分成果，由推理计算侧调研的子任务产出）

> 来源：子 agent 从 arXiv PDF 转文本后逐页精读，数字经 grep 复核。「不在论文中」表示全文检索后确认缺失。

## A. Splitwise（Patel et al., arXiv 2311.18677v2）

### A0. 硬件与背景
Table I：A100 vs H100：TFLOPs 19.5 vs 66.9（3.43×）；HBM 80 GB 相同；带宽 2039 vs 3352 GB/s（1.64×）；功耗 400 vs 700 W；InfiniBand 200 vs 400 Gbps；成本 $17.6 vs $38/hr（2.16×）。「compute grew 3.43×, memory bandwidth only 1.6×, no increase in capacity」。全文用 8 卡 TP、mixed continuous batching。指标：TTFT、TBT（time between tokens）、E2E、吞吐。

### A1. §III 特征化（Azure 2023-11-11 的 coding 与 conversation 两条 trace，Llama2-70B/BLOOM-176B，8×H100，vLLM）
- token 分布：coding 中位 prompt 1500、输出 13；conversation 中位 prompt 1020、输出 129（双峰）。
- batch 利用率：conversation 60–70% 时间活跃 token ≤ 20；coding 20% 时间只有 1 个 token。
- TTFT 随 prompt 长度近似线性增长（compute-bound）；TBT 在 batch 64 时只增加 2×。
- E2E 主要花在 token 阶段：BLOOM-176B 1500 token 的 prompt 阶段 ≈ 6 个输出 token 的 token 阶段。
- 吞吐：prompt 阶段超过 2048 token 后吞吐下降（→ MLS 把 prompt batch 限制在 2048 token）；token 阶段 batch 到 64（显存耗尽）吞吐一直上升。Insight IV。
- 显存：prompt 阶段 compute-bound，token 阶段受显存容量限制。
- 功耗：prompt 阶段功耗随 batch 上升；token 阶段功耗不变；功耗上限 700→350 W 时 token 阶段几乎无延迟影响。
- Table IV A100 vs H100（Llama-70B，无 batch，P50）：TTFT coding 185 vs 95 ms（0.51×），TBT 52 vs 31 ms（0.70×）；conversation TTFT 155/84，TBT 40/28；成本 A100 更优。Insight VII：token 生成可用弱算力硬件。

### A2. KV cache 传输
- 每 token/每请求 KV 大小：不在论文中（只说与 prompt token 数成正比）。
- 串行传输（prompt 结束后传）直接影响 TBT；逐层传输（每层算完异步发）可与计算重叠。选择：prompt < 512 token（H100）用串行，否则逐层。
- 实现：vLLM + MSCCL++ 单边 put，逐 block 发，信号量同步；测试床 2×DGX-A100（200 Gbps）与 2×DGX-H100（400 Gbps）。
- 测量：传输开销 < 7% 的 prompt 计算时间；逐层传输非重叠部分固定约 8 ms（A100）/ 5 ms（H100）；E2E 上 Splitwise 只增加 0.8%（串行 3%）；第二个 token 延迟 +16.5%（串行 +64%）。
- 讨论：带宽低 10× 仍可能有益。

### A3. 系统设计
- 三个池：prompt、token、mixed（弹性）；CLS（集群级：池管理 + 路由，JSQ 按待处理 token 数）+ MLS（机器级：队列与 batching）。请求同时分配 prompt 机和 token 机以便重叠传输。队列超阈值 → 用 mixed 池 → 再不够则借对面池并把该机器移入 mixed。
- MLS：prompt 机 FCFS、batch ≤ 2048 token；token 机尽量 batch，接近显存上限时排队；mixed 机 prompt 优先、限制抢占次数。
- SLO（Table VI，相对无竞争 DGX-A100 的放慢倍数）：TTFT P50/P90/P99 = 2/3/6×；TBT 1.25/1.5/5×；E2E 同 TBT。
- 变体：AA、HH、HA（H100 prompt + A100 token）、HHcap（token 机功耗压到 70%）。
- 配置搜索：事件驱动模拟器（分段线性性能模型，MAPE < 3%），例如 HH coding 70 RPS → 27 prompt + 3 token 机。

### A4. 结果
- 等功耗（conversation，vs Baseline-A100）：Splitwise-AA 吞吐 2.15×（同功耗同成本）；HA 1.18× 且成本低 10%。
- 等成本：AA 比 Baseline-H100 吞吐 1.4×，功耗 +25%，占地 2×。
- 等吞吐：HHcap 比 Baseline-H100 功耗低 25%；AA 成本低 25%。
- 混合池在高负载下避免碎片；负载极高时退化为 baseline。
- 摘要说的「2.35×」在 §VI 正文里没有对应图（正文是 2.15×）。

## B. DistServe（Zhong et al., arXiv 2401.09670v3）

### B1. 定义
- TTFT = prefill 阶段时长；TPOT = 除首 token 外每 token 平均时间；请求延迟 = TTFT + TPOT × 生成 token 数。
- goodput = 每张 GPU 在满足 SLO 达成率（如 90%）下能服务的最大请求率。
- Fig.1 例子：13B，输入 512 / 输出 64，单 A100：合并部署 goodput 1.6 rps；prefill 单独 5.6 rps，decode 单独 10 rps；2 prefill + 1 decode → 10 rps = 3.3 rps/GPU，2.1×。SLA 数值不在论文中。
- 合并干扰（Fig.2）：往 decode batch 里加一个 prefill 显著拖慢两者，prefill 越长越严重。
- 对 chunked prefill 的批评：chunk 小于饱和点则与 decode 竞争；接近饱和则无法搭载；N 个 chunk 要重复读 O(N²) 份 KV cache。

### B2. §3.1 prefill 实例
- 13B 模型单条 512 token 就能让 A100 compute-bound（A100-80GB 上 AI > 156 即 compute-bound）；存在临界长度 L_m，只在请求短于 L_m 时才 batch。
- 并行选择：66B 两卡实验，低到达率 intra-op（TP）更优，高到达率 inter-op（PP）更优。
- M/D/1 推导（无 batching FCFS，执行时间 D 常数，到达率 R）：
  - Eq.1：Avg_TTFT = D + RD²/(2(1−RD))
  - Eq.2（2 段 PP，D ≈ 2 D_m）：D + RD²/(4(2−RD))
  - Eq.3（2 度 TP，加速系数 1 < K < 2）：D/K + RD²/(2K(K−RD))
  - 结论：低率时执行时间主导 → TP；高率时排队主导 → PP；SLO 越严 TP 越有利；K 减小（1.9→1.5）显著削弱 TP 的收益。只推了 2 路情形。

### B3. §3.2 decode 实例
- 单个 decode 任务 bandwidth-bound，batching 是关键；分离后多个 prefill 实例喂一个 decode 实例可攒大 batch；batch 受显存（KV cache）限制，PagedAttention/GQA 可把 batch 推到接近 compute-bound。
- 并行：TP 降延迟但收益递减；PP 近线性扩吞吐；TPOT 严时用 TP，否则 PP。模型放得下单卡时复制也能把 R 换成 R/N 降排队。

### B4. §3.3 / §4 传输、放置、在线调度
- OPT-66B 单条 512 token 的 KV cache ≈ 1.13 GB；10 rps 需 11.3 GB/s ≈ 90 Gbps；跨节点带宽不足时靠节点内 NVLink（A100 间 600 GB/s）。
- Algorithm 1（高节点亲和）：分别为 prefill / decode 枚举 (intra_op, inter_op) 用模拟器求每 GPU goodput 最优配置，再按 n = ⌈R/goodput⌉ 复制；O(NM²)，最大设置 < 1.3 分钟。
- Algorithm 2（低节点亲和）：175B 一对实例放不进 8 卡节点（350 GB × 2 > 640 GB）；利用 KV 传输只发生在对应层之间，把 prefill 与 decode 的同一 PP stage 放同一节点，跨实例传输只走 NVLink。
- 在线调度：集中控制器 FCFS，派给最短队列的 prefill 实例，再派给负载最低的 decode 实例；prefill batch 总长凑近 L_m 以减少 PP 气泡；decode 实例从 prefill 实例**拉取** KV（prefill 显存当排队缓冲）；负载漂移时重规划（秒级算法 + 分钟级重载权重）；无抢占与容错。

### B5. 评估
- 4 节点 32×A100-80GB SXM，跨节点 25 Gbps；OPT-13B/66B/175B，FP16，MHA。
- Table 1 SLO：13B 0.25 s / 0.1 s；66B 2.5 / 0.15；175B 4.0 / 0.2；代码补全 66B 0.125 / 0.2；摘要 66B 15 / 0.15。
- 结果：聊天 vs vLLM 请求率 2.0–4.6×、vs DeepSpeed-MII 1.6–7.4×；代码补全 vs vLLM 5.7×；摘要 vs vLLM 4.3× 且 SLO 严 12.6×。
- Table 3 并行选择 (TP,PP) prefill/decode：13B (2,1)/(1,1)；66B (4,1)/(2,2)；175B (3,3)/(4,3)。
- 延迟拆解（175B）：KV 传输 < 0.1% 总延迟，95% 请求传输 < 30 ms。
- Appendix A 延迟模型：T_prefill = C1(4th² + 2thm) + C2·3ht²/b + C3；T_decode = C4(4h² + 2hm) + C5·3ht；prefill 注意力 AI = 2b/3（memory-bound）。
- 长上下文：传输随 prompt 线性、prefill 计算随 prompt 平方，传输占比反而下降。

## C. Mooncake（Qin et al., arXiv 2407.00079v4）— 只取计算/调度侧

### C1. 概览
- prefill 与 decode 集群分离，利用 CPU/DRAM/SSD 做分布式 KVCache。目标：prefill「max cache reuse s.t. TTFT SLO, min MFU, KVCache < DRAM」；decode「max throughput s.t. TBT SLO, KVCache < VRAM」。
- Conductor 四步：KVCache 复用 → 增量 prefill（未命中 token 超过 prefill_chunk（通常 > 1000）则分块流水）→ 逐层 RDMA 流式传到 decode 节点 CPU 内存 → decode 节点本地再校验 TBT SLO（可能拒绝，prefill 白做）。
- SLO 定义：TTFT_P90 = 10×、TBT_P90 = 5×（相对无干扰单请求）。
- trace（1 小时，23,608 条）：平均输入 7,590、输出 182，输入输出比 ≈ 720；LRU 命中率 0.30（1000 块）→ 0.51（∞）。

### C2. §5 prefill 池
- 为什么有 chunked prefill 仍要分离：prefill 节点需要不同的跨节点并行（长上下文）；有独特的省 VRAM 机会。只有能不分块、不破坏 TBT SLO 时才把 prefill 内联进 decode batch。
- 跨节点 TP 每层两次 RDMA all-reduce 拉低 MFU；SP 每层至少一次跨节点通信且与 KV 传输抢网络；→ **Chunked Pipeline Parallelism**：每 X 个节点一组，chunk ≤ prefill_chunk，不同 chunk 在不同节点同时算，只在 stage 边界通信，长短上下文都适用。X 的取值不在论文中。
- 逐层 prefill：每层注意力前等该层 KV 异步加载完成并触发下一层加载，注意力后异步存储；执行时间 ≈ max(KV 加载时间, 标准 prefill 时间)；使 prefill 调度可忽略 VRAM，只看 KVCache 分布和 DRAM。

### C3. §6–7 调度
- Algorithm 1 KVCache-centric：按块前缀哈希找最佳前缀匹配实例；对每个实例估计 TTFT = 排队 + prefill（若最佳前缀/本地前缀 < 阈值）或 传输 + 排队 + prefill（否则），取最小；decode 按负载选；TTFT 或 TBT 超 SLO 则 429 拒绝；热点前缀超阈值则复制迁移。
- Fig.8（8P+8D，23,000 请求）平均 TTFT：KVCache-centric 6.26 s、cache-aware 14.36 s、load-balancing 60.41 s、random 92.07 s。
- 负载定义：预测的最大 TTFT/TBT 与 SLO 阈值比较。Early Rejection：在 prefill 开始前评估 decode 负载。观察到 prefill 与 decode 负载反相波动（预测与执行的时间差导致）→ 基于预测的 early rejection：假设每个请求 decode 时长 t_d 一致，推算 t 时刻 decode 负载。Table 3 拒绝数：baseline 4183 → early rejection 3771 → prediction-based 3589。

### C4. 评估
- 8×A800-80GB 节点，节点间 800 Gbps RDMA，一个节点一个实例。
- 公开数据集：Mooncake-[3P+1D] 比 vLLM-[4M] 吞吐 +20%（ArXiv 摘要）、+40%（L-Eval）；模拟长上下文 +50% 到 +525%；真实负载 [10P+10D] vs [20M]：TBT SLO 达成 ~100% vs 57%，多处理 75% 请求。
- 未来：decode 阶段注意力与线性算子分离（注意力 AI 只与 头数/KV 头数 成正比）。

## D. 不在论文中的项
- Splitwise：KV MB/token；带宽利用率百分比；P99 token 数；2.35× 的出处图。
- DistServe：PCIe 带宽；175B 每 token KV；Fig.1 SLA 数值；一般 K 路 PP 公式；抢占机制（明确未实现）。
- Mooncake：conversation vs agent 分类 trace；每 token KVCache 大小；VRAM 节省百分比；X；绝对吞吐与 decode batch 大小。
