# RAD-OPD Third Attempt

2026-12-03 至 12-04 在单张 H100 上完成三次 **4K rollout、固定训练阈值的 Step 8 正式跑**，以及 A、B、C、A+B 四组 **Step 2 快测**。[前次实验记录](rad_opd_second_attempt.md) · [快测方案](rad_opd_改进方案.md)

## 共同设置

学生和冻结教师从同一份原始 `Ouro-1.4B-Thinking` 权重初始化，使用 FP32，冻结学生原生退出门。学生用 vLLM-RLT Ragged KV `LAST_EXITED`，prefill 固定 4 轮，decode 训练阈值固定为 `τ=0.20`。每步 4 题 × 每题 4 条，每条最多生成 4,096 个新 token，采样种子为 `42–45`，温度 `1.0`，top-p `0.7`。冻结 HF 教师在学生前缀上执行 4 轮，学生在实际退出轮做 No-Detach 重放。除 C 的混合 KL 外，损失为全词表 Reverse KL。[正式跑配置](../configs/rad_opd_top16.json) · [顺序跑配置](../configs/rad_opd_sequential.json) · [快测配置](../configs/rad_opd_ablation_quick.json) · [训练实现](../ep_loop/fastpath/verl_training.py)

配对快测使用 MATH-500 原顺序前 30 题、每题首条回答（`sample=0`）、8,192 个新 token 上限及 Math-Verify 判分。评测采用 FP32 Ragged KV，温度 `1.0`、top-p `0.7`。按阈值逐条核对题号、题面哈希、样本号和采样种子。实际平均解码轮数按 decode token 加权，排除 prefill 采出的首 token。token-loop 包含 prefill 与实际 decode，表中取每条回答的平均值。[评测入口](../scripts/evaluate_stage_distillation.py) · [原始权重评测汇总](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json)

## 两次 Step 8 正式跑

两次训练均使用学习率 `1e-6`，完成 8 次更新并导出 Step 8 权重。随机版每步在 45 题池无放回抽 4 题，跨步可重复。顺序版从扩容文件第 1 条开始，每步取连续 4 题。[随机版训练汇总](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/summary.json) · [顺序版训练汇总](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/summary.json)

| 正式跑 | 题池 | 取题次数 / 不同题数 | 训练 rollout | 新 token | 达到 4K | 重复停止 | 训练墙钟时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机取题 | 45 | 32 / 24 | 128 | 500,898 | 108 | 9 | 1:01:39 |
| 顺序取题 | 128 | 32 / 32 | 128 | 474,986 | 95 | 10 | 0:59:29 |

扩容前，从去重 DAPO 池按规范化完整题面排除六个评测集的重合，17,384 条中去掉 46 条。原 45 条内部题面唯一，其中 1 条与 OlympiadBench 重合。扩容版保留其余 44 条的原相对顺序，再追加 84 条满足四轮教师至少答对 2/4 的新题。顺序版实际训练的前 32 条均来自保留的旧题。两次正式跑实际只共享 15 道训练题，题目组成、出现次数和题目进入各步的次序一并变化。[排除报告](../ep_loop_runs/rad_opd_screening_128/exclusion_report.json) · [扩容导出报告](../ep_loop_runs/rad_opd_screening_128/export_report.json) · [随机版训练轨迹](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/rollouts_rank0.jsonl) · [顺序版训练轨迹](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/rollouts_rank0.jsonl)

### MATH-500 评测

随机版原计划全 500 题、每题每阈值生成 4 条。评测在 `τ=0.20` 运行 9 小时 3 分后中断，保存了 **290 道完整四样本题、1,160 条回答**。该子集的 **Pass@1 为 53.71%（623/1,160）**，**Pass@4 为 72.41%（210/290）**。顺序版直接评测前 30 题、每题每阈值生成一条，两档合计 60 条，评测耗时 30 分 29 秒。[随机版评测日志](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/queue.log) · [随机版逐条评测](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [顺序版评测汇总](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.summary.json)

| MATH-500 前 30 题 | `τ` | Pass@1 | 平均实际解码轮数 | 平均新 token | 平均 token-loop | 8K 截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机版 Step 8，取 `sample=0` | 0.20 | 56.67%（17/30） | 2.075 | 4,060 | 8,959 | 10 |
| 顺序版 Step 8 | 0.20 | 43.33%（13/30） | 2.065 | 5,345 | 11,571 | 15 |
| 顺序版 Step 8 | 0.40 | 83.33%（25/30） | 2.587 | 2,940 | 8,140 | 5 |

在 `τ=0.20`，从随机版到顺序版有 1 题由错转对、5 题由对转错。两组平均实际解码轮数接近，顺序版生成更长，平均 token-loop 增加 29.2%。随机版评测每题提交四条请求后提取首条，顺序版每题提交一条。原始权重同批题的 Pass@1 为 `τ=0.20` 的 **11/30** 和 `τ=0.40` 的 **25/30**。[顺序版逐条评测](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [原始权重评测](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json)

## 两步消融快测

四组学习率均为 `1e-5`，每组依次取各自题池的前 8 道题，生成 32 条训练 rollout。短预算题池从 128 条中按原相对顺序保留 56 条，条件为已有四轮教师回答中至少两条在 4K 内答对并正常 EOS。A 与 C 共用同一批 8 题，B 与 A+B 共用另一批 8 题，两批重合 7 题。此前固定训练阈值的 4K、16K、32K 上限快测在评测 `τ=0.20` 分别得 17、15、14 题，当前批次继续用 4K 训练上限。[实验计划](../ep_loop_runs/baselines/rad_opd_ablations_20261203/plan.json) · [短预算题池](../ep_loop_runs/baselines/rad_opd_ablations_20261203/short_train.jsonl) · [历史上限扫描](../ep_loop_runs/rad_opd_quick_tau020_caps_20261202_205322_ueo1bF/comparison.json)

| 组 | 训练题池 | 蒸馏改动 | 训练新 token | 训练耗时 | 评测耗时 |
| --- | ---: | --- | ---: | ---: | ---: |
| A 外推教师 | 128 | 冻结教师目标 logits 为 `z₄ + 0.25 × (z₄ − z₁)` | 106,378 | 13:37 | 31:03 |
| B 短预算题池 | 56 | 四轮教师与全词表 Reverse KL | 108,816 | 13:58 | 33:55 |
| C 混合 KL | 128 | 四轮教师，`90% Reverse KL + 10% Forward KL` | 107,310 | 13:46 | 31:01 |
| A+B | 56 | 同 A 的外推教师 | 112,116 | 14:18 | 28:22 |

A+B 首次启动在第 1 步前遇到 PyTorch FileStore 的路径转义错误。更换输出目录为 `A_plus_B` 后，以同一配置从初始权重重跑，于 21:55 完成两档评测。表内耗时来自成功运行的进程日志。[队列日志](../ep_loop_runs/baselines/rad_opd_ablations_20261203/queue.log) · [A+B 重跑日志](../ep_loop_runs/baselines/rad_opd_ablations_20261203/retry_A_plus_B.log)

| 组 | `τ` | Pass@1 | 平均实际解码轮数 | 平均新 token | 平均 token-loop | 8K 截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.20 | 53.33%（16/30） | 2.228 | 4,657 | 10,913 | 10 |
| B | 0.20 | 56.67%（17/30） | 2.157 | 4,857 | 11,010 | 12 |
| C | 0.20 | 56.67%（17/30） | 2.249 | 4,450 | 10,542 | 12 |
| **A+B** | 0.20 | **63.33%（19/30）** | 2.243 | 3,890 | 9,259 | 9 |
| A | 0.40 | 76.67%（23/30） | 2.676 | 3,315 | 9,405 | 6 |
| **B** | 0.40 | **83.33%（25/30）** | 2.652 | 3,634 | 10,171 | 6 |
| C | 0.40 | 76.67%（23/30） | 2.702 | 3,345 | 9,573 | 6 |
| A+B | 0.40 | 80.00%（24/30） | 2.673 | 2,938 | 8,388 | 4 |

[A 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A/RAD-OPD/evaluation/math500/responses.summary.json) · [B 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/B/RAD-OPD/evaluation/math500/responses.summary.json) · [C 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/C/RAD-OPD/evaluation/math500/responses.summary.json) · [A+B 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.summary.json)

### 配对结果与解释

- **短预算题池上的外推效果（B → A+B）**。在 `τ=0.20`，4 题由错转对，2 题由对转错。平均 token-loop 下降 15.9%，平均输出缩短约 968 token，实际平均解码轮数从 2.157 升到 2.243。在 `τ=0.40`，2 题由错转对，3 题由对转错，平均 token-loop 下降 17.5%。两档均观测到生成缩短带来的计算量下降。[B 逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/B/RAD-OPD/evaluation/math500/responses.jsonl) · [A+B 逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.jsonl)
- **全题池上的两种改动（A 与 C）**。在同一批训练题上，C 在 `τ=0.20` 比 A 净多答对 1 题。`τ=0.40` 总分相同，两组各自独有 2 道答对题。C 同时使用常规四轮教师和混合 KL，这个比较衡量两套目标的结果差异。[A 逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A/RAD-OPD/evaluation/math500/responses.jsonl) · [C 逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/C/RAD-OPD/evaluation/math500/responses.jsonl)

四组为单次训练和单采样的 30 题快测。短预算题池上的外推有直接配对结果。要量化全题池上的外推、混合 KL 的独立增益及外推与题池的交互，还需补一组同题序、同学习率的无外推、全 Reverse KL Step 2 对照。

## A+B 正式跑

本轮从初始权重训练，使用外推教师目标 `z₄ + 0.25 × (z₄ − z₁)` 和 56 道短预算题。逐步核对了题号，8 步按文件顺序取前 32 题，每题出现一次，每步 4 题 × 4 条。训练固定 `τ=0.20`，学习率 `1e-6`，每条 rollout 上限 4,096 个新 token。共生成 **128 条、449,782 个新 token**，其中 80 条达到 4K 上限、10 条重复停止。训练于 12-03 23:37 完成，用时 **56 分 04 秒**，随后评测用时 **27 分 11 秒**，于 12-04 00:05 结束。[生效配置](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/resolved_config.json) · [短预算题池](../ep_loop_runs/baselines/rad_opd_ablations_20261203/short_train.jsonl) · [训练逐条轨迹](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/rollouts_rank0.jsonl) · [训练指标](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/metrics.jsonl) · [运行日志](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/queue.log)

| MATH-500 前 30 题 | `τ` | Pass@1 | 平均实际解码轮数 | 平均新 token | 平均 token-loop | 8K 截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A+B Step 8 | 0.20 | **56.67%（17/30）** | 2.031 | 4,069 | 8,799 | 10 |
| A+B Step 8 | 0.40 | **83.33%（25/30）** | 2.566 | 2,774 | 7,654 | 5 |

与 128 题顺序正式版逐题配对，`τ=0.20` 有 **6 题由错转对、2 题由对转错**，Pass@1 从 13/30 升到 17/30，8K 截断从 15 条降到 10 条，平均 token-loop 降 **24.0%**。在 `τ=0.40`，两组各有 2 道独有的答对题，总分同为 25/30，平均 token-loop 降 **6.0%**。两轮实际共享 17 道训练题，这组对照衡量外推教师与更换题池的联合变化。[A+B Step 8 评测汇总](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json) · [A+B Step 8 逐条评测](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [128 题顺序版评测汇总](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.summary.json)

同一短题池与外推权重的 A+B 快测使用 `1e-5` 学习率和前 8 道题。正式版相对快测在 `τ=0.20` 从 19/30 降到 17/30，`τ=0.40` 从 24/30 升到 25/30。平均 token-loop 分别降 **5.0%** 和 **8.7%**。学习率、更新步数和题目覆盖随训练档位一并变化。[A+B Step 2 生效配置](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/resolved_config.json) · [A+B Step 2 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.summary.json)

## A+B 四阈值 Step 32 正式跑

2026-12-05 从原始 `Ouro-1.4B-Thinking` 权重开始训练，使用外推教师 `w=0.25` 和当前 212 道短题池。每步顺序取 4 题，每题用种子 `42 / 43 / 44 / 45` 分别按训练阈值 `0 / 0.10 / 0.50 / 1.00` 生成一条回答。学习率为 `1e-6`，训练上限 4K，使用 FP32 Ragged KV、全词表 Reverse KL 和 No-Detach 重放。前 8 步逐题匹配旧 A+B 的题序。32 步实际覆盖前 128 道不同题，共生成 512 条回答、1,498,806 个新 token。Step 8、16、24、32 均保存完整可恢复 checkpoint。训练耗时 **3 小时 08 分 57 秒**，于 12-06 01:12 完成。[生效配置](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/resolved_config.json) · [短题池](../data/rad_opd/short_train.jsonl) · [训练轨迹](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/rollouts_rank0.jsonl) · [运行日志](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/queue.log)

训练阈值按目标平均解码深度 `1 / 2 / 3 / 4` 选择。标定使用原始权重、正确性筛选全题池 `train.jsonl` 前 4 题、每题一个固定种子，在 `[0, 1]` 上按 `0.05` 步长扫 21 点。所选四档的实际平均解码深度分别为 **1.000 / 1.988 / 2.936 / 4.000**。中间点用 4K 上限，两个端点以 256 token 验证。[阈值标定记录](../ep_loop_runs/rad_opd_depth_calibration_train_first4_20261205/grid_summary.json)

### MATH-500 checkpoint 评测

四个 checkpoint 均在 MATH-500 的前 30 题上评测，每题每档一条，使用相同采样种子和 8K 生成上限。Step 32 的评测在 01:38 结束。Step 8、16、24 后续补测于 14:52 完成，共追加 180 条回答。[Step 8 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000008/math500/responses.summary.json) · [Step 16 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000016/math500/responses.summary.json) · [Step 24 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000024/math500/responses.summary.json) · [Step 32 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/math500/responses.summary.json)

| Checkpoint | 评测 `τ` | 8K Pass@1 | 平均实际解码轮数 | 平均 token-loop | 无可提取答案 | 8K 截断 | 重复停止 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 8 | 0.20 | 8/30 | 2.064 | 11,079 | 18 | 11 | 9 |
| Step 8 | 0.40 | 26/30 | 2.475 | 7,890 | 3 | 3 | 0 |
| Step 16 | 0.20 | 10/30 | 1.646 | 7,234 | 19 | 6 | 15 |
| Step 16 | 0.40 | 25/30 | 2.403 | 7,327 | 4 | 4 | 0 |
| Step 24 | 0.20 | 11/30 | 1.687 | 8,806 | 16 | 10 | 6 |
| Step 24 | 0.40 | 25/30 | 2.357 | 7,289 | 4 | 3 | 1 |
| Step 32 | 0.20 | 11/30 | 1.743 | 9,144 | 16 | 11 | 7 |
| Step 32 | 0.40 | 25/30 | 2.370 | 7,342 | 3 | 2 | 1 |

与同题序的旧 A+B Step 8 比较，四阈值版在评测 `τ=0.20` 时平均实际解码轮数接近（2.031 → 2.064），答对数从 17 降到 8。逐题配对有 11 题对转错、2 题错转对，失去的 11 道正确题中有 8 道未提取到答案。到 Step 16，实际解码降到 1.646 轮，复读停止从 9 条增到 15 条。Step 24 和 32 的两档准确率相同，Step 24 的平均 token-loop 两档均较低。[旧 A+B 逐题输出](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [四阈值 Step 8 逐题输出](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000008/math500/responses.jsonl)

按 DAPO 整数 verifier 离线复判训练轨迹，`τ=0 / 0.10` 的 256 条生成中，有 39 条得到可判分整数，22 条答对，177 条达到 4K 上限，40 条复读停止。`τ=0.50 / 1.00` 的 256 条中，有 213 条得到可判分整数，207 条答对。训练时四档的回答等权，教师在这些学生生成的前缀上计算目标。

### 固定训练阈值 Step 8 对照

固定 `τ=0.10` 与 `0.50` 各从原始权重独立训练 8 步。与旧固定 `τ=0.20` A+B 核对了全部 128 条训练请求，题目、题序、样本号和采样种子一致。下表每格依次为 **8K Pass@1 / 平均实际解码轮数 / 平均 token-loop**。[原始权重汇总](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json) · [固定 0.10 汇总](../ep_loop_runs/baselines/rad_opd_ab_fixed_tau_queue_20261206/tau010/RAD-OPD/evaluation/math500/responses.summary.json) · [固定 0.20 汇总](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json) · [固定 0.50 汇总](../ep_loop_runs/baselines/rad_opd_ab_fixed_tau_queue_20261206/tau050/RAD-OPD/evaluation/math500/responses.summary.json)

| 实验 | 评测 `τ=0.20` | 评测 `τ=0.40` |
| --- | ---: | ---: |
| 原始 Ragged KV | 11/30 / 2.343 / 12,599 | 25/30 / 2.523 / 7,677 |
| A+B 固定训练 `τ=0.10`，Step 8 | 19/30 / 2.202 / 10,676 | 25/30 / 2.575 / 7,658 |
| A+B 固定训练 `τ=0.20`，Step 8 | 17/30 / 2.031 / 8,799 | 25/30 / 2.566 / 7,654 |
| A+B 固定训练 `τ=0.50`，Step 8 | 11/30 / 2.385 / 12,151 | 23/30 / 2.552 / 8,220 |

评测 `τ=0.20` 时，固定训练 `0.10` 相对 `0.20` 多答对 2 题，平均 token-loop 多 21.3%。四阈值 Step 32 的两档正确数均与原始权重持平，对应平均 token-loop 分别低 27.4% 和 4.4%。

## A+B 新四阈值与梯度裁剪 Step 32 正式跑

2026-12-06 从原始 `Ouro-1.4B-Thinking` 权重开始，使用外推教师 `w=0.25` 和 212 道短题池 `data/rad_opd/short_train.jsonl`。每步顺序取 4 题，每题用种子 `42 / 43 / 44 / 45` 分别以训练阈值 `0.10 / 0.20 / 0.30 / 0.40` 生成一条回答。训练上限 4K，使用 FP32 Ragged KV、全词表 Reverse KL、No-Detach 重放和 AdamW，学习率 `1e-6`，梯度范数裁剪上限 `10.0`。逐条核对了新旧四阈值方案的 512 个训练请求，覆盖相同的前 128 题，题序和每题的 rollout 编号一致。[Step 16 生效配置](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/resolved_config.json) · [Step 32 生效配置](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/resolved_config.json)

Step 1–16 训练耗时 **1 小时 34 分 04 秒**。从 Step 16 恢复模型、优化器、学习率调度器和随机数状态后，继续顺序训练短题池第 65–128 题，耗时 **1 小时 25 分 31 秒**，于 19:00 完成。Step 8、16、24、32 均保存了可恢复 checkpoint。Step 1–16 和 Step 17–32 的裁剪前最大梯度范数分别为 **4.260** 和 **1.684**，全程均未触发梯度裁剪。[Step 16 运行日志](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/queue.log) · [Step 32 运行日志](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/queue.log) · [逐步训练指标](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/metrics.jsonl)

### MATH-500 checkpoint 评测

Step 16 和 Step 32 均使用 MATH-500 原顺序前 30 题，每题每档一条，生成上限 8K。与旧四阈值 Step 32 逐题核对，题目和采样种子一致。两次评测各保存 60 条回答，分别耗时 **28 分 38 秒**和 **29 分 06 秒**。[Step 16 评测汇总](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/evaluation/math500/responses.summary.json) · [Step 32 评测汇总](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/evaluation/math500/responses.summary.json)

| Checkpoint | 评测 `τ` | 8K Pass@1 | 平均实际解码轮数 | 平均 token-loop | 无可提取答案 | 8K 截断 | 重复停止 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 16 | 0.20 | 16/30 | 2.242 | 10,348 | 11 | 10 | 1 |
| Step 16 | 0.40 | 25/30 | 2.629 | 8,204 | 4 | 5 | 0 |
| Step 32 | 0.20 | **19/30** | 2.337 | 10,162 | 10 | 10 | 0 |
| Step 32 | 0.40 | **25/30** | 2.707 | 7,794 | 4 | 4 | 0 |

从 Step 16 续训到 Step 32，评测 `τ=0.20` 有 **5 题由错转对、2 题由对转错**，净增 3 题。`τ=0.40` 两次答对的是同样 25 题。两档平均实际解码轮数均略升，平均 token-loop 分别下降 **1.8%** 和 **5.0%**。[Step 16 逐题输出](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/evaluation/math500/responses.jsonl) · [Step 32 逐题输出](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/evaluation/math500/responses.jsonl)

与旧四阈值 Step 32 相比，新方案在评测 `τ=0.20` 的正确数从 **11/30 升至 19/30**，重复停止从 7 条降至 0 条，平均实际解码轮数从 **1.743 升至 2.337**，平均 token-loop 从 **9,144 升至 10,162**。在 `τ=0.40`，正确数同为 **25/30**，平均实际解码轮数从 **2.370 升至 2.707**，平均 token-loop 从 **7,342 升至 7,794**。[旧四阈值 Step 32 评测汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/math500/responses.summary.json)
