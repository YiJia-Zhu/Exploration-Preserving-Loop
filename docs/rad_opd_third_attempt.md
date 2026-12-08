# RAD-OPD Third Attempt

2026-12-03 至 12-04 在单张 H100 上完成三次 **4K rollout、固定训练阈值的 Step 8 正式跑**，以及四组 **Step 2 消融快测**，包括跨轮外推教师、短预算训练数据筛选、混合 KL 和「跨轮外推教师 + 短预算训练数据筛选」。[前次实验记录](rad_opd_second_attempt.md) · [RAD-OPD 主方案](rad_opd_current_plan.md)

MATH-500 前 30 题快测、早期对照和全 500 题结果见[统一结果表](#math-500-统一结果表)。

## 共同设置

学生和冻结教师从同一份原始 `Ouro-1.4B-Thinking` 权重初始化，使用 FP32，冻结学生原生退出门。学生用 vLLM-RLT Ragged KV `LAST_EXITED`，prefill 固定 4 轮，decode 训练阈值固定为 `τ=0.20`。每步 4 题 × 每题 4 条，每条最多生成 4,096 个新 token，采样种子为 `42–45`，温度 `1.0`，top-p `0.7`。冻结 HF 教师在学生前缀上执行 4 轮，学生在实际退出轮做 No-Detach 重放。除混合 KL 组外，损失为全词表 Reverse KL。[正式跑配置](../configs/rad_opd_top16.json) · [顺序跑配置](../configs/rad_opd_sequential.json) · [快测配置](../configs/rad_opd_ablation_quick.json) · [训练实现](../ep_loop/fastpath/verl_training.py)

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

在 `τ=0.20`，从随机版到顺序版有 1 题由错转对、5 题由对转错。两组平均实际解码轮数接近，顺序版生成更长，平均 token-loop 增加 29.2%。随机版评测每题提交四条请求后提取首条，顺序版每题提交一条。原始权重同批题的 Pass@1 为 `τ=0.20` 的 **11/30** 和 `τ=0.40` 的 **25/30**。[顺序版逐条评测](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [原始权重评测](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json)

## 两步消融快测

四组学习率均为 `1e-5`，每组依次取各自题池的前 8 道题，生成 32 条训练 rollout。短预算题池从 128 条中按原相对顺序保留 56 条，条件为已有四轮教师回答中至少两条在 4K 内答对并正常 EOS。跨轮外推教师组与混合 KL 组共用同一批 8 题，两组使用短预算题池的实验共用另一批 8 题，两批重合 7 题。此前固定训练阈值的 4K、16K、32K 上限快测在评测 `τ=0.20` 分别得 17、15、14 题，当前批次继续用 4K 训练上限。[实验计划](../ep_loop_runs/baselines/rad_opd_ablations_20261203/plan.json) · [短预算题池](../ep_loop_runs/baselines/rad_opd_ablations_20261203/short_train.jsonl) · [历史上限扫描](../ep_loop_runs/rad_opd_quick_tau020_caps_20261202_205322_ueo1bF/comparison.json)

| 组 | 训练题池 | 蒸馏改动 | 训练新 token | 训练耗时 | 评测耗时 |
| --- | ---: | --- | ---: | ---: | ---: |
| 跨轮外推教师 | 128 | 冻结教师目标 logits 为 `z₄ + 0.25 × (z₄ − z₁)` | 106,378 | 13:37 | 31:03 |
| 短预算训练数据筛选 | 56 | 四轮教师与全词表 Reverse KL | 108,816 | 13:58 | 33:55 |
| 混合 KL | 128 | 四轮教师，`90% Reverse KL + 10% Forward KL` | 107,310 | 13:46 | 31:01 |
| 跨轮外推教师 + 短预算训练数据筛选 | 56 | 跨轮外推教师 | 112,116 | 14:18 | 28:22 |

组合方案首次启动在第 1 步前遇到 PyTorch FileStore 的路径转义错误。更换输出目录后，以同一配置从初始权重重跑，于 21:55 完成两档评测。表内耗时来自成功运行的进程日志。[队列日志](../ep_loop_runs/baselines/rad_opd_ablations_20261203/queue.log) · [跨轮外推教师 + 短预算训练数据筛选重跑日志](../ep_loop_runs/baselines/rad_opd_ablations_20261203/retry_A_plus_B.log)

[跨轮外推教师评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A/RAD-OPD/evaluation/math500/responses.summary.json) · [短预算训练数据筛选评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/B/RAD-OPD/evaluation/math500/responses.summary.json) · [混合 KL 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/C/RAD-OPD/evaluation/math500/responses.summary.json) · [跨轮外推教师 + 短预算训练数据筛选评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.summary.json)

### 配对结果与解释

- **短预算题池上引入跨轮外推教师的效果**。在 `τ=0.20`，4 题由错转对，2 题由对转错。平均 token-loop 下降 15.9%，平均输出缩短约 968 token，实际平均解码轮数从 2.157 升到 2.243。在 `τ=0.40`，2 题由错转对，3 题由对转错，平均 token-loop 下降 17.5%。两档均观测到生成缩短带来的计算量下降。[短预算训练数据筛选逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/B/RAD-OPD/evaluation/math500/responses.jsonl) · [跨轮外推教师 + 短预算训练数据筛选逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.jsonl)
- **全题池上的跨轮外推教师与混合 KL**。在同一批训练题上，混合 KL 组在 `τ=0.20` 比跨轮外推教师组净多答对 1 题。`τ=0.40` 总分相同，两组各自独有 2 道答对题。混合 KL 组使用常规四轮教师，这个比较衡量两套目标的结果差异。[跨轮外推教师逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A/RAD-OPD/evaluation/math500/responses.jsonl) · [混合 KL 逐条评测](../ep_loop_runs/baselines/rad_opd_ablations_20261203/C/RAD-OPD/evaluation/math500/responses.jsonl)

四组为单次训练和单采样的 30 题快测。短预算题池上的外推有直接配对结果。要量化全题池上的外推、混合 KL 的独立增益及外推与题池的交互，还需补一组同题序、同学习率的无外推、全 Reverse KL Step 2 对照。

## 跨轮外推教师 + 短预算训练数据筛选正式训练

本轮从初始权重训练，使用外推教师目标 `z₄ + 0.25 × (z₄ − z₁)` 和 56 道短预算题。逐步核对了题号，8 步按文件顺序取前 32 题，每题出现一次，每步 4 题 × 4 条。训练固定 `τ=0.20`，学习率 `1e-6`，每条 rollout 上限 4,096 个新 token。共生成 **128 条、449,782 个新 token**，其中 80 条达到 4K 上限、10 条重复停止。训练于 12-03 23:37 完成，用时 **56 分 04 秒**，随后评测用时 **27 分 11 秒**，于 12-04 00:05 结束。[生效配置](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/resolved_config.json) · [短预算题池](../ep_loop_runs/baselines/rad_opd_ablations_20261203/short_train.jsonl) · [训练逐条轨迹](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/rollouts_rank0.jsonl) · [训练指标](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/metrics.jsonl) · [运行日志](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/queue.log)

与 128 题顺序正式版逐题配对，`τ=0.20` 有 **6 题由错转对、2 题由对转错**，Pass@1 从 13/30 升到 17/30，8K 截断从 15 条降到 10 条，平均 token-loop 降 **24.0%**。在 `τ=0.40`，两组各有 2 道独有的答对题，总分同为 25/30，平均 token-loop 降 **6.0%**。两轮实际共享 17 道训练题，这组对照衡量外推教师与更换题池的联合变化。[跨轮外推教师 + 短预算训练数据筛选 Step 8 评测汇总](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json) · [跨轮外推教师 + 短预算训练数据筛选 Step 8 逐条评测](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [128 题顺序版评测汇总](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.summary.json)

采用同一短题池和外推权重的两步快测使用 `1e-5` 学习率和前 8 道题。正式版相对快测在 `τ=0.20` 从 19/30 降到 17/30，`τ=0.40` 从 24/30 升到 25/30。平均 token-loop 分别降 **5.0%** 和 **8.7%**。学习率、更新步数和题目覆盖随训练档位一并变化。[跨轮外推教师 + 短预算训练数据筛选 Step 2 生效配置](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/resolved_config.json) · [跨轮外推教师 + 短预算训练数据筛选 Step 2 评测汇总](../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.summary.json)

## 跨轮外推教师 + 短预算训练数据筛选 四阈值 Step 32 正式跑

2026-12-05 从原始 `Ouro-1.4B-Thinking` 权重开始训练，使用外推教师 `w=0.25` 和当前 212 道短题池。每步顺序取 4 题，每题用种子 `42 / 43 / 44 / 45` 分别按训练阈值 `0 / 0.10 / 0.50 / 1.00` 生成一条回答。学习率为 `1e-6`，训练上限 4K，使用 FP32 Ragged KV、全词表 Reverse KL 和 No-Detach 重放。前 8 步逐题匹配固定阈值正式训练的题序。32 步实际覆盖前 128 道不同题，共生成 512 条回答、1,498,806 个新 token。Step 8、16、24、32 均保存完整可恢复 checkpoint。训练耗时 **3 小时 08 分 57 秒**，于 12-06 01:12 完成。[生效配置](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/resolved_config.json) · [短题池](../data/rad_opd/short_train.jsonl) · [训练轨迹](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/rollouts_rank0.jsonl) · [运行日志](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/queue.log)

训练阈值按目标平均解码深度 `1 / 2 / 3 / 4` 选择。标定使用原始权重、正确性筛选全题池 `train.jsonl` 前 4 题、每题一个固定种子，在 `[0, 1]` 上按 `0.05` 步长扫 21 点。所选四档的实际平均解码深度分别为 **1.000 / 1.988 / 2.936 / 4.000**。中间点用 4K 上限，两个端点以 256 token 验证。[阈值标定记录](../ep_loop_runs/rad_opd_depth_calibration_train_first4_20261205/grid_summary.json)

### MATH-500 checkpoint 评测

四个 checkpoint 均在 MATH-500 的前 30 题上评测，每题每档一条，使用相同采样种子和 8K 生成上限。Step 32 的评测在 01:38 结束。Step 8、16、24 后续补测于 14:52 完成，共追加 180 条回答。[Step 8 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000008/math500/responses.summary.json) · [Step 16 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000016/math500/responses.summary.json) · [Step 24 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000024/math500/responses.summary.json) · [Step 32 汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/math500/responses.summary.json)

与同题序的固定阈值 Step 8 比较，四阈值版在评测 `τ=0.20` 时平均实际解码轮数接近（2.031 → 2.064），答对数从 17 降到 8。逐题配对有 11 题对转错、2 题错转对，失去的 11 道正确题中有 8 道未提取到答案。到 Step 16，实际解码降到 1.646 轮，复读停止从 9 条增到 15 条。Step 24 和 32 的两档准确率相同，Step 24 的平均 token-loop 两档均较低。[固定阈值 Step 8 逐题输出](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [四阈值 Step 8 逐题输出](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000008/math500/responses.jsonl)

按 DAPO 整数 verifier 离线复判训练轨迹，`τ=0 / 0.10` 的 256 条生成中，有 39 条得到可判分整数，22 条答对，177 条达到 4K 上限，40 条复读停止。`τ=0.50 / 1.00` 的 256 条中，有 213 条得到可判分整数，207 条答对。训练时四档的回答等权，教师在这些学生生成的前缀上计算目标。

### 固定训练阈值 Step 8 对照

固定 `τ=0.10` 与 `0.50` 各从原始权重独立训练 8 步。与采用相同教师和短题筛选、固定 `τ=0.20` 的训练核对了全部 128 条训练请求，题目、题序、样本号和采样种子一致。[原始权重汇总](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json) · [固定 0.10 汇总](../ep_loop_runs/baselines/rad_opd_ab_fixed_tau_queue_20261206/tau010/RAD-OPD/evaluation/math500/responses.summary.json) · [固定 0.20 汇总](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json) · [固定 0.50 汇总](../ep_loop_runs/baselines/rad_opd_ab_fixed_tau_queue_20261206/tau050/RAD-OPD/evaluation/math500/responses.summary.json)

评测 `τ=0.20` 时，固定训练 `0.10` 相对 `0.20` 多答对 2 题，平均 token-loop 多 21.3%。四阈值 Step 32 的两档正确数均与原始权重持平，对应平均 token-loop 分别低 27.4% 和 4.4%。

## 跨轮外推教师 + 短预算训练数据筛选 新四阈值与梯度裁剪 Step 32 正式跑

2026-12-06 从原始 `Ouro-1.4B-Thinking` 权重开始，使用外推教师 `w=0.25` 和 212 道短题池 `data/rad_opd/short_train.jsonl`。每步顺序取 4 题，每题用种子 `42 / 43 / 44 / 45` 分别以训练阈值 `0.10 / 0.20 / 0.30 / 0.40` 生成一条回答。训练上限 4K，使用 FP32 Ragged KV、全词表 Reverse KL、No-Detach 重放和 AdamW，学习率 `1e-6`，梯度范数裁剪上限 `10.0`。逐条核对了新旧四阈值方案的 512 个训练请求，覆盖相同的前 128 题，题序和每题的 rollout 编号一致。[Step 16 生效配置](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/resolved_config.json) · [Step 32 生效配置](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/resolved_config.json)

Step 1–16 训练耗时 **1 小时 34 分 04 秒**。从 Step 16 恢复模型、优化器、学习率调度器和随机数状态后，继续顺序训练短题池第 65–128 题，耗时 **1 小时 25 分 31 秒**，于 19:00 完成。Step 8、16、24、32 均保存了可恢复 checkpoint。Step 1–16 和 Step 17–32 的裁剪前最大梯度范数分别为 **4.260** 和 **1.684**，全程均未触发梯度裁剪。[Step 16 运行日志](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/queue.log) · [Step 32 运行日志](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/queue.log) · [逐步训练指标](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/metrics.jsonl)

### MATH-500 checkpoint 评测

Step 16 和 Step 32 均使用 MATH-500 原顺序前 30 题，每题每档一条，生成上限 8K。与旧四阈值 Step 32 逐题核对，题目和采样种子一致。两次评测各保存 60 条回答，分别耗时 **28 分 38 秒**和 **29 分 06 秒**。[Step 16 评测汇总](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/evaluation/math500/responses.summary.json) · [Step 32 评测汇总](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/evaluation/math500/responses.summary.json)

从 Step 16 续训到 Step 32，评测 `τ=0.20` 有 **5 题由错转对、2 题由对转错**，净增 3 题。`τ=0.40` 两次答对的是同样 25 题。两档平均实际解码轮数均略升，平均 token-loop 分别下降 **1.8%** 和 **5.0%**。[Step 16 逐题输出](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/evaluation/math500/responses.jsonl) · [Step 32 逐题输出](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/evaluation/math500/responses.jsonl)

与旧四阈值 Step 32 相比，新方案在评测 `τ=0.20` 的正确数从 **11/30 升至 19/30**，重复停止从 7 条降至 0 条，平均实际解码轮数从 **1.743 升至 2.337**，平均 token-loop 从 **9,144 升至 10,162**。在 `τ=0.40`，正确数同为 **25/30**，平均实际解码轮数从 **2.370 升至 2.707**，平均 token-loop 从 **7,342 升至 7,794**。[旧四阈值 Step 32 评测汇总](../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/math500/responses.summary.json)

## MATH-500 统一结果表

2026-12-06 从新四阈值方案的 Step 32 恢复模型、优化器、学习率调度器和随机数状态，按顺序使用短题池第 129–192 题续训至 Step 48。续训耗时 **1 小时 27 分 13 秒**，保存 Step 40 和 Step 48 完整 checkpoint，裁剪前最大梯度范数为 **3.151**。[续训日志](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step48_20261206/queue.log) · [逐步训练指标](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step48_20261206/RAD-OPD/metrics.jsonl)

表从组合方案的 Step 2 消融起，汇总此后的 MATH-500 快测和全量评测，并附原始权重基线及早期的随机与顺序 Step 8 对照。旧四阈值指训练 `[0, 0.10, 0.50, 1.00]`，新四阈值指训练 `[0.10, 0.20, 0.30, 0.40]` 加梯度裁剪上限 `10.0`。表中 Ragged KV 后的 `τ` 是评测阈值。更早的训练 rollout 上限和精度快测见前两次实验记录。[首轮快测](rad_opd_first_attempt.md#math-500-快测2026-12-01) · [第二轮历史对照](rad_opd_second_attempt.md#math-500-前-30-题对照)

各组在单张 H100 上运行，生成上限 8,192 个新 token，温度 `1.0`，top-p `0.7`，使用 Math-Verify 判分。表中 **前 30 题**和**全 500 题**各自逐条核对题号、题面哈希、`sample=0` 和采样种子。随机版 Step 8 从四样本评测中取前 30 题首样本。平均实际解码轮数按 decode token 加权，token-loop 计入 prefill 和 decode。

**生成吞吐**用每组输出的新 token 总数除以批次生成墙钟时间之和。计时覆盖 prefill 和 decode，模型加载与外部判分在计时范围之外。Ragged KV 使用 FP32 vLLM-RLT，每批最多 8 条，取引擎日志的 `rlt_batch_finished.seconds`。Dense 4-Loop 和 Static 2-Loop 使用 BF16 官方 vLLM 0.26，把该组请求一次提交给引擎进行连续批处理，取一次 `batch_wall_seconds`。随机版首样本行的吞吐留空，原始批次计时覆盖每题的四条回答。计数列依次是无可提取答案、8K 截断和因重复停止的回答数。[Ragged KV 计时](../ep_loop/fastpath/rlt_server.py#L140) · [固定轮数计时](../ep_loop/fastpath/vllm_server.py#L178)

| 评测范围 | 训练方案 / 权重 | 推理配置 | 8K Pass@1 | 平均实际解码轮数 | 平均新 token | 平均每题 token-loop | 生成吞吐（token/s） | 未提取 / 截断 / 重复 | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 前 30 题 | 原始 Ouro | Dense 4-Loop | 24/30（80.0%） | 4.000 | 2,773 | 11,625 | 458.8 | 4 / 4 / 0 | [汇总][quick-dense] |
| 前 30 题 | 原始 Ouro | Ragged KV `τ=0.20` | 11/30（36.7%） | 2.343 | 5,148 | 12,599 | 131.2 | 16 / 8 / 8 | [汇总][quick-ouro] |
| 前 30 题 | 原始 Ouro | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.523 | 2,830 | 7,677 | 118.4 | 3 / 4 / 0 | [汇总][quick-ouro] |
| 前 30 题 | 随机取题 Step 8（45 题池，首样本） | Ragged KV `τ=0.20` | 17/30（56.7%） | 2.075 | 4,060 | 8,959 | — | 10 / 10 / 1 | [逐题][quick-random] |
| 前 30 题 | 顺序取题 Step 8（128 题池） | Ragged KV `τ=0.20` | 13/30（43.3%） | 2.065 | 5,345 | 11,571 | 147.9 | 14 / 15 / 0 | [汇总][quick-seq] |
| 前 30 题 | 顺序取题 Step 8（128 题池） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.587 | 2,940 | 8,140 | 120.1 | 5 / 5 / 1 | [汇总][quick-seq] |
| 前 30 题 | 跨轮外推教师 Step 2 | Ragged KV `τ=0.20` | 16/30（53.3%） | 2.228 | 4,657 | 10,913 | 139.8 | 12 / 10 / 2 | [汇总][quick-a] |
| 前 30 题 | 跨轮外推教师 Step 2 | Ragged KV `τ=0.40` | 23/30（76.7%） | 2.676 | 3,315 | 9,405 | 116.4 | 6 / 6 / 1 | [汇总][quick-a] |
| 前 30 题 | 短预算训练数据筛选 Step 2 | Ragged KV `τ=0.20` | 17/30（56.7%） | 2.157 | 4,857 | 11,010 | 132.8 | 12 / 12 / 0 | [汇总][quick-b] |
| 前 30 题 | 短预算训练数据筛选 Step 2 | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.652 | 3,634 | 10,171 | 117.4 | 5 / 6 / 0 | [汇总][quick-b] |
| 前 30 题 | 混合 KL Step 2 | Ragged KV `τ=0.20` | 17/30（56.7%） | 2.249 | 4,450 | 10,542 | 135.6 | 12 / 12 / 0 | [汇总][quick-c] |
| 前 30 题 | 混合 KL Step 2 | Ragged KV `τ=0.40` | 23/30（76.7%） | 2.702 | 3,345 | 9,573 | 115.8 | 6 / 6 / 0 | [汇总][quick-c] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 2（56 题池） | Ragged KV `τ=0.20` | 19/30（63.3%） | 2.243 | 3,890 | 9,259 | 127.0 | 9 / 9 / 1 | [汇总][quick-extrapolated-short] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 2（56 题池） | Ragged KV `τ=0.40` | 24/30（80.0%） | 2.673 | 2,938 | 8,388 | 113.9 | 5 / 4 / 1 | [汇总][quick-extrapolated-short] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 8（56 题池，固定 `0.20`） | Ragged KV `τ=0.20` | 17/30（56.7%） | 2.031 | 4,069 | 8,799 | 146.4 | 11 / 10 / 1 | [汇总][quick-fixed020] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 8（56 题池，固定 `0.20`） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.566 | 2,774 | 7,654 | 106.7 | 5 / 5 / 0 | [汇总][quick-fixed020] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 16（56 题池，`0.20 → 0.40`） | Ragged KV `τ=0.20` | 20/30（66.7%） | 2.116 | 4,032 | 9,067 | 131.0 | 7 / 7 / 0 | [汇总][quick-staged16] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 16（56 题池，`0.20 → 0.40`） | Ragged KV `τ=0.40` | 27/30（90.0%） | 2.618 | 2,833 | 7,953 | 116.5 | 2 / 2 / 0 | [汇总][quick-staged16] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 24（56 题池，`0.20 → 0.40 → 0.80`） | Ragged KV `τ=0.20` | 18/30（60.0%） | 2.162 | 3,823 | 8,800 | 137.3 | 12 / 9 / 3 | [汇总][quick-staged24] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 24（56 题池，`0.20 → 0.40 → 0.80`） | Ragged KV `τ=0.40` | 24/30（80.0%） | 2.634 | 2,487 | 7,083 | 107.5 | 4 / 4 / 0 | [汇总][quick-staged24] |
| 前 30 题 | 外推教师 + 512 题全池，旧四阈值 Step 8 | Ragged KV `τ=0.20` | 8/30（26.7%） | 1.951 | 5,297 | 10,868 | 153.4 | 19 / 12 / 8 | [汇总][quick-fullpool] |
| 前 30 题 | 外推教师 + 512 题全池，旧四阈值 Step 8 | Ragged KV `τ=0.40` | 27/30（90.0%） | 2.469 | 3,143 | 8,294 | 117.7 | 3 / 4 / 0 | [汇总][quick-fullpool] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 8（212 题池） | Ragged KV `τ=0.20` | 8/30（26.7%） | 2.064 | 5,108 | 11,079 | 141.3 | 18 / 11 / 9 | [汇总][quick-old8] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 8（212 题池） | Ragged KV `τ=0.40` | 26/30（86.7%） | 2.475 | 2,972 | 7,890 | 118.0 | 3 / 3 / 0 | [汇总][quick-old8] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 16（212 题池） | Ragged KV `τ=0.20` | 10/30（33.3%） | 1.646 | 4,070 | 7,234 | 184.9 | 19 / 6 / 15 | [汇总][quick-old16] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 16（212 题池） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.403 | 2,827 | 7,327 | 124.6 | 4 / 4 / 0 | [汇总][quick-old16] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 24（212 题池） | Ragged KV `τ=0.20` | 11/30（36.7%） | 1.687 | 4,903 | 8,806 | 181.6 | 16 / 10 / 6 | [汇总][quick-old24] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 24（212 题池） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.357 | 2,866 | 7,289 | 140.6 | 4 / 3 / 1 | [汇总][quick-old24] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 32（212 题池） | Ragged KV `τ=0.20` | 11/30（36.7%） | 1.743 | 4,941 | 9,144 | 174.7 | 16 / 11 / 7 | [汇总][quick-old32] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 旧四阈值 Step 32（212 题池） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.370 | 2,872 | 7,342 | 123.3 | 3 / 2 / 1 | [汇总][quick-old32] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 8（212 题池，固定 `0.10`） | Ragged KV `τ=0.20` | 19/30（63.3%） | 2.202 | 4,606 | 10,676 | 135.9 | 10 / 10 / 1 | [汇总][quick-fixed010] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 8（212 题池，固定 `0.10`） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.575 | 2,767 | 7,658 | 116.2 | 3 / 3 / 0 | [汇总][quick-fixed010] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 8（212 题池，固定 `0.50`） | Ragged KV `τ=0.20` | 11/30（36.7%） | 2.385 | 4,871 | 12,151 | 130.2 | 18 / 11 / 7 | [汇总][quick-fixed050] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 Step 8（212 题池，固定 `0.50`） | Ragged KV `τ=0.40` | 23/30（76.7%） | 2.552 | 3,012 | 8,220 | 119.0 | 4 / 6 / 0 | [汇总][quick-fixed050] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 16（212 题池） | Ragged KV `τ=0.20` | 16/30（53.3%） | 2.242 | 4,376 | 10,348 | 136.9 | 11 / 10 / 1 | [汇总][quick-new16] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 16（212 题池） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.629 | 2,917 | 8,204 | 116.8 | 4 / 5 / 0 | [汇总][quick-new16] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 32（212 题池） | Ragged KV `τ=0.20` | 19/30（63.3%） | 2.337 | 4,120 | 10,162 | 125.0 | 10 / 10 / 0 | [汇总][quick-new32] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 32（212 题池） | Ragged KV `τ=0.40` | 25/30（83.3%） | 2.707 | 2,682 | 7,794 | 107.7 | 4 / 4 / 0 | [汇总][quick-new32] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Ragged KV `τ=0.20` | 23/30（76.7%） | 2.355 | 3,500 | 8,778 | 130.4 | 5 / 6 / 0 | [汇总][quick-new48] |
| 前 30 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Ragged KV `τ=0.40` | 24/30（80.0%） | 2.795 | 2,865 | 8,541 | 101.8 | 4 / 4 / 0 | [汇总][quick-new48] |
| 全 500 题 | 原始 Ouro | Static 2-Loop | 387/500（77.4%） | 2.000 | 3,116 | 6,462 | 1,364.8 | 88 / 80 / 13 | [汇总][full-static] |
| 全 500 题 | 原始 Ouro | Dense 4-Loop | 432/500（86.4%） | 4.000 | 2,741 | 11,424 | 662.6 | 58 / 53 / 9 | [汇总][full-dense] |
| 全 500 题 | 原始 Ouro | Ragged KV `τ=0.10` | 210/500（42.0%） | 1.994 | 4,715 | 9,863 | 150.3 | 239 / 170 / 76 | [汇总][full-ouro010] |
| 全 500 题 | 原始 Ouro | Ragged KV `τ=0.15` | 203/500（40.6%） | 2.144 | 4,732 | 10,607 | 142.1 | 243 / 146 / 108 | [汇总][full-ouro015] |
| 全 500 题 | 原始 Ouro | Ragged KV `τ=0.20` | 202/500（40.4%） | 2.308 | 4,766 | 11,462 | 130.9 | 254 / 140 / 126 | [汇总][full-ouro] |
| 全 500 题 | 原始 Ouro | Ragged KV `τ=0.40` | 421/500（84.2%） | 2.490 | 2,858 | 7,578 | 118.0 | 66 / 69 / 5 | [汇总][full-ouro] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 32（212 题池） | Ragged KV `τ=0.20` | 338/500（67.6%） | 2.284 | 3,674 | 8,852 | 130.0 | 138 / 127 / 18 | [汇总][full-step32] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 32（212 题池） | Ragged KV `τ=0.40` | 424/500（84.8%） | 2.691 | 2,648 | 7,588 | 108.7 | 61 / 55 / 7 | [汇总][full-step32] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Static 2-Loop | 388/500（77.6%） | 2.000 | 3,129 | 6,489 | 1,335.3 | 89 / 83 / 14 | [汇总][full-step48-static] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Dense 4-Loop | 429/500（85.8%） | 4.000 | 2,760 | 11,500 | 652.6 | 54 / 52 / 5 | [汇总][full-step48-dense] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Ragged KV `τ=0.10` | 345/500（69.0%） | 2.145 | 3,488 | 7,946 | 136.5 | 128 / 116 / 17 | [汇总][full-step48-010] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Ragged KV `τ=0.15` | 358/500（71.6%） | 2.247 | 3,471 | 8,262 | 131.6 | 118 / 110 / 13 | [汇总][full-step48-015] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Ragged KV `τ=0.20` | 353/500（70.6%） | 2.362 | 3,567 | 8,886 | 126.3 | 130 / 118 / 17 | [汇总][full-step48] |
| 全 500 题 | 跨轮外推教师 + 短预算训练数据筛选 新四阈值 Step 48（212 题池） | Ragged KV `τ=0.40` | 420/500（84.0%） | 2.749 | 2,731 | 7,970 | 107.9 | 67 / 63 / 11 | [汇总][full-step48] |

在 `τ=0.10`，Step 48 相对原始 Ouro 有 **145 题由错转对、10 题由对转错**，净增 **135 题（+27.0 个百分点）**。平均实际解码轮数从 **1.994 升至 2.145**，平均每题 token-loop 降低 **19.4%**，整组引擎生成时间缩短 **18.5%**。同一 Step 48 的 `τ=0.10` 比 `τ=0.15` 少答对 **13 题**，平均每题 token-loop 少 **3.8%**。[原始 Ouro 汇总][full-ouro010] · [Step 48 汇总][full-step48-010]

在 `τ=0.15`，Step 48 相对原始 Ouro 多答对 **155 题**，输出 token 总量从 **236.6 万降至 173.6 万**，整组引擎生成时间从 **4 小时 37 分 27 秒降至 3 小时 39 分 50 秒**（−20.8%）。同一 Step 48 从 `τ=0.20` 降至 `0.15` 后，Pass@1 从 **70.6% 升至 71.6%**，平均每题 token-loop 降 **7.0%**。Static 2-Loop 相对 Step 48 `τ=0.15` 多答对 **29 题**，平均每题 token-loop 少 **21.8%**。在 `τ=0.40`，Step 32 相对原始 Ragged KV 多答对 **3 题**，平均每题 token-loop 增加 **0.13%**。

[quick-dense]: ../ep_loop_runs/rad_opd_math30_20261201/dense4_8k/responses.summary.json
[quick-ouro]: ../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json
[quick-random]: ../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/evaluation/math500/responses.jsonl
[quick-seq]: ../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.summary.json
[quick-a]: ../ep_loop_runs/baselines/rad_opd_ablations_20261203/A/RAD-OPD/evaluation/math500/responses.summary.json
[quick-b]: ../ep_loop_runs/baselines/rad_opd_ablations_20261203/B/RAD-OPD/evaluation/math500/responses.summary.json
[quick-c]: ../ep_loop_runs/baselines/rad_opd_ablations_20261203/C/RAD-OPD/evaluation/math500/responses.summary.json
[quick-extrapolated-short]: ../ep_loop_runs/baselines/rad_opd_ablations_20261203/A_plus_B/RAD-OPD/evaluation/math500/responses.summary.json
[quick-fixed020]: ../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json
[quick-staged16]: ../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/RAD-OPD/evaluation/math500/responses.summary.json
[quick-staged24]: ../ep_loop_runs/baselines/rad_opd_short_steering_tau080_step24_20261204/RAD-OPD/evaluation/math500/responses.summary.json
[quick-fullpool]: ../ep_loop_runs/baselines/rad_opd_per_rollout_tau_formal_20261205/RAD-OPD/evaluation/math500/responses.summary.json
[quick-old8]: ../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000008/math500/responses.summary.json
[quick-old16]: ../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000016/math500/responses.summary.json
[quick-old24]: ../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/checkpoints/update_000024/math500/responses.summary.json
[quick-old32]: ../ep_loop_runs/baselines/rad_opd_ab_per_rollout_tau_step32_20261205/RAD-OPD/evaluation/math500/responses.summary.json
[quick-fixed010]: ../ep_loop_runs/baselines/rad_opd_ab_fixed_tau_queue_20261206/tau010/RAD-OPD/evaluation/math500/responses.summary.json
[quick-fixed050]: ../ep_loop_runs/baselines/rad_opd_ab_fixed_tau_queue_20261206/tau050/RAD-OPD/evaluation/math500/responses.summary.json
[quick-new16]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step16_20261206/RAD-OPD/evaluation/math500/responses.summary.json
[quick-new32]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step32_20261206/RAD-OPD/evaluation/math500/responses.summary.json
[quick-new48]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step48_20261206/RAD-OPD/evaluation/math500/responses.summary.json
[full-static]: ../ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/static2/responses.summary.json
[full-dense]: ../ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/dense4/responses.summary.json
[full-ouro010]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/ouro_tau010/responses.summary.json
[full-ouro015]: ../ep_loop_runs/baselines/rad_opd_ouro_step48_math500_tau015_20261208/ouro/responses.summary.json
[full-ouro]: ../ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/ragged/responses.summary.json
[full-step32]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_math500_step32_step48_20261206/step32/responses.summary.json
[full-step48-static]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/step48_static2/responses.summary.json
[full-step48-dense]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/step48_dense4/responses.summary.json
[full-step48-010]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/step48_tau010/responses.summary.json
[full-step48-015]: ../ep_loop_runs/baselines/rad_opd_ouro_step48_math500_tau015_20261208/step48/responses.summary.json
[full-step48]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_math500_step32_step48_20261206/step48/responses.summary.json
