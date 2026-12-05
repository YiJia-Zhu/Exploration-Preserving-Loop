# RAD-OPD 第二次正式实验

2026-12-02 在单张 H100 上训练 `Ouro-1.4B-Thinking`，配置目标为 16 步，实际在 **Checkpoint 8** 停训。第 9 步在 rollout 阶段中断。本文记录已提交的 8 步和 Checkpoint 8 的评测。 [实际生效配置](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/resolved_config.json) · [Checkpoint 8](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/checkpoints/update_000008/checkpoint.complete.json) · [训练日志](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/run.log)

## 训练配置

| 参数 | 实际设置 |
| --- | --- |
| 初始权重 | 学生和教师均使用原始 `Ouro-1.4B-Thinking`，revision `3aaa2224253a92ca45cf2e3d427c360e1ef9c93d`，启用原生 Thinking |
| 更新对象 | 冻结满 4 轮教师与学生原生退出门，更新学生主干。Checkpoint 8 的 2,049 个退出门参数与原始权重逐元素一致 |
| 学生 rollout | vLLM-RLT v0.2.0，Ragged KV `LAST_EXITED`，prefill 固定 4 轮并从第 4 轮采样首个 token，decode 按阈值早退 |
| 教师和损失 | 冻结 HF 教师在同一段学生输出上执行 4 轮。学生沿实际退出轨迹做 No-Detach 重放，在实际退出轮最小化全词表 `KL(学生 ∥ 教师)` |
| 精度 | 学生 rollout 的权重和 KV、verl 重放和 AdamW 主权重均为 FP32。HF 教师用 BF16 混合精度。训练关闭 TF32 |
| 批量 | 每步 4 题 × 每题 4 条，每步 16 条。同一步内无放回，跨步独立抽样。全局种子 `42`，每题四条的 rollout 种子为 `42 / 43 / 44 / 45` |
| 训练阈值 | 每题抽一次 `τ`，同题的四条 rollout 共用。80% 在 `[0.18, 0.40]` 均匀采样，20% 均分给 `0.40 / 0.50 / 0.60 / 1.00` |
| 生成 | 单条最多 32,768 个新 token，prompt 上限 1,024 token。温度 `1.0`，top-p `0.7`。EOS、达到上限或末尾 1–64-token 片段连续重复 8 次时停止 |
| 训练样本和 token | 保留所有已生成轨迹，包括长度截断和重复提前停止的回答。每条回答内按 token 平均 KL，再对 16 条回答等权平均 |
| 优化器 | 单卡 verl FSDP，每个 microbatch 1 条回答。AdamW，学习率 `1e-6`，weight decay `0.01`，betas `(0.9, 0.999)`，eps `1e-8`，无 warmup 和梯度裁剪 |
| 保存 | 每步保存可恢复状态，每 4 步导出 Hugging Face 权重。保留的导出目录为 Checkpoint 4 和 Checkpoint 8 |

训练通过 `scripts/train_stage_distillation.py` 加载正式配置。退出阈值作用于学生的原生退出门。教师在学生已经生成的前缀上打分，反传保留经过复用 KV 的梯度。 [正式配置](../configs/rad_opd_formal_fp32.json) · [实际启动脚本](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/run_formal.sh) · [训练实现](../ep_loop/fastpath/verl_training.py) · [阈值与重放实现](../ep_loop/ragged.py) · [rollout 引擎日志](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/rlt_rollout.log)

## 数据

训练读取本地 DAPO-Math-17k Parquet。清洗保留原始 prompt 消息。相同 prompt 和相同答案只留一条，答案冲突的 prompt 整组删除。用 **MATH-500 全 500 题**及 **AIME 2024 全 30 题**去污染，然后按实际训练 tokenizer 和 Thinking 模板检查 prompt 长度。题池仅依据这些数据规则筛选。

| 数据处理阶段 | 数量 |
| --- | ---: |
| DAPO 原始 Parquet 行数 | 1,791,700 |
| 按完整 prompt 消息去重后的不同 prompt | 17,398 |
| 删除答案冲突的 7 组后 | 17,391 |
| 与 MATH-500 重合的训练 prompt | 7，涉及 5 道评测题 |
| 与 AIME 2024 重合的训练 prompt | 0 |
| 写入训练 JSONL | 17,384 |
| tokenizer 检查删除超过 1,024 token 的 prompt | 17 |
| 正式训练可用题数 | **17,367** |
| 实际训练抽到的不同题数 | **32**，每题生成 4 条 |

评测重合按规范化后完整题干在训练消息中的子串匹配。规范化包括 Unicode NFKC、移除空白和冗余 LaTeX `\left`、`\right`。在 17,384 条记录上对两个评测集分别复查，全文命中均为零。该检查覆盖全文匹配，语义改写和近似题需要另行核对。清洗清单记录了 source/output SHA-256、冲突标签、命中题号和 17 个超长 prompt 的 ID。 [原始 Parquet](../data/DAPO-Math-17k/data/dapo-math-17k.parquet) · [审计清单](../data/dapo_formal/train.manifest.json) · [实际训练数据报告](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/data_report.json) · [重合检查实现](../ep_loop/evaluation_data.py#L89)

评测使用 MATH-500 测试集原顺序前 30 题和 AIME 2024 全 30 题。实际评测为每题一条。Pass@1 分母为 30，采样种子由全局种子 `42`、题目提示哈希和样本号 `0` 派生。AIME 基线与 Checkpoint 8 的 tokenizer 输入已按全部 30 题逐条核对。 [MATH-500 原始测试集](../../huggingface_datasets/MATH-500/test.jsonl) · [AIME 2024 题集](../ep_loop_runs/aime2024_phase0_20261125_FI3s1w/aime/aime2024.jsonl)

## 训练过程与故障恢复

每行是一次成功提交的更新。首轮退出比例与平均解码轮数均按实际 decode token 加权，排除 prefill 预测的首个 token。步耗时含保存，排除失败的第 2 步尝试及独立诊断。阈值显示至小数点后三位。

| 步 | 四题的 `τ` | Reverse KL | 梯度范数 | 平均解码轮数 | 首轮退出 | 新 token | 32K 截断 | 步耗时 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.600 / 0.391 / 0.500 / 0.285 | 0.00702 | 0.290 | 2.853 | 0.0% | 128,831 | 0 | 3,442 s |
| 2 | 0.206 / 0.206 / 0.283 / 0.303 | 0.08720 | 2.992 | 2.014 | 33.5% | 227,031 | 2 | 4,592 s |
| 3 | 0.217 / 0.600 / 0.349 / 0.230 | 0.08659 | 3.025 | 2.292 | 34.3% | 85,793 | 0 | 1,629 s |
| 4 | 0.352 / 0.243 / 0.354 / 0.213 | 0.08537 | 2.952 | 2.108 | 23.5% | 269,087 | 5 | 5,930 s |
| 5 | 0.296 / 0.252 / 0.400 / 1.000 | 0.04305 | 1.407 | 3.278 | 1.9% | 141,076 | 0 | 4,060 s |
| 6 | 1.000 / 0.185 / 0.227 / 0.391 | 0.05957 | 1.971 | 1.938 | 52.5% | 194,438 | 2 | 3,669 s |
| 7 | 0.252 / 0.356 / 0.266 / 0.212 | 0.07207 | 1.920 | 1.934 | 42.2% | 161,391 | 3 | 3,187 s |
| 8 | 0.285 / 0.301 / 0.310 / 0.380 | 0.01440 | 0.593 | 2.363 | 0.0% | 138,103 | 1 | 3,143 s |

8 步共 **128 条 rollout、1,345,750 个新 token**，80 条 EOS、35 条触发重复停止、13 条达到 32K。成功更新累计约 8 小时 14 分，学生生成约 7 小时 7 分，占约 86%。FP32 `LAST_EXITED` 在该卡上为每条 32K 请求预留四轮物理 KV，同一时刻只接纳一条这类请求。 [训练指标](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/metrics.jsonl) · [逐条轨迹](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/rollouts_rank0.jsonl) · [训练阶段日志](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/events_rank0.jsonl) · [TensorBoard 日志目录](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/tensorboard/)

第 2 步第一次尝试在学生 FP32 重放时 CUDA OOM。当时 CUDA 已分配 77.23 GiB，下一次分配需要 708 MiB。修复对输入序列超过 16,384 token 的 CUDA Ragged 重放启用 `save_on_cpu(pin_memory=True)`，将反传保存的张量移到 CPU，保留计算精度和 No-Detach 梯度。用第 1 步的权重及优化器状态做了含 32K 合成轨迹的独立反传诊断，CUDA 峰值分配为 50.23 GiB。恢复第 1 步后重跑第 2 步，16 条请求的题号、阈值、种子和生成长度均与首次尝试一致。正式第 2 步的两条满 32K 轨迹完成了更新，此后训练正常到第 8 步。 [修复位置](../ep_loop/fastpath/verl_training.py#L171) · [诊断日志](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/diagnostic_32k_replay_0iZ02S/probe.log) · [训练与恢复日志](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/run.log)

Reverse KL 衡量当步的学生轨迹与教师分布之间的差距。第 1 步到第 2 步首轮退出占比从 0% 变为 33.5%，同时更换了题目和阈值，第 8 步首轮退出占比又回到 0%。这一组训练日志混合了在线批次的变化和权重更新的影响。衡量同一轨迹上的收敛，需要固定生成 token 和逐 token 退出轮次，再比较初始权重与 Checkpoint 8 的 KL。

## MATH-500 前 30 题

Checkpoint 8 使用 FP32 vLLM-RLT，原生 Thinking、温度 `1.0`、top-p `0.7`、32,768 新 token 上限，按最后一个 `\boxed{}` 用 Math-Verify 判分。依次跑完 `τ=0.20 / 0.40 / 0.15`，共 90 条。

| 实验组 | `τ` | Pass@1 | 平均实际解码轮数 | 首轮退出 | 平均新 token | 32K 截断 | 重复停止 | 平均 token-loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAD-OPD Checkpoint 8，Ragged KV | 0.15 | 53.33%（16/30） | 1.462 | 79.0% | 10,288 | 7/30 | 5/30 | 15,581 |
| RAD-OPD Checkpoint 8，Ragged KV | 0.20 | 43.33%（13/30） | 1.556 | 74.4% | 11,737 | 8/30 | 9/30 | 18,803 |
| RAD-OPD Checkpoint 8，Ragged KV | 0.40 | 83.33%（25/30） | 2.477 | 0.0% | 4,244 | 0/30 | 1/30 | 11,047 |

平均 token-loop 包含 prefill 和实际 decode。`τ=0.40` 的实际解码轮数为三组最高，平均生成长度和平均 token-loop 均为三组最低。 [MATH 启动配置](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/math500_first30_step8/config.json) · [MATH 32K 汇总](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/math500_first30_step8/responses.summary.json)

同一 MATH-500 前 30 题的历史 **8K** 原始权重对照如下。预算差异应随分数一并引用。 [MATH 快测记录](rad_opd_first_attempt.md#math-500-快测2026-12-01) · [原始 Dense 4-Loop](../ep_loop_runs/rad_opd_math30_20261201/dense4_8k/responses.summary.json) · [原始 Ragged KV](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json)

| 历史 MATH 对照 | 推理精度 | `τ` | 8K Pass@1 | 平均实际解码轮数 | 平均新 token | 8K 截断 | 重复停止 | 平均 token-loop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense 4-Loop | BF16 | — | 80.00%（24/30） | 4.000 | 2,773 | 4/30 | 0/30 | 11,625 |
| 原始权重 Ragged KV | FP32 | 0.20 | 36.67%（11/30） | 2.343 | 5,148 | 8/30 | 8/30 | 12,599 |
| 原始权重 Ragged KV | FP32 | 0.40 | 83.33%（25/30） | 2.523 | 2,830 | 4/30 | 0/30 | 7,677 |

## AIME 2024 与 baseline

四组计划统一用全 30 题、每题一条、32K 生成上限、逐题配对种子、温度 `1.0`、top-p `0.7` 和整数答案判分。Dense 4-Loop 和 Static 2-Loop 使用原始权重，prefill 和 decode 分别固定执行 4 轮或 2 轮，配置为官方 vLLM `0.26.0+cu129` 的 BF16 路径。两组 Ragged KV 配置为 vLLM-RLT FP32，满四轮 prefill，decode 用 `τ=0.15`。

| 实验组 | 本次推理精度 | 本次 32K Pass@1 / 进度 | 16K 配对 Pass@1（每题 1 条） | 历史 16K Pass@1（每题 4 条） |
| --- | --- | --- | ---: | ---: |
| Dense 4-Loop，原始 Ouro 权重 | BF16 | 生成中止，暂无整组分数 | 50.00%（15/30） | 49.17%（59/120） |
| Static 2-Loop，原始 Ouro 权重 | BF16 | 已取消 | 30.00%（9/30） | 25.00%（30/120） |
| Ragged KV `τ=0.15`，原始 Ouro 权重 | FP32 | 已取消 | 3.33%（1/30） | 4.17%（5/120） |
| **RAD-OPD Checkpoint 8，Ragged KV `τ=0.15`** | **FP32** | **6.67%（2/30）** | **6.67%（2/30，32K 输出前缀）** | — |

Checkpoint 8 的平均实际解码轮数为 **1.579**，74.3% 的 decode token 在首轮退出，平均生成 **20,046** 个新 token，平均 **32,252 token-loop**。30 条回答中，11 条达到 32K 上限，15 条由重复检测停止，4 条 EOS。 [Checkpoint 8 评测汇总](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_step8_tau015_pass1/responses.summary.json)

历史列来自 BF16、每题四条的 Phase 0。固定轮次首次启动时 FlashInfer 使用 CUDA 12.2，编译器拒绝当前 GCC 13.4。重试指定 CUDA 12.8 后进入固定 4 轮生成。北京时间 **2026-12-02 18:26** 主动停止该组并取消余下的两组，保留 Checkpoint 8 评测结果和 baseline 日志。 [首次启动错误](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_baselines_tau015_pass1/fixed_cuda122_failed/responses.gpu0.engine.log) · [固定轮次配置](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_baselines_tau015_pass1/fixed_config.json) · [原始 Ragged 配置](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_baselines_tau015_pass1/ragged_config.json) · [停止记录](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_baselines_tau015_pass1/queue.log)

16K 配对列的三个原始权重组均从历史 BF16 输出取样本号 `0`，按题号、提示哈希和种子与 Checkpoint 8 的 30 条输出配对。Checkpoint 8 使用已复判的前 16,384 个新 token 分数。两组 `τ=0.15` 的 Ragged KV 逐题对照中，Checkpoint 8 新增 1 道正确。历史组为 BF16，本次为 FP32 并启用重复停止。这一题差异只作阶段性观察，目前未见稳定收益。 [历史逐条输出](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.jsonl) · [Checkpoint 8 逐条输出](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_step8_tau015_pass1/responses.jsonl)

## 效果诊断

### AIME 错误分解

按落盘的 `finish_reason` 和整数判分结果分组。`</think>` 统计原始输出中是否出现闭合标记，可判分整数取判分器已经记录的 `parsed_integer`。

| Checkpoint 8，`τ=0.15` 的停止方式 | 回答数 | 中位新 token | 含 `</think>` | 无可判分整数 | 有整数但判错 | 答对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EOS | 4 | 10,340.5 | 4 | 0 | 2 | 2 |
| 重复停止 | 15 | 10,940 | 0 | 15 | 0 | 0 |
| 32K 截断 | 11 | 32,768 | 0 | 11 | 0 | 0 |
| **合计** | **30** | **15,564.5** | **4** | **26** | **2** | **2** |

28 条错误回答中，**26 条（92.9%）没有产生可判分整数**。历史原始 Ragged KV 在同一批配对题上也有 26 条无可判分整数，均达到当时的 16K 上限。两组都只有 4 条输出闭合了思考段。历史组和本次运行使用各自的生成上限、精度和停止规则。 [Checkpoint 8 逐条输出](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_step8_tau015_pass1/responses.jsonl) · [历史逐条输出](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.jsonl)

### 训练轨迹与评测轨迹

表中的深度指标按实际 decode token 加权，排除 prefill 预测的首个 token。长度按整条回答的新 token 数统计。

| 轨迹 | 题数 / 回答数 | 平均实际解码轮数 | 首轮退出 | 中位新 token | 长度至少 16K |
| --- | ---: | ---: | ---: | ---: | ---: |
| DAPO 训练全部 | 32 / 128 | 2.278 | 25.4% | 6,666.5 | 26/128 |
| DAPO 训练 `τ≤0.25` | 9 / 36 | 1.790 | 63.5% | 12,142 | 10/36 |
| AIME 2024，Checkpoint 8 `τ=0.15` | 30 / 30 | 1.579 | 74.3% | 15,564.5 | 14/30 |
| MATH-500 前 30 题，Checkpoint 8 `τ=0.15` | 30 / 30 | 1.462 | 79.0% | 2,729.5 | 7/30 |

训练实际抽到的最低 `τ` 为 **0.18454**。32 道训练题中，只有 1 道抽到 `τ<0.20`。按单题的四条 rollout 汇总首轮退出比例，只有 **1/32 题**达到或超过 AIME 的整体比例 74.3%。同一个 Checkpoint 8 在 `τ=0.15` 下，MATH 的首轮退出比例更高，其中位输出约为 AIME 的六分之一，两组闭合思考段的回答数分别为 **18/30** 和 **4/30**。分析浅轮训练覆盖时，需要同时看退出深度、输出长度和题集。 [训练逐条轨迹](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/rollouts_rank0.jsonl) · [AIME 逐条输出](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/aime2024_step8_tau015_pass1/responses.jsonl) · [MATH 逐条输出](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/math500_first30_step8/responses.jsonl)

### MATH 同题阈值对照

固定 Checkpoint 8、题号、提示哈希和逐题采样种子，按判分结果统计从浅轮阈值切到 `τ=0.40` 的变化。

| 阈值变化 | 两组均答对 | 错转对 | 对转错 | 两组均答错 |
| --- | ---: | ---: | ---: | ---: |
| `0.15 → 0.40` | 16 | 9 | 0 | 5 |
| `0.20 → 0.40` | 13 | 12 | 0 | 5 |

MATH 的 `τ=0.15 / 0.20 / 0.40` 分别有 **11 / 17 / 1** 条回答缺少可提取的 `\boxed{}` 答案。AIME 本轮只观测了 `τ=0.15`，阈值变化的逐题对照来自 MATH。 [MATH 逐条输出](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/math500_first30_step8/responses.jsonl)

## 2026-12-03 顺序取题正式版与历次快测

顺序取题正式版完成 8 步训练并导出 Step 8，评测于 18:04 完成。扩容题库保留 44 道旧题的相对顺序并追加 84 道新题。训练每步按文件顺序取连续 4 题，每题生成 4 条，8 步恰好覆盖前 32 题。与当天早先的随机抽题 Step 8 共用初始权重、FP32 学生和教师、固定训练 `τ=0.20`、4,096 新 token 的训练 rollout 上限和 `1e-6` 学习率。顺序版训练约 59 分半，评测约 30 分半。 [题库导出报告](../ep_loop_runs/rad_opd_screening_128/export_report.json) · [顺序版配置](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/resolved_config.json) · [随机版配置](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/resolved_config.json) · [顺序版运行日志](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/queue.log)

### MATH-500 前 30 题对照

下表各组使用原顺序前 30 题、每题首条回答、8,192 新 token 的评测上限，按题号、题面哈希和采样种子逐题核对。4K、16K、32K 指训练 rollout 上限。随机正式版从已保存的每题四条中取 `sample=0`。破折号表示该阈值无完整结果。 [顺序版评测汇总](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.summary.json) · [随机版逐条结果](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/evaluation/math500/responses.jsonl)

| 实验 | `τ=0.20` Pass@1 | `τ=0.40` Pass@1 |
| --- | ---: | ---: |
| **12-03 正式版，顺序取题，Step 8，4K** | **43.33%（13/30）** | **83.33%（25/30）** |
| 12-03 正式版，随机抽题，Step 8，4K | 56.67%（17/30） | — |
| 原始权重 Ragged KV，FP32，Thinking 开关开启 | 36.67%（11/30） | 83.33%（25/30） |
| 原始权重 Ragged KV，FP32，Thinking 开关关闭 | 36.67%（11/30） | 90.00%（27/30） |
| 12-02 固定训练 `τ=0.20`，Step 2，4K | 56.67%（17/30） | 80.00%（24/30） |
| 12-02 固定训练 `τ=0.20`，Step 2，16K | 50.00%（15/30） | 76.67%（23/30） |
| 12-02 固定训练 `τ=0.20`，Step 2，32K | 46.67%（14/30） | 76.67%（23/30） |
| 12-02 全 DAPO 池，Step 2，4K，BF16 教师 | 40.00%（12/30） | 83.33%（25/30） |
| 12-02 全 DAPO 池，Step 2，4K，FP32 教师 | 40.00%（12/30） | 80.00%（24/30） |
| 12-01 45 题池，Step 2，每步 4 题 × 2 条 | 53.33%（16/30） | 76.67%（23/30） |
| 12-01 短题池，Step 2，FP32 | 63.33%（19/30） | — |
| 12-01 短题池，Step 2，BF16 | 50.00%（15/30） | — |
| 12-01 短题池，Step 2，FP16 | 60.00%（18/30） | — |
| 12-01 短题池，Step 2，每步 8 题 × 4 条 | 56.67%（17/30） | 83.33%（25/30） |
| 12-01 短题池，Step 2，Thinking 开关关闭 | 70.00%（21/30） | 83.33%（25/30） |

同批题上，原始 Dense 4-Loop 为 **24/30**，Thinking 开关关闭时为 **25/30**。上文 12-02 的正式 Step 8 使用 32K 评测上限，在 `τ=0.15 / 0.20 / 0.40` 分别答对 **16 / 13 / 25** 题。12-03 随机版全量评测在 `τ=0.20` 留下 290 道完整四样本题，Pass@1 为 **53.71%（623/1,160）**，Pass@4 为 **72.41%（210/290）**。 [12-01 快测记录](rad_opd_first_attempt.md#math-500-快测2026-12-01) · [12-02 固定阈值快测汇总](../ep_loop_runs/rad_opd_quick_tau020_caps_20261202_205322_ueo1bF/comparison.json) · [全池 BF16 教师汇总](../ep_loop_runs/rad_opd_quick_caps_20261202_185250_qppTko/4k/evaluation/responses.summary.json) · [全池 FP32 教师汇总](../ep_loop_runs/rad_opd_quick_allfp32_caps_20261202_194732_RQrDKg/comparison.json) · [12-02 正式 32K 评测汇总](../ep_loop_runs/rad_opd_formal_32k_20261202_021642_6fqgpQ/evaluation/math500_first30_step8/responses.summary.json)

### 顺序版与随机版的配对差异

在 `τ=0.20`，顺序版比随机版**净少答对 4 题，下降 13.33 个百分点**。同题同种子配对中，12 题均对、12 题均错、1 题错转对、5 题对转错。平均实际解码轮数从 **2.075 降到 2.065**，平均生成长度从 **4,060 增到 5,345 token**，8K 截断从 **10 条增到 15 条**，平均 token-loop 从 **8,959 增到 11,571**。在 `τ=0.40`，顺序版与原始 Ragged KV 同为 **25/30**，平均 token-loop 分别为 **8,140** 和 **7,677**。 [顺序版逐条结果](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [随机版逐条结果](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/evaluation/math500/responses.jsonl) · [原始 Ragged KV 汇总](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json)

这批题上，浅阈值相对原始 Ragged KV 的净收益从 **6 题降到 2 题**。随机版的 32 次取题覆盖 **24 道不同题**，顺序版覆盖 **32 道**，两轮实际只共享 **15 道**。训练题组成、出现次数和进入更新的次序一并改变。评测请求也有区别，随机版每题提交四条，顺序版每题提交一条。要估计题序本身的影响，可以固定训练题和每题出现次数，只重排进入各步的顺序，并统一逐题单样本评测后做多次复跑。 [随机版训练轨迹](../ep_loop_runs/baselines/rad_opd_formal_after_tau020_caps_20261203/RAD-OPD/rollouts_rank0.jsonl) · [顺序版训练轨迹](../ep_loop_runs/baselines/rad_opd_sequential_after_data_20261203/RAD-OPD/rollouts_rank0.jsonl)
