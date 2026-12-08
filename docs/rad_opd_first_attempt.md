# RAD-OPD 第一次试跑结果

## 历史代码与结果

本页保存 16K 试跑的配置与结果。旧 PyTorch 训练循环和旧 shell 入口可在 Git 的 `e65a073` 查阅，原目录为 `ep_loop/training.py`、`ep_loop/fastpath/training.py` 和 `scripts/run_*ablation.sh`。历史 RAD-OPD 使用 RLT rollout、vLLM 教师前向和 PyTorch 重放。历史 LoopOPD 与固定轮次结果见下表。当前两种方法统一使用 [verl 训练入口](../scripts/train_stage_distillation.py) · [训练与自动评测](../README.md#训练与自动评测)。

筛题后第 16 步在 AIME 2024 的 `τ=0.45` 上回升到 **44.17% P@1**，接近原模型的 **45.83%**。在目标深度区间 `[1.5, 2.0]` 内，本次测试的 `τ=0.20` 仍是 **0/120 条答对**。[RAD-OPD 主方案](rad_opd_current_plan.md) · [筛选后评测汇总](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/evaluation/responses.summary.json)

## 训练与评测设置

两次训练都从原始 `Ouro-1.4B-Thinking`（`3aaa222`）初始化，跑 16 步。每步 4 道题、每题 4 条在线 rollout，种子 `42–45`，温度 `1.0`，top-p `1.0`，单条最多 `16,384` 个新 token。学生用 vLLM-RLT 做 Ragged KV rollout，冻结的初始教师用官方 vLLM 固定 4 轮对学生前缀打分。训练在学生实际退出轮做 No-Detach 重放，用全词表 Reverse KL 更新学生，学习率 `1e-6`。第 1–7 步依次使用 `0.80 / 0.60 / 0.40 / 0.30 / 0.25 / 0.20 / 0.15`，此后按题采样阈值。 [未筛选配置](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/resolved_config.json) · [筛选后配置](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/training/resolved_config.json) · [计时](runtime_timing.md)

未筛选训练从原始 DAPO-Math-17k Parquet 的 1,791,700 行抽样，实际见到 64 道不同的题。冻结教师用相同模型固定 4 轮独立回答这 64 道题，每题 4 次，共答对 `154/256` 条，56 条达到 16K 上限。按每题答对 `0 / 1 / 2 / 3 / 4` 次分组，题数分别是 `11 / 8 / 10 / 14 / 21`。保留答对至少 2 次的 **45 道题**，筛选后训练实际见到其中 **37 道**。64 道候选的提示长度为 `106–693` token，与 AIME 2024 的规范化完整题面精确重合数为 `0`。 [原始 Parquet](../data/DAPO-Math-17k/data/dapo-math-17k.parquet) · [64 题候选](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/candidates.jsonl) · [教师独立解题原文](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/teacher_responses.jsonl) · [筛题汇总](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/summary.json) · [入选题](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/teacher_correct.jsonl)

历史筛选只计教师正确次数。复核原始回答后，加上 EOS 条件会把合格回答从 `154/256` 降到 `152/256`，达到 2/4 的题数由 45 道降到 44 道。历史筛选时未独立生成学生回答。 [筛选代码](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/screen_dapo.py) · [教师回答](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/teacher_responses.jsonl)

四组权重均用 vLLM-RLT 的 Ragged KV 在 AIME 2024 上评测 `τ=0.20` 和 `0.45`。每个阈值 30 题 × 4 条，温度 `1.0`、top-p `0.7`、单条上限 16,384 新 token。按题号、样本号、提示哈希和采样种子核对，四组各有 240 条配对回答。未筛选的 Step 8 沿用当时已保存的评测输出。 [评测题目](../ep_loop_runs/aime2024_phase0_20261125_FI3s1w/aime/aime2024.jsonl) · [原模型汇总](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.summary.json) · [未筛选 Step 8汇总](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/evaluation_step8/responses.summary.json) · [未筛选 Step 16汇总](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/evaluation/responses.summary.json) · [筛选后 Step 16汇总](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/evaluation/responses.summary.json)

## AIME 2024 准确率与实际轮数

预算切片各格为 `P@1 / P@4`（%）。2K、4K、8K 从同一条已生成回答截取对应前缀再判分，16K 使用完整回答。P@1 的分母是 120 条，P@4 的分母是 30 道题。实际解码轮数按 token 加权，排除 prefill 预测的首个 token，计算量 `token-loop` 包含 prefill 和实际 decode。

| `τ` | 权重 | 2K | 4K | 8K | 16K | 平均实际解码轮数 | 首轮退出比例 | 平均 token-loop |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | 原模型 | 0.83 / 3.33 | 0.83 / 3.33 | 0.83 / 3.33 | 1.67 / 6.67 | 1.763 | 67.21% | 28,595 |
| `0.20` | 未筛选 Step 8 | 0.00 / 0.00 | 0.83 / 3.33 | 1.67 / 6.67 | 2.50 / 6.67 | 1.777 | 66.44% | 28,748 |
| `0.20` | 未筛选 Step 16 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.858 | 62.57% | 30,328 |
| `0.20` | 筛选后 Step 16 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.895 | 60.58% | 30,693 |
| `0.45` | 原模型 | 5.83 / 6.67 | 17.50 / 33.33 | 36.67 / 56.67 | 45.83 / 63.33 | 2.609 | 0.00% | 30,814 |
| `0.45` | 未筛选 Step 8 | 5.00 / 6.67 | 10.00 / 16.67 | 30.00 / 56.67 | 40.83 / 60.00 | 2.624 | 0.00% | 30,519 |
| `0.45` | 未筛选 Step 16 | 3.33 / 6.67 | 15.00 / 20.00 | 26.67 / 50.00 | 35.83 / 66.67 | 2.602 | 0.00% | 31,634 |
| `0.45` | 筛选后 Step 16 | 5.00 / 6.67 | 14.17 / 20.00 | 31.67 / 53.33 | 44.17 / 66.67 | 2.612 | 0.00% | 30,421 |

- `τ=0.20` 时，未筛选 Step 8 答对 `3/120` 条，覆盖 `2/30` 题，两个 Step 16 都是 `0/120`。原模型答对 `2/120` 条，覆盖 `2/30` 题。
- `τ=0.45` 时，筛选后 Step 16 与未筛选 Step 16 覆盖完全相同的 20 道题。按样本配对，筛选后新增 22 条正确回答、失去 12 条，净增 10 条。原模型答对 `55/120` 条，筛选后为 `53/120`。筛选后相对原模型新增 2 道可解题、失去 1 道，P@4 净多 1 道。

### 原生固定轮次与 LoopOPD 对照

两版 LoopOPD 都从原始 `Ouro-1.4B-Thinking`（`3aaa222`）初始化，读取原始 DAPO-Math-17k Parquet，训练 16 步，每步 4 题 × 4 条 rollout，学习率 `1e-6`。学生用官方 vLLM 固定两轮生成，冻结的初始四轮教师在同一学生前缀上打分，用全词表 Reverse KL 更新学生。旧版用 vLLM 教师和 PyTorch 训练，verl 版用原生 HF 教师和 verl FSDP 训练。两版 Step 16 的落盘评测均为固定两轮。 [旧版配置](../ep_loop_runs/baselines/20261129_2011_loopopd/LoopOPD_resume/resolved_config.json) · [verl 配置](../ep_loop_runs/baselines/20261130_verl_loopopd/LoopOPD/resolved_config.json) · [训练计时](runtime_timing.md#verl-loopopd-实际训练耗时)

四组均用官方 vLLM、Thinking 模板和同一套 AIME 2024 题目，温度 `1.0`、top-p `0.7`，单条上限 16,384 新 token。按题号、样本号、提示哈希和采样种子核对，每组 120 条回答均可配对。平均 token-loop 包含 prefill 和 decode。 [原生固定轮次汇总](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.summary.json) · [旧 LoopOPD 汇总](../ep_loop_runs/baselines/20261129_2011_loopopd/LoopOPD_resume/evaluation_aime2024_step16_fixed2/responses.summary.json) · [verl LoopOPD 汇总](../ep_loop_runs/baselines/20261130_verl_loopopd/LoopOPD/evaluation/aime2024/responses.summary.json)

| 实验组 | 权重 | P@1 | P@4 | 16K 截断 | 平均新 token | 平均 token-loop |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Static 2-Loop | 原模型 | 25.00%（30/120） | 50.00%（15/30） | 67/120 | 13,472 | 27,244 |
| Dense 4-Loop | 原模型 | 49.17%（59/120） | 73.33%（22/30） | 40/120 | 10,797 | 43,788 |
| Static 2-Loop | 旧 LoopOPD Step 16 | 24.17%（29/120） | 43.33%（13/30） | 65/120 | 12,925 | 26,150 |
| Static 2-Loop | verl LoopOPD Step 16 | 25.00%（30/120） | 46.67%（14/30） | 74/120 | 13,374 | 27,048 |

按样本配对，旧 LoopOPD 相对原生两轮有 12 条由错转对、13 条由对转错。verl LoopOPD 有 11 条由错转对、11 条由对转错。原模型评测每批最多提交 8 条，显存比例 `0.90`、`max_model_len=17,408`。两版 LoopOPD 评测各一次提交 120 条，显存比例 `0.75`、`max_model_len=65,536`。两种入口的批调度效应尚未单独对照。 [原模型回答](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.jsonl) · [旧 LoopOPD 回答](../ep_loop_runs/baselines/20261129_2011_loopopd/LoopOPD_resume/evaluation_aime2024_step16_fixed2/responses.jsonl) · [verl LoopOPD 回答](../ep_loop_runs/baselines/20261130_verl_loopopd/LoopOPD/evaluation/aime2024/responses.jsonl)

## 截断、停止与重复片段

用原评测的整数 verifier 逐条复核了 960 条回答，正确性和解析出的整数均与落盘值一致。日志标记为 EOS 的 308 条回答末尾 token 都是 `2`（`<|im_end|>`），其余 652 条均达到 16,384 新 token。`无可判分整数` 包括没有完整 `\boxed{...}` 及最后一个完整框内为非整数的回答。 `</think>` 按原文是否含结束思考标签计数。 [整数判分实现](../ep_loop/inference.py) · [原模型逐条输出](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.jsonl) · [未筛选 Step 8逐条输出](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/evaluation_step8/responses.jsonl) · [未筛选 Step 16逐条输出](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/evaluation/responses.jsonl) · [筛选后 Step 16逐条输出](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/evaluation/responses.jsonl)

**连续重复**在原始输出 token 上计算。扫描长度 `1–64` token 的周期，连续完整重复至少 8 次且覆盖至少 128 token 的回答计为一条。**尾部 4-gram 重复率**在最后 1,024 个 token 上计算，为 `1 − 不同 4-token 滑窗数 / 滑窗总数`，表中取各组中位数。两项都包含标点和公式 token。

| `τ` | 权重 | 平均新 token | 16K 截断数（率） | EOS 数 | 有 `</think>` | 无可判分整数 | 整数答错 | 连续重复 | 尾部 4-gram 重复率中位数 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | 原模型 | 15,878 | 114/120（95.00%） | 6 | 7 | 113 | 5 | 103 | 97.94% |
| `0.20` | 未筛选 Step 8 | 15,841 | 111/120（92.50%） | 9 | 9 | 110 | 7 | 86 | 96.77% |
| `0.20` | 未筛选 Step 16 | 15,997 | 112/120（93.33%） | 8 | 8 | 111 | 9 | 87 | 97.06% |
| `0.20` | 筛选后 Step 16 | 15,882 | 109/120（90.83%） | 11 | 11 | 109 | 11 | 71 | 96.23% |
| `0.45` | 原模型 | 11,579 | 53/120（44.17%） | 67 | 69 | 50 | 15 | 0 | 29.29% |
| `0.45` | 未筛选 Step 8 | 11,402 | 49/120（40.83%） | 71 | 74 | 46 | 25 | 0 | 30.56% |
| `0.45` | 未筛选 Step 16 | 11,925 | 55/120（45.83%） | 65 | 66 | 54 | 23 | 3 | 30.56% |
| `0.45` | 筛选后 Step 16 | 11,416 | 49/120（40.83%） | 71 | 72 | 48 | 19 | 2 | 30.61% |

`τ=0.20` 的四组中位长度均为 16,384。四组检出的连续重复全部出现在截断回答中。筛选后 Step 16 的 109 条截断中，108 条没有可判分整数，71 条符合连续重复规则。另有 38 条截断未达到重复规则。`τ=0.45` 的未筛选 Step 8 比原模型多给出 4 个可判分整数，但整数答错从 15 条升到 25 条，正确回答从 55 条减至 49 条。

### 固定轮次与 LoopOPD 的 16K 截断

AIME 2024 每组 120 条回答。16K 截断指生成满 16,384 个新 token 时仍未 EOS。连续重复沿用上面的判据。

| 实验组 | 权重 | 16K 截断 | 截断且检出连续重复 | 截断且未检出连续重复（占全部） | 未检出连续重复占截断 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Static 2-Loop | 原模型 | 67 | 6 | 61/120（50.83%） | 91.04% |
| Dense 4-Loop | 原模型 | 40 | 0 | 40/120（33.33%） | 100% |
| Static 2-Loop | 旧 LoopOPD Step 16 | 65 | 3 | 62/120（51.67%） | 95.38% |
| Static 2-Loop | verl LoopOPD Step 16 | 74 | 10 | 64/120（53.33%） | 86.49% |

未检出连续重复的截断中，四组依次有 3、2、3、3 条给出可判分整数，答对数依次为 2、0、0、0。

原模型使用落盘的 token ID。两版 LoopOPD 使用各自 checkpoint 的 tokenizer 对回答文本重新编码后检测重复。原模型的 107 条截断在原始 token ID 与重编码序列上的重复判定逐条一致。 [原模型回答](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.jsonl) · [旧 LoopOPD 回答](../ep_loop_runs/baselines/20261129_2011_loopopd/LoopOPD_resume/evaluation_aime2024_step16_fixed2/responses.jsonl) · [verl LoopOPD 回答](../ep_loop_runs/baselines/20261130_verl_loopopd/LoopOPD/evaluation/aime2024/responses.jsonl)

### 可定位的原始回答

`sample` 是日志中的零基样本号，题号取 AIME `id` 的末尾两位。行号从 1 开始。

- **AIME 第 12 题，`sample=2`，种子 `7096581241123920418`。** 筛选后 Step 16 在 `τ=0.20` 的输出 `tokens[4520:16384]` 连续生成 `, U, U, U, U`，两 token 的 `, U` 周期重复 **5,932 次**，随后截断。`τ=0.45` 用 **4,103 token** 推出 `147 + 147 = 294`，输出 `\boxed{294}` 后正常 EOS。 [筛选后原文第 46、163 行](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/evaluation/responses.jsonl)
- **AIME 第 13 题，`sample=3`，种子 `1465387776971433441`。** 筛选后 Step 16 在 `τ=0.20` 跑满 16K，未达到连续重复规则，尾部停在 `Therefore,` 和 `k = sqrt(15` 的推导中间，未给出完整 `\boxed{...}`。`τ=0.45` 用 4,478 token 得出正确的 `\boxed{540}` 并 EOS。 [筛选后原文第 53、171 行](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/evaluation/responses.jsonl)
- **AIME 第 1 题，`sample=0`，种子 `2456673880369216989`，四组都取 `τ=0.20`。** 原模型反复生成 `I must assume that there is a typo in the problem` 和 `the answer is that there is no solution`，连续重复区间为 4,903 token。未筛选 Step 8 在 5,418 token 时输出正确的 `\boxed{204}` 并 EOS。未筛选 Step 16 以 `2160 - 2160 - 2160 -` 持续重复直到截断，筛选后 Step 16 在 `] = 9[1 - 1/s - 0.5` 的循环中截断。 [原模型第 484 行](../ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.jsonl) · [未筛选 Step 8 第 1 行](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/evaluation_step8/responses.jsonl) · [未筛选 Step 16 第 4 行](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/evaluation/responses.jsonl) · [筛选后第 3 行](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/evaluation/responses.jsonl)
- **DAPO 源行 `55649`，`sample=0`，种子 `42`。** 冻结教师独立生成 3,181 token，给出正确的 `\boxed{102564}`。筛选后训练 Step 6 的学生在 `τ=0.20` 生成 6,303 token，尾部出现 `the corresponding重大新 number 101578 is the smallest可能 original number`，最后在 `However, reconstructing further确正 the convert this<|im_end|>` 自行结束，未产生可判分整数。 [教师原文第 9 行](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/teacher_responses.jsonl) · [学生训练原文第 81 行](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/training/rollouts_rank0.jsonl)

## 训练 loss 与 rollout 复核

KL 为回答内按 token 平均、再按每步 16 条平均的 Reverse KL，单位 nats。梯度范数取日志 `gradient_norm`，平均解码轮数和 16K 截断量取真实学生 rollout。`答对 / 截断` 为两项计数，各以 16 条为分母。答题正确性从原 DAPO 提示和整数标签做离线复判。 [未筛选指标](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/metrics.jsonl) · [未筛选训练原文](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/rollouts_rank0.jsonl) · [筛选后指标](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/training/metrics.jsonl) · [筛选后训练原文](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/training/rollouts_rank0.jsonl) · [损失实现](../ep_loop/objective.py)

| Step | 阈值 | 未筛选 KL | 未筛选梯度范数 | 未筛选平均解码 | 未筛选答对 / 截断 | 筛选后 KL | 筛选后梯度范数 | 筛选后平均解码 | 筛选后答对 / 截断 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.80` | 0.000407 | 0.0524 | 4.000 | 7 / 4 | 0.000391 | 0.2666 | 4.000 | 14 / 1 |
| 2 | `0.60` | 0.002666 | 0.1415 | 3.306 | 12 / 1 | 0.002805 | 0.1764 | 3.357 | 15 / 1 |
| 3 | `0.40` | 0.011147 | 0.3317 | 2.679 | 10 / 6 | 0.011056 | 0.3315 | 2.610 | 10 / 2 |
| 4 | `0.30` | 0.014900 | 0.3893 | 2.409 | 11 / 4 | 0.015011 | 0.3603 | 2.469 | 13 / 1 |
| 5 | `0.25` | 0.193997 | 5.4411 | 2.851 | 0 / 0 | 0.173533 | 4.8293 | 2.742 | 0 / 0 |
| 6 | `0.20` | 0.196824 | 6.2494 | 2.350 | 0 / 1 | 0.218628 | 6.8480 | 2.645 | 0 / 0 |
| 7 | `0.15` | 0.241508 | 6.8434 | 2.657 | 0 / 0 | 0.192711 | 5.6175 | 2.371 | 1 / 1 |
| 8 | 按题采样 | 0.008199 | 0.2610 | 3.193 | 5 / 8 | 0.064541 | 1.9178 | 2.525 | 6 / 0 |
| 9 | 按题采样 | 0.064045 | 1.9725 | 2.451 | 8 / 4 | 0.072670 | 1.8347 | 2.578 | 8 / 1 |
| 10 | 按题采样 | 0.106637 | 2.9554 | 2.540 | 6 / 4 | 0.056827 | 1.8367 | 2.914 | 11 / 0 |
| 11 | 按题采样 | 0.064008 | 1.7457 | 2.425 | 10 / 0 | 0.094729 | 2.9762 | 2.764 | 8 / 0 |
| 12 | 按题采样 | 0.055111 | 1.5820 | 3.146 | 11 / 2 | 0.057570 | 1.5243 | 2.522 | 6 / 0 |
| 13 | 按题采样 | 0.172350 | 5.2901 | 2.676 | 4 / 0 | 0.102133 | 2.9116 | 2.887 | 7 / 1 |
| 14 | 按题采样 | 0.055414 | 1.4433 | 2.518 | 9 / 0 | 0.155594 | 4.5727 | 2.589 | 3 / 0 |
| 15 | 按题采样 | 0.095996 | 2.6658 | 3.052 | 1 / 6 | 0.193128 | 5.6852 | 2.598 | 1 / 0 |
| 16 | 按题采样 | 0.049827 | 1.5075 | 3.388 | 7 / 1 | 0.122804 | 3.4235 | 2.615 | 6 / 0 |

两次跑次的 32 个更新中，loss 和梯度范数均为有限值。日志保存的目标与实际退出轮的混淆矩阵全部在对角线，教师版本为 `initial`。对比原模型和筛选后 Step 16 的 safetensors，`model.early_exit_gate.weight` 和 `bias` 共 2,049 个值逐元素相同，`model.norm.weight` 的 2,048 个值中有 2,047 个发生变化，最大绝对差为 `1.42e-5`。退出门的输入隐藏态由更新后的主干计算，因此仍需要实测退出分布。 [筛选后 checkpoint 清单](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/training/checkpoints/update_000016/model.safetensors.index.json) · [训练执行记录](../ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/training/events_rank0.jsonl)

| 训练数据 | 切片 | 学生答对 | 16K 截断 | 平均实际解码轮数 | 首轮退出比例 | EOS 但无可判分整数 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 未筛选 | 全部 | 101/256 | 41/256 | 2.897 | 6.60% | — |
| 未筛选 | `τ≤0.20` | 1/64 | 1/64 | 2.529 | 26.99% | 62/64 |
| 筛选后 | 全部 | 109/256 | 8/256 | 2.761 | 9.06% | — |
| 筛选后 | `τ≤0.20` | 4/60 | 1/60 | 2.517 | 28.55% | 54/60 |

未筛选 Step 8 的 KL 是 `0.008199`，当步平均实际解码为 **3.193 轮**，首轮退出比例是 **0%**。固定 `τ=0.20` 的 Step 6 中，未筛选和筛选后分别为 **2.350 / 2.645 轮**，两组都是 `0/16` 条正确。若按学生答对保留 rollout，未筛选轨迹只会留下 `852/133,138` 个首轮退出位置（0.64%），筛选后也只会留下 `7,748/163,808` 个（4.73%）。

## 异常与可能原因

1. **低阈值长生成异常在训练前已经存在。** 原模型 `τ=0.20` 的 114 条截断中有 103 条出现连续重复。同一 Thinking 权重的 Dense 4-Loop 是 `49.17% / 73.33%`，Static 2-Loop 是 `25.00% / 50.00%`。非 Thinking 的 BBH 补测中，原生 Ouro KV 和 Ragged KV 的 `τ=0.20` 复判分别为 `65.93% / 85.19%` 和 `40.93% / 68.15%`。AIME 的同阈值原生 Ouro KV 对照仍待测。固定同一前缀和退出轨迹比较 vLLM-RLT 与 PyTorch 重放的 logits，可以单独核查训练和部署的数值差异。 [AIME 固定轮次与 BBH 原生 Ouro KV 对照](ragged_kv_reproduction.md)
2. **训练阈值相近，实际浅轮覆盖差异很大。** DAPO 的 `τ≤0.20` 训练轨迹平均约 **2.52 轮**，首轮退出约 **27–29%**。筛选后模型在 AIME 的 `τ=0.20` 实测为 **1.895 轮**，首轮退出 **60.58%**，而且 DAPO 低阈值大多自行 EOS，AIME 大多跑满 16K。短训练在这一批题上见到的退出轨迹和失败模式与目标评测有明显差别。逐步 KL 同时随题目、阈值和轨迹变化，可配合深度和答题数据解读。
3. **筛题衡量教师从题面解题，蒸馏目标在学生的历史前缀上计算。** 未筛选训练的 64 条 `τ≤0.20` 轨迹中，36 条来自后来通过教师筛选的题，这 36 条里学生只答对 1 条。训练时若学生已经开始长重复，教师在后续位置看到的仍是这段重复的前缀。用满 4 轮教师从一段已固定的低阈值失败前缀续写并判分，可以测教师在这些位置的纠正能力。 [教师打分入口](../ep_loop/fastpath/teacher.py)
4. **筛选的收益集中在 `τ=0.45`，且按本次两个跑次观察。** 筛选把训练题池和重复采样机会一起改了。未筛选训练实际见到 64 个不同提示，筛选后见到 37 个。用等量随机题池和多种子复验可分辨筛题带来的净贡献。LoopOPD 数学评测同样启用 Thinking，单条上限 `31,744`、每题 16 次，学生为固定浅轮。比较其论文分数时应把这些设置与本次 16K Ragged KV 口径对齐。 [LoopOPD 附录 D](https://arxiv.org/html/2610.10623v2#A4)

未筛选训练的历史运行还记录了教师唤醒 CUDA OOM，以及第 3、7 步教师引擎初始化失败。后续恢复完成了 16 步，上方的评测和训练表均来自已完成的记录。 [教师唤醒错误](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/failed_teacher_wake/failure.json) · [第 3 步初始化错误](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/failed_teacher_start_step3/failure.json) · [第 7 步初始化错误](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/failed_teacher_start_step7/failure.json) · [未筛选训练汇总](../ep_loop_runs/rad_opd_rlt_vllm_16k_retry_SNsDmG/summary.json)

## MATH-500 快测（2026-12-01）

各组使用 MATH-500 原顺序前 30 题、每题 1 条，配对题目哈希与采样种子。采样温度为 1.0，top-p 为 0.7，上限为 8,192 新 token，使用 Math-Verify 判分。输出末尾的 1–64-token 片段连续重复 8 次时停止。Dense 4-Loop 用官方 vLLM 0.26，动态组用 vLLM-RLT 按表中精度加载权重和 KV。平均解码轮数排除 prefill 预测的首个 token。 [Dense 4-Loop 汇总](../ep_loop_runs/rad_opd_math30_20261201/dense4_8k/responses.summary.json) · [原始 Ragged KV 汇总](../ep_loop_runs/rad_opd_math30_20261201/base_rlt_8k/responses.summary.json) · [RAD-OPD 汇总](../ep_loop_runs/rad_opd_math30_20261201/fp32_fullkl/RAD-OPD/evaluation/math500/responses.summary.json)

快测训练从教师筛出的 45 道 DAPO 题抽样，训练 2 步，每步 4 题 × 2 条，生成上限 4,096 tokens，学习率为 `1e-5`。训练按题采样 `τ`，以 80% 概率均匀采样 `[0.18, 0.32]`，其余概率在 `0.60 / 1.0` 之间均匀采样。学生生成和 No-Detach 重放均使用 FP32，初始四轮教师使用 BF16 混合精度，优化全词表 Reverse KL。导出的退出门权重和偏置共 2,049 个值均与原权重逐元素一致。两步共 16 条 rollout，其中 12 条达到长度上限，4 条 EOS 并答对。 [当时的快测配置](../ep_loop_runs/rad_opd_math30_20261201/fp32_fullkl/RAD-OPD/resolved_config.json) · [训练指标](../ep_loop_runs/rad_opd_math30_20261201/fp32_fullkl/RAD-OPD/metrics.jsonl) · [rollout 引擎日志](../ep_loop_runs/rad_opd_math30_20261201/fp32_fullkl/RAD-OPD/rlt_rollout.log)

| 实验组 | 权重 | 学生精度 | `τ` | Pass@1 | 平均实际解码轮数 | 平均新 token | 平均 token-loop | 重复退出 | 8K 截断 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense 4-Loop | 原模型 | BF16 | — | 80.0%（24/30） | 4.000 | 2,773 | 11,625 | 0 | 4 |
| Ragged KV | 原模型 | FP32 | 0.20 | 36.7%（11/30） | 2.343 | 5,148 | 12,599 | 8 | 8 |
| Ragged KV | RAD-OPD Step 2 | FP32 | 0.20 | 53.3%（16/30） | 2.083 | 4,598 | 10,112 | 2 | 10 |
| Ragged KV | RAD-OPD 短题池 Step 2 | FP32 | 0.20 | 63.3%（19/30） | 2.085 | 3,597 | 8,035 | 1 | 7 |
| Ragged KV | RAD-OPD 短题池 Step 2 | BF16 | 0.20 | 50.0%（15/30） | 2.126 | 4,821 | 10,786 | 5 | 11 |
| Ragged KV | RAD-OPD 短题池 Step 2 | FP16 | 0.20 | 60.0%（18/30） | 2.240 | 4,129 | 9,783 | 1 | 10 |
| Ragged KV | 原模型 | FP32 | 0.40 | 83.3%（25/30） | 2.523 | 2,830 | 7,677 | 0 | 4 |
| Ragged KV | RAD-OPD Step 2 | FP32 | 0.40 | 76.7%（23/30） | 2.586 | 3,555 | 9,728 | 0 | 8 |

在 `τ=0.20`，相对原始 Ragged KV 有 6 题由错转对、1 题由对转错，净增 5 题，平均 token-loop 减少 19.7%。在 `τ=0.40`，训练后比 Dense 4-Loop 少答对 1 题，平均 token-loop 减少 16.3%。同阈值的原始 Ragged KV 比训练后多答对 2 题，平均 token-loop 也更低。这是同一批 30 题的单次采样结果。 [逐题配对统计](../ep_loop_runs/rad_opd_math30_20261201/comparison.json)

45 题模型在 `τ=0.20` 达到 8K 上限的 10 条回答均没有可提取的最终答案。短题池从同一批 DAPO 题中保留 19 道题，要求四轮教师在 4,096 tokens 内至少两次答对并正常 EOS。对照运行仅调整题池，16 条训练 rollout 的长度截断从 12 条降到 8 条，生成量从 60,683 降到 47,098 tokens。规范化完整题面检查在训练题池和这 30 道测试题之间检出 0 条重合。 [短预算筛题记录](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k/screening.json) · [短题池训练指标](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k/training/metrics.jsonl)

FP32 短题池 checkpoint 在 `τ=0.20` 相对原始 Ragged KV 新答对 8 题，原来答对的 11 题全部保留。相对 45 题模型净增 3 题，平均实际解码轮数从 2.083 变为 2.085，平均 token-loop 减少 20.5%。相对 Dense 4-Loop 还差 5 题，平均 token-loop 减少 30.9%。快测结果均来自单次两步训练，短题池 checkpoint 只测了 `τ=0.20`。 [FP32 短题池评测汇总](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k/evaluation/responses.summary.json) · [逐题配对统计](../ep_loop_runs/rad_opd_math30_20261201/comparison.json)

短题池精度消融同时将学生 rollout、重放和评测从 FP32 切到 BF16，教师沿用 BF16 混合精度，AdamW 主权重保留 FP32。两组逐条配对了 16 条训练请求的题目、阈值和种子，以及 30 条评测请求的题目和种子。BF16 相对 FP32 有 2 题由错转对、6 题由对转错，净少答对 4 题，平均 token-loop 增加 34.2%。单卡训练墙钟时间由 7 分 28 秒降至 4 分 44 秒，评测由 12 分 29 秒降至 11 分 26 秒。 [BF16 配置](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k_bf16/config.json) · [BF16 评测汇总](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k_bf16/evaluation/responses.summary.json) · [精度消融配对统计](../ep_loop_runs/rad_opd_math30_20261201/comparison.json)

FP16 沿用同一短题池和配对设置，学生 rollout 的权重和 KV、学生重放混合精度以及评测的权重和 KV 均切到 FP16。学生重放启用动态损失缩放，两步均以初始缩放值完成更新。FP16 相对 FP32 有 3 题由错转对、4 题由对转错，平均 token-loop 增加 21.8%。相对 BF16 净增 3 题。单卡训练用时 5 分 09 秒，评测用时 11 分 16 秒。 [FP16 配置](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k_fp16/config.json) · [FP16 评测汇总](../ep_loop_runs/rad_opd_math30_20261201/teacher_short_4k_fp16/evaluation/responses.summary.json) · [精度消融配对统计](../ep_loop_runs/rad_opd_math30_20261201/comparison.json)

### 原生 Thinking 开关和 rollout 批量快测

两组追加快测沿用同一个 19 道 DAPO 题池、原始 Ouro-1.4B-Thinking 权重、FP32 学生和两步训练。训练单条最多生成 4,096 个新 token，沿用按题采样的阈值分布。评测使用 MATH-500 原顺序前 30 题、每题一次、8,192-token 上限，所有生成开启重复退出。动态组评测 `τ=0.20 / 0.40`，逐题对齐题面哈希、样本和种子。 [原生开关关闭配置](../ep_loop_runs/rad_opd_math30_20261201/no_think/config.json) · [8 题 × 4 条配置](../ep_loop_runs/rad_opd_math30_20261201/batch_8x4/config.json) · [逐题配对统计](../ep_loop_runs/rad_opd_math30_20261201/quick_followups_comparison.json)

关闭原生 `enable_thinking` 开关会省去预填的 `<think>\n`。关闭组的 Dense 4-Loop、原始 Ragged KV 和训练后 Ragged KV 均在所测的每条回答中自行生成了 `<think>` 开头。关闭组与原短题池 4 题 × 2 条的 16 条训练请求按题目、采样种子和阈值逐条配对。 [Dense 4-Loop 汇总](../ep_loop_runs/rad_opd_math30_20261201/no_think/dense4/responses.summary.json) · [原始 Ragged KV 汇总](../ep_loop_runs/rad_opd_math30_20261201/no_think/base_rlt/responses.summary.json) · [关闭组 Step 2 汇总](../ep_loop_runs/rad_opd_math30_20261201/no_think/evaluation/responses.summary.json)

| 原生开关 | 实验组 | 权重 | `τ` | Pass@1 | 平均实际解码轮数 | 平均新 token | 平均 token-loop | 重复退出 | 8K 截断 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 开 | Ragged KV | RAD-OPD 短题池 4 题 × 2 条 Step 2 | 0.20 | 63.3%（19/30） | 2.085 | 3,597 | 8,035 | 1 | 7 |
| 开 | Ragged KV | RAD-OPD 短题池 8 题 × 4 条 Step 2 | 0.20 | 56.7%（17/30） | 2.201 | 3,854 | 9,015 | 3 | 7 |
| 开 | Ragged KV | RAD-OPD 短题池 8 题 × 4 条 Step 2 | 0.40 | 83.3%（25/30） | 2.643 | 3,084 | 8,685 | 0 | 4 |
| 关 | Dense 4-Loop | 原模型 | — | 83.3%（25/30） | 4.000 | 2,619 | 11,001 | 0 | 3 |
| 关 | Ragged KV | 原模型 | 0.20 | 36.7%（11/30） | 2.324 | 4,850 | 11,797 | 8 | 9 |
| 关 | Ragged KV | RAD-OPD 短题池 4 题 × 2 条 Step 2 | 0.20 | 70.0%（21/30） | 2.133 | 4,148 | 9,374 | 0 | 9 |
| 关 | Ragged KV | 原模型 | 0.40 | 90.0%（27/30） | 2.544 | 2,975 | 8,096 | 0 | 3 |
| 关 | Ragged KV | RAD-OPD 短题池 4 题 × 2 条 Step 2 | 0.40 | 83.3%（25/30） | 2.610 | 2,992 | 8,335 | 0 | 5 |

关闭组在 `τ=0.20` 相对同设置的原权重新增答对 10 题，原来答对的 11 题全部保留。相对开启 Thinking 开关的 4 题 × 2 条模型，关闭组净增 2 题，平均 token-loop 增加 16.7%。在 `τ=0.40`，关闭组和 Dense 4-Loop 同为 25/30，相对同设置的原权重少答对 2 题。 [逐题配对统计](../ep_loop_runs/rad_opd_math30_20261201/quick_followups_comparison.json)

8 题 × 4 条组每步抽取 8 道不同题，两步覆盖 12 道不同题，共生成并蒸馏 64 条 rollout。其中 29 条达到训练长度上限，4 条因重复结束。两步训练耗时 22 分 26 秒，原 4 题 × 2 条组为 7 分 28 秒。在 `τ=0.20`，8 题 × 4 条组相对原始 Ragged KV 净增 6 题，相对 4 题 × 2 条组净少答对 2 题，平均解码多 0.116 轮。在 `τ=0.40`，8 题 × 4 条组和开启开关的原始 Ragged KV 同为 25/30。 [训练指标](../ep_loop_runs/rad_opd_math30_20261201/batch_8x4/training/metrics.jsonl) · [8 题 × 4 条评测汇总](../ep_loop_runs/rad_opd_math30_20261201/batch_8x4/evaluation/responses.summary.json) · [逐题配对统计](../ep_loop_runs/rad_opd_math30_20261201/quick_followups_comparison.json)
