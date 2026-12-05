# 面向浅轮 Ragged KV 的在策略自蒸馏

## 1. 研究问题

循环语言模型可以逐 token 提前退出，从而减少推理所需的循环。Ragged KV 只计算 token 实际经过的轮次，后续深轮用该 token 最后执行轮的 KV。原生退出门根据当前 token 的状态决定是否继续计算。一个状态可能已足以读出当前词，却仍缺少后文检索中间结论所需的信息。阈值降低时，更多 token 在第一轮退出，这类缓存误差会在后续推理中被反复读取。[Ragged KV](https://arxiv.org/abs/2610.09013v1) · [跨轮 Value 干预](https://arxiv.org/abs/2609.34538)

在非 Thinking Ouro 的 BBH 复现中，相同阈值下，保留逐轮缓存的原生 Ouro KV 有更高的准确率。在 Thinking 模型的长推理任务上，激进早退还伴随复读、输出变长和未能给出最终答案。即使平均每个 token 的循环数下降，生成更多 token 也可能拉高整条回答的计算开销。本文关注的问题是，**能否让单个模型在更浅的实际解码深度下保持准确率，并减少得到一条答案所需的总计算量**。原 MVP 将平均 **1.5–2.0 轮**定为目标区间。[BBH 与 AIME 复现](ragged_kv_reproduction.md) · [长链错误分析](rad_opd_first_attempt.md#截断停止与重复片段) · [原始 MVP](rad_opd_mvp.md)

## 2. 方法概述

RAD-OPD 用冻结的同源教师对学生的真实早退轨迹做在策略蒸馏。学生用 Ragged KV 生成回答，教师在同一串前缀上执行四轮，学生沿实际退出轨迹重放，在实际读出轮匹配教师目标。重放保留复用 KV 上的梯度，使后文的预测误差也能更新前文浅轮产生的缓存。[RAD-OPD 方法](rad_opd_mvp.md) · [可微重放](../ep_loop/ragged.py)

这条训练路线有两个针对短预算推理的设计。其一，从教师轨迹中选取能在训练预算内稳定完成的题，使在线 rollout 的预算与题目所需的推理长度更匹配。其二，从同一教师前向提取第一轮和第四轮 logits，沿深轮相对浅轮的变化作外推，得到蒸馏目标。部署沿用原生退出门和 Ragged KV，同一个 checkpoint 可通过扫描退出阈值形成精度与计算量曲线。[题池筛选实现](../scripts/prepare_rad_opd_ablations.py) · [ELPSD](https://arxiv.org/abs/2611.32452) · [训练实现](../ep_loop/fastpath/verl_training.py)

## 3. 机制与预期

- **把训练损失放在早退后实际到达的前缀上。** 学生在有浅轮缓存的上下文里生成，冻结教师在相同前缀上给出满深目标，训练因此覆盖低阈值部署时的前缀。深轮产生的损失可以沿注意力回到以前退出的 token 的 K/V 投影，让学生同时学习当前词的读出和可供后文使用的表示。跨轮缓存共享研究给出了相近的梯度机制，其在本系统中的独立贡献可用梯度截断验证。[共享缓存中的梯度路径](https://arxiv.org/abs/2610.02383) · [跨轮 KV replay](https://arxiv.org/abs/2611.19446)
- **让选题与训练预算匹配。** 四轮教师能多次在 4K 内正确完成的题，已有落在预算内的完整解法。选取这样的题，目标是降低学生短 rollout 缺少可判分终点的概率。筛题依据来自教师独立解题，蒸馏监督来自学生轨迹上的逐 token 教师分布。[短预算题池对照](rad_opd_first_attempt.md#math-500-快测2026-12-01)
- **加强深轮相对浅轮的修正。** 在同一前缀上沿 $z_T^{(4)}-z_T^{(1)}$ 外推，可以加大从浅轮到深轮的对数几率变化，为学生提供比直接匹配第四轮更强的修正信号。ELPSD 已在同款 Ouro-1.4B-Thinking 上验证满深自蒸馏。本地结果检验的是这个目标能否迁移到使用 Ragged KV 上下文的低阈值学生。[ELPSD](https://arxiv.org/abs/2611.32452) · [本地配对评测](rad_opd_third_attempt.md#配对结果与解释)

## 4. 训练与评测协议

1. **数据与初始化。** 当前发布的 256 道 DAPO 正确性筛选题中，109 道满足短题条件，即四轮教师的四条回答里至少两条在 4,096 个新 token 内答对并正常 EOS。下文 A+B Step 8 和 Step 16 的实测均使用扩容前的 56 道短题池，沿用文件顺序。学生与教师从同一份原始 `Ouro-1.4B-Thinking` 权重初始化，冻结教师和学生原生退出门。正式训练使用 FP32、AdamW 和 `1e-6` 学习率，每步连续取 4 题，每题生成 4 条，种子为 `42–45`。[当前题库导出报告](../data/rad_opd/export_report.json) · [实测使用的短题池](../ep_loop_runs/baselines/rad_opd_ablations_20261203/short_train.jsonl) · [正式配置](../configs/rad_opd_short_steering_formal.json)
2. **学生采样。** 用 vLLM-RLT 的 Ragged KV `LAST_EXITED`。Prompt 使用完整四轮 prefill，首个生成 token 从第四轮采样。Step 1–8 固定训练阈值 `τ=0.20`，Step 9–16 固定 `τ=0.40`。两段均用温度 `1.0`、top-p `0.7`，每条最多生成 4,096 个新 token。记录完整生成前缀及各位置的真实退出轮，保留 EOS、长度截断和重复停止的轨迹。[rollout 实现](../ep_loop/fastpath/rlt_rollout.py) · [Step 8 生效配置](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/resolved_config.json) · [Step 16 生效配置](../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/RAD-OPD/resolved_config.json)
3. **教师目标。** 对学生轨迹做一次密集四轮前向，令 $z_{T,t}^{(1)}$、$z_{T,t}^{(4)}$ 分别为同一预测位置的第一轮与第四轮 logits。外推系数取 $w=0.25$。实现利用共享 LM head 的线性性质，先合成已经归一化的两轮状态，再统一投影。[教师目标实现](../ep_loop/fastpath/verl_training.py#L60)

   $$q_t^{\mathrm{steer}}=\operatorname{softmax}\!\left(z_{T,t}^{(4)}+w\big(z_{T,t}^{(4)}-z_{T,t}^{(1)}\big)\right).$$

4. **重放和损失。** 记 $\hat r_j$ 为历史位置 $j$ 实际执行的最后一轮。学生在第 $d$ 轮重放时读取该位置的第 $\min(d,\hat r_j)$ 轮 KV，并保留复用路径上的梯度。在各预测位置实际读出的轮次最小化全词表 $D_{\mathrm{KL}}\!\left(p_{S,t}^{(\hat r_t)}\Vert q_t^{\mathrm{steer}}\right)$。损失先在每条回答内做 token 平均，再对 batch 内的回答等权平均。[Ragged 重放](../ep_loop/ragged.py) · [全词表损失](../ep_loop/fastpath/verl_training.py#L103)
5. **配对评测。** 在 MATH-500 前 30 题和 AIME 2024 全 30 题上分别测 `τ=0.20 / 0.40`，每题每档固定种子生成一条，上限 8,192 个新 token，并在同一回答上做 2K、4K、8K 切片。报告 Pass@1、实际平均解码轮数、首轮退出比例、生成长度、截断和 token-loop。解码深度按生成 token 加权，排除 prefill 采出的首 token。token-loop 同时计入 prefill 和 decode。[评测入口](../scripts/evaluate_stage_distillation.py) · [配对口径](rad_opd_third_attempt.md#共同设置)

## 5. 实验证据

| 验证问题 | 评测与对照 | 观察结果 |
| --- | --- | --- |
| 浅轮早退是否带来明显质量代价 | BBH，非 Thinking Ouro-1.4B | Ragged KV 从 `τ=0.30` 降到 `0.20`，平均实际解码轮数从 **2.208 降到 1.894**，Pass@1 从 **59.26% 降到 40.93%**。同为 `τ=0.20` 的原生 Ouro KV 保留逐轮缓存并实际执行 4 轮，Pass@1 为 **65.93%**。[BBH 复现](ragged_kv_reproduction.md#首批结果与论文对照) |
| 低深度失效是否伴随无法结束推理 | AIME 2024，原始 Thinking 权重，16K 上限 | Ragged KV 在 `τ=0.20` 平均实际解码轮数为 **1.763**，**114/120** 条到达上限，Pass@1 **1.67%**。[AIME 复现](ragged_kv_reproduction.md#aime-2024-最终结果) |
| 延长训练 rollout 是否带来同预算评测收益 | MATH-500 前 30 题，训练 rollout 上限 4K、16K 和 32K | 两步训练对照在 `τ=0.20` 分别答对 **17/30、15/30、14/30**，为主实验选择 4K 训练上限提供参考。[预算扫描](../ep_loop_runs/rad_opd_quick_tau020_caps_20261202_205322_ueo1bF/comparison.json) |
| 跨轮外推是否改善同一短预算题池的结果 | MATH-500，Step 2，常规四轮教师与跨轮外推教师 | `τ=0.20`，外推后 **17/30 → 19/30**，平均 token-loop **11,010 → 9,259（−15.9%）**，平均实际解码轮数 **2.157 → 2.243**，输出平均缩短约 968 token。`τ=0.40`，**25/30 → 24/30**，平均 token-loop 下降 **17.5%**。[配对评测](rad_opd_third_attempt.md#配对结果与解释) |
| 短预算题池与外推教师的联合效果能否延续至 Step 8 | MATH-500，常规四轮教师的顺序正式版与联合方案 | `τ=0.20`，**13/30 → 17/30**，平均实际解码轮数 **2.065 → 2.031**，平均 token-loop **11,571 → 8,799（−24.0%）**。`τ=0.40`，均为 **25/30**，平均 token-loop **8,140 → 7,654（−6.0%）**。两版的教师目标和训练题目同时变化。[正式对照](rad_opd_third_attempt.md#math-500-评测) · [联合方案评测汇总](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json) |

### A+B Step 16 续训结果

2026-12-04 从 A+B Step 8 恢复学生权重、AdamW、学习率调度器和随机数状态，以固定训练阈值 `τ=0.40` 续训 8 步。沿用外推教师 `w=0.25`、学习率 `1e-6`、FP32 和 4K rollout 上限。Step 9–14 顺序取第 33–56 题，Step 15–16 回到第 1–8 题。后 8 步共生成 128 条、339,694 个新 token，33 条达到 4K 上限，1 条因重复停止。续训墙钟用时 **46 分 48 秒**，Step 16 导出了模型权重并保存了可恢复状态。[续训日志](../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/queue.log) · [训练指标](../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/RAD-OPD/metrics.jsonl) · [Step 16 checkpoint](../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/RAD-OPD/checkpoints/update_000016/checkpoint.complete.json)

两次 checkpoint 评测按题号、题面哈希、样本号和采样种子逐条配对。表内均为 Step 8 → Step 16，Pass@1 以答对题数表示，每格分母为 30。[Step 8 MATH](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/math500/responses.summary.json) · [Step 8 AIME](../ep_loop_runs/baselines/rad_opd_short_steering_formal_20261203/RAD-OPD/evaluation/aime2024/responses.summary.json) · [Step 16 MATH](../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/RAD-OPD/evaluation/math500/responses.summary.json) · [Step 16 AIME](../ep_loop_runs/baselines/rad_opd_short_steering_tau040_step16_20261204/RAD-OPD/evaluation/aime2024/responses.summary.json)

| 评测集 | 评测 `τ` | Pass@1（2K） | Pass@1（4K） | Pass@1（8K） | 平均实际解码轮数 | 平均 token-loop | 8K 截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH-500 前 30 题 | 0.20 | 15 → 13 | 17 → 17 | **17 → 20** | 2.031 → 2.116 | 8,799 → 9,067 | 10 → 7 |
| MATH-500 前 30 题 | 0.40 | 20 → 15 | 23 → 22 | **25 → 27** | 2.566 → 2.618 | 7,654 → 7,953 | 5 → 2 |
| AIME 2024 全 30 题 | 0.20 | 0 → 0 | 0 → 1 | **0 → 2** | 2.229 → 2.247 | 16,745 → 17,322 | 21 → 21 |
| AIME 2024 全 30 题 | 0.40 | 2 → 0 | 5 → 6 | **9 → 12** | 2.592 → 2.626 | 18,354 → 18,839 | 19 → 17 |

MATH 两档在 8K 各多答对 3 题和 2 题，4K 时分别持平和少答对 1 题。四组同阈值的平均 token-loop 均增加，幅度约 2.6%–3.9%。AIME 在 `τ=0.20` 仍有 21 条达到上限，另有 6 条因复读停止。当前配对结果衡量的是累计更新步数和后 8 步训练阈值的共同变化。要估计切换到 `τ=0.40` 的独立贡献，可从同一 Step 8 沿相同题序用 `τ=0.20` 续训到 Step 16。

## 6. 后续验证与改进

1. **识别各部分的独立贡献。** 在常规题池加入同题序、同种子的常规四轮教师 Step 2 对照，形成教师目标 × 题池的二因素消融。正式档用相同的前 32 道短题比较常规教师和外推教师。固定目标与数据后，再截断复用 KV 的梯度，检验跨 token 的监督路径。[梯度消融设计](rad_opd_mvp.md#53-三项极简消融mvp-跑通后立即补齐)
2. **按实测算量对齐深度曲线。** 补测 `τ=0.15 / 0.18` 与满深 `τ=1.0`，在相近平均解码轮数或 token-loop 下加入 Static 2-Loop 和 Dense 4-Loop。若低阈值仍频繁截断，可在固定题序上加入少量预先指定阈值的浅轮训练轨迹，验收平均 1.5–2.0 轮区间的 Pass@1、答案缺失率与复读率。[原 MVP 的深度曲线目标](rad_opd_mvp.md#52-必报指标)
3. **校准外推强度与选题标准。** 在同一短预算题池对比 `w=0 / 0.25 / 0.50`。选题可加入浅深计算差异，优先考察满四轮能在 4K 内稳定答对、原始浅轮经常失败的题。[跨轮外推设计](rad_opd_改进方案.md) · [Compute-Responsive Data Selection](https://arxiv.org/abs/2610.20057)
4. **根据剩余错误改损失或退出门。** 对复读和终止失败保留可定位的日志，再分别测试屏蔽重复后缀和加入少量 Forward KL。如果稳定的错误集中在少数后文反复读取的早退 token，再验证将输出收敛度和 KV 可复用性一起用于退出门监督。[后续改进方案](rad_opd_改进方案.md)
