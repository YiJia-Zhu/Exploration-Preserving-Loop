# RAD-OPD 论文数据核对

2026-12-20 核对 [论文 PDF](../acl-style-files/acl_latex.pdf)、[正文](../acl-style-files/acl_latex.tex)、[补充实验](../acl-style-files/supplement.tex)和[生成表格](../acl-style-files/observations.tex)。正文结论在第 8 页，含附录共 19 页。下列编号对应本版 PDF。

**已跑完且可按正式配置比较的九基准成绩都已入稿。** Thinking 表 1 有 101 个实测格，其中 99 格来自十一组完整评测，2 格来自 MATH-500 的 0.05 补测。非 Thinking 表 14 有 72 个实测格。两表独立统计，均不计平均行。LoopOPD 续训及两组动态评测继续暂停，本次只使用回传数据。

## 论文中的实验位置

| 位置 | 已收录内容 | 数据来源及解释 |
|---|---|---|
| 第 1 页图 1、第 13 页表 6 | 原始 Thinking 的 MATH 动机图、非 Thinking 的 BBH 原生与 Ragged KV 各十档。表 6 分列原生读出深度、实际早退深度和两种口径的 P@1、P@4。 | [首批 BBH](ragged_kv_reproduction.md)和[新增实测点](实验数据.md#图-1-新增实测点)。生成后按首个新题边界判分，算量按完整序列统计。原始 MATH 0.60 见图 8 和表 13。 |
| 第 5 页表 1、第 13–15 页表 4、5、7、8、11 | Thinking 的原始 Ouro 五组、RAD-OPD Step 128 四组、LoopOPD Step 96 固定两轮和四轮。附录给出 P@4、轮数、长度、成本和配对区间。 | [八组主实验](实验数据.md#八组主实验最终核对)和[两组 LoopOPD](../实验计划.md#loopopd-step-96-复评)。每组 1,766 题、2,156 条，十一组合计 23,716 条。原始 [Fixed-3](../ep_loop_runs/fixed3_20261219/result.json) 复用 500 条 MATH-500，新增 1,656 条。LoopOPD 两轮复用 1,343 条并对旧截断重跑 813 条，四轮新增 2,156 条。 |
| 第 5 页表 1 的 MATH-500 补充结果 | 推理阈值 0.05 列有原始 Ouro 和 RAD-OPD Step 128 两组。 | 复用[推理阈值扫描](../ep_loop_runs/extra_20261217/verified_fixed.json)的 1,000 条回答。缺测格用短横线标记，仅覆盖全部九个基准的设置计算宏平均。 |
| 第 6–8 页图 3–5，第 11–13 页附录 A–D、图 6、7 | 同前缀 KV 替换、退出与停止迁移、按难度与生成位置统计、2K／4K／8K 切片、训练损失和深度变化。 | [同前缀探针](实验数据.md#同前缀缓存探针)对两份权重各用相同的 24 条轨迹和 1,371 个位置。切片复用同一回答。 |
| 第 7 页表 2、第 15 页表 9–12 | Detach、固定低训练阈值、四档与八档训练、4K 与 8K 训练上限、教师外推、固定深度与推理精度。96、128、160、192 步均列两档动态结果。16–80 步的固定两轮见第 13 页。 | [训练步数与消融](../实验计划.md)、[外推配对](实验数据.md#6-8k-训练固定阈值-step-48-的教师外推对照)和[精度复核](实验数据.md#step-192-官方-vllm-fp32-额外复核)。归因边界见下表。 |
| 第 13 页表 3 | 统一 8K 旧预算下的原始四组、LoopOPD Step 96 两轮、RAD-OPD Step 96 两轮和四轮。 | [Step 96 固定轮次](实验数据.md#52-step-96-复验权重的多基准固定轮次评测)和[历史汇总](../ep_loop_runs/paper_20261213/suite_summary_8k.json)。与最终版有共享回答，不能按独立重复实验合计。 |
| 第 16 页图 8、表 13 | Thinking 的 MATH-500 预算前沿、RA 和 Entropy Exit。原始九个动态阈值和固定 2／3／4 轮，学生三个阈值及固定 2／4 轮，RA 两档、熵退出两档。 | [补充结果](../实验计划.md#哪些预算上能胜过原始权重)和[逐组汇总](../ep_loop_runs/extra_20261217/verified_fixed.json)。前沿仅比较原始 Ouro 与 RAD-OPD，按未取整数值判断。 |
| 第 17 页表 14、15，第 18 页表 16–18 | 非 Thinking 原始与 Step 128 各四组，共 17,248 条。另列 BBH、长训 MATH 40 格、独立 48 步短训 MATH 和 BBH 各六档及 BBH 270 题复核。 | [非 Thinking 计划](../Ouro-1.4B非Thinking实验计划.md)、[长训结果](实验数据.md#非-thinking-长训轨迹和九基准)和[短训结果](实验数据.md#非-thinking-执行记录)。长训 MATH 原始和末步共 4,000 条已计入九基准。新 BBH 遇下一题停止。 |
| 第 19 页表 19 | 原稿已有的 Huginn 32 题配对，保留为独立小样本观察。 | [缓存索引与漏提取复核](实验数据.md#huginn-的缓存读取与未提取答案复核)。两组共 64 条，未做 RAD-OPD 训练。 |

两份九基准表的 MATH-500 和 HumanEval 最多生成 8,192 个新 token，其余七套为 16,384。AIME 三年与 AMC23 每题 4 条，其他五套每题 1 条。P@1 先在题内取平均，P@4 统计四条中至少一条正确的题目比例。区间按题配对重采样，BBH 按任务分层。区间跨零无法证明等效。

## 哪些比较可以作为消融

| 比较 | 适用范围及限制 |
|---|---|
| 复用 KV 的梯度开关 | 48 步，其他配置一致。保留梯度在 MATH-500 的 0.10 增加 0.4 个百分点，95% 区间为 [−3.0, 4.0]。 |
| 教师外推权重 | 8K 筛题、8K 生成、固定训练阈值 0.05、前 192 题、48 步、重复后缀屏蔽一致。生效配置去掉实验名后只差 `teacher_steering_weight`。从 0 改为 0.25，在推理阈值 0.10、0.20、固定两轮、四轮分别变化 +0.2、+1.2、−1.4、−0.6 个百分点，四个区间均跨零。 |
| 训练生成上限 | 96 步，两次使用相同的前 384 题和四档阈值。将单条 rollout 上限从 4K 提至 8K，两档动态差异的区间均跨零。题池快照大小不同，实际训练题序已核对。 |
| 训练阈值方案 | 48 步固定 0.05 对四阈值可比较整体策略，阈值数和具体取值同时变化。96 步八阈值还将采样数从 1,536 加倍至 3,072。二者都不能单独归因于阈值数量。 |
| 训练步数、推理深度和精度 | 同轨迹的 checkpoint、同权重的阈值或轮数分开比较。Step 192 固定轮次 BF16 与 FP32 的设备及载入环境有差异，只作敏感性检查。 |
| 其他方法与模型 | LoopOPD 为本地 96 步固定两轮学生，四轮复用相同参数。RA 和 RAD-OPD 匹配 128 步及 512 题，回答来源、目标与门更新不同。熵退出在同批 MATH 输入上按深度校准，同时改变权重和退出规则。非 Thinking 更换基座、题源、提示、训练上限和推理精度。分别作为基线或独立实验。 |

## 已有数据中仍只保留在记录里的部分

| 数据范围 | 未单列进论文的内容及原因 |
|---|---|
| [早期 AIME 2024](ragged_kv_reproduction.md#aime-2024-最终结果)和[第一轮](rad_opd_first_attempt.md)、[第二轮](rad_opd_second_attempt.md)、[第三轮](rad_opd_third_attempt.md) | Phase 0 的 1,080 条 AIME 回答采用旧的精度、停止与判分方案。早期 LoopOPD、RAD-OPD 试训，前 30 题快测、阈值分配、题序、KL 和裁剪探索不混入正式结果。 |
| [早期 4K 筛题和 4K rollout](实验数据.md#4-4k-短题池无外推教师-step-48-实测) | 旧 `w=0.25` 的 Step 32、48 以及 `w=0` 的 Step 48 有全量 MATH 结果。两份 48 步权重同时改动外推和重复后缀屏蔽。保留原记录，外推消融使用表 10 的配对版本。 |
| [非 Thinking 预检](实验数据.md#提示预检与教师筛题)和[熵阈值搜索](../实验计划.md#entropy-exit-的深度校准) | 提示筛选、GSM8K 32 题开发检查、设备预检、熵搜索试跑及中断记录。721 条仅做熵校准的完整分片记录没有作为正式成绩，另有 118 条中断记录。只报锁定后的两档各 500 题。 |
| [逐题与逐组明细](实验数据.md)和[补充分析](../实验计划.md) | 论文报告主要配对差和敏感性。逐样本翻转列表、所有预算匹配组合、每种终止原因的子集得分、每步训练日志、每一档附加样本切片和全部非 Thinking 配对区间仍可在记录中查阅。 |
| [吞吐与执行环境](runtime_timing.md) | 硬件、精度、引擎、并行度、截断续算和计时范围不统一。保留设备实测，论文没有据此宣称端到端加速或物理 KV 节省。 |

## 暂停或没有配对结果的项目

- **LoopOPD 从 Step 96 续训至 128 尚未启动。** 保留 [Step 96 与 latest](../ep_loop_runs/baselines/loopopd_static2_short8k_step48_20261211/LoopOPD/checkpoints)。本版只引用 Step 96。
- **LoopOPD 的两组动态评测继续暂停。** [0.10 已保存 11 条 MATH 回答](../ep_loop_runs/extra_20261217/held_loop/verified.json)，没有评分，0.40 未开始。两组合计尚缺 4,301 条，对应主表 18 格留空。新增的 0.05 列也没有 LoopOPD 实测。没有另跑 AIME 每题 16 次。
- **固定训练阈值 0.05 的 8K Step 48** 在推理阈值 0.05 只有 `w=0`，实测 369/500、73.8%、2.191 轮、7,976 token-loop。没有对应的 `w=0.25`。该组的 0.40 及 AIME 没有找到可用配对结果。
- **RAD-OPD Step 160** 仅有 MATH 两档动态评测，固定两轮、四轮没有测。RA 和 Entropy Exit 的本轮正式范围只有 MATH-500。上述空缺没有计零，也没有外推。

## 复核入口

[主表核验](../scripts/analysis/report_suite.py)与[MATH 逐题核验](../scripts/analysis/paper_data.py)提供原始八组输入。[补充实验核验](../scripts/analysis/report_additions.py)使用固定轮次范围，[非 Thinking 汇总](../scripts/analysis/report_plain_bench.py)与[短训配对](../scripts/analysis/report_plain.py)分别保留各自题序。表格由[主生成器](../scripts/analysis/paper_tables.py)和[附录生成器](../scripts/analysis/supplement_tables.py)生成。图 7 由[前沿绘图脚本](../scripts/analysis/plot_additions.py)生成。旧图和原始结果无需重新推理。

本机已有归档时，从仓库根目录可用以下命令重建。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
source ep_loop_runs/paper_20261213/plot_env.sh
.venv/bin/python scripts/analysis/paper_tables.py --require-all
.venv/bin/python scripts/analysis/plot_additions.py --paper
cd acl-style-files
latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex
```
