# RAD-OPD Fourth Attempt：保持冻结退出门、主攻 `d=1` 质量与长链截断的改进方案

基于 2026-12-08 完成的第三轮全量 MATH-500 评测（含新完成的 `Step 48 τ=0.10` 全 500 题结果）及逐条输出拆解，本文档聚焦一个核心问题：**为什么低阈值 RAD-OPD 已大幅修复崩塌，却仍打不过固定两轮基线（`Static 2-Loop`）？** 在坚持**冻结原生退出门**的前提下，给出按优先级排序的第四轮改进方案。[第三轮实验记录](rad_opd_third_attempt.md) · [RAD-OPD 主方案](rad_opd_current_plan.md) · [MATH-500 统一结果表](#math-500-统一结果表)

当前训练默认采用 §5.1 的 8K 复验设置。顺序使用 8K 筛选题池，每题分别按 `0.10 / 0.20 / 0.30 / 0.40` 生成，训练 rollout 上限 8,192 个新 token，教师外推 `w=0`，从原始权重训到 Step 96。[默认训练配置](../configs/rad_opd.json)

---

## 1. 第三轮终点诊断：输给 Static 2-Loop 的两笔账

第三轮训练（外推教师 `w=0.25` + 212 道 4K 短题池 + 四阈值 `{0.10, 0.20, 0.30, 0.40}` + Step 48）已把全量 MATH-500 `τ=0.10 / 0.15 / 0.20` 的 Pass@1 从原始权重的 **42.0% / 40.6% / 40.4%** 拉升至 **69.0% / 71.6% / 70.6%**，机械复读停止从 76–126 条压降至 13–17 条。但与零训练的 `Static 2-Loop`（**77.4%**，2.000 轮，6,462 token-loop）相比，目前最好的低阈值点 `Step 48 τ=0.15`（**71.6%**，2.247 轮，8,262 token-loop）仍有 **−5.8 pp（少 29 题）** 和 **+1,800 token-loop** 的差距。

### 1.1 全量 MATH-500 汇总与 EOS / 截断拆解

原始 Ouro 与第三轮训练的准确率、EOS 拆解和解码轮次分布见 [MATH-500 统一结果表](#math-500-统一结果表)。

### 1.2 第一笔账（主要矛盾）：为什么准确率少 29 题？

- **正常写完（EOS）的题已经不输 Static 2-Loop**：Step 48 在 `τ=0.10 / 0.15 / 0.20` 的 EOS 准确率高达 **94.0% / 93.9% / 95.6%**（Static 2-Loop 为 93.6%），EOS 平均长度 **2,015–2,116 token**，甚至略短于 Static 2-Loop（2,162 token）。
- **输掉的 29 题几乎全来自多出的 30 条 8K 截断**：逐题配对 `Step 48 τ=0.15` 与 `Static 2-Loop`，共同答对 324 题，Step 48 独对 34 题，Static 2-Loop 独对 **63 题**。这 63 题中，**46 题（73.0%）未输出 `</think>`**（40 题 8K 截断 + 6 题复读）；截断总数上 Step 48 比 Static 2-Loop 正好多出 **30 条（110 vs 80）**。
- **截断机理**：抽查这 40 条截断尾部，并非机械词复读，而是 **`d=1`（占 40.9%）浅轮表示与 KV 仍不够稳** → 前文推导出现微小错误或回查失真 → 模型进入 `"Wait, let me check again..."` 的语义自我怀疑循环 → 烧光 8K 上限（且这 40 条截断题前 1K→后 1K 的 `d=1` 占比从 34.4% 恶化到 44.3%）。
- **`d=1` 尚未训到位的三个直接原因**：
  1. **严重欠拟合**：仅用 `lr=1e-6` 训了 **48 步、192 道题**，全量 `τ=0.20` 从 `40.4% → 67.6% (Step 32) → 70.6% (Step 48)` 仍在上升，训练 loss（`0.144 → 0.0465`）尚未平台化。
  2. **4K → 8K 长度盲区**：训练 rollout 上限卡在 4,096 token，模型从未在 **4K–8K** 长上下文 Ragged KV 累积状态下接受过教师纠偏。
  3. **共享主干容量冲突（潜在上限）**：同一套权重既要第 1 轮直接产出成熟 KV、又要第 4 轮精细推理，训狠后可能拉低满深精度（Step 48 的 Dense 4-Loop 已从 `86.4%` 微降至 `85.8%`）。

### 1.3 第二笔账（次要矛盾）：总算量为何多出 1,800 token-loop？

`8,262 − 6,462 = +1,800 token-loop` 来自两项乘积：
1. **平均长度多 +355 token（3,471 vs 3,116，约贡献 +800 token-loop）**：完全由多出的 30 条 8K 截断拉高。
2. **平均深度多 +0.247 轮（2.247 vs 2.000，约贡献 +850 token-loop）**：在低阈值下因 Ragged KV 使冻结门把 20%–25% 的词送至 `d=4`（而干净 KV 的 `τ=0.40` 上 `d=4` 仅 3.9%）。

**关键结论**：只要先解决第一笔账——把 `d=1` 训强、把 8K 截断从 110 条压回 `< 75` 条，准确率冲过 **78%–82%**，平均长度就会自然回落到 **~2,700–2,850 token**；此时即便平均深度仍维持在 `~2.15–2.20` 轮，总算量也已降至 **`~5,800–6,200 < 6,462` token-loop**，**直接从准确率和总算量两端同时打赢 Static 2-Loop**。因此第四轮**坚持冻结原生退出门**，不引入门控联合训练的复杂度，把全部精力聚焦在 `d=1` 质量与长链截断上。

---

## 2. 第四轮核心改进方案（按优先级排序）

### P0（核心主线，零结构改动）：扩池长训 + 核查外推教师 + 清洗重复后缀

先把纯 RAD-OPD（冻结原生门）训透，探清不改架构的真实上限：

1. **大幅扩容训练题池并延长训练步数**：
   - 将短/中预算题池从 212 题扩充至 **1,000–2,000 题**（沿用 6 个评测集去污染规则）。
   - 将训练步数从 48 步延长至 **150–250 步**（测试 `lr = 2e-6` 配合短 warmup 与 cosine decay，每 32/64 步保存 checkpoint 监控收敛曲线与 `Dense 4-Loop` 是否回撤）。
2. **核查外推教师 A（`w=0` vs `w=0.25`）**：
   - 第三轮全量评测中 `w=0.25` 未能抬高满深上界（Dense 4-Loop `86.4% → 85.8%`，`τ=0.40` 深度 `2.490 → 2.749`）。
   - 第四轮在扩池长训前，先在 Step 48（或 64 步）上做全量 MATH-500 的 **`w=0` 严格配对对照**，确认外推在长步数下究竟是正收益还是放大了隐状态偏移，再决定长训默认采用 `w=0` 或更小权重。
3. **开启重复后缀屏蔽**：
   - 将 `rollout.mask_repetitive_suffix` 设为 `true`（代码已在 [verl_training.py](../ep_loop/fastpath/verl_training.py#L44-L56) 实现），避免冻结教师在已崩坏的重复后缀上给出无效监督。

### P1（专治 8K 语义打转截断）：计算敏感难例筛选 + `4K → 8K` 两阶段长度课程

升级筛选策略 B，把训练算力精准砸在导致输给 Static 2-Loop 的 ~25% 难题和 4K–8K 长链区间：

1. **计算敏感难例筛选（升级 B）**：
   - 当前 B 仅筛“满 4 轮教师在 4K 内答对”，但其中大量简单题学生在 `τ=0.15` 本就能 94% 正常 EOS 答对，浪费了约 75% 的 rollout 算力。
   - 改为在满 4 轮教师能答对的候选池中，**优先保留/过采样“当前学生低阈值（如 `τ=0.15`）会截断或答错”的题**，提高每步梯度的有效信息密度。
2. **`4K → 8K` 两阶段长度课程**：
   - **Stage 1（前 70% 步数）**：保持 `4K` rollout 上限 + 短预算池，快速压低浅轮 KL、打掉机械复读（采样快、信号干净）；
   - **Stage 2（后 30% 步数）**：将训练 rollout 上限放宽至 **`8K`**，并混入教师在 **4K–8K 正常 EOS 答对**的中长题，让模型在真实 4K–8K Ragged KV 上下文里接受满深教师纠偏，直接治掉 `"Wait..."` 语义打转。

### P2（若 P0+P1 训透后 `d=1` 仍遇共享权重天花板再启用）：Loop-1 轻量 KV LoRA + 早退 Value 对齐

如果 P0 + P1 延长至 150–250 步后，观测到以下两种症状之一——① `d=1` 精度在 75%–77% 触顶无法突破，或 ② 继续拉高 `d=1` 开始明显损伤 `Dense 4-Loop`——则加入本模块解耦浅深冲突：

1. **Loop-1 专用轻量 KV LoRA**：仅在 `current_ut == 0`（第 1 轮）的各层 $W_K, W_V$ 上挂载 **Rank-8 / Rank-16 LoRA**（总参数增量 `< 0.5%`，推理无额外循环、无需改退出门），让第 1 轮专心生成可直接被深轮复用的成熟 KV，完全不干扰第 2–4 轮精修。
2. **早退位置显式 Value 对齐**：在 No-Detach 反向穿透的基础上，对实际早退位置（$\hat r_t = 1$）的浅轮 Value $V_t^{(1)}$ 增加轻量向冻结教师满深 $V_t^{(4)}$ 的 cosine/MSE 对齐辅助项，直接补强浅轮 Value 晚熟短板。

### P3（按需备选兜底，不优先做）：保持冻结门的“门控隐状态对齐正则”

仅当 P0–P2 已把低阈值准确率推过 **78%+**，但实测总 token-loop 仍因异常的 ~20% `d=4` 略高于 `Static 2-Loop`（6,462）时，再在主干损失上追加极轻正则（**退出门参数仍 100% 冻结**）：

$$\mathcal{L}_{\text{gate-align}}(\theta) = \frac{1}{3T}\sum_{t=1}^{T}\sum_{d=1}^{3} \left(g_{\text{frozen}}\!\left(h_{S,\theta,t}^{(d)}\right) - \operatorname{sg}\!\left(g_{\text{frozen}}\!\left(h_{T,t}^{(d)}\right)\right)\right)^2$$

强制主干在 Ragged KV 下送入冻结退出门的隐藏态与干净满深 KV 对齐，把 `τ=0.10–0.20` 异常的 `d=4` 压回 `< 5%`，同时消除 `τ=0.40` 的深度漂移（`2.49 → 2.75`）。

---

## 3. 评测矩阵与投稿消融规划

### 3.1 主基准矩阵（不要只押 MATH-500）

在 MATH-500 上，`Static 2-Loop`（77.4%）与 `Dense 4-Loop`（86.4%）本来只差 9.0 pp；而在更吃推理深度的基准上，动态深度的红利空间大 3–4 倍。第四轮主评测需覆盖三个基准：

1. **MATH-500（8K，全 500 题）**：补齐完整阈值曲线 `τ ∈ {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40}`（尤其填补 `0.20–0.40` 空白拐点区），同步报 2K / 4K / 8K 切片、EOS 准确率与截断率。
2. **AIME 2024（16K，30 题 × 4 条，`avg@4` 与 `Pass@4`）**：Static 2-Loop 仅 25.0% vs Dense 4-Loop 49.2%（差 24.2 pp）；重点检验 4K→8K 训练能否泛化到 16K 难题，并在总 token-loop 低于 Static 2-Loop（27.2K）时大幅反超其准确率。
3. **BBH（非 Thinking `Ouro-1.4B`，1K，135 题 × 4 条）**：Static 2-Loop 仅 31.7% vs Dense 4-Loop 67.2%（差 35.5 pp）；直接对标 *Ragged KV* 图 1(c)，检验左段悬崖拉平效果。

### 3.2 投稿必需消融与口径规范

所有消融统一在 **全量 MATH-500 或 ≥200 题分层子集** 上完成（弃用高方差的固定前 30 题单样本决策）：

1. **梯度穿透消融**：No-Detach vs Detach 复用浅轮 KV（验证核心机制）。
2. **教师目标消融**：`w=0` vs 跨轮外推 `w=0.25`。
3. **数据与课程消融**：常规题池 vs 短预算/难例筛选 vs `4K → 8K` 两阶段课程；`mask_repetitive_suffix` 开关对比。
4. **强基线补齐**：`Offline Ragged-Aware KD`（离线教师正确 CoT + 相同 Ragged 重放）、同预算训练的 `Static 2-Loop LoopOPD`，以及 MATH-500 同阈值 `原生 Ouro KV`。
5. **公平精度与吞吐口径**：主表按同精度对齐准确率，硬件无关算量（平均深度、`d=1` 占比、平均长度、平均 token-loop、物理 KV 槽）与端到端吞吐拆表呈现；真实推理时间与吞吐在**同引擎（vLLM-RLT）、同精度、同并发**下拿 `exit_threshold=1.0`（满 4 轮）对比动态 Ragged KV。

---

## 4. 4K 短题池无外推教师 Step 48 实测

四组评测均加载 **`w=0`、4K 短题池实验的 `update_000048/huggingface`**。该实验从原始 `Ouro-1.4B-Thinking` 开始训练，按顺序取当时 212 道短题池的前 192 道。每步 4 题，每题按训练阈值 `0.10 / 0.20 / 0.30 / 0.40` 各生成一条，学生 rollout 上限为 4,096 个新 token，重复后缀屏蔽开启。188 上的四组评测共享同一份权重，权重文件的 SHA-256 与本机 Step 48 导出一致。[Step 48 权重](../ep_loop_runs/baselines/rad_opd_teacher_w0_step48_20261208/RAD-OPD/checkpoints/update_000048/huggingface) · [生效配置](../ep_loop_runs/baselines/rad_opd_teacher_w0_step48_20261208/RAD-OPD/resolved_config.json) · [权重校验清单](../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/huggingface.sha256)

作业 `1252` 和 `1253` 在 188 的 RTX PRO 5000 72GB 上完成四组全量评测，数据见统一结果表。[作业 A 日志](../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/logs/rad_w0_4k48_A-1252.out) · [作业 B 日志](../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/logs/rad_w0_4k48_B-1253.out)

与第三轮 `w=0.25` 逐条核对了 768 个训练请求的题序、题面和 rollout 编号，并按推理配置核对了 500 道评测题和采样种子。两轮训练同时改变了教师外推权重和重复后缀屏蔽，第三轮的屏蔽值为 `false`。在 `τ=0.10`，`w=0` 这轮有 37 题由错转对、28 题由对转错。在 `τ=0.40`，对应为 25 和 21 题。第三轮吞吐在 H100 上测得。[第三轮汇总](rad_opd_third_attempt.md) · [第三轮训练配置](../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step48_20261206/RAD-OPD/resolved_config.json)

---

## 5. 8K 筛选题池无外推教师 Step 96 实测

四组评测均加载 **`w=0`、8K 筛选题池实验的 `update_000096/huggingface`**。该实验用同一训练的 Step 48 恢复优化器和采样状态，训练到 Step 96，共按顺序使用 384 道题。每步 4 题，每题在 `0.10 / 0.20 / 0.30 / 0.40` 各生成一条，开启重复后缀屏蔽。教师筛题上限为 8,192 个新 token，学生训练 rollout 上限为 4,096 个新 token。这轮训练的 checkpoint 已清理。[生效训练配置](../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/resolved_config.json)

本机 H100 于 2026-12-10 完成四组全量评测，数据见统一结果表。[本机评测日志](../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/eval_step96_math500.log)

同一 Step 96 权重下，`τ=0.40` 比 Dense 4-Loop 多答对 1 题，平均 token-loop 少 26.3%。`τ=0.10` 比 Static 2-Loop 少答对 13 题，平均 token-loop 多 22.9%。

与 §4 的 4K 筛选题池 Step 48 对照时，四组均核对了 500 道题的题面和采样种子。两次训练同时改变了题池和训练步数，且 §4 的吞吐在 RTX PRO 5000 72GB 上测得。

### 5.1 训练 rollout 上限偏差与复验

本轮原计划观察 8K 训练对长链截断的影响。Step 48 续训配置继承了原 checkpoint 的 `rollout.max_new_tokens=4096`，所以 Step 1–96 的学生生成始终封顶 4K。逐条统计训练日志，**850/1,536 条 rollout（55.3%）在 4,096 token 处因长度上限结束**。其中 `τ=0.10` 为 **245/384（63.8%）**，`τ=0.20` 为 **260/384（67.7%）**。[续训配置](../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/launch_config_step96.json) · [训练 rollout](../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/rollouts_rank0.jsonl)

这项偏差当时被列为低阈值组落后 Static 2-Loop 的首要待验证原因。训练重放只覆盖学生实际生成的位置，因此 4K 封顶使教师无法给第 4,097–8,192 个生成位置提供纠偏信号。旧评测中 `τ=0.10` 有 90 道题达到 8K 上限，Static 2-Loop 为 82 道。[Ragged KV 评测汇总][full-w0-short8k-96-010] · [Static 2-Loop 评测汇总][full-w0-short8k-96-static]

复验从相同的初始 Ouro 权重训到 Step 96，把 **`rollout.max_new_tokens` 改为 `8192`**。两份题池快照分别包含 390 和 603 题，实际使用的前 384 题和 1,536 个 rollout 请求逐条匹配了题序、题面、样本号和训练阈值。采样种子、优化参数、`w=0` 和重复后缀屏蔽均一致，新跑次每步保存一次恢复状态。复验有 **804/1,536 条 rollout（52.3%）**超过 4,096 token，其中 410 条在 8,192 token 处因长度上限截断。[生效配置](../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/resolved_config.json) · [复验训练 rollout](../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/rollouts_rank0.jsonl)

四组 MATH-500 评测于 **2026-12-11 20:39** 完成，各组都按题目和采样种子与旧 Step 96 配对。将训练 rollout 上限从 4K 提到 8K 后，`τ=0.10` 有 35 题由错转对、37 题由对转错，8K 评测截断从 90 增至 96 题。`τ=0.40` 对应为 20 题由错转对、26 题由对转错，截断从 53 增至 63 题。[复验评测日志](../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/eval_step96_math500.log)

### 5.2 Step 96 复验权重的多基准固定轮次评测

两组均加载 8K 题池、8K 训练 rollout、无外推教师的 Step 96 权重，于 2026-12-11 在 4 张 RTX 5090 上用官方 vLLM 0.26.0、BF16、DP=4 完成。评测覆盖下表 1,266 道题，每组共 1,656 条回答，每条最多生成 8,192 token。两组按题目、rollout 编号和采样种子配对，采样温度 1.0、top-p 0.7。Pass@1 是先对每题的回答正确率取平均，再对题取平均。每题 4 条的基准另外统计至少答对一条的 Pass@4。[Static 2-Loop 配置](../ep_loop_runs/benchmark_suite_step96_20261211/static2/settings.json) · [Dense 4-Loop 配置](../ep_loop_runs/benchmark_suite_step96_20261211/dense4/settings.json)

| 基准 | 题数 | 每题回答数 | Static 2-Loop Pass@1 | Static 2-Loop Pass@4 | Dense 4-Loop Pass@1 | Dense 4-Loop Pass@4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIME2024 | 30 | 4 | 13.3% | 30.0% | 37.5% | 56.7% |
| AIME2025 | 30 | 4 | 20.8% | 26.7% | 31.7% | 43.3% |
| AIME2026 | 30 | 4 | 11.7% | 23.3% | 30.0% | 43.3% |
| AMC23 | 40 | 4 | 50.6% | 67.5% | 75.0% | 90.0% |
| BeyondAIME | 100 | 1 | 7.0% | — | 12.0% | — |
| GPQA-Diamond | 198 | 1 | 15.2% | — | 26.8% | — |
| OlympiadBench | 674 | 1 | 42.3% | — | 51.6% | — |
| HumanEval | 164 | 1 | 69.5% | — | 86.0% | — |

| 推理配置 | 平均新 token | 正常结束 / 8K 截断 / 重复退出 | 耗时 | 4 卡总吞吐（token/s） |
| --- | ---: | ---: | ---: | ---: |
| Static 2-Loop | 5,724 | 753 / 799 / 104 | 1 小时 01 分 03 秒 | 2,587.6 |
| Dense 4-Loop | 5,449 | 912 / 698 / 46 | 2 小时 01 分 18 秒 | 1,239.8 |

耗时从等待 vLLM API 就绪开始，到最后一条生成落盘为止，包含引擎初始化。吞吐用两组各自的生成 token 总数除以该耗时。两组共 3,312 条逐条输出和评分文件已回传本机，21 个文件通过 SHA-256 校验。[Static 2-Loop 结果](../ep_loop_runs/benchmark_suite_step96_20261211/static2) · [Dense 4-Loop 结果](../ep_loop_runs/benchmark_suite_step96_20261211/dense4) · [校验清单](../ep_loop_runs/benchmark_suite_step96_20261211/download.sha256)

### 5.3 原始 Ouro 的多基准固定轮次对照

原始 `Ouro-1.4B-Thinking` 的权重、配置和 tokenizer 与本机文件的 SHA-256 一致。Static 2-Loop 和 Dense 4-Loop 使用 §5.2 的同一份 1,266 题输入和逐题采样种子，每组 1,656 条。AIME 2024／2025／2026 和 AMC23 每题 4 条，其余每题 1 条。两组使用官方 vLLM 0.26.0、BF16、FlashInfer，生成上限 8,192 token，温度 1.0，top-p 0.7。[输入清单](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/input_manifest.json) · [Static 2-Loop 配置](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/static2/settings.json) · [Dense 4-Loop 配置](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/dense4/settings.json)

| 基准 | 题数 | 每题回答数 | Static 2-Loop Pass@1 | Static 2-Loop Pass@4 | Dense 4-Loop Pass@1 | Dense 4-Loop Pass@4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIME2024 | 30 | 4 | 15.8% | 26.7% | 39.2% | 56.7% |
| AIME2025 | 30 | 4 | 20.8% | 30.0% | 28.3% | 40.0% |
| AIME2026 | 30 | 4 | 16.7% | 26.7% | 32.5% | 46.7% |
| AMC23 | 40 | 4 | 51.9% | 72.5% | 73.8% | 85.0% |
| BeyondAIME | 100 | 1 | 8.0% | — | 14.0% | — |
| GPQA-Diamond | 198 | 1 | 12.6% | — | 26.3% | — |
| OlympiadBench | 674 | 1 | 40.2% | — | 54.0% | — |
| HumanEval | 164 | 1 | 75.6% | — | 85.4% | — |

| 推理配置 | 平均新 token | 正常结束 / 8K 截断 / 重复退出 |
| --- | ---: | ---: |
| Static 2-Loop | 5,869 | 736 / 846 / 74 |
| Dense 4-Loop | 5,396 | 948 / 665 / 43 |

评测于 2026-12-12 07:09 在 `tsinghua3090` 完成。Static 2-Loop 保留已有的 117 条回答，随后在 3090 上用两副本生成 153 条、四副本生成 1,386 条。Dense 4-Loop 全程使用四副本。逐条回答文件包含文本、生成 token ID、固定执行轮数 `max_loops`、采样种子和结束原因，另存逐条评分和引擎日志。[Static 2-Loop 回答](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/static2/responses.jsonl) · [Static 2-Loop 评分](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/static2/scores.jsonl) · [Dense 4-Loop 回答](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/dense4/responses.jsonl) · [Dense 4-Loop 评分](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/results/dense4/scores.jsonl) · [校验清单](../ep_loop_runs/benchmark_suite_base_ouro_tsinghua3090_20261212/download.sha256)

---

## 6. 8K 训练、固定阈值 Step 48 的教师外推对照

188 上的训练作业 `1284`（`w=0`）和 `1285`（`w=0.25`）从同一原始 Ouro 权重训练到 Step 48。两组都按顺序取 8K 筛选题池的前 192 题，每步 4 题、每题 4 条 rollout，训练阈值固定为 `τ=0.05`，学生生成上限为 **8,192 个新 token**，开启重复后缀屏蔽。核对了两份生效配置及 768 个训练请求的题序、题面、rollout 编号和阈值，训练参数的差异是教师外推权重。[无外推训练配置](../ep_loop_runs/baselines/rad_opd_short8k_tau005_step48_20261209/w0.json) · [外推训练配置](../ep_loop_runs/baselines/rad_opd_short8k_tau005_step48_20261209/w025.json)

评测作业 `1296–1299` 均已完成，每种推理配置的两组结果按题目和采样种子配对。[Slurm 日志](../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/logs)

本机已保存八组共 4,000 条逐题记录及汇总、引擎日志和作业日志，56 个文件通过 SHA-256 校验。逐题记录包含生成文本、实际执行轮次和读出轮次。Ragged KV 另外记录生成 token ID。[无外推逐题结果](../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w0/results) · [外推逐题结果](../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w025/results) · [校验清单](../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/download.sha256)

### 6.1 无外推 Step 48 在推理阈值 `τ=0.05` 的 MATH-500 补测

使用同一组 8K 训练、固定训练阈值 `τ=0.05` 的 `w=0` Step 48 权重，评测阈值也取 `τ=0.05`。2026-12-12 00:56 在 `tsinghua3090` 完成全部 500 题。vLLM-RLT 0.2.0 使用 FP32 权重和 KV、`LAST_EXITED`、满四轮 prefill 和 64-token KV block。为在 3090 上容纳 8K 生成，`max_num_batched_tokens` 设为 128。运行中两次调整分片，已完成的回答按题号和采样种子校验后复用。[评测入口](../ep_loop_runs/baselines/rad_opd_w0_tau005_step48_math500_tsinghua3090_20261211/results/run_math500.sh) · [评测日志](../ep_loop_runs/baselines/rad_opd_w0_tau005_step48_math500_tsinghua3090_20261211/results/evaluation.log)

| 生成预算切片 | 2K | 4K | 8K |
| --- | ---: | ---: | ---: |
| Pass@1 | 263/500（52.6%） | 332/500（66.4%） | 369/500（73.8%） |

每题平均生成 3,429 token，实际解码 2.191 轮，平均消耗 7,976 token-loop。500 条逐题记录已回传，包含生成文本、token ID、逐 token 实际执行与读出轮次、终止原因和预算切片判分。分片轨迹、引擎日志和配置一并保留。[逐题轨迹](../ep_loop_runs/baselines/rad_opd_w0_tau005_step48_math500_tsinghua3090_20261211/results/responses.jsonl) · [汇总][full-005-w0-005] · [校验清单](../ep_loop_runs/baselines/rad_opd_w0_tau005_step48_math500_tsinghua3090_20261211/download.sha256)

---

## MATH-500 统一结果表

每组都使用 MATH-500 同一份 500 题输入，每题一条，生成上限 8,192 个新 token，温度 `1.0`、top-p `0.7`，按 Math-Verify 判分。训练设置中的 `8K / 4K` 一类标记依次表示教师筛选题池的长度预算和学生训练 rollout 上限。四阈值指训练 `0.10 / 0.20 / 0.30 / 0.40`，推理配置列的 `τ` 是评测阈值。4K、`w=0.25` 的 Step 32 和 Step 48 沿用关闭重复后缀屏蔽的第三轮配置，其余训练组均开启。[第三轮全量与快测](rad_opd_third_attempt.md#math-500-统一结果表)

实际解码轮数及各轮分布均按 decode token 加权，去掉 prefill 采出的首 token。每题 token-loop 计入 prefill 和实际 decode。EOS 三项依次为正常结束题数、这些题的正确率和平均生成长度。截断指达到 8K 生成上限。

生成吞吐取输出新 token 总数除以引擎生成时间。Ragged KV 采用 FP32 vLLM-RLT，累加每批 `rlt_batch_finished.seconds`。固定轮次采用 BF16 官方 vLLM，取 `batch_wall_seconds`。H100 是本机，PRO 5000 是 188 的 RTX PRO 5000 72GB。[Ragged KV 计时](../ep_loop/fastpath/rlt_server.py#L140) · [固定轮次计时](../ep_loop/fastpath/vllm_server.py#L178)

| 权重与训练设置 | 推理配置 | Pass@1 | 平均实际解码轮数（第 1 / 2 / 3 / 4 轮占比 %） | 平均新 token | 平均每题 token-loop | 吞吐（token/s · GPU） | EOS 题数 / 准确率 / 平均 token | 未提取 / 截断 / 复读 | 来源 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 原始 Ouro | Ragged KV `τ=0.10` | 210/500（42.0%） | 1.994（55.6 / 10.6 / 12.5 / 21.3） | 4,715 | 9,863 | 150.3 · H100 | 254 / 81.1% / 2,401 | 239 / 170 / 76 | [汇总][full-ouro010] |
| 原始 Ouro | Ragged KV `τ=0.15` | 203/500（40.6%） | 2.144（50.3 / 10.8 / 13.0 / 25.8） | 4,732 | 10,607 | 142.1 · H100 | 246 / 79.7% / 2,448 | 243 / 146 / 108 | [汇总][full-ouro015] |
| 原始 Ouro | Ragged KV `τ=0.20` | 202/500（40.4%） | 2.308（43.0 / 13.2 / 13.7 / 30.0） | 4,766 | 11,462 | 130.9 · H100 | 234 / 84.6% / 2,457 | 254 / 140 / 126 | [汇总][full-ouro] |
| 原始 Ouro | Ragged KV `τ=0.40` | 421/500（84.2%） | 2.490（0.0 / 54.8 / 41.3 / 3.8） | 2,858 | 7,578 | 118.0 · H100 | 426 / 97.2% / 2,011 | 66 / 69 / 5 | [汇总][full-ouro] |
| 原始 Ouro | Static 2-Loop | 387/500（77.4%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,116 | 6,462 | 1,364.8 · H100 | 407 / 93.6% / 2,162 | 88 / 80 / 13 | [汇总][full-static] |
| 原始 Ouro | Dense 4-Loop | 432/500（86.4%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,741 | 11,424 | 662.6 · H100 | 438 / 97.9% / 2,095 | 58 / 53 / 9 | [汇总][full-dense] |
| Step 32 · 4K / 4K · 四阈值 · `w=0.25` | Ragged KV `τ=0.20` | 338/500（67.6%） | 2.284（38.9 / 17.7 / 19.4 / 23.9） | 3,674 | 8,852 | 130.0 · H100 | 355 / 94.1% / 2,066 | 138 / 127 / 18 | [汇总][full-step32] |
| Step 32 · 4K / 4K · 四阈值 · `w=0.25` | Ragged KV `τ=0.40` | 424/500（84.8%） | 2.691（0.0 / 44.8 / 41.3 / 13.9） | 2,648 | 7,588 | 108.7 · H100 | 438 / 96.6% / 1,972 | 61 / 55 / 7 | [汇总][full-step32] |
| Step 48 · 4K / 4K · 四阈值 · `w=0.25` | Ragged KV `τ=0.10` | 345/500（69.0%） | 2.145（45.3 / 15.3 / 19.2 / 20.3） | 3,488 | 7,946 | 136.5 · H100 | 367 / 94.0% / 2,015 | 128 / 116 / 17 | [汇总][full-step48-010] |
| Step 48 · 4K / 4K · 四阈值 · `w=0.25` | Ragged KV `τ=0.15` | 358/500（71.6%） | 2.247（40.9 / 16.3 / 20.1 / 22.7） | 3,471 | 8,262 | 131.6 · H100 | 377 / 93.9% / 2,116 | 118 / 110 / 13 | [汇总][full-step48-015] |
| Step 48 · 4K / 4K · 四阈值 · `w=0.25` | Ragged KV `τ=0.20` | 353/500（70.6%） | 2.362（34.8 / 19.1 / 21.3 / 24.8） | 3,567 | 8,886 | 126.3 · H100 | 365 / 95.6% / 2,095 | 130 / 118 / 17 | [汇总][full-step48] |
| Step 48 · 4K / 4K · 四阈值 · `w=0.25` | Ragged KV `τ=0.40` | 420/500（84.0%） | 2.749（0.0 / 41.8 / 41.5 / 16.7） | 2,731 | 7,970 | 107.9 · H100 | 426 / 97.4% / 1,934 | 67 / 63 / 11 | [汇总][full-step48] |
| Step 48 · 4K / 4K · 四阈值 · `w=0.25` | Static 2-Loop | 388/500（77.6%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,129 | 6,489 | 1,335.3 · H100 | 403 / 94.0% / 2,073 | 89 / 83 / 14 | [汇总][full-step48-static] |
| Step 48 · 4K / 4K · 四阈值 · `w=0.25` | Dense 4-Loop | 429/500（85.8%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,760 | 11,500 | 652.6 · H100 | 443 / 96.2% / 2,137 | 54 / 52 / 5 | [汇总][full-step48-dense] |
| Step 48 · 4K / 4K · 四阈值 · `w=0` | Ragged KV `τ=0.10` | 354/500（70.8%） | 2.118（45.6 / 15.5 / 20.5 / 18.4） | 3,661 | 8,217 | 125.9 · PRO 5000 | 373 / 93.6% / 2,224 | 122 / 114 / 13 | [汇总][full-w0-4k-010] |
| Step 48 · 4K / 4K · 四阈值 · `w=0` | Ragged KV `τ=0.40` | 424/500（84.8%） | 2.712（0.0 / 42.7 / 43.5 / 13.9） | 2,842 | 8,169 | 100.3 · PRO 5000 | 437 / 96.6% / 2,136 | 59 / 56 / 7 | [汇总][full-w0-4k-040] |
| Step 48 · 4K / 4K · 四阈值 · `w=0` | Static 2-Loop | 389/500（77.8%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,216 | 6,662 | 849.6 · PRO 5000 | 399 / 95.0% / 2,109 | 93 / 89 / 12 | [汇总][full-w0-4k-static] |
| Step 48 · 4K / 4K · 四阈值 · `w=0` | Dense 4-Loop | 441/500（88.2%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,689 | 11,216 | 435.9 · PRO 5000 | 451 / 97.1% / 2,190 | 46 / 42 / 7 | [汇总][full-w0-4k-dense] |
| Step 96 · 8K / 4K · 四阈值 · `w=0` | Ragged KV `τ=0.10` | 371/500（74.2%） | 2.262（36.9 / 19.3 / 24.7 / 19.2） | 3,271 | 7,861 | 129.0 · H100 | 396 / 93.7% / 2,151 | 103 / 90 / 14 | [汇总][full-w0-short8k-96-010] |
| Step 96 · 8K / 4K · 四阈值 · `w=0` | Ragged KV `τ=0.40` | 429/500（85.8%） | 2.871（0.0 / 33.1 / 46.7 / 20.2） | 2,744 | 8,338 | 103.9 · H100 | 440 / 97.0% / 2,101 | 56 / 53 / 7 | [汇总][full-w0-short8k-96-040] |
| Step 96 · 8K / 4K · 四阈值 · `w=0` | Static 2-Loop | 384/500（76.8%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,082 | 6,395 | 1,346.1 · H100 | 403 / 94.3% / 2,042 | 94 / 82 / 15 | [汇总][full-w0-short8k-96-static] |
| Step 96 · 8K / 4K · 四阈值 · `w=0` | Dense 4-Loop | 428/500（85.6%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,714 | 11,319 | 645.8 · H100 | 438 / 96.8% / 2,036 | 57 / 54 / 8 | [汇总][full-w0-short8k-96-dense] |
| Step 96 · 8K / 8K · 四阈值 · `w=0` | Ragged KV `τ=0.10` | 369/500（73.8%） | 2.291（36.1 / 19.0 / 24.6 / 20.3） | 3,282 | 7,983 | 128.7 · H100 | 390 / 94.1% / 2,047 | 101 / 96 / 14 | [汇总][full-w0-8krollout-96-010] |
| Step 96 · 8K / 8K · 四阈值 · `w=0` | Ragged KV `τ=0.40` | 423/500（84.6%） | 2.885（0.0 / 32.7 / 46.2 / 21.1） | 2,850 | 8,685 | 104.4 · H100 | 431 / 97.0% / 2,087 | 61 / 63 / 6 | [汇总][full-w0-8krollout-96-040] |
| Step 96 · 8K / 8K · 四阈值 · `w=0` | Static 2-Loop | 389/500（77.8%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,193 | 6,617 | 1,341.4 · H100 | 407 / 94.6% / 2,199 | 89 / 82 / 11 | [汇总][full-w0-8krollout-96-static] |
| Step 96 · 8K / 8K · 四阈值 · `w=0` | Dense 4-Loop | 429/500（85.8%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,705 | 11,279 | 667.3 · H100 | 445 / 96.2% / 2,109 | 54 / 50 / 5 | [汇总][full-w0-8krollout-96-dense] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0` | Ragged KV `τ=0.05` | 369/500（73.8%） | 2.191（44.6 / 15.0 / 17.2 / 23.2） | 3,429 | 7,976 | — | 385 / 94.5% / 2,179 | 107 / 99 / 16 | [汇总][full-005-w0-005] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0` | Ragged KV `τ=0.10` | 371/500（74.2%） | 2.310（40.1 / 15.4 / 17.9 / 26.6） | 3,382 | 8,277 | 117.2 · PRO 5000 | 390 / 94.9% / 2,150 | 107 / 102 / 8 | [汇总][full-005-w0-10] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0` | Ragged KV `τ=0.20` | 367/500（73.4%） | 2.525（29.9 / 18.8 / 20.2 / 31.1） | 3,429 | 9,122 | 108.1 · PRO 5000 | 380 / 95.3% / 2,170 | 114 / 104 / 16 | [汇总][full-005-w0-20] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0` | Static 2-Loop | 378/500（75.6%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,290 | 6,810 | 845.3 · PRO 5000 | 402 / 93.3% / 2,274 | 94 / 86 / 12 | [汇总][full-005-w0-static2] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0` | Dense 4-Loop | 440/500（88.0%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,658 | 11,094 | 437.5 · PRO 5000 | 450 / 97.1% / 2,148 | 47 / 43 / 7 | [汇总][full-005-w0-dense4] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0.25` | Ragged KV `τ=0.10` | 372/500（74.4%） | 2.323（38.5 / 16.7 / 18.8 / 26.0） | 3,312 | 8,156 | 115.9 · PRO 5000 | 390 / 95.1% / 2,088 | 108 / 97 / 13 | [汇总][full-005-w025-10] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0.25` | Ragged KV `τ=0.20` | 373/500（74.6%） | 2.515（29.5 / 19.2 / 21.5 / 29.7） | 3,326 | 8,828 | 107.7 · PRO 5000 | 388 / 94.3% / 2,109 | 104 / 99 / 13 | [汇总][full-005-w025-20] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0.25` | Static 2-Loop | 371/500（74.2%） | 2.000（0.0 / 100.0 / 0.0 / 0.0） | 3,157 | 6,544 | 857.0 · PRO 5000 | 401 / 91.3% / 2,147 | 100 / 83 / 16 | [汇总][full-005-w025-static2] |
| Step 48 · 8K / 8K · 固定 `τ=0.05` · `w=0.25` | Dense 4-Loop | 437/500（87.4%） | 4.000（0.0 / 0.0 / 0.0 / 100.0） | 2,642 | 11,029 | 435.5 · PRO 5000 | 448 / 96.7% / 2,063 | 48 / 48 / 4 | [汇总][full-005-w025-dense4] |

[full-ouro010]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/ouro_tau010/responses.summary.json
[full-ouro015]: ../ep_loop_runs/baselines/rad_opd_ouro_step48_math500_tau015_20261208/ouro/responses.summary.json
[full-ouro]: ../ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/ragged/responses.summary.json
[full-static]: ../ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/static2/responses.summary.json
[full-dense]: ../ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/dense4/responses.summary.json
[full-step32]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_math500_step32_step48_20261206/step32/responses.summary.json
[full-step48-010]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/step48_tau010/responses.summary.json
[full-step48-015]: ../ep_loop_runs/baselines/rad_opd_ouro_step48_math500_tau015_20261208/step48/responses.summary.json
[full-step48]: ../ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_math500_step32_step48_20261206/step48/responses.summary.json
[full-step48-static]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/step48_static2/responses.summary.json
[full-step48-dense]: ../ep_loop_runs/baselines/rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/step48_dense4/responses.summary.json
[full-w0-4k-010]: ../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/results/ragged_tau_0.10/responses.summary.json
[full-w0-4k-040]: ../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/results/ragged_tau_0.40/responses.summary.json
[full-w0-4k-static]: ../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/results/static2/responses.summary.json
[full-w0-4k-dense]: ../ep_loop_runs/baselines/rad_opd_w0_4k_step48_math500_188_20261209/results/dense4/responses.summary.json
[full-w0-short8k-96-010]: ../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.10/responses.summary.json
[full-w0-short8k-96-040]: ../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.40/responses.summary.json
[full-w0-short8k-96-static]: ../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/evaluation/checkpoints/update_000096/math500/static2/responses.summary.json
[full-w0-short8k-96-dense]: ../ep_loop_runs/baselines/rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/evaluation/checkpoints/update_000096/math500/dense4/responses.summary.json
[full-w0-8krollout-96-010]: ../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.10/responses.summary.json
[full-w0-8krollout-96-040]: ../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.40/responses.summary.json
[full-w0-8krollout-96-static]: ../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/static2/responses.summary.json
[full-w0-8krollout-96-dense]: ../ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/dense4/responses.summary.json
[full-005-w0-005]: ../ep_loop_runs/baselines/rad_opd_w0_tau005_step48_math500_tsinghua3090_20261211/results/responses.summary.json
[full-005-w0-10]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w0/results/ragged_tau_0.10/responses.summary.json
[full-005-w0-20]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w0/results/ragged_tau_0.20/responses.summary.json
[full-005-w0-static2]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w0/results/static2/responses.summary.json
[full-005-w0-dense4]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w0/results/dense4/responses.summary.json
[full-005-w025-10]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w025/results/ragged_tau_0.10/responses.summary.json
[full-005-w025-20]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w025/results/ragged_tau_0.20/responses.summary.json
[full-005-w025-static2]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w025/results/static2/responses.summary.json
[full-005-w025-dense4]: ../ep_loop_runs/baselines/rad_opd_tau005_w0_w025_step48_math500_188_20261210/w025/results/dense4/responses.summary.json
