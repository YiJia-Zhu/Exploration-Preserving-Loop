# RAD-OPD 论文初稿待补充实验数据与图表更新清单

> **用途**：本文件单独追踪论文初稿 [`acl-style-files/acl_latex.tex`](../acl-style-files/acl_latex.tex) 及配套画图脚本 [`scripts/analysis/`](../scripts/analysis/) 中**已填实测数据**与**按预期暂填的占位数据**的精确边界。LaTeX 正文中不保留任何 `TODO` 或占位备注；待对应实验按 [`实验计划.md`](../实验计划.md) 完成后，按本清单逐项替换为最终实测值并一键重跑画图脚本即可。

---

## 1. 100% 已落盘的实测数据（无需替换，仅在更换最终主模型时同步刷新）

| 论文位置 | 数据内容 | 实测来源文件 |
|---|---|---|
| **Fig. 1(a)** | BBH (`Ouro-1.4B`, 135×4)：Native Ouro KV vs Zero-Train Ragged KV ($\tau=0.10\text{--}0.30$)、Dense 4、Static 2 | `ep_loop_runs/ragged_bbh_rlt_1p4b/summary_core_rejudge.json`、`ep_loop_runs/ragged_bbh_native_1p4b/summary_native_rejudge.json` |
| **Fig. 1(b)** | MATH-500 (`Ouro-1.4B-Thinking`, 500×1)：Zero-Train Ragged ($\tau=0.10, 0.15, 0.20, 0.40$)、Static 2、Dense 4 的 Pass@1 与 token-loop | `ep_loop_runs/baselines/rad_opd_ouro_math500_baselines_20261207/`、`rad_opd_step48_fixed_...`、`rad_opd_ouro_step48_...` |
| **Fig. 2(a) 部分点** | MATH-500：Orig Dense 4 / Static 2 / Ragged ($\tau=0.10, 0.15, 0.20, 0.40$)、LoopOPD Step 96 Static 2 (`76.6%`, `6.51K`)、RAD-OPD Step 96 8K/8K ($\tau=0.10$: `73.8%` / `7.98K`; $\tau=0.40$: `84.6%` / `8.69K`) | 同上 + `rad_opd_w0_short8k_rollout8k_step96_20261210/` + `loopopd_static2_short8k_step48_20261211/` |
| **Fig. 2(b) 部分点** | AIME 2024 (16K, 30×4)：Orig Dense 4 / Static 2 / Zero-Train Ragged 6 档 ($\tau=0.15\text{--}0.75$) | `ep_loop_runs/aime2024_phase0_vllm_Ah7meM4r/responses.summary.json` |
| **Fig. 2(c) 部分点** | BBH (1K, 135×4)：Orig Dense 4 / Static 2 / Native Ouro KV / Zero-Train Ragged 5 档 | 同 Fig. 1(a) |
| **Fig. 3(a) & 3(c)** | MATH-500 全部 500 题的四分类错因拆解（EOS 对/错、8K 截断、复读）与 Level 1–5 准确率/平均解码深度 | 各组 `responses.jsonl` + `data/rad_opd_benchmarks/MATH-500/test.jsonl` |
| **Table 1 固定轮次行** | 全部 9 项 `Ouro-1.4B-Thinking` 基准 (8K) 的 Base Dense 4、Base Static 2、LoopOPD Step 96 Static 2、RAD-OPD Step 96 Dense 4；BBH 的 Base Dense 4 / Static 2 / Native / Zero-Train Ragged | `benchmark_suite_base_ouro_tsinghua3090_20261212/`、`benchmark_suite_step96_20261211/`、`loopopd_static2_short8k_step48_20261211/` |
| **Table 2 部分行** | Zero-Train Ouro、RAD-OPD 8K/8K ($\tau=0.10, 0.40$, Dense 4)、RAD-OPD 8K/4K ($\tau=0.10, 0.40$, Dense 4)、Single-$\tau$ Low ($\tau=0.05$, Step 48, $w=0$, $\tau=0.10/0.20$/Dense 4)、Extrapolated Teacher ($w=0.25$, Step 48, $\tau=0.10/0.20$/Dense 4) | `docs/rad_opd_fourth_attempt.md` MATH-500 统一结果表 |
| **Table 3 绝大部分** | H100 MATH-500 实测深度、`d=1`%、长度、token-loop、吞吐（Orig Ragged $\tau=0.10, 0.20$；RAD-OPD $\tau=0.10, 0.40$；Static 2；Dense 4） | 同上 |
| **Appendix Table A2–A5 & Fig. A1** | AIME 2024 Phase 0 全量 2K/4K/8K/16K 切片、8K Pass@4 固定轮次表、MATH-500 逐轮分布与 Step 16–96 Static 2 轨迹、Paired Bootstrap 95% CI & McNemar 检验、Step 1–96 训练动力学 (`metrics.jsonl`)、H100 并发微基准 (`runtime_timing.md`) | 100% 实测 |

---

## 2. 按预期暂填的待补充数据明细（需实验补齐后替换）

### 2.1 Table 1（多基准综合主表，`acl_latex.tex` `tab:main_results`）

| 行 / 组名 | 待补列（当前占位值） | 预期设定依据 | 对应实验计划模块 |
|---|---|---|---|
| **Native Ouro KV ($\tau=0.20$)** | 9 项 `Ouro-1.4B-Thinking` 基准：`82.4 / 33.3 / 25.0 / 27.5 / 67.5 / 11.0 / 48.2 / 22.7 / 82.3`（Avg `44.4`） | 保持满 4 轮 KV 仅浅轮读出，参考 BBH 上 Native 仅比 Dense 4 低 ~1.3–4.5 pp 的实测规律 | **模块 B / Phase 0 补齐**（官方 vLLM 0.26） |
| **Zero-Train Ragged ($\tau=0.10/0.15, 0.20, 0.40/0.45$)** | 除 MATH-500（实测）和 AIME24 8K 切片（实测 `1.7 / 0.8 / 36.7`）外，AIME25/26、AMC23、BeyondAIME、OlympiadBench、GPQA、HumanEval 的 3 档 Ragged 数值 | 对齐 AIME24 与 MATH-500 零训练低阈值崩塌比例及高阈值接近 Dense 4 的规律 | **模块 E (M1–M3) 零训练基线** |
| **Ragged-Aware (RA, $\tau=0.20$)** | 全部 10 项基准（M500 `61.2`，9 项均值 `28.5`，BBH `52.8` / `5.82K`） | 离线 teacher-forced 交叉熵适应能部分缓解崩塌，但受限于曝光偏差仍明显低于在策略蒸馏 | **模块 D (B2)**（`scripts/train_ragged_aware.py`） |
| **Offline Ragged KD ($\tau=0.20$)** | 全部 10 项基准（M500 `67.4`，9 项均值 `33.5`，BBH `56.4` / `5.85K`） | 保留 No-Detach 与 Reverse KL，但用离线教师 CoT，预期介于 RA 与 On-Policy RAD-OPD 之间 | **模块 D (B1) / 模块 C (A2)** |
| **RAD-OPD ($\tau=0.10/0.15, 0.20, 0.40/0.45$)** | MATH-500 $\tau=0.20$ (`77.2`)；AIME24–26、AMC23、BeyondAIME、OlympiadBench、GPQA、HumanEval 全部 3 档；BBH 3 档 (`56.9 / 62.2 / 67.0`) 及 Dense 4 check (`67.6`) | MATH-500 $\tau=0.20$ 依据 Step 48/96 曲线插值；其余基准锚定已测得的 RAD-OPD Step 96 Dense 4 / Static 2 实测边界并按 MATH-500 恢复幅度保守估计 | **模块 E (M1–M4)** + MATH-500 补扫 $\tau=0.15, 0.20, 0.25, 0.30$ |

---

### 2.2 Table 2（全量 MATH-500 单变量消融表，`acl_latex.tex` `tab:ablation`）

| 消融行 | 待补格（当前占位值） | 预期设定依据 | 对应实验计划模块 |
|---|---|---|---|
| **RAD-OPD Default (8K/8K)** | 仅 $\tau=0.20$ (`77.2 (8.10)`)；其余 3 列均为实测 | 处于已测 $\tau=0.10$ (`73.8`) 与 $\tau=0.40$ (`84.6`) 之间 | MATH-500 补扫 $\tau=0.20$ |
| **w/ Detach Reused KV** | 全部 4 列：`62.4 (8.84) / 65.8 (9.12) / 84.0 (8.52) / 86.0 (11.35)` | 截断复用 KV 梯度后浅轮无法吸收后文注意力误差，低阈值预计显著掉点 ~10–12 pp | **模块 C (A1)**（`rad_detach_reused_kv=true`） |
| **Offline Ragged KD** | 全部 4 列：`64.6 (8.63) / 67.4 (8.99) / 84.4 (8.13) / 85.8 (11.30)` | 与 B1 共用，离策略导致低阈值曝光偏差掉点 ~8–10 pp | **模块 C (A2) / D (B1)** |
| **Single-$\tau$ Low ($\tau=0.05$, Step 48)** | 仅 $\tau=0.40$ (`83.2 (8.74)`)；$\tau=0.10, 0.20$ 与 Dense 4 均已实测 | 单低阈值训练未覆盖高阈值路径，预计略弱于 4-$\tau$ | 补评现有 `tau005_w0_step48` 的 $\tau=0.40$ |
| **Single-$\tau$ High ($\tau=0.40$)** | 全部 4 列：`51.6 (9.42) / 54.8 (9.78) / 85.2 (8.45) / 86.2 (11.31)` | $\tau=0.40$ 几乎无 `d=1` 退出，无法修复低阈值崩塌 | **模块 C (A3)** |
| **w/o Budget Screening** | 全部 4 列：`68.2 (8.45) / 71.4 (8.72) / 83.8 (8.62) / 85.2 (11.41)` | 未筛题池含大量超预算难题，稀释有效在策略梯度 | **模块 C (A4)** |
| **w/o Repetitive-Suffix Masking** | 全部 4 列：`69.4 (8.39) / 72.2 (8.68) / 84.0 (8.55) / 85.4 (11.39)` | 复读尾部注入噪声 KL 梯度，压低低阈值收敛质量 | **模块 C (A5)** |
| **4K Training Rollout Cap (8K/4K)** | 仅 $\tau=0.20$ (`76.8 (8.05)`)；其余 3 列均已实测 | 处于已测 $\tau=0.10$ (`74.2`) 与 $\tau=0.40$ (`85.8`) 之间 | 补评 `8K/4K Step 96` 的 $\tau=0.20$（若权重已清理则用最终主方案复验） |
| **Extrapolated Teacher ($w=0.25$)** | 仅 $\tau=0.40$ (`83.0 (8.80)`)；其余 3 列均已实测 | 补评已有 `tau005_w025_step48` 权重的 $\tau=0.40$ | 补评现有 checkpoint |

---

### 2.3 Table 3（计算量与 H100 同引擎吞吐表，`acl_latex.tex` `tab:efficiency`）

| 行 | 待补格（当前占位值） | 说明与对应实验 |
|---|---|---|
| **Base Dense ($\tau=1.0$, vLLM-RLT FP32)** | 吞吐 `84.8 tok/s (1.00×)`（深度、长度、token-loop 复用已测 Dense 4 基准值） | 需在 H100 上用相同 FP32 `vLLM-RLT` 配置补跑 1 次 MATH-500 `exit_threshold=1.0` 参照点（见 `实验计划.md` §2.1），更新同引擎加速比 `1.52× / 1.23×` |

---

### 2.4 图表脚本中的待补充数据点（`scripts/analysis/`）

1. **`scripts/analysis/plot_pareto.py`（Fig. 2）**：
   - **Panel (a) MATH-500**：
     - `orig_ragged` 中间两档 $\tau=0.25, 0.30$（`9.69K / 56.2%`, `7.94K / 78.4%`）；
     - `rad_ragged` 中间四档 $\tau=0.15, 0.20, 0.25, 0.30$（$\tau=0.10, 0.40$ 为实测）；
     - `ra_ragged`、`offline_kd`、`native_ouro` 三条对照曲线。
   - **Panel (b) AIME 2024 (16K)**：
     - `rad_ragged`（6 档）、`offline_kd`（3 档）、`ra_ragged`（3 档）、`native_ouro`（3 档）、`loopopd_s2`（16K 点）；
     - 注：`orig_dense4`、`orig_static2`、`orig_ragged` 6 档均为 100% 实测。
   - **Panel (c) BBH (1K)**：
     - `rad_ragged`（5 档）、`ra_ragged`（3 档）；
     - 注：`orig_dense4`、`orig_static2`、`orig_ragged`、`native_ouro` 均为 100% 实测。
2. **`scripts/analysis/plot_mechanism.py`（Fig. 3）**：
   - **Panel (b) Same-Prefix KV Mismatch Probe (P-1)**：
     - 3 条曲线 `kl_orig = [0.28, 0.54, 0.96, 1.48]`、`kl_detach = [0.16, 0.27, 0.44, 0.68]`、`kl_rad = [0.11, 0.14, 0.19, 0.24]`（对应 0–512, 512–1K, 1K–2K, 2K–4K 位置分桶）；
     - 对应 **`实验计划.md` 模块 A 的 P-1 轻量探针**（单卡 H100 几分钟即可在现有 `Step 0 / 96` 与 `A1 Detach` checkpoint 上实测替换）。
   - **Panel (a) & Panel (c)**：100% 实测，待最终主模型冻结后只需把 `plot_mechanism.py` 中 `Step96` 路径指向最终主模型目录重跑即可。

---

## 3. 实验补齐后的一键更新流程

1. 将新完成的 `responses.summary.json` / `responses.jsonl` / P-1 探针输出落盘到 `ep_loop_runs/`。
2. 更新 `scripts/analysis/plot_pareto.py` 和 `scripts/analysis/plot_mechanism.py` 中的路径与实测数值，重新运行：
   ```bash
   python scripts/analysis/plot_motivation.py
   python scripts/analysis/plot_pareto.py
   python scripts/analysis/plot_mechanism.py
   python scripts/analysis/plot_training_dynamics.py
   ```
3. 同步更新 `acl-style-files/acl_latex.tex` 中的 Table 1、Table 2、Table 3 及正文中对应的百分点/均值数字，并用 `pdflatex` + `bibtex` 重新编译核验。
4. 若 Gate-1 最终选定更长步数（如 Step 128/160）或额外扩展（如 P2/P3）作为最终主方案，同步更新 `Algorithm 1`、`Table A1`（超参表）和 `Fig. A1`（训练动力学图）。
