# Exploration-Preserving Loop Distillation

当前主方案为 **RAD-OPD**。Ouro-1.4B-Thinking 用原生退出门和 Ragged KV 在策略生成，每道短预算题在四个固定阈值下各生成一条回答。冻结教师在相同前缀上产生跨轮外推目标，学生沿实际退出轨迹可微重放并优化全词表 Reverse KL。退出头参数冻结。[主方案](docs/rad_opd_current_plan.md) · [基础配置](configs/rad_opd.json)

## Python 环境

以下命令在仓库根目录运行，适用于 Linux x86_64。HF 评测使用基础环境。训练还需要下文的 verl 环境，LoopOPD 的生成与评测使用独立的官方 vLLM 环境。

### 基础环境

使用本机的 Python 3.10 和 `venv` 模块创建 `.venv`。主环境使用 PyTorch `2.8.0+cu128` 和 Transformers `4.57.1`。安装 PyTorch 的 cu128 wheel 时会一并安装 CUDA 12.8 运行库。GPU 运行需要宿主机的 NVIDIA 驱动支持 CUDA 12.8。本机验证的组合为 Python 3.10.12、RTX 3090 和驱动 580.178.04。[训练依赖](requirements-stage.txt)

如果项目是迁移过来的，先备份旧 `.venv`，再用目标机器的解释器重建。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
.venv/bin/python -m pip install -r requirements-stage.txt pytest ninja
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

最后一行打印 PyTorch 版本、CUDA 运行库版本和 GPU 可用状态。启动 GPU 训练前，确认最后一项为 `True`。

### 固定轮数 vLLM 推理

`configs/vllm_fixed_*.json` 使用 `ep_loop_envs/vllm026` 中的独立推理环境。本机 H100 安装了官方 vLLM `0.26.0+cu129` 和 PyTorch `2.11.0+cu129`。[本机使用和重建命令](docs/core_environment.md#本机官方-vllm-推理环境)

下面的安装脚本使用 Python 3.12、vLLM `0.26.0`、PyTorch `2.11.0+cu130` 和 FlashInfer `0.6.14`，适用于支持 CUDA 13.0 的 NVIDIA 驱动。JIT 编译需要 GCC/G++。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) · [CUDA 13 推理依赖](requirements-vllm026.txt)

```bash
uv venv --python 3.12 ep_loop_envs/vllm026
UV_BIN=uv bash scripts/install_vllm026.sh
ep_loop_envs/vllm026/bin/python -c 'from importlib.metadata import version; print(version("vllm"), version("flashinfer-python"))'
```

训练和评测入口仍用 `.venv/bin/python` 启动，固定轮数配置会通过 `vllm_python_bin` 启动独立推理进程。

### vLLM-RLT、verl 与 BBH 复现

BBH 复现使用 vLLM-RLT `v0.2.0`，固定到提交 `c08b9d79834bb8b4ff283b15bae2c14c559f6b52`。它与 verl `v0.8.0` 和项目训练依赖统一安装在 `.venv` 中，使用 Python 3.10、PyTorch `2.8.0+cu128`、Triton `3.4.0` 和两者均支持的 NumPy `1.26.4`。[BBH 复现说明](docs/ragged_kv_reproduction.md)

先按[核心环境说明](docs/core_environment.md)准备固定版本源码与兼容链接，然后在已有的 `.venv` 中安装：

```bash
uv pip install --python .venv/bin/python --torch-backend cu128 \
  -r requirements-core.txt -e external/vllm-rlt -e external/verl
.venv/bin/python -m pip check
.venv/bin/python -c 'from ep_loop.fastpath.rlt_actor import verified_release; print(verified_release())'
```

`benchmark-venv` 是指向同一个 `.venv` 的兼容链接。使用 `configs/evaluation_vllm_rlt.json` 评测时，`scripts/evaluate_fastpath.py` 从 `external/vllm-rlt` 加载源码，也用 `.venv/bin/python` 启动。

## 数据和模型

项目从 `data/` 读取实验数据。RAD-OPD 本机试跑直接读 `data/DAPO-Math-17k/data/dapo-math-17k.parquet`。迁移时 `data` 可链接到存放原始数据与 `aime/`、`bbh_frontier/`、`dapo_ablation/` 等实验数据的目录。`models/` 通过 `.gitkeep` 随仓库保留，各模型按目录建立相对软链接。以下命令在项目根目录运行。

```bash
DATA_DIR=../huggingface_datasets/Exploration-Preserving-Loop
MODELS_DIR=../huggingface_models
ln -srT -- "$DATA_DIR" data
ln -srT -- "$MODELS_DIR/Ouro-1.4B-Thinking" models/Ouro-1.4B-Thinking
ln -srT -- "$MODELS_DIR/Ouro-1.4B" models/Ouro-1.4B
```

需要重新下载默认模型时，下载脚本会在相邻的 `huggingface_models/` 下保存固定版本并建立软链接。共享模型盘可通过 `--model-dir` 指定。

```bash
.venv/bin/python scripts/download_pilot_model.py
```

## 训练与自动评测

LoopOPD 和 RAD-OPD 共用单卡 verl FSDP 训练入口。标准 RAD-OPD 实验用 `configs/rad_opd_top16.json`。`configs/rad_opd.json` 与标准实验都读取 1094 道正确性筛选题，试跑配置 `configs/rad_opd_pilot.json` 读取本机原始 DAPO Parquet。[1094 道训练题](data/rad_opd/train.jsonl) · [435 道 4K 短题](data/rad_opd/short_train.jsonl)

```bash
.venv/bin/python scripts/train_stage_distillation.py --config configs/rad_opd_top16.json --check-assets
bash scripts/baselines.sh LoopOPD --screen --dry-run
bash scripts/baselines.sh RAD-OPD --dry-run
bash scripts/baselines.sh RAD-OPD --quick --dry-run
```

全量回归测试还会读取 `models/huginn-0125/` 下的官方 `raven_config_minimal.py` 和 `raven_modeling_minimal.py`。准备好模型源码后运行 `.venv/bin/python -m pytest -q`。[Huginn 固定版本](configs/huginn_math_base.json)

Phase 0 先用非 Thinking Ouro 和 BBH 复现 Ragged KV 图 1(c)，随后在 AIME 2024 上测试原始 Thinking 权重。固定 1／2／4 轮和**原生 Ouro KV** 用官方 vLLM，**Ragged KV** 用 vLLM-RLT `LAST_EXITED`。默认 AIME 配置每条最多生成 32,768 个新 token。[复现方案](docs/ragged_kv_reproduction.md)

```bash
.venv/bin/python scripts/evaluate_stage_distillation.py --config configs/rad_opd.json --phase-zero \
  --data data/aime/aime2024.jsonl --output ep_loop_runs/rad_phase0/responses.jsonl
```

去掉 `--dry-run` 即开始训练。脚本核验最后一步的 `huggingface/` 权重后自动评测 MATH-500，每条最多生成 8,192 个新 token，并保留输入和逐条回答。LoopOPD 训练 16 步，按固定两轮评测全量 500 题，每题生成 4 条。

新训练默认按可用题库的文件顺序取题，每步取连续一批，到池尾后接回开头。续跑沿用 checkpoint 记录的取题方式。`data.prompt_sampling` 也可以显式设为 `uniform_without_replacement_within_batch_independent_across_updates`，用于随机取题对照。

| RAD-OPD 档位 | 训练步数 | 自动评测 | 评测阈值 |
| --- | ---: | --- | --- |
| 正式跑（默认） | 8 | Step 8，每个阈值测全部 500 题，每题生成 4 条 | `0.20 / 0.40` |
| 快测 `--quick` | 2 | Step 2，每个阈值按原顺序取前 30 题，每题生成 1 条，最多生成 8,192 token | `0.20 / 0.40` |

两档均使用教师筛出的 256 道 DAPO 题，根种子为 `42`，训练使用全词表 Reverse KL，top-p 为 `0.7`。两档每步 4 题 × 4 条，每条训练 rollout 上限 4,096 token，从第一步起固定训练阈值 `τ=0.20`。正式档学习率为 `1e-6`，快测为 `1e-5`。评测预算切片按同一条回答的前缀计算。[正式配置](configs/rad_opd_top16.json) · [快测配置](configs/rad_opd_quick.json)

生成默认使用 vLLM 的重复检测口径。输出末尾有 1–64 token 的片段连续重复 8 次即停止，按 `finish_reason=repetition` 记录。正式档和快测档均使用截至停止位置的完整在策略回答，并汇报参与更新的 `loss_tokens`。启用 `rollout.mask_repetitive_suffix` 时，教师打分和学生重放只覆盖重复段之前的前缀。

RAD-OPD 正式档和快测档的学生在线 rollout、学生重放、冻结四轮教师打分和 checkpoint 评测均默认使用 FP32。`optimization.student_mixed_precision` 和 `optimization.mixed_precision` 分别控制学生和教师前向，均取 `"none"` 表示 FP32。在线 rollout 和评测的 vLLM-RLT 权重和 KV 也使用 FP32，评测可用 `--rlt-dtype` 覆盖。LoopOPD 默认使用 FP32 学生前向和 BF16 混合精度教师打分。

```bash
bash scripts/baselines.sh LoopOPD --screen
bash scripts/baselines.sh RAD-OPD
bash scripts/baselines.sh RAD-OPD --quick
```

LoopOPD 训练和筛题直接使用 DAPO 原始的 `Answer:` 提示，最多生成 31,744 个新 token。MATH-500 评测要求把最终答案放入 `\boxed{}`，用 Math-Verify 判定数学等价。两种提示的上限均为 1,024 prompt token。`--screen` 从原始 DAPO Parquet 去重、排除标签冲突后，按种子 `42` 抽取 512 道长度合格的题。每条筛题回答的种子由根种子、题目哈希及样本编号派生。四轮教师每题生成四次，至少两次答对且 EOS 后，再由初始两轮学生生成四次，至少两次 EOS 且可解析出整数答案即可。筛选计划、题池和回答记录写入本次运行的 `screening/`。

RAD-OPD 用 vLLM-RLT 生成并记录退出轨迹。verl 反向前用 `torch.where` 重放各轮有效 KV，梯度沿复用 KV 回传到浅轮。可设置 `algorithm.rad_detach_reused_kv=true` 或 `algorithm.rad_tau.fixed` 做消融。 [训练代码与记录口径](docs/project_structure.md#6-rad-opd-训练实现)

## 历史实验

早期 PyTorch 训练、固定轮对照和首轮 LoopOPD 的设置、结果和代码版本见[首轮实验记录](docs/rad_opd_first_attempt.md)。

固定轮数评测入口为 [evaluate_fastpath.py](scripts/evaluate_fastpath.py)。评估已保存的结果时，可从[评测计划](audit/checkpoint_eval_20261120_004854/plan.json)取得 checkpoint、数据和配置。使用 [vLLM-RLT 配置](configs/evaluation_vllm_rlt.json)可切换到本机的 vLLM-RLT 引擎，每张 GPU 运行一个副本。

历史 EP-D-LoopOPD 十步 checkpoint 的固定两轮 AIME 2024 评测得到 **Avg@16 24.17% · Pass@16 56.67%**。[评测核验](audit/checkpoint_eval_20261120_004854/validation.json) · [历史计时](docs/runtime_timing.md) · [论文与证据索引](ref/README.md)
