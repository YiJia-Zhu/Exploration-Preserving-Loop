# Runner 仓库隐私脱敏与双向转换说明

本文档仅保存在主研究仓库（`Exploration-Preserving-Loop`），**绝不会**导出到远端 `runner` 仓库。用于在不可信远端 GPU 服务器运行最小脱敏代码的同时，在本机方便排查、对照、转换命令与还原结果目录。

## 1. 设计原则

1. **最小运行集**：`runner` 仓库只导出 12 个可执行入口及其可达的 42 个核心模块、4 份 `requirements-*.txt` 与 `LICENSE.txt`（加 `.gitignore` 共 60 个文件）。所有 `docs/`、`tests/`、`configs/`、`data/`、`papers/`、`audit/`、分析脚本和未被引用的研究模块均不推送。
2. **代码与产物全链路脱敏**：
   - 包名、模块文件名、脚本文件名全部替换为中性名称；
   - 研究相关函数名、类名、常量、RPC 方法、环境变量、锁文件名、CLI 方法代号全部重命名；
   - 自动剥离 Python 注释、docstring、`requirements-*.txt` 注释与 Shell 注释（消除论文号、出处与中文说明）；
   - **所有输出保存目录与文件名**（checkpoint、step 日志、rollout、events/console、评测输出、benchmark 模式子目录）全部中性化；
   - 导出后强制执行正则隐私审计 + `ast.parse` + `bash -n` + 内部导入闭环校验。
3. **权重与配置结构兼容**：HuggingFace / verl 的 `.safetensors`、`.pt` 权重与优化器格式保持不变，从远端拉回的 checkpoint 可直接在本机主仓库加载评测。

---

## 2. 转换工具入口

- 主仓库脚本：[scripts/runner_privacy.py](../scripts/runner_privacy.py)
- 外部兼容入口：`/mnt/8T/xgr/zhuyijia/Exploration-Preserving-Loop-runner-tools/runner_snapshot.py`（两者逻辑保持同步）
- 双端推送脚本：[push_both.sh](../push_both.sh)（内部已切换为调用 `scripts/runner_privacy.py`）

### 常用命令

```bash
# 1. 本地检查并审计当前 HEAD 的最小脱敏快照（不推远端）
python3 scripts/runner_privacy.py audit HEAD

# 2. 导出脱敏快照到指定空目录查看
mkdir -p /tmp/runner_preview
python3 scripts/runner_privacy.py export HEAD /tmp/runner_preview --list

# 3. 导出全部双向映射表（支持 --json）
python3 scripts/runner_privacy.py names

# 4. 将主仓库配置脱敏（展开 extends、移除 paper、匿名化 run_name 与数据/环境路径）
python3 scripts/runner_privacy.py sanitize-config configs/rad_opd.json /tmp/cfg_m1.json --run-name exp_m1

# 5. 正向转换命令（主仓库 -> 远端 runner）
echo "python scripts/train_stage_distillation.py --config configs/rad_opd.json" | python3 scripts/runner_privacy.py translate

# 6. 反向还原远端日志 / Traceback（远端 runner -> 主仓库可读名称）
cat remote_error.log | python3 scripts/runner_privacy.py translate --reverse

# 7. 将从 188 拉回的匿名结果目录还原为主仓库可读目录与文件名（大权重默认软链、零拷贝）
python3 scripts/runner_privacy.py restore-run /path/to/remote_run_dir /path/to/local_readable_dir

# 8. 同时校验或推送主仓库与 runner 仓库
bash push_both.sh --check
bash push_both.sh --push
```

---

## 3. 核心双向对照表

### 3.1 包名与目录

| 主仓库 | Runner 仓库 |
|---|---|
| `ep_loop/` | `rtcore/` |
| `ep_loop/fastpath/` | `rtcore/engine/` |
| `ep_loop_envs/vllm026` | `runtime_envs/vllm026`（可用 `RT_VLLM_ENV` 覆盖） |
| `audit/vllm_rlt_v020_release_20261120_144351` | `runtime_envs/rlt_release`（可用 `RT_RLT_RELEASE` 覆盖） |
| `ep_loop_runs/baselines/` | `runs/batch_` |

### 3.2 入口脚本

| 主仓库脚本 | Runner 脚本 |
|---|---|
| `scripts/baselines.sh` | `scripts/run_jobs.sh` |
| `scripts/train_stage_distillation.py` | `scripts/run_train.py` |
| `scripts/train_ragged_aware.py` | `scripts/run_train_m3.py` |
| `scripts/train_rltt.py` | `scripts/run_train_m4.py` |
| `scripts/evaluate_stage_distillation.py` | `scripts/run_eval.py` |
| `scripts/evaluate_plain.py` | `scripts/run_plain.py` |
| `scripts/evaluate_paired_blocks.py` | `scripts/run_blocks.py` |
| `scripts/evaluate_fastpath.py` | `scripts/run_eval_fast.py` |
| `scripts/evaluate_benchmark_suite.py` | `scripts/run_bench.py` |
| `scripts/screen_rad_opd_candidates.py` | `scripts/run_filter_m1.py` |
| `scripts/screen_loopopd_data.py` | `scripts/run_filter_m2.py` |
| `scripts/install_vllm026.sh` | `scripts/setup_serve_env.sh` |

### 3.3 核心模块文件

| 主仓库模块 | Runner 模块 |
|---|---|
| `ep_loop/config.py` | `rtcore/cfg.py` |
| `ep_loop/checkpointing.py` | `rtcore/ckpt_io.py` |
| `ep_loop/execution.py` | `rtcore/dispatch.py` |
| `ep_loop/ragged.py` | `rtcore/route_kv.py` |
| `ep_loop/ragged_aware.py` | `rtcore/alt_obj.py` |
| `ep_loop/rltt.py` | `rtcore/pg_obj.py` |
| `ep_loop/ouro.py` | `rtcore/base_arch.py` |
| `ep_loop/huginn.py` | `rtcore/alt_arch.py` |
| `ep_loop/backends.py` | `rtcore/models.py` |
| `ep_loop/data.py` | `rtcore/dataset.py` |
| `ep_loop/evaluation_data.py` | `rtcore/eval_io.py` |
| `ep_loop/inference.py` | `rtcore/decode.py` |
| `ep_loop/cache.py` | `rtcore/kv_buf.py` |
| `ep_loop/observability.py` | `rtcore/telemetry.py` |
| `ep_loop/reproducibility.py` | `rtcore/seeds.py` |
| `ep_loop/repetition.py` | `rtcore/dup_guard.py` |
| `ep_loop/selection.py` | `rtcore/schedule.py` |
| `ep_loop/teacher_screening.py` | `rtcore/filter_io.py` |
| `ep_loop/gpu_resources.py` | `rtcore/gpu_info.py` |
| `ep_loop/cpu_runtime.py` | `rtcore/cpu_env.py` |
| `ep_loop/hf_rollout.py` | `rtcore/hf_gen.py` |
| `ep_loop/fastpath/verl_training.py` | `rtcore/engine/train_m12.py` |
| `ep_loop/fastpath/ra_training.py` | `rtcore/engine/train_m3.py` |
| `ep_loop/fastpath/rltt_training.py` | `rtcore/engine/train_m4.py` |
| `ep_loop/fastpath/rlt_actor.py` | `rtcore/engine/dyn_rpc.py` |
| `ep_loop/fastpath/entropy_exit.py` | `rtcore/engine/score_gate.py` |
| `ep_loop/fastpath/rlt_rollout.py` | `rtcore/engine/dyn_gen.py` |
| `ep_loop/fastpath/rlt_server.py` | `rtcore/engine/dyn_srv.py` |
| `ep_loop/fastpath/actor.py` | `rtcore/engine/worker_rpc.py` |
| `ep_loop/fastpath/vllm_server.py` | `rtcore/engine/serve_srv.py` |
| `ep_loop/fastpath/vllm_worker.py` | `rtcore/engine/serve_ext.py` |
| `ep_loop/fastpath/vllm_ouro.py` | `rtcore/engine/serve_arch_v1.py` |
| `ep_loop/fastpath/vllm_ouro_v026.py` | `rtcore/engine/serve_arch_v2.py` |
| `ep_loop/fastpath/checkpoints.py` | `rtcore/engine/ckpt_mgr.py` |
| `ep_loop/fastpath/evaluation.py` | `rtcore/engine/periodic_eval.py` |
| `ep_loop/fastpath/rollout.py` | `rtcore/engine/gen_batch.py` |
| `ep_loop/fastpath/inference.py` | `rtcore/engine/fast_decode.py` |
| `ep_loop/fastpath/parallel.py` | `rtcore/engine/sharding.py` |
| `ep_loop/fastpath/readout.py` | `rtcore/engine/head_sel.py` |
| `ep_loop/fastpath/residency.py` | `rtcore/engine/offload.py` |
| `ep_loop/fastpath/speculation.py` | `rtcore/engine/draft_cfg.py` |

### 3.4 输出保存目录与文件名

| 主仓库产物名 | Runner 产物名 | 用途 |
|---|---|---|
| `RAD-OPD` / `LoopOPD` / `RA` / `RLTT` | `m1` / `m2` / `m3` / `m4` | 方法子目录与 CLI 名称 |
| `checkpoints/update_XXXXXX` | `ckpts/step_XXXXXX` | Checkpoint 目录 |
| `checkpoint.complete.json` | `ckpt.done.json` | Checkpoint 完成标记 |
| `run_config.json` | `ckpt_cfg.json` | Checkpoint 绑定配置 |
| `sampling_state.pt` | `rng_state.pt` | RNG / GradScaler 状态 |
| `training_state.pt` | `opt_state.pt` | 优化器恢复状态 |
| `launch_config.json` | `cfg_in.json` | 启动配置 |
| `resolved_config.json` | `cfg_resolved.json` | 展开后的最终配置 |
| `screen_config.json` | `cfg_filter.json` | 筛选启动配置 |
| `data_report.json` | `data_meta.json` | 数据集摘要 |
| `metrics.jsonl` | `step_log.jsonl` | 每步训练指标 |
| `summary.json` | `run_summary.json` | 训练/筛选总摘要 |
| `rollouts_rank0.jsonl` | `samples_r0.jsonl` | 每步采样记录 |
| `events_rank0.jsonl` | `trace_r0.jsonl` | 结构化阶段事件 |
| `console_rank0.log` | `stdout_r0.log` | 控制台镜像日志 |
| `rlt_rollout.log` | `dyn_gen.log` | 动态推理引擎日志 |
| `.rlt_weights-*` | `.tmp_w-*` | 临时权重快照目录 |
| `evaluation/` | `eval_out/` | 评测输出根目录 |
| `responses.jsonl` / `scores.jsonl` | `pred.jsonl` / `grade.jsonl` | 评测响应与判分 |
| `questions.jsonl` / `input_manifest.json` | `items.jsonl` / `items_meta.json` | 题目快照与清单 |
| `settings.json` / `server_command.json` | `eval_cfg.json` / `srv_cmd.json` | 评测参数与引擎命令 |
| `.summary.json` / `.events.jsonl` / `.console.log` | `.agg.json` / `.trace.jsonl` / `.stdout.log` | 评测摘要与事件日志 |
| `static2` / `ragged` / `dense4` | `p1` / `p2` / `p3` | `run_bench.py` 模式与输出子目录 |
| `Dense 4-Loop` / `Static N-Loop` / `原生 Ouro KV` / `Ragged KV` | `grp_d4` / `grp_sN` / `base-kv` / `dyn-kv` | 评测分组标签 |
| `teacher_responses.jsonl` / `short_train_8k.jsonl` / `short_train.jsonl` | `ref_pred.jsonl` / `pool_8k.jsonl` / `pool_4k.jsonl` | 筛选输出与题池文件 |

### 3.5 主要类、函数、环境变量与配置值

| 主仓库符号 | Runner 符号 |
|---|---|
| `OuroOPDEngine` / `OuroRAEngine` / `OuroRLTTEngine` | `TrainerEngineM12` / `TrainerEngineM3` / `TrainerEngineM4` |
| `opd_forward` / `ra_forward` / `rltt_forward` | `step_forward_m12` / `step_forward_m3` / `step_forward_m4` |
| `validate_rad_opd` / `validate_ra_config` / `validate_rltt_config` | `check_cfg_m1` / `check_cfg_m3` / `check_cfg_m4` |
| `RaggedKVCache` / `ReplayRoundKV` / `replay_trace` / `rollout_trace` | `DynRouteCache` / `StepRouteKV` / `run_route_replay` / `run_route_decode` |
| `RltActor` / `VllmActor` / `OuroWorkerExtension` | `DynWorkerClient` / `ServeWorkerClient` / `ServeWorkerExt` |
| `EPLoopOuroForCausalLM` / `OuroBackend` | `RtCustomCausalLM` / `ModelAdapter` |
| `generate_rlt_rollouts` / `sample_training_threshold` | `collect_dyn_rollouts` / `resolve_step_tau` |
| `reverse_kl` / `student_topk_reverse_kl` / `rad_pass_metrics` | `rkl_loss` / `topk_rkl_loss` / `pass_k_metrics` |
| `hf_rad_opd` / `hf_ragged_aware` / `hf_rltt` | `hf_m1` / `hf_m3` / `hf_m4` |
| `EP_LOOP_CHECKPOINT_WRITE_LOCK` / `EP_LOOP_STAGE_TIMESTAMPS` | `RT_CKPT_LOCK` / `RT_STAGE_TS` |
| `BASELINE_GPU` / `BASELINE_RUN_ROOT` / `BASELINE_RAD_OPD_CONFIG` | `JOB_GPU` / `JOB_OUT_ROOT` / `JOB_CFG_M1` |
| `RUNNER_MODEL_ROOT`（兼容） | `RT_MODEL_ROOT` / `RUNNER_MODEL_ROOT` |

完整映射以 `python3 scripts/runner_privacy.py names --json` 输出为准。

---

## 4. 远端服务器（188）运行与恢复规范

1. 在远端目录（如 `/home/zhenning/data/running/baselines_v1`）下保持中性软链，避免改动已有 Python venv 内部 shebang：
   - `runtime_envs/vllm026 -> ../ep_loop_envs/vllm026`
   - `runtime_envs/rlt_release -> ../audit/vllm_rlt_v020_release_20261120_144351`
2. 数据与配置文件使用脱敏路径：`data/pools/pool_8k.jsonl`、`data/benchmarks/`、`runs/<exp_id>/cfg_in.json`（用 `sanitize-config` 生成，无 `paper` 字段）。
3. 排查远端报错时，直接将日志片段通过管道喂给反向翻译器：
   ```bash
   ssh -i ../id_rsa zhenning@129.211.14.188 "tail -n 100 /home/zhenning/data/running/baselines_v1/runs/<exp>/logs/<job>.out" \
     | python3 scripts/runner_privacy.py translate --reverse
   ```
4. 将远端运行结果同步回本机后，用 `restore-run` 生成主仓库可读视图再进行分析或画图：
   ```bash
   python3 scripts/runner_privacy.py restore-run ~/downloads/exp_20261210_m1 ep_loop_runs/restored_exp_20261210
   ```
