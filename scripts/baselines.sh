#!/usr/bin/env bash
set -euo pipefail

# 按列表顺序训练。在 METHOD_CONFIGS 中登记新方法的配置后，把名称加到 METHODS。
METHODS=(LoopOPD)
declare -A METHOD_CONFIGS=(
    [LoopOPD]=configs/vllm_fixed_endpoint.json
)

# 路径相对于项目根目录，也可以填写绝对路径。
TRAIN_PYTHON=.venv/bin/python
BASELINE_GPU=${BASELINE_GPU:-0}
BASELINE_RUN_ROOT=${BASELINE_RUN_ROOT:-ep_loop_runs/baselines/$(date +%Y%m%d_%H%M%S)}
BASELINE_CUDA_TOOLKIT=${CUDA_HOME:-/usr/local/cuda-12.8}
export BASELINE_VLLM_PYTHON=ep_loop_envs/vllm026/bin/python
export BASELINE_MODEL=models/Ouro-1.4B-Thinking
export BASELINE_MODEL_REVISION=3aaa2224253a92ca45cf2e3d427c360e1ef9c93d
export BASELINE_DATA=data/DAPO-Math-17k/data/dapo-math-17k.parquet
export BASELINE_DATA_ROWS=1791700
export BASELINE_MAX_PROMPT_TOKENS=49152

# 训练和采样。根种子用于抽题，并为每条 rollout 派生采样种子。
export BASELINE_TEACHER_LOOPS=4
export BASELINE_STUDENT_LOOPS=2
export BASELINE_UPDATES=16
export BASELINE_PROMPTS_PER_STEP=4
export BASELINE_ROLLOUTS_PER_PROMPT=4
export BASELINE_MAX_NEW_TOKENS=16384  # 单条回答上限
export BASELINE_TEMPERATURE=1.0
export BASELINE_TOP_P=1.0
export BASELINE_LEARNING_RATE=1e-6
export BASELINE_SEED=42
export BASELINE_GPU_MEMORY_FRACTION=0.80
export BASELINE_MAX_NUM_SEQS=0  # 0 使用引擎默认值

# 保存模型与最新可恢复状态。BASELINE_EVAL_EVERY=0 时只训练。
export BASELINE_SAVE_EVERY=4
export BASELINE_RESUME_EVERY=1
export BASELINE_EVAL_EVERY=0
export BASELINE_EVAL_DATA=ep_loop_runs/aime2024_phase0_20261125_FI3s1w/aime/aime2024.jsonl
export BASELINE_EVAL_SAMPLES=4

dry_run=0
if [[ $# == 1 && $1 == --dry-run ]]; then
    dry_run=1
elif [[ $# != 0 ]]; then
    printf '用法  bash scripts/baselines.sh [--dry-run]\n' >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"
if [[ -x "$BASELINE_CUDA_TOOLKIT/bin/nvcc" ]]; then
    export CUDA_HOME="$BASELINE_CUDA_TOOLKIT"
    export CUDA_PATH="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
if [[ -z "${PYTORCH_ALLOC_CONF:-}${PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi

for method in "${METHODS[@]}"; do
    method_config=${METHOD_CONFIGS[$method]:-}
    if [[ -z "$method_config" ]]; then
        printf '请在 METHOD_CONFIGS 中登记 %s 的配置\n' "$method" >&2
        exit 2
    fi

    config_json=$("$TRAIN_PYTHON" -B - "$method" "$method_config" <<'PY'
import json
import os
from pathlib import Path
import sys

from ep_loop.config import assets_status, load_config, merge, validate_config

method, template = sys.argv[1:]
env = os.environ
prompts = int(env['BASELINE_PROMPTS_PER_STEP'])
rollouts = int(env['BASELINE_ROLLOUTS_PER_PROMPT'])
response_limit = int(env['BASELINE_MAX_NEW_TOKENS'])
teacher_loops = int(env['BASELINE_TEACHER_LOOPS'])
student_loops = int(env['BASELINE_STUDENT_LOOPS'])
config = merge(load_config(template), {
    'run_name': method,
    'seed': int(env['BASELINE_SEED']),
    'model': {
        'path': env['BASELINE_MODEL'],
        'revision': env['BASELINE_MODEL_REVISION'],
    },
    'data': {
        'train_path': env['BASELINE_DATA'],
        'expected_examples': int(env['BASELINE_DATA_ROWS']),
        'max_prompt_tokens': int(env['BASELINE_MAX_PROMPT_TOKENS']),
    },
    'algorithm': {'teacher_max_loops': teacher_loops, 'student_loops': student_loops},
    'optimization': {
        'updates': int(env['BASELINE_UPDATES']),
        'global_batch_size': prompts * rollouts,
        'learning_rate': float(env['BASELINE_LEARNING_RATE']),
    },
    'rollout': {
        'prompts_per_batch': prompts,
        'responses_per_prompt': rollouts,
        'max_new_tokens': response_limit,
        'temperature': float(env['BASELINE_TEMPERATURE']),
        'top_p': float(env['BASELINE_TOP_P']),
    },
    'distillation': {'question_filter': 'all', 'require_eos': False},
    'implementation': {
        'vllm_python_bin': env['BASELINE_VLLM_PYTHON'],
        'vllm_attention_backend': 'FLASHINFER',
        'vllm_memory_fraction': float(env['BASELINE_GPU_MEMORY_FRACTION']),
        'vllm_max_num_seqs': int(env['BASELINE_MAX_NUM_SEQS']),
        'vllm_rollout_ngram': False,
        'checkpoint_layout': 'split',
        'save_every_updates': int(env['BASELINE_SAVE_EVERY']),
        'resume_save_every_updates': int(env['BASELINE_RESUME_EVERY']),
        'save_optimizer': True,
        'write_rollout_records': True,
        'write_rollout_text': True,
    },
    'evaluation': {
        'data_path': env['BASELINE_EVAL_DATA'],
        'expected_examples': 30,
        'student_loops': sorted({student_loops, teacher_loops}),
        'samples_per_problem': int(env['BASELINE_EVAL_SAMPLES']),
        'max_new_tokens': response_limit,
        'every_updates': int(env['BASELINE_EVAL_EVERY']),
    },
})
validate_config(config)
if not os.access(env['BASELINE_VLLM_PYTHON'], os.X_OK):
    sys.exit(f"找不到可执行的 vLLM Python {env['BASELINE_VLLM_PYTHON']}")
assets = assets_status(config, Path.cwd())
if not assets['ready']:
    sys.exit(json.dumps(assets, ensure_ascii=False, indent=2))
print(json.dumps(config, ensure_ascii=False, indent=2))
PY
    )

    output="$BASELINE_RUN_ROOT/$method"
    launch_config="$output/launch_config.json"
    command=("$TRAIN_PYTHON" -u scripts/train_stage_distillation.py
        --config "$launch_config" --output "$output" --device cuda)
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$BASELINE_GPU"
    printf '%q ' "${command[@]}"
    printf '\n'
    if (( dry_run )); then
        printf '%s\n' "$config_json"
        continue
    fi

    mkdir -p -- "$BASELINE_RUN_ROOT"
    mkdir -- "$output"
    printf '%s\n' "$config_json" > "$launch_config"
    CUDA_VISIBLE_DEVICES="$BASELINE_GPU" "${command[@]}"
done
