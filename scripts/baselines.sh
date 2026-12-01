#!/usr/bin/env bash
set -euo pipefail

# 按命令行给出的顺序训练，每个方法完成后评测其最终权重。
declare -A METHOD_CONFIGS=(
    [LoopOPD]=configs/loopopd.json
    [RAD-OPD]=configs/rad_opd_top16.json
)

# 路径相对于项目根目录，也可以填写绝对路径。
TRAIN_PYTHON=.venv/bin/python
BASELINE_GPU=${BASELINE_GPU:-0}
BASELINE_RUN_ROOT=${BASELINE_RUN_ROOT:-ep_loop_runs/baselines/$(date +%Y%m%d_%H%M%S)}
BASELINE_CUDA_TOOLKIT=${CUDA_HOME:-/usr/local/cuda-12.8}

methods=()
dry_run=0
screen=0
quick=0
for arg in "$@"; do
    case "$arg" in
        LoopOPD|RAD-OPD) methods+=("$arg") ;;
        --dry-run) dry_run=1 ;;
        --screen) screen=1 ;;
        --quick) quick=1 ;;
        *)
            printf '用法  bash scripts/baselines.sh [LoopOPD] [RAD-OPD] [--screen] [--quick] [--dry-run]\n' >&2
            exit 2 ;;
    esac
done
if (( ${#methods[@]} == 0 )); then
    if (( quick )); then
        methods=(RAD-OPD)
    else
        methods=(LoopOPD)
    fi
fi
if (( screen )) && [[ " ${methods[*]} " != *" LoopOPD "* ]]; then
    printf '%s\n' '--screen 仅用于 LoopOPD' >&2
    exit 2
fi
if (( quick )) && [[ " ${methods[*]} " != *" RAD-OPD "* ]]; then
    printf '%s\n' '--quick 仅用于 RAD-OPD' >&2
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

for method in "${methods[@]}"; do
    screen_method=0
    quick_method=0
    if (( screen )) && [[ $method == LoopOPD ]]; then
        screen_method=1
    fi
    if (( quick )) && [[ $method == RAD-OPD ]]; then
        quick_method=1
    fi

    config_json=$("$TRAIN_PYTHON" -B - "${METHOD_CONFIGS[$method]}" "$screen_method" "$quick_method" <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

from ep_loop.config import assets_status, load_config, validate_training_config
from ep_loop.evaluation_data import load_evaluation_records

template, screen, quick = sys.argv[1:]
config = load_config(template)
data, rollout, opt, evaluation, implementation = (
    config[key] for key in ('data', 'rollout', 'optimization', 'evaluation', 'implementation')
)
for name, section, key in (
    ('BASELINE_UPDATES', opt, 'updates'),
    ('BASELINE_PROMPTS_PER_STEP', rollout, 'prompts_per_batch'),
    ('BASELINE_ROLLOUTS_PER_PROMPT', rollout, 'responses_per_prompt'),
):
    if name in os.environ:
        section[key] = int(os.environ[name])
if quick == '1':
    opt['updates'] = 2
    evaluation['max_questions'] = 4
opt['global_batch_size'] = rollout['prompts_per_batch'] * rollout['responses_per_prompt']
if 'BASELINE_MAX_NEW_TOKENS' in os.environ:
    limit = int(os.environ['BASELINE_MAX_NEW_TOKENS'])
    rollout['max_new_tokens'] = evaluation['max_new_tokens'] = limit
    if 'budget_slices' in evaluation:
        evaluation['budget_slices'] = [cap for cap in evaluation['budget_slices'] if cap < limit] + [limit]
if screen == '1' and (candidates := os.environ.get('BASELINE_SCREEN_CANDIDATES')):
    data.update(train_path=candidates, expected_examples=None)
    if Path(data['train_path']).suffix != '.jsonl':
        sys.exit('筛选候选必须是 DAPO JSONL')
validate_training_config(config)
if importlib.util.find_spec('verl') is None:
    sys.exit('找不到 verl，请使用项目的 .venv')
if implementation['rollout_backend'] == 'vllm' and not os.access(implementation['vllm_python_bin'], os.X_OK):
    sys.exit(f"找不到可执行的 vLLM Python {implementation['vllm_python_bin']}")
assets = assets_status(config, Path.cwd())
if not assets['ready']:
    sys.exit(json.dumps(assets, ensure_ascii=False, indent=2))
load_evaluation_records(Path(evaluation['data_path']), evaluation['expected_examples'], evaluation['suite'],
                        max_questions=evaluation.get('max_questions'))
print(json.dumps(config, ensure_ascii=False, indent=2))
PY
    )

    output="$BASELINE_RUN_ROOT/$method"
    launch_config="$output/launch_config.json"
    read -r updates eval_data < <("$TRAIN_PYTHON" -B -c \
        'import json, sys; c = json.load(sys.stdin); print(c["optimization"]["updates"], c["evaluation"]["data_path"])' \
        <<< "$config_json")
    update_dir=$(printf 'update_%06d' "$updates")
    checkpoint_dir="$output/checkpoints/$update_dir"
    checkpoint="$checkpoint_dir/huggingface"
    if (( screen_method )); then
        screen_config="$output/screen_config.json"
        screen_command=("$TRAIN_PYTHON" -u scripts/screen_loopopd_data.py --config "$screen_config"
            --output "$output/screening" --train-config "$launch_config" --gpu "$BASELINE_GPU")
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$BASELINE_GPU"
        printf '%q ' "${screen_command[@]}"
        printf '\n'
    fi
    eval_output="$output/evaluation/aime2024/responses.jsonl"
    train_command=("$TRAIN_PYTHON" -u scripts/train_stage_distillation.py
        --config "$launch_config" --output "$output" --device cuda)
    eval_command=("$TRAIN_PYTHON" -u)
    if [[ $method == LoopOPD ]]; then
        eval_command+=(scripts/evaluate_fastpath.py --backend vllm --gpus "$BASELINE_GPU")
    else
        eval_command+=(scripts/evaluate_stage_distillation.py --vllm-rlt --write-token-ids)
    fi
    eval_command+=(--config "$output/resolved_config.json" --checkpoint "$checkpoint" --data "$eval_data" --output "$eval_output")
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$BASELINE_GPU"
    printf '%q ' "${train_command[@]}"
    printf '\n'
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$BASELINE_GPU"
    printf '%q ' "${eval_command[@]}"
    printf '\n'
    if (( dry_run )); then
        printf '%s\n' "$config_json"
        continue
    fi

    mkdir -p -- "$BASELINE_RUN_ROOT"
    mkdir -- "$output"
    if (( screen_method )); then
        printf '%s\n' "$config_json" > "$screen_config"
        CUDA_VISIBLE_DEVICES="$BASELINE_GPU" "${screen_command[@]}"
    else
        printf '%s\n' "$config_json" > "$launch_config"
    fi
    CUDA_VISIBLE_DEVICES="$BASELINE_GPU" "${train_command[@]}"
    "$TRAIN_PYTHON" -B - "$output" "$checkpoint_dir" "$checkpoint" "$updates" <<'PY'
import json
from pathlib import Path
import sys

output, checkpoint_dir, checkpoint = map(Path, sys.argv[1:4])
updates = int(sys.argv[4])
summary = json.loads((output / 'summary.json').read_text())
marker = json.loads((checkpoint_dir / 'checkpoint.complete.json').read_text())
if (summary['status'] != 'completed' or summary['completed_updates'] != updates
        or marker['completed_updates'] != updates or marker['training_backend'] != 'verl'
        or not marker['exported_model']):
    sys.exit(f'训练尚未完整保存到第 {updates} 步')
index = checkpoint / 'model.safetensors.index.json'
shards = set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {'model.safetensors'}
if not all((checkpoint / shard).is_file() and (checkpoint / shard).stat().st_size for shard in shards):
    sys.exit(f'最终权重文件不完整 {checkpoint}')
PY
    CUDA_VISIBLE_DEVICES="$BASELINE_GPU" "${eval_command[@]}"
    "$TRAIN_PYTHON" -B - "${eval_output%.jsonl}.summary.json" <<'PY'
import json
from pathlib import Path
import sys

for group, result in json.loads(Path(sys.argv[1]).read_text())['results'].items():
    print(f"AIME 2024 {group} Pass@1 {result['avg_at_4']:.2%} | Pass@4 {result['pass_at_4']:.2%}")
PY
done
