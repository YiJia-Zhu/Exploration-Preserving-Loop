#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf '用法  bash scripts/wait_for_rad_opd_ablations.sh FORMAL_RUN_DIR FORMAL_QUEUE_PID\n' >&2
    exit 2
fi

formal_run=$(cd -- "$1" && pwd)
formal_pid=$2
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"

out=${RAD_OPD_ABLATION_RUN_ROOT:-ep_loop_runs/baselines/$(date +%Y%m%d_%H%M%S)_rad_opd_ablations}
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
exec >> "$out/queue.log" 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$out/exit_status"' EXIT

.venv/bin/python -B scripts/prepare_rad_opd_ablations.py --output "$out"
formal_status="$formal_run/exit_status"
printf '%s 等待顺序版正式实验完成（PID %s）\n' "$(date -Is)" "$formal_pid"
while [[ ! -s "$formal_status" ]]; do
    if ! kill -0 "$formal_pid" 2>/dev/null && [[ ! -s "$formal_status" ]]; then
        printf '%s 正式实验队列已退出，缺少退出状态文件。\n' "$(date -Is)" >&2
        exit 1
    fi
    sleep 15
done

read -r status < "$formal_status"
if [[ $status != 0 ]]; then
    printf '%s 正式实验退出码为 %s。\n' "$(date -Is)" "$status" >&2
    exit 1
fi

exec 9>> "/tmp/ep-loop-gpu${BASELINE_GPU:-0}.lock"
flock 9
failed=0
for variant in A B C A+B; do
    printf '%s 启动 %s 快测\n' "$(date -Is)" "$variant"
    # On Linux, PyTorch FileStore treats URL escapes in the output path literally.
    variant_dir="${variant//+/_plus_}"
    if BASELINE_RUN_ROOT="$out/$variant_dir" BASELINE_RAD_OPD_CONFIG="$out/$variant.json" \
        bash scripts/baselines.sh RAD-OPD; then
        printf '%s %s 快测完成\n' "$(date -Is)" "$variant"
    else
        status=$?
        printf '%s %s 快测退出码为 %s\n' "$(date -Is)" "$variant" "$status" >&2
        failed=1
    fi
done
exit "$failed"
