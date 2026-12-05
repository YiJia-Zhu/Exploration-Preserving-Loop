#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    printf '用法  bash scripts/wait_for_rad_opd_sequential.sh SCREEN_QUEUE_PID\n' >&2
    exit 2
fi

screen_queue_pid=$1
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"

export BASELINE_RUN_ROOT=${BASELINE_RUN_ROOT:-ep_loop_runs/baselines/$(date +%Y%m%d_%H%M%S)_rad_opd_sequential}
mkdir -p -- "$(dirname -- "$BASELINE_RUN_ROOT")"
mkdir -- "$BASELINE_RUN_ROOT"
exec >> "$BASELINE_RUN_ROOT/queue.log" 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$BASELINE_RUN_ROOT/exit_status"' EXIT

dataset=data/rad_opd
publish_status=ep_loop_runs/rad_opd_screening_256/exit_status
printf '%s 等待扩容题库通过核验（PID %s）\n' "$(date -Is)" "$screen_queue_pid"
while [[ ! -s "$publish_status" ]]; do
    if ! kill -0 "$screen_queue_pid" 2>/dev/null && [[ ! -s "$publish_status" ]]; then
        printf '%s 扩容队列已退出，缺少导出状态文件。\n' "$(date -Is)" >&2
        exit 1
    fi
    sleep 15
done

read -r status < "$publish_status"
if [[ $status != 0 ]]; then
    printf '%s 扩容题库导出失败，退出码 %s。\n' "$(date -Is)" "$status" >&2
    exit 1
fi
expected_sha=$(jq -er 'select(.rows == 256 and .retained_original_rows == 128 and .added_rows == 128
    and .unique_normalized_questions == 256
    and .remaining_evaluation_matches == []) | .output_sha256' "$dataset/export_report.json")
if ! printf '%s  %s\n' "$expected_sha" "$dataset/train.jsonl" | sha256sum --check --status; then
    printf '%s 训练题库与导出报告的 SHA-256 不匹配。\n' "$(date -Is)" >&2
    exit 1
fi

printf '%s 256 条题库已通过核验，启动顺序取题的正式 RAD-OPD。\n' "$(date -Is)"
export BASELINE_RAD_OPD_CONFIG=configs/rad_opd_sequential.json
flock "/tmp/ep-loop-gpu${BASELINE_GPU:-0}.lock" bash scripts/baselines.sh RAD-OPD
