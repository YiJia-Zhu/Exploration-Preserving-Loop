#!/usr/bin/env bash
set -euo pipefail

mode=${1:---check}
if (( $# > 1 )) || [[ $mode != --check && $mode != --push ]]; then
    printf '用法  bash %s [--check|--push]\n' "${0##*/}" >&2
    exit 2
fi

project_root=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd -- "$project_root"
research_repo=YiJia-Zhu/Exploration-Preserving-Loop
research_remote=$(git remote get-url --push origin)
case "${research_remote%.git}" in
    "https://github.com/$research_repo"|"git@github.com:$research_repo") ;;
    *) printf 'origin 应指向 %s\n' "$research_repo" >&2; exit 1 ;;
esac

research_commit=$(git rev-parse --verify refs/heads/main)
printf '主仓库 main %.12s\n' "$research_commit"

if [[ $mode == --check ]]; then
    python3 scripts/runner_privacy.py --source "$project_root" audit "$research_commit"
    work=$(mktemp -d "${TMPDIR:-/tmp}/ep-loop-publish.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
    python3 scripts/runner_privacy.py --source "$project_root" export "$research_commit" "$work" --list
    exit 0
fi

python3 scripts/runner_privacy.py --source "$project_root" audit "$research_commit"
git push origin "$research_commit:refs/heads/main"
python3 scripts/runner_privacy.py --source "$project_root" publish "$research_commit"
