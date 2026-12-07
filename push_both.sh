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
runner_repo=YiJia-Zhu/Exploration-Preserving-Loop-runner
research_remote=$(git remote get-url --push origin)
case "${research_remote%.git}" in
    "https://github.com/$research_repo"|"git@github.com:$research_repo") ;;
    *) printf 'origin 应指向 %s\n' "$research_repo" >&2; exit 1 ;;
esac

research_commit=$(git rev-parse --verify refs/heads/main)
printf '主仓库 main %.12s\n' "$research_commit"
work=$(mktemp -d "${TMPDIR:-/tmp}/ep-loop-publish.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
snapshot="$work/snapshot"
mkdir -- "$snapshot"

python3 - "$research_commit" "$snapshot" "$mode" <<'PY'
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

commit, destination, mode = sys.argv[1:]
root = Path(destination)
runtime_assets = {
    '.gitignore', 'models/.gitkeep', 'pytest.ini',
    'requirements-core.txt', 'requirements-pilot.txt',
    'requirements-stage.txt', 'requirements-vllm026.txt',
    'data/rad_opd/LICENSE', 'data/rad_opd/train.jsonl', 'data/rad_opd/short_train.jsonl',
    'data/bbh_frontier/eval.jsonl', 'data/bbh_frontier/manifest.json',
    'ep_loop/fastpath/vendor/LICENSE.txt',
}
research_scripts = {
    'benchmark_dynamic_cache.py', 'benchmark_runtime.py', 'benchmark_runtime_replay.py',
    'expand_rad_opd_data.py', 'prepare_rad_opd_ablations.py', 'run_runtime_gpu_suite.sh',
    'validate_dynamic_student.py', 'validate_fastpath_long_context.py', 'validate_package.py',
    'validate_proposal_sync.py', 'validate_stage_implementation.py', 'verify_pilot.py',
    'wait_for_rad_opd_ablations.sh', 'wait_for_rad_opd_sequential.sh',
}


def include(name):
    if name in runtime_assets:
        return True
    path = PurePosixPath(name)
    directory, *_ = path.parts
    if directory in {'ep_loop', 'tests'} and path.suffix == '.py':
        return True
    if directory == 'configs':
        return path.suffix == '.json'
    return (path.parent == PurePosixPath('scripts') and path.suffix in {'.py', '.sh'}
            and path.name not in research_scripts)


files = []
for entry in subprocess.check_output(['git', 'ls-tree', '-r', '-z', commit]).split(b'\0'):
    if not entry:
        continue
    metadata, raw_name = entry.split(b'\t', 1)
    name = raw_name.decode()
    if include(name):
        if metadata.split()[0] not in {b'100644', b'100755'}:
            raise SystemExit(f'运行仓库只导出普通文件 {name}')
        files.append(name)

if not files:
    raise SystemExit('运行仓库的导出清单为空')
archive = subprocess.check_output(['git', 'archive', '--format=tar', commit, '--', *files])
subprocess.run(['tar', '-xf', '-', '-C', str(root)], input=archive, check=True)
exported = {path.relative_to(root).as_posix() for path in root.rglob('*') if not path.is_dir()}
if exported != set(files):
    raise SystemExit('运行仓库的导出文件与白名单不一致')

credential = re.compile(
    rb'-----BEGIN (?:OPENSSH|RSA|EC|DSA|ENCRYPTED) PRIVATE KEY-----'
    rb'|gh[pours]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}'
)
for name in files:
    path = root / name
    if path.is_symlink() or credential.search(path.read_bytes()):
        raise SystemExit(f'运行仓库含需要检查的文件 {name}')

print(f'运行仓库快照共 {len(files)} 个文件')
if mode == '--check':
    print(*files, sep='\n')
PY

if [[ $mode == --check ]]; then
    exit 0
fi

if [[ $(gh repo view "$runner_repo" --json isPrivate --jq .isPrivate) != true ]]; then
    printf '同步前请将 %s 设为 Private，并使用有访问权限的 gh 登录。\n' "$runner_repo" >&2
    exit 1
fi

checkout="$work/runner"
git clone --quiet --no-tags "https://github.com/$runner_repo.git" "$checkout"
if git -C "$checkout" show-ref --verify --quiet refs/remotes/origin/main; then
    git -C "$checkout" switch --quiet -C main origin/main
elif git -C "$checkout" rev-parse --verify --quiet HEAD >/dev/null; then
    printf '已有内容的运行仓库需要 main 分支。\n' >&2
    exit 1
else
    git -C "$checkout" symbolic-ref HEAD refs/heads/main
fi

git -C "$checkout" rm -r --quiet --ignore-unmatch -- .
cp -a -- "$snapshot/." "$checkout/"
git -C "$checkout" add --force --all -- .
if git -C "$checkout" diff --cached --quiet; then
    printf '运行仓库快照无变更。\n'
else
    git -C "$checkout" diff --cached --stat
    git -C "$checkout" -c user.name="$(git config user.name)" \
        -c user.email="$(git config user.email)" commit -m 'Update runner'
fi

git push origin "$research_commit:refs/heads/main"
git -C "$checkout" push origin HEAD:refs/heads/main
