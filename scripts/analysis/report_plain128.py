"""Rebuild non-Thinking Step 128 comparisons from paired, locally checked responses."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.report_plain import (WORK as FIRST, SUITES, FULL_MODES, read_group,
                                           draws, measurements, difference, fmt, strongest, method)
from scripts.analysis.diagnose_plain import paired

WORK = ROOT / 'ep_loop_runs/plain128_20261216'
MODES = ('f4', 'f2', 'r10', 'r40')
SUITE_NAMES = ('math', 'bbh')


def read(path):
    return json.loads(path.read_bytes())


def scores(folder):
    rows = map(json.loads, (folder/'scores.jsonl').read_bytes().splitlines())
    return sorted(rows, key=lambda r: (r['id'], r['sample']))


def checked_metrics(folder, order, weights):
    summary, keys, _, features = read_group(folder)
    assert order == keys, folder
    values = measurements(weights, features)
    for k, arr in values.items():
        if summary[k] is not None:
            assert np.isclose(arr[0], summary[k] * (100 if k.startswith('p') else 1)), (folder, k)
    return summary, values


def analyze(work=WORK, student='s128'):
    out = {}
    for suite in SUITE_NAMES:
        _, keys, tasks, _ = read_group(work/'eval/base'/suite/'f4')
        weights = draws(tasks, suite)
        baseline, original = {}, {}
        for m in FULL_MODES:
            src = work if m in MODES else FIRST
            original[m], baseline[m] = checked_metrics(src/'eval/base'/suite/m, keys, weights)
        for m in MODES:
            folder = work/'eval'/student/suite/m
            if student == 's128':
                marker = folder/'accepted.json'
                if not marker.exists():
                    continue
                assert read(marker)['summary_sha256'] == hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest()
            s, values = checked_metrics(folder, keys, weights)
            prev, earlier = checked_metrics(FIRST/'eval/s48'/suite/m, keys, weights)
            assert (s['label'], s['mode'], s['suite']) == (student, m, suite)
            row = dict(student=s, base=original[m], step48=prev,
                       vs_base=difference(values, baseline[m], suite),
                       vs_48=difference(values, earlier, suite),
                       vs_four=difference(values, baseline['f4'], suite),
                       paired=paired(scores(work/'eval/base'/suite/m), scores(folder)))
            assert row['paired']['net'] == round(s['answers'] * row['vs_base']['p1'][0]/100)
            for metric in ('depth', 'cost'):
                best = strongest(baseline, values, metric)
                row[metric] = dict(mode=best, delta=difference(values, baseline[best], suite) if best else None)
            out[f'{suite}/{m}'] = row
    return out


def main_table(out):
    n = len(out)
    if n < 8:
        return [f'学生正式评测已验收 {n}/8 组。[逐组进度](docs/实验数据.md#非-thinking-step-128-评测)']
    lines = ['### 原始权重与 Step 128', '',
             '| 权重与推理方式 | MATH-500 P@1 | 轮数 | token-loop | BBH P@1 | BBH P@4 | 轮数 | token-loop |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, label in (('base', '原始'), ('student', 'Step 128')):
        for m in MODES:
            a, b = (out[f'{s}/{m}'][key] for s in SUITE_NAMES)
            lines.append(f"| {label} {method(m)} | {a['p1']:.1%} | {a['depth']:.3f} | {a['cost']:,.0f} | "
                         f"{b['p1']:.2%} | {b['p4']:.2%} | {b['depth']:.3f} | {b['cost']:,.0f} |")
    return lines


def detail_table(out):
    n = sum(r['student']['answers'] for r in out.values())
    lines = [f'新增学生回答已验收 {n:,}/4,160 条，共 {len(out)}/8 组。'
             f'[逐组数据与配对区间](../ep_loop_runs/{WORK.name}/eval/comparison.json)']
    if not out:
        return lines
    lines += ['', '| 基准 | Step 128 推理方式 | 正确条数 | P@1 | P@4 | 轮数 | token-loop / 条 | 新 token / 条 | 截断 | 复读停止 | 未提取 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, r in out.items():
        s = r['student']
        n = s['answers']
        p4 = f"{s['p4']:.2%}" if s['p4'] is not None else '—'
        lines.append(f"| {SUITES[s['suite']]} | [{method(s['mode'])}](../ep_loop_runs/{WORK.name}/eval/s128/{key}/) "
                     f"| {round(s['p1']*n)}/{n} | {s['p1']:.2%} | {p4} | {s['depth']:.3f} | {s['cost']:,.1f} "
                     f"| {s['length']:,.1f} | {s['finishes'].get('length', 0)} | {s['finishes'].get('repetition', 0)} | {s['missing']} |")
    lines += ['', '下表给出 Step 128 减同设置原始权重的配对差，末列改为减同设置 Step 48。'
              'P@1 的差以百分点计。每题的所有样本一起重采样，BBH 在 27 个任务内分层。种子 42、10,000 次重采样，'
              '方括号为单项 95% 区间，未校正多重比较。两次学生训练各自从初始权重出发。', '',
              '| 基准与设置 | ΔP@1 | Δ轮数 | Δtoken-loop / 条 | 相对 Step 48 的 ΔP@1 |',
              '|---|---:|---:|---:|---:|']
    for key, r in out.items():
        s, d = r['student'], r['vs_base']
        lines.append(f"| {SUITES[s['suite']]} {method(s['mode'])} | {fmt(d['p1'], 2)} | "
                     f"{fmt(d['depth'], 3)} | {fmt(d['cost'], 1)} | {fmt(r['vs_48']['p1'], 2)} |")
    lines += ['', '下表按两个预算分别选原始模型在预算内实测 P@1 最高的设置。'
              '候选为固定两轮、四轮与 0.10、0.20、0.30、0.40。0.20 和 0.30 复用首轮数据，其中 MATH-500 的 0.30 来自 3090。'
              '不插值，未测到可比点时以空缺表示。差值为学生减选中的基线，属于探索性比较。', '',
              '| 基准与学生设置 | 轮数预算内最佳原始设置 | ΔP@1 | 整题算量预算内最佳原始设置 | ΔP@1 |',
              '|---|---|---:|---|---:|']
    for r in out.values():
        s = r['student']
        cells = [f"{SUITES[s['suite']]} {method(s['mode'])}"]
        for metric in ('depth','cost'):
            v = r[metric]
            cells += [method(v['mode']), fmt(v['delta']['p1'], 2)] if v['mode'] else ['—', '—']
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'MATH-500 逐题配对如下。“双方均提取”对应两份输出都能解析出答案的题目。'
              '按输出划分的子集只用于诊断，主表始终以全部 500 题计分。', '',
              '| 推理方式 | 错转对 | 对转错 | 净增 | 双方均提取题数 | 其中净增 | 至少一侧未提取的净增 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in out.values():
        if r['student']['suite'] == 'math':
            d = r['paired']
            lines.append(f"| {method(r['student']['mode'])} | {d['wins']} | {d['losses']} | {d['net']:+d} "
                         f"| {d['both_parsed']} | {d['net_both_parsed']:+d} | {d['net_remaining']:+d} |")
    return lines


def replace_section(path, key, lines):
    s = path.read_text()
    a, b = [f'<!-- plain128-{key}:{k} -->' for k in ('start', 'end')]
    assert s.count(a) == s.count(b) == 1
    content = s.split(a)[0] + a + '\n' + '\n'.join(lines) + '\n' + b + s.split(b)[1]
    if content != s:
        tmp = path.with_suffix('.student.tmp')
        tmp.write_text(content)
        assert path.read_text() == s
        tmp.replace(path)


def report(write=False, require_all=False):
    data = analyze()
    n = sum(r['student']['answers'] for r in data.values())
    if require_all:
        assert n == 4160 and len(data) == 8
    print('Step 128 groups', len(data), 'answers', n)
    if write:
        path = WORK/'eval/comparison.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
        tmp.replace(path)
        replace_section(ROOT/'docs/实验数据.md', 'eval', detail_table(data))
        rows = main_table(data)
        replace_section(ROOT/'Ouro-1.4B非Thinking实验计划.md', 'main', rows)
        if len(data) == 8:
            replace_section(ROOT/'实验计划.md', 'brief', rows[2:])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    report(args.write, args.require_all)
