"""Pair new MATH baselines with RAD-OPD and compare BBH execution modes by threshold."""
import json
import numpy as np

from depth_pairs import compare, metrics
from paper_data import PAPER, ROOT, RUNS, digest, math_rows, questions, read, require
from report_plain import draws

WORK = RUNS / 'fig1_20261216'
GROUPS = ('mf3', 'm05', 'm50', 'm70', 'm90')


def paired_baseline(summary, group, reference):
    rows = {}
    point = summary['points'][group]
    require(point['questions'] == point['completions'] == 500, group)
    for k, meta in summary['shards'].items():
        if not k.startswith(group + '_'):
            continue
        path = WORK / 'scores' / (k + '.json')
        require(digest(path) == meta['score_sha256'], k)
        records = read(path)['rows']
        require(len(records) == meta['count'], k)
        for item in records:
            key = item['id']
            require(key in reference and key not in rows and item['sample'] == 0, group, key)
            require(reference[key]['sampling_seed'] == item['seed'], group, key)
            rows[key] = [int(item['correct']), item['decode'], item['length'] - 1, item['cost']]
    require(rows.keys() == reference.keys(), group)
    values = np.asarray([rows[k] for k in reference])
    np.testing.assert_allclose(metrics(values.sum(axis=0), 500),
                               [100 * point['p_at_1'], point['depth'], point['cost']])
    return values


def analyze(groups=GROUPS):
    audit = read(PAPER / 'audit.json')['math']
    summary = read(WORK / 'summary.json')
    results = {}
    for mode in ('tau_0.10', 'tau_0.40'):
        meta = audit['step128_' + mode]
        rows = math_rows(ROOT / meta['path'], mode)
        require(list(rows) == list(questions()) and len(rows) == 500, mode)
        values = np.asarray([[int(r['correct']), sum(r['actual_execution_depths'][1:]),
                              r['response_tokens'] - 1, r['executed_token_loops']] for r in rows.values()])
        np.testing.assert_allclose(metrics(values.sum(axis=0), 500),
                                   [meta['correct'] / 5, meta['depth'], meta['cost']])
        results[mode] = {g: compare(values, paired_baseline(summary, g, rows)) for g in groups}
    return results


def table(results):
    def interval(row, digits):
        return f"{row[0]:+,.{digits}f} [{row[1]:+,.{digits}f}, {row[2]:+,.{digits}f}]"

    lines = ['| 学生阈值 | 原始对照 | 错转对 / 对转错 | ΔP@1，百分点 | Δ解码轮数 | Δtoken-loop / 题 |',
             '|---|---|---:|---:|---:|---:|']
    for mode, group in results.items():
        for g, r in group.items():
            name = '固定三轮' if g == 'mf3' else f'Ragged KV {int(g[1:])/100:.2f}'
            p, d, c = r['delta']
            lines.append(f"| {mode[4:]} | {name} | {r['gains']} / {r['losses']} | "
                         f"{interval(p, 1)} | {interval(d, 3)} | {interval(c, 1)} |")
    return '\n'.join(lines)


def bbh_pairs():
    summary = read(WORK / 'summary.json')
    questions = [json.loads(line) for line in (ROOT/'data/bbh_frontier/eval.jsonl').read_text().splitlines()]
    weights = draws([q['task'] for q in questions], 'bbh')
    keys = [(q['id'], i) for q in questions for i in range(4)]
    require(len(set(keys)) == len(keys) == 540, 'BBH question coverage')
    result = {}
    for threshold in ('05', '40', '50', '70', '90'):
        groups = []
        for prefix in ('bn', 'br'):
            name = prefix + threshold
            shard = name + '_0_135'
            path = WORK / 'scores' / (shard + '.json')
            require(digest(path) == summary['shards'][shard]['score_sha256'], name)
            rows = read(path)['rows']
            data = {(r['id'], r['sample']): r for r in rows}
            require(len(rows) == 540 and set(data) == set(keys), name)
            require(sum(r['correct'] for r in rows) == summary['points'][name]['correct'], name)
            groups.append([data[k] for k in keys])
        native, ragged = groups
        require(all(a['seed'] == b['seed'] for a, b in zip(native, ragged, strict=True)), threshold)
        changes = np.array([int(b['correct']) - int(a['correct']) for a, b in zip(native, ragged, strict=True)])
        # Preserve all four samples of a question in each task-stratified draw.
        delta = weights @ changes.reshape(135, 4).sum(axis=1) * (100 / 540)
        lo, hi = np.quantile(delta[1:], [.025, .975])
        result[threshold] = dict(p1=[float(delta[0]), float(lo), float(hi)],
                                 gains=int(sum(changes > 0)), losses=int(sum(changes < 0)))
    return result


if __name__ == '__main__':
    results = analyze()
    (WORK / 'paired_math.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (WORK / 'paired_math.md').write_text(table(results) + '\n')
    (WORK / 'paired_bbh.json').write_text(json.dumps(bbh_pairs(), indent=2, allow_nan=False) + '\n')
