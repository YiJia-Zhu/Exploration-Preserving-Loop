"""Regenerate the long-run MATH sweep and nine-benchmark report from verified samples."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.diagnose_plain import paired
from scripts.analysis.report_plain import measurements, difference, method, REPS, SEED
from scripts.analysis.score_plain_bench import read, rows, save, summarize
from scripts.evaluate_benchmark_suite import DEFAULT_BENCHMARKS, FOUR_SAMPLES, DATASETS, file_digest
from scripts.analysis.prepare_plain_bench import WEIGHTS
from ep_loop.reproducibility import sample_seed

WORK = ROOT / 'ep_loop_runs/plainbench_20261217'
LONG = ROOT / 'ep_loop_runs/plain128_20261216'
STEPS = (0, 1, 16, 32, 48, 64, 80, 96, 112, 128)
MODES = ('f4', 'f2', 'r10', 'r40')
NAMES = ('MATH-500', *DEFAULT_BENCHMARKS)
TITLES = dict(zip(NAMES, ('MATH', 'A24', 'A25', 'A26', 'AMC23', 'Beyond', 'GPQA', 'Olymp.', 'HE')))
FIELDS = ('id', 'sample', 'seed', 'prompt_sha256', 'prompt_tokens')


def tag(step):
    return 'base' if not step else f's{step}'


def manifest(folder):
    hashes = {}
    for line in (folder/'manifest.sha256').read_text().splitlines():
        sha, name = line.split()
        assert name == Path(name).name and file_digest(folder/name) == sha
        hashes[name] = sha
    assert {'answers.jsonl', 'runtime.jsonl'} <= hashes.keys()
    return hashes


def verified(folder, benchmark, weight, mode, base=False):
    summary = read(folder/'summary.json')
    hashes = manifest(folder)
    if not base:
        assert file_digest(folder/'summary.json') == read(folder/'accepted.json')['summary_sha256']
    assert file_digest(folder/'scores.jsonl') == summary['scores_sha256']
    if benchmark == 'MATH-500':
        assert summary['suite'] == 'math' and hashes['answers.jsonl'] == summary['sha256']
    else:
        assert summary['suite'] == benchmark and summary['manifest'] == hashes
    assert (summary['label'], summary['mode']) == (weight, mode)
    return summary


def math_group(work, step, mode):
    label = tag(step)
    folder = (LONG if step in (0, 128) else work/'long')/'eval'/label/'math'/mode
    summary = verified(folder, 'MATH-500', label, mode, step == 0)
    cfg = read(folder/'settings.json')
    assert cfg['data_sha256'] == file_digest(LONG/'data/math.jsonl')
    assert cfg['cap'] == 8192 and cfg['samples'] == 1 and cfg['mode'] == mode
    if step:
        sha = work/f'release/long_update_{step:06d}.sha256'
        known = {name: digest for digest, name in (s.split() for s in sha.read_text().splitlines())}
        assert all(known[k] == v for k,v in cfg['model_hashes'].items())
        checks = read(folder/'verifier_check.json')
        assert checks['correct'] == round(summary['p1']*500) and checks['n'] == 500
    else:
        reuse = read(LONG/'eval/reused.json')[f'eval/base/math/{mode}']
        assert reuse['sha256'] == summary['sha256'] and reuse['scores'] == summary['scores_sha256']
    gpu = {r['gpu']['uuid'] for r in rows(folder/'runtime.jsonl')}
    assert gpu == {read_first_gpu(LONG/'eval/base/math/f4/runtime.jsonl')}
    records = rows(folder/'scores.jsonl')
    raw = {r['id']:r for r in rows(folder/'answers.jsonl')}
    assert len(raw) == len(records) == 500
    for r in records:
        item = raw[r['id']]
        assert r['sample'] == item['sample'] == 0 and item['seed'] == r['seed']
        assert item['executed_token_loops'] == r['cost'] and len(item['token_ids']) == r['length']
        r.update(prompt_sha256=item['prompt_sha256'], prompt_tokens=item['prompt_tokens'])
    out = summarize(records, 1)
    assert all(out[k] == summary[k] for k in out if k != 'correct')
    return records, ['H100']


def read_first_gpu(path):
    with path.open() as stream:
        return json.loads(stream.readline())['gpu']['uuid']


def identity_function(text):
    """Recognize only literal single-variable identities for a separate sensitivity check."""
    s = re.sub(r'\s+', '', str(text)).strip('$')
    m = re.fullmatch(r'([a-z])\(([a-z])\)=\2', s)
    return m[1] if m and m[1] != m[2] else None


def identity_sensitivity(group):
    """Recompute the affected comparisons without changing the official scores."""
    rescored, edits = {}, {}
    for key, (records, hosts) in group.items():
        cases = [r['id'] for r in records if not r['correct'] and identity_function(r['target'])
                 and identity_function(r['parsed']) == identity_function(r['target'])]
        if cases:
            edits[key] = cases
        rescored[key] = ([dict(r, correct=True) if r['id'] in cases else r for r in records], hosts)
    if not edits:
        return {}
    return dict(changes=edits, groups=compare_group(rescored, 'OlympiadBench'))


def audit_scores(chunk, summary, questions, prompts, ns):
    # Scores follow the frozen input order even when the backend finishes out of order.
    expected = [(p, i) for p in prompts for i in range(ns)]
    alerts = {(a['id'], a['sample']): a['warnings'] for a in summary['warnings']}
    cases = []
    for r, (p, i) in zip(chunk, expected, strict=True):
        q = questions[p['id']]
        assert q['benchmark'] == summary['suite']
        assert (r['id'], r['sample']) == (q['id'], i)
        assert r['prompt_sha256'] == p['prompt_sha256']
        assert r['seed'] == sample_seed(42, p['prompt_sha256'], i)
        r.update(task=q['benchmark'], target=q['answer'])
        warning = alerts.pop((r['id'], i), [])
        identity = identity_function(q['answer']) if r['task'] == 'OlympiadBench' else None
        match = bool(identity and not r['correct'] and identity_function(r['parsed']) == identity)
        if warning or match:
            cases.append(dict(id=r['id'], sample=i, parsed=r['parsed'], target=r['target'],
                              correct=r['correct'], identity_missed=match, warnings=warning))
    assert not alerts
    return cases


def suite_group(work, plan, state, questions, review, name, label, mode):
    result, hosts = [], []
    for key, job in plan['jobs'].items():
        b = plan['blocks'][job['block']]
        if (b['benchmark'],job['weight'],job['mode']) != (name,label,mode):
            continue
        folder = work/'raw'/key
        if not (folder/'accepted.json').exists():
            return None
        assert state[key]['state'] == 'returned' and state[key]['count'] == job['answers']
        summary = verified(folder, name, label, mode)
        chunk = rows(folder/'scores.jsonl')
        assert len(chunk) == job['answers']
        assert all(summary[k] == v for k,v in summarize(chunk,b['samples']).items())
        prompts = work/'input'/(job['block']+'.jsonl')
        assert file_digest(prompts) == b['sha256']
        review[key] = audit_scores(chunk, summary, questions, rows(prompts), b['samples'])
        result.extend(chunk)
        hosts.append(state[key]['host'])
    return result, sorted(set(hosts))


def matrix(records, ns):
    assert len(records) % ns == 0
    values = []
    for i in range(0,len(records),ns):
        q = records[i:i+ns]
        assert len({r['id'] for r in q}) == 1
        assert [r['sample'] for r in q] == list(range(ns))
        n = sum(r['correct'] for r in q)
        values.append([100*n/ns,100*(n>0),sum(r['decode'] for r in q),
                       sum(r['length']-1 for r in q),sum(r['cost'] for r in q)/ns])
    return np.asarray(values, dtype=float)


def compare_group(data, name):
    ns = 4 if name in FOUR_SAMPLES else 1
    n = DATASETS[name][1]
    rng = np.random.default_rng(SEED)
    weights = np.ones((REPS+1,n),dtype=float)
    weights[1:] = rng.multinomial(n,np.full(n,1/n),size=REPS)
    reference, summaries, values, samples = None, {}, {}, {}
    for key,(records,hosts) in data.items():
        records.sort(key=lambda r:(r['id'],r['sample']))
        assert len(records) == n*ns and len({r['id'] for r in records}) == n
        keys = [tuple(r[f] for f in FIELDS) for r in records]
        if reference is None:
            reference = keys
        assert keys == reference, (key,name)
        samples[key] = records
        values[key] = measurements(weights,matrix(records,ns))
        s = summarize(records, ns)
        for metric, vals in values[key].items():
            if s[metric] is not None:
                assert np.isclose(vals[0],s[metric]*(100 if metric.startswith('p') else 1))
        summaries[key] = dict(**s, hosts=hosts)
        if name == 'HumanEval':
            summaries[key]['test_results'] = dict(Counter(r['result'] for r in records))
    for key,s in summaries.items():
        if key.startswith('base/'):
            continue
        mode = key.split('/')[1]
        same = 'base/'+mode
        for other,field in ((same,'vs_base'), ('base/f4','vs_four')):
            if other not in values:
                continue
            s[field] = difference(values[key],values[other],'math' if ns==1 else 'suite')
        if same in samples:
            s['paired'] = paired(samples[same],samples[key])
            assert s['paired']['net'] == s['correct']-summaries[same]['correct']
    return summaries


def compile_results(work=WORK, complete=True):
    plan, state = read(work/'plan.json'), read(work/'state.json')
    assert set(plan['jobs']) == set(state) and len(state) == 80
    assert plan['questions_sha256'] == file_digest(work/'suite/questions.jsonl')
    source = rows(work/'suite/questions.jsonl')
    questions = dict(zip(plan['ids'], source, strict=True))
    assert len(source) == len(set(plan['ids'].values())) == 1266
    assert all(q['id'] == plan['ids'][k] for k,q in questions.items())
    review, sensitivity = {}, {}
    assert read(LONG/'train/summary.json')['completed_updates'] == 128
    assert sorted(int(p.name[7:]) for p in (LONG/'train/checkpoints').glob('update_*')) == list(STEPS[1:])
    math = {}
    for step in STEPS:
        for mode in MODES:
            key = tag(step)+'/'+mode
            if step in (0,128) or (work/'long/eval'/tag(step)/'math'/mode/'accepted.json').exists():
                math[key] = math_group(work,step,mode)
    sweep = compare_group(math,'MATH-500')
    suites = {'MATH-500': {k:v for k,v in sweep.items() if k.split('/')[0] in WEIGHTS}}
    for name in DEFAULT_BENCHMARKS:
        group = {}
        for label in WEIGHTS:
            for mode in MODES:
                value = suite_group(work,plan,state,questions,review,name,label,mode)
                if value:
                    group[label+'/'+mode] = value
        suites[name] = compare_group(group,name) if group else {}
        if name == 'OlympiadBench' and len(group) == 8:
            sensitivity = identity_sensitivity(group)
    n_sweep = sum(g['answers'] for g in sweep.values())
    n_bench = sum(g['answers'] for groups in suites.values() for g in groups.values())
    if complete:
        assert set(review) == set(state)
        assert len(sweep) == 40 and all(len(g)==8 for g in suites.values())
        assert n_sweep == 20000 and n_bench == 17248
        assert sum(v['count'] for v in state.values()) == 13248
        assert n_bench+n_sweep-8000 == 29248
    return dict(sweep=sweep,suites=suites,math_answers=n_sweep,benchmark_answers=n_bench,
                score_review=review, identity_sensitivity=sensitivity,
                paired_replicates=REPS,seed=SEED)


def fmt_ci(arr,digits=2):
    return f'{arr[0]:+.{digits}f} [{arr[1]:+.{digits}f}, {arr[2]:+.{digits}f}]'


def main_table(result):
    out = ['| 权重与推理方式 | '+' | '.join(TITLES.values())+' |', '|---|'+'---:|'*9]
    for label in WEIGHTS:
        for mode in MODES:
            key = label+'/'+mode
            nums = [f"{result['suites'][n][key]['p1']*100:.1f}" for n in NAMES]
            out.append('| '+('Ouro' if label=='base' else 'RAD')+' '+method(mode)+' | '+' | '.join(nums)+' |')
    return out


def sweep_table(result):
    out = ['| 训练步 | '+' | '.join(map(method,MODES))+' |','|---|---:|---:|---:|---:|']
    for step in STEPS:
        line = ['原始' if not step else str(step)]
        for mode in MODES:
            s = result['sweep'][tag(step)+'/'+mode]
            line.append(f"{s['p1']:.1%} / {s['depth']:.3f} / {s['cost']:,.0f}")
        out.append('| '+' | '.join(line)+' |')
    return out


def detail_tables(result):
    text = []
    for name,groups in result['suites'].items():
        text.extend([f'### 非 Thinking · {name}', '',
                     '| 权重和推理方式 | 答对 / 回答 | P@1 | P@4 | 轮数 | token-loop | 生成长度 | 截断 | 复读 | 未提取 | 机器 |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
        for label in WEIGHTS:
            for mode in MODES:
                v = groups[label+'/'+mode]
                p4 = f"{v['p4']:.2%}" if v['p4'] is not None else '—'
                head = ('Ouro' if label=='base' else 'RAD')+' '+method(mode)
                text.append(f"| {head} | {v['correct']}/{v['answers']} | {v['p1']:.2%} | {p4} | {v['depth']:.3f} | "
                            f"{v['cost']:,.1f} | {v['length']:,.1f} | {v['finishes'].get('length',0)} | "
                            f"{v['finishes'].get('repetition',0)} | {v['missing']} | {', '.join(v['hosts'])} |")
        text.extend(['','| 同设置 RAD 减 Ouro | ΔP@1，百分点 | Δ轮数 | Δtoken-loop | 错转对 / 对转错 |',
                     '|---|---:|---:|---:|---:|'])
        for mode in MODES:
            s = groups['s128/'+mode]
            diff, p = s['vs_base'],s['paired']
            text.append(f"| {method(mode)} | {fmt_ci(diff['p1'])} | {fmt_ci(diff['depth'],3)} | "
                        f"{fmt_ci(diff['cost'],1)} | {p['wins']} / {p['losses']} |")
        text.append('')
    return text


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    args = ap.parse_args()
    data = compile_results(complete=not args.partial)
    save(WORK/('preview.json' if args.partial else 'verified.json'),data)
    if not args.partial:
        for name,func in [('table',main_table),('steps',sweep_table),('details',detail_tables)]:
            save(WORK/(name+'.md'),'\n'.join(func(data))+'\n')
    print(len(data['sweep']),data['math_answers'],data['benchmark_answers'])
