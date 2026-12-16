"""Score verified Figure 1 shards locally. Publish a point only at full coverage."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ep_loop.evaluation_data import evaluation_verifier, load_evaluation_records, rad_pass_metrics
from ep_loop.fastpath.rlt_actor import RLT_COMMIT
from ep_loop.repetition import has_repeating_suffix, REPETITION_DETECTION
from ep_loop.reproducibility import sample_seed
from scripts.analysis.prepare_frontier import WORK, MATH, BBH
from scripts.evaluate_frontier import digest, GROUPS
from scripts.reproduce_ragged_bbh import load_bbh, score_answer


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


@lru_cache(None)
def inputs(suite):
    from transformers import AutoTokenizer
    from ep_loop.data import prompt_ids

    math = suite == 'm'
    path = WORK / (suite + '.json')
    data = read(path)
    model = ROOT / 'models' / ('Ouro-1.4B-Thinking' if math else 'Ouro-1.4B')
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assert data['suite'] == suite
    assert data['model'] == {n: digest(model / n) for n in ('model.safetensors', 'config.json', 'tokenizer.json')}
    records, _ = load_evaluation_records(MATH, 500, 'math500') if math else load_bbh(BBH)
    for q, source in zip(data['questions'], records, strict=True):
        ids = prompt_ids(tok, source) if math else tok.encode(source['prompt'], add_special_tokens=False)
        fp = source['problem_sha256' if math else 'prompt_sha256']
        assert q == dict(id=source['id'], input_ids=ids, fingerprint=fp)
    return data, digest(path), {q['id']: q for q in records}, tok


def check_config(group, start, end, cfg, runtimes, data, sha):
    math = group.startswith('m')
    fixed, native = group == 'mf3', group.startswith('bn')
    loops = 3 if fixed else 4
    tau = None if fixed else int(group[-2:]) / 100
    dtype = 'float32' if math and not fixed else 'bfloat16'
    assert group in GROUPS and 0 <= start < end <= len(data['questions']) == (500 if math else 135)
    assert cfg == dict(group=group, start=start, end=end, input_sha256=sha, cap=8192 if math else 1024,
                       loops=loops, tau=tau, stop_on_repetition=math, dtype=dtype, top_p=.7,
                       temperature=1., samples=1 if math else 4, seed=42, model=data['model'])
    assert runtimes
    for run in runtimes:
        r = run['runtime']
        assert r['ready'] and r['weight_dtype'] == dtype and r['executed_loops'] == loops
        assert r['speculative_config'] is None and not r['enable_prefix_caching']
        assert r['repetition_detection'] == REPETITION_DETECTION
        if not math:
            assert run['batch'] == 8
        if fixed or native:
            assert r['vllm_version'].startswith('0.26.') and r['attention_backend'] == 'FLASHINFER'
            assert r['native_readout'] == native and r['native_fixed_student'] == fixed
            assert r['native_threshold'] == tau
        else:
            assert r['kv_layout'] == 'last_exited' and r['kv_dtype'] == dtype
            assert r['kv_storage_depths'] == 4 and r['version'] == '0.2.0' and r['commit'] == RLT_COMMIT
            assert r['attention_backend'] == 'triton' and not r['async_scheduling']


@lru_cache(None)
def math_verifier():
    return evaluation_verifier('math500')[1]


def check_answer(r, q, source, tok, cfg):
    math = cfg['group'].startswith('m')
    native = cfg['group'].startswith('bn')
    loops = cfg['loops']
    assert (r['id'], r['fingerprint'], r['prompt_tokens']) == (q['id'], q['fingerprint'], len(q['input_ids']))
    assert 0 <= r['sample'] < cfg['samples']
    assert r['seed'] == sample_seed(42, q['fingerprint'], r['sample'])
    ids, d = r['token_ids'], r['exit_depths']
    e = r['execution_depths'] if native else d
    assert 0 < len(ids) == len(d) == len(e) <= cfg['cap']
    assert d[0] == loops and set(d) <= ({3} if loops == 3 else {1, 2, 3, 4})
    assert not native or set(e) == {4}
    assert r.get('execution_depths', e) == e
    assert r['cost'] == loops * len(q['input_ids']) + sum(e[1:])
    finish = r['finish']
    assert finish in (('stop', 'length', 'repetition') if math else ('stop', 'length'))
    assert finish != 'length' or len(ids) == cfg['cap']
    assert finish != 'stop' or ids[-1] == tok.eos_token_id
    assert finish != 'repetition' or has_repeating_suffix(ids)
    if math:
        verdict = math_verifier()(tok.decode(ids), source['answer'], source['messages'])
        parsed, correct = verdict['parsed_answer'], verdict['correct']
    else:
        text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        parsed, correct = score_answer(text.partition('\nQ:')[0], source['target'])
    return dict(id=q['id'], sample=r['sample'], seed=r['seed'], parsed=parsed, correct=bool(correct),
                finish=finish, length=len(ids), decode=sum(e[1:]), readout=sum(d[1:]), cost=r['cost'])


def score_shard(folder, *, partial=False):
    group, start, end = folder.name.split('_')
    start, end = int(start), int(end)
    data, sha, records, tok = inputs(group[0])
    config = 'eval_cfg.json' if (folder/'eval_cfg.json').is_file() else 'settings.json'
    if not partial:
        manifest = {name: h for h, name in (s.split() for s in (folder/'manifest.sha256').read_text().splitlines())}
        # The first two Slurm jobs hash the settings.json alias of eval_cfg.json.
        assert set(manifest) in ({'answers.jsonl', 'runtime.jsonl', config},
                                 {'answers.jsonl', 'runtime.jsonl', 'settings.json'})
        assert all(digest(folder / n) == h for n, h in manifest.items())
        assert manifest.get('settings.json', manifest.get(config)) == digest(folder / config)
    cfg = read(folder / config)
    with (folder/'runtime.jsonl').open() as stream:
        check_config(group, start, end, cfg, list(map(json.loads, stream)), data, sha)
    questions = {q['id']: q for q in data['questions'][start:end]}
    expected = {(k, i) for k in questions for i in range(cfg['samples'])}
    rows = []
    with (folder/'answers.jsonl').open() as stream:
        for r in map(json.loads, stream):
            key = r['id'], r['sample']
            assert key in expected, key
            expected.remove(key)
            rows.append(check_answer(r, questions[r['id']], records[r['id']], tok, cfg))
    assert rows and (partial or not expected), (folder, len(expected))
    return rows


def summarize(group, rows):
    math = group.startswith('m')
    samples = 1 if math else 4
    assert len(rows) == len({(r['id'], r['sample']) for r in rows}) == (500 if math else 540)
    by_question = defaultdict(list)
    for r in rows:
        by_question[r['id']].append(r['correct'])
    assert all(len(hits) == samples for hits in by_question.values())
    fixed = group == 'mf3'
    policy = 'fixed' if fixed else ('native' if group.startswith('bn') else 'ragged')
    tokens = sum(r['length'] for r in rows)
    decode_tokens = tokens - len(rows)
    return dict(group=group, endpoint=policy, threshold=None if fixed else int(group[-2:])/100,
                questions=len(by_question), completions=len(rows), correct=sum(r['correct'] for r in rows),
                **rad_pass_metrics(by_question), depth=sum(r['decode'] for r in rows)/decode_tokens,
                readout=sum(r['readout'] for r in rows)/decode_tokens, length=tokens/len(rows),
                cost=sum(r['cost'] for r in rows)/len(rows), finishes=dict(Counter(r['finish'] for r in rows)),
                missing=sum(r['parsed'] in (None, '') for r in rows))


def update_doc(report):
    doc = ROOT / 'docs/实验数据.md'
    start, end = '<!-- fig1-audit:start -->', '<!-- fig1-audit:end -->'
    before = doc.read_text()
    assert before.count(start) == before.count(end) == 1
    lines = [f"已验收 {len(report['shards'])}/28 个分片，{report['count']:,}/7,900 条，"
             f"{len(report['points'])}/15 组齐全。[验收清单](../ep_loop_runs/{WORK.name}/summary.json) · "
             "[评分脚本](../scripts/analysis/score_frontier.py)"]
    if report['points']:
        lines += ['', '| 基准 | 推理方式 | 正确条数 | P@1 | P@4 | 执行轮数 | 读出轮数 | token-loop / 条 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
    for g, v in report['points'].items():
        dataset = 'MATH-500' if g.startswith('m') else 'BBH'
        mode = '原生 Ouro KV' if g.startswith('bn') else 'Ragged KV'
        label = '固定三轮' if g == 'mf3' else f"{mode} {v['threshold']:.2f}"
        p4 = '—' if v['p_at_4'] is None else f"{v['p_at_4']:.2%}"
        lines.append(f"| {dataset} | {label} | {v['correct']}/{v['completions']} | {v['p_at_1']:.2%} | "
                     f"{p4} | {v['depth']:.3f} | {v['readout']:.3f} | {v['cost']:,.0f} |")
    lines += ['', '<details>', '<summary>已回传并评分的分片</summary>', '',
              '| 分片（题号从 0 开始，右端不含） | 机器 | 作业 | 回答数 |', '|---|---|---|---:|']
    for k, r in report['shards'].items():
        lines.append(f"| [{k}](../ep_loop_runs/{WORK.name}/raw/{k}/) | {r['host']} | {r['job']} | {r['count']} |")
    lines += ['', '</details>']
    text = before.split(start)[0] + start + '\n' + '\n'.join(lines) + '\n' + end + before.split(end)[1]
    if text != before:
        tmp = doc.with_suffix('.fig1.tmp')
        tmp.write_text(text)
        assert doc.read_text() == before
        tmp.replace(doc)


def aggregate(update=False):
    tasks = read(WORK / 'state.json')
    coverage = defaultdict(list)
    results = defaultdict(list)
    shards = {}
    for key, task in tasks.items():
        group, start, end = key.split('_')
        coverage[group].extend(range(int(start), int(end)))
        if task['state'] != 'returned':
            continue
        folder = WORK/'raw'/key
        cache = WORK/'scores'/(key+'.json')
        hashes = {p.name: digest(p) for p in (*folder.glob('*.jsonl'), *folder.glob('*.json'),
                                             folder/'manifest.sha256', Path(__file__), WORK/(group[0]+'.json'),
                                             MATH if group[0]=='m' else BBH)}
        if not cache.exists() or read(cache)['hashes'] != hashes:
            rows = score_shard(folder)
            save(cache, dict(hashes=hashes, rows=rows))
        rows = read(cache)['rows']
        assert task['count'] == len(rows)
        results[group].extend(rows)
        shards[key] = dict(host=task['host'], job=task['job'], count=len(rows), score_sha256=digest(cache))
    assert set(coverage) == set(GROUPS)
    for group, indexes in coverage.items():
        assert sorted(indexes) == list(range(500 if group.startswith('m') else 135))
    points = {g: summarize(g, results[g]) for g in GROUPS
              if len(results[g]) == (500 if g.startswith('m') else 540)}
    report = dict(points=points, shards=shards, count=sum(map(len, results.values())))
    save(WORK/'summary.json', report)
    if update and shards:
        update_doc(report)
    print('verified', report['count'], 'of 7900, complete points', list(points))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--update-doc', action='store_true')
    args = parser.parse_args()
    aggregate(args.update_doc)
