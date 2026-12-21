"""Score the eight Thinking Fixed-3 benchmarks and reuse the verified Figure 1 MATH samples."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.paper_data import PAPER, RUNS, digest, lines, read, require, sample_seed
from scripts.analysis.prepare_additions import MATH, FOUR_SAMPLES, BENCHMARK_LIMITS
from scripts.analysis.score_additions import Audit
from scripts.analysis.score_plain_bench import save
from scripts.evaluate_paired_blocks import validate

WORK = RUNS / 'fixed3_20261219'
FIG1 = RUNS / 'fig1_20261216'


def summarize(rows, ref):
    by_id = defaultdict(dict)
    for r in rows:
        require(r['decode'] == 3 * (r['length'] - 1), r['id'], 'unexpected decode depth')
        group = by_id[r['id']]
        require(r['sample'] not in group and type(r['correct']) is bool, r['id'], 'duplicate or invalid')
        group[r['sample']] = r['correct']
    count, n = ref['questions'], ref['responses']
    draws = n // count
    require(len(by_id) == count and len(rows) == n and draws in (1, 4), 'Fixed-3 coverage')
    require(all(set(s) == set(range(draws)) for s in by_id.values()), 'missing sample')
    length = mean(r['length'] for r in rows)
    return dict(questions=count, responses=n, correct=sum(r['correct'] for r in rows),
                p_at_1=mean(mean(s.values()) for s in by_id.values()),
                p_at_4=mean(any(s.values()) for s in by_id.values()) if draws == 4 else None,
                length=length, depth=3., generation_cost=length * 3,
                cost=mean(r['cost'] for r in rows), finishes=dict(Counter(r['finish'] for r in rows)))


def reuse_math(audit, plan):
    report = read(FIG1 / 'summary.json')
    paths = sorted((FIG1 / 'scores').glob('mf3_*.json'))
    require([digest(p) for p in paths] == plan['math'], 'Figure 1 score digest')
    require(read(FIG1 / 'm.json')['model'] == plan['base'], 'original weights')
    scores = {}
    for path in paths:
        k = path.stem
        folder = FIG1 / 'raw' / k
        data = read(path)
        require(digest(path) == report['shards'][k]['score_sha256'], k)
        for file in ['runtime.jsonl', 'answers.jsonl', 'manifest.sha256']:
            require(digest(folder / file) == data['hashes'][file], k, file)
        runs = list(lines(folder / 'runtime.jsonl'))
        require(runs and all(r['runtime']['native_fixed_student'] and r['runtime']['executed_loops'] == 3
                             and r['runtime']['weight_dtype'] == 'bfloat16' for r in runs), k)
        for row in data['rows']:
            require(row['id'] not in scores, 'duplicate MATH id')
            scores[row['id']] = dict(row, benchmark=MATH)
    require(len(scores) == 500, 'MATH coverage')
    ordered = [scores[q['id']] for q in audit.q[:500]]
    for q, r in zip(audit.q, ordered):
        require(q['benchmark'] == MATH and r['seed'] == sample_seed(42, q['problem_sha256'], 0), r['id'])
    return ordered


def score_part(audit, k, job, plan):
    folder = WORK / 'raw' / k
    path = WORK / 'input' / (k + '.json')
    block = read(path)
    validate(block)
    require(digest(path) == job['sha256'] and block['hashes'] == plan['base'], k, 'input')
    require(block['mode'] == 'f3' and block['cap'] == BENCHMARK_LIMITS[job['name']], k, 'policy')
    if not (folder / 'accepted.json').exists():
        audit.run(folder, path, job['sha256'], grade=True)
    require(digest(folder / 'summary.json') == read(folder / 'accepted.json')['summary_sha256'], k)
    report = read(folder / 'summary.json')
    require(report['graded'] and report['benchmark'] == job['name'] and report['mode'] == 'f3'
            and report['depth'] == 3 and report['answers'] == job['answers'], k, 'output')
    for file, sha in report['manifest'].items():
        require(digest(folder / file) == sha, k, file)
    require(digest(folder / 'scores.jsonl') == report['scores_sha256'], k)
    rows = list(lines(folder / 'scores.jsonl'))
    require(len(rows) == job['answers'] and sum(x['correct'] for x in rows) == report['correct'], k)
    return rows, report['warnings']


def collect(watch):
    plan = read(WORK / 'plan.json')
    jobs = plan['jobs']
    ref = read(PAPER / 'main_suite_summary.json')['groups']['static2']
    audit = Audit()
    require([q['id'] for q in audit.q] == plan['ids'], 'input order')
    expected = defaultdict(list)
    for q in audit.q:
        b = q['benchmark']
        for i in range(4 if b in FOUR_SAMPLES else 1):
            expected[b].append((q['id'], i, sample_seed(42, q['problem_sha256'], i)))
    require(set(ref) == set(expected) and len(audit.q) == 1766, 'reference coverage')
    rows = defaultdict(list)
    rows[MATH] = reuse_math(audit, plan)
    parts, warnings = {}, {}
    complete = {}
    while True:
        states = read(WORK / 'state.json')
        require(states.keys() == jobs.keys(), 'dispatch plan')
        for k, job in jobs.items():
            if states[k]['state'] != 'returned' or k in parts:
                continue
            scores, notes = score_part(audit, k, job, plan)
            rows[job['name']].extend(scores)
            parts[k] = dict(host=states[k]['host'], n=len(scores), correct=sum(r['correct'] for r in scores),
                            sha256=digest(WORK / 'raw' / k / 'summary.json'))
            if notes:
                warnings[k] = notes
        for b, order in expected.items():
            if b in complete or len(rows[b]) < len(order):
                continue
            keyed = {(r['id'], r['sample'], r['seed']): r for r in rows[b]}
            require(len(rows[b]) == len(keyed) and set(order) == set(keyed), b, 'pairing')
            ordered = [keyed[key] for key in order]
            stats = summarize(ordered, ref[b])
            if b == MATH:
                point = read(FIG1 / 'summary.json')['points']['mf3']
                require(all(stats[x] == point[x] for x in ('p_at_1', 'length', 'depth', 'cost', 'correct')), b)
            output = WORK / (b + '.jsonl')
            save(output, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in ordered))
            complete[b] = dict(stats, scores_sha256=digest(output))
            print('complete', b, stats, flush=True)
        result = dict(groups=complete, parts=parts, warnings=warnings, reused=500,
                      new=sum(s['n'] for s in parts.values()), plan_sha256=digest(WORK / 'plan.json'),
                      references_sha256=digest(PAPER / 'main_suite_summary.json'))
        save(WORK / 'scored.json', result)
        if len(parts) == len(jobs):
            require(set(complete) == set(ref) and result['new'] == 1656, 'incomplete suite')
            result['average'] = {k: mean(x[k] for x in complete.values())
                                 for k in ('p_at_1', 'length', 'depth', 'generation_cost', 'cost')}
            save(WORK / 'result.json', result)
            return
        if not watch:
            return
        time.sleep(25)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    with (WORK / 'queue' / 'score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.watch)
