"""Recompute LoopOPD Step 128 metrics from paired, verified answers."""
from collections import defaultdict
import json
from operator import itemgetter
from statistics import mean

from paper_data import PAPER, ROOT, RUNS, digest, lines, paired_ci, read, require
from report_additions import completed_benchmarks, depth_contrast, macro_paired_ci
from report_suite import BENCHMARKS, benchmark_stats
from scripts.analysis.prepare_additions import BENCHMARK_LIMITS, FOUR_SAMPLES, release, source


WORK = RUNS / 'loop128_math_aime_20261223'
DYNAMIC = RUNS / 'loop128_dynamic_20261225'


def question_differences(rows, original):
    """Pair individual draws, then group before resampling to keep each question intact."""
    def key(r):
        return r['id'], r['sample'], r['seed']

    baseline = {key(r): r['correct'] for r in original}
    require(len(rows) == len(original) == len(baseline), 'inconsistent coverage')
    differences = defaultdict(list)
    for r in rows:
        require(key(r) in baseline, 'missing or duplicate pair', key(r))
        differences[r['id']].append(int(r['correct']) - int(baseline.pop(key(r))))
    return {qid: mean(scores) for qid, scores in differences.items()}


def dynamic_results(expected, manifest):
    """Use one scoring snapshot. A partially returned benchmark has no entry in groups."""
    folder = DYNAMIC / 'math'
    if not (folder / 'scored.json').exists():
        return {}
    scored = read(folder / 'scored.json')
    plan = read(folder / 'plan.json')
    weights = DYNAMIC / 'release/s128.sha256'
    require(scored['plan_sha256'] == digest(folder / 'plan.json') and plan['steps'] == [128]
            and plan['codes'] == 'ab' and digest(weights) == manifest,
            'LoopOPD dynamic plan or checkpoint mismatch')
    hashes = release(weights)
    results = {}
    for tag, key, tau in [('n128a', 'l10', .10), ('n128b', 'l40', .40)]:
        group = scored['groups'].get(tag, {})
        if not group:
            continue
        rows = []
        for bench, item in group.items():
            path = folder / f'{tag}_{bench}.jsonl'
            require(item['scores_sha256'] == digest(path), key, bench, 'scores changed')
            batch = list(lines(path))
            # Check the aggregate against the accepted shards and their actual inference settings.
            shards = []
            for name, job in plan['jobs'].items():
                if (job['tag'], job['name']) != (tag, bench):
                    continue
                raw = folder / 'raw' / name
                summary = read(raw / 'summary.json')
                cfg = read(raw / ('settings.json' if 'settings.json' in summary['manifest'] else 'eval_cfg.json'))
                require(digest(raw / 'summary.json') == scored['parts'][name]['sha256']
                        == read(raw / 'accepted.json')['summary_sha256'] and summary['graded']
                        and all(digest(raw / f) == h for f, h in summary['manifest'].items())
                        and digest(raw / 'scores.jsonl') == summary['scores_sha256'],
                        name, 'unverified LoopOPD shard')
                require(cfg['input_sha256'] == job['sha256'] == digest(folder / 'input' / (name + '.json'))
                        and cfg['model_hashes'] == hashes and cfg['mode'] == job['mode'] == 'r'
                        and cfg['threshold'] == job['tau'] == tau and cfg['loops'] == 4
                        and cfg['dtype'] == 'float32' and cfg['cap'] == BENCHMARK_LIMITS[bench]
                        and cfg['temperature'] == 1 and cfg['top_p'] == .7, name, 'wrong inference settings')
                shards.extend(lines(raw / 'scores.jsonl'))
            # Shards record generation order, while the aggregate follows input order.
            order = itemgetter('id', 'sample', 'seed')
            require(sorted(batch, key=order) == sorted(shards, key=order) and all(
                r['benchmark'] == bench and r['length'] - 1 <= r['decode'] <= 4 * (r['length'] - 1)
                and r['cost'] == 4 * r['prompt_tokens'] + r['decode'] for r in batch),
                key, bench, 'inconsistent scores or execution cost')
            rows.extend(batch)
        aligned = completed_benchmarks(expected, rows, partial=True)
        require(aligned.keys() == group.keys(), key, 'incomplete benchmark')
        results[key] = {}
        for bench, answers in aligned.items():
            metrics, _ = benchmark_stats(answers)
            metrics['correct'] = sum(r['correct'] for r in answers)
            metrics['generation_cost'] = metrics['length'] * metrics['depth']
            require(all(group[bench][k] == v for k, v in metrics.items()), key, bench, 'metrics mismatch')
            results[key][bench] = metrics
    return results


def dynamic_gains(loop, base):
    """Pair RAD-OPD with LoopOPD at the same threshold, keeping all draws of a question together."""
    folder = DYNAMIC / 'math'
    if not (folder / 'verified.json').is_file():
        return {}
    verified = read(folder / 'verified.json')
    require(verified['references_sha256'] == digest(DYNAMIC / 'references9.json')
            and verified['result_sha256'] == digest(folder / 'scored.json'),
            'LoopOPD final audit mismatch')
    references = read(DYNAMIC / 'references9.json')
    gains = {}
    for tag, key, rad in [('n128a', 'l10', 'r10'), ('n128b', 'l40', 'r40')]:
        require(set(loop.get(key, {})) == set(BENCHMARKS), key, 'incomplete verified suite')
        refs = references['RAD128' + tag[-1]]
        differences = {}
        for b in BENCHMARKS:
            require(mean(r['correct'] for r in refs[b]) == base[rad][b]['p_at_1'],
                    rad, b, 'RAD-OPD reference mismatch')
            rows = list(lines(folder / f'{tag}_{b}.jsonl'))
            delta = question_differences(refs[b], rows)
            differences[b] = list(delta.values())
        gains[key] = macro_paired_ci(differences)
        # The independent run report uses the opposite subtraction order.
        point, low, high = verified['macro'][tag]['delta_pp']['RAD128']
        require(all(abs(x - y) < 1e-8 for x, y in zip(gains[key], (-point, -high, -low), strict=True)),
                key, 'paired interval mismatch')
    return gains


def loop128_results():
    folder = WORK / 'math'
    verified = read(folder / 'verified.json')
    final = read(WORK / 'final.json')
    training = ROOT / (WORK / 'training.path').read_text().strip()
    train = read(training / 'final.json')
    weights = read(WORK / 'weights.json')
    require(train['completed'] == 128 and train['verified_new_samples'] == 512
            and final['training_sha256'] == digest(training / 'final.json')
            and weights['training_tensors_equal'] == 269
            and verified['model_manifest_sha256'] == weights['manifest'] == digest(WORK / 'release/s128.sha256'),
            'unverified LoopOPD checkpoint')
    require(final['sha256'] == digest(folder / 'verified.json') and final['count'] == verified['responses'] == 4312
            and verified['result_sha256'] == digest(folder / 'result.json')
            and verified['references_sha256'] == digest(WORK / 'references9.json')
            and read(folder / 'result.json')['plan_sha256'] == digest(folder / 'plan.json'),
            'LoopOPD audit mismatch')
    plan = read(folder / 'plan.json')
    require(plan['steps'] == [128] and plan['codes'] == 'fg', 'expected fixed depths 2 and 4')
    refs = read(WORK / 'references9.json')
    base = read(PAPER / 'main_suite_summary.json')['groups']
    expected = {(q['id'], s): q for q in source()
                for s in range(4 if q['benchmark'] in FOUR_SAMPLES else 1)}
    require(len(expected) == 2156, 'unexpected benchmark size')
    loop, macro, changes = {}, {}, {}
    for code, depth, ref in [('f', 2, 'static2'), ('g', 4, 'dense4')]:
        tag = 'n128' + code
        key = 'lf' + str(depth)
        result = verified['groups'][tag]
        require(set(result) == set(BENCHMARKS), key, 'missing benchmark')
        raw = {}
        for b in BENCHMARKS:
            path = folder / f'{tag}_{b}.jsonl'
            require(result[b]['scores_sha256'] == digest(path), b, key, 'scores changed')
            raw[b] = list(lines(path))
            require(all(r['benchmark'] == b and r['decode'] == depth * (r['length'] - 1)
                        and r['cost'] == depth * r['prompt_tokens'] + r['decode'] for r in raw[b]),
                    b, key, 'incorrect execution depth or cost')
        aligned = completed_benchmarks(expected, [r for batch in raw.values() for r in batch], partial=False)
        loop[key], changes[key] = {}, {}
        for b in BENCHMARKS:
            metrics, _ = benchmark_stats(aligned[b])
            metrics['correct'] = sum(r['correct'] for r in raw[b])
            require(all(result[b][k] == v for k, v in metrics.items()), key, b, 'metrics mismatch')
            original = refs['Ouro' + code][b]
            require(mean(r['correct'] for r in original) == base[ref][b]['p_at_1'], b, 'bad reference')
            delta = question_differences(raw[b], original)
            require(len(delta) == metrics['questions'], key, b, 'question count')
            changes[key][b] = delta
            metrics['vs_' + ref] = paired_ci(list(delta.values()))
            loop[key][b] = metrics
        macro[key] = {ref: dict(
            loopopd=mean(loop[key][b]['p_at_1'] for b in BENCHMARKS),
            reference=mean(base[ref][b]['p_at_1'] for b in BENCHMARKS),
            difference_pp=macro_paired_ci({b: list(v.values()) for b, v in changes[key].items()}))}
    contrast = {group: depth_contrast(changes['lf2'], changes['lf4'], tasks)
                for group, tasks in [('all', BENCHMARKS), ('aime', BENCHMARKS[1:4])]}
    loop.update(dynamic_results(expected, verified['model_manifest_sha256']))
    return dict(loop=loop, loop_macro=macro, loop_depth=contrast, dynamic_gains=dynamic_gains(loop, base))


if __name__ == '__main__':
    print(json.dumps(loop128_results(), indent=2))
