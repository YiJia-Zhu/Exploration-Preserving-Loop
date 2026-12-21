"""Audit the added Thinking experiments, aligning the same MATH prompts and seeds."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from compare_frontier import paired_baseline
from depth_pairs import compare, metrics
from paper_data import (PAPER, ROOT, RUNS, digest, lines, math_rows, paired_ci, questions, read, require,
                        sample_seed)
from report_suite import BENCHMARKS, benchmark_stats, folder_for, main_group
from scripts.analysis.prepare_additions import WORK, OLD, MATH, source
from scripts.analysis.score_plain_bench import save
from scripts.evaluate_benchmark_suite import BENCHMARK_LIMITS, FOUR_SAMPLES


def dominates(a, b, axis):
    """Both axes weakly better and at least one strict. Use the unrounded values."""
    return (a['accuracy'] >= b['accuracy'] and a[axis] <= b[axis]
            and (a['accuracy'] > b['accuracy'] or a[axis] < b[axis]))


def frontier(points, axis):
    return [k for k in sorted(points, key=lambda k: points[k][axis])
            if not any(dominates(v, points[k], axis) for v in points.values())]


def evaluate_budget(points, candidate, axis):
    a = points[candidate]
    orig = {k: v for k,v in points.items() if k.startswith('o')}
    available = [k for k,p in orig.items() if p[axis] <= a[axis]]
    matching = [k for k,p in orig.items() if p['accuracy'] >= a['accuracy']]
    return dict(dominated=[k for k,p in orig.items() if dominates(a, p, axis)],
                dominators=[k for k,p in orig.items() if dominates(p, a, axis)],
                best_within=max(available, key=lambda k:(orig[k]['accuracy'],-orig[k][axis]), default=None),
                cheapest_match=min(matching,key=lambda k:(orig[k][axis],-orig[k]['accuracy']),default=None))


def load_plan():
    plan = read(WORK/'plan.json')
    for extra in sorted((WORK/'queue').glob('extend-*.json')):
        jobs = read(extra)
        require(not jobs.keys() & plan['jobs'].keys(), extra)
        plan['jobs'].update(jobs)
    return plan


def expected_seeds(jobs, ids):
    # Workers see anonymized numeric indices. Local scores restore the benchmark IDs.
    return {(ids[j['id']],j['sample']):sample_seed(42,j['fingerprint'],j['sample']) for j in jobs}


def accepted(key, meta, ids, graded=True):
    folder = WORK/'raw'/key
    input_path = WORK/'input'/(key+'.json')
    require(digest(input_path)==meta['sha256'],key)
    inp = read(input_path)
    require(inp['threshold']==meta['tau'] and inp['mode']==meta['mode'] and inp['cap']==meta['cap'],key)
    require(read(folder/'accepted.json')['summary_sha256']==digest(folder/'summary.json'),key)
    report = read(folder/'summary.json')
    require(report['graded']==graded and report['answers']==len(inp['jobs'])==meta['answers'],key)
    for f,sha in report['manifest'].items():
        require(digest(folder/f)==sha,key,f)
    scores = folder/('scores.jsonl' if graded else 'depths.jsonl')
    require(digest(scores)==report['scores_sha256'],key)
    expected = expected_seeds(inp['jobs'],ids)
    actual = list(lines(scores))
    require(len(actual)==len(expected) and all(r['benchmark']==meta['name'] for r in actual),key)
    for r in actual:
        require(r['seed']==expected.pop((r['id'],r['sample'])),key)
    if graded:
        require(sum(r['correct'] for r in actual)==report['correct'],key)
    return actual


def added(plan, partial):
    state = read(WORK/'state.json')
    groups = defaultdict(list)
    for k,meta in plan['jobs'].items():
        prefix = k.split('_')[0]
        graded = meta['mode']!='h' or (WORK/'queue'/('lock-'+prefix)).is_file()
        if state.get(k,{}).get('state')!='returned' or not (WORK/'raw'/k/'accepted.json').exists():
            require(partial,k,'incomplete')
            continue
        records = accepted(k,meta,plan['ids'],graded)
        if graded:
            groups[prefix].extend(records)
    return groups


def extract_math(groups):
    """Each matrix has columns correct, executed loops, decode positions, total cost."""
    audit = read(PAPER/'audit.json')['math']
    old = {'o10':'base_tau_0.10','o15':'base_tau_0.15','o20':'base_tau_0.20',
           'o40':'base_tau_0.40','of2':'base_static2','of4':'base_dense4',
           'r10':'step128_tau_0.10','r40':'step128_tau_0.40',
           'rf2':'step128_static2','rf4':'step128_dense4','lf2':'loop96_static2'}
    matrices = {}
    for key,src in old.items():
        entry = audit[src]
        rows = math_rows(ROOT/entry['path'],src.split('_',1)[1])
        require(list(rows)==list(questions()),src)
        matrices[key] = np.asarray([[int(r['correct']),sum(r['actual_execution_depths'][1:]),
                                     r['response_tokens']-1,r['executed_token_loops']] for r in rows.values()])
        np.testing.assert_allclose(metrics(matrices[key].sum(axis=0),500),
                                   [entry['correct']/5,entry['depth'],entry['cost']])
    fig = read(RUNS/'fig1_20261216/summary.json')
    for tag in ['f3','05','50','70','90']:
        matrices['o'+tag] = paired_baseline(fig,'m'+tag,rows)
    for key,data in groups.items():
        subset = {r['id']:r for r in data if r['benchmark']==MATH}
        if len(subset)!=500:
            continue
        require(subset.keys()==questions().keys() and key not in matrices,key)
        values = []
        for qid,q in questions().items():
            r = subset[qid]
            require(r['sample']==0 and r['seed']==sample_seed(42,q['problem_sha256'],0),qid,key)
            values.append([int(r['correct']),r['decode'],r['length']-1,r['cost']])
        matrices['r05' if key=='s05' else key] = np.array(values)
    return matrices


def analyze_math(matrices):
    points = {}
    for key,a in matrices.items():
        require(a.shape==(500,4),key)
        acc,d,c = metrics(a.sum(axis=0),500)
        points[key] = dict(accuracy=float(acc),depth=float(d),cost=float(c),correct=int(a[:,0].sum()),
                           length=float(a[:,2].mean()+1))
    primary = {k:v for k,v in points.items() if k.startswith('o') or k in ('r05','r10','r40','rf2','rf4')}
    def comparisons(key,axis):
        result = evaluate_budget(primary,key,axis)
        for name in ['best_within','cheapest_match']:
            other = result[name]
            if other:
                result[name+'_diff'] = compare(matrices[key],matrices[other])
        return result
    budgets = {axis:dict(frontier=frontier(primary,axis),original=frontier(
                    {k:v for k,v in primary.items() if k.startswith('o')},axis),
                    comparisons={k:comparisons(k,axis) for k in ('r05','r10','r40') if k in primary})
               for axis in ['depth','cost']}
    pairwise = {
        key:{other:compare(matrices[key],matrices[other]) for other in primary
             if other.startswith('o') or other=='r10' and key=='r05'}
        for key in ('r05','r10','r40') if key in matrices}
    paired = {}
    for k in points:
        if k.startswith('h'):
            target = min(('r10','r40'),key=lambda x:abs(points[k]['depth']-points[x]['depth']))
        elif k.startswith(('ra','l')):
            target = 'r'+k[-2:]
        else:
            continue
        paired[k] = dict(target=target,rad_minus_comparison=compare(matrices[target],matrices[k]))
        if k=='ra40':
            # Adjacent whole-answer costs, with neither interpolation nor threshold fitting.
            paired[k]['rad10_minus_ra40'] = compare(matrices['r10'],matrices[k])
            paired[k]['ouro40_minus_ra40'] = compare(matrices['o40'],matrices[k])
    return dict(points=points,budgets=budgets,paired=paired,pareto_pairs=pairwise)


def audit_entropy(info, groups):
    """Check the ungraded depth snapshots used to select each approximate match."""
    result = {}
    for k, point in info['points'].items():
        if not k.startswith('h'):
            continue
        decision = read(WORK/'queue'/('lock-'+k))
        target = info['paired'][k]['target']
        require(target not in result and decision['target']==info['points'][target]['depth'], k)
        distances = {}
        for tag,record in decision['candidates'].items():
            folder = WORK/'depth_calibration'/tag
            rows = []
            for name,sha in record['files'].items():
                require(digest(folder/name)==sha,tag,name)
                if name.endswith('_depths.jsonl'):
                    prefix = name.removesuffix('_depths.jsonl')
                    meta = read(folder/(prefix+'_summary.json'))
                    require(not meta['graded'] and meta['scores_sha256']==sha,tag)
                    require(meta['manifest']==read(WORK/'raw'/prefix/'summary.json')['manifest'],tag)
                    rows.extend(lines(folder/name))
            require(len(rows)==500 and all('correct' not in r for r in rows),tag)
            require({(r['id'],r['sample'],r['seed']) for r in rows}==
                    {(r['id'],r['sample'],r['seed']) for r in groups[k]},tag)
            depth = sum(r['decode'] for r in rows)/sum(r['length']-1 for r in rows)
            distances[tag] = depth-decision['target']
            require(depth==record['depth'] and distances[tag]==record['delta'],tag)
        require(k==decision['selected']==min(distances,key=lambda t:abs(distances[t])),k)
        require(point['depth']==decision['candidates'][k]['depth'],k)
        result[target] = dict(selected=k,locked=decision['locked'],depth_differences=distances,
                              finishes=dict(Counter(r['finish'] for r in groups[k])),
                              correct_by_finish=dict(Counter(r['finish'] for r in groups[k] if r['correct'])))
    return result


def completed_benchmarks(expected, data, *, partial):
    """Check every row, but only score a benchmark once all of its samples are in."""
    pending = dict(expected)
    by_bench = defaultdict(list)
    for r in data:
        index = (r['id'], r['sample'])
        require(index in pending, 'unexpected or duplicate answer', index)
        q = pending.pop(index)
        name = q['benchmark']
        require(name==r['benchmark'] and r['seed']==sample_seed(42,q['problem_sha256'],r['sample']),index)
        require(0<r['length']<=(8192 if name==MATH else BENCHMARK_LIMITS[name]),index)
        by_bench[name].append(dict(id=r['id'],sample=r['sample'],response_tokens=r['length'],
                                   decode_loops=r['decode'],executed_token_loops=r['cost'],
                                   correct=r['correct'],finish_reason=r['finish']))
    require(partial or not pending, 'missing answers', len(pending))
    missing = {q['benchmark'] for q in pending.values()}
    return {name:by_bench[name] for name in BENCHMARKS if name in by_bench and name not in missing}


def macro_paired_ci(deltas):
    """Give each benchmark equal weight, resampling whole questions within benchmarks."""
    require(bool(deltas) and all(len(x)>0 for x in deltas.values()), 'empty benchmark')
    rng = np.random.default_rng(42)
    draws = np.zeros(10000)
    for name in sorted(deltas):
        a = np.array(deltas[name],dtype=float)
        for start in range(0,len(draws),500):
            draws[start:start+500] += a[rng.integers(len(a),size=(500,len(a)))].mean(axis=1)
    lo,hi = np.quantile(draws/len(deltas),[.025,.975])
    return [float(100*v) for v in (np.mean([np.mean(x) for x in deltas.values()]),lo,hi)]


def depth_contrast(two, four, benchmarks):
    """Compare the two LoopOPD-minus-Ouro gaps on the very same questions."""
    gaps = {}
    for b in benchmarks:
        require(two[b].keys() == four[b].keys(), 'different questions across depths', b)
        gaps[b] = [four[b][i] - two[b][i] for i in two[b]]
    return dict(benchmarks=list(benchmarks),
                two_pp=macro_paired_ci({b:list(two[b].values()) for b in benchmarks}),
                four_pp=macro_paired_ci({b:list(four[b].values()) for b in benchmarks}),
                four_minus_two_pp=macro_paired_ci(gaps))


def loop_suite(plan, groups, partial, fixed_only=False):
    """Join existing two-loop answers with only the replacements of truncated answers."""
    require(digest(OLD/'responses.jsonl')==plan['source_sha256'] and
            digest(OLD/'scores.jsonl')==plan['score_sha256'], OLD)
    qs = source()
    ids = {q['id']:i for i,q in enumerate(qs)}
    require(list(ids)==plan['ids'], 'frozen order')
    reused = list(lines(WORK/'reused_scores.jsonl'))
    reuse_ids = set(map(tuple,plan['reused']))
    require(len(reused)==len(reuse_ids)==843 and
            {(ids[r['id']],r['sample']) for r in reused}==reuse_ids, 'reuse')
    original = {(r['id'],r['sample']):r['correct'] for r in lines(OLD/'scores.jsonl')}
    require(all(original[r['id'],r['sample']]==r['correct'] for r in reused), 'previous scores')
    for r in lines(OLD/'responses.jsonl'):
        used = (ids[r['id']],r['sample']) in reuse_ids
        require(used==(r['benchmark']=='HumanEval' or r['finish_reason']!='length'),r['id'])
    audit = read(PAPER/'audit.json')['math']['loop96_static2']
    for r in math_rows(ROOT/audit['path'],'static2').values():
        reused.append(dict(id=r['id'],benchmark=MATH,sample=0,correct=r['correct'],seed=r['sampling_seed'],
                           length=r['response_tokens'],finish=r['finish_reason'],decode=2*(r['response_tokens']-1),
                           cost=r['executed_token_loops']))
    expected = {(q['id'],s):q for q in qs for s in range(4 if q['benchmark'] in FOUR_SAMPLES else 1)}
    require(len(expected)==2156, 'suite size')
    result, macro, by_depth = {}, {}, {}
    for key,rad,base in [('lf4','rdense4','dense4'),('lf2','rstatic2','static2'),
                         ('l10','r10','b10'),('l40','r40','b40')]:
        if fixed_only and key in ('l10','l40'):
            continue
        data = groups.get(key,[]) + (reused if key=='lf2' else [])
        by_bench = completed_benchmarks(expected, data, partial=partial)
        if not by_bench:
            continue
        stats, outcomes = {}, {}
        for b in by_bench:
            metrics_row, outcomes[b] = benchmark_stats(by_bench[b])
            stats[b] = dict(**metrics_row,correct=sum(r['correct'] for r in by_bench[b]))
        for ref in [rad,base]:
            known, other, _ = main_group(ref,128,folder_for(ref,128))
            require(known==read(PAPER/'main_suite_summary.json')['groups'][ref],ref)
            deltas = {}
            for b, outcome in outcomes.items():
                require(outcome['answers'].keys()==other[b]['answers'].keys(),key,b)
                ids_in_order = list(questions()) if b==MATH else sorted(outcome['p_at_1'])
                delta = [outcome['p_at_1'][i]-other[b]['p_at_1'][i] for i in ids_in_order]
                deltas[b] = delta
                if ref==base and key in ('lf2','lf4'):
                    by_depth.setdefault(key,{})[b] = dict(zip(ids_in_order,delta,strict=True))
                stats[b]['vs_'+ref] = paired_ci(delta)
                costs = [outcome['cost'][i]-other[b]['cost'][i] for i in ids_in_order]
                stats[b]['cost_vs_'+ref] = paired_ci(costs,scale=1)
                changes = Counter()
                for idx,(correct,finish) in outcome['answers'].items():
                    was_correct, old_finish = other[b]['answers'][idx]
                    if correct!=was_correct:
                        changes[('gain_from_'+old_finish) if correct else ('loss_to_'+finish)] += 1
                stats[b]['changes_vs_'+ref] = dict(changes)
            macro.setdefault(key,{})[ref] = dict(
                benchmarks=list(outcomes), loopopd=statistics.mean(stats[b]['p_at_1'] for b in outcomes),
                reference=statistics.mean(known[b]['p_at_1'] for b in outcomes),
                difference_pp=macro_paired_ci(deltas))
        result[key]=stats
    contrasts = {}
    aime = ('AIME2024','AIME2025','AIME2026')
    for name,benchmarks in [('all',BENCHMARKS), ('aime',aime),
                            ('paper_table2',(*aime,'OlympiadBench','BeyondAIME'))]:
        if all(set(benchmarks) <= by_depth.get(k,{}).keys() for k in ('lf2','lf4')):
            contrasts[name] = depth_contrast(by_depth['lf2'], by_depth['lf4'], benchmarks)
    return result,macro,contrasts


def report(partial=False, math_only=False, fixed_only=False):
    plan = load_plan()
    if fixed_only:
        state = read(WORK/'state.json')
        held = {k for k,j in plan['jobs'].items() if j['model']=='loop' and j['mode']=='r'}
        require(held=={k for k,v in state.items() if v['state']=='held'}, 'check held tasks')
        require(sum(plan['jobs'][k]['answers'] for k in held)==4312, 'dynamic scope')
        plan['jobs'] = {k:v for k,v in plan['jobs'].items() if k not in held}
    groups = added(plan,partial)
    info = analyze_math(extract_math(groups))
    info['entropy'] = audit_entropy(info,groups)
    if fixed_only:
        info['deferred'] = {'LoopOPD Ragged KV':sorted(held)}
    if not partial:
        required = {'o60','r10','r40','r05','lf2','lf4','ra10','ra40'}
        if not fixed_only:
            required.update(('l10','l40'))
        require(required<=info['points'].keys(),'missing')
        require(set(info['entropy'])=={'r10','r40'},'entropy')
    if not math_only:
        info['loop'],info['loop_macro'],info['loop_depth'] = loop_suite(plan,groups,partial,fixed_only)
    return info


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--math-only',action='store_true')
    parser.add_argument('--loop-fixed-only',action='store_true',
                        help='Audit the fixed LoopOPD settings while both dynamic sweeps are on hold.')
    args=parser.parse_args()
    result=report(args.partial,args.math_only,args.loop_fixed_only)
    name = 'verified_fixed.json' if args.loop_fixed_only else 'verified.json'
    if args.partial or args.math_only:
        name = 'preview_math.json' if args.math_only else 'preview.json'
    save(WORK/name,result)
    print('MATH points',list(result['points']),'LoopOPD groups',list(result.get('loop',{})))
