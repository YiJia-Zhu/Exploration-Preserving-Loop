"""Read the paper runs, enforce pairings and reconstruct execution costs from traces."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ep_loop.data import canonical_hash, prompt_ids
from ep_loop.evaluation_data import exclude_evaluation_overlaps, load_evaluation_records
from ep_loop.reproducibility import sample_seed

RUNS = ROOT / 'ep_loop_runs'
BASE = RUNS / 'baselines'
PAPER = RUNS / 'paper_20261213'
RAD = BASE / 'rad_opd_w0_short8k_rollout8k_step96_20261210'
TRAIN = RAD / 'RAD-OPD'
LATE = BASE / 'rad_opd_w0_short8k_step192_step160_math500_tsinghua3090_20261213/results'
EIGHT = BASE / 'rad_opd_short8k_eight_tau_step96_20261210/hk188'
LOOP = BASE / 'loopopd_static2_short8k_step48_20261211'
MATH = ROOT / 'data/rad_opd_benchmarks/MATH-500/test.jsonl'
ORIG = BASE / 'rad_opd_ouro_math500_baselines_20261207'
REF10 = BASE / 'rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/ouro_tau010'
REF15 = BASE / 'rad_opd_ouro_step48_math500_tau015_20261208/ouro'
FIXED_LOW = BASE / 'rad_opd_tau005_w0_w025_step48_math500_188_20261210/w0/results/ragged_tau_0.10'
BASE_SUITE = RUNS / 'benchmark_suite_base_ouro_tsinghua3090_20261212/results'
LOOP_EVAL = LOOP / 'LoopOPD/evaluation/checkpoints/update_000096'
S96 = TRAIN / 'evaluation/checkpoints/update_000096/math500'
S128 = BASE / 'rad_opd_w0_short8k_step128_math500_tsinghua3090_20261212/results'
S192 = RAD / 'resume_step192/RAD-OPD/evaluation/checkpoints/update_000192/math500'
SHORT = BASE / 'rad_opd_teacher_w0_short8k_step48_20261208/RAD-OPD/evaluation/checkpoints/update_000096/math500'
EARLY = BASE / 'rad_opd_w0_short8k_static2_midpoints_tsinghua3090_20261212/results'
TRAJECTORY = {96: S96, 128: S128, 160: LATE/'step160', 192: LATE/'step192'}
MODES = ('tau_0.10', 'tau_0.40', 'static2', 'dense4')


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4194304), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def require(condition, *details):
    if not condition:
        raise ValueError(details)


@lru_cache(None)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT/'models/Ouro-1.4B-Thinking', local_files_only=True)


@lru_cache(None)
def questions():
    records, _ = load_evaluation_records(MATH, 500, 'math500')
    return {r['id']: dict(r, level=raw['level'], prompt=len(prompt_ids(tokenizer(), r)))
            for r, raw in zip(records, lines(MATH), strict=True)}


def check_settings(settings, directory):
    for key, value in [('max_new_tokens', 8192), ('temperature', 1), ('top_p', .7)]:
        require(settings[key] == value, directory, key)


def math_rows(folder, mode):
    report = folder / 'responses.summary.json'
    if not report.exists():
        report = folder / 'responses.agg.json'
    meta = read(report)
    check_settings(meta['settings'], folder)
    require(meta['settings']['samples_per_problem'] == 1 and meta['data']['sha256'] == digest(MATH), report)
    tau = float(mode[4:]) if mode.startswith('tau_') else None
    loops = 2 if mode == 'static2' else 4
    rows = {}
    for row in lines(folder/'responses.jsonl'):
        if row.get('exit_threshold') != tau:
            continue
        key = row['id']
        q = questions()[key]
        require(key not in rows and row['sample'] == 0 and row['sampling_seed'] == sample_seed(
            42, q['problem_sha256'], 0), folder, key, 'duplicate/seed')
        require((row['problem_sha256'], row['messages'], row['reference_answer']) ==
                (q['problem_sha256'], q['messages'], q['answer']), folder, key, 'inputs')
        n = row['response_tokens']
        depths = row['actual_execution_depths']
        require(0 < n <= 8192 and n == len(depths) and depths[0] == loops and row['max_loops'] == loops
                and type(row['correct']) is bool and row['verifier'] == 'boxed_math_verify_v1', folder, key)
        require(row['executed_token_loops'] == loops * q['prompt'] + sum(depths[1:]), folder, key, 'cost')
        if tau is not None:
            require(row['cache_policy'] == 'rlt_last_exited' and row['weight_dtype'] == 'float32'
                    and row['actual_student_exit_depths'] == depths and set(depths) <= {1, 2, 3, 4}
                    and len(row['tokens']) == n and row['budget_correct']['8192'] == row['correct'], folder, key)
        else:
            require(set(depths) == {loops} and row['cache_policy'] == 'vllm_fixed_depth', folder, key)
        rows[key] = row
    require(rows.keys() == questions().keys(), folder, len(rows))
    metrics, = (v for v in meta['results'].values() if v.get('exit_threshold') == tau)
    require(metrics['completions'] == 500 and metrics['pass_at_1'] == sum(r['correct'] for r in rows.values())/500
            and metrics['executed_token_loops'] == sum(r['executed_token_loops'] for r in rows.values()), report)
    return {k: rows[k] for k in questions()}


def stats(rows):
    n = len(rows)
    total = sum(r['response_tokens'] for r in rows)
    reasons = Counter(r['finish_reason'] for r in rows)
    require(reasons.keys() <= {'stop', 'length', 'repetition'}, reasons)
    return dict(count=n, correct=sum(r['correct'] for r in rows), length=total/n,
                depth=sum(sum(r['actual_execution_depths'][1:]) for r in rows)/(total-n),
                cost=sum(r['executed_token_loops'] for r in rows)/n, finishes=dict(reasons))


def paired_ci(deltas, seed=42, *, scale=100):
    """Question-level paired percentile interval, retaining all draws of each question."""
    a = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.concatenate([a[rng.integers(len(a), size=(500, len(a)))].mean(axis=1) for _ in range(20)])
    return [float(scale*x) for x in (a.mean(), *np.quantile(boot, [.025, .975]))]


def paired_controls(baseline, original):
    require(list(baseline)==list(original), 'unaligned control runs')
    outcomes = Counter((baseline[k]['correct'],original[k]['correct']) for k in baseline)
    changes = [original[k]['correct']-baseline[k]['correct'] for k in baseline]
    costs = [original[k]['executed_token_loops']-baseline[k]['executed_token_loops'] for k in baseline]
    repeat = [(original[k]['finish_reason']=='repetition')-(baseline[k]['finish_reason']=='repetition')
              for k in baseline]
    return dict(improved=outcomes[False,True],lost=outcomes[True,False],
                correct_both=outcomes[True,True],wrong_both=outcomes[False,False],
                gain_pp=paired_ci(changes),cost_change=paired_ci(costs,scale=1),repetition_pp=paired_ci(repeat))


def audit_frozen_gate():
    """Check gate weights without loading the rest of each model."""
    from safetensors import safe_open
    from probe_kv import model_for_step

    def gate(path):
        index = path/'model.safetensors.index.json'
        files = read(index)['weight_map'] if index.exists() else None
        tensors = []
        for suffix in ('weight','bias'):
            key = 'model.early_exit_gate.'+suffix
            with safe_open(path/(files[key] if files else 'model.safetensors'),
                           framework='pt',device='cpu') as model:
                tensors.append(model.get_tensor(key).float().numpy().ravel())
        return np.concatenate(tensors)

    original = gate(model_for_step(0))
    paths = {f'step{step}':model_for_step(step) for step in TRAJECTORY}
    paths['original48'] = TRAIN/'checkpoints/update_000048/huggingface'
    for step in (16,32,48):
        folder = PAPER/f'detach48/RAD-OPD/checkpoints/update_{step:06d}'
        marker = folder/'checkpoint.complete.json'
        if marker.exists() and read(marker).get('exported_model'):
            paths[f'detach{step}'] = folder/'huggingface'
    for label,path in paths.items():
        require(np.array_equal(original,gate(path)),label,'native exit gate changed')
    return dict(parameters=original.size,fp32_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
                checkpoints=list(paths))


def training_audit():
    pool = list(lines(LOOP/'data/short_train_8k.jsonl'))
    keys = [r['problem_sha256'] for r in pool]
    require(len(keys) == len(set(keys)) == 603, len(keys))
    low = BASE/'rad_opd_short8k_tau005_step48_20261209/w0/RAD-OPD/checkpoints/update_000048'
    cfg = read(low/'run_config.json')
    require(cfg['data']['prompt_sampling'] == 'sequential' and cfg['data']['expected_examples'] == 524
            and cfg['algorithm']['rad_tau']['fixed'] == .05 and cfg['distillation']['teacher_steering_weight'] == 0
            and canonical_hash(keys[:524]) == read(low/'checkpoint.complete.json')['data_identity'], low)
    visits = Counter()
    summaries = {}
    segments = [(1,96,TRAIN), (97,128,RAD/'resume_step128/RAD-OPD'),
                (129,192,RAD/'resume_step192/RAD-OPD'), (1,96,EIGHT/'m1'), (1,96,SHORT.parents[3])]
    detach = PAPER/'detach48/RAD-OPD'
    if (detach/'summary.json').exists() and read(detach/'summary.json').get('status')=='completed':
        segments.append((1,48,detach))
    for start, end, path in segments:
        eight = path == EIGHT/'m1'
        width = 8 if eight else 4
        config = read(path/('cfg_resolved.json' if eight else 'resolved_config.json'))
        pool_size = 524 if eight else 390 if path == SHORT.parents[3] else 603
        require(config['data']['expected_examples']==pool_size and
                config['rollout']['max_new_tokens']==(4096 if path==SHORT.parents[3] else 8192),path)
        if path == detach:
            original = read(TRAIN/'resolved_config.json')
            for k in ('algorithm','rollout','distillation','optimization'):
                expected = original[k].copy()
                if k=='algorithm':
                    expected['rad_detach_reused_kv'] = True
                elif k=='optimization':
                    expected['updates'] = 48
                require(expected==config[k],path,k)
        thresholds = [.1,.2,.3,.4,.5,.6,.8,1.][:width]
        require(config['algorithm']['rad_tau']['per_rollout'] == thresholds and
                config['rollout']['sample_seeds'] == list(range(42,42+width)), path)
        report = read(path/('data_meta.json' if eight else 'data_report.json'))
        require(report['usable_prompt_hash'] == canonical_hash(keys[:pool_size]), path)
        tokens = 0
        count = 0
        for i, row in enumerate(lines(path/('samples_r0.jsonl' if eight else 'rollouts_rank0.jsonl'))):
            index = (start-1)*4+i//width
            ref = pool[index % pool_size]
            require((row['update'], row['id'],row['problem_sha256'],row['sample'],row['exit_threshold']) ==
                    (index//4+1,ref['id'],ref['problem_sha256'],i%width,thresholds[i%width]), path, i)
            if path.is_relative_to(RAD) and row['sample'] == 0:
                visits[row['problem_sha256']] += 1
            tokens += len(row['tokens'])
            count += 1
        metrics = list(lines(path/('step_log.jsonl' if eight else 'metrics.jsonl')))
        require([m["update"] for m in metrics] == list(range(1,end+1)), path, "metrics")
        metrics = metrics[start-1:]
        require([m['update'] for m in metrics] == list(range(start,end+1)) and
                tokens == sum(m['response_tokens'] for m in metrics) and count == (end-start+1)*4*width, path)
        summaries[str(path.relative_to(BASE if path.is_relative_to(BASE) else RUNS))] = dict(rollouts=count, tokens=tokens)
    summaries['visits'] = dict(Counter(visits.values()))
    require(summaries['visits']=={1:438,2:165} and len(visits)==603,visits)
    evaluation = [*questions().values(),*lines(BASE_SUITE/'questions.jsonl')]
    require(len(evaluation)==1766, 'incomplete overlap audit')
    _, summaries['overlaps'] = exclude_evaluation_overlaps(pool,evaluation)
    summaries['gate'] = audit_frozen_gate()
    return summaries


def measurements():
    for mode in MODES:
        for step, root in TRAJECTORY.items():
            path = S192 if step == 192 and mode in MODES[2:] else root
            if (path/mode/'responses.summary.json').is_file():
                yield f'step{step}', mode, path/mode
        for name, path in [('eight', EIGHT/'eval_000096'), ('4k', SHORT), ('step192_fp32', S192.with_name('math500_fp32'))]:
            if any((path/mode/filename).is_file() for filename in ('responses.summary.json','responses.agg.json')):
                yield name, mode, path/mode
        yield 'base', mode, (REF10 if mode == MODES[0] else ORIG/('ragged' if mode == MODES[1] else mode))
    yield 'loop96', 'static2', LOOP_EVAL/'math500/static2'
    yield 'base','tau_0.15',REF15
    yield 'base','tau_0.20',ORIG/'ragged'
    yield 'low48','tau_0.10',FIXED_LOW
    for step in range(16,96,16):
        yield f'step{step}', 'static2', EARLY/f'update_{step:06d}'
    for name in ('original48','detach48'):
        path = PAPER/name/'math500/tau_0.10'
        if (path/'responses.summary.json').is_file():
            yield name,'tau_0.10',path


def audit():
    result = dict(training=training_audit(), math={}, differences={})
    print(result['training'], flush=True)
    outcomes, controls = {}, {}
    for name, mode, folder in measurements():
        label = name+'_'+mode
        rows = math_rows(folder,mode)
        if name in ('low48','detach48','original48'):
            controls[name] = {key:{field:r[field] for field in ('correct','executed_token_loops','finish_reason')}
                              for key,r in rows.items()}
        summary = stats(list(rows.values()))
        print(label, summary, flush=True)
        result['math'][label] = dict(path=str(folder.relative_to(ROOT)), **summary)
        outcomes[label] = np.array([int(r['correct']) for r in rows.values()])
    for before, after in [('base','step128'), ('step96','eight'), ('4k','step96'), ('step128','step192'),
                          ('step96','step128'), ('step128','step160'), ('step160','step192'),
                          ('detach48','original48'), ('low48','original48')]:
        for mode in MODES:
            x, y = (outcomes.get(n+'_'+mode) for n in (before,after))
            if x is not None and y is not None:
                result['differences'][f'{after}-{before}_{mode}'] = paired_ci(y-x)
    PAPER.mkdir(exist_ok=True)
    if controls.keys() == {'low48','detach48','original48'}:
        paired = {'original48-'+key:paired_controls(controls[key],controls['original48'])
                  for key in ('low48','detach48')}
        for label, comparison in paired.items():
            require(comparison['gain_pp']==result['differences'][label+'_tau_0.10'],label)
        (PAPER/'paired48.json').write_text(json.dumps(paired,indent=2)+'\n')
    (PAPER/'audit.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    audit()
