"""Freeze the extra Thinking comparisons, including the 8K outputs safe to reuse."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.paper_data import (LOOP_EVAL, PAPER, RAD, RUNS, digest, lines, math_rows,
                                         prompt_ids, questions, read, sample_seed, tokenizer)
from scripts.evaluate_benchmark_suite import BENCHMARK_LIMITS, FOUR_SAMPLES, save_snapshot
from scripts.evaluate_paired_blocks import validate

WORK = RUNS/'extra_20261217'
REFERENCE = RAD/'resume_step128/RAD-OPD/checkpoints/update_000128/huggingface'
OLD = LOOP_EVAL/'benchmark_suite/static2'
MATH = 'MATH-500'


def freeze(path, data):
    save_snapshot(path, json.dumps(data, ensure_ascii=False, separators=(',', ':'))+'\n')
    return digest(path)


def release(path):
    return {Path(f).name: sha for sha, f in (s.split() for s in path.read_text().splitlines())}


def loop_release():
    """Restore the original recurrence limit without modifying the trained checkpoint."""
    from safetensors import safe_open
    src = LOOP_EVAL.parents[2]/'checkpoints/update_000096/huggingface'
    dest = WORK/'models/l96'
    dest.mkdir(parents=True,exist_ok=True)
    (WORK/'release').mkdir(exist_ok=True)
    def inspect(folder):
        sizes, gate = {}, {}
        for path in folder.glob('*.safetensors'):
            with safe_open(path,framework='pt',device='cpu') as model:
                for name in model.keys():
                    assert name not in sizes
                    sizes[name] = model.get_slice(name).get_shape()
                    if 'early_exit_gate' in name:
                        gate[name] = model.get_tensor(name).float()
        return sizes, gate
    sizes, gate = inspect(src)
    ref, initial = inspect(ROOT/'models/Ouro-1.4B-Thinking')
    assert sizes == ref and gate.keys() == initial.keys() and len(gate) == 2
    assert all(v.equal(initial[k]) for k,v in gate.items())
    manifest = []
    for name, sha in sorted(read(OLD/'settings.json')['checkpoint_sha256'].items()):
        assert Path(name).name == name and digest(src/name) == sha
        if name == 'config.json':
            cfg = read(src/name)
            assert cfg['total_ut_steps'] == 2
            cfg['total_ut_steps'] = 4
            assert not (dest/name).is_symlink()
            save_snapshot(dest/name, json.dumps(cfg,indent=2)+'\n')
            sha = digest(dest/name)
        else:
            if not (dest/name).exists():
                (dest/name).symlink_to(src/name)
            assert (dest/name).samefile(src/name)
        manifest.append(f'{sha}  {name}\n')
    save_snapshot(WORK/'release/l96.all',''.join(manifest))


def source():
    q = [dict(r, benchmark=MATH) for r in questions().values()]
    path = PAPER/'base_inputs/questions.jsonl'
    assert digest(path) == read(OLD/'settings.json')['questions_sha256']
    assert digest(path) == '756f72189e501814937be257ad28e2fa07ee8570de9d93818fb2d3b016b8543e'
    q.extend(lines(path))
    assert len(q) == len({r['id'] for r in q}) == 1766
    return q


def block(model_hashes, mode, threshold, cap, context, slots, jobs):
    v = dict(hashes=model_hashes, mode=mode, threshold=threshold, cap=cap,
             context=context, slots=slots, jobs=jobs)
    validate(v)
    return v


def prepare():
    from transformers import AutoTokenizer
    (WORK/'input').mkdir(parents=True, exist_ok=True)
    loop_release()
    qs = source()
    old = read(OLD/'settings.json')
    base = read(RUNS/'fig1_20261216/m.json')
    hashes = dict(orig=base['model'], rad=release(PAPER/'selected_step128.sha256'),
                  loop=release(WORK/'release/l96.all'))
    assert len(hashes['loop']) == len(hashes['rad']) == 13
    assert {**old['checkpoint_sha256'], 'config.json':hashes['loop']['config.json']} == hashes['loop']
    assert read(WORK/'models/l96/config.json') == dict(read(LOOP_EVAL.parents[2]/
                'checkpoints/update_000096/huggingface/config.json'), total_ut_steps=4)
    for name, sha in hashes['rad'].items():
        assert digest(REFERENCE/name) == sha
    assert old['max_new_tokens'] == 8192 and old['temperature'] == 1 and old['top_p'] == .7
    assert old['max_loops'] == 2 and old['base_seed'] == 42
    length = {}
    prior = {}
    for r in lines(OLD/'responses.jsonl'):
        key = (r['id'], r['sample'])
        assert key not in prior and r['max_loops'] == 2
        assert r['response_tokens'] == len(r['token_ids']) and 0 < r['response_tokens'] <= 8192
        assert r['finish_reason'] in ('length', 'stop', 'repetition')
        if r['finish_reason'] == 'length':
            assert r['response_tokens'] == 8192
        prior[key] = (r['sampling_seed'], r['benchmark'])
        length[key] = r['finish_reason'] == 'length'
    assert len(prior) == 1656
    assert len(math_rows(LOOP_EVAL/'math500/static2','static2')) == 500
    tok = AutoTokenizer.from_pretrained(WORK/'models/l96',local_files_only=True)
    ref = AutoTokenizer.from_pretrained(REFERENCE,local_files_only=True)
    entries, reused = {}, []
    for i,q in enumerate(qs):
        name = q['benchmark']
        encoded = prompt_ids(tokenizer(),q)
        assert encoded == prompt_ids(tok,q) == prompt_ids(ref,q)
        fp = q['problem_sha256']
        if i < 500:
            assert base['questions'][i] == dict(id=q['id'], fingerprint=fp, input_ids=encoded)
        for s in range(4 if name in FOUR_SAMPLES else 1):
            j = dict(id=i, sample=s, fingerprint=fp, input_ids=encoded)
            entries.setdefault(name, []).append(j)
            if i < 500:
                continue
            key = q['id'],s
            assert prior.pop(key) == (sample_seed(42,fp,s),name)
            if name == 'HumanEval' or not length[key]:
                reused.append([i,s])
    assert not prior and len(reused) == 843
    skip = set(map(tuple,reused))
    ctx = max(len(q['input_ids']) for n,jobs in entries.items() if n!=MATH for q in jobs)+16384
    assert ctx == 19347
    plan = {}
    def add(tag, model, mode, tau, name, jobs):
        math = name == MATH
        cap = 8192 if math else BENCHMARK_LIMITS[name]
        context = max(len(q['input_ids']) for q in entries[name])+8192 if math else ctx
        slots = (8 if math else 4) if mode=='r' else (3 if mode=='f4' else 6)
        size = 125 if math else 84 if mode=='r' else 180
        for start in range(0,len(jobs),size):
            group = jobs[start:start+size]
            key = f'{tag}_{list(entries).index(name):02d}_{start:04d}'
            data = block(hashes[model],mode,tau,cap,context,slots,group)
            sha = freeze(WORK/'input'/(key+'.json'), data)
            assert key not in plan
            plan[key] = dict(name=name, model=model, mode=mode, tau=tau, cap=cap,
                             answers=len(group),sha256=sha)
    add('o60','orig','r',.60,MATH,entries[MATH])
    add('s05','rad','r',.05,MATH,entries[MATH])
    for name, jobs in entries.items():
        add('l10','loop','r',.1,name,jobs)
        add('l40','loop','r',.4,name,jobs)
        add('lf4','loop','f4',None,name,jobs)
        if name!=MATH:
            add('lf2','loop','f2',None,name,[q for q in jobs if (q['id'],q['sample']) not in skip])
    assert sum(x['answers'] for x in plan.values()) == 8281
    freeze(WORK/'plan.json',dict(jobs=plan,ids=[q['id'] for q in qs], reused=reused,
                source_sha256=digest(OLD/'responses.jsonl'),score_sha256=digest(OLD/'scores.jsonl')))
    print(len(plan), 'blocks',sum(x['answers'] for x in plan.values()),'new answers')


if __name__ == '__main__':
    prepare()
