"""Check that the RA reference training saw the original 128-step prompt sequence."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ep_loop.config import load_config
from ep_loop.data import canonical_hash, prepare_training_records, prompt_ids
from ep_loop.ragged_aware import load_references, validate_ra_config
from scripts.analysis.paper_data import RAD, lines, read, tokenizer, questions
from scripts.analysis.prepare_additions import WORK, REFERENCE, source
from scripts.analysis.score_plain_bench import save
from scripts.evaluate_benchmark_suite import checkpoint_manifest


def match():
    cfg = validate_ra_config(load_config('configs/ragged_aware_matched128.json'))
    rad = RAD/'resume_step128/RAD-OPD'
    other = read(rad/'resolved_config.json')
    for k in ('model','optimization','seed'):
        assert cfg[k] == other[k]
    for k in ('prompts_per_batch','responses_per_prompt','max_new_tokens'):
        assert cfg['rollout'][k] == other['rollout'][k]
    qs, report = prepare_training_records(cfg,tokenizer(),ROOT)
    assert len(qs)==603 and report==read(rad/'data_report.json')
    refs = load_references(ROOT,cfg['ragged_aware']['reference_logs'],qs,4)
    ordered = [refs[q['problem_sha256'],i] for q in qs for i in range(4)]
    report.update(reference_hash=canonical_hash(ordered),reference_responses=len(ordered),
                  retokenized_responses=sum(isinstance(v,str) for v in ordered))
    pairs = []
    for path in (RAD/'RAD-OPD',rad):
        for r in lines(path/'rollouts_rank0.jsonl'):
            i = len(pairs)
            q = qs[i//4]
            assert (r['update'],r['id'],r['problem_sha256'],r['sample']) == (
                1+i//16,q['id'],q['problem_sha256'],i%4)
            pairs.append(r['id'])
    assert len(pairs)==2048 and len(ordered)==2412
    manifest = dict(data=report,ids=pairs[::4])
    if (WORK/'matched_ra.json').exists():
        assert manifest==read(WORK/'matched_ra.json')
    else:
        save(WORK/'matched_ra.json',manifest)
    return cfg,manifest


def read_gate(folder):
    from safetensors import safe_open
    index = folder/'model.safetensors.index.json'
    mapping = read(index)['weight_map'] if index.exists() else {}
    values = {}
    for suffix in ('bias','weight'):
        name = 'model.early_exit_gate.'+suffix
        with safe_open(folder/mapping.get(name,'model.safetensors'), framework='pt',device='cpu') as f:
            values[name] = f.get_tensor(name).float()
    return values


def audit_metrics(metrics,rad,ids):
    assert len(metrics)==len(rad)==128 and len(ids)==512
    for i,(m,b) in enumerate(zip(metrics,rad,strict=True)):
        assert m['update']==b['update']==i+1 and m['responses']==b['responses']==16
        assert m['question_ids']==ids[4*i:4*i+4] and m['learning_rate']==b['learning_rate']
        assert m['branch']==('ragged' if i%2 else 'dense') and 0<m['loss_tokens']<=16*8192
        assert all(math.isfinite(m[x]) and m[x]>=0 for x in (
            'mean_token_ce','gradient_norm','mean_token_loss','seconds'))
        assert math.isclose(sum(m['exit_depth_fractions']),1,abs_tol=1e-4)
        if i%2:
            assert m['global_prior_kl'] is None
        else:
            assert math.isfinite(m['global_prior_kl'])
    return dict(branches=dict(Counter(m['branch'] for m in metrics)),
                loss_tokens=sum(m['loss_tokens'] for m in metrics),
                max_grad_norm=max(m['gradient_norm'] for m in metrics),
                update_seconds=sum(m['seconds'] for m in metrics))


def runner_inputs(cfg,manifest):
    """Regenerate the training targets from the original teacher output, in order."""
    from scripts.runner_privacy import sanitize_config_dict
    prepared = WORK/'m3'
    expected = sanitize_config_dict(cfg,run_name='exp_1712c')
    expected['data']['train_path'] = 'runs/exp_1712b/m3/inputs.jsonl'
    expected['ragged_aware']['reference_logs'] = ['runs/exp_1712b/m3/targets.jsonl']
    assert expected == read(prepared/'cfg_in.json')
    tok = tokenizer()
    qs,_ = prepare_training_records(cfg,tok,ROOT)
    refs = load_references(ROOT,cfg['ragged_aware']['reference_logs'],qs,4)
    assert [q['id'] for q in qs[:512]] == manifest['ids']
    assert list(lines(prepared/'inputs.jsonl')) == [
        dict(id=str(i),messages=q['messages']) for i,q in enumerate(qs)]
    targets = []
    for i,row in enumerate(lines(prepared/'targets.jsonl')):
        key = qs[i//4]['problem_sha256'],i%4
        assert (row['problem_sha256'],row['sample']) == key
        answer = refs[key]
        tokens = tok.encode(answer,add_special_tokens=False) if isinstance(answer,str) else answer
        assert tokens == row['tokens'] and tokens
        targets.append(tokens)
    assert len(targets) == len(refs) == 2412
    data = dict(manifest['data'],reference_hash=canonical_hash(targets),retokenized_responses=0)
    assert read(prepared/'checks.json') == dict(
        prompt_hash=data['usable_prompt_hash'],token_hash=data['reference_hash'],
        input_hash=canonical_hash([x['input_ids'] for x in qs]))
    cap = cfg['rollout']['max_new_tokens']
    lengths = [sum(min(cap,len(t)) for t in targets[i:i+16]) for i in range(0,2048,16)]
    return expected,data,lengths


def restore_ids(metrics,ids,lengths):
    result = []
    for i,(row,n) in enumerate(zip(metrics,lengths,strict=True)):
        indices = list(range(4*i,4*i+4))
        assert row['question_ids'] == list(map(str,indices)) and row['loss_tokens']==n
        restored = dict(row,question_ids=[ids[j] for j in indices])
        restored['global_prior_kl'] = restored.pop('prior_reg_kl')
        result.append(restored)
    return result


def verify(runner=False,hf_only=False):
    from transformers import AutoTokenizer
    cfg,manifest = match()
    if runner:
        cfg,data,lengths = runner_inputs(cfg,manifest)
        path = WORK/'remote186/fit'
        summary = read(path/'run_summary.json')
        assert cfg == read(path/'cfg_resolved.json')
        assert data == read(path/'data_meta.json')
        metrics = restore_ids(lines(path/'step_log.jsonl'),manifest['ids'],lengths)
        root,prefix,marker,config,rng = path/'ckpts','step_','ckpt.done.json','ckpt_cfg.json','rng_state.pt'
    else:
        path = WORK/'train'
        summary = read(path/'summary.json')
        data = manifest['data']
        assert cfg == read(path/'resolved_config.json')
        assert data == read(path/'data_report.json')
        metrics = list(lines(path/'metrics.jsonl'))
        root,prefix,marker,config,rng = (path/'checkpoints','update_','checkpoint.complete.json',
                                         'run_config.json','sampling_state.pt')
    assert summary['completed_updates']==128 and summary['status']=='completed'
    assert summary['data_report']==data
    stats = audit_metrics(metrics,list(lines(RAD/'resume_step128/RAD-OPD/metrics.jsonl')),manifest['ids'])
    stats.update(data=data,config_hash=canonical_hash(cfg),step_ids_hash=canonical_hash(manifest['ids']))
    last = root/(prefix+'000128')
    assert (root/'latest').samefile(last)
    if not hf_only:
        for name in (rng,'extra_state_world_size_1_rank_0.pt','model_world_size_1_rank_0.pt',
                     'optim_world_size_1_rank_0.pt'):
            assert (last/name).is_file() and (last/name).stat().st_size>0
    for i in range(16,129,16):
        ckpt = root/f'{prefix}{i:06d}'
        info=read(ckpt/marker)
        assert read(ckpt/config) == cfg and info['world_size']==1 and info['training_backend']=='verl'
        assert info['exported_model'] and info['resumable'] and info['completed_updates']==i
        assert info['data_identity']==canonical_hash([data['usable_prompt_hash'],data['reference_hash']])
        assert info['config_hash']==canonical_hash(cfg)
    model = last/'huggingface'
    conf,hashes=checkpoint_manifest(model)
    assert conf['total_ut_steps']==4 and set(hashes)=={p.name for p in REFERENCE.iterdir() if p.is_file()}
    if runner:
        manifest_file = WORK/'remote186/step128.sha256'
        expected = {name.removeprefix('./huggingface/'):sha for sha,name in (
            line.split() for line in manifest_file.read_text().splitlines()) if name.startswith('./huggingface/')}
        assert hashes==expected
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert all(prompt_ids(tokenizer(),q)==prompt_ids(tok,q) for q in source()[:len(questions())])
    original=read_gate(ROOT/'models/Ouro-1.4B-Thinking')
    gate=read_gate(model)
    stats['gate_change']=max((gate[k]-v).abs().max().item() for k,v in original.items())
    assert 0<stats['gate_change']<float('inf')
    stats['hashes']=hashes
    save(WORK/'release/ra128.all',''.join(f'{v}  {k}\n' for k,v in hashes.items()))
    save(WORK/('verified_ra_hf.json' if hf_only else 'verified_ra.json'),stats)
    print(stats['branches'],stats['loss_tokens'],stats['gate_change'],len(hashes),'files')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--runner',action='store_true')
    ap.add_argument('--hf-only',action='store_true',help='Verify the complete exported model while optimizer files are transferring')
    args = ap.parse_args()
    if args.preflight:
        cfg,manifest = match()
        if args.runner:
            cfg,data,lengths = runner_inputs(cfg,manifest)
            print(canonical_hash(cfg),data,sum(lengths))
        else:
            print(manifest['data'])
    else:
        verify(args.runner,args.hf_only)
