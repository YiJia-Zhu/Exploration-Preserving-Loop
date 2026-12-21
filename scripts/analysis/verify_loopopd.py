"""Check the Step 96 LoopOPD training log and exports without rerunning generation."""
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ep_loop.data import canonical_hash
from scripts.analysis.paper_data import digest, lines, read, require
from scripts.analysis.prepare_additions import OLD, WORK, release
from scripts.analysis.score_plain_bench import save


def verify_training(pool, metrics, rollouts):
    require(len(pool)==603 and len(metrics)==96, 'wrong run')
    seen = set()
    lengths = Counter()
    valid = Counter()
    finishes = Counter()
    for r in rollouts:
        step = r['update']
        require(1<=step<=96 and r['sample'] in range(4), step)
        key = (step, r['id'], r['sample'])
        require(key not in seen, 'duplicate rollout', key)
        seen.add(key)
        q = {x['id']: x for x in pool[4*(step-1):4*step]}[r['id']]
        require(r['problem_sha256']==q['problem_sha256'], key)
        n = len(r['tokens'])
        require(0<n<=8192 and r['student_exit_depths']==[2]*n, 'student depth', key)
        require(r['finish_reason']!='length' or n==8192, 'invalid cap', key)
        require(0<=r['loss_tokens']<=n, 'loss mask', key)
        lengths[step] += n
        valid[step] += r['loss_tokens']
        finishes[r['finish_reason']] += 1
    require(len(seen)==1536, 'rollout count',len(seen))
    for step,r in enumerate(metrics,1):
        require(r['update']==step and r['generated_responses']==16,step)
        require(r['student_executed_loops']==2 and r['teacher_executed_loops']==4,step)
        require(r['teacher_weight_version']=='initial' and r['teacher_distribution']=='full_vocab',step)
        require(r['response_tokens']==lengths[step] and r['loss_tokens']==valid[step],step)
        require(r['learning_rate']==1e-6 and 0<r['gradient_norm']<math.inf,step)
        require(0<=r['mean_response_loss']<math.inf,step)
    return dict(steps=len(metrics),rollouts=len(seen),unique_prompts=len({k[1] for k in seen}),
                tokens=sum(lengths.values()),loss_tokens=sum(valid.values()),finishes=dict(finishes),
                mean_loss_per_16=[statistics.mean(r['mean_response_loss'] for r in metrics[i:i+16])
                                  for i in range(0,len(metrics),16)])


def verify_weights(checkpoint, base, exported):
    state = torch.load(checkpoint/'model_world_size_1_rank_0.pt', map_location='cpu',
                       weights_only=True, mmap=True)
    require(len(state)==269, 'unexpected tensor count')
    hf = checkpoint/'huggingface'
    config = read(hf/'config.json')
    require(config['total_ut_steps']==2 and read(exported/'config.json')==dict(config,total_ut_steps=4),
            'recurrence override')
    original = read(OLD/'settings.json')['checkpoint_sha256']
    manifest = release(WORK/'release/l96.all')
    require(manifest==dict(original,**{'config.json':digest(exported/'config.json')}),'release')
    for name,sha in original.items():
        require(digest(hf/name)==sha and (name=='config.json' or (hf/name).samefile(exported/name)),name)
    unchanged = []
    maximum = 0.
    with safe_open(base/'model.safetensors', framework='pt', device='cpu') as initial:
        require(set(initial.keys())==state.keys(), 'base and checkpoint schemas')
        for shard in sorted(hf.glob('*.safetensors')):
            with safe_open(shard, framework='pt', device='cpu') as model:
                for k in model.keys():
                    weight = model.get_tensor(k)
                    raw = state.pop(k)
                    require(raw.dtype==weight.dtype and torch.equal(weight, raw), k)
                    old = initial.get_tensor(k)
                    require(old.shape==weight.shape,k)
                    diff = 0.
                    for a,b in zip(weight.flatten().split(2**21),old.flatten().split(2**21),strict=True):
                        value = (a.float()-b.float()).abs().max().item()
                        require(math.isfinite(value), k)
                        diff = max(diff,value)
                    maximum = max(maximum,diff)
                    if diff==0:
                        unchanged.append(k)
    require(not state and all('early_exit_gate' in k for k in unchanged) and len(unchanged)==2,unchanged)
    return dict(matched=269,changed_from_initial=269-len(unchanged),unchanged=unchanged,max_abs_change=maximum)


def verify():
    folder = OLD.parents[4]
    ckpt = folder/'checkpoints/update_000096'
    info = read(ckpt/'checkpoint.complete.json')
    cfg = read(folder/'resolved_config.json')
    require(cfg==read(ckpt/'run_config.json') and info['config_hash']==canonical_hash(cfg), 'configuration')
    require(info['completed_updates']==96 and info['exported_model'], 'step')
    require(info['data_identity']==read(folder/'data_report.json')['usable_prompt_hash'], 'data identity')
    require(Path(read(OLD.parents[1]/'math500/static2/responses.summary.json')['checkpoint']).resolve()==
            (ckpt/'huggingface').resolve(),'MATH checkpoint')
    pool = list(lines(ROOT/cfg['data']['train_path']))
    result = verify_training(pool,list(lines(folder/'metrics.jsonl')),lines(folder/'rollouts_rank0.jsonl'))
    result['weights'] = verify_weights(ckpt,ROOT/cfg['model']['path'],WORK/'models/l96')
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    result = verify()
    save(WORK/'verified_loopopd.json',result)
    print(json.dumps(result,indent=2))
