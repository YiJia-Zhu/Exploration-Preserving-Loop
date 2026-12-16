"""Verify fixed-gate exports, prompt order and actual training token counts."""
import argparse
import json
import math
import sys
from pathlib import Path
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ep_loop.repetition import first_repetition_start
from ep_loop.fastpath.rlt_server import question_boundary_width
from ep_loop.data import canonical_hash

def gate(path):
    index=path/'model.safetensors.index.json'
    shards=json.loads(index.read_text())['weight_map'] if index.is_file() else {}
    tensors=[]
    for suffix in ('weight','bias'):
        key='model.early_exit_gate.'+suffix
        with safe_open(path/shards.get(key,'model.safetensors'),framework='pt',device='cpu') as f:
            tensors.append(f.get_tensor(key).float().flatten())
    return torch.cat(tensors)

def audit(work,step):
    train=work/'train'
    model=ROOT/'models/Ouro-1.4B'
    ckpt=train/f'checkpoints/update_{step:06d}'
    marker=json.loads((ckpt/'checkpoint.complete.json').read_text())
    assert marker['completed_updates']==step and marker['exported_model'] and marker['resumable']
    assert torch.equal(gate(model),gate(ckpt/'huggingface')) and gate(model).numel()==2049
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    prompts=list(map(json.loads,(work/'data/train.jsonl').open()))
    assert marker['data_identity']==canonical_hash([canonical_hash(x['messages']) for x in prompts])
    metrics=list(map(json.loads,(train/'metrics.jsonl').open()))[:step]
    items=list(map(json.loads,(train/'rollouts_rank0.jsonl').open()))[:16*step]
    assert len(metrics)==step and len(items)==step*16
    for j,row in enumerate(metrics):
        assert row['update']==j+1 and math.isfinite(row['mean_response_loss'])
        assert math.isfinite(row['gradient_norm']) and row['gradient_norm']>0
        assert row['teacher_executed_loops']==4 and row['teacher_weight_version']=='initial'
        assert sum(r['loss_tokens'] for r in items[j*16:j*16+16])==row['loss_tokens']
    for i,r in enumerate(items):
        q=prompts[i//4]
        assert r['id']==q['id'] and r['sample']==i%4 and r['update']==1+i//16
        assert r['exit_threshold']==[.10,.20,.30,.40][i%4]
        inp=tok.encode(q['messages'][0]['content'],add_special_tokens=False).ids
        ids,d=r['tokens'],r['student_exit_depths']
        assert len(ids)==len(d) and d[0]==4 and set(d)<={1,2,3,4}
        assert r['executed_token_loops']==len(inp)*4+sum(d[1:])
        boundary=question_boundary_width(ids,tok)
        assert boundary==r['boundary_tokens']
        assert '\nQ:' not in tok.decode(ids[:-1],skip_special_tokens=False)
        repeat=first_repetition_start(ids)
        assert repeat==r['repetition_start']
        assert r['loss_tokens']==min(len(ids)-boundary,len(ids) if repeat is None else repeat)
    result=dict(step=step,records=len(items),gate_parameters=2049,gate_frozen=True,
                tokens=sum(len(r['tokens']) for r in items),loss_tokens=sum(r['loss_tokens'] for r in items),
                boundary_stops=sum(r['finish_reason']=='boundary' for r in items),
                repetitions=sum(r['finish_reason']=='repetition' for r in items),
                seconds=sum(x['seconds'] for x in metrics),mean_loss=sum(x['mean_response_loss'] for x in metrics)/step)
    (work/f'audit_step{step}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('step',type=int)
    args=p.parse_args()
    audit(args.work,args.step)
