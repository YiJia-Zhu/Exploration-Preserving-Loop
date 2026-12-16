"""Audit whole plain-text inference groups, score only the current answer, preserve paired IDs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ep_loop.evaluation_data import evaluation_verifier
from ep_loop.reproducibility import sample_seed
from ep_loop.repetition import REPETITION_DETECTION
from scripts.evaluate_plain import digest
from scripts.reproduce_ragged_bbh import score_answer


def audit(work, label, suite, mode, tokenizer):
    folder=work/'eval'/label/suite/mode
    settings=json.loads((folder/'settings.json').read_text())
    data=work/'data'/(suite+'.jsonl')
    cap,ns,n={'bbh':(1024,4,135),'math':(8192,1,500),'dev':(2048,1,32)}[suite]
    fixed=mode.startswith('f')
    loops=int(mode[-1]) if fixed else 4
    tau=1. if fixed else int(mode[1:])/100
    assert (settings['mode'],settings['cap'],settings['suite'],settings['samples'])==(mode,cap,suite,ns)
    assert (settings['temperature'],settings['top_p'],settings['seed'],settings['dtype'])==(1.,.7,42,'bfloat16')
    assert settings['repetition']==REPETITION_DETECTION and settings['stop']==['\nQ:']
    assert settings['loops']==loops and settings['threshold']==tau and digest(data)==settings['data_sha256']
    model=ROOT/'models/Ouro-1.4B' if label=='base' else work/'train/checkpoints'/f'update_{int(label[1:]):06d}'/'huggingface'
    assert any(k.endswith('.safetensors') for k in settings['model_hashes'])
    for name,h in settings['model_hashes'].items():
        assert Path(name).name==name and digest(model/name)==h, name
    rows=list(map(json.loads,(folder/'answers.jsonl').open()))
    keyed={(r['id'],r['sample']):r for r in rows}
    assert len(rows)==len(keyed)==ns*n
    inputs=list(map(json.loads,data.open()))
    assert len(inputs)==n and len(set(x['id'] for x in inputs))==n
    if suite!='bbh':
        _,verify=evaluation_verifier('math500' if suite=='math' else 'integer')
    results=[]
    byq=defaultdict(list)
    for q in inputs:
        ids=tokenizer.encode(q['prompt'],add_special_tokens=False)
        assert hashlib.sha256(q['prompt'].encode()).hexdigest()==q['prompt_sha256']
        for i in range(ns):
            r=keyed[q['id'],i]
            assert r['seed']==sample_seed(42,q['prompt_sha256'],i) and r['prompt_sha256']==q['prompt_sha256']
            t,d=r['token_ids'],r['exit_depths']
            assert 0<len(t)==len(d)<=cap and d[0]==loops
            assert set(d)<=({loops} if fixed else {1,2,3,4})
            assert r['prompt_tokens']==len(ids) and r['executed_token_loops']==loops*len(ids)+sum(d[1:])
            assert tokenizer.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False)==r['text']
            text,sep,_=r['text'].partition('\nQ:')
            assert bool(sep)==(r['finish_reason']=='boundary')
            if sep:
                assert '\nQ:' not in tokenizer.decode(t[:-1],skip_special_tokens=True)
            if suite=='bbh':
                parsed,hit=score_answer(text,q['target'])
            else:
                ans=verify(text,q['target'])
                parsed,hit=ans.get('parsed_answer',ans.get('parsed_integer')),bool(ans['correct'])
            byq[q['id']].append(hit)
            results.append(dict(id=q['id'],task=q['task'],sample=i,seed=r['seed'],correct=hit,
                               parsed=parsed,target=q['target'],length=len(t),decode=sum(d[1:]),
                               cost=r['executed_token_loops'],finish=r['finish_reason']))
    summary=dict(label=label,suite=suite,mode=mode,questions=n,answers=len(rows),
                 p1=mean(mean(v) for v in byq.values()),p4=mean(any(v) for v in byq.values()) if ns==4 else None,
                 depth=sum(r['decode'] for r in results)/sum(r['length']-1 for r in results),
                 cost=mean(r['cost'] for r in results),length=mean(r['length'] for r in results),
                 missing=sum(r['parsed'] is None for r in results),finishes=dict(Counter(r['finish'] for r in results)),
                 sha256=digest(folder/'answers.jsonl'))
    (folder/'scores.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('groups',nargs='+',help='label/suite/mode')
    args=parser.parse_args()
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Ouro-1.4B',local_files_only=True)
    for group in args.groups:
        audit(args.work,*group.split('/'),tok)
