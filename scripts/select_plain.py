"""Audit teacher responses, then select the first 192 eligible training questions."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer
from ep_loop.inference import verify_integer_response, last_boxed
from ep_loop.reproducibility import sample_seed
from ep_loop.config import load_config,validate_training_config
from ep_loop.data import prepare_training_records

def audit(path, tok):
    source,start,count,samples=path.stem.split('_')
    start,count,samples=int(start),int(count),int(samples)
    inp=path.parent.parent/'data'/(source+'.jsonl')
    rows=list(map(json.loads,inp.read_text().splitlines()))[start:start+count]
    responses=list(map(json.loads,path.open()))
    keys={(r['id'],r['sample']):r for r in responses}
    assert len(keys)==len(responses)==count*samples
    passed=[]
    stats=Counter()
    for row in rows:
        ids=tok.encode(row['prompt'],add_special_tokens=False)
        n=0
        for i in range(samples):
            r=keys[row['id'],i]
            assert r['prompt_sha256']==row['prompt_sha256'] and r['prompt_tokens']==len(ids)
            assert r['seed']==sample_seed(42,r['prompt_sha256'],i)
            tokens=r['token_ids']
            assert tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)==r['text']
            text,marker,_=r['text'].partition('\nQ:')
            if marker:
                assert r['finish_reason']=='stop' and '\nQ:' not in tok.decode(tokens[:-1],skip_special_tokens=True)
            if r['finish_reason']=='stop':
                assert marker or tokens[-1]==tok.eos_token_id
            assert len(tokens)<=2048 and (r['finish_reason']!='length' or len(tokens)==2048)
            stats['boundary' if marker else r['finish_reason']]+=1
            stats['boxed']+=int(bool(last_boxed(text)))
            stats['tokens']+=len(tokens)
            hit=verify_integer_response(text,row['target'])['correct']
            stats['correct']+=hit
            n+=int(hit and r['finish_reason']=='stop')
        stats[f'hits_{n}']+=1
        if n>=2:
            passed.append(row)
    report=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                questions=count,responses=count*samples,passed=len(passed),**stats)
    print(report)
    return passed,report


def main(work):
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Ouro-1.4B',local_files_only=True)
    reports=[]
    eligible=[]
    for path in sorted((work/'screen').glob('*.jsonl')):
        rows,info=audit(path,tok)
        reports.append(info)
        if path.stem.startswith('gsm_'):
            eligible.extend(rows)
    assert sum(r['passed'] for r in reports if r['file'].startswith('dapo_'))<16
    path=work/'data/train.jsonl'
    selected=eligible[:192]
    assert len(set(x['id'] for x in selected))==len(set(x['prompt_sha256'] for x in selected))==192
    content=''.join(json.dumps(dict(id=x['id'],messages=[dict(role='user',content=x['prompt'])],
                                    answer=x['target']),ensure_ascii=False)+'\n' for x in selected)
    if path.exists() and path.read_text()!=content:
        raise ValueError('Existing training set changed')
    path.write_text(content)
    cfg=validate_training_config(load_config(ROOT/'configs/rad_opd_plain.json'))
    records,report=prepare_training_records(cfg,tok,ROOT)
    assert len(records)==192
    for x,r in zip(selected,records,strict=True):
        assert x['id']==r['id'] and tok.encode(x['prompt'],add_special_tokens=False)==r['input_ids']
    result=dict(screen=reports,data_report=report,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                max_prompt_tokens=max(len(x['input_ids']) for x in records))
    (work/'screen/summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(report,result['sha256'],result['max_prompt_tokens'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    main(p.parse_args().work)
