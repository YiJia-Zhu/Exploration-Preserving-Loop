"""Run a frozen fixed-depth model on raw few-shot questions, resuming by ID."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ep_loop.fastpath.actor import VllmActor
from ep_loop.gpu_resources import gpu_status
from ep_loop.reproducibility import sample_seed


def generate(actor, tokenizer, path, dest, start, count, samples, cap):
    rows = list(map(json.loads, path.read_text().splitlines()))[start:start+count]
    assert len(rows)==count
    done = {}
    if dest.is_file():
        for x in map(json.loads,dest.read_text().splitlines()):
            key = x['id'], x['sample']
            assert key not in done
            done[key] = x
    jobs = []
    for x in rows:
        ids=tokenizer.encode(x['prompt'],add_special_tokens=False)
        assert len(ids)+cap <= 4096
        assert hashlib.sha256(x['prompt'].encode()).hexdigest()==x['prompt_sha256']
        for i in range(samples):
            seed=sample_seed(42,x['prompt_sha256'],i)
            if (x['id'],i) in done:
                assert done[x['id'],i]['seed']==seed
                continue
            req=dict(input_ids=ids, temperature=1., top_p=.7, seed=seed,
                     max_new_tokens=cap, stop=['\nQ:'])
            jobs.append((x,i,req))
    begin=time.monotonic()
    with dest.open('a', buffering=1) as out:
        for j,r in actor.iter_fixed_responses([item[2] for item in jobs]):
            x,i,req=jobs[j]
            tokens=r['token_ids']
            text=tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            rec=dict(id=x['id'],sample=i,seed=req['seed'],prompt_sha256=x['prompt_sha256'],
                     prompt_tokens=len(req['input_ids']),text=text,**r)
            assert 0<len(tokens)<=cap and r['finish_reason'] in ('length','stop','repetition')
            print(json.dumps(rec,ensure_ascii=False),file=out)
            done[x['id'],i]=rec
            if len(done)%16==0:
                print(dest,len(done),time.monotonic()-begin,flush=True)
    assert len(done)==count*samples


def main():
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('splits',nargs='+',help='name:start:count:samples')
    p.add_argument('--gpu',default='0')
    args=p.parse_args()
    from transformers import AutoTokenizer
    model=ROOT/'models/Ouro-1.4B'
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    output=args.work/'screen'
    output.mkdir(exist_ok=True,parents=True)
    gpu=next(g for g in gpu_status() if g['index']==args.gpu)
    if gpu['processes'] or gpu['memory_used_MiB']>64:
        raise RuntimeError('GPU is occupied')
    with VllmActor(model,gpu['uuid'],output/'actor.log',loops=4,policy='fixed',
                   python_bin=ROOT/'ep_loop_envs/vllm026/bin/python',memory_fraction=.90,
                   max_model_len=4096,attention_backend='FLASHINFER',dtype='bfloat16') as actor:
        print(json.dumps(actor.runtime))
        for split in args.splits:
            name,start,count,samples=split.split(':')
            dest=output/(split.replace(':','_')+'.jsonl')
            generate(actor,tokenizer,args.work/'data'/(name+'.jsonl'),dest,
                     int(start),int(count),int(samples),2048)


if __name__=='__main__':
    main()
