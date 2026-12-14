"""Paired fixed/native MATH evaluation with the public Huginn model's KL evaluator."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ep_loop.data import prompt_ids
from ep_loop.evaluation_data import evaluation_verifier, load_evaluation_records
from ep_loop.huginn import HuginnBackend, huginn_module
from ep_loop.inference import generate
from ep_loop.reproducibility import sample_seed

LOOPS = 32
LIMIT = 2048
KL_THRESHOLD = 5e-4


class LatestM4:
    """Contiguous equivalent of latest-m4 for one prefill followed by single-token decode."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.length = 0
        self.filled = Counter()
        self.storage = {}

    def get_seq_length(self):
        return self.length

    def update(self, keys, values, layer):
        i = int(layer)
        n = keys.shape[-2]
        if i == 0:
            self.length += n
        start = self.length-n
        if not 0 <= start < self.length <= self.capacity:
            raise ValueError('KV index outside prompt plus generation budget')
        if i not in self.storage:
            shape = (*keys.shape[:-2], self.capacity, keys.shape[-1])
            self.storage[i] = (keys.new_empty(shape), values.new_empty(shape))
        previous = self.filled[i]
        if previous < start:
            # The same layer one recurrence earlier has already filled all older
            # tokens. This copies through any consecutive skipped recurrences.
            if i < 6 or self.filled[i-4] != self.length:
                raise ValueError('Expected a contiguous four-layer recurrent block')
            for buf, old in zip(self.storage[i], self.storage[i-4], strict=True):
                buf[..., previous:start, :].copy_(old[..., previous:start, :])
        for buf, current in zip(self.storage[i], (keys, values), strict=True):
            buf[..., start:self.length, :].copy_(current)
        self.filled[i] = self.length
        return tuple(buf[..., :self.length, :] for buf in self.storage[i])


class PairedBackend(HuginnBackend):
    def trace(self, ids, loops, cache=None, use_cache=False, **kwargs):
        if use_cache and cache is None:
            cache = LatestM4(ids.shape[1]+LIMIT)
        return super().trace(ids, loops, cache=cache, use_cache=use_cache, **kwargs)


def check_lookup(depths, prompt):
    """Trace the source position, layer and loop of each KV read without model weights."""
    exits = torch.tensor([depths[0]]*prompt + depths[1:], dtype=torch.int32)
    cache = LatestM4(len(exits))
    # Each prompt token shares the first recorded depth. A distinct integer
    # tags each possible (position, loop, layer) for the four-layer block.
    positions = torch.arange(len(exits), dtype=torch.int32) * (4*(LOOPS+1))
    expected = [(positions+4*exits.clamp_max(d)).view(1,1,-1,1) for d in range(LOOPS+1)]
    calls = 0
    for j, depth in enumerate(depths):
        end = prompt+j
        start = end-1 if j else 0
        chunk = expected[0][:,:,start:end]
        for layer in range(2):
            cache.update(chunk,chunk,layer)
        for d in range(1,depth+1):
            for layer in range(4):
                current = chunk+4*d+layer
                key, value = cache.update(current,-current,2+4*(d-1)+layer)
                target = expected[d][:,:,:end]+layer
                if not torch.equal(key,target) or not torch.equal(value,-target):
                    raise ValueError('Unexpected KV source', j, d, layer)
                calls += 1
    return calls


def selection(path):
    questions, meta = load_evaluation_records(path, 500, 'math500')
    return sorted(questions, key=lambda q: q['problem_sha256'])[:32], meta['sha256']


def settings_for(questions, sha, tok):
    encoded = {q['id']:prompt_ids(tok, q, enable_thinking=False, repair_template_newlines=False)
               for q in questions}
    return dict(data_sha256=sha, ids=[q['id'] for q in questions], prompts=encoded,
               threshold=KL_THRESHOLD, temperature=1., top_p=.7, max_new_tokens=LIMIT,
               max_loops=LOOPS, dtype='bfloat16', cache='latest-m4', base_seed=42)


def run(args):
    questions, sha = selection(args.data)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cfg = settings_for(questions, sha, tok)
    encoded = cfg['prompts']
    settings = out/'settings.json'
    with (out/'settings.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if settings.exists():
            if json.loads(settings.read_text()) != cfg:
                raise ValueError('Run inputs or settings changed')
        else:
            tmp = settings.with_suffix('.tmp')
            tmp.write_text(json.dumps(cfg,indent=2)+'\n')
            tmp.replace(settings)
    module = huginn_module(args.model)
    config = module.RavenConfig.from_pretrained(args.model,local_files_only=True)
    if config.test_time_noise or max(map(len,encoded.values()))+LIMIT > config.block_size:
        raise ValueError('Unsupported context or nonzero recurrent noise')
    model, loading = module.RavenForCausalLM.from_pretrained(
        args.model,config=config,local_files_only=True,torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(loading)
    model.eval().requires_grad_(False).to('cuda:0')
    backend = PairedBackend(model, 'none')
    for i, q in enumerate(questions):
        if i % args.shards != args.rank:
            continue
        for mode in ('native','fixed'):
            path = out/f'{i:02d}_{mode}.json'
            if path.exists():
                continue
            seed = sample_seed(42, q['problem_sha256'], 0)
            torch.manual_seed(seed)
            generator = torch.Generator(device=backend.device).manual_seed(seed)
            with torch.inference_mode():
                result = generate(backend,encoded[q['id']],LOOPS,LIMIT,1.,.7,generator,
                                  endpoint=mode,exit_threshold=KL_THRESHOLD)
            depths = result.execution_depths
            if depths != result.exit_depths or not all(1 <= d <= LOOPS for d in depths):
                raise ValueError('Measured execution differs from the readout trace')
            row = dict(id=q['id'],problem_sha256=q['problem_sha256'],sample=0,sampling_seed=seed,
                       mode=mode,depths=depths,tokens=result.token_ids,seconds=result.seconds,
                       text=tok.decode(result.token_ids,skip_special_tokens=False),
                       finish_reason=result.finish_reason,executed_token_loops=result.executed_token_loops)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,ensure_ascii=False)+'\n')
            tmp.replace(path)
            print(i,mode,len(depths),Counter(depths),result.finish_reason,result.seconds,flush=True)


def score(args):
    questions, sha = selection(args.data)
    cfg = json.loads((args.output/'settings.json').read_text())
    tok = AutoTokenizer.from_pretrained(args.model or ROOT/'models/huginn-0125', local_files_only=True)
    if cfg != settings_for(questions, sha, tok):
        raise ValueError('Input snapshot mismatch')
    _, verify = evaluation_verifier('math500')
    stats = {}
    rows = []
    review = []
    for mode in ('fixed','native'):
        hist = Counter()
        results = []
        for i,q in enumerate(questions):
            row = json.loads((args.output/f'{i:02d}_{mode}.json').read_text())
            depths = row['depths']
            if not (row['id'] == q['id'] and row['problem_sha256'] == q['problem_sha256'] and
                    row['mode'] == mode and row['sampling_seed'] == sample_seed(42,q['problem_sha256'],0)
                    and row['sample'] == 0 and 0 < len(depths) == len(row['tokens']) <= LIMIT and
                    tok.decode(row['tokens'],skip_special_tokens=False) == row['text'] and
                    all((1 if mode == 'native' else LOOPS) <= d <= LOOPS for d in depths)
                    and row['executed_token_loops'] == len(cfg['prompts'][q['id']])*depths[0]+sum(depths[1:])):
                raise ValueError((i, mode))
            hist.update(depths[1:])
            if mode == 'native' and args.check_lookup:
                prompt = len(cfg['prompts'][q['id']])
                review.append(dict(id=q['id'],prefill=prompt,decode=len(depths)-1,
                                   layer_calls=check_lookup(depths,prompt)))
            results.append(dict(id=q['id'],mode=mode,length=len(depths),finish_reason=row['finish_reason'],
                                **verify(row['text'],q['answer'],q['messages'])))
        stats[mode] = dict(questions=len(results),correct=sum(r['correct'] for r in results),
                           parsed=sum(bool(r['parsed_answer']) for r in results),
                           depth=sum(k*v for k,v in hist.items())/hist.total(),decode_hist=hist,
                           length=sum(r['length'] for r in results)/len(results),
                           finishes=Counter(r['finish_reason'] for r in results))
        rows.extend(results)
    if review:
        (args.output/'lookup_review.json').write_text(json.dumps(review,indent=2)+'\n')
    (args.output/'scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (args.output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--score',action='store_true')
    parser.add_argument('--check-lookup',action='store_true',help='Verify recorded native KV reads when scoring')
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args = parser.parse_args()
    if args.check_lookup and not args.score:
        parser.error('--check-lookup requires --score')
    if not 0 <= args.rank < args.shards or (not args.score and args.model is None):
        parser.error('Provide a model and a valid shard rank for inference')
    (score if args.score else run)(args)
