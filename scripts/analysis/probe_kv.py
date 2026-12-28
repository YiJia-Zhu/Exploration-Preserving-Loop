"""Measure the prediction change from substituting shallow KV under fixed Ouro readouts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import time

import torch

from paper_data import PAPER, RAD, REF10, ROOT, TRAIN, digest, math_rows, prompt_ids, require, tokenizer
from ep_loop.ouro import load_ouro
from ep_loop.ragged import replay_trace


def model_for_step(step):
    if not step:
        return ROOT/'models/Ouro-1.4B-Thinking'
    base = TRAIN if step == 96 else RAD/('resume_step128' if step == 128 else 'resume_step192')/'RAD-OPD'
    return base/'checkpoints'/f'update_{step:06d}'/'huggingface'


@torch.no_grad()
def compare(model, row, refresh_layer=None):
    prompt = prompt_ids(tokenizer(), row)
    n = min(2048, row['response_tokens']-1)
    # Prediction index 0 uses the last prompt position. Decode starts at index 1.
    ids = torch.tensor([prompt + row['tokens'][:n]], device=model.device)
    exits = torch.tensor(row['actual_execution_depths'][:n+1], device=model.device)
    indices = torch.arange(32, n+1, 32, device=model.device)
    if indices.numel() == 0:
        return []
    distributions = []
    for full in (False, True):
        trace = replay_trace(model, ids, 4, len(prompt)-1, exits, full_kv=full,
                             refresh_layer=refresh_layer)
        logits = model.head(trace.states[0][indices])
        distributions.append(logits.double().log_softmax(-1))
    ragged, dense = distributions
    kl = (ragged.exp() * (ragged-dense)).sum(-1)
    require(torch.isfinite(kl).all() and kl.min() >= -1e-10, row['id'])
    return [dict(position=k, depth=int(exits[k]), kl=value)
            for k, value in zip(indices.tolist(), kl.tolist(), strict=True)]


def summarize(rows):
    bins = defaultdict(list)
    for row in rows:
        values = defaultdict(list)
        for point in row['points']:
            values[(point['position']-1)//512].append(point['kl'])
        for i, points in values.items():
            bins[i].append(mean(points))
    return [dict(start=i*512+1, end=(i+1)*512, questions=len(bins[i]),
                 mean_kl=mean(bins[i]) if bins[i] else None) for i in range(4)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, required=True, choices=[0,96,128,160,192])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--threads', type=int, default=20)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--refresh-layer', type=int, choices=range(24))
    parser.add_argument('--output-name', help='Output directory name under paper/probe')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint = args.checkpoint.resolve() if args.checkpoint else model_for_step(args.step)
    rows = sorted(math_rows(REF10, 'tau_0.10').values(), key=lambda r: r['problem_sha256'])[:24]
    label = args.output_name or f'step{args.step}'
    out = PAPER/'probe'/label
    out.mkdir(parents=True, exist_ok=True)
    config = dict(step=args.step, source_sha256=digest(REF10/'responses.jsonl'),
                  checkpoint_sha256={p.name: digest(p) for p in sorted(checkpoint.glob('*.safetensors'))},
                  device=args.device, dtype='float32', kl_dtype='float64', threads=args.threads,
                  refresh_layer=args.refresh_layer, torch=torch.__version__, interval=32,
                  max_decode=2048, ids=[r['id'] for r in rows])
    filename = out/'settings.json'
    if filename.exists():
        require(json.loads(filename.read_text()) == config, filename)
    filename.write_text(json.dumps(config,indent=2)+'\n')
    model, _ = load_ouro(checkpoint, args.device, 'none', False)
    model.model.eval().requires_grad_(False)
    measured = []
    for i, row in enumerate(rows):
        path = out/(row['problem_sha256']+'.json')
        if not path.exists():
            started = time.monotonic()
            points = compare(model, row, args.refresh_layer)
            record = {k: row[k] for k in ('id','problem_sha256','sampling_seed','response_tokens')}
            record.update(points=points,seconds=time.monotonic()-started)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(record,indent=2)+'\n')
            tmp.replace(path)
        data = json.loads(path.read_text())
        require(data['id'] == row['id'] and len(data['points']) == min(2048,row['response_tokens']-1)//32, path)
        measured.append(data)
        print(i+1,row['id'],len(data['points']),round(data['seconds'],1),flush=True)
    result = summarize(measured)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    main()
