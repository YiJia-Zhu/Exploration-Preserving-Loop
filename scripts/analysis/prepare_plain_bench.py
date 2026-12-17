"""Freeze paired completion prompts separately from local labels and tests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluate_benchmark_suite import (
    BENCHMARK_LIMITS, DATASETS, DEFAULT_BENCHMARKS, FOUR_SAMPLES,
    file_digest, prepare_questions, save_snapshot,
)
from scripts.prepare_nonthinking import question

MODES = ('f4', 'r10', 'f2', 'r40')
WEIGHTS = ('base', 's128')


def prompt_for(q):
    name = q['benchmark']
    assert len(q['messages']) == 1 and q['messages'][0]['role'] == 'user'
    user = q['messages'][0]['content']
    if name == 'HumanEval':
        return 'Q: ' + user.strip() + '\nA:'
    text = user if name == 'GPQA-Diamond' else q['problem']
    return question(q['id'], text, '', name)['prompt']


def prepare(root, data):
    for directory in ['input', 'suite']:
        (root / directory).mkdir(parents=True, exist_ok=True)
    qs = prepare_questions(data, root / 'suite', DEFAULT_BENCHMARKS)
    blocks, jobs, ids = {}, {}, {}
    for name in DEFAULT_BENCHMARKS:
        rows = []
        for q in qs.values():
            if q['benchmark'] != name:
                continue
            key = f'q{len(ids):04d}'
            ids[key] = q['id']
            text = prompt_for(q)
            rows.append(dict(id=key, prompt=text, prompt_sha256=sha256(text.encode()).hexdigest()))
        assert len(rows) == DATASETS[name][1]
        suite = 'code' if name == 'HumanEval' else 'long4' if name in FOUR_SAMPLES else 'long1'
        samples = 4 if name in FOUR_SAMPLES else 1
        for start in range(0, len(rows), 225):
            batch = rows[start:start+225]
            label = f'b{len(blocks):02d}'
            path = root / 'input' / (label + '.jsonl')
            save_snapshot(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in batch))
            blocks[label] = dict(benchmark=name, suite=suite, count=len(batch), start=start,
                                 cap=BENCHMARK_LIMITS[name], samples=samples, sha256=file_digest(path))
            for n, weight in enumerate(WEIGHTS):
                for mode in MODES:
                    key = f'{label}_{n}_{mode}'
                    jobs[key] = dict(block=label, weight=weight, mode=mode, answers=samples*len(batch))
    assert len(ids) == len(set(ids.values())) == len(qs) == 1266
    assert len(jobs) == 80 and sum(j['answers'] for j in jobs.values()) == 13248
    data = dict(questions_sha256=file_digest(root/'suite/questions.jsonl'), ids=ids, blocks=blocks, jobs=jobs)
    save_snapshot(root/'plan.json', json.dumps(data, indent=2)+'\n')
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--data', default=Path('data/rad_opd_benchmarks'), type=Path)
    args = ap.parse_args()
    print(json.dumps(prepare(args.root, args.data)['blocks'], indent=2))
