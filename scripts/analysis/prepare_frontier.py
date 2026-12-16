"""Freeze only tokenized questions and prompt fingerprints. Keep labels local."""
import json
import sqlite3
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from ep_loop.data import prompt_ids
from ep_loop.evaluation_data import load_evaluation_records
from ep_loop.reproducibility import sample_seed
from scripts.evaluate_frontier import digest
from scripts.reproduce_ragged_bbh import load_bbh

RUNS = ROOT / 'ep_loop_runs'
WORK = RUNS / 'fig1_20261216'
MATH = ROOT / 'data/rad_opd_benchmarks/MATH-500/test.jsonl'
BBH = ROOT / 'data/bbh_frontier/eval.jsonl'


def freeze(suite):
    math = suite == 'm'
    model = ROOT/'models'/('Ouro-1.4B-Thinking' if math else 'Ouro-1.4B')
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if math:
        records, _ = load_evaluation_records(MATH, 500, 'math500')
        questions = [dict(id=q['id'], fingerprint=q['problem_sha256'], input_ids=prompt_ids(tok, q))
                     for q in records]
        ref = json.loads((RUNS/'paper_20261213/audit.json').read_text())['math']['base_tau_0.10']
        paired = {}
        for r in map(json.loads, (ROOT/ref['path']/'responses.jsonl').open()):
            length = (r['executed_token_loops'] - sum(r['actual_execution_depths'][1:])) / 4
            paired[r['id'], r['sample']] = r['problem_sha256'], r['sampling_seed'], length
    else:
        records, _ = load_bbh(BBH)
        questions = [dict(id=q['id'], fingerprint=q['prompt_sha256'],
                          input_ids=tok.encode(q['prompt'], add_special_tokens=False)) for q in records]
        paired = {}
        for engine, arm in [('rlt', 'ragged_0.20'), ('native', 'native_0.20')]:
            db = RUNS/f'ragged_bbh_{engine}_1p4b/shard_00.sqlite'
            with sqlite3.connect(db.as_uri()+'?mode=ro', uri=True) as con:
                old = [json.loads(t[0]) for t in con.execute('select payload from responses where arm=?', (arm,))]
            controls = {(r['id'], r['sample']): (r['prompt_sha256'], r['seed'], r['prompt_tokens']) for r in old}
            assert not paired or paired == controls
            paired = controls
    assert paired == {(q['id'], i): (q['fingerprint'], sample_seed(42, q['fingerprint'], i), len(q['input_ids']))
                      for q in questions for i in range(1 if math else 4)}
    data = dict(suite=suite, model={n:digest(model/n) for n in ('model.safetensors','config.json','tokenizer.json')},
                questions=questions)
    dest = WORK/f'{suite}.json'
    dest.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(data, separators=(',', ':')) + '\n'
    if dest.exists():
        assert dest.read_text() == content
    else:
        dest.write_text(content)
    print(dest, digest(dest), len(paired), max(len(q['input_ids']) for q in questions), data['model'])


if __name__ == '__main__':
    for suite in ('m','b'):
        freeze(suite)
