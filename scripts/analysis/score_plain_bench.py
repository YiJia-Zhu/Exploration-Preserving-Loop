"""Validate returned label-free shards and score against local references only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import logging
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ep_loop.evaluation_data import evaluation_verifier
from ep_loop.inference import last_boxed, verify_integer_response
from ep_loop.repetition import REPETITION_DETECTION, has_repeating_suffix
from ep_loop.reproducibility import sample_seed
from scripts.evaluate_benchmark_suite import (
    INTEGER_TASKS, check_sandbox, humaneval_score, file_digest,
)
from scripts.analysis.prepare_plain_bench import prepare, prompt_for


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    with file.open(encoding='utf-8') as stream:
        return list(map(json.loads, stream))


def save(file, data):
    tmp = file.with_suffix(file.suffix+'.tmp')
    tmp.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(file)


def grade(q, text, math_score, sandbox):
    name = q['benchmark']
    text = text.partition('\nQ:')[0]
    if name in INTEGER_TASKS:
        return verify_integer_response(text, q['answer'], q['messages'])
    if name == 'HumanEval':
        if not sandbox:
            raise RuntimeError('HumanEval requires the local sandbox')
        return humaneval_score(q, text, sandbox)
    if name == 'GPQA-Diamond':
        value = re.sub(r'\\(?:text|mathrm)\s*\{([A-Da-d])\}', r'\1', last_boxed(text) or '')
        value = value.strip().upper()
        return dict(correct=value == q['answer'], parsed_answer=value or None, verifier='boxed_choice')
    assert name == 'OlympiadBench'
    return math_score(text, q['answer'], q['messages'])


def summarize(records, ns):
    byq = defaultdict(list)
    for r in records:
        byq[r['id']].append(r['correct'])
    assert all(len(v) == ns for v in byq.values())
    return dict(questions=len(byq), answers=len(records), correct=sum(r['correct'] for r in records),
                p1=mean(mean(v) for v in byq.values()),
                p4=mean(any(v) for v in byq.values()) if ns == 4 else None,
                depth=sum(r['decode'] for r in records)/sum(r['length']-1 for r in records),
                cost=mean(r['cost'] for r in records), length=mean(r['length'] for r in records),
                missing=sum(r['parsed'] in (None, '') for r in records),
                finishes=dict(Counter(r['finish'] for r in records)))


class Review(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append([record.name, record.getMessage()[:240]])


class Audit:
    def __init__(self, root):
        from transformers import AutoTokenizer
        self.root = root
        self.plan = prepare(root, Path('data/rad_opd_benchmarks'))
        self.questions = {q['id']: q for q in rows(root/'suite/questions.jsonl')}
        self.sandbox = check_sandbox(self.questions)
        self.math = evaluation_verifier('math500')[1]
        self.tokens, self.models = {}, {}
        for weight, model in [('base', ROOT/'models/Ouro-1.4B'), ('s128', root/'models/s128')]:
            self.tokens[weight] = AutoTokenizer.from_pretrained(model, local_files_only=True)
            assert self.tokens[weight].eos_token_id == read(model/'config.json')['eos_token_id'] == 0
            files = ['config.json', 'tokenizer.json', 'tokenizer_config.json']
            files.extend(x.name for x in model.glob('*.safetensors'))
            assert len(files) == (4 if weight == 'base' else 5)
            self.models[weight] = {name: file_digest(model/name) for name in files}
        assert self.tokens['base'].get_vocab() == self.tokens['s128'].get_vocab()
        assert self.models['base'] != self.models['s128']
        self.review = Review()
        logging.getLogger().addHandler(self.review)

    def run(self, key):
        job = self.plan['jobs'][key]
        mode, label = job['mode'], job['weight']
        b = self.plan['blocks'][job['block']]
        name, ns, cap = b['benchmark'], b['samples'], b['cap']
        directory = self.root/'raw'/key
        digests = {filename: value for value, filename in (
            s.split() for s in (directory/'manifest.sha256').read_text().splitlines())}
        config, = set(digests) - {'runtime.jsonl', 'answers.jsonl'}
        assert config in ('eval_cfg.json', 'settings.json') and len(digests) == 3
        assert all(file_digest(directory/f) == sha for f, sha in digests.items())
        fixed = mode.startswith('f')
        loops = int(mode[-1]) if fixed else 4
        assert read(directory/config) == dict(
            model_hashes=self.models[label], mode=mode, loops=loops,
            threshold=1. if fixed else int(mode[1:])/100, data_sha256=b['sha256'],
            suite=b['suite'], samples=ns, cap=cap, seed=42, temperature=1., top_p=.7,
            stop=['\nQ:'], repetition=REPETITION_DETECTION, dtype='bfloat16')
        runtime = rows(directory/'runtime.jsonl')
        assert runtime
        for run in runtime:
            info = run['runtime']
            assert info['ready'] and info['executed_loops'] == loops
            assert info['repetition_detection'] == REPETITION_DETECTION
            assert info['weight_dtype'] == 'bfloat16' and info['speculative_config'] is None
            if fixed:
                assert info['policy'] == 'fixed' and info['vllm_version'].startswith('0.26.')
            else:
                assert info['kv_layout'] == 'last_exited' and info['kv_dtype'] == 'bfloat16'
                assert info['max_num_seqs'] == 8 and info['max_num_batched_tokens'] == 4096
                assert info['prefill_chunk_size'] == 128 and not info['enable_prefix_caching']
                assert info['commit'] == 'c08b9d79834bb8b4ff283b15bae2c14c559f6b52'
        raw = rows(directory/'answers.jsonl')
        keyed = {(r['id'],r['sample']):r for r in raw}
        assert len(keyed) == len(raw) == job['answers'] == b['count']*ns
        source = self.root/'input'/(job['block']+'.jsonl')
        assert file_digest(source) == b['sha256']
        results, issues = [], []
        for x in rows(source):
            q = self.questions[self.plan['ids'][x['id']]]
            assert q['benchmark'] == name and x['prompt'] == prompt_for(q)
            digest = hashlib.sha256(x['prompt'].encode()).hexdigest()
            assert digest == x['prompt_sha256']
            tok = self.tokens['base']
            ids = tok.encode(x['prompt'],add_special_tokens=False)
            assert self.tokens['s128'].encode(x['prompt'],add_special_tokens=False) == ids
            for i in range(ns):
                r = keyed[x['id'],i]
                assert r['seed'] == sample_seed(42,digest,i) and r['prompt_sha256'] == digest
                t, d = r['token_ids'], r['exit_depths']
                assert 0 < len(t) == len(d) <= cap and d[0] == loops
                assert set(d) <= ({loops} if fixed else {1,2,3,4})
                assert r['prompt_tokens'] == len(ids) and r['executed_token_loops'] == loops*len(ids)+sum(d[1:])
                assert tok.decode(t,skip_special_tokens=True,clean_up_tokenization_spaces=False) == r['text']
                finish = r['finish_reason']
                assert finish in ('boundary','stop','length','repetition')
                assert finish != 'length' or len(t) == cap
                assert finish != 'stop' or t[-1] == tok.eos_token_id
                assert finish != 'repetition' or has_repeating_suffix(t)
                assert ('\nQ:' in r['text']) == (finish == 'boundary')
                if finish == 'boundary':
                    assert '\nQ:' not in tok.decode(t[:-1],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                self.review.messages.clear()
                details = grade(q, r['text'], self.math, self.sandbox)
                if self.review.messages:
                    issues.append(dict(id=q['id'], sample=i, warnings=list(self.review.messages)))
                parsed = details.get('parsed_answer', details.get('parsed_integer'))
                if name == 'HumanEval' and details['result'] != 'missing_function':
                    parsed = details['result']
                results.append(dict(id=q['id'], sample=i, seed=r['seed'], prompt_sha256=digest,
                                    prompt_tokens=len(ids), length=len(t), decode=sum(d[1:]),
                                    cost=r['executed_token_loops'], finish=finish, parsed=parsed, **details))
        assert len(results) == job['answers']
        save(directory/'scores.jsonl', ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
        summary = dict(label=label,suite=name,mode=mode,**summarize(results,ns),warnings=issues,
                       scores_sha256=file_digest(directory/'scores.jsonl'),manifest=digests)
        save(directory/'summary.json',summary)
        save(directory/'accepted.json',dict(summary_sha256=file_digest(directory/'summary.json')))
        print('accepted',key,name,label,mode,len(results),summary['correct'],summary['depth'],flush=True)
        return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('keys', nargs='+')
    args = ap.parse_args()
    audit = Audit(args.root)
    for k in args.keys:
        audit.run(k)
