"""Verify Thinking traces and score locally. Labels and HumanEval tests stay here."""
import argparse
import json
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.prepare_additions import WORK, MATH, digest, lines, prompt_ids, read, source, tokenizer
from scripts.analysis.score_plain_bench import Review, save
from scripts.evaluate_paired_blocks import validate, request
from scripts.evaluate_benchmark_suite import check_sandbox, humaneval_score, INTEGER_TASKS
from ep_loop.evaluation_data import evaluation_verifier
from ep_loop.inference import last_boxed, verify_integer_response
from ep_loop.repetition import REPETITION_DETECTION, has_repeating_suffix
from ep_loop.fastpath.rlt_actor import RLT_COMMIT


class Audit:
    def __init__(self):
        self.q = source()
        self.sandbox = check_sandbox({q['id']:q for q in self.q})
        self.tok = tokenizer()
        self.vocab_size = len(self.tok)
        self.math = evaluation_verifier('math500')[1]
        self.review = Review()
        logging.getLogger().addHandler(self.review)

    def grade(self,q,text):
        name = q['benchmark']
        if name in (MATH, 'OlympiadBench'):
            return self.math(text, q['answer'], q['messages'])
        if name in INTEGER_TASKS:
            return verify_integer_response(text, q['answer'], q['messages'])
        if name == 'HumanEval':
            assert self.sandbox
            return humaneval_score(q, text, self.sandbox)
        assert name == 'GPQA-Diamond'
        letter = re.sub(r'\\(?:text|mathrm)\s*\{([A-Da-d])\}', r'\1', last_boxed(text) or '')
        value = letter.strip().upper()
        return dict(correct=value == q['answer'], parsed_answer=value or None, verifier='boxed_choice')

    def score(self,row,j,block,*,grade=True):
        q = self.q[j['id']]
        assert q['problem_sha256'] == j['fingerprint'] and prompt_ids(self.tok,q) == j['input_ids']
        req = request(j,block)
        assert (j['id'],j['sample'],req['seed']) == (row['id'],row['sample'],row['seed'])
        assert row['prompt_tokens'] == len(req['input_ids'])
        mode = block['mode']
        fixed = mode.startswith('f')
        loops = int(mode[1]) if fixed else 4
        t,d = row['token_ids'],row['exit_depths']
        assert 0 < len(t) == len(d) <= block['cap']
        assert d[0] == loops and set(d) <= ({loops} if fixed else {1,2,3,4})
        assert row['cost'] == loops*row['prompt_tokens']+sum(d[1:])
        finish = row['finish']
        assert finish in ('stop','length','repetition')
        assert finish != 'stop' or t[-1] == self.tok.eos_token_id
        assert finish != 'length' or len(t) == block['cap']
        assert finish != 'repetition' or has_repeating_suffix(t)
        assert all(type(i) is int and 0 <= i < self.vocab_size for i in t)
        out = dict(id=q['id'], benchmark=q['benchmark'], sample=j['sample'], seed=row['seed'],
                   length=len(t), decode=sum(d[1:]), prompt_tokens=row['prompt_tokens'],
                   cost=row['cost'], finish=finish)
        self.review.messages.clear()
        if grade:
            info = self.grade(q,self.tok.decode(t,skip_special_tokens=False))
            parsed = info.get('parsed_answer', info.get('parsed_integer'))
            if q['benchmark']=='HumanEval' and info['result']!='missing_function':
                parsed = info['result']
            out.update(parsed=parsed, **info)
        return out

    def run(self,folder,inputs,sha,*,grade=True):
        assert digest(inputs)==sha
        block = read(inputs)
        validate(block)
        hashes = {f:s for s,f in (v.split() for v in (folder/'manifest.sha256').read_text().splitlines())}
        cfg, = hashes.keys()-{'runtime.jsonl','answers.jsonl'}
        assert cfg in ('eval_cfg.json','settings.json') and len(hashes)==3
        assert all(digest(folder/f)==v for f,v in hashes.items())
        mode = block['mode']
        fixed = mode.startswith('f')
        loops = int(mode[1]) if fixed else 4
        dtype = 'bfloat16' if fixed else 'float32'
        assert read(folder/cfg)==dict(input_sha256=sha,mode=mode,loops=loops,dtype=dtype,
          cap=block['cap'],model_hashes=block['hashes'],threshold=block['threshold'],context=block['context'],
          slots=block['slots'],temperature=1.,top_p=.7,seed=42,repetition=REPETITION_DETECTION)
        runtimes = list(lines(folder/'runtime.jsonl'))
        assert runtimes
        for log in runtimes:
            v = log['runtime']
            assert v['ready'] and v['executed_loops']==loops and v['weight_dtype']==dtype
            assert v['repetition_detection']==REPETITION_DETECTION and v['speculative_config'] is None
            assert not v['enable_prefix_caching']
            if fixed:
                assert v['native_fixed_student'] and v['vllm_version'].startswith('0.26.')
                assert v['policy']=='fixed' and v['attention_backend']=='FLASHINFER'
            else:
                assert v['commit']==RLT_COMMIT and v['kv_layout']=='last_exited'
                assert v['kv_dtype']==dtype and v['float32_matmul_precision']=='highest'
                assert v['kv_storage_depths']==4 and v['kv_block_size']==64 and v['prefill_chunk_size']==128
                assert v['max_num_seqs']==block['slots'] and v['attention_backend']=='triton'
                assert v['cuda_graphs'] and not v['async_scheduling']
                if mode=='h':
                    assert v['entropy_limit']==block['threshold'] and v['exit_rule']=='first_entropy_leq'
                    assert v['entropy_distribution']=='full_vocab' and v['entropy_units']=='nats'
                else:
                    assert 'entropy_limit' not in v
        jobs = {(j['id'],j['sample']):j for j in block['jobs']}
        results,issues = [],[]
        for r in lines(folder/'answers.jsonl'):
            j = jobs.pop((r['id'],r['sample']))
            out = self.score(r,j,block,grade=grade)
            if self.review.messages:
                issues.append(dict(id=out['id'], sample=out['sample'], parsed=out['parsed'],
                                   target=self.q[j['id']]['answer'],warnings=list(self.review.messages)))
            results.append(out)
        assert not jobs and len(results)==len(block['jobs'])
        assert len({r['benchmark'] for r in results})==1
        path = folder/('scores.jsonl' if grade else 'depths.jsonl')
        save(path,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
        # A shard can contain fewer than four requested draws. P@1 and P@4 are
        # computed on complete groups only, including the original reused rows.
        summary=dict(benchmark=results[0]['benchmark'],mode=mode,threshold=block['threshold'],
                     answers=len(results), depth=sum(r['decode'] for r in results)/sum(r['length']-1 for r in results),
                     manifest=hashes,warnings=issues,scores_sha256=digest(path),graded=grade)
        if grade:
            summary['correct']=sum(r['correct'] for r in results)
        save(folder/'summary.json',summary)
        save(folder/'accepted.json',dict(summary_sha256=digest(folder/'summary.json')))
        print('accepted',folder.name,summary['answers'],summary.get('correct'),summary['depth'],flush=True)
        return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('keys',nargs='+')
    args=ap.parse_args()
    audit=Audit()
    for key in args.keys:
        audit.run(WORK/'raw'/key,WORK/'input'/(key+'.json'),read(WORK/'plan.json')['jobs'][key]['sha256'])
