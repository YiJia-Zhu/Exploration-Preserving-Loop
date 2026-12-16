"""Freeze plain-text prompts for the non-Thinking experiment. Never feed evaluation labels to generation."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

# Original demonstrations shared by screening, student rollouts, and the math test.
EXAMPLES = r"""Solve each problem step by step. Put the final answer in \boxed{}.

Q: A cafe packed 7 trays with 12 rolls each. After 16 rolls were sold, how many remained?
A: Let's think step by step.
There were initially 7 times 12, or 84 rolls. Subtracting the 16 sold gives 84 - 16 = 68.
The answer is \boxed{68}.

Q: What is the positive solution of $x^2+3x=40$?
A: Let's think step by step.
Moving 40 to the left, we have $x^2+3x-40=(x+8)(x-5)=0$. Of the two roots, only 5 is positive.
The answer is \boxed{5}.

Q: A bag contains 5 yellow marbles and 4 blue ones. Two are drawn without replacement. What is the probability both are blue?
A: Let's think step by step.
The probability of drawing blue first is $4/9$. After this, 3 of the remaining 8 are blue. Multiplying gives $\frac{4}{9}\cdot\frac{3}{8}=\frac{1}{6}$.
The answer is \boxed{\frac{1}{6}}.

"""


def normal(text):
    return re.sub(r'\s+|\\(?:left|right)\b', '', unicodedata.normalize('NFKC', text)).casefold()


def question(key, problem, answer, task, prompt=None):
    prompt = prompt or EXAMPLES + "Q: " + problem.strip() + "\nA: Let's think step by step."
    return dict(id=key, problem=problem, target=str(answer), task=task, prompt=prompt,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())


def prepare(out):
    import pyarrow.parquet as pq
    out.mkdir(exist_ok=True, parents=True)
    def save(name, rows):
        path = out/(name+'.jsonl')
        content = ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
        if path.exists() and path.read_text()!=content:
            raise ValueError(f'Changed input: {path}')
        if not path.exists():
            path.write_text(content)
        print(name, len(rows), hashlib.sha256(content.encode()).hexdigest())
    bbh = []
    for x in map(json.loads, Path('data/bbh_frontier/eval.jsonl').read_text().splitlines()):
        problem = x['prompt'].rsplit('\nQ: ',1)[-1].split('\nA:')[0]
        rec = question(x['id'],problem,x['target'],x['task'],x['prompt'])
        assert rec['prompt_sha256']==x['prompt_sha256']
        bbh.append(rec)
    maths = [question(x['unique_id'],x['problem'],x['answer'],'math')
             for x in map(json.loads,Path('data/rad_opd_benchmarks/MATH-500/test.jsonl').read_text().splitlines())]
    assert len(bbh)==135 and len(maths)==500
    save('bbh',bbh)
    save('math',maths)
    seen = {normal(x['problem']) for x in maths+bbh}
    seen.update(normal(x) for x in re.findall('^Q: (.*)$', EXAMPLES, re.M))
    src = Path('../huggingface_datasets/gsm8k/main/train-00000-of-00001.parquet')
    gsm = []
    for i,x in enumerate(pq.read_table(src).to_pylist()):
        q = x['question'].strip()
        if normal(q) not in seen:
            seen.add(normal(q))
            gsm.append(question(f'gsm_{i}',q,x['answer'].rsplit('####',1)[1].strip().replace(',',''),'gsm'))
    save('dev',gsm[:32])
    save('gsm',gsm[32:2032])
    candidates=[]
    for x in map(json.loads,Path('data/rad_opd/short_train_8k.jsonl').read_text().splitlines()):
        q = x['messages'][0]['content'].split('\n\n',1)[1].rsplit('\n\nRemember to put your answer',1)[0].strip()
        if normal(q) not in seen:
            seen.add(normal(q))
            candidates.append(question(x['id'],q,x['answer'],'dapo'))
    save('dapo',candidates)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    prepare(parser.parse_args().out)
