"""Validate the main table against the original questions before writing any paper cells."""
import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
import re
from statistics import mean

from paper_data import (BASE_SUITE, LOOP, LOOP_EVAL, ORIG, PAPER, REF10, ROOT, TRAJECTORY,
                        check_settings, digest, lines, math_rows, paired_ci, prompt_ids, read,
                        require, sample_seed, tokenizer)
from scripts.evaluate_benchmark_suite import (DATASETS, DEFAULT_BENCHMARKS, FOUR_SAMPLES,
                                              checkpoint_manifest, prepare_questions)

NAMES = {'dense4':'Ouro Dense 4-Loop', 'static2':'Ouro Static 2-Loop',
         'loop':'LoopOPD 96 Static 2-Loop', 'b10':'Ouro Ragged KV 0.10', 'b40':'Ouro Ragged KV 0.40',
         'r10':'RAD-OPD Ragged KV 0.10', 'r40':'RAD-OPD Ragged KV 0.40'}
BENCHMARKS = ('MATH-500', *DEFAULT_BENCHMARKS)
COMPARE = [('static2','dense4'), ('loop','static2'), ('b10','static2'), ('b40','dense4'),
           ('r10','b10'), ('r40','b40'), ('r10','static2'), ('r10','loop'), ('r40','dense4')]


def dynamic(name):
    return name in ('b10','b40','r10','r40')


def folder_for(name, step):
    if name in ('dense4', 'static2'):
        return BASE_SUITE/name
    if name == 'loop':
        return LOOP_EVAL/'benchmark_suite/static2'
    return PAPER/'suite'/run_name(name,step)/'ragged'


def run_name(name, step):
    return f's{step}_{name}' if name.startswith('r') else name


@lru_cache(None)
def inputs():
    # Rebuild the normalized records from the actual data, including HumanEval tests.
    data = ROOT/'data/rad_opd_benchmarks'
    out = PAPER/'base_inputs'
    out.mkdir(parents=True, exist_ok=True)
    records = prepare_questions(data, out, DEFAULT_BENCHMARKS)
    for q in records.values():
        q['prompt_len'] = len(prompt_ids(tokenizer(), q))
    return records


@lru_cache(None)
def fingerprint(model):
    return checkpoint_manifest(model)[1]


def verify_inputs(folder, name, step):
    from probe_kv import model_for_step
    model = (LOOP/'LoopOPD/checkpoints/update_000096/huggingface' if name == 'loop'
             else model_for_step(step if name.startswith('r') else 0))
    hashes = fingerprint(model)
    settings = read(folder/'settings.json')
    source = folder.parent/'questions.jsonl'
    require(settings['questions_sha256'] == digest(source), folder)
    if 'checkpoint_sha256' in settings:
        require(settings['checkpoint_sha256'] == hashes, 'checkpoint mismatch', folder)
    else:
        require(name in ('dense4','static2') and settings['checkpoint'].endswith('/Ouro-1.4B-Thinking')
                and hashes['model.safetensors'] == '6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb',
                'legacy base fingerprint', folder)
    check_settings(settings, folder)
    tau = float(name[1:])/100 if dynamic(name) else None
    require(settings['max_loops'] == (2 if name in ('loop','static2') else 4) and
            settings['exit_threshold'] == tau and settings['base_seed'] == 42 and
            settings['requests'] == 1656 and settings['repetition_penalty'] == 1 and
            settings['samples_by_benchmark'] == {b: 4 if b in FOUR_SAMPLES else 1 for b in DEFAULT_BENCHMARKS}
            and settings['dtype'] == ('float32' if dynamic(name) else 'bfloat16') and
            settings['inference_backend'] == ('vllm-rlt' if dynamic(name) else 'vllm'), folder, 'generation')
    records = inputs()
    seen = set()
    for q in lines(source):
        x = records[q['id']]
        require(q['id'] not in seen and all(x.get(k) == q.get(k) for k in
                ('messages','problem_sha256','problem','answer','benchmark','test','entry_point')), folder,q['id'])
        seen.add(q['id'])
    require(len(seen) == len(records) == 1266, folder)
    return settings


def keyed(path):
    out = {}
    for r in lines(path):
        key = (r['id'], r['sample'])
        require(key not in out, 'duplicate', path, key)
        out[key] = r
    return out


def benchmark_stats(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r['id']].append(r['correct'])
    p1 = {key: mean(x) for key,x in pairs.items()}
    p4 = {key: int(any(x)) for key,x in pairs.items()} if len(rows) == 4*len(pairs) else {}
    n = sum(r['response_tokens'] for r in rows)
    result = dict(questions=len(pairs),responses=len(rows),p_at_1=mean(p1.values()),
                  p_at_4=mean(p4.values()) if p4 else None,
                  depth=sum(r['decode_loops'] for r in rows)/(n-len(rows)),length=n/len(rows),
                  cost=mean(r['executed_token_loops'] for r in rows),
                  finishes=dict(Counter(r['finish_reason'] for r in rows)))
    return result, {'p_at_1':p1, 'p_at_4':p4}


def timing(name, folder, generated):
    """Only divide by runtime when the timed records are identifiable."""
    rows = list(generated.values())
    if dynamic(name):
        total = Counter()
        elapsed = 0.
        devices = {}
        for path in sorted(folder.glob('gpu*.engine.log')):
            index = path.name.split('.')[0][3:]
            for line in path.read_text(errors='replace').splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event,dict):
                    continue
                if event.get('event') in ('rlt_engine_ready','dyn_srv_ready'):
                    require(event['weight_dtype'] == event['kv_dtype'] == 'float32'
                            and event['kv_layout'] == 'last_exited'
                            and event['kv_storage_depths'] == 4, path)
                    devices[index] = event['kv_tokens']
                if event.get('event') in ('rlt_batch_finished','dyn_srv_done'):
                    elapsed += event['seconds']
                    total[index] += event['requests']
        complete = sum(total.values())
        if total != Counter(str(r['gpu']) for r in rows) or not devices or elapsed <= 0:
            return dict(timed=complete,seconds=elapsed,kv_slots=devices,rate=None)
        replicas = 1  # elapsed is the sum of GPU-seconds
        hardware = ' / '.join(sorted({str(g['memory_total_MiB']) for attempt in lines(folder/'attempts.jsonl')
                                      for g in attempt['gpus']}))+' MiB'
    else:
        last = 1386 if name=='static2' else 1656
        log = LOOP/'step96_benchmark_suite.log' if name=='loop' else BASE_SUITE/'launch.log'
        record, = re.findall(rf'^{last}/{last} new responses after ([\d.]+)s (\{{.*\}})$',
                             log.read_text(), re.M)
        elapsed = float(record[0])
        rows = rows[-last:]
        require(Counter(r['benchmark'] for r in rows) == ast.literal_eval(record[1]),log,name)
        replicas,hardware = (1,'H100') if name=='loop' else (4,'RTX 3090')
        devices = None
    tokens = sum(r['response_tokens'] for r in rows)
    return dict(timed=len(rows),seconds=elapsed,hardware=hardware,kv_slots=devices,
                tokens=tokens,rate=tokens/(replicas*elapsed),replicas=replicas)


def main_group(name, step, folder):
    settings = verify_inputs(folder, name, step)
    scores = keyed(folder/'scores.jsonl')
    generated = keyed(folder/'responses.jsonl')
    qs = inputs()
    expected = {(q['id'], i) for q in qs.values() for i in range(settings['samples_by_benchmark'][q['benchmark']])}
    require(generated.keys() == scores.keys() == expected and len(expected) == 1656, folder)
    by_bench = defaultdict(list)
    for key in sorted(expected):
        r, score, q = generated[key], scores[key], qs[key[0]]
        n = r['response_tokens']
        loops = settings['max_loops']
        require(r['sampling_seed'] == sample_seed(42, q['problem_sha256'],key[1])
                and r['benchmark'] == score['benchmark'] == q['benchmark'] and type(score['correct']) is bool
                and r['max_loops'] == loops and len(r['token_ids']) == n and 0 < n <= 8192
                and r['finish_reason'] in ('length','stop','repetition'), folder,key)
        if dynamic(name):
            d = r['exit_depths']
            require(len(d) == n and d[0] == 4 and set(d) <= {1,2,3,4}, folder,key)
            decode = sum(d[1:])
        else:
            decode = (n-1)*loops
        cost = q['prompt_len']*loops + decode
        require(r.get('executed_token_loops',cost) == cost, folder,key,'cost')
        by_bench[q['benchmark']].append(dict(id=q['id'], correct=score['correct'], response_tokens=n,
            decode_loops=decode, executed_token_loops=cost, finish_reason=r['finish_reason']))
    runtime = timing(name,folder,generated)
    del generated
    if dynamic(name):
        mode = 'tau_0.'+name[1:]
        math = TRAJECTORY[step]/mode if name.startswith('r') else (REF10 if name=='b10' else ORIG/'ragged')
    else:
        mode = 'static2' if name == 'loop' else name
        math = LOOP_EVAL/'math500/static2' if name == 'loop' else ORIG/mode
    by_bench['MATH-500'] = [dict(row,decode_loops=sum(row['actual_execution_depths'][1:]))
                            for row in math_rows(math, mode).values()]
    report = read(folder/'summary.json')
    stats, outcomes = {}, {}
    for b in BENCHMARKS:
        s, outcomes[b] = benchmark_stats(by_bench[b])
        require(s['questions'] == DATASETS[b][1] and s['responses'] == s['questions']*(4 if b in FOUR_SAMPLES else 1), folder,b)
        if b != 'MATH-500':
            require(all(report[b][k] == s[k] for k in ('questions','responses','p_at_1','p_at_4'))
                    and report[b]['response_tokens'] == round(s['length']*s['responses']), folder,b,'summary')
        stats[b] = s
    require(sum(x['responses'] for x in stats.values()) == 2156 and
            sum(x['questions'] for x in stats.values()) == 1766, folder)
    return stats, outcomes, runtime


def intervals(outcomes):
    result = {}
    for a,b in COMPARE:
        if a not in outcomes or b not in outcomes:
            continue
        entries = {}
        for bench in BENCHMARKS:
            entries[bench] = {}
            for metric in ('p_at_1','p_at_4'):
                left,right = [outcomes[k][bench][metric] for k in (a,b)]
                require(left.keys() == right.keys(),a,b,bench)
                if left:
                    entries[bench][metric] = paired_ci([left[k]-right[k] for k in sorted(left)])
        result[a+'-'+b] = entries
    return result


def markdown(result):
    groups, step = result['groups'],result['step']
    heading = f'RAD-OPD 共用 Step {step}，MATH-500 参与步数选择，其余八套用于泛化检验。' if step else '待权重锁定后再加入 RAD-OPD 的两档。'
    text = ['### 九基准逐题验收', '', heading,
            '每组共 1,766 题、2,156 条回答。前四套竞赛题每题四条，其余每题一条。固定轮次由提示词长和生成长度还原算量，动态组按实际轨迹逐条核算。下列各组均按同一批问题和样本号核对采样种子。', '']
    for name,group in groups.items():
        folder = folder_for(name,step).relative_to(ROOT)
        text += [f'#### [{NAMES[name]}](../{folder})', '',
                 '| 基准 | 题数 / 回答数 | P@1 | P@4 | 解码轮数 | 新 token | token-loop / 回答 |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for bench,s in group.items():
            p4 = '—' if s['p_at_4'] is None else f"{s['p_at_4']:.1%}"
            text.append(f"| {bench} | {s['questions']} / {s['responses']} | {s['p_at_1']:.1%} | {p4} | "
                        f"{s['depth']:.3f} | {s['length']:,.1f} | {s['cost']:,.1f} |")
        text.append('')
    text += ['#### 八套合并推理的实测吞吐', '',
             '官方 vLLM BF16 从驱动等待服务就绪计至最后一条落盘，取各卡平均吞吐。原始固定两轮仅计最后一次四卡续跑，之前 270 条只计入质量与算量。vLLM-RLT FP32 按各卡完成批次的秒数求和，另列引擎报告的物理 KV token 槽数。若中断造成已保存回答与完成批次不一致，空置吞吐。两种后端的计时口径与硬件不同，不能据此计算加速比。', '',
             '| 执行组 | 后端 | 硬件或单卡容量 | 计时回答数 | 计时秒数 | 新 token / 秒 / GPU | 物理 KV 槽 / 卡 |',
             '|---|---|---|---:|---:|---:|---:|']
    for name,runtime in result['timing'].items():
        backend = 'vLLM-RLT FP32' if dynamic(name) else 'vLLM BF16'
        slots = sorted(set((runtime['kv_slots'] or {}).values()))
        rate = '' if runtime['rate'] is None else f"{runtime['rate']:.1f}"
        hardware = runtime.get('hardware','')
        if not dynamic(name):
            hardware = f"{runtime['replicas']} × {hardware}"
        text.append(f"| {NAMES[name]} | {backend} | {hardware} | {runtime['timed']:,} | "
                    f"{runtime['seconds']:,.1f} | {rate} | {', '.join(map(str,slots))} |")
    text += ['', '#### 按题配对的增益及 95% 区间', '',
             '差值按表头方向相减，单位为百分点。每套独立抽题，保留同题所有回答，种子 42，10,000 次重采样。', '']
    for pair, entries in result['intervals'].items():
        a,b = pair.split('-')
        text += [f'**{NAMES[a]} − {NAMES[b]}**', '', '| 基准 | P@1 差值 [95% 区间] | P@4 差值 [95% 区间] |',
                 '|---|---:|---:|']
        for bench, metrics in entries.items():
            cells = [f'{x:+.1f} [{l:+.1f}, {u:+.1f}]' for x,l,u in metrics.values()]
            text.append(f"| {bench} | {cells[0]} | {cells[1] if len(cells)>1 else '—'} |")
        text.append('')
    return '\n'.join(text)


def update_document(text):
    path = ROOT/'docs/实验数据.md'
    begin, end = '<!-- suite:start -->', '<!-- suite:end -->'
    doc = path.read_text()
    block = begin+'\n'+text.rstrip()+'\n'+end
    if begin in doc:
        require(doc.count(begin) == doc.count(end) == 1, path)
        doc = doc.split(begin)[0]+block+doc.split(end)[1]
    else:
        doc = doc.rstrip()+'\n\n'+block+'\n'
    path.write_text(doc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, choices=TRAJECTORY)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--require-all',action='store_true')
    args = parser.parse_args()
    outcomes = {}
    data = dict(step=args.step, groups={}, timing={})
    for name in NAMES:
        folder = folder_for(name,args.step)
        if name.startswith('r') and not args.step:
            continue
        if dynamic(name) and not (folder/'summary.json').exists():
            continue
        stats, outcomes[name], data['timing'][name] = main_group(name,args.step,folder)
        data['groups'][name] = stats
        print(name, sum(s['responses'] for s in stats.values()), flush=True)
    if args.require_all:
        require(set(data['groups']) == set(NAMES), 'incomplete group list', data['groups'].keys())
    data['intervals'] = intervals(outcomes)
    output = PAPER/'suite_summary.json'
    if output.exists():
        prior = read(output)
        require(prior['groups'].keys() <= data['groups'].keys() and prior['step'] in (None,args.step),
                'refusing to drop existing groups or change the selected step')
    output.write_text(json.dumps(data,indent=2)+'\n')
    if args.write:
        update_document(markdown(data))


if __name__ == '__main__':
    main()
