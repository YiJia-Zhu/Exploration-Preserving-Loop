"""Validate the main table against the original questions before writing any paper cells."""
import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
import re
from statistics import mean

from paper_data import (BASE_SUITE, ORIG, PAPER, REF10, ROOT, TRAJECTORY,
                        check_settings, digest, lines, math_rows, paired_ci, prompt_ids, read,
                        require, sample_seed, tokenizer)
from ep_loop.repetition import REPETITION_DETECTION
from scripts.evaluate_benchmark_suite import (BENCHMARK_LIMITS, DATASETS, DEFAULT_BENCHMARKS, FOUR_SAMPLES,
                                              checkpoint_manifest, prepare_questions)

NAMES = {'dense4':'Ouro Dense 4-Loop', 'static2':'Ouro Static 2-Loop',
         'b10':'Ouro Ragged KV 0.10', 'b40':'Ouro Ragged KV 0.40',
         'rdense4':'RAD-OPD Dense 4-Loop', 'rstatic2':'RAD-OPD Static 2-Loop',
         'r10':'RAD-OPD Ragged KV 0.10', 'r40':'RAD-OPD Ragged KV 0.40'}
BENCHMARKS = ('MATH-500', *DEFAULT_BENCHMARKS)
COMPARE = [('static2','dense4'), ('b10','static2'), ('b40','dense4'),
           ('r10','b10'), ('r40','b40'), ('rstatic2','static2'), ('rdense4','dense4'),
           ('r10','static2'), ('r40','dense4'), ('r10','rstatic2'), ('r40','rdense4'),
           ('r10','b40')]


THRESHOLD_COMPARISONS = {
    'low_threshold': ('低', 'r10', ('b10', 'b40', 'static2')),
    'high_threshold': ('高', 'r40', ('b40', 'dense4', 'rdense4')),
}


def dynamic(name):
    return name in ('b10','b40','r10','r40')


def mode_name(name):
    return 'ragged' if dynamic(name) else name.removeprefix('r')


def run_name(name, step):
    suffix = name if dynamic(name) else mode_name(name)
    return (f's{step}_' if name.startswith('r') else '') + suffix + '_v2'


def folder_for(name, step):
    return PAPER/'suite_v2'/run_name(name,step)/mode_name(name)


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
    model = model_for_step(step if name.startswith('r') else 0)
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
    benchmarks = DEFAULT_BENCHMARKS
    if 'max_new_tokens_by_benchmark' in settings:
        if name in ('dense4','static2'):
            benchmarks = tuple(b for b in benchmarks if b != 'HumanEval')
        require(settings['max_new_tokens_by_benchmark'] == {b: BENCHMARK_LIMITS[b] for b in benchmarks}
                and settings['max_new_tokens'] == 16384 and settings['max_model_len'] == 19347
                and settings['max_prompt_tokens'] == 2963 and settings['temperature'] == 1
                and settings['top_p'] == .7 and settings['repetition_detection'] == REPETITION_DETECTION
                and 'checkpoint_sha256' in settings, folder, 'budget or protocol')
    else:
        check_settings(settings, folder)
    tau = float(name[1:])/100 if dynamic(name) else None
    require(settings['max_loops'] == (2 if mode_name(name) == 'static2' else 4) and
            settings['exit_threshold'] == tau and settings['base_seed'] == 42 and
            settings['requests'] == (1656 if 'HumanEval' in benchmarks else 1492) and settings['repetition_penalty'] == 1 and
            settings['samples_by_benchmark'] == {b: 4 if b in FOUR_SAMPLES else 1 for b in benchmarks}
            and settings['dtype'] == ('float32' if dynamic(name) else 'bfloat16') and
            settings['inference_backend'] == ('vllm-rlt' if dynamic(name) else 'vllm'), folder, 'generation')
    records = inputs()
    seen = set()
    for q in lines(source):
        x = records[q['id']]
        require(q['id'] not in seen and all(x.get(k) == q.get(k) for k in
                ('messages','problem_sha256','problem','answer','benchmark','test','entry_point')), folder,q['id'])
        seen.add(q['id'])
    require(seen == {k for k,q in records.items() if q['benchmark'] in benchmarks}, folder)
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
    costs = defaultdict(list)
    answers = {}
    for r in rows:
        key = (r['id'], r['sample'])
        require(key not in answers, 'duplicate sample', key)
        answers[key] = (r['correct'], r['finish_reason'])
        pairs[r['id']].append(r['correct'])
        costs[r['id']].append(r['executed_token_loops'])
    p1 = {key: mean(x) for key,x in pairs.items()}
    p4 = {key: int(any(x)) for key,x in pairs.items()} if len(rows) == 4*len(pairs) else {}
    n = sum(r['response_tokens'] for r in rows)
    result = dict(questions=len(pairs),responses=len(rows),p_at_1=mean(p1.values()),
                  p_at_4=mean(p4.values()) if p4 else None,
                  depth=sum(r['decode_loops'] for r in rows)/(n-len(rows)),length=n/len(rows),
                  cost=mean(r['executed_token_loops'] for r in rows),
                  finishes=dict(Counter(r['finish_reason'] for r in rows)))
    return result, {'p_at_1':p1, 'p_at_4':p4, 'answers':answers,
                    'cost':{key:mean(x) for key,x in costs.items()}}


def threshold_comparison(outcomes, student_key, cost_references):
    """Pair responses for termination counts, and whole questions for cost intervals."""
    base_key = cost_references[0]  # Original weights at the same threshold.
    if not {base_key, student_key} <= outcomes.keys():
        return {}
    results = {}
    for bench in BENCHMARKS:
        base = outcomes[base_key][bench]['answers']
        student = outcomes[student_key][bench]['answers']
        require(base.keys() == student.keys(), bench, 'mismatched responses')
        net = Counter()
        for key,(correct,reason) in base.items():
            net[reason] += student[key][0] - correct
        entry = dict(net_by_original_finish=dict(net))
        for name in cost_references:
            if name in outcomes:
                left, right = (outcomes[k][bench]['cost'] for k in (student_key,name))
                require(left.keys() == right.keys(), bench, name, 'mismatched costs')
                keys = left if bench == 'MATH-500' else sorted(left)
                entry['cost_vs_'+name] = paired_ci([left[k]-right[k] for k in keys],scale=1)
        results[bench] = entry
    return results


def timing(name, folder, generated):
    """Only divide by runtime when the timed records are identifiable."""
    rows = [row for row in generated.values() if not row.get("reused_from_8k")]
    if dynamic(name):
        total = Counter()
        elapsed = 0.
        devices = {}
        for path in sorted(folder.glob('gpu*.engine.log')):
            index = path.name.split('.')[0][3:]
            capacity = None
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
                    capacity = event['kv_tokens']
                if event.get('event') in ('rlt_batch_finished','dyn_srv_done'):
                    # A GPU may have started but had too little KV to take any requests.
                    require(capacity is not None and event['requests'] > 0, path, 'missing startup')
                    devices[index] = capacity
                    elapsed += event['seconds']
                    total[index] += event['requests']
        complete = sum(total.values())
        if total != Counter(str(r['gpu']) for r in rows) or not devices or elapsed <= 0:
            return dict(timed=complete,seconds=elapsed,kv_slots=devices,rate=None)
        replicas = 1  # elapsed is the sum of GPU-seconds
        hardware = ' / '.join(sorted({str(g['memory_total_MiB']) for attempt in lines(folder/'attempts.jsonl')
                                      for g in attempt['gpus']}))+' MiB'
    else:
        log = folder.parent/'driver.log'
        attempts = list(lines(folder/'attempts.jsonl'))
        devices = None
        last = len(rows)
        matches = re.findall(rf'^{last}/{last} new responses after ([\d.]+)s (\{{.*\}})$',
                             log.read_text(), re.M)
        if not matches or not attempts or attempts[-1]['pending'] != last:
            return dict(timed=0,seconds=0,kv_slots=devices,rate=None,replicas=0,hardware='')
        elapsed = float(matches[-1][0])
        require(Counter(r['benchmark'] for r in rows) == ast.literal_eval(matches[-1][1]),log,name)
        gpus = attempts[-1]['gpus']
        replicas = len(gpus)
        hardware = ' / '.join(sorted({str(g['memory_total_MiB']) for g in gpus}))+' MiB'
    tokens = sum(r['response_tokens'] for r in rows)
    return dict(timed=len(rows),seconds=elapsed,hardware=hardware,kv_slots=devices,
                tokens=tokens,rate=tokens/(replicas*elapsed),replicas=replicas)


def verify_replay(name, settings, generated, step, partial=False):
    key = (f's{step}_' if name == 'r40' else '') + name
    source = (PAPER/'raw/tsinghua3090'/key if name == 'r40' else PAPER/'suite'/key)/'ragged'
    old_settings = verify_inputs(source, name, step)
    require(settings['source_responses_sha256'] == digest(source/'responses.jsonl'), name, 'source hash')
    for field in old_settings:
        if field not in ('max_model_len','max_new_tokens'):
            require(settings[field] == old_settings[field],name,field)
    previous = keyed(source/'responses.jsonl')
    if not partial:
        require(previous.keys() <= generated.keys(), name, 'missing extended rows')
    for k, row in generated.items():
        saved = previous.get(k)
        if saved is None:
            require('replayed_tokens' not in row and 'reused_from_8k' not in row,name,k)
        elif saved['finish_reason'] == 'length' and saved['benchmark'] != 'HumanEval':
            require(row.get('replayed_tokens') == saved['response_tokens'] == 8192
                    and not row.get('reused_from_8k') and saved['sampling_seed'] == row['sampling_seed']
                    and all(row[field][:8192] == saved[field] for field in ('token_ids','exit_depths')),
                    name, k, 'prefix')
        else:
            require(row == dict(saved,reused_from_8k=True),name,k,'cached answer')


def verify_row(folder, settings, key, r):
    q = inputs()[key[0]]
    n = r['response_tokens']
    loops = settings['max_loops']
    limit = settings.get('max_new_tokens_by_benchmark',{}).get(q['benchmark'],settings['max_new_tokens'])
    require(r['sampling_seed'] == sample_seed(42, q['problem_sha256'],key[1])
            and r['benchmark'] == q['benchmark'] and r['max_loops'] == loops
            and len(r['token_ids']) == n and 0 < n <= limit
            and r['finish_reason'] in ('length','stop','repetition')
            and (r['finish_reason'] != 'length' or n == limit), folder,key)
    if settings['inference_backend'] == 'vllm-rlt':
        d = r['exit_depths']
        require(len(d) == n and d[0] == 4 and set(d) <= {1,2,3,4}, folder,key)
        decode = sum(d[1:])
        require('executed_token_loops' in r,folder,key)
    else:
        decode = (n-1)*loops
    cost = q['prompt_len']*loops + decode
    require(r.get('executed_token_loops',cost) == cost, folder,key,'cost')
    return dict(id=q['id'], response_tokens=n, decode_loops=decode,
                executed_token_loops=cost, finish_reason=r['finish_reason'])


def main_group(name, step, folder):
    settings = verify_inputs(folder, name, step)
    require('max_new_tokens_by_benchmark' in settings, name, 'legacy file in main table')
    scores = keyed(folder/'scores.jsonl')
    generated = keyed(folder/'responses.jsonl')
    samples = settings['samples_by_benchmark']
    qs = inputs()
    expected = {(q['id'], i) for q in qs.values() for i in range(samples.get(q['benchmark'],0))}
    require(generated.keys() == scores.keys() == expected and len(expected) == settings['requests'], folder)
    if name in ('b10','b40','r40'):
        verify_replay(name,settings,generated,step)
    else:
        require(not any('replayed_tokens' in r or 'reused_from_8k' in r for r in generated.values()),folder)
    runtime = timing(name,folder,generated)
    runtime['reused'] = sum(bool(r.get('reused_from_8k')) for r in generated.values())
    runtime['replayed'] = sum(bool(r.get('replayed_tokens')) for r in generated.values())
    report = read(folder/'summary.json')
    require(set(report) == samples.keys(),folder,'unexpected suite')
    if 'HumanEval' not in samples:
        prior = BASE_SUITE/name
        legacy = verify_inputs(prior,name,step)
        require(legacy['max_new_tokens'] == BENCHMARK_LIMITS['HumanEval'],prior)
        for source, target in [('responses',generated),('scores',scores)]:
            extra = keyed(prior/f'{source}.jsonl')
            target.update({k:v for k,v in extra.items() if v['benchmark']=='HumanEval'})
            del extra
        report['HumanEval'] = read(prior/'summary.json')['HumanEval']
        runtime['reused'] += 164
    require(generated.keys() == scores.keys() == {(q['id'], i) for q in qs.values()
            for i in range(4 if q['benchmark'] in FOUR_SAMPLES else 1)} and len(scores)==1656, folder)
    by_bench = defaultdict(list)
    for key in sorted(generated):
        r, score = generated[key], scores[key]
        bench = r['benchmark']
        row = verify_row(folder, legacy if bench == 'HumanEval' and bench not in samples else settings, key, r)
        require(score['benchmark'] == bench and type(score['correct']) is bool,folder,key,'score')
        by_bench[bench].append(dict(row,sample=key[1],correct=score['correct']))
    del generated
    mode = ('tau_0.'+name[1:]) if dynamic(name) else mode_name(name)
    if name.startswith('r'):
        math = TRAJECTORY[step]/mode
    else:
        math = REF10 if name == 'b10' else ORIG/mode_name(name)
    by_bench['MATH-500'] = [dict(row,decode_loops=sum(row['actual_execution_depths'][1:]))
                            for row in math_rows(math, mode).values()]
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
                    # Use the source order for MATH-500, matching the paired checkpoint audit.
                    keys = left if bench == 'MATH-500' else sorted(left)
                    entries[bench][metric] = paired_ci([left[k]-right[k] for k in keys])
        result[a+'-'+b] = entries
    return result


def markdown(result):
    groups, step = result['groups'],result['step']
    heading = f'RAD-OPD 共用 Step {step}，MATH-500 参与步数选择，其余八套用于泛化检验。' if step else '待权重锁定后再加入 RAD-OPD 的两档。'
    text = ['### 八组主实验逐题验收', '', heading,
            '每组共 1,766 题、2,156 条回答。MATH-500 和 HumanEval 上限 8,192 个新 token，其他七套上限 16,384。AIME 三年与 AMC23 每题四条，其余每题一条。固定轮次由提示词长和生成长度还原算量，动态组按实际轨迹逐条核算。下列各组均按同一批问题和样本号核对采样种子。', '']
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
    text += ['#### 新预算下合并推理的实测吞吐', '',
             '官方 vLLM BF16 从驱动等待服务就绪计至最后一条落盘，取各卡平均吞吐。原始固定轮次复用 HumanEval。vLLM-RLT FP32 按各卡完成批次的秒数求和，另列引擎报告的物理 KV token 槽数。复用整条的回答不计入本次计时。重放计入执行时间及 token 数，最终每条回答的质量和算量各计一次。若中断造成计时不完整则留空。两种后端的计时口径与硬件不同，不能据此计算加速比。', '',
             '| 执行组 | 后端 | 硬件或单卡容量 | 复用 / 重放 | 计时回答数 | 计时秒数 | 含重放的 token / 秒 / GPU | 物理 KV 槽 / 卡 |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for name,runtime in result['timing'].items():
        backend = 'vLLM-RLT FP32' if dynamic(name) else 'vLLM BF16'
        slots = sorted(set((runtime['kv_slots'] or {}).values()))
        rate = '' if runtime['rate'] is None else f"{runtime['rate']:.1f}"
        hardware = runtime.get('hardware','')
        if not dynamic(name):
            hardware = f"{runtime['replicas']} × {hardware}"
        text.append(f"| {NAMES[name]} | {backend} | {hardware} | {runtime['reused']} / {runtime['replayed']} | {runtime['timed']:,} | "
                    f"{runtime['seconds']:,.1f} | {rate} | {', '.join(map(str,slots))} |")
    for key, (title, student, references) in THRESHOLD_COMPARISONS.items():
        tau = '0.' + student[1:]
        if not result[key]:
            continue
        labels = ' | '.join('相对 '+NAMES[name].replace('Ragged KV ','').replace('-Loop','') for name in references)
        text += ['', f'#### {title}阈值的逐条迁移和算量对照', '',
                 f'前三个数字列是 RAD-OPD {tau} 相对原始 Ouro {tau} 净增的正确回答条数，按原始回答的终止原因分组。四采样题按四条计数。后三列用 RAD-OPD {tau} 减去各对照的平均 token-loop / 回答，按题重采样 10,000 次，方括号为 95% 区间。', '',
                 f'| 基准 | 正常结束 | 长度截断 | 复读停止 | {labels} |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for bench,entry in result[key].items():
            net = entry['net_by_original_finish']
            cells = [bench, *(f'{net.get(k,0):+d}' for k in ('stop','length','repetition'))]
            for name in references:
                cost_key = 'cost_vs_'+name
                if cost_key in entry:
                    avg,lo,hi = entry[cost_key]
                    cells.append(f'{avg:+,.0f} [{lo:+,.0f}, {hi:+,.0f}]')
                else:
                    cells.append('—')
            text.append('| '+' | '.join(cells)+' |')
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
    begin, end = '<!-- main-suite:start -->', '<!-- main-suite:end -->'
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
    parser.add_argument('--step', type=int, default=128, choices=[128])
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--require-all',action='store_true')
    args = parser.parse_args()
    outcomes = {}
    data = dict(step=args.step, groups={}, timing={})
    for name in NAMES:
        folder = folder_for(name,args.step)
        if not (folder/'summary.json').exists():
            continue
        stats, outcomes[name], data['timing'][name] = main_group(name,args.step,folder)
        data['groups'][name] = stats
        print(name, sum(s['responses'] for s in stats.values()), flush=True)
    if args.require_all:
        require(set(data['groups']) == set(NAMES), 'incomplete group list', data['groups'].keys())
    data['intervals'] = intervals(outcomes)
    for key, (_, student, references) in THRESHOLD_COMPARISONS.items():
        data[key] = threshold_comparison(outcomes, student, references)
    output = PAPER/'main_suite_summary.json'
    if output.exists():
        prior = read(output)
        require(prior['groups'].keys() <= data['groups'].keys() and prior['step'] in (None,args.step),
                'refusing to drop existing groups or change the selected step')
    output.write_text(json.dumps(data,indent=2)+'\n')
    if args.write and data['groups']:
        update_document(markdown(data))


if __name__ == '__main__':
    main()
