"""Assemble additional manuscript tables using the same audits as the main results."""
from report_plain import difference, draws, measurements, read_group
from paper_data import (BASE, FIXED_LOW, PAPER, RUNS, math_rows,
                        paired_controls, read, require, stats)


def interval(values):
    delta, lo, hi = values
    return rf'${delta:+.1f}\,[{lo:.1f},{hi:.1f}]$'


def steering_table(table, math):
    root = BASE/'rad_opd_short8k_tau005_step48_20261209'
    configs = []
    for tag, weight in [('w0', 0), ('w025', .25)]:
        cfg = read(root/tag/'RAD-OPD/checkpoints/update_000048/run_config.json')
        cfg.pop('run_name')
        require(cfg['distillation'].pop('teacher_steering_weight') == weight, tag)
        configs.append(cfg)
    require(configs[0] == configs[1], 'steering experiment has other training differences')
    rows = []
    for mode, name in [('tau_0.05', '.05'), ('tau_0.10', '.10'), ('tau_0.20', '.20'),
                       ('static2', 'Fixed-2'), ('dense4', 'Fixed-4')]:
        def load(tag):
            if mode == 'tau_0.05':
                folder = BASE/'rad_opd_w0_tau005_step48_math500_tsinghua3090_20261211/results'
            else:
                folder = FIXED_LOW.parents[2]/tag/'results'/(('ragged_' if mode.startswith('tau') else '') + mode)
            return math_rows(folder, mode)

        def cells(metrics):
            return [f"{metrics['correct']/5:.1f}", f"{metrics['depth']:.3f}", f"{metrics['cost']:,.0f}"]

        zero = load('w0')
        metrics = stats(zero.values())
        if mode == 'tau_0.10':
            require(metrics.items() <= math['low48_tau_0.10'].items(), 'overlap with ablation table')
        result = [name, *cells(metrics)]
        if mode == 'tau_0.05':
            result += ['--'] * 4
        else:
            steered = load('w025')
            result += cells(stats(steered.values())) + [interval(paired_controls(zero, steered)['gain_pp'])]
            del steered
        del zero
        rows.append(result)
    return table('Steering', ['Eval', '$w{=}0$', 'Loops', 'Cost', '$w{=}.25$', 'Loops', 'Cost',
                              r'$\Delta$ P@1 [95\% CI]'], rows)


def thinking_tables(table, math, extra, benches, labels):
    keys = ['o05','o10','o15','o20','o40','o50','o60','o70','o90','of2','of3','of4',
            'r05','r10','r40','rf2','rf4','ra10','ra40','h0170000','h0012500']
    require(set(extra['points']) == set(keys) | {'lf2', 'lf4'}, 'review frontier points')
    rows = []
    for key in keys:
        val = extra['points'][key]
        if key.startswith('h'):
            model, setting = 'Entropy', f'{int(key[1:]) / 1e6:g}'
            require(key in {v['selected'] for v in extra['entropy'].values()}, key)
        else:
            model = 'RA' if key.startswith('ra') else 'Ouro' if key.startswith('o') else 'RAD'
            setting = 'F' + key[-1] if key[1] == 'f' else '.' + key[-2:]
        require(abs(val['accuracy'] - val['correct']/5) < 1e-8, key)
        rows.append([model, setting, f"{val['accuracy']:.1f}", f"{val['depth']:.3f}",
                     f"{val['length']:,.0f}", f"{val['cost']:,.0f}"])
    output = table('BudgetSweep', ['Model', 'Rule', 'P@1', 'Loops', 'Tok', 'Cost'], rows)
    rows = []
    for bench, label in zip(benches, labels, strict=True):
        rows.append([label, interval(extra['loop']['lf2'][bench]['vs_static2']),
                     interval(extra['loop']['lf4'][bench]['vs_dense4'])])
    rows.append(['Mean', *(interval(extra['loop_macro'][key][ref]['difference_pp'])
                            for key, ref in [('lf2','static2'), ('lf4','dense4')])])
    output += table('LoopIntervals', ['Task', 'Fixed-2', 'Fixed-4'], rows)
    rows = []
    for key, title in [('step96', '96, default'), ('4k', '96, 4K cap'), ('eight', '96, eight thresholds'),
                       ('step192', '192, BF16'), ('step192_fp32', '192, FP32')]:
        vals = [math[f'{key}_{mode}'] for mode in ('static2','dense4')]
        require(all(r['count'] == 500 for r in vals), key)
        rows.append([title, *(v for r in vals for v in (f"{r['correct']/5:.1f}", f"{r['cost']:,.0f}"))])
    output += table('FixedChecks', ['Setting', 'F2', 'Cost', 'F4', 'Cost'], rows)
    return output


def budget_table(table, math, benches, labels):
    archived = read(PAPER/'suite_summary_8k.json')['groups']
    rows = []
    for key, title in [('dense4','Ouro F4'), ('static2','Ouro F2'), ('b10','Ouro .10'), ('b40','Ouro .40'),
                       ('loop','LoopOPD F2'), ('rdense4','RAD 96 F4'), ('rstatic2','RAD 96 F2')]:
        if key in archived:
            results = archived[key]
        else:
            folder = RUNS/'benchmark_suite_step96_20261211'/key[1:]
            require(read(folder/'settings.json')['max_new_tokens'] == 8192, key)
            results = read(folder/'summary.json')
            results['MATH-500'] = dict(p_at_1=math['step96_'+key[1:]]['correct']/500, responses=500)
        require(set(results) == set(benches) and sum(x['responses'] for x in results.values()) == 2156, key)
        rows.append([title, *(f"{100*results[b]['p_at_1']:.1f}" for b in benches)])
    return table('UniformCap', ['Model', *labels], rows)


PLAIN_MODES = {'f4': 'Fixed-4', 'f2': 'Fixed-2', 'r10': '.10', 'r20': '.20', 'r30': '.30', 'r40': '.40'}
MAIN_MODES = ('f4', 'f2', 'r10', 'r40')


def plain_tables(table, main_table, benches, labels):
    report = read(RUNS/'plainbench_20261217/verified.json')
    bbh = read(RUNS/'plain128_20261216/eval/comparison.json')
    require(report['benchmark_answers'] == 17248 and report['math_answers'] == 20000, 'plain counts')
    data = {}
    cost_rows, p4_rows = [], []
    for model, title, suffix, prefix in [('base','Ouro','base',''), ('s128','RAD','student','r')]:
        for mode, k in zip(MAIN_MODES, ('dense4','static2','b10','b40'), strict=True):
            key = model + '/' + mode
            name = mode if model == 's128' and mode.startswith('r') else prefix + k
            group = {b: report['suites'][b][key] for b in benches}
            require(sum(t['answers'] for t in group.values()) == 2156 and
                    group['MATH-500']['correct'] == report['sweep'][key]['correct'], key)
            data[name] = {b: dict(r, p_at_1=r['p1']) for b, r in group.items()}
            aux = bbh['bbh/'+mode][suffix]
            require(aux['answers'] == 540 and aux['questions'] == 135, key)
            label = title + ' ' + PLAIN_MODES[mode]
            cost_rows.append([label, *(f"{group[b]['cost']:,.0f}" for b in benches), f"{aux['cost']:,.0f}"])
            p4_rows.append([label, *(f"{100*group[b]['p4']:.1f}" for b in benches[1:5]),
                            f"{100*aux['p4']:.1f}", f"{100*aux['p1']:.1f}", f"{aux['depth']:.3f}"])
    output = main_table(data, command='PlainResults', include_loop=False)
    output += table('PlainCosts', ['Model', *labels, 'BBH'], cost_rows)
    output += table('PlainMulti', ['Model', *labels[1:5], 'BBH', 'P@1', 'Loops'], p4_rows)
    rows = []
    for step in [0,1,*range(16,129,16)]:
        model = f's{step}' if step else 'base'
        cells = [str(step)]
        for mode in MAIN_MODES:
            r = report['sweep'][model+'/'+mode]
            require(r['answers'] == 500, model, mode)
            cells.append(f"{100*r['p1']:.1f}")
            if mode.startswith('r'):
                cells.append(f"{r['depth']:.3f}")
            cells.append(f"{r['cost']:,.0f}")
        rows.append(cells)
    return output + table('PlainSteps', ['Step','F4','Cost','F2','Cost','.10','Loops','Cost',
                                          '.40','Loops','Cost'], rows)


def short_run(table):
    root = RUNS/'nonthinking_20261216'
    rows = []
    for suite, name, questions in [('math','MATH',500), ('bbh','BBH',135), ('bbh270','BBH-270',270)]:
        weights = None
        for mode in (['r20'] if suite == 'bbh270' else PLAIN_MODES):
            paired, cells = [], [name, PLAIN_MODES[mode]]
            for label in ('base','s48'):
                same_host = suite == 'math' and mode == 'r30' and label == 'base'
                folder = (root/'h100_check' if same_host else root)/'eval'/label/suite/mode
                s, keys, tasks, features = read_group(folder)
                require(s['questions'] == questions and s['mode'] == mode and s['suite'] == suite, folder)
                if weights is None:
                    weights, order = draws(tasks, suite), tasks
                require(tasks == order, folder)
                paired.append((keys, measurements(weights, features)))
                cells += [f"{s['p1']*100:.1f}", f"{s['depth']:.3f}", f"{s['cost']:,.0f}"]
            old, new = paired
            require(old[0] == new[0], suite, mode)
            delta = difference(new[1], old[1], suite)['p1']
            rows.append([*cells, interval(delta)])
    return table('PlainShort', ['Task', 'Mode', 'Ouro', 'Loops', 'Cost', 'RAD 48', 'Loops', 'Cost',
                                 r'$\Delta$ P@1 [95\% CI]'], rows)


def bbh_table(table):
    # These runs charge the entire generated sequence, including text after a new question.
    points = {}
    for filename in ('ragged_bbh_rlt_1p4b/summary_core_rejudge.json',
                     'ragged_bbh_native_1p4b/summary_native_rejudge.json'):
        for item in read(RUNS/filename)['cases'].values():
            require(item['questions'] == 135 and item['completions'] == 540, filename)
            points[item['endpoint'], item['threshold']] = dict(
                item, depth=item['mean_decode_depth'], readout=item['mean_decode_readout_depth'])
    for item in read(RUNS/'fig1_20261216/summary.json')['points'].values():
        if item['group'].startswith('b'):
            key = item['endpoint'], item['threshold']
            require(item['questions'] == 135 and item['completions'] == 540 and key not in points, key)
            points[key] = item
    rows = []
    for tau in (.05, .10, .15, .20, .25, .30, .40, .50, .70, .90):
        a, b = points['native', tau], points['ragged', tau]
        require(a['depth'] == 4 and b['depth'] == b['readout'], 'BBH', tau)
        rows.append([f'{tau:.2f}', f"{100*a['p_at_1']:.1f}", f"{100*a['p_at_4']:.1f}",
                     f"{a['readout']:.3f}", f"{100*b['p_at_1']:.1f}", f"{100*b['p_at_4']:.1f}",
                     f"{b['depth']:.3f}"])
    return table('NativeBBH', [r'$\tau$', 'N@1', 'N@4', 'Read', 'R@1', 'R@4', 'Loops'], rows)


def extra_tables(table, main_table, math, extra, benches, labels):
    return (thinking_tables(table, math, extra, benches, labels)
            + budget_table(table, math, benches, labels)
            + plain_tables(table, main_table, benches, labels)
            + bbh_table(table) + short_run(table) + steering_table(table, math))
