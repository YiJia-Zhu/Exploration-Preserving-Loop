"""Generate the manuscript's quantitative tables from validated observations only."""
import argparse

from paper_data import PAPER, ROOT, RUNS, TRAJECTORY, digest, read, require
from supplement_tables import extra_tables, interval
from report_suite import BENCHMARKS, NAMES, dynamic, mode_name

ABBR = ['MATH','A24','A25','A26','AMC','Beyond','GPQA','Olymp.','HE']
DATASET_LABELS = {
    'MATH-500': r'MATH-500$^*$',
    'AIME2024': r'AIME24$^\dagger$',
    'AIME2025': r'AIME25$^\dagger$',
    'AIME2026': r'AIME26$^\dagger$',
    'AMC23': r'AMC23$^\dagger$',
    'BeyondAIME': 'BeyondAIME',
    'GPQA-Diamond': 'GPQA-D',
    'OlympiadBench': 'Olympiad',
    'HumanEval': 'HumanEval',
}
GROUPS = [name.replace('Dense 4-Loop', 'Fixed-4')
              .replace('Static 2-Loop', 'Fixed-2')
              .replace('Ragged KV', 'Ragged') for name in NAMES.values()]
SHORT = [name.replace('RAD-OPD','RAD').replace('Ragged 0.','.') for name in GROUPS]
PAIRS = {'r10-b10':'Ragged .10', 'r40-b40':'Ragged .40',
         'rstatic2-static2':'Fixed-2', 'rdense4-dense4':'Fixed-4'}


def row(cells):
    return ' & '.join(cells) + r' \\'


def table(command,header,rows,fmt=None):
    pattern = fmt or 'l'+'r'*(len(header)-1)
    require(all(len(cells)==len(header) for cells in rows),command)
    return '\n'.join([r'\newcommand{'+chr(92)+command+r'}{%',r'\begin{tabular}{'+pattern+'}',
                     r'\toprule',row(header),r'\midrule',*map(row,rows),r'\bottomrule',
                     r'\end{tabular}}',''])


def loopopd_matched(extra, groups):
    fixed = extra['loop']
    for key, depth in [('lf2', 2), ('lf4', 4)]:
        require(set(fixed[key]) == set(BENCHMARKS), key, 'incomplete LoopOPD')
        for bench, item in fixed[key].items():
            ref = groups['dense4'][bench]
            require(item['depth'] == depth and
                    all(item[f] == ref[f] for f in ('questions', 'responses')) and
                    abs(item['p_at_1'] * item['responses'] - item['correct']) < 1e-8,
                    key, bench, 'mismatched LoopOPD result')
    return {key: fixed[key] for key in ('lf4', 'lf2')}


def fixed3_matched(groups, math_point):
    folder = RUNS / 'fixed3_20261219'
    result = read(folder / 'result.json')
    fixed = result['groups']
    require(result['references_sha256'] == digest(PAPER / 'main_suite_summary.json')
            and result['plan_sha256'] == digest(folder / 'plan.json'), 'Fixed-3 input mismatch')
    require(result['new'] == 1656 and result['reused'] == 500 and set(fixed) == set(BENCHMARKS),
            'incomplete Fixed-3')
    for b, item in fixed.items():
        ref = groups['static2'][b]
        require(item['scores_sha256'] == digest(folder / (b + '.jsonl'))
                and item['depth'] == 3 and item['generation_cost'] == 3 * item['length']
                and all(item[f] == ref[f] for f in ('questions', 'responses'))
                and abs(item['p_at_1'] * item['responses'] - item['correct']) < 1e-8,
                b, 'Fixed-3 coverage or score mismatch')
    require(all(fixed['MATH-500'][f] == math_point[f] for f in ('correct', 'depth', 'length', 'cost')),
            'Fixed-3 MATH-500 mismatch with the original sweep')
    return fixed


def main_results_table(by_group, command='MainResults', include_loop=True):
    fixed_modes = ['Fixed-4', 'Fixed-2']
    thresholds = ('0.10', '0.40')
    models = [('Original', ('dense4', 'static2', 'b10', 'b40')),
              ('RAD-OPD', ('rdense4', 'rstatic2', 'r10', 'r40'))]
    if include_loop:
        models.insert(1, ('LoopOPD', ('lf4', 'lf2', None, None)))

    def fmt_acc(val, best):
        s = f'{val:.1f}'
        return rf'\textbf{{{s}}}' if best is not None and round(val, 1) >= round(best, 1) else s

    def hcell(text, bar=False):
        align = 'c|' if bar else 'c'
        return rf'\multicolumn{{1}}{{{align}}}{{\begin{{tabular}}{{@{{}}c@{{}}}}{text}\end{{tabular}}}}'

    titles = [r'\multirow{2}{*}{\textbf{Dataset}}',
              r'\multicolumn{1}{c|}{\multirow{2}{*}{\textbf{Model}}}']
    modes = [*fixed_modes, *(rf'Ragged ($\tau={tau}$)' for tau in thresholds)]
    widths = [3] * len(fixed_modes) + [4] * len(thresholds)
    rules, headers = [], []
    for i, (title, width) in enumerate(zip(modes, widths, strict=True)):
        bar = i < len(modes) - 1
        align = 'c|' if bar else 'c'
        titles.append(rf'\multicolumn{{{width}}}{{{align}}}{{\textbf{{{title}}}}}')
        start = 3 + len(headers)
        rules.append(rf'\cmidrule(lr){{{start}-{start+width-1}}}')
        headers.append(hcell(r'Acc\\(\%)'))
        if i >= len(fixed_modes):
            headers.append(hcell(r'Avg\\Loop'))
        headers.extend([hcell(r'Avg\\Tok'), hcell(r'Cost\\(K)', bar)])
    lines = [
        r'\newcommand{' + chr(92) + command + r'}{%',
        r'\begin{tabular}{c|l|' + '|'.join('r' * n for n in widths) + '}',
        r'\toprule', row(titles), ''.join(rules), ' & & ' + row(headers), r'\midrule',
    ]

    # Compute the product before rounding and before averaging across benchmarks.
    results = {k: {b: dict(x, generation_cost=x['length'] * x['depth'])
                   for b, x in group.items()} for k, group in by_group.items()}

    def block_rows(label, getter):
        rows = [['', name] for name, _ in models]
        rows[0][0] = rf'\multirow{{{len(rows)}}}{{*}}{{\textbf{{{label}}}}}'
        for index, keys in enumerate(zip(*(keys for _, keys in models), strict=True)):
            dynamic_mode = index >= len(fixed_modes)
            items = [getter(k) if k else None for k in keys]
            scores = [100 * x['p_at_1'] for x in items if x is not None]
            best = max(scores) if len(scores) > 1 else None
            for cells, item in zip(rows, items, strict=True):
                if item is None:
                    cells.extend(['--'] * widths[index])
                    continue
                cells.append(fmt_acc(100 * item['p_at_1'], best))
                if dynamic_mode:
                    cells.append(f"{item['depth']:.2f}")
                cells.append(f"{item['length']:,.0f}")
                cells.append(f"{item['generation_cost'] / 1000:.2f}")
        require(all(len(cells) == 2 + len(headers) for cells in rows), command, label)
        return [row(cells) for cells in rows]

    for bench in BENCHMARKS:
        label = DATASET_LABELS[bench]
        lines.extend(block_rows(label if include_loop else label.replace('$^*$', ''),
                                lambda k, b=bench: results[k].get(b)))
        lines.append(r'\midrule')

    def macro_avg(k):
        # A MATH-only observation cannot stand in for a nine-benchmark average.
        if not all(b in results[k] for b in BENCHMARKS):
            return None
        items = [results[k][b] for b in BENCHMARKS]
        return {f: sum(x[f] for x in items) / len(items)
                for f in ('p_at_1', 'depth', 'length', 'generation_cost')}

    lines.extend(block_rows('Average', macro_avg))
    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])
    return '\n'.join(lines)


def overview(data,audit,extra):
    math = audit['math']
    groups = data['groups']
    step = data['step']
    by_group = {}
    for name in NAMES:
        by_group[name] = dict(groups.get(name,{}))
        model = f'step{step}' if name.startswith('r') else 'base'
        mode = 'tau_0.'+name[1:] if dynamic(name) else mode_name(name)
        r = math[f'{model}_{mode}']
        require(r['count']==500, name, 'incomplete MATH')
        audited = dict(r,p_at_1=r['correct']/500)
        if 'MATH-500' in by_group[name]:
            require(all(by_group[name]['MATH-500'][k]==audited[k]
                        for k in ('p_at_1','length','depth','cost','finishes')),name,'MATH mismatch')
        else:
            by_group[name]['MATH-500'] = audited
    def cells(name,fields,benches):
        return [fmt(by_group[name][bench]) if bench in by_group[name] else ''
                for bench in benches for fmt in fields]
    p4 = lambda r:f"{100*r['p_at_4']:.1f}"
    by_group.update(loopopd_matched(extra, by_group))
    by_group['static3'] = fixed3_matched(by_group, extra['points']['of3'])
    titles = {}
    for key, title in zip(NAMES, SHORT, strict=True):
        titles[key] = title
        if key == 'dense4':
            titles['static3'] = 'Ouro Fixed-3'
    titles.update(lf4='LoopOPD Fixed-4', lf2='LoopOPD Fixed-2')
    output = main_results_table(by_group)
    output += table('MultiSample',['Model',*ABBR[1:5]],
                    [[title,*cells(k,[p4],BENCHMARKS[1:5])] for k,title in titles.items()])
    for label,metric in [('Depths',lambda r:f"{r['depth']:.3f}"),
                         ('Lengths',lambda r:f"{r['length']:,.0f}"),
                         ('Costs',lambda r:f"{r['cost']:,.0f}")]:
        output += table(label,['Model',*ABBR],
                        [[title,*cells(k,[metric],BENCHMARKS)] for k,title in titles.items()])
    ci_rows=[]
    for bench,abbr in zip(BENCHMARKS,ABBR,strict=True):
        line = [abbr]
        for pair in PAIRS:
            gains = data['intervals'].get(pair,{}).get(bench,{}).get('p_at_1')
            if bench == 'MATH-500':
                name = pair.split('-')[0]
                mode = 'tau_0.'+name[1:] if dynamic(name) else mode_name(name)
                observed = audit['differences'][f'step{step}-base_{mode}']
                require(gains is None or gains == observed, pair, 'inconsistent MATH interval')
                gains = observed
            if gains:
                x,l,u = gains
                line.append(f'${x:+.1f}\\;[{l:.1f},{u:.1f}]$')
            else:
                line.append('')
        ci_rows.append(line)
    output += table('Intervals',['Test',*PAIRS.values()],ci_rows)
    controls = {'r10-static2': '.10 vs. F2', 'r10-b40': '.10 vs. .40', 'r40-dense4': '.40 vs. F4'}
    comparisons = []
    for bench, label in zip(BENCHMARKS, ABBR, strict=True):
        comparisons.append([label, *(interval(data['intervals'][key][bench]['p_at_1'])
                                     for key in controls)])
    output += table('PolicyIntervals', ['Task', *controls.values()], comparisons)
    return output


def checkpoints(math):
    rows = []
    for step in TRAJECTORY:
        cells = [str(step)]
        for tau in ('0.10','0.40'):
            r = math.get(f'step{step}_tau_{tau}')
            cells += [f"{r['correct']/5:.1f}",f"{r['depth']:.3f}",f"{r['cost']:,.0f}"] if r else ['']*3
        for mode in ('static2','dense4'):
            r = math.get(f'step{step}_{mode}')
            cells.append(f"{r['correct']/5:.1f}" if r else '--')
        rows.append(cells)
    return table('StepResults',['Step','.10 P@1','Loops','Cost','.40 P@1','Loops','Cost','Fixed-2','Fixed-4'],rows)


def ablations(math):
    blocks = [
        (r'Update 48 Ablations (Eval $\tau=0.10$)', '0.10', [
            (r'\quad Four-Threshold, No-Detach (default)', 'original48'),
            (r'\quad Four-Threshold, w/ Detach', 'detach48'),
            (r'\quad Single-Threshold ($\tau=0.05$)', 'low48'),
        ]),
        (r'Update 96 Ablations (Eval $\tau=0.10$)', '0.10', [
            (r'\quad Four-Threshold, 8K Cap (default)', 'step96'),
            (r'\quad Eight-Threshold, 8K Cap', 'eight'),
            (r'\quad Four-Threshold, 4K Cap', '4k'),
        ]),
        (r'Update 96 Ablations (Eval $\tau=0.40$)', '0.40', [
            (r'\quad Four-Threshold, 8K Cap (default)', 'step96'),
            (r'\quad Eight-Threshold, 8K Cap', 'eight'),
            (r'\quad Four-Threshold, 4K Cap', '4k'),
        ]),
    ]
    lines = [
        r'\newcommand{\Ablations}{%',
        r'\begin{tabular}{lrrrrrr}',
        r'\toprule',
        r'\textbf{Configuration} & \textbf{P@1 (\%)} & \textbf{Loops} & \textbf{Avg Tok} & \textbf{Cost} & \textbf{Limit (\%)} & \textbf{Repeat (\%)} \\',
        r'\midrule',
    ]
    for bi, (title, tau, items) in enumerate(blocks):
        if bi > 0:
            lines.append(r'\midrule')
        lines.append(rf'\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\')
        vals = [math[k + '_tau_' + tau]['correct'] / 5 for _, k in items]
        best = max(vals)
        for (label, key), p1 in zip(items, vals, strict=True):
            r = math[key + '_tau_' + tau]
            f = r['finishes']
            p1_s = rf'\textbf{{{p1:.1f}}}' if round(p1, 1) >= round(best, 1) else f'{p1:.1f}'
            lines.append(row([
                label, p1_s, f"{r['depth']:.3f}", f"{r['length']:,.0f}",
                f"{r['cost']:,.0f}", f"{f.get('length', 0) / 5:.1f}", f"{f.get('repetition', 0) / 5:.1f}",
            ]))
    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])
    return '\n'.join(lines)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--require-all',action='store_true')
    args=ap.parse_args()
    audit=read(PAPER/'audit.json')
    math=audit['math']
    data=read(PAPER/'main_suite_summary.json')
    require(data['step']==128, 'unexpected main checkpoint')
    if args.require_all:
        require(data['groups'].keys()==NAMES.keys() and all(
            set(group)==set(BENCHMARKS) and sum(b['responses'] for b in group.values())==2156
            for group in data['groups'].values()), 'main results')
        for pair in PAIRS:
            require(all('p_at_1' in data['intervals'][pair][bench] for bench in BENCHMARKS),pair)
        for key in ('original48','detach48','low48','eight','4k',*(f'step{s}' for s in TRAJECTORY)):
            for tau in (('0.10',) if key.endswith('48') else ('0.10','0.40')):
                require(key+'_tau_'+tau in math,key,tau)
        require((PAPER/'probe'/f"step{data['step']}"/'summary.json').is_file(),'paired probe')
    text = '% Generated by scripts/analysis/paper_tables.py from the audited runs.\n'
    extra = read(RUNS/'extra_20261217/verified_fixed.json')
    text += overview(data,audit,extra)+checkpoints(math)+ablations(math)
    text += extra_tables(table, main_results_table, math, extra, BENCHMARKS, ABBR)
    (ROOT/'acl-style-files/observations.tex').write_text(text)


if __name__=='__main__':
    main()
