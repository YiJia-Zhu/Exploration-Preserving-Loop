"""Generate the manuscript's quantitative tables from validated observations only."""
import argparse
import csv
import json
from statistics import mean

from paper_data import PAPER, ROOT, RUNS, TRAJECTORY, digest, read, require
from report_loop128 import loop128_results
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
    loop = extra['loop']
    for key, depth in [('lf2', 2), ('lf4', 4), ('l10', None), ('l40', None)]:
        if depth is not None:
            require(set(loop[key]) == set(BENCHMARKS), key, 'incomplete LoopOPD')
        for bench, item in loop.get(key, {}).items():
            ref = groups['dense4'][bench]
            require((depth is None or item['depth'] == depth) and
                    all(item[f] == ref[f] for f in ('questions', 'responses')) and
                    abs(item['p_at_1'] * item['responses'] - item['correct']) < 1e-8,
                    key, bench, 'mismatched LoopOPD result')
    return {key: loop[key] for key in ('lf4', 'lf2', 'l10', 'l40') if key in loop}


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


def transposed_main_results_table(by_group, command='MainResults', sections=None):
    """Render Thinking results with methods as rows and (Acc, Cost) per benchmark."""
    results = {
        k: {b: dict(x, generation_cost=x['length'] * x['depth'])
            for b, x in group.items()}
        for k, group in by_group.items()
    }

    def macro_avg(k):
        if k not in results or not all(b in results[k] for b in BENCHMARKS):
            return None
        items = [results[k][b] for b in BENCHMARKS]
        return {
            f: sum(x[f] for x in items) / len(items)
            for f in ('p_at_1', 'depth', 'length', 'generation_cost')
        }

    def mhead(text, bar=True):
        align = 'c|' if bar else 'c'
        return rf'\multicolumn{{2}}{{{align}}}{{\begin{{tabular}}{{@{{}}c@{{}}}}{text}\end{{tabular}}}}'

    bench_headers = [
        mhead(r'\textbf{MATH-}\\\textbf{500}$^*$'),
        mhead(r'\textbf{AIME}\\\textbf{2024}$^\dagger$'),
        mhead(r'\textbf{AIME}\\\textbf{2025}$^\dagger$'),
        mhead(r'\textbf{AIME}\\\textbf{2026}$^\dagger$'),
        mhead(r'\textbf{AMC}\\\textbf{23}$^\dagger$'),
        mhead(r'\textbf{Beyond}\\\textbf{AIME}'),
        mhead(r'\textbf{GPQA-}\\\textbf{Diamond}'),
        mhead(r'\textbf{Olympiad}\\\textbf{Bench}'),
        mhead(r'\textbf{Human}\\\textbf{Eval}'),
    ]

    # Column layout: Method, Policy | 9 x (Acc, Cost) separated by | | Avg (Acc, Loop, Cost)
    col_spec = 'll|' + '|'.join(['rr'] * len(BENCHMARKS)) + '|rrr'
    ncols = 2 + 2 * len(BENCHMARKS) + 3

    top_row = [
        r'\multirow{3}{*}{\textbf{Method}}',
        r'\multicolumn{1}{l|}{\multirow{3}{*}{\textbf{Policy}}}',
        *bench_headers,
        r'\multicolumn{3}{c}{\textbf{Average}}',
    ]
    cmidrules = []
    for i in range(len(BENCHMARKS)):
        c0 = 3 + 2 * i
        cmidrules.append(rf'\cmidrule(lr){{{c0}-{c0 + 1}}}')
    avg_c0 = 3 + 2 * len(BENCHMARKS)
    cmidrules.append(rf'\cmidrule(lr){{{avg_c0}-{avg_c0 + 2}}}')

    sub_row = [
        '', '',
        *([r'\multicolumn{1}{c}{Acc}', r'\multicolumn{1}{c|}{Cost}'] * len(BENCHMARKS)),
        r'\multicolumn{1}{c}{Acc$\uparrow$}',
        r'\multicolumn{1}{c}{Loop$\downarrow$}',
        r'\multicolumn{1}{c}{Cost$\downarrow$}',
    ]

    if sections is None:
        sections = [
            (r'Upper Bound (Full Depth)', False, [
                ('Original (Teacher)', 'Fixed-4', 'dense4', False),
            ]),
            (r'$\sim$3-Loop Budget (Static \& Dynamic Ragged KV)', True, [
                ('Original', 'Fixed-3', 'static3', False),
                ('Original', r'$\tau=0.40$', 'b40', False),
                ('LoopOPD', r'$\tau=0.40$', 'l40', False),
                ('RAD-OPD', r'$\tau=0.40$', 'r40', True),
                ('RAD-OPD-L0', '', None, True),
            ]),
            (r'$\sim$2-Loop Budget (Static \& Dynamic Ragged KV)', True, [
                ('Original', 'Fixed-2', 'static2', False),
                ('Original', r'$\tau=0.10$', 'b10', False),
                ('CDB', r'$r_{\min}=2$', None, False),
                ('LoopOPD', r'$\tau=0.10$', 'l10', False),
                ('RAD-OPD', r'$\tau=0.10$', 'r10', True),
                ('RAD-OPD-L0', r'$\tau=0.254$', 'refresh', True),
            ]),
        ]

    def fmt_acc(val, best):
        s = f'{val:.1f}'
        return rf'\textbf{{{s}}}' if best is not None and round(val, 1) >= round(best, 1) else s

    lines = [
        r'\newcommand{' + chr(92) + command + r'}{%',
        r'\begin{tabular}{' + col_spec + '}',
        r'\toprule',
        row(top_row),
        ''.join(cmidrules),
        row(sub_row),
        r'\midrule',
    ]

    for si, (title, highlight_best, entries) in enumerate(sections):
        if title == '__BANNER__':
            if si > 0:
                lines.append(r'\midrule')
            lines.append(rf'\rowcolor{{modelrow}} \multicolumn{{{ncols}}}{{c}}{{{highlight_best}}} \\')
            continue
        if si > 0 and sections[si - 1][0] != '__BANNER__':
            lines.append(r'\midrule')
        lines.append(rf'\multicolumn{{{ncols}}}{{l}}{{\textit{{{title}}}}} \\')

        best_by_bench = {}
        best_avg = None
        if highlight_best:
            for b in BENCHMARKS:
                vals = [100 * results[k][b]['p_at_1'] for _, _, k, _ in entries
                        if k is not None and k in results and b in results[k]]
                best_by_bench[b] = max(vals) if len(vals) > 1 else None
            avg_vals = [100 * macro_avg(k)['p_at_1'] for _, _, k, _ in entries
                        if k is not None and macro_avg(k) is not None]
            best_avg = max(avg_vals) if len(avg_vals) > 1 else None

        for label, policy, key, is_ours in entries:
            prefix = r'\rowcolor{oursrow} ' if is_ours else ''
            if key is None:
                cells = [prefix + label, policy] + [''] * (2 * len(BENCHMARKS) + 3)
                lines.append(row(cells))
                continue
            avg = macro_avg(key)
            allow_partial = key in {'h0012500', 'h0170000', 'refresh26_low'}
            if not allow_partial:
                require(avg is not None, command, key, 'incomplete benchmark coverage')
            cells = [prefix + label, policy]
            for b in BENCHMARKS:
                if key in results and b in results[key]:
                    item = results[key][b]
                    cells.append(fmt_acc(100 * item['p_at_1'], best_by_bench.get(b)))
                    cells.append(f"{item['generation_cost'] / 1000:.1f}")
                else:
                    cells.extend(['', ''])
            if avg is not None:
                cells.append(fmt_acc(100 * avg['p_at_1'], best_avg))
                cells.append(f"{avg['depth']:.2f}")
                cells.append(f"{avg['generation_cost'] / 1000:.1f}")
            else:
                cells.extend(['', '', ''])
            require(len(cells) == ncols, command, key)
            lines.append(row(cells))

    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])

    return '\n'.join(lines)


def main_results_26b_table(by_group, command='MainResultsTwoSixB'):
    """Render the standalone Ouro-2.6B-Thinking nine-benchmark scaling table."""
    low_key = 'refresh26_low' if 'refresh26_low' in by_group else None
    low_policy = (rf'$\tau={by_group[low_key]["MATH-500"]["tau"]}$'
                  if low_key is not None else '')
    sections = [
        (r'Upper Bound (Full Depth)', False, [
            ('Original (Teacher)', 'Fixed-4', None, False),
        ]),
        (r'$\sim$3-Loop Budget (Static \& Dynamic Ragged KV)', True, [
            ('Original', 'Fixed-3', None, False),
            ('Original', '', None, False),
            ('RAD-OPD-L0', '', None, True),
        ]),
        (r'$\sim$2-Loop Budget (Static \& Dynamic Ragged KV)', True, [
            ('Original', 'Fixed-2', None, False),
            ('Original', '', None, False),
            ('RAD-OPD-L0', low_policy, low_key, True),
        ]),
    ]
    return transposed_main_results_table(by_group, command=command, sections=sections)


def static_reference_table(by_group, command='StaticResults'):
    """Render the full seven-row static-depth reference table for the appendix."""
    sections = [
        (r'Static Depth Baselines (Reference)', False, [
            ('Original (Teacher)', 'Fixed-4', 'dense4', False),
            ('Original', 'Fixed-3', 'static3', False),
            ('Original', 'Fixed-2', 'static2', False),
            ('LoopOPD', 'Fixed-4', 'lf4', False),
            ('LoopOPD', 'Fixed-2', 'lf2', False),
            ('RAD-OPD', 'Fixed-4', 'rdense4', False),
            ('RAD-OPD', 'Fixed-2', 'rstatic2', False),
        ]),
    ]
    return transposed_main_results_table(by_group, command=command, sections=sections)


def main_results_table(by_group, command='MainResults', include_loop=True):
    if command == 'MainResults':
        return transposed_main_results_table(by_group, command=command)
    fixed_modes = ['Fixed-4', 'Fixed-2']
    thresholds = ('0.10', '0.40')
    models = [('Original', ('dense4', 'static2', 'b10', 'b40')),
              ('RAD-OPD', ('rdense4', 'rstatic2', 'r10', 'r40'))]
    if include_loop:
        models.insert(1, ('LoopOPD', ('lf4', 'lf2', 'l10', 'l40')))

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
        for index, keys in enumerate(zip(*(keys for _, keys in models), strict=True)):
            dynamic_mode = index >= len(fixed_modes)
            items = [getter(k) if k in results else None for k in keys]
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
        rows[0][0] = rf'\multirow{{{len(rows)}}}{{*}}{{\textbf{{{label}}}}}'
        require(all(len(cells) == 2 + len(headers) for cells in rows), command, label)
        return [row(cells) for cells in rows]

    for bench in BENCHMARKS:
        label = DATASET_LABELS[bench]
        lines.extend(block_rows(label if include_loop else label.replace('$^*$', ''),
                                lambda k, b=bench: results[k].get(b)))
        lines.append(r'\midrule')

    def macro_avg(k):
        # Partial settings never contribute a nine-benchmark average.
        if not all(b in results[k] for b in BENCHMARKS):
            return None
        items = [results[k][b] for b in BENCHMARKS]
        return {f: sum(x[f] for x in items) / len(items)
                for f in ('p_at_1', 'depth', 'length', 'generation_cost')}

    lines.extend(block_rows('Average', macro_avg))
    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])

    return '\n'.join(lines)


def loopopd_comparison(groups, gains):
    rows = []
    for suffix in ('10', '40'):
        key = 'l' + suffix
        scores = []
        for prefix in ('b', 'l', 'r'):
            group = groups.get(prefix + suffix, {})
            scores.append(100 * mean(group[b]['p_at_1'] for b in BENCHMARKS)
                          if set(group) == set(BENCHMARKS) else None)
        gap = '--'
        if key in gains and None not in scores:
            point, low, high = gains[key]
            require(abs(scores[2] - scores[1] - point) < 1e-8, key, 'inconsistent Pass@1 difference')
            gap = rf'${point:+.2f}\;[{low:.2f},{high:.2f}]$'
        rows.append(['0.' + suffix, *('--' if x is None else f'{x:.2f}' for x in scores), gap])
    return table('ThresholdComparison', [r'$\tau$', 'Ouro', 'LoopOPD', 'RAD-OPD',
                                        r'RAD-OPD $-$ LoopOPD [95\% CI]'], rows)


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
        audited = dict(r,p_at_1=r['correct']/500,responses=r['count'])
        if 'MATH-500' in by_group[name]:
            require(all(by_group[name]['MATH-500'][k]==audited[k]
                        for k in ('p_at_1','length','depth','cost','finishes')),name,'MATH mismatch')
        else:
            by_group[name]['MATH-500'] = audited
    refresh_path = ROOT / 'ep_loop_runs/rad_opd_l0_refresh_20261225/continue128/refresh_main_table.json'
    refresh = read(refresh_path)
    require(refresh['step'] == 128 and refresh['tau'] == '0.254' and
            refresh['responses'] == 2156 and set(refresh['results']) == set(BENCHMARKS),
            'incomplete Layer-0 refresh main-table result')
    by_group['refresh'] = {
        bench: dict(item) for bench, item in refresh['results'].items()
    }
    def cells(name,fields,benches):
        return [fmt(by_group[name][bench]) if bench in by_group[name] else '--'
                for bench in benches for fmt in fields]
    p4 = lambda r:f"{100*r['p_at_4']:.1f}"
    by_group.update(loopopd_matched(extra, by_group))
    by_group['static3'] = fixed3_matched(by_group, extra['points']['of3'])
    for ekey in ('h0012500', 'h0170000'):
        ep = extra['points'][ekey]
        by_group[ekey] = {
            'MATH-500': {
                'p_at_1': ep['correct'] / 500.0,
                'depth': ep['depth'],
                'length': ep['length'],
                'cost': ep['cost'],
                'responses': 500,
            }
        }
    main26_path = RUNS / 'ablate_20261228/main26/checked.json'
    if main26_path.is_file():
        m26 = read(main26_path)
        s26 = m26['summary']
        require(s26['questions'] == 500 and s26['responses'] == 500,
                'incomplete 2.6B MATH-500 result')
        by_group['refresh26_low'] = {
            'MATH-500': {
                'p_at_1': s26['p_at_1'],
                'depth': m26['depth'],
                'length': s26['response_tokens'] / s26['responses'],
                'cost': m26['cost'],
                'responses': s26['responses'],
                'tau': str(m26['tau']),
            }
        }
    main_keys = ('dense4', 'static3', 'static2', 'lf4', 'lf2', 'rdense4', 'rstatic2', 'b10', 'l10', 'r10', 'refresh', 'b40', 'l40', 'r40')
    responses = sum(item['responses'] for k in main_keys for item in by_group[k].values())

    # Export audited MATH-500 points (including low-threshold sweep) for Figure 3.
    pts = extra['points']
    def from_extra(key, label):
        p = pts[key]
        return {
            'key': key,
            'label': label,
            'acc': p['accuracy'],
            'depth': p['depth'],
            'cost_k': p['length'] * p['depth'] / 1000.0,
        }

    def from_group_math(key, label):
        p = by_group[key]['MATH-500']
        return {
            'key': key,
            'label': label,
            'acc': 100.0 * p['p_at_1'],
            'depth': p['depth'],
            'cost_k': p['length'] * p['depth'] / 1000.0,
        }

    low_csv = ROOT / 'docs/figures/rad_low_thresholds.csv'
    rad_low = []
    with low_csv.open(encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            if r['name'] == 'RAD-OPD Step 128':
                tau_f = float(r['tau'])
                tau_lbl = {1e-5: r'$10^{-5}$', 1e-4: r'$10^{-4}$',
                           1e-3: r'$10^{-3}$', 0.005: '.005'}[tau_f]
                rad_low.append({
                    'key': f'r_{r["tau"]}',
                    'tau': tau_f,
                    'label': tau_lbl,
                    'acc': float(r['accuracy']),
                    'depth': float(r['depth']),
                    'cost_k': float(r['generation_cost']) / 1000.0,
                })
    rad_low.sort(key=lambda x: x['tau'])
    require(len(rad_low) == 4, 'expected four low-threshold RAD-OPD points')

    refresh_pts = []
    refresh_paired = RUNS / 'rad_opd_l0_refresh_20261225/continue128/paired.json'
    if refresh_paired.is_file():
        for rec in read(refresh_paired):
            if rec.get('step') == 128:
                tau_str = str(rec['tau'])
                refresh_pts.append({
                    'key': f'ref_{tau_str}',
                    'tau': float(tau_str),
                    'label': tau_str[1:] if tau_str.startswith('0.') else tau_str,
                    'acc': rec['correct'] / 5.0,
                    'depth': float(rec['depth']),
                    'cost_k': float(rec['cost']) / 1000.0,
                })
    ablate_metrics_path = RUNS / 'ablate_20261228/metrics.json'
    if ablate_metrics_path.is_file():
        ablate_metrics = read(ablate_metrics_path)
        for mkey, tau_val, tau_str, lbl in [
            ('Refresh 128 + L0 τ=0.1', 0.10, '0.10', '.10'),
            ('Refresh 128 + L0 τ=0.4', 0.40, '0.40', '.40'),
        ]:
            if mkey in ablate_metrics and not any(p['key'] == f'ref_{tau_str}' for p in refresh_pts):
                rec = ablate_metrics[mkey]
                refresh_pts.append({
                    'key': f'ref_{tau_str}',
                    'tau': tau_val,
                    'label': lbl,
                    'acc': 100.0 * float(rec['pass_at_1']),
                    'depth': float(rec['avg_loop']),
                    'cost_k': float(rec['cost']) / 1000.0,
                })
    for sub, tau_val, tau_str, lbl in [
        ('l050', 0.50, '0.50', '.50'),
        ('l060', 0.60, '0.60', '.60'),
    ]:
        spath = RUNS / 'ablate_20261228' / sub / 'summary.json'
        if spath.is_file() and not any(p['key'] == f'ref_{tau_str}' for p in refresh_pts):
            rec = read(spath)
            refresh_pts.append({
                'key': f'ref_{tau_str}',
                'tau': tau_val,
                'label': lbl,
                'acc': 100.0 * float(rec['pass_at_1']),
                'depth': float(rec['avg_loop']),
                'cost_k': float(rec['cost']) / 1000.0,
            })
    existing_pareto_path = ROOT / 'acl-style-files/figures/main_pareto_data.json'
    if existing_pareto_path.is_file():
        for rec in read(existing_pareto_path).get('rad_opd_refresh', []):
            if not any(p['key'] == rec['key'] for p in refresh_pts):
                refresh_pts.append(rec)
    refresh_pts.sort(key=lambda x: x['tau'])

    math_pareto = {
        'original_fixed': [
            from_extra('of2', 'F2'),
            from_extra('of3', 'F3'),
            from_extra('of4', 'F4'),
        ],
        'loopopd_fixed': [
            from_group_math('lf2', 'Loop F2'),
            from_group_math('lf4', 'Loop F4'),
        ],
        'original_ragged': [
            from_extra('o05', '.05'),
            from_extra('o10', '.10'),
            from_extra('o15', '.15'),
            from_extra('o20', '.20'),
            from_extra('o40', '.40'),
            from_extra('o50', '.50'),
            from_extra('o60', '.60'),
            from_extra('o70', '.70'),
            from_extra('o90', '.90'),
        ],
        'loopopd_ragged': [
            from_group_math('l10', '.10'),
            from_group_math('l40', '.40'),
        ],
        'rad_opd': [
            *rad_low,
            from_extra('r05', '.05'),
            from_extra('r10', '.10'),
            from_extra('r40', '.40'),
        ],
        'rad_opd_refresh': refresh_pts,
    }
    (ROOT / 'acl-style-files/figures/main_pareto_data.json').write_text(
        json.dumps(math_pareto, indent=2) + '\n'
    )
    titles = {}
    for key, title in zip(NAMES, SHORT, strict=True):
        titles[key] = title
        if key == 'dense4':
            titles['static3'] = 'Ouro Fixed-3'
    titles.update(lf4='LoopOPD Fixed-4', lf2='LoopOPD Fixed-2')
    for key, title in [('l10', 'LoopOPD .10'), ('l40', 'LoopOPD .40')]:
        if key in by_group:
            titles[key] = title
    output = rf'\newcommand{{\MainResponses}}{{{responses:,}}}' + '\n'
    output += main_results_table(by_group)
    output += main_results_26b_table(by_group)
    output += static_reference_table(by_group)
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
    output += loopopd_comparison(by_group, extra['dynamic_gains'])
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
    # Prefer the 2026-12-28 audited ablation bundle.  The older audit contains
    # several prefill-inclusive costs and leaves the newer component rows empty.
    ablation_run = RUNS / 'ablate_20261228'
    audited_metrics = read(ablation_run / 'metrics.json') if (ablation_run / 'metrics.json').is_file() else {}
    paired48 = read(ablation_run / 'paired48.json') if (ablation_run / 'paired48.json').is_file() else {}
    high48 = read(ablation_run / 'high.json') if (ablation_run / 'high.json').is_file() else {}

    def from_audited(name):
        r = audited_metrics.get(name)
        if r is None:
            return None
        return (100.0 * r['pass_at_1'], r['avg_loop'], r['cost'] / 1000.0)

    def from_paired(name):
        r = paired48.get(name)
        if r is None:
            return None
        return (100.0 * r['pass_at_1'], r['avg_loop'], r['cost'] / 1000.0)

    def from_high(name):
        r = high48.get(name)
        if r is None:
            return None
        return (100.0 * r['pass_at_1'], r['avg_loop'], r['cost'] / 1000.0)

    # Load verified Step 128 L0-Refresh tau=0.254 MATH-500 result if present.
    refresh_128_254 = None
    paired_path = RUNS / 'rad_opd_l0_refresh_20261225/continue128/paired.json'
    if paired_path.is_file():
        for rec in read(paired_path):
            if rec.get('step') == 128 and str(rec.get('tau')) == '0.254':
                refresh_128_254 = (rec['correct'] / 5.0, rec['depth'], rec['cost'] / 1000.0)
                break

    def from_math(key):
        r = math[key]
        return (r['correct'] / 5.0, r['depth'], r['length'] * r['depth'] / 1000.0)

    def fmt_triple(val):
        if val is None:
            return ['', '', '']
        if val == '--':
            return ['--', '--', '--']
        acc, depth, cost_k = val
        return [f'{acc:.1f}', f'{depth:.2f}', f'{cost_k:.2f}']

    # Unified Step-48 training ablations aligned by target decode depth (~2 vs ~3 loops)
    # rather than raw threshold tau, with each row explicitly reporting its evaluated tau.
    rad48_40 = from_high('四阈值 48 τ=0.40')
    low48_10 = from_high('单阈值 0.05 训练 48（复用） τ=0.10') or from_math('low48_tau_0.10')
    low48_40 = from_high('单阈值 0.05 训练 48 τ=0.40')
    wide48_10 = from_high('宽阈值 48 τ=0.10')
    wide48_40 = from_high('宽阈值 48 τ=0.40')
    step48_l0_254 = from_paired('四阈值 τ=0.254')
    step48_l0_40 = from_paired('四阈值 τ=0.4')

    def fmt_depth_block(tau_s, val, bold_acc=False):
        if val == '--':
            return ['--', '--', '--', '--']
        if val is None:
            return [tau_s, '', '', '']
        acc, depth, cost_k = val
        acc_s = rf'\textbf{{{acc:.1f}}}' if bold_acc else f'{acc:.1f}'
        return [tau_s, acc_s, f'{depth:.2f}', f'{cost_k:.2f}']

    ablation_rows = [
        (True, r'\textbf{Full (Ours)}',
         '0.254', step48_l0_254, '0.40', step48_l0_40),
        (False, r'\quad w/ Single-$\tau=0.20$',
         '0.254', None, '0.40', None),
        '__MIDRULE__',
        (False, r'w/o L0',
         '0.10', from_math('original48_tau_0.10'), '0.40', rad48_40),
        (False, r'\quad w/ Detach',
         '0.10', from_math('detach48_tau_0.10'), '--', '--'),
        (False, r'\quad w/ Single-$\tau=0.05$',
         '0.10', low48_10, '0.40', low48_40),
        (False, r'\quad w/ Wide-$\tau$',
         '0.10', wide48_10, '0.40', wide48_40),
    ]

    data_rows = [r for r in ablation_rows if isinstance(r, tuple)]
    best_low = max(v[0] for _, _, _, v, _, _ in data_rows if isinstance(v, tuple))
    best_high = max(v[0] for _, _, _, _, _, v in data_rows if isinstance(v, tuple))

    lines = [
        r'\newcommand{\Ablations}{%',
        r'\begin{tabular}{l|rrrr|rrrr}',
        r'\toprule',
        r'\multirow{2}{*}{\textbf{Configuration}}'
        r' & \multicolumn{4}{c|}{\textbf{Dynamic Ragged KV ($\sim$2 Loops)}}'
        r' & \multicolumn{4}{c}{\textbf{Dynamic Ragged KV ($\sim$3 Loops)}} \\',
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
        r' & $\tau$ & Acc (\%) & Loop & Cost (K) & $\tau$ & Acc (\%) & Loop & Cost (K) \\',
        r'\midrule',
    ]
    for entry in ablation_rows:
        if entry == '__MIDRULE__':
            lines.append(r'\midrule')
            continue
        shade, label, t_lo, v_lo, t_hi, v_hi = entry
        b_lo = isinstance(v_lo, tuple) and round(v_lo[0], 1) >= round(best_low, 1)
        b_hi = isinstance(v_hi, tuple) and round(v_hi[0], 1) >= round(best_high, 1)
        cells = [label, *fmt_depth_block(t_lo, v_lo, b_lo), *fmt_depth_block(t_hi, v_hi, b_hi)]
        prefix = r'\rowcolor{oursrow} ' if shade else ''
        lines.append(prefix + row(cells))
    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])

    # Keep historical Update 96 ablations (8K vs. 4K cap and 8-threshold) for the appendix.
    legacy_blocks = [
        (r'Update 96 Sensitivity (Eval $\tau=0.10$)', '0.10', [
            (r'\quad Four-Threshold, 8K Cap (default)', 'step96'),
            (r'\quad Eight-Threshold, 8K Cap', 'eight'),
            (r'\quad Four-Threshold, 4K Cap', '4k'),
        ]),
        (r'Update 96 Sensitivity (Eval $\tau=0.40$)', '0.40', [
            (r'\quad Four-Threshold, 8K Cap (default)', 'step96'),
            (r'\quad Eight-Threshold, 8K Cap', 'eight'),
            (r'\quad Four-Threshold, 4K Cap', '4k'),
        ]),
    ]
    lines.extend([
        r'\newcommand{\AblationsLegacy}{%',
        r'\begin{tabular}{lrrrrrr}',
        r'\toprule',
        r'\textbf{Configuration} & \textbf{P@1 (\%)} & \textbf{Loops} & \textbf{Avg Tok} & \textbf{Cost} & \textbf{Limit (\%)} & \textbf{Repeat (\%)} \\',
        r'\midrule',
    ])
    for bi, (title, tau, items) in enumerate(legacy_blocks):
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

    # Matched FP32 fixed-depth and dynamic controls from the same audited bundle.
    fp32_data = read(ablation_run / 'fp32.json') if (ablation_run / 'fp32.json').is_file() else {}
    fp32_vs_f2 = fp32_data.get('vs_fixed2', {})
    fp32_rows = []
    for name, label, cmp_mode in [
            ('原始 Fixed-2 FP32', r'Original Fixed-2', None),
            ('Refresh 128 Fixed-2 FP32', r'RAD-OPD-L0 Fixed-2', 'matched'),
            ('Refresh 128 τ=0.254', r'RAD-OPD-L0 ($\tau=0.254$)', 'vs_f2'),
            ('原始 Fixed-4 FP32', r'Original Fixed-4', None),
            ('Refresh 128 Fixed-4 FP32', r'RAD-OPD-L0 Fixed-4', 'matched')]:
        r = audited_metrics.get(name)
        if r is not None:
            if cmp_mode == 'matched':
                delta = r.get('vs_matched_depth_pp')
            elif cmp_mode == 'vs_f2':
                delta = fp32_vs_f2.get(name, {}).get('difference_pp')
            else:
                delta = None
            delta_s = '--' if delta is None else rf'${delta[0]:+.1f}\;[{delta[1]:+.1f},{delta[2]:+.1f}]$'
            fp32_rows.append((label, r['pass_at_1'] * 100, r['avg_loop'], r['cost'] / 1000, delta_s))
    lines.extend([
        r'\newcommand{\FPChecks}{%',
        r'\begin{tabular}{lrrrr}',
        r'\toprule',
        r'\textbf{Configuration (FP32 vLLM-RLT)} & \textbf{Acc (\%)} & \textbf{Loop} & \textbf{Cost (K)} & \textbf{$\Delta$ vs.\ Orig.\ Fixed [95\% CI]} \\',
        r'\midrule',
    ])
    for label, acc, depth, cost, delta in fp32_rows:
        lines.append(row([label, f'{acc:.1f}', f'{depth:.2f}', f'{cost:.2f}', delta]))
    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])

    # Controlled single-GPU H100 wall-clock latency and physical KV memory benchmark.
    lat_path = ablation_run / 'latency/summary.json'
    if lat_path.is_file():
        lat = read(lat_path)['groups']
        lat_order = [
            ('dense4', 'Fixed-4 (Dense 4-Loop)'),
            ('fixed2', 'Fixed-2 (Static 2-Loop)'),
            ('ragged', r'Ragged KV ($\tau=0.254$)'),
            ('l0', r'Ragged KV + L0 ($\tau=0.254$)'),
        ]
        lines.extend([
            r'\newcommand{\LatencyChecks}{%',
            r'\begin{tabular}{lrrrrrrrr}',
            r'\toprule',
            r'\textbf{Policy (Ouro-1.4B-Thinking, FP32)} & \textbf{Wall (s)} & \textbf{Tok/s} & \textbf{s/Q} & \textbf{Gen Tok} & \textbf{Loop} & \textbf{Preempt} & \textbf{Peak (GiB)} & \textbf{KV (GiB)} \\',
            r'\midrule',
        ])
        for key, label in lat_order:
            g = lat[key]
            lines.append(row([
                label,
                f"{g['seconds']:,.1f}",
                f"{g['tokens_s']:.1f}",
                f"{g['seconds_per_question']:.2f}",
                f"{g['tokens']:,}",
                f"{g['avg_depth']:.2f}",
                str(g['server']['preemptions']),
                f"{g['peak_MiB'] / 1024:.2f}",
                f"{g['physical_kv_bytes'] / (1024 ** 3):.2f}",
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
    # Keep the original threshold sweep, but use the matched 128-update baseline throughout.
    extra.update(loop128_results())
    text += overview(data,audit,extra)+checkpoints(math)+ablations(math)
    text += extra_tables(table, main_results_table, math, extra, BENCHMARKS, ABBR)
    (ROOT/'acl-style-files/observations.tex').write_text(text)


if __name__=='__main__':
    main()
