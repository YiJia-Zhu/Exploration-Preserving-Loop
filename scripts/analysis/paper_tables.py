"""Generate the manuscript's quantitative tables from validated observations only."""
import argparse

from paper_data import LOOP_EVAL, PAPER, ROOT, TRAJECTORY, read, require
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


def loopopd_matched(audit):
    math_r = audit['math']['loop96_static2']
    require(math_r['count'] == 500, 'incomplete LoopOPD MATH')
    suite_dir = LOOP_EVAL / 'benchmark_suite/static2'
    settings = read(suite_dir / 'settings.json')
    require(settings['max_new_tokens'] == 8192 and settings['max_loops'] == 2, 'LoopOPD HumanEval settings')
    he_r = read(suite_dir / 'summary.json')['HumanEval']
    require(he_r['questions'] == 164 and he_r['responses'] == 164, 'incomplete LoopOPD HumanEval')
    return {
        'MATH-500': {'p_at_1': math_r['correct'] / 500, 'length': math_r['length']},
        'HumanEval': {'p_at_1': he_r['p_at_1'], 'length': he_r['response_tokens'] / he_r['responses']},
    }


def main_results_table(by_group, loop_f2):
    modes = [('dense4', 'rdense4', False), ('static2', 'rstatic2', False),
             ('b10', 'r10', True), ('b40', 'r40', True)]
    def fmt_acc(val, best):
        s = f'{val:.1f}'
        return rf'\textbf{{{s}}}' if round(val, 1) >= round(best, 1) else s
    def hcell(text, bar=False):
        align = 'c|' if bar else 'c'
        return rf'\multicolumn{{1}}{{{align}}}{{\begin{{tabular}}{{@{{}}c@{{}}}}{text}\end{{tabular}}}}'
    lines = [
        r'\newcommand{\MainResults}{%',
        r'\begin{tabular}{c|l|rr|rr|rrr|rrr}',
        r'\toprule',
        (r'\multirow{2}{*}{\textbf{Dataset}} & \multicolumn{1}{c|}{\multirow{2}{*}{\textbf{Model}}} & '
         r'\multicolumn{2}{c|}{\textbf{Fixed-4}} & '
         r'\multicolumn{2}{c|}{\textbf{Fixed-2}} & '
         r'\multicolumn{3}{c|}{\textbf{Ragged ($\tau=0.10$)}} & '
         r'\multicolumn{3}{c}{\textbf{Ragged ($\tau=0.40$)}} \\'),
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}',
        ' & & ' + ' & '.join([
            hcell(r'Acc\\(\%)'), hcell(r'Avg\\Tok', True),
            hcell(r'Acc\\(\%)'), hcell(r'Avg\\Tok', True),
            hcell(r'Acc\\(\%)'), hcell(r'Avg\\Loop'), hcell(r'Avg\\Tok', True),
            hcell(r'Acc\\(\%)'), hcell(r'Avg\\Loop'), hcell(r'Avg\\Tok'),
        ]) + r' \\',
        r'\midrule',
    ]
    def block_rows(label, getter, loop_entry=None, include_loop=True):
        nrows = 3 if include_loop else 2
        orig_cells = [rf'\multirow{{{nrows}}}{{*}}{{\textbf{{{label}}}}}', 'Original']
        loop_cells = ['', 'LoopOPD']
        rad_cells = ['', 'RAD-OPD']
        for base_k, rad_k, show_loop in modes:
            b, r = getter(base_k), getter(rad_k)
            ba, ra = 100 * b['p_at_1'], 100 * r['p_at_1']
            la = 100 * loop_entry['p_at_1'] if (base_k == 'static2' and loop_entry) else None
            best = max(x for x in (ba, ra, la) if x is not None)
            orig_cells.append(fmt_acc(ba, best))
            rad_cells.append(fmt_acc(ra, best))
            if show_loop:
                orig_cells.append(f"{b['depth']:.2f}")
                rad_cells.append(f"{r['depth']:.2f}")
            orig_cells.append(f"{b['length']:,.0f}")
            rad_cells.append(f"{r['length']:,.0f}")
            if include_loop:
                if la is not None:
                    loop_cells.extend([fmt_acc(la, best), f"{loop_entry['length']:,.0f}"])
                else:
                    loop_cells.extend(['--'] * (3 if show_loop else 2))
        return [row(orig_cells), row(loop_cells), row(rad_cells)] if include_loop else [row(orig_cells), row(rad_cells)]
    for bench in BENCHMARKS:
        lines.extend(block_rows(DATASET_LABELS[bench], lambda k, b=bench: by_group[k][b],
                                loop_entry=loop_f2.get(bench), include_loop=True))
        lines.append(r'\midrule')
    def macro_avg(k):
        items = [by_group[k][b] for b in BENCHMARKS]
        return {f: sum(x[f] for x in items) / len(items) for f in ('p_at_1', 'depth', 'length')}
    lines.extend(block_rows('Average', macro_avg, include_loop=False))
    lines.extend([r'\bottomrule', r'\end{tabular}}', ''])
    return '\n'.join(lines)


def overview(data,audit):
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
    p1 = lambda r:f"{100*r['p_at_1']:.1f}"
    p4 = lambda r:f"{100*r['p_at_4']:.1f}"
    output = main_results_table(by_group, loopopd_matched(audit))
    output += table('MultiSample',['Model',*ABBR[1:5]],
                    [[title,*cells(k,[p4],BENCHMARKS[1:5])] for k,title in zip(NAMES,SHORT,strict=True)])
    for label,metric in [('Depths',lambda r:f"{r['depth']:.3f}"),
                         ('Lengths',lambda r:f"{r['length']:,.0f}"),
                         ('Costs',lambda r:f"{r['cost']:,.0f}")]:
        output += table(label,['Model',*ABBR],
                        [[title,*cells(k,[metric],BENCHMARKS)] for k,title in zip(NAMES,SHORT,strict=True)])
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
            cells.append(f"{r['correct']/5:.1f}" if r else '')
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
    text += overview(data,audit)+checkpoints(math)+ablations(math)
    (ROOT/'acl-style-files/observations.tex').write_text(text)


if __name__=='__main__':
    main()
