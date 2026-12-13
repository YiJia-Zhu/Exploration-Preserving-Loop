"""Generate the manuscript's quantitative tables from validated observations only."""
import argparse

from paper_data import PAPER, ROOT, TRAJECTORY, read, require
from report_suite import BENCHMARKS, NAMES

ABBR = ['MATH','A24','A25','A26','AMC','Beyond','GPQA','Olymp.','HE']
GROUPS = ['Ouro Dense 4','Ouro Static 2','LoopOPD 96 Static 2',
          'Ouro Ragged 0.10','Ouro Ragged 0.40','RAD-OPD 0.10','RAD-OPD 0.40']
SHORT = ['Dense 4','Static 2','Loop 96','Base .10','Base .40','RAD .10','RAD .40']


def row(cells):
    return ' & '.join(cells) + r' \\'


def table(command,header,rows,fmt=None):
    pattern = fmt or 'l'+'r'*(len(header)-1)
    require(all(len(cells)==len(header) for cells in rows),command)
    return '\n'.join([r'\newcommand{'+chr(92)+command+r'}{%',r'\begin{tabular}{'+pattern+'}',
                     r'\toprule',row(header),r'\midrule',*map(row,rows),r'\bottomrule',
                     r'\end{tabular}}',''])


def overview(data,math):
    groups = data['groups']
    step = data['step']
    by_group = {}
    for name in NAMES:
        by_group[name] = dict(groups.get(name,{}))
        if name in ('b10','b40','r10','r40') and 'MATH-500' not in by_group[name]:
            label = ('base' if name.startswith('b') else f'step{step}')+'_tau_0.'+name[1:]
            if label in math:
                r = math[label]
                by_group[name]['MATH-500'] = dict(r,p_at_1=r['correct']/500)
    def cells(name,fields,benches):
        return [fmt(by_group[name][bench]) if bench in by_group[name] else ''
                for bench in benches for fmt in fields]
    p1 = lambda r:f"{100*r['p_at_1']:.1f}"
    p4 = lambda r:f"{100*r['p_at_4']:.1f}"
    output = table('MainResults',['Model and execution',*ABBR],
                   [[title,*cells(k,[p1],BENCHMARKS)] for k,title in zip(NAMES,GROUPS,strict=True)])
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
        for pair in ('r10-b10','r40-b40','r10-static2','r40-dense4'):
            gains = data['intervals'].get(pair,{}).get(bench,{}).get('p_at_1')
            if gains:
                x,l,u = gains
                line.append(f'${x:+.1f}\\;[{l:.1f},{u:.1f}]$')
            else:
                line.append('')
        ci_rows.append(line)
    output += table('Intervals',['Test','RAD .10 vs. Base .10','RAD .40 vs. Base .40',
                                 'RAD .10 vs. Static 2','RAD .40 vs. Dense 4'],ci_rows)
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
    return table('StepResults',['Step','.10 P@1','Loops','Cost','.40 P@1','Loops','Cost','Static 2','Dense 4'],rows)


def ablations(math):
    rows = []
    def add(title,key,tau):
        entry = [title,tau]
        r = math.get(key+'_tau_'+tau)
        if r:
            f = r['finishes']
            entry += [f"{r['correct']/5:.1f}",f"{r['depth']:.3f}",f"{r['length']:,.0f}",
                      f"{r['cost']:,.0f}", f"{f.get('length',0)/5:.1f}",f"{f.get('repetition',0)/5:.1f}"]
        else:
            entry += ['']*6
        rows.append(entry)
    for name,key in [('48, four, No-Detach','original48'),('48, four, Detach','detach48'),
                     ('48, fixed 0.05','low48')]:
        add(name,key,'0.10')
    for tau in ('0.10','0.40'):
        for name,key in [('96, four, 8K','step96'),('96, eight, 8K','eight'),('96, four, 4K','4k')]:
            add(name,key,tau)
    return table('Ablations',['Training',r'$\tau$','P@1','Loops','Length','Cost','Limit','Repeat'],rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--require-all',action='store_true')
    args=ap.parse_args()
    audit=read(PAPER/'audit.json')
    math=audit['math']
    data=read(PAPER/'suite_summary.json')
    if args.require_all:
        require(data['step'] in TRAJECTORY and data['groups'].keys()==NAMES.keys(), 'main results')
        for key in ('original48','detach48',*(f'step{s}' for s in TRAJECTORY)):
            for tau in (('0.10',) if key.endswith('48') else ('0.10','0.40')):
                require(key+'_tau_'+tau in math,key,tau)
        require((PAPER/'probe'/f"step{data['step']}"/'summary.json').is_file(),'paired probe')
    text = '% Generated by scripts/analysis/paper_tables.py from the audited runs.\n'
    text += overview(data,math)+checkpoints(math)+ablations(math)
    (ROOT/'acl-style-files/observations.tex').write_text(text)


if __name__=='__main__':
    main()
