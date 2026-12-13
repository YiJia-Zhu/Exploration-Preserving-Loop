"""Plot measured depth and accuracy for untrained early exits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

import paper_style as ps
from paper_data import PAPER, ROOT, RUNS, read, require

OUT_DIR = ROOT/'acl-style-files/figures'


def save(fig, name, folder=OUT_DIR):
    folder.mkdir(parents=True,exist_ok=True)
    for extension in ('pdf','png'):
        fig.savefig(folder/f'{name}.{extension}',bbox_inches='tight',dpi=220,pad_inches=.06)
    plt.close(fig)


def render():
    groups = read(PAPER/'audit.json')['math']
    bbh = []
    for path in ('ragged_bbh_rlt_1p4b/summary_core_rejudge.json',
                 'ragged_bbh_native_1p4b/summary_native_rejudge.json'):
        bbh.extend(read(RUNS/path)['cases'].values())
    require(all(r['questions']==135 and r['completions']==540 for r in bbh), 'BBH coverage')
    ps.apply_style(base_size=10)
    fig = plt.figure(figsize=(10,3.4),layout='constrained')
    grid = fig.add_gridspec(2,2,width_ratios=(1,1.12),height_ratios=(1.18,1))
    math = fig.add_subplot(grid[:,0])
    acc = fig.add_subplot(grid[0,1])
    depth = fig.add_subplot(grid[1,1],sharex=acc)
    for ax in (math,acc,depth):
        ps.style_axes(ax,grid_axis='y')
    math.set(title='(a) MATH-500  /  Ouro Thinking', xlabel='Mean executed decode loops',
             ylabel='Pass@1',xlim=(1.76,4.25), ylim=(34,92))
    math.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for mode, label, xy in [('static2','Static 2',(7,-3)),('dense4','Dense 4',(-43,-13)),
                             ('tau_0.10','0.10',(-6,-13)),('tau_0.15','0.15',(1,7)),
                             ('tau_0.20','0.20',(8,-3)),('tau_0.40','0.40',(7,-4))]:
        v = groups['base_'+mode]
        color = ps.RED if mode.startswith('tau') else ps.BLUE
        x, y = v['depth'],v['correct']/5
        math.scatter(x,y,color=color,s=40,marker='o' if color==ps.RED else 's',zorder=4)
        math.annotate(label,(x,y),xytext=xy,textcoords='offset points',color=color)
    lo,hi = (groups['base_'+m]['correct']/5 for m in ('tau_0.10','static2'))
    math.annotate('',(2,hi-1),(2,lo+1),arrowprops=dict(arrowstyle='<->',color=ps.SLATE))
    math.text(2.08,.5*(lo+hi),f'{hi-lo:.1f} pp',color=ps.SLATE,va='center')
    math.text(2.64,48,r'Ragged KV  ($\tau$ labels)',color=ps.RED)
    acc.set(title='(b) BBH  /  Ouro',ylabel='Pass@1',ylim=(32,78))
    depth.set(ylabel='Decode loops',xlabel=r'Exit threshold $\tau$',ylim=(1.25,4.5))
    acc.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    acc.tick_params(labelbottom=False)
    for policy,color,marker,label in [('native',ps.BLUE,'s','Native Ouro KV'),('ragged',ps.RED,'o','Ragged KV')]:
        group = sorted([r for r in bbh if r['endpoint']==policy],key=lambda x:x['threshold'])
        x = np.array([r['threshold'] for r in group])
        require(list(x)==[.1,.15,.2,.25,.3],policy)
        for ax,values in [(acc,[100*r['p_at_1'] for r in group]),(depth,[r['mean_decode_depth'] for r in group])]:
            ax.scatter(x,values,color=color,s=36,marker=marker,label=label,zorder=3)
    depth.set_xticks(x,[f'{t:.2f}' for t in x])
    depth.set_xlim(.08,.32)
    depth.set_yticks([2,3,4])
    acc.legend(loc='lower center',bbox_to_anchor=(.5,1.17),frameon=False,ncol=2,fontsize=9)
    gap = 100*sum((1 if r['endpoint']=='native' else -1)*r['p_at_1'] for r in bbh if r['threshold']==.2)
    acc.annotate('',(.2,64),(.2,43),arrowprops=dict(arrowstyle='<->',color=ps.SLATE))
    acc.text(.205,54,f'{gap:.1f} pp',ha='left',va='center',color=ps.SLATE)
    save(fig,'fig_motivation')


if __name__ == '__main__':
    render()
