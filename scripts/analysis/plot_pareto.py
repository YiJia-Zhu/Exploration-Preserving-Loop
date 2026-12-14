"""Plot observed accuracy against each compute measure without interpolating exits."""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from paper_data import PAPER, TRAJECTORY, read
from plot_motivation import save
import paper_style as ps


def render(step):
    ps.apply_style(base_size=10)
    rows = read(PAPER/'audit.json')['math']
    fig, axes = plt.subplots(1,2,figsize=(10.4,3.65))
    fig.subplots_adjust(left=.067, right=.975, bottom=.16, top=.81, wspace=.17)
    for j,ax in enumerate(axes):
        ps.style_axes(ax,grid_axis='y')
        ax.set(ylim=(33,95), xlim=(1.84,4.2) if not j else (5.85,12.35),
               xlabel='Mean executed decode loops' if not j else 'Token-loops per answer (k)')
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))

        def point(group, color, marker, name, text, offsets, *, hollow=False):
            r = rows[group]
            x = r['cost']/1000 if j else r['depth']
            y = r['correct']/5
            ax.scatter(x,y,s=88 if hollow else 34,marker=marker,edgecolor=color,
                       facecolor='none' if hollow else color,label=name,zorder=3)
            dx,dy = offsets[j]
            ax.annotate(text,(x,y),xytext=(dx,dy),textcoords='offset points',
                        ha='center',color=color,fontsize=9)

        point('base_static2',ps.BLUE,'s','Ouro fixed','2',[(-4,7),(-4,7)])
        point('base_dense4',ps.BLUE,'s',None,'4',[(0,7),(0,7)])
        if f'step{step}_static2' in rows:
            point(f'step{step}_static2',ps.GREEN,'o',f'RAD {step} fixed','2',
                  [(0,-14),(0,-14)],hollow=True)
        if f'step{step}_dense4' in rows:
            point(f'step{step}_dense4',ps.GREEN,'o',None,'4',[(0,-15),(0,-15)],hollow=True)
        for i,tau in enumerate(('0.10','0.15','0.20','0.40')):
            point('base_tau_'+tau, ps.RED,'o','Ouro Ragged KV' if not i else None,tau,
                  [((0,-14),(0,7),(0,-14),(-10,7))[i], ((0,7),(0,7),(0,7),(-7,8))[i]])
        if step != 96:
            point('step96_tau_0.10', ps.OCHRE,'D','RAD 96 Ragged KV','0.10',[(7,-13),(0,-14)])
        for i,tau in enumerate(('0.10','0.40')):
            point(f'step{step}_tau_'+tau,ps.GREEN,'^',f'RAD {step} Ragged KV' if not i else None,tau,
                  [((-10,-1),(5,6))[i], ((-11,-10),(9,7))[i]])
    axes[0].set_ylabel('MATH-500 Pass@1')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=len(handles),loc='upper center',frameon=False,
               handletextpad=.25,columnspacing=1.4)
    save(fig,'fig_pareto')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step',required=True,type=int,choices=TRAJECTORY)
    render(parser.parse_args().step)
