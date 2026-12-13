"""Render the cumulative Step 192 training history and only completed evaluation points."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from paper_data import PAPER, RAD, TRAJECTORY, lines, read, require
from plot_motivation import save
import paper_style as ps


def render():
    ps.apply_style()
    metrics = list(lines(RAD/'resume_step192/RAD-OPD/metrics.jsonl'))
    x = [m['update'] for m in metrics]
    require(x == list(range(1,193)), 'training history')
    scores = read(PAPER/'audit.json')['math']
    fig, axes = plt.subplots(2,3,figsize=(10.6,4.95),layout='constrained')
    for ax in axes.flat:
        ps.style_axes(ax,grid_axis='y')
    for ax,title,key,color in zip(axes[0],('Reverse KL','Rollout decode loops','Stopped completions'),
                ('mean_response_loss','mean_rollout_decode_depth','truncated_responses'),
                (ps.BLUE,ps.GREEN,ps.OCHRE),strict=True):
        for field,c,label in ([(key,color,'Length'),('repetition_stopped_responses',ps.RED,'Repetition')]
                              if ax is axes[0,2] else [(key,color,None)]):
            y = np.array([m[field] for m in metrics])
            if label:
                y = 100*y/np.array([m['responses'] for m in metrics])
                ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            ax.plot(x,y,color=c,alpha=.28,linewidth=.72)
            ax.plot(x[6:],np.convolve(y,np.ones(7)/7,'valid'),color=c,lw=1.45,label=label)
        ax.set(title=title,xlim=(0,195),xticks=[1,48,96,144,192])
    axes[0,2].legend(fontsize=8,loc='upper right',frameon=False)
    for ax,title,key,scale in zip(axes[1],('MATH-500 Pass@1','Mean decode loops','Token-loops per answer (k)'),
                                  ('correct','depth','cost'),(.2,1,.001),strict=True):
        for tau,c,marker in [(.1,ps.RED,'o'),(.4,ps.BLUE,'s')]:
            for step in TRAJECTORY:
                label = f'step{step}_tau_{tau:.2f}'
                if label in scores:
                    ax.scatter(step,scores[label][key]*scale,marker=marker,color=c,zorder=4,
                               s=37,label=rf'$\tau={tau:.2f}$' if step==96 else None)
                    if ax is axes[1,0]:
                        axes[0,1].axvline(step,color=ps.SLATE,alpha=.17,lw=.65)
                        axes[0,1].scatter(step,scores[label]['depth'],color=c,marker=marker,s=27,zorder=3)
        ax.set(title=title,xticks=list(TRAJECTORY),xlim=(87,201),xlabel='Update')
    axes[1,0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[1,0].legend(ncol=2,frameon=False,loc='lower right',fontsize=8)
    axes[1,0].set_ylim(68,91)
    save(fig,'fig_training_dynamics')


if __name__ == '__main__':
    render()
