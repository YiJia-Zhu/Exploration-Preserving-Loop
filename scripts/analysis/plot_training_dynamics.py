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
    ps.apply_style(base_size=10.0, title_size=11.0, label_size=10.2)
    metrics = list(lines(RAD/'resume_step192/RAD-OPD/metrics.jsonl'))
    x = [m['update'] for m in metrics]
    require(x == list(range(1,193)), 'training history')
    scores = read(PAPER/'audit.json')['math']
    fig, axes = plt.subplots(2,3,figsize=(10.6,4.95),layout='constrained')
    for ax in axes.flat:
        ps.style_box_axes(ax,grid_axis='y')
    for ax,title,key,color in zip(axes[0],('Reverse KL','Rollout decode loops','Stopped completions'),
                ('mean_response_loss','mean_rollout_decode_depth','truncated_responses'),
                (ps.BLUE,ps.BLUE_MID,ps.SLATE),strict=True):
        for field,c,label in ([(key,color,'Length'),('repetition_stopped_responses',ps.YELLOW_LINE,'Repetition')]
                              if ax is axes[0,2] else [(key,color,None)]):
            y = np.array([m[field] for m in metrics])
            if label:
                y = 100*y/np.array([m['responses'] for m in metrics])
                ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            ax.plot(x,y,color=c,alpha=.25,linewidth=.72)
            ax.plot(x[6:],np.convolve(y,np.ones(7)/7,'valid'),color=c,lw=1.55,label=label)
        ax.set(title=title,xlim=(0,195),xticks=[1,48,96,144,192])
    axes[0,2].legend(fontsize=8.4,loc='upper right',frameon=True,edgecolor=ps.BORDER)
    for ax,title,key,scale in zip(axes[1],('MATH-500 Pass@1','Mean decode loops','Token-loops per answer (k)'),
                                  ('correct','depth','cost'),(.2,1,.001),strict=True):
        ax.axvline(128, color=ps.AMBER, linestyle=':', linewidth=1.1, zorder=1)
        for tau,c,marker in [(.1,ps.BLUE_MID,'o'),(.4,ps.BLUE_DARK,'s')]:
            xs = [step for step in TRAJECTORY if f'step{step}_tau_{tau:.2f}' in scores]
            ys = [scores[f'step{step}_tau_{tau:.2f}'][key]*scale for step in xs]
            ax.plot(xs, ys, marker=marker, color=c, linewidth=1.6, markersize=5.4,
                    zorder=4, label=rf'$\tau={tau:.2f}$')
            if ax is axes[1,0]:
                for step in xs:
                    axes[0,1].axvline(step,color=ps.SLATE,alpha=.18,lw=.65)
                    axes[0,1].scatter(step,scores[f'step{step}_tau_{tau:.2f}']['depth'],
                                      color=c,marker=marker,s=28,zorder=3)
        ax.set(title=title,xticks=list(TRAJECTORY),xlim=(87,201),xlabel='Update')
    axes[1,0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[1,0].legend(ncol=2,frameon=True,edgecolor=ps.BORDER,loc='lower right',fontsize=8.4)
    axes[1,0].set_ylim(70,90)
    save(fig,'fig_training_dynamics')


if __name__ == '__main__':
    render()
