"""Paired changes, budget slices, difficulty and position effects on the full MATH-500."""
import argparse
from collections import Counter, defaultdict
import json
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from paper_data import (ORIG, PAPER, REF10, TRAJECTORY, math_rows, paired_ci, questions, read,
                        require, stats)
from plot_motivation import save
import paper_style as ps

COLORS = [ps.GREEN,ps.SAND,ps.BLUE,ps.PLUM]
FINISH = ('stop','length','repetition')
TRANSITIONS = [(False, True),(True, False),(True, True),(False, False)]


def breakdown(records):
    rows = list(records.values())
    summary = stats(rows)
    normal = [r for r in rows if r['finish_reason']=='stop']
    good = sum(r['correct'] for r in normal)
    summary['categories'] = [good,len(normal)-good,*[summary['finishes'].get(k,0) for k in FINISH[1:]]]
    summary['slices'] = {str(k):sum(r['budget_correct'][str(k)] for r in rows)/len(rows)
                         for k in (2048,4096,8192)}
    levels = []
    for level in range(1,6):
        group = [row for key,row in records.items() if questions()[key]['level']==level]
        hist = Counter(d for r in group for d in r['actual_execution_depths'][1:])
        levels.append(dict(level=level,n=len(group),p1=mean(r['correct'] for r in group),
                           shares=[hist[d]/hist.total() for d in range(1,5)]))
    positions = []
    for i in range(0,8192,1024):
        traces = [row['actual_execution_depths'][i+1:i+1025] for row in rows if row['response_tokens']>i+1]
        tokens = sum(map(len,traces))
        positions.append(dict(start=i+1,n=len(traces),tokens=tokens,
                              first=sum(seq.count(1) for seq in traces)/tokens if tokens else None))
    return dict(summary,levels=levels,positions=positions)


def compare(old,new):
    require(list(old)==list(new),'misaligned MATH records')
    changes = []
    reasons = {r:Counter() for r in FINISH}
    costs = defaultdict(list)
    for key,before in old.items():
        after = new[key]
        change = int(after['correct'])-int(before['correct'])
        reasons[before['finish_reason']][change] += 1
        transitions = (before['correct'],after['correct'])
        costs[transitions].append(after['executed_token_loops']-before['executed_token_loops'])
        changes.append(change)
    return dict(gains=paired_ci(changes),
                by_reason=[dict(reason=r,improved=c[1],regressed=c[-1],n=c.total()) for r,c in reasons.items()],
                transitions=[dict(key=k,n=len(costs[k]),delta=costs[k],mean=mean(costs[k]) if costs[k] else None)
                             for k in TRANSITIONS])


def transitions_plot(data,step):
    fig, axs = plt.subplots(2,3,figsize=(10.6,5.0),height_ratios=(1,1),layout='constrained')
    for i,(tau,row) in enumerate(data.items()):
        left, center, right = axs[i]
        for ax in axs[i]:
            ps.style_axes(ax,grid_axis='x')
        for j, name in enumerate(['base','student']):
            start = 0
            for n,c in zip(row[name]['categories'],COLORS,strict=True):
                left.barh(1-j,n,left=start,color=c,height=.52)
                if n >= 42:
                    left.text(start+n/2,1-j,str(n),ha='center',va='center',
                              color=ps.INK if c==ps.SAND else 'white',fontsize=9)
                start += n
        left.set(yticks=[1,0],yticklabels=['Ouro',f'Step {step}'],xlim=(0,500),xticks=[0,125,250,375,500],
                 ylabel=rf'$\tau={tau}$')
        groups = row['paired']['by_reason']
        for j, group in enumerate(groups):
            for key,sign,c in [('improved',1,ps.GREEN),('regressed',-1,ps.RED)]:
                n = group[key]
                center.barh(2-j,sign*n,color=c,height=.54)
                if n:
                    center.annotate(f'{sign*n:+d}',(sign*n,2-j),xytext=(3*sign,0),textcoords='offset points',
                                    va='center',ha='right' if sign<0 else 'left',
                                    fontsize=8,color=c)
        center.set(yticks=[2,1,0],yticklabels=['EOS','Length','Repeat'])
        center.axvline(0,lw=.7,color=ps.SLATE)
        center.margins(x=.2)
        for j,group in enumerate(row['paired']['transitions']):
            a = np.array(group['delta'])/1000
            if not len(a):
                continue
            offsets = np.random.default_rng(42+j).uniform(-.21,.21,len(a))
            right.scatter(a,3-j+offsets,color=ps.BLUE,alpha=.35,s=6,edgecolors='none')
            right.scatter(group['mean']/1000,3-j,marker='D',s=26,color=ps.OCHRE,edgecolor=ps.INK,lw=.45)
        right.axvline(0,lw=.85,color=ps.SLATE)
        right.set(yticks=[3,2,1,0],yticklabels=['Gain','Loss','Both right','Both wrong'])
        right.set_ylim(-.5,3.5)
    for j,title in enumerate(('How answers ended','Changes by original stop','Cost change by correctness')):
        axs[0,j].set_title(title)
    for j,label in enumerate(('Answers','Questions gained (+) or lost (−)','Change in token-loops (k)')):
        axs[1,j].set_xlabel(label)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c,label=label) for c,label in zip(
        COLORS,('EOS correct','EOS wrong','Length limit','Repetition'),strict=True)],
        frameon=False,loc='outside upper center',ncol=4)
    save(fig,'fig_mechanism')


def detail_plot(data,step):
    fig, axs = plt.subplots(2,3,figsize=(10.6,5.45),layout='constrained')
    for i,(tau,row) in enumerate(data.items()):
        left,center,right = axs[i]
        for ax in axs[i]:
            ps.style_axes(ax,grid_axis='y')
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        for j, name in enumerate(['base','student']):
            model = row[name]
            levels = model['levels']
            x = np.arange(1,6)+(j-.5)*.34
            bottom = np.zeros(5)
            for k,c in enumerate(COLORS):
                heights = np.array([r['shares'][k] for r in levels])*100
                left.bar(x,heights,width=.31,bottom=bottom,color=c)
                bottom += heights
            color = ps.RED if not j else ps.BLUE
            marker = 'o' if not j else '^'
            center.scatter(np.arange(1,6),[100*r['p1'] for r in levels],color=color,marker=marker,
                           label='Ouro' if not j else f'Step {step}',s=32)
            positions = model['positions']
            right.scatter(np.arange(1,9),[100*r['first'] for r in positions],marker=marker,
                          color=color,facecolors='none' if not j else color,s=36,zorder=3-j)
            for k,r in enumerate(positions):
                right.text(k+1,-10-10*j,str(r['n']),ha='center',fontsize=7.6,color=color)
        left.set_ylabel(rf'$\tau={tau}$')
        for ax in (left,center):
            ax.set_xticks(np.arange(1,6),[f"{r['level']}\n({r['n']})" for r in levels])
            ax.set_ylim(0,105)
        right.set(ylim=(-25,80),yticks=[0,20,40,60,80],xticks=range(1,9))
        right.set_xlim(.5,8.5)
    axs[0,0].set_title('Exit shares by level')
    axs[0,1].set_title('Pass@1 by level')
    axs[0,2].set_title('First-loop share by position')
    axs[1,0].set_xlabel('Level (questions)')
    axs[1,1].set_xlabel('Level (questions)')
    axs[1,2].set_xlabel('1,024-token bin (questions above)')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c,label=f'Loop {i+1}') for i,c in enumerate(COLORS)]
               +axs[0,1].get_legend_handles_labels()[0],ncol=6,frameon=False,loc='outside upper center')
    save(fig,'fig_difficulty')


def probe_plot(step):
    paths = [PAPER/'probe'/f'step{n}' for n in (0,step)]
    if not (paths[1]/'summary.json').exists():
        return
    settings = [read(p/'settings.json') for p in paths]
    for k in ('source_sha256','device','dtype','kl_dtype','interval','max_decode','ids','torch','threads'):
        require(settings[0][k]==settings[1][k],k)
    files = sorted(paths[0].glob('?'*64+'.json'))
    require(len(files)==24 and [read(p)['id'] for p in files]==settings[0]['ids'], 'probe questions')
    differences = []
    for p in files:
        a,b = read(p),read(paths[1]/p.name)
        require(all(a[k]==b[k] for k in ('id','sampling_seed','problem_sha256','response_tokens')), p)
        require([(t['position'],t['depth']) for t in a['points']]==
                [(t['position'],t['depth']) for t in b['points']],p)
        per_query = defaultdict(list)
        for old,new in zip(a['points'],b['points'],strict=True):
            per_query[(old['position']-1)//512].append(new['kl']-old['kl'])
        differences.append({k:mean(x) for k,x in per_query.items()})
    summary = [read(path/'summary.json') for path in paths]
    result = []
    for i,(orig,trained) in enumerate(zip(*summary,strict=True)):
        delta = np.array([r[i] for r in differences if i in r])
        require(len(delta)==orig['questions']==trained['questions'] and
                np.isclose(delta.mean(), trained['mean_kl']-orig['mean_kl'], atol=1e-12), i)
        rng = np.random.default_rng(42)
        samples = rng.choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
        result.append(dict(start=orig['start'],end=orig['end'],questions=len(delta),
                           original=orig['mean_kl'],student=trained['mean_kl'],change=delta.mean(),
                           ci95=np.quantile(samples,[.025,.975]).tolist(),lower_count=int((delta<0).sum())))
    (PAPER/'probe'/f'paired_step{step}.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,ax = plt.subplots(figsize=(5.6,2.6),layout='constrained')
    ps.style_axes(ax,grid_axis='y')
    for i,path in enumerate(paths):
        groups = read(path/'summary.json')
        ax.bar(np.arange(4)+(i-.5)*.35,[r['mean_kl'] for r in groups],width=.33,color=[ps.RED,ps.GREEN][i],
               label='Ouro' if not i else f'Step {step}')
    ax.set_xticks(np.arange(4),[f"{g['start']}–{g['end']}\n(n={g['questions']})" for g in groups])
    ax.set(xlabel='Decode positions',ylabel='Mean KL (nats)')
    ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0))
    save(fig,'fig_probe')


def render(step):
    ps.apply_style()
    data = {}
    for tau,folder in [('0.10',REF10),('0.40',ORIG/'ragged')]:
        mode = 'tau_'+tau
        base, trained = math_rows(folder,mode), math_rows(TRAJECTORY[step]/mode,mode)
        data[tau] = dict(base=breakdown(base),student=breakdown(trained),paired=compare(base,trained))
    (PAPER/f'paired_step{step}.json').write_text(json.dumps(data,indent=2)+'\n')
    transitions_plot(data,step)
    detail_plot(data,step)
    probe_plot(step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step',required=True,type=int,choices=TRAJECTORY)
    render(parser.parse_args().step)
