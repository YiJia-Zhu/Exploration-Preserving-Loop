"""Plot the single non-Thinking trajectory and paired Step 128 effects."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/'ep_loop_runs/plainbench_20261217'
STEPS = (0,1,16,32,48,64,80,96,112,128)
MODES = {'f4':('固定四轮',ps.BLUE_DARK,'s'), 'r40':('τ = 0.40',ps.BLUE_MID,'o'),
         'f2':('固定两轮',ps.YELLOW_DARK,'D'), 'r10':('τ = 0.10','#DD9824','^')}


def setup():
    ps.apply_style()
    plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'axes.unicode_minus':False})


def finish(fig, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, facecolor='white', dpi=190)
    plt.close(fig)


def trajectory(data, dest):
    setup()
    fig,axes=plt.subplots(2,2,figsize=(12.4,7.45))
    fig.subplots_adjust(left=.078,right=.975,top=.813,bottom=.117,wspace=.207,hspace=.39)
    fig.text(.035,.936,'非 Thinking Ouro-1.4B  /  MATH-500 训练轨迹',fontsize=16,weight='bold')
    fig.text(.035,.885,'每个点为 500 题实测值。原始权重与九个训练检查点使用相同的题目和种子。',color=ps.SUBINK,fontsize=10.2)
    handles = [Line2D([],[],color=c,marker=mk,lw=1.7,ms=5,label=t,ls='--' if t.startswith('τ') else '-') for t,c,mk in MODES.values()]
    fig.legend(handles=handles,ncol=4,loc='upper right',bbox_to_anchor=(.982,.974),fontsize=10,
               handlelength=1.6,columnspacing=1.3,handletextpad=.5,frameon=False)
    for ax,(mt,title,scale) in zip(axes.ravel(),[
            ('p1','P@1  (%)',100),('cost','每条回答的 token-loop',1),
            ('depth','Ragged KV 平均解码轮数',1),('length','平均生成长度  (token)',1)]):
        ps.style_box_axes(ax)
        ax.set_title(title,loc='left',weight='bold',fontsize=11.5,pad=9)
        for m,(label,color,marker) in MODES.items():
            if mt=='depth' and m.startswith('f'):
                continue
            values=[data[('s'+str(i) if i else 'base')+'/'+m][mt]*scale for i in STEPS]
            ax.plot(range(len(STEPS)),values,lw=1.85,color=color,marker=marker,ms=5.7,
                    markeredgecolor='white',markeredgewidth=.72,ls='-' if m.startswith('f') else '--')
        ax.set_xticks(range(len(STEPS)),['原始',*map(str,STEPS[1:])])
        ax.set_xlim(-.28,len(STEPS)-.72)
        ax.margins(y=.145)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        if mt=='cost':
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        if mt=='depth':
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
    fig.text(.037,.032,'横轴依次列出已保存步数。Step 48 取自 128 步长训。轮数按解码 token 加权，整题算量计入提示。',color=ps.SUBINK,fontsize=9.7)
    finish(fig,dest)


def paired(data,dest):
    setup()
    fig,axes=plt.subplots(1,3,figsize=(12.8,6.55))
    fig.subplots_adjust(left=.155,right=.978,top=.782,bottom=.165,wspace=.16)
    fig.text(.033,.92,'非 Thinking Ouro-1.4B  /  动态早退的配对变化',fontsize=16,weight='bold')
    fig.text(.033,.861,'Step 128 减原始权重，同一阈值逐题配对。准确率向右更好，轮数和算量向左更省。',color=ps.SUBINK,fontsize=10.4)
    handles=[Line2D([],[],marker=m,color=c,lw=1.5,ms=6,label=f'τ = {t}') for m,c,t in
             [('^',ps.YELLOW_DARK,'0.10'),('o',ps.BLUE_DARK,'0.40')]]
    fig.legend(handles=handles,ncol=2,loc='upper right',bbox_to_anchor=(.975,.974),frameon=False)
    names=list(data)
    for j,(ax,key,title) in enumerate(zip(axes, ['p1','depth','cost'],
            ['ΔP@1  (百分点)','Δ 平均解码轮数','Δ 平均 token-loop'])):
        for i,name in enumerate(names):
            if i%2==0:
                ax.axhspan(i-.5,i+.5,color=ps.BG_BLUE,lw=0)
            for m,offset,c,marker in [('r10',-.155,ps.YELLOW_DARK,'^'), ('r40',.155,ps.BLUE_DARK,'o')]:
                v,lo,hi=data[name]['s128/'+m]['vs_base'][key]
                ax.hlines(i+offset,lo,hi,color=c,lw=1.45,zorder=3)
                ax.plot(v,i+offset,marker=marker,ms=6.2,color=c,mec='white',mew=.55,zorder=4)
        ax.axvline(0,color=ps.SPINE,lw=.95,zorder=2)
        ax.set_yticks(range(len(names)),names if j==0 else ['']*len(names))
        ax.tick_params(axis='y',length=0,pad=8,labelsize=10.3)
        ax.set_ylim(len(names)-.5,-.5)
        extent=max(abs(n) for n in ax.get_xlim())
        ax.set_xlim(-extent,extent)
        ax.xaxis.set_major_locator(MaxNLocator(5,symmetric=True))
        ax.set_title(title,weight='bold',pad=11)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color(ps.BORDER)
        ax.grid(axis='x',color=ps.GRID,ls='--',lw=.6)
        if key=='cost':
            ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.text(.033,.059,'横线为按题配对重采样 10,000 次所得的单项 95% 区间。每题四条的任务按题重采样，区间未做多重比较校正。',color=ps.SUBINK,fontsize=9.6)
    finish(fig,dest)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=WORK/'verified.json')
    ap.add_argument('--dest',type=Path,default=ROOT/'docs/figures')
    args=ap.parse_args()
    report=json.loads(args.source.read_bytes())
    assert len(report['sweep'])==40 and len(report['suites'])==9
    assert all(len(g)==8 for g in report['suites'].values())
    trajectory(report['sweep'],args.dest/'ouro_plain_steps.png')
    paired(report['suites'],args.dest/'ouro_plain_bench.png')
