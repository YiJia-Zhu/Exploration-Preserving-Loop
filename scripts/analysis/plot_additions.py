"""Draw empirical MATH cost frontiers for the two weights on their common settings."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/'ep_loop_runs/extra_20261217'


def label(k):
    t = k[1:]
    return f'固定 {t[1]}' if t.startswith('f') else f'{int(t)/100:.2f}'


def plot(data, path):
    ps.apply_style()
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig, panels = plt.subplots(2,2,figsize=(14,7.4),sharex='col',
                               gridspec_kw={'height_ratios':(3.4,1)})
    fig.subplots_adjust(left=.065,right=.98,top=.8,bottom=.16,wspace=.13,hspace=.09)
    fig.text(.042,.927,'MATH-500   /   预算内可达到的准确率',fontsize=17,weight='bold',color=ps.INK)
    fig.text(.042,.872,'Ouro-1.4B-Thinking    ·    同一批 500 题，每题采样一次    ·    最多生成 8,192 个新 token',
             fontsize=10.2,color=ps.SUBINK)
    colors={'o':ps.YELLOW_DARK,'r':ps.BLUE_DARK}
    handles=[Line2D([],[],marker='o',ms=7,lw=1.6,color=c,label=t)
             for c,t in zip(colors.values(),('原始 Ouro','RAD-OPD 128 步'))]
    handles.append(Line2D([],[],marker='s',ms=6,lw=0,color=ps.SLATE,label='固定轮数'))
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.982,.968),frameon=False,ncol=3,
               handlelength=1.5,columnspacing=1.6,handletextpad=.5,fontsize=10.4)
    points={k:v for k,v in data['points'].items() if k.startswith('o') or k in ('rf2','rf4','r05','r10','r40')}
    assert all(37<=p['accuracy']<=48 or 71<=p['accuracy']<=91 for p in points.values())
    for col,axis,title in [(0,'depth','按平均解码轮数比较'),(1,'cost','按每题 token-loop 比较')]:
        top,low=panels[:,col]
        for ax in (top,low):
            ps.style_box_axes(ax)
        top.set_title(title,fontsize=11.8,weight='bold',loc='left',pad=10)
        top.set_ylim(71,91)
        top.set_yticks([72,76,80,84,88])
        low.set_ylim(37,48)
        low.set_yticks([40,44])
        top.tick_params(axis='x',bottom=False)
        low.set_xlabel('平均解码轮数' if axis=='depth' else '每题 token-loop（含提示）',fontsize=10.5)
        if axis=='depth':
            top.set_ylabel('P@1  (%)')
            low.set_xticks([1.75,2,2.5,3,3.5,4],['1.75','2.0','2.5','3.0','3.5','4.0'])
        else:
            low.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        top.spines['bottom'].set_visible(False)
        low.spines['top'].set_visible(False)
        for ax,y in [(top,0),(low,1)]:
            ax.plot([0,1],[y,y],marker=[(-1,-.48),(1,.48)],ms=9,ls='none',
                    color=ps.SUBINK,transform=ax.transAxes,clip_on=False)
        xs=[v[axis] for v in points.values()]
        a,b=min(xs),max(xs)
        end=b+.09*(b-a)
        low.set_xlim(a-.09*(b-a),end)
        for prefix,c in colors.items():
            part=sorted(((k,v) for k,v in points.items() if k.startswith(prefix)),
                        key=lambda t:(t[1][axis],-t[1]['accuracy']))
            x,y=[],[]
            for k,p in part:
                if not y or p['accuracy']>y[-1]:
                    x.append(p[axis]);y.append(p['accuracy'])
                ax=top if p['accuracy']>70 else low
                ax.scatter(p[axis],p['accuracy'],color=c,edgecolor='white',marker='s' if k[1]=='f' else 'o',
                           s=44 if axis=='depth' and p[axis]==4 else 64,lw=.85,
                           zorder=6 if axis=='depth' and k=='o90' else 5)
            for ax in (top,low):
                ax.step([*x,end],[*y,y[-1]],where='post',lw=1.5,alpha=.84,color=c,zorder=2)
        offsets={'depth':{'of2':(-14,10),'o40':(-13,10),'o50':(-24,11),'o60':(0,11),
                          'o70':(0,-17),'of4':(0,23),'o90':(-23,-3),'r10':(-14,10),'r40':(5,16),
                          'r05':(18,-14),'rf2':(19,-17),'of3':(8,-17),'rf4':(0,-17)},
                 'cost':{'of2':(-4,10),'o40':(-9,10),'o50':(3,-29),'o60':(0,11),'o70':(0,-17),
                         'of4':(-8,23),'r10':(13,-13),'r40':(-10,12),'r05':(12,-13),
                         'rf2':(1,-17),'rf4':(-14,-19),'of3':(25,-18),'o90':(13,-16)}}
        for k in ('o05','o10','o15','o20'):
            offsets[axis][k]=(0,9) if k!='o15' or axis=='cost' else (0,-15)
        if axis=='depth':offsets[axis]['o10']=(-13,-11)
        for k,offset in offsets[axis].items():
            if k in points:
                p=points[k]
                ax=top if p['accuracy']>70 else low
                t=label(k)
                ax.annotate(t,(p[axis],p['accuracy']),xytext=offset,textcoords='offset points',
                            ha='center',fontsize=9,color=colors[k[0]],weight='bold',zorder=8)
    fig.text(.043,.039,'阶梯线为各模型预算内最高实测 P@1。圆点标注退出阈值，方点标注固定轮数。纵轴省略 48% 至 71% 的空白区间。',
             fontsize=9.9,color=ps.SUBINK)
    fig.savefig(path,dpi=190,facecolor='white')
    plt.close(fig)


def paper_frontier(data, path):
    """Show only measured budgets, with identical points on both cost axes."""
    ps.apply_style()
    fig, panels = plt.subplots(1, 2, figsize=(8.5, 3.05), sharey=True)
    fig.subplots_adjust(left=.066, right=.99, bottom=.16, top=.865, wspace=.09)
    colors = {'o': ps.YELLOW_DARK, 'r': ps.BLUE_DARK}
    handles = [Line2D([], [], marker='o', ms=6, lw=1.5, color=c, label=t)
               for c, t in zip(colors.values(), ('Original Ouro', 'RAD-OPD (128)'))]
    handles.append(Line2D([], [], marker='s', ms=5, lw=0, color=ps.SLATE, label='Fixed depth'))
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.53,1.022))
    points = {k: v for k,v in data['points'].items() if k.startswith('o') or k in ('rf2','rf4','r05','r10','r40')}
    specs = [
        ('depth', 'Mean executed decode loops', (1.69, 4.12),
         {'of2':(-3,9),'o40':(-12,6),'o60':(12,6),'r10':(9,-15),'r40':(-15,6),'o05':(6,7),'r05':(5,-15)}),
        ('cost', 'Token-loops per answer', (6150, 12060),
         {'of2':(8,8),'o40':(-15,6),'o60':(7,6),'r10':(14,-11),'r40':(-9,7),'o05':(0,7),'r05':(5,-14)})]
    for ax, (key, title, bounds, offsets) in zip(panels, specs, strict=True):
        ps.style_box_axes(ax)
        ax.set(xlim=bounds, ylim=(35, 94), xlabel=title, yticks=range(40,91,10))
        if key == 'cost':
            ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            ax.set_xticks([6500,8000,9500,11000])
        for prefix, color in colors.items():
            series = [(k, p) for k, p in points.items() if k.startswith(prefix)]
            x, y = [], []
            for k, p in sorted(series, key=lambda kv: (kv[1][key], -kv[1]['accuracy'])):
                if not y or p['accuracy'] > y[-1]:
                    x.append(p[key])
                    y.append(p['accuracy'])
                ax.scatter(p[key], p['accuracy'], marker='s' if k[1]=='f' else 'o',
                           s=34, color=color, edgecolor='white', lw=.6, zorder=4)
            ax.step([*x, bounds[1]], [*y, y[-1]], where='post', color=color, lw=1.4)
        for k, xy in offsets.items():
            p = points[k]
            label_text = 'F2' if k=='of2' else '.' + k[1:]
            ax.annotate(label_text, (p[key],p['accuracy']), xytext=xy, textcoords='offset points',
                        ha='center', fontsize=9, color=colors[k[0]], fontweight='bold', zorder=6)
    panels[0].set_ylabel('Pass@1 (%)')
    fig.savefig(path, facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview',action='store_true')
    mode.add_argument('--loop-fixed-only',action='store_true')
    mode.add_argument('--paper',action='store_true')
    args=parser.parse_args()
    report = 'verified_fixed.json' if args.loop_fixed_only or args.paper else 'verified.json'
    data=json.loads((WORK/('preview.json' if args.preview else report)).read_text())
    if args.paper:
        paper_frontier(data, ROOT/'acl-style-files/figures/fig_budget.pdf')
    else:
        plot(data,WORK/'preview.png' if args.preview else ROOT/'docs/figures/thinking_pareto.png')
