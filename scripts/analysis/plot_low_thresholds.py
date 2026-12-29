"""Plot low-threshold MATH-500 results from the accompanying, unrounded CSV.

    python scripts/analysis/plot_low_thresholds.py
    python scripts/analysis/plot_low_thresholds.py --paper
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import paper_style as ps


OUT = Path(__file__).resolve().parents[2] / 'docs/figures'
PAPER = OUT.parents[1] / 'acl-style-files/figures/fig_low_thresholds.pdf'
STEM = 'rad_low_thresholds'
BLUE = '#24649a'
GOLD = '#ab6b09'
L0 = '#7a3e9d'


def load_rows(path, n):
    with path.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for key in ('depth', 'length', 'accuracy', 'generation_cost'):
            r[key] = float(r[key])
        r['tau'] = float(r['tau']) if r['tau'] else None
        assert int(r['n']) == n
        assert math.isclose(r['accuracy'], 100 * int(r['correct']) / n)
        assert math.isclose(r['generation_cost'], r['length'] * r['depth'], rel_tol=1e-12)
        r['cost_k'] = r['generation_cost'] / 1000
    fixed, = (r for r in rows if r['name'] == 'Ouro Fixed-2')
    rad = sorted((r for r in rows if r['name'] == 'RAD-OPD Step 128'), key=lambda r: r['tau'])
    l0 = sorted((r for r in rows if r['name'] == 'L0-Refresh Step 128'), key=lambda r: r['tau'])
    assert len(rows) == 7 and fixed['tau'] is None and fixed['depth'] == 2
    assert [r['tau'] for r in rad] == [1e-5, 1e-4, 1e-3, .005]
    assert [r['tau'] for r in l0] == [.50, .60]
    for r in l0:
        r['series'] = 'L0'
    for r in rad:
        r['series'] = 'RAD'
    fixed['series'] = 'Fixed'
    return rad, l0, fixed


def annotate(ax, row, field, dx, dy, english, paper=False):
    fixed = row['tau'] is None
    series = row.get('series', 'RAD')
    color = GOLD if fixed else (L0 if series == 'L0' else ps.BLUE_DARK)
    if fixed:
        label = 'Fixed-2' if english else '固定两轮'
    elif series == 'L0':
        label = 'L0 τ=' + format(row['tau'], '.2f')
    else:
        label = 'τ=' + format(row['tau'], '.5f').rstrip('0')
    ha = 'center' if dx == 0 else ('right' if dx < 0 else 'left')
    pos = (row[field], row['accuracy'])
    value = f"{row['accuracy']:.1f}%" if field == 'depth' else f"{row[field]:.3f}K"
    gap = 3.7 if paper else 6
    lines = [(label, gap, 'normal'), (value, -gap, 'bold')]
    if paper and fixed:
        lines = [(label + '  ' + value, 0, 'bold')]
    for text, offset, weight in lines:
        ax.annotate(text, xy=pos, xytext=(dx, dy + offset), textcoords='offset points',
                    va='center', ha=ha, fontsize=6.7 if paper else 10.4, color=color, weight=weight,
                    bbox=dict(facecolor='white', edgecolor='none', pad=.3, alpha=.95), zorder=5)


def draw(rad, l0, fixed, english, preview, paper=False):
    ps.apply_style(label_size=8 if paper else 11)
    plt.rcParams.update({'font.family': ['DejaVu Sans'] if english else ['DejaVu Sans', 'Droid Sans Fallback'],
                         'axes.unicode_minus': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    if paper:
        # At ACL text width the caption supplies the title and sampling details.
        fig = plt.figure(figsize=(6.3, 1.62), facecolor='white')
        axes = [fig.add_axes([left, .215, .417, .745]) for left in (.07, .562)]
    else:
        fig = plt.figure(figsize=(12.6, 5.6), facecolor='white')
        axes = [fig.add_axes([left, .165, .412, .61]) for left in (.071, .56)]
    title = ('MATH-500   |   Low-threshold early exit' if english
             else 'MATH-500  低阈值早退的准确率与生成成本')
    if preview:
        title = 'PREVIEW  •  first 100 questions'
    handles = [Line2D([], [], linestyle='', marker=m, markersize=8.2, color=c, label=t)
               for m, c, t in [('o', BLUE, 'RAD-OPD  ·  Step 128'),
                               ('D', L0, 'L0-Refresh  ·  Step 128'),
                               ('s', ps.YELLOW_LINE, 'Ouro  ·  Fixed-2' if english else '原始 Ouro  ·  固定两轮')]]
    if not paper:
        fig.text(.052, .916, title, fontsize=17, color=ps.INK, weight='bold', va='center')
        fig.legend(handles=handles, ncol=2, loc='center right', bbox_to_anchor=(.977, .914),
                   borderaxespad=0, frameon=False, fontsize=11, handlelength=.9, columnspacing=1.5)
    rows = rad + l0 + [fixed]
    lo = 5 * math.floor((min(r['accuracy'] for r in rows) - 3) / 5)
    hi = 5 * math.ceil((max(r['accuracy'] for r in rows) + 3) / 5)
    cost = [r['cost_k'] for r in rows]
    xlo = math.floor((min(cost) - .055) * 10) / 10
    xhi = math.ceil((max(cost) + .055) * 10) / 10
    offsets = [[(13, -3), (-10, 6), (-10, 11), (0, -22), (-7, 6), (-7, 6), (-10, 15)],
               [(-11, 0), (11, 0), (11, -7), (-10, -1), (-8, -3), (-8, 6), (10, 15)]]
    if preview:
        offsets = [[(11, -5), (-10, 6), (-9, 14), (-10, 4), (-7, 6), (-7, 6), (-10, -10)],
                   [(11, 0), (11, 0), (11, -7), (-10, 2), (-8, -3), (-8, 6), (10, 9)]]
    if paper:
        offsets = [[(9, -2), (-6, 2), (-7, 6), (0, -14), (-7, -2), (-7, 6), (-5, 7)],
                   [(-6, 0), (6, -8), (-6, 0), (7, -4), (-8, -3), (-8, 6), (-4, 7)]]
    for i, (ax, field) in enumerate(zip(axes, ['depth', 'cost_k'])):
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MultipleLocator(10 if paper else 5))
        ax.set_ylabel('Pass@1 (%)' if english else '准确率（%）', labelpad=2 if paper else 6)
        ax.tick_params(direction='out', length=2 if paper else 3, pad=2 if paper else 4,
                       color=ps.BORDER, labelsize=7 if paper else 10)
        ax.grid(axis='y', linewidth=.7, color=ps.GRID)
        ax.set_axisbelow(True)
        for edge in ('top', 'right'):
            ax.spines[edge].set_visible(False)
        for edge in ('left', 'bottom'):
            ax.spines[edge].set_color(ps.BORDER)
        if i == 0:
            ax.set_xlim(1.3, 3.35)
            ax.xaxis.set_major_locator(MultipleLocator(.5 if paper else .1))
            heading = '(a)  Decode depth' if english else 'A   平均解码轮数与准确率'
            xlabel = 'Mean loops per decode token' if english else '平均实际解码轮数'
            ax.plot([r[field] for r in rad], [r['accuracy'] for r in rad],
                    color=ps.BLUE_MID, lw=1.2 if paper else 1.9, zorder=2)
            ax.plot([r[field] for r in l0], [r['accuracy'] for r in l0],
                    color=L0, lw=1.0 if paper else 1.6, zorder=2)
        else:
            ax.set_xlim(xlo, xhi)
            ax.xaxis.set_major_locator(MultipleLocator(.1 if xhi-xlo < .8 else (.5 if paper else .2)))
            heading = '(b)  Generation cost' if english else 'B   每题生成成本与准确率'
            xlabel = 'Generation cost (K token-loops per answer)' if english else '每题生成成本（千 token-loop）'
        if paper:
            xlabel = '(a)  Mean decode loops' if i == 0 else '(b)  ' + xlabel
        else:
            ax.set_title(heading, loc='left', fontsize=12, weight='bold', pad=10)
        ax.set_xlabel(xlabel, labelpad=2 if paper else 7)
        ax.axhline(fixed['accuracy'], color=ps.YELLOW_LINE, lw=.8 if paper else 1.1,
                   ls=(0, (4, 3)), zorder=1)
        for row, (dx, dy) in zip(rows, offsets[i], strict=True):
            reference = row is fixed
            marker = 's' if reference else ('D' if row.get('series') == 'L0' else 'o')
            color = ps.YELLOW_LINE if reference else (L0 if row.get('series') == 'L0' else BLUE)
            ax.scatter(row[field], row['accuracy'], s=31 if paper else 85,
                       linewidths=.75 if paper else 1.2, edgecolors='white',
                       marker=marker, color=color, zorder=4)
            annotate(ax, row, field, dx, dy, english, paper)
    note = ('Ouro-1.4B-Thinking    ·    One draw per problem    ·    8,192-token cap    ·    Cost = Avg Tok × Avg Loop, excluding the prompt'
            if english else 'Ouro-1.4B-Thinking    ·    每题采样一次，最多生成 8,192 个 token    ·    生成成本 = 平均生成长度 × 平均解码轮数，不计提示词')
    if not paper:
        fig.text(.052, .027, note, size=9.6, color=ps.SUBINK)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=OUT, help='Input CSV and output figure directory')
    p.add_argument('--preview', action='store_true', help='Layout check on the first 100 problems only')
    p.add_argument('--paper', action='store_true', help='Generate only the full-width ACL figure')
    args = p.parse_args()
    if args.preview and args.paper:
        p.error('The paper figure requires full MATH-500 data.')
    rad, l0, fixed = load_rows(args.directory / (STEM + '.csv'), 100 if args.preview else 500)
    if args.paper:
        fig = draw(rad, l0, fixed, True, False, paper=True)
        fig.savefig(PAPER, facecolor='white')
        plt.close(fig)
        return
    for english in (False, True):
        fig = draw(rad, l0, fixed, english, args.preview)
        name = ('preview' if args.preview else STEM) + ('_en' if english else '')
        for ext in ['png', 'pdf']:
            if english and ext == 'png':
                continue
            fig.savefig(args.directory / (name + '.' + ext), dpi=210, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
