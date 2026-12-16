"""Figure 1 with the original baselines and the complete verified threshold sweep."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

import paper_style as ps
from paper_data import PAPER, RUNS, read, require

WORK = RUNS/'fig1_20261216'
GOLD_LINE = getattr(ps, 'YELLOW_LINE', ps.OCHRE)
GOLD_TEXT = getattr(ps, 'YELLOW_DARK', ps.OCHRE)


def collect(points):
    reference = read(PAPER/'audit.json')['math']
    fixed = {2: reference['base_static2']['correct']/5, 4: reference['base_dense4']['correct']/5}
    ragged = {}
    for t in (.10, .15, .20, .40):
        v = reference[f'base_tau_{t:.2f}']
        require(v['count'] == 500, 'MATH', t)
        ragged[t] = (v['depth'], v['correct']/5)
    bbh = {'native': {}, 'ragged': {}}
    for path in (RUNS/'ragged_bbh_rlt_1p4b/summary_core_rejudge.json',
                 RUNS/'ragged_bbh_native_1p4b/summary_native_rejudge.json'):
        for r in read(path)['cases'].values():
            if r['endpoint'] in bbh:
                require(r['questions'] == 135 and r['completions'] == 540, path)
                bbh[r['endpoint']][r['threshold']] = (r['mean_decode_depth'], r['p_at_1']*100)
    for g, r in points.items():
        if g.startswith('m'):
            require(r['questions'] == r['completions'] == 500, g)
            if g == 'mf3':
                require(r['depth'] == 3 and r['endpoint'] == 'fixed', g)
                fixed[3] = r['correct']/5
            else:
                require(r['threshold'] not in ragged and r['endpoint'] == 'ragged', g)
                ragged[r['threshold']] = (r['depth'], r['correct']/5)
        else:
            policy = r['endpoint']
            require(r['questions'] == 135 and r['completions'] == 540 and r['threshold'] not in bbh[policy], g)
            bbh[policy][r['threshold']] = (r['depth'], r['p_at_1']*100)
    return fixed, ragged, bbh


def axes(xlabel, values):
    ps.apply_style(base_size=12, label_size=12.5)
    fig, ax = plt.subplots(figsize=(3.2, 2.72))
    fig.subplots_adjust(left=.19, right=.965, top=.845, bottom=.19)
    ps.style_axes(ax, grid_axis='y')
    low = max(0, 10 * math.floor((min(values)-7)/10))
    high = min(103, 10 * math.ceil((max(values)+7)/10))
    ax.set(xlabel=xlabel, ylabel='Pass@1 (%)', ylim=(low, high))
    ax.set_yticks(range(low, high + 1, 10))
    return fig, ax


def series(ax, xs, ys, label, first):
    ax.plot(xs, ys, '--s' if first else '-o', color=ps.BLUE if first else GOLD_LINE,
            linewidth=1.55, markersize=5.0, label=label, zorder=3 if first else 4)


def save(fig, ax, folder, panel):
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), frameon=False, ncol=2, fontsize=10.5,
              handlelength=1.6, columnspacing=1., handletextpad=.4, borderaxespad=.15, borderpad=.1)
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ('png', 'pdf'):
        fig.savefig(folder/f'fig_motivation_{panel}.{ext}', dpi=260, metadata={'Creator': 'Figure 1'})
    plt.close(fig)


def label_thresholds(ax, ragged, gap):
    """Keep threshold labels clear of the markers, neighboring labels, and connecting lines."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi/72
    occupied = [gap.get_window_extent(renderer).padded(px)]
    x, y = ax.transData.transform((2, ragged[.10][1]))
    occupied.append(Bbox.from_extents(x-3*px, y, x+3*px, gap.get_window_extent(renderer).ymax + 10*px))
    for line in ax.lines:
        for x, y in ax.transData.transform(line.get_xydata()):
            occupied.append(Bbox.from_extents(x-3*px, y-3*px, x+3*px, y+3*px))
    paths = [line.get_path().transformed(line.get_transform()) for line in ax.lines]
    for tau, xy in sorted(ragged.items()):
        label = ax.annotate(f'{tau:.2f}', xy, xytext=(0, 0), textcoords='offset points',
                            fontsize=9.3, va='center', ha='center', color=GOLD_TEXT, zorder=5)
        options = []
        for r in (10, 16, 23, 31, 39):
            for dx, dy in ((0, -1), (0, 1), (-.85, .8), (.85, -.8), (-.85, -.8), (.85, .8), (1.4, 0), (-1.4, 0)):
                offset = (dx*r, dy*r)
                label.set_position(offset)
                box = label.get_window_extent(renderer).padded(px)
                if ax.bbox.contains(box.xmin, box.ymin) and ax.bbox.contains(box.xmax, box.ymax):
                    score = 300*box.count_overlaps(occupied) + r + 42*sum(
                        p.intersects_bbox(box, filled=False) for p in paths)
                    options.append((score, offset, box))
        _, offset, box = min(options, key=lambda v: v[0])
        label.set_position(offset)
        occupied.append(box)
        if math.hypot(*offset) > 14.5:
            ax.annotate('', xy, xytext=offset, textcoords='offset points',
                        arrowprops=dict(arrowstyle='-', color=GOLD_TEXT, lw=.6, shrinkA=6, shrinkB=3))


def draw_math(folder, fixed, ragged):
    fig, ax = axes('Mean decode loops', [*fixed.values(), *(v[1] for v in ragged.values())])
    fx = sorted(fixed)
    series(ax, fx, [fixed[x] for x in fx], 'Fixed depth', True)
    rx, ry = zip(*(ragged[t] for t in sorted(ragged)))
    series(ax, rx, ry, 'Ragged KV', False)
    left = min(1.46, min(rx)-.25)
    ax.set_xlim(left, 4.17)
    ax.set_xticks([x/2 for x in range(2, 9) if x/2 >= left])
    lo, hi = ragged[.1][1], fixed[2]
    ax.annotate('', (2, hi-1), (2, lo+1), arrowprops=dict(arrowstyle='<->', color=ps.SLATE, lw=1))
    gap = ax.text(1.95, (hi+lo)/2, f'{hi-lo:.1f}\npp', ha='right', va='center',
                  color=ps.SLATE, fontsize=9.7, linespacing=.95)
    label_thresholds(ax, ragged, gap)
    save(fig, ax, folder, 'math')


def draw_bbh(folder, bbh):
    fig, ax = axes(r'Exit threshold $\tau$', [v[1] for rows in bbh.values() for v in rows.values()])
    for p, label in (('native', 'Native Ouro KV'), ('ragged', 'Ragged KV')):
        x = sorted(bbh[p])
        series(ax, x, [bbh[p][t][1] for t in x], label, p == 'native')
    lo, hi = bbh['ragged'][.2][1], bbh['native'][.2][1]
    ax.annotate('', (.2, hi-1), (.2, lo+1), arrowprops=dict(arrowstyle='<->', color=ps.SLATE, lw=1))
    ax.text(.18, (lo+hi)/2, f'{hi-lo:.1f}\npp', ha='right', va='center',
            color=ps.SLATE, fontsize=9.7, linespacing=.95)
    ax.set_xlim(.015, .94)
    ax.set_xticks([.05, .2, .3, .4, .5, .7, .9], ['.05', '.20', '.30', '.40', '.50', '.70', '.90'], fontsize=10)
    save(fig, ax, folder, 'bbh')


def render(folder):
    summary = read(WORK/'summary.json')
    require(len(summary['points']) == 15 and summary['count'] == 7900, 'Incomplete Figure 1 sweep')
    fixed, ragged, bbh = collect(summary['points'])
    require(sorted(fixed) == [2, 3, 4] and sorted(ragged) == [.05, .1, .15, .2, .4, .5, .7, .9], 'MATH')
    for p in bbh:
        require(sorted(bbh[p]) == [.05, .1, .15, .2, .25, .3, .4, .5, .7, .9], p)
    require(all(d == 4 for d, _ in bbh['native'].values()), 'Native KV execution')
    draw_math(folder, fixed, ragged)
    draw_bbh(folder, bbh)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=WORK/'figures')
    render(parser.parse_args().output)
