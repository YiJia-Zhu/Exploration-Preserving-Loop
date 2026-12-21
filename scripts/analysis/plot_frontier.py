"""Figure 1 with the original baselines and the complete verified threshold sweep."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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


def style(ax, xlabel, values):
    ps.style_axes(ax, grid_axis='y')
    low = max(0, 10 * math.floor((min(values)-7)/10))
    high = min(103, 10 * math.ceil((max(values)+7)/10))
    ax.set(xlabel=xlabel, ylabel='Pass@1 (%)', ylim=(low, high))
    ax.set_yticks(range(low, high + 1, 10))


def series(ax, xs, ys, label, first):
    ax.plot(xs, ys, '--s' if first else '-o', color=ps.BLUE if first else GOLD_LINE,
            linewidth=1.55, markersize=7.2 if first else 4.6,
            markerfacecolor='white' if first else GOLD_LINE,
            markeredgewidth=1.15 if first else .7, label=label, zorder=3 if first else 4)


def legend(ax):
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), frameon=False, ncol=2, fontsize=10.5,
              handlelength=1.6, columnspacing=1., handletextpad=.4, borderaxespad=.15, borderpad=.1)


def save(fig, folder, suffix):
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ('png', 'pdf'):
        fig.savefig(folder/f'fig_motivation{suffix}.{ext}', dpi=260, metadata={'Creator': 'Figure 1'})
    plt.close(fig)


def label_thresholds(ax, ragged):
    # Stagger the four low-depth points and keep labels off the comparison arrow.
    offsets = {.05: (-3, 11), .10: (-3, -12), .15: (1, 13), .20: (14, -1),
               .40: (0, 11), .50: (0, -12), .70: (0, -12), .90: (0, -12)}
    for tau, xy in sorted(ragged.items()):
        ax.annotate(f'{tau:.2f}', xy, xytext=offsets[tau], textcoords='offset points',
                    fontsize=9.5, va='center', ha='center', color=GOLD_TEXT, zorder=5)


def draw_math(ax, fixed, ragged):
    style(ax, 'Mean decode loops', [*fixed.values(), *(v[1] for v in ragged.values())])
    fx = sorted(fixed)
    series(ax, fx, [fixed[x] for x in fx], 'Fixed depth', True)
    rx, ry = zip(*(ragged[t] for t in sorted(ragged)))
    series(ax, rx, ry, 'Ragged KV', False)
    left = min(1.46, min(rx)-.25)
    ax.set_xlim(left, 4.17)
    ax.set_xticks([x/2 for x in range(2, 9) if x/2 >= left])
    lo, hi = ragged[.1][1], fixed[2]
    ax.annotate('', (2, hi-2), (2, lo+1), arrowprops=dict(arrowstyle='<->', color=ps.SLATE, lw=1, mutation_scale=9))
    ax.text(1.95, (hi+lo)/2, f'{hi-lo:.1f}\npp', ha='right', va='center',
            color=ps.SLATE, fontsize=9.7, linespacing=.95)
    label_thresholds(ax, ragged)
    legend(ax)


def draw_bbh(ax, bbh):
    style(ax, r'Exit threshold $\tau$', [v[1] for rows in bbh.values() for v in rows.values()])
    for p, label in (('native', 'Native Ouro KV'), ('ragged', 'Ragged KV')):
        x = sorted(bbh[p])
        series(ax, x, [bbh[p][t][1] for t in x], label, p == 'native')
    lo, hi = bbh['ragged'][.2][1], bbh['native'][.2][1]
    ax.annotate('', (.2, hi-1), (.2, lo+1), arrowprops=dict(arrowstyle='<->', color=ps.SLATE, lw=1))
    ax.text(.18, (lo+hi)/2, f'{hi-lo:.1f}\npp', ha='right', va='center',
            color=ps.SLATE, fontsize=9.7, linespacing=.95)
    ax.text(.62, 75.4, 'Native: executes all 4 loops', ha='center', va='center',
            color=ps.BLUE, fontsize=9.3, style='italic')
    ax.set_xlim(.015, .94)
    ax.set_xticks([.05, .2, .3, .4, .5, .7, .9], ['.05', '.20', '.30', '.40', '.50', '.70', '.90'], fontsize=10)
    legend(ax)


def render(folder):
    summary = read(WORK/'summary.json')
    require(len(summary['points']) == 15 and summary['count'] == 7900, 'Incomplete Figure 1 sweep')
    fixed, ragged, bbh = collect(summary['points'])
    require(sorted(fixed) == [2, 3, 4] and sorted(ragged) == [.05, .1, .15, .2, .4, .5, .7, .9], 'MATH')
    for p in bbh:
        require(sorted(bbh[p]) == [.05, .1, .15, .2, .25, .3, .4, .5, .7, .9], p)
    require(all(d == 4 for d, _ in bbh['native'].values()), 'Native KV execution')
    ps.apply_style(base_size=12, label_size=12.5)
    for suffix, draw, args in (('_math', draw_math, (fixed, ragged)), ('_bbh', draw_bbh, (bbh,))):
        fig, ax = plt.subplots(figsize=(3.2, 2.72))
        fig.subplots_adjust(left=.19, right=.965, top=.845, bottom=.19)
        draw(ax, *args)
        save(fig, folder, suffix)
    # The Markdown overview and the two paper panels share exactly the same points.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.25))
    fig.subplots_adjust(left=.087, right=.975, top=.79, bottom=.16, wspace=.29)
    draw_math(left, fixed, ragged)
    draw_bbh(right, bbh)
    left.set_title('(a) MATH-500 · Ouro Thinking', pad=27, fontsize=12.5)
    right.set_title('(b) BBH · Ouro', pad=27, fontsize=12.5)
    save(fig, folder, '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=WORK/'figures')
    render(parser.parse_args().output)
