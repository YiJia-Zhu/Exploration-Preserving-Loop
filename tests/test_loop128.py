"""Check the pairing and table conventions for the Step 128 LoopOPD baseline."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from paper_tables import BENCHMARKS, loopopd_comparison, main_results_table
from report_loop128 import question_differences


def draws():
    return [dict(id=q, sample=i, seed=100 * q + i, correct=(i == 0))
            for q in (1, 2) for i in range(4)]


def test_pair_by_seed_and_aggregate_draws_before_resampling():
    original = draws()
    student = [dict(r, correct=(r['id'] == 1)) for r in reversed(original)]
    assert question_differences(student, original) == {1: .75, 2: -.25}


@pytest.mark.parametrize('change', ['seed', 'duplicate', 'missing'])
def test_reject_unpaired_draws(change):
    rows = draws()
    if change == 'seed':
        rows[0]['seed'] += 1
    elif change == 'duplicate':
        rows[0] = rows[1]
    else:
        rows.pop()
    with pytest.raises(ValueError):
        question_differences(rows, draws())


def test_table_uses_generation_only_and_leaves_dynamic_cells_empty():
    modes = ('dense4', 'static2', 'lf2', 'lf4', 'rdense4', 'rstatic2', 'b10', 'b40', 'r10', 'r40')
    data = {mode: {b: dict(p_at_1=.6, length=3000., depth=2., cost=7000.)
                   for b in BENCHMARKS} for mode in modes}
    data['lf4'] = {b: dict(p_at_1=.7, length=2891.4, depth=4., cost=12345.)
                   for b in BENCHMARKS}
    data['lf2'][BENCHMARKS[0]]['p_at_1'] = .78
    loop_rows = [line.split(' & ')[2:] for line in main_results_table(data).splitlines()
                 if ' & LoopOPD & ' in line]
    assert len(loop_rows) == 10
    for row in loop_rows:
        assert row[:3] == [r'\textbf{70.0}', '2,891', '11.57']
        assert row[4:6] == ['3,000', '6.00']
        assert all(cell.strip(' \\') == '--' for cell in row[6:]) and len(row[6:]) == 8
    assert loop_rows[-1][3] == r'\textbf{62.0}'


def test_dynamic_loop_results_require_all_tasks_for_each_threshold_mean():
    ref = dict(p_at_1=.5, length=2000., depth=2.)
    modes = ('dense4', 'static2', 'lf2', 'lf4', 'rdense4', 'rstatic2', 'b10', 'b40', 'r10', 'r40')
    data = {mode: dict.fromkeys(BENCHMARKS, ref) for mode in modes}
    data['l10'] = {BENCHMARKS[1]: dict(p_at_1=.6, length=3000., depth=1.75)}
    data['l40'] = dict.fromkeys(BENCHMARKS, dict(p_at_1=.4, length=4000., depth=2.5))
    rows = [line.rstrip(' \\').split(' & ')[-8:] for line in main_results_table(data).splitlines()
            if ' & LoopOPD & ' in line]
    assert rows[0][:4] == rows[-1][:4] == ['--'] * 4
    assert rows[1][:4] == [r'\textbf{60.0}', '1.75', '3,000', '5.25']
    assert rows[1][4:] == rows[-1][4:] == ['40.0', '2.50', '4,000', '10.00']


def test_threshold_comparison_uses_unrounded_task_means_and_rad_minus_loop():
    groups = {key: {b: dict(p_at_1=score) for b in BENCHMARKS}
              for key, score in [('b10', .43), ('l10', .20), ('r10', .30)]}
    groups['l10'][BENCHMARKS[0]]['p_at_1'] = .29
    groups['l40'] = {BENCHMARKS[0]: dict(p_at_1=.80)}
    table = loopopd_comparison(groups, {'l10': [9, 3, 14]})
    assert r'0.10 & 43.00 & 21.00 & 30.00 & $+9.00\;[3.00,14.00]$' in table
    assert '0.40 & -- & -- & -- & --' in table
    with pytest.raises(ValueError, match='inconsistent Pass@1 difference'):
        loopopd_comparison(groups, {'l10': [-9, -14, -3]})
