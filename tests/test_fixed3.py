"""Sampling, compute accounting, and table coverage for original Fixed-3."""
import sys
from pathlib import Path

import pytest

from scripts.analysis.collect_fixed3 import summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from paper_tables import BENCHMARKS, main_results_table


def test_four_draws_count_each_question_once_for_pass_at_four():
    rows = [dict(id=q, sample=s, correct=(q == 0 and s < 2), length=11, decode=30, cost=75, finish='stop')
            for q in range(2) for s in range(4)]
    ref = dict(questions=2, responses=8)
    stats = summarize(rows, ref)
    assert (stats['p_at_1'], stats['p_at_4']) == (.25, .5)
    assert (stats['generation_cost'], stats['cost']) == (33, 75)
    for invalid in (rows[:-1], [*rows[:-1], rows[0]], [*rows[:-1], dict(rows[-1], decode=40)]):
        with pytest.raises(ValueError):
            summarize(invalid, ref)


def test_main_tables_exclude_fixed_three_even_when_all_tasks_are_available():
    modes = ('dense4', 'static2', 'lf2', 'lf4', 'rdense4', 'rstatic2', 'b10', 'b40', 'r10', 'r40')
    item = dict(p_at_1=.854, length=2770.058, depth=3., cost=8655.846)
    data = {mode: {b: dict(item, depth=2.) for b in BENCHMARKS} for mode in modes}
    for include_loop in (True, False):
        table = main_results_table(data, include_loop=include_loop)
        assert 'Fixed-3' not in table
        assert 'Fixed-4' in table and 'Fixed-2' in table
        assert r'\tau=0.10' in table and r'\tau=0.40' in table
        assert r'\tau=0.05' not in table
        enriched = dict(data, static3=dict.fromkeys(BENCHMARKS, item),
                        o05={BENCHMARKS[0]: item}, r05={BENCHMARKS[0]: item})
        assert main_results_table(enriched, include_loop=include_loop) == table
    # MATH-only results still do not contribute a nine-task mean.
    data['b10'] = {BENCHMARKS[0]: dict(item, p_at_1=.8)}
    cells = [line.split(' & ')[8:12] for line in main_results_table(data).splitlines()
             if ' & Original & ' in line]
    assert cells == [['80.0', '3.00', '2,770', '8.31']] + [['--'] * 4] * 9
