"""Paired MATH-500 differences in accuracy, token-weighted depth and total cost."""
from functools import lru_cache
import json

import numpy as np

from paper_data import PAPER, ROOT, math_rows, paired_ci, questions, read, require

# Include the stronger untreated baseline as well as the close-depth pairs.
COMPARISONS = {
    'step128_tau_0.10': ('base_static2', 'base_tau_0.10', 'base_tau_0.20', 'base_tau_0.40',
                         'step128_static2', 'loop96_static2', 'step192_tau_0.10'),
    'step128_tau_0.40': ('base_dense4', 'base_tau_0.40', 'step128_dense4', 'step192_tau_0.40'),
    'step96_tau_0.10': ('base_tau_0.20',),
    'eight_tau_0.10': ('base_tau_0.20',),
    '4k_tau_0.10': ('base_tau_0.20',),
    'low48_tau_0.10': ('base_tau_0.20',),
    'original48_tau_0.10': ('base_tau_0.15',),
    'step96_static2': ('base_static2', 'loop96_static2'),
}


def metrics(totals, count):
    """Recompute depth from the sums within each resample, including duplicates."""
    correct, loops, positions, cost = np.moveaxis(totals, -1, 0)
    return np.stack((100 * correct / count, loops / positions, cost / count), axis=-1)


def compare(left, right):
    n = len(left)
    require(left.shape == right.shape == (n, 4), 'paired question counts')
    a, b = (metrics(rows.sum(axis=0), n) for rows in (left, right))
    rng = np.random.default_rng(42)
    combined = np.hstack((left, right))
    draws = []
    for _ in range(20):
        sums = combined[rng.integers(n, size=(500, n))].sum(axis=1)
        draws.append(metrics(sums[:, :4], n) - metrics(sums[:, 4:], n))
    bounds = np.quantile(np.concatenate(draws), [.025, .975], axis=0)
    delta = np.column_stack((a - b, bounds.T))
    # The paired accuracy interval must agree with the main MATH audit.
    changes = left[:, 0] - right[:, 0]
    np.testing.assert_allclose(delta[0], paired_ci(changes), atol=1e-9)
    return dict(left=a.tolist(), right=b.tolist(), delta=delta.tolist(),
                percent_change=(100 * (a - b) / b).tolist(),
                gains=int(sum(changes > 0)), losses=int(sum(changes < 0)))


def main():
    audited = read(PAPER / 'audit.json')['math']

    @lru_cache(None)
    def columns(label):
        entry = audited[label]
        rows = math_rows(ROOT / entry['path'], label.split('_', 1)[1])
        require(list(rows) == list(questions()), label, 'question order')
        values = np.array([[r['correct'], sum(r['actual_execution_depths'][1:]),
                            r['response_tokens'] - 1, r['executed_token_loops']]
                           for r in rows.values()])
        np.testing.assert_allclose(metrics(values.sum(axis=0), len(values)),
                                   [100 * entry['correct'] / entry['count'], entry['depth'], entry['cost']])
        return values

    # Arrays follow the order P@1 (%), loops per decode token, token-loops per answer.
    report = {left+'-'+right: compare(columns(left), columns(right))
              for left, baselines in COMPARISONS.items() for right in baselines}
    (PAPER / 'depth_pairs.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
