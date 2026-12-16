"""Figure 1 protocol tests with no model or GPU dependency."""
import pytest
from scripts.analysis.score_frontier import check_answer, summarize, GROUPS, sample_seed


class Tokenizer:
    eos_token_id = 2

    def decode(self, ids, **kwargs):
        return 'So the answer is A.\nQ: Unrelated\nA: So the answer is B.'


def answer(group):
    q = dict(id='q', fingerprint='a'*64, input_ids=[1, 2])
    cfg = dict(group=group, samples=4, cap=1024, loops=4)
    row = dict(id=q['id'], fingerprint=q['fingerprint'], prompt_tokens=2, sample=0,
               seed=sample_seed(42, q['fingerprint'], 0), token_ids=[6, 7, 2],
               exit_depths=[4, 1, 2], finish='stop', cost=11)
    if group.startswith('bn'):
        row.update(execution_depths=[4, 4, 4], cost=16)
    return row, q, dict(target='A'), Tokenizer(), cfg


def test_matrix():
    assert set(GROUPS) == {'mf3', 'm05', 'm50', 'm70', 'm90'} | {
        f'b{engine}{t}' for engine in ('n', 'r') for t in ('05', '40', '50', '70', '90')}
    assert sum(500 if g.startswith('m') else 540 for g in GROUPS) == 7900


@pytest.mark.parametrize(('mode', 'execution', 'cost'), [('bn05', 8, 16), ('br50', 3, 11)])
def test_bbh_full_execution_and_first_question(mode, execution, cost):
    args = answer(mode)
    v = check_answer(*args)
    assert v['correct'] and v['parsed'] == 'A'
    assert (v['readout'], v['decode'], v['cost']) == (3, execution, cost)
    args[0]['cost'] -= 1
    with pytest.raises(AssertionError):
        check_answer(*args)


@pytest.mark.parametrize('invalid', [
    dict(seed=17), dict(sample=4), dict(finish='repetition'), dict(finish='length'),
    dict(execution_depths=[4, 3, 4], cost=15), dict(exit_depths=[1, 1, 2])])
def test_reject_mixed_protocols(invalid):
    args = answer('bn40')
    args[0].update(invalid)
    with pytest.raises(AssertionError):
        check_answer(*args)


def test_fixed_three_requires_three_prefill_and_decode_loops(monkeypatch):
    args = answer('mf3')
    args[-1].update(loops=3, cap=8192, samples=1)
    args[0].update(exit_depths=[3, 3, 3], cost=12)
    args[2].update(answer='x', messages=[])
    monkeypatch.setattr('scripts.analysis.score_frontier.math_verifier',
                        lambda: lambda *a: dict(correct=True, parsed_answer='x'))
    assert check_answer(*args)['decode'] == 6
    args[0].update(exit_depths=[3, 2, 3], cost=11)
    with pytest.raises(AssertionError):
        check_answer(*args)


def test_no_point_from_missing_or_duplicate_examples():
    rows = [dict(id=i, sample=j, correct=(j == 0), decode=4 if j == 0 else 2,
                 readout=2, length=2 if j == 0 else 3, cost=12, finish='stop', parsed='A')
            for i in range(135) for j in range(4)]
    v = summarize('br05', rows)
    assert (v['p_at_1'], v['p_at_4'], v['depth']) == (.25, 1., 10/7)
    for bad in (rows[1:], rows[1:]+rows[1:2]):
        with pytest.raises(AssertionError):
            summarize('br05', bad)
