"""Safeguards for plain completions, paired aggregation and local scoring."""
import pytest

from scripts.analysis.prepare_plain_bench import prompt_for
from scripts.analysis.score_plain_bench import grade, summarize
from scripts.prepare_nonthinking import EXAMPLES


def test_plain_inputs_distinguish_problem_and_required_options():
    q = dict(id='x', problem='Compute 7+5.', benchmark='AIME2025', answer='12',
             messages=[dict(role='user', content='Compute 7+5. Please put it in a box.')])
    assert prompt_for(q) == EXAMPLES + "Q: Compute 7+5.\nA: Let's think step by step."
    q.update(benchmark='GPQA-Diamond', messages=[dict(role='user', content='Pick.\nA. First\nB. Second')])
    assert q['messages'][0]['content'] in prompt_for(q)
    q.update(benchmark='HumanEval', test='secret', messages=[dict(role='user', content='def f(): ...')])
    assert prompt_for(q) == 'Q: def f(): ...\nA:'


def test_score_contract_and_current_answer_boundary():
    integer = dict(benchmark='AMC23', answer='21', messages=[])
    assert grade(integer, r'\boxed{21}'+'\nQ: '+r'\boxed{42}', None, None)['correct']
    assert not grade(integer, 'Answer: 21', None, None)['correct']
    gpqa = dict(benchmark='GPQA-Diamond', answer='D')
    assert grade(gpqa, r'\boxed{\mathrm{d}}', None, None)['correct']
    assert not grade(gpqa, 'D', None, None)['correct']
    with pytest.raises(RuntimeError):
        grade(dict(benchmark='HumanEval'), 'invalid', None, None)
    q = dict(benchmark='OlympiadBench', answer='n', messages=[])
    assert grade(q, 'test\nQ: another', lambda t, a, m: (t, a, m), None) == ('test','n',[])


def test_paired_accuracy_and_token_weighted_depth():
    rows = [dict(id=k, correct=k==1 and i<2, length=k+1, decode=k*k,
                 cost=k*k+100, parsed=0, finish='stop') for k in (1,2) for i in range(4)]
    s = summarize(rows, 4)
    assert s['p1'] == .25 and s['p4'] == .5 and s['depth'] == pytest.approx(5/3)
    assert s['cost'] == 102.5 and s['missing'] == 0 and s['answers'] == 8
    assert summarize(rows[:1], 1)['p4'] is None
    with pytest.raises(AssertionError):
        summarize(rows[:-1], 4)


def test_bootstrap_units_are_whole_questions():
    from scripts.analysis.report_plain_bench import matrix
    data = [dict(id=k, sample=i, correct=k==1 and i<2, length=k+1, decode=k*k,
                 cost=k*k+100) for k in (1,2) for i in range(4)]
    assert matrix(data,4).tolist() == [[50,100,4,4,101],[0,0,16,8,104]]
    data[-1]['sample'] = 0
    with pytest.raises(AssertionError):
        matrix(data,4)


def test_review_uses_frozen_reference_without_changing_grades():
    from ep_loop.reproducibility import sample_seed
    from scripts.analysis.report_plain_bench import audit_scores, identity_function
    assert identity_function('$f(n)=n$') == identity_function('f(m) = m') == 'f'
    assert not any(identity_function(x) for x in ('f(n)=n-1', 'f(m)=n', 'f(n)=an', None))
    q = dict(id='real', benchmark='OlympiadBench', answer='$f(n)=n$')
    p = dict(id='q0000', prompt_sha256='a'*64)
    r = dict(id=q['id'], sample=0, prompt_sha256=p['prompt_sha256'], parsed='f(m) = m',
             correct=False, seed=sample_seed(42, p['prompt_sha256'], 0))
    summary = dict(suite=q['benchmark'], warnings=[dict(id=q['id'], sample=0, warnings=['compare'])])
    case, = audit_scores([r], summary, {p['id']:q}, [p], 1)
    assert case['identity_missed'] and case['warnings'] == ['compare']
    assert not r['correct'] and r['target'] == q['answer']
    with pytest.raises(AssertionError):
        audit_scores([dict(r,id='different')], summary, {p['id']:q}, [p], 1)


def test_suite_pairing_rejects_different_seed():
    from scripts.analysis.report_plain_bench import compare_group
    data = [dict(id=k, task='AIME2024', target=str(k), sample=i, seed=k*4+i,
                 prompt_sha256=str(k), prompt_tokens=4, correct=k==1 and i<2,
                 length=3, decode=4, cost=20, parsed='4', finish='stop')
            for k in range(30) for i in range(4)]
    student = [dict(row,correct=(True if row['id']==0 else row['correct'])) for row in data]
    groups = {'base/f4':(data,['node1']), 's128/f4':(student,['node2'])}
    s = compare_group(groups,'AIME2024')['s128/f4']
    assert s['paired']['wins']==4 and s['paired']['net']==4 and s['p4']==pytest.approx(2/30)
    assert s['vs_base']['p1'][0]==pytest.approx(100/30)
    student[0]['seed']+=1
    with pytest.raises(AssertionError):
        compare_group(groups,'AIME2024')


def test_identity_sensitivity_keeps_official_verdict(monkeypatch):
    from scripts.analysis import report_plain_bench as report
    original = [dict(id='a', parsed='f(x)=x', target='$f(n)=n$', correct=False),
                dict(id='b', parsed='f(x)=1', target='$f(n)=n$', correct=False)]
    monkeypatch.setattr(report, 'compare_group', lambda data,name: data)
    alt = report.identity_sensitivity({'base/r40': (original,['H100'])})
    assert alt['changes'] == {'base/r40': ['a']}
    assert [x['correct'] for x in alt['groups']['base/r40'][0]] == [True, False]
    assert not any(x['correct'] for x in original)
