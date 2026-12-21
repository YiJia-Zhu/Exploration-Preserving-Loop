"""Budget comparisons use the original model's full set of measured settings."""
import pytest

from scripts.analysis.report_additions import (completed_benchmarks, depth_contrast, dominates, evaluate_budget,
                                                expected_seeds, frontier, macro_paired_ci, sample_seed)
from scripts.analysis.verify_matched_ra import audit_metrics, restore_ids
from scripts.analysis.verify_loopopd import verify_training


def test_budget_frontier_separates_depth_from_cost():
    points = {
        'of2': dict(accuracy=77.4,depth=2.,cost=6462),
        'o40': dict(accuracy=84.2,depth=2.49,cost=7578),
        'r10': dict(accuracy=79.6,depth=2.36,cost=7685),
        'r40': dict(accuracy=87.,depth=2.94,cost=8327)
    }
    assert frontier(points,'cost') == ['of2','o40','r40']
    assert frontier(points,'depth') == ['of2','r10','o40','r40']
    check = evaluate_budget(points,'r10','depth')
    assert check['best_within']=='of2' and not check['dominated']
    check = evaluate_budget(points,'r10','cost')
    assert check['dominators']==['o40'] and check['cheapest_match']=='o40'
    assert evaluate_budget(points,'r40','cost')['cheapest_match'] is None


def test_pareto_ties_and_unrounded_budget():
    a=dict(accuracy=86.,depth=2.93582)
    b=dict(a,depth=2.93583)
    assert dominates(a,b,'depth') and not dominates(b,a,'depth')
    assert not dominates(a,a,'depth')
    assert dominates(dict(a,accuracy=86.2),a,'depth')
    assert evaluate_budget({'o40':b,'r40':a},'r40','depth')['best_within'] is None


def test_macro_resamples_questions_and_preserves_benchmark_weights():
    deltas = {'small':[.5], 'large':[-.25]*10}
    assert macro_paired_ci(deltas)==[12.5,12.5,12.5]
    with pytest.raises(ValueError, match='empty benchmark'):
        macro_paired_ci(dict(deltas, missing=[]))


def test_depth_contrast_resamples_the_four_predictions_together_by_question():
    two = {'a':{'x':.5,'y':0},'b':{'z':.25}}
    four = {'a':{'y':-.25,'x':.25},'b':{'z':0}}
    stats = depth_contrast(two,four,['a','b'])
    assert stats['two_pp'][0]==25
    assert stats['four_pp'][0]==0
    assert stats['four_minus_two_pp']==[-25,-25,-25]
    with pytest.raises(ValueError,match='different questions'):
        depth_contrast(two,dict(four,b={'w':0}),['b'])


def test_loopopd_audit_checks_prompt_order_depth_and_frozen_teacher():
    pool = [dict(id=str(i),problem_sha256=str(i)) for i in range(603)]
    rows = [dict(q,update=i//4+1,sample=j,tokens=[4,7],student_exit_depths=[2,2],
                 loss_tokens=2,finish_reason='stop') for i,q in enumerate(pool[:384]) for j in range(4)]
    metrics = [dict(update=i+1,generated_responses=16,student_executed_loops=2,teacher_executed_loops=4,
                    teacher_weight_version='initial',teacher_distribution='full_vocab',response_tokens=32,
                    loss_tokens=32,learning_rate=1e-6,gradient_norm=.3,mean_response_loss=.02)
               for i in range(96)]
    assert verify_training(pool,metrics,rows)['unique_prompts']==384
    with pytest.raises(ValueError,match='student depth'):
        verify_training(pool,metrics,[dict(rows[0],student_exit_depths=[2,4]),*rows[1:]])
    with pytest.raises(ValueError,match='duplicate'):
        verify_training(pool,metrics,[rows[1],*rows[1:]])
    with pytest.raises(ValueError):
        verify_training(pool,[dict(metrics[0],teacher_weight_version='student'),*metrics[1:]],rows)


def test_mapping_uses_global_ids_for_shuffled_blocks():
    jobs = [dict(id=2,sample=s,fingerprint='b'*64) for s in (0,3)]
    assert expected_seeds(jobs,['x','y','z']) == {
        ('z',s):sample_seed(42,'b'*64,s) for s in (0,3)}


def test_incomplete_draws_excluded_only_from_their_own_benchmark():
    expected = {(b,s):dict(benchmark=b,problem_sha256='c'*64)
                for b,n in [('MATH-500',1), ('AIME2024',4)] for s in range(n)}
    rows = [dict(id=b,benchmark=b,sample=s,length=8,decode=14,cost=42,finish='stop',
                 correct=False,seed=sample_seed(42,'c'*64,s)) for b,s in expected]
    assert list(completed_benchmarks(expected,rows[:-1],partial=True))==['MATH-500']
    assert len(completed_benchmarks(expected,rows,partial=False)['AIME2024'])==4
    with pytest.raises(ValueError,match='missing'):
        completed_benchmarks(expected,rows[:-1],partial=False)
    with pytest.raises(ValueError,match='duplicate'):
        completed_benchmarks(expected,rows[:-1]+[rows[1]],partial=True)


def test_ra_runner_rejects_wrong_order_or_target_count():
    ids = ['first','second','third','fourth']
    row = dict(question_ids=['0','1','2','3'],loss_tokens=100,prior_reg_kl=.05)
    restored = restore_ids([row],ids,[100])
    assert restored[0]['question_ids']==ids and row['question_ids'][0]=='0'
    assert restored[0]['global_prior_kl']==.05 and row['prior_reg_kl']==.05
    with pytest.raises(AssertionError):
        restore_ids([row],ids,[99])
    with pytest.raises(AssertionError):
        restore_ids([dict(row,question_ids=['0','1','3','2'])],ids,[100])
    with pytest.raises(ValueError):
        restore_ids([],ids,[100])


def test_ra_checks_branches_and_learning_rates():
    ids = list(map(str,range(512)))
    rad = [dict(update=i+1,responses=16,learning_rate=1e-6) for i in range(128)]
    metrics = [
        dict(row,question_ids=ids[4*i:4*i+4],branch='ragged' if i%2 else 'dense',
             global_prior_kl=None if i%2 else .001,exit_depth_fractions=[.25]*4,
             gradient_norm=1.,mean_token_loss=.7,mean_token_ce=.69,loss_tokens=2000,seconds=3.)
        for i,row in enumerate(rad)]
    assert audit_metrics(metrics,rad,ids)['branches']==dict(ragged=64,dense=64)
    for change in (dict(learning_rate=.1),dict(branch='ragged'),dict(mean_token_ce=float('nan'))):
        with pytest.raises(AssertionError):
            audit_metrics([dict(metrics[0],**change),*metrics[1:]],rad,ids)
