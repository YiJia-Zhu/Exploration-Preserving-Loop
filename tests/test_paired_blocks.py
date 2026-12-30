import json
import math

import pytest
import torch
from torch import nn

from ep_loop.fastpath.entropy_exit import EntropyExit, predictive_entropy
from scripts.evaluate_paired_blocks import recovered, request, validate


def test_entropy_is_full_vocabulary_nats_with_inclusive_exit():
    v = torch.tensor([[0.,0.,0.,0.], [1000.,0.,0.,0.], [1.,2.,3.,4.]])
    h = predictive_entropy(v)
    assert h.shape == (3,1) and h.dtype == torch.float32
    assert h[0,0].item() == pytest.approx(math.log(4))
    assert h[1,0].item() == 0
    assert h[2,0].item() == pytest.approx(torch.distributions.Categorical(logits=v[2]).entropy().item())
    gate = EntropyExit(nn.Identity(), h[2,0].item())
    assert gate(v).sigmoid().flatten().tolist() == [0.,1.,1.]
    assert torch.allclose(h, predictive_entropy(v+120))
    for invalid in (-1.,math.inf,math.nan):
        with pytest.raises(ValueError):
            EntropyExit(nn.Identity(),invalid)


def test_first_confident_loop_or_four():
    gate = EntropyExit(nn.Identity(), .5)
    scores = gate(torch.tensor([[0.,0.], [12.,0.]])).sigmoid().flatten()
    for path, expected in [([1,0,1],1),([0,1,1],2),([0,0,1],3),([0,0,0],4)]:
        depth = 4
        remain = 1.
        for i, bit in enumerate(path,1):
            remain *= 1.-scores[bit].item()
            if 1.-remain >= .5:
                depth = i
                break
        assert depth == expected


def test_block_identity_and_resumption(tmp_path):
    q = dict(id=1, sample=0, fingerprint='3a'*32, input_ids=[1,2,3])
    hashes = {k:'ab'*32 for k in ('tokenizer.json','config.json','model.safetensors')}
    b = dict(mode='r', threshold=.6, cap=8192, context=9000, slots=8, jobs=[q], hashes=hashes)
    validate(b)
    for changed in [dict(jobs=[q,q]),dict(context=8192),dict(jobs=[dict(q,answer='x')])]:
        with pytest.raises(AssertionError):
            validate(dict(b,**changed))
    j = request(q,b)
    assert j['min_loops'] == 1
    bounded = dict(b, min_loops=2, refresh_layer0_kv=False)
    validate(bounded)
    assert request(q, bounded) == dict(j, min_loops=2)
    for change in (dict(mode='h'), dict(mode='f2', threshold=None),
                   dict(min_loops=True), dict(min_loops=0), dict(min_loops=2.0), dict(min_loops=5)):
        with pytest.raises(AssertionError):
            validate(dict(b, min_loops=2) | change)
    validate(dict(b, cap=1024, context=4096, slots=16, rlt_fp32=True,
                  jobs=[dict(q, sample=i) for i in range(4)]))
    refreshed = dict(b, refresh_layer0_kv=True)
    validate(refreshed)
    assert request(q,refreshed) == j
    for change in (dict(mode='h'), dict(mode='f2',threshold=None), dict(refresh_layer0_kv='false')):
        with pytest.raises(AssertionError):
            validate(dict(refreshed, **change))
    fixed = dict(b, mode='f3', threshold=None, slots=12, context=19347, cap=16384)
    validate(fixed)
    assert request(q, fixed) == dict(j, min_loops=3, exit_threshold=1., max_new_tokens=16384)
    for change in (dict(mode='f5'), dict(threshold=.1), dict(slots=0)):
        with pytest.raises(AssertionError):
            validate(dict(fixed, **change))
    h = request(q,dict(b,mode='h',threshold=2.3))
    assert h == dict(j,exit_threshold=.5) and j['exit_threshold'] == .6
    line = json.dumps(dict(id=1,sample=0,seed=j['seed'])).encode()+b'\n'
    p = tmp_path/'data'
    p.write_bytes(line+b'{"id":')
    assert recovered(p,{(1,0):j}) == {(1,0)}
    assert p.read_bytes() == line
    assert next(tmp_path.glob('partial_*')).read_bytes() == b'{"id":'
    with pytest.raises(AssertionError):
        recovered(p,{(1,0):dict(j,seed=0)})
