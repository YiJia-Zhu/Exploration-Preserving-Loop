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


def test_native_readout_uses_threshold_and_all_four_execution_loops(tmp_path, monkeypatch):
    from scripts import evaluate_paired_blocks as blocks
    from types import SimpleNamespace
    from hashlib import sha256

    q = dict(id=0, sample=0, fingerprint='ac'*32, input_ids=[1, 2])
    names = ('config.json', 'tokenizer.json', 'model.safetensors')
    for name in names:
        (tmp_path/name).write_bytes(b'test')
    hashes = {name: sha256(b'test').hexdigest() for name in names}
    block = dict(mode='native', threshold=.2, cap=8192, context=9216, slots=8, jobs=[q], hashes=hashes)
    for invalid in (dict(rlt_fp32=True), dict(threshold=1.1), dict(refresh_layer0_kv=True)):
        with pytest.raises(AssertionError):
            validate(block | invalid)

    class Native:
        def __init__(self, **options):
            assert options['policy'] == 'native' and options['native_threshold'] == .2
            self.runtime = dict(native_readout=True, native_threshold=.2, executed_loops=4,
                                weight_dtype='bfloat16', vllm_version='0.26.0')

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_responses(self, requests):
            assert requests[0]['exit_threshold'] == .2
            yield 0, dict(token_ids=[11, 12, 13], exit_depths=[4, 1, 2], execution_depths=[4, 4, 4],
                          executed_token_loops=16, finish_reason='stop'), 1.

    monkeypatch.setattr(blocks, 'VllmActor', Native)
    monkeypatch.setattr(blocks, 'select_gpus', lambda x: [0])
    monkeypatch.setattr(blocks, 'require_idle_gpus', lambda x: [dict(uuid='test', memory_total_MiB=24576)])
    src = tmp_path/'inputs.json'
    src.write_text(json.dumps(block))
    args = SimpleNamespace(model=tmp_path, inputs=src, sha256=sha256(src.read_bytes()).hexdigest(),
                           output=tmp_path/'out', gpu='0')
    blocks.run(args)
    blocks.run(args)
    row = json.loads((args.output/'answers.jsonl').read_text())
    assert row['cost'] == 16 and row['exit_depths'] == [4, 1, 2]
    assert row['execution_depths'] == [4, 4, 4]
