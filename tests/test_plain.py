"""Plain completion boundaries must affect neither chat runs nor the training objective."""
from types import SimpleNamespace

from ep_loop.fastpath.rlt_server import install_repetition_stop, question_boundary_width


class Tokens:
    chars = {1:'Q', 2:'\n', 3:':', 4:'\nQ', 5:'\nQ:', 6:'A'}

    def id_to_token(self, i):
        return self.chars[i]

    def decode(self, ids, **kwargs):
        return ''.join(self.chars[i] for i in ids)


def test_question_suffix_and_request_isolation():
    tok = Tokens()
    assert [question_boundary_width(x,tok) for x in ([2,1,3],[4,3],[5],[2,6,3],[1,3])] == [3,2,1,0,0]
    def push(r, token, depth):
        r.generated_token_ids.append(token)
        return False
    scheduler = SimpleNamespace(_record_token=push)
    install_repetition_stop(scheduler, {'plain':0,'chat':0}, {'plain':tok})
    for ident in ('plain','chat'):
        r = SimpleNamespace(request_id=ident,generated_token_ids=[])
        result = [scheduler._record_token(r,t,4) for t in [6,2,1,3]]
        assert result == [False, False, False, ident=='plain']
        if ident=='plain':
            assert r.finish_reason.value == 'boundary'


def test_loss_omits_question_marker():
    from ep_loop.fastpath.verl_training import select_training_prefixes
    from ep_loop.inference import GeneratedResponse
    x = GeneratedResponse([6,2,1,3],[4,2,2,1],False,21,boundary_tokens=3)
    y = GeneratedResponse([2,1,3],[4,2,1],False,19,boundary_tokens=3)
    batch = [({'id':'test'},0,x),({'id':'test'},1,y)]
    kept, lengths, repetitions = select_training_prefixes(batch,True)
    assert kept==batch[:1] and lengths==[1] and not repetitions


def test_frozen_benchmark_block():
    import pytest
    from scripts.evaluate_plain import block_shape
    row = dict(id='a', prompt='text', prompt_sha256='abc')
    assert block_shape('long4', [row], 'sha', 'sha') == (16384, 4, 1)
    assert block_shape('long1', [row], 'sha', 'sha') == (16384, 1, 1)
    assert block_shape('code', [row], 'sha', 'sha') == (8192, 1, 1)
    assert block_shape('math', [row], None, 'sha') == (8192, 1, 500)
    for inputs, expected in (([], 'sha'), ([row], None), ([row], 'wrong'), ([dict(row, answer='x')], 'sha')):
        with pytest.raises(ValueError):
            block_shape('long1', inputs, expected, 'sha')
