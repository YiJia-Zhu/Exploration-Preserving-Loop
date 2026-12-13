from pathlib import Path

import torch

from ep_loop.huginn import tiny_huginn
from scripts.analysis.huginn_pairs import LatestM4, PairedBackend


@torch.no_grad()
def test_latest_m4_after_shallow_tokens():
    torch.set_num_threads(2)
    backend = tiny_huginn(Path(__file__).resolve().parents[1]/'models/huginn-0125')
    backend.model.eval()
    native = backend.module.HuginnDynamicCache(lookup_strategy='latest-m4')
    compact = LatestM4(20)
    for i, depth in enumerate([1, 2, 4, 1, 1, 3, 4]):
        ids = torch.tensor([[1,2,4]]) if i == 0 else torch.tensor([[10+i]])
        outputs = []
        for cache in (native, compact):
            torch.manual_seed(i+1)
            outputs.append(backend.trace(ids,depth,cache,True,'native',1e-12))
        for x,y in zip(outputs[0].states,outputs[1].states,strict=True):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
    assert compact.get_seq_length() == 9
    paired = PairedBackend(backend.model, 'none')
    result = paired.trace(torch.tensor([[1,2]]),4, use_cache=True,endpoint='native', exit_threshold=1e8)
    assert isinstance(result.cache,LatestM4) and result.exits[0,-1] == 1
