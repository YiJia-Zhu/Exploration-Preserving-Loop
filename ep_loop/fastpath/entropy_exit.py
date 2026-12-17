"""Token-level entropy readout for the synchronous Ouro decode path."""
import math

import torch
from torch import nn


def predictive_entropy(logits):
    """Entropy in nats before truncation or sampling, retaining the gate dimension."""
    logp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    return -(logp.exp() * logp).sum(dim=-1, keepdim=True)


class EntropyExit(nn.Module):
    """Provide deterministic hazards to the existing synchronous stopping rule.

    The release applies sigmoid, accumulates hazards as 1 - product(1 - p)
    and tests against 0.5. With exact hazards 0 or 1 this stops at the first
    qualifying depth. Prefill and the maximum-depth fallback stay unchanged.
    """

    def __init__(self, head, limit):
        super().__init__()
        if not math.isfinite(limit) or limit < 0:
            raise ValueError('Expected a finite nonnegative entropy threshold')
        self.head = head
        self.limit = float(limit)

    def forward(self, hidden):
        # Ouro supplies the post-norm state. Share the original LM head.
        h = predictive_entropy(self.head(hidden))
        return torch.where(h <= self.limit, torch.inf, -torch.inf)
