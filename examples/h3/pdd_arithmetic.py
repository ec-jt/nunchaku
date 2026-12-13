"""Separate low-rank PDD branches for BF16 implementation ablations."""

import torch
import torch.nn.functional as F
from torch import nn


class SeparatePDDLinear(nn.Module):
    """Keep native branch rounding, including independent Q/K/V low-rank GEMMs."""

    def __init__(self, base, parts):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError("Separate PDD arithmetic is only supported for dense BF16 linears")
        if sum(up.shape[0] for _, up in parts) != base.out_features:
            raise ValueError("Adapter output sizes do not match the base projection")
        if any(down.shape[1] != base.in_features or up.shape[1] != down.shape[0] for down, up in parts):
            raise ValueError("Adapter factor dimensions do not match")
        self.base = base
        self.down = nn.ParameterList(nn.Parameter(down, requires_grad=False) for down, _ in parts)
        self.up = nn.ParameterList(nn.Parameter(up, requires_grad=False) for _, up in parts)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        base = self.base(x)
        updates = [F.linear(F.linear(x, down.to(x.dtype)), up.to(x.dtype)) for down, up in zip(self.down, self.up)]
        update = updates[0] if len(updates) == 1 else torch.cat(updates, dim=-1)
        return base + update.to(base.dtype)
