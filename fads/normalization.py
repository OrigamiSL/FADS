"""Window-wise reversible normalization used by the DVMD network."""

import torch
from torch import nn


class RevIN(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.mean = 0
        self.stdev = 1
        self.eps = eps

    def forward(self, x, mode):
        if mode == "stats":
            dimensions = tuple(range(1, x.ndim - 1))
            self.mean = torch.mean(x, dim=dimensions, keepdim=True).detach()
            variance = torch.var(x, dim=dimensions, keepdim=True, unbiased=False)
            self.stdev = torch.sqrt(variance + self.eps).detach()
        elif mode == "norm":
            x = (x - self.mean) / self.stdev
        elif mode == "denorm":
            x = x * self.stdev + self.mean
        else:
            raise ValueError("mode must be 'stats', 'norm', or 'denorm'")
        return x
