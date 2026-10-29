"""EEGNet (Lawhern et al., 2018, J. Neural Eng. 15:056013) — compact, widely used reference model.

Structure (EEGNet-F1,D with F2 = F1*D):
  1. temporal conv (1 x K1) learns frequency filters          -> F1 maps
  2. depthwise spatial conv (C x 1), D filters per map         -> F1*D maps  (max-norm 1)
     BN, ELU, avg-pool (1 x 4), dropout
  3. separable conv: depthwise (1 x 16) + pointwise            -> F2 maps
     BN, ELU, avg-pool (1 x 8), dropout
  4. flatten + linear (max-norm 0.25)

K1 = sfreq / 2 (the paper uses 64 for 128 Hz data, i.e. half a second), so 128 at 256 Hz.
The explicit spatial filters make EEGNet a useful contrast to CNN1D in the
interpretability experiments.
"""

from __future__ import annotations

import torch
from torch import nn


class _MaxNormConv2d(nn.Conv2d):
    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class _MaxNormLinear(nn.Linear):
    def __init__(self, *args, max_norm: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class EEGNet(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, sfreq: float,
                 F1: int = 8, D: int = 2, F2: int | None = None, kernel_length: int | None = None,
                 dropout: float = 0.25):
        super().__init__()
        F2 = F2 or F1 * D
        k1 = kernel_length or int(sfreq // 2)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            _MaxNormConv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_flat = self._features(torch.zeros(1, n_channels, n_samples)).shape[1]
        self.classifier = _MaxNormLinear(n_flat, 1, max_norm=0.25)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block2(self.block1(x.unsqueeze(1)))             # [B, F2, 1, T']
        return h.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # x: [B, C, T]
        return self.classifier(self._features(x)).squeeze(-1)
