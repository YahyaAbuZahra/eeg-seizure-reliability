"""1D-CNN baseline — the architecture of the project's first iteration, re-implemented.

Three temporal convolution blocks with growing kernels (7, 13, 25 samples =
27, 51, 98 ms at 256 Hz), each followed by BatchNorm, ReLU, max-pooling and
dropout; global average pooling; small dense head. Channels are treated as
input features of the first convolution (no explicit spatial filter).

Receptive field of one unit after block 3 (computed, not summed kernels):
    conv7 -> 7, pool2 -> 8, conv13 -> 32, pool2 -> 34, conv25 -> 130, pool2 -> 134 samples
    = 134 / 256 Hz ≈ 0.52 s.  Global average pooling then aggregates the whole 4 s window.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int, k: int, p_drop: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2),
        nn.Dropout(p_drop),
    )


class CNN1D(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, sfreq: float,
                 filters=(32, 64, 128), kernels=(7, 13, 25), dropouts=(0.3, 0.4, 0.4),
                 hidden: int = 64, head_dropout: float = 0.5):
        super().__init__()
        layers, c = [], n_channels
        for f, k, d in zip(filters, kernels, dropouts, strict=True):
            layers.append(_block(c, f, k, d))
            c = f
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(c, hidden), nn.ReLU(inplace=True), nn.Dropout(head_dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x: [B, C, T]
        h = self.features(x).mean(dim=-1)                         # global average pooling
        return self.head(h).squeeze(-1)                           # logits [B]
