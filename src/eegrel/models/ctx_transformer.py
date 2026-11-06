"""Context Transformer — a long-context CNN + Transformer seizure detector.

Design follows the two ideas shared by the strongest systems of the 2025 seizure-detection
challenge (SzCORE, Dan et al., ICML 2026): a convolutional front end for waveform morphology and a
Transformer over a long (≈60 s) context to model how a seizure evolves (SeizureTransformer, Wu
et al. 2025; LookAroundNet, Sverrisson & Guðmundsson 2026). It is NOT a re-implementation of either:
it is adapted to this project's window-classification protocol so that every model is trained,
evaluated and stress-tested identically.

    input   [B, C, T]   T = context (e.g. 60 s); the labelled target is the central `target_s`
    stem    Conv(k7, /2) -> 5 residual conv blocks (/2 each)  -> tokens every 64 samples (0.25 s at 256 Hz)
    1x1     project to d_model, add fixed sinusoidal positions
    encoder L pre-norm Transformer layers (global self-attention over the whole context)
    head    [mean of the central target tokens ; mean of all tokens] -> MLP -> logit

Variants used by the preregistered ablations (v1.1/1.2):
    transformer=False      `ctx_cnn` — same conv encoder and head, no positional encoding / Transformer
    target_align="end"     causal models — the target is the LAST `target_s` of the input, so the
                           head pools the final tokens (past-only context)
"""

from __future__ import annotations

import torch
from torch import nn


class _ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2, k: int = 7, p_drop: float = 0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False), nn.BatchNorm1d(c_out),
            nn.GELU(), nn.Dropout(p_drop),
            nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False), nn.BatchNorm1d(c_out),
        )
        self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


def _sinusoids(n: int, d: int, device, dtype) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(n, d, device=device, dtype=torch.float32)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe.to(dtype)


class CtxTransformer(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, sfreq: float, target_s: float = 4.0,
                 widths=(64, 96, 128, 160, 192, 256), d_model: int = 256, heads: int = 4, layers: int = 4,
                 ff: int = 512, dropout: float = 0.1, head_dropout: float = 0.3,
                 transformer: bool = True, target_align: str = "centre"):
        super().__init__()
        if target_align not in ("centre", "end"):
            raise ValueError(f"unknown target_align '{target_align}'")
        self.target_frac = min(1.0, target_s * sfreq / n_samples)
        self.target_align = target_align
        self.use_transformer = transformer
        self.stem = nn.Sequential(nn.Conv1d(n_channels, widths[0], 7, stride=2, padding=3, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.GELU())
        self.blocks = nn.Sequential(*[_ResBlock(a, b) for a, b in zip(widths[:-1], widths[1:], strict=True)])
        self.proj = nn.Conv1d(widths[-1], d_model, 1)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = (
            nn.TransformerEncoder(layer, layers, enable_nested_tensor=False) if transformer else None
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, 64), nn.GELU(), nn.Dropout(head_dropout),
                                  nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # x: [B, C, T]
        h = self.proj(self.blocks(self.stem(x))).transpose(1, 2)    # [B, N, d]
        n = h.shape[1]
        if self.use_transformer:
            h = self.encoder(h + _sinusoids(n, h.shape[2], h.device, h.dtype))
        h = self.norm(h)
        k = max(1, round(n * self.target_frac))
        a = (n - k) // 2 if self.target_align == "centre" else n - k
        centre, whole = h[:, a:a + k].mean(dim=1), h.mean(dim=1)
        return self.head(torch.cat([centre, whole], dim=-1)).squeeze(-1)   # logits [B]
