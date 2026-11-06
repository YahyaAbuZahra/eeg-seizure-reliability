"""Where in space, time and frequency does the model look? (step 12)

Method: Integrated Gradients (Sundararajan, Taly & Yan, ICML 2017).
    IG_i(x) = (x_i - x'_i) * mean_{a in (0,1]} dF(x' + a (x - x')) / dx_i
  * F = the model LOGIT (not the probability: the sigmoid saturates and hides gradients).
  * Baseline x' = 0, which after robust normalisation is each channel's median —
    the same "no information" value the drop-channel stress test uses.
  * Completeness axiom: sum_i IG_i = F(x) - F(x'). We REPORT the violation
    (Riemann-sum error) for every window as a built-in correctness check.

From the attribution map A [channels, samples] of one window we derive
  * channel importance  : sum_t |A[c, t]|, normalised to sum 1 over channels;
  * region importance   : channel importance summed per longitudinal chain;
  * spectral content    : share of the attribution map's energy per EEG band
                          (FFT of A per channel) — which rhythms the evidence sits in.
These summaries are what the clinician compares with the visible ictal pattern.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..robustness.perturbations import BANDS, REGIONS


def integrated_gradients(model: nn.Module, x: torch.Tensor, steps: int = 32,
                         baseline: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (attributions [B, C, T], completeness error [B]) for logits of `model`.

    Midpoint Riemann sum with `steps` points. The model must be in eval() mode.
    """
    if model.training:
        raise RuntimeError("call model.eval() first: dropout / batch-norm must be frozen")
    x = x.detach().float()
    base = torch.zeros_like(x) if baseline is None else baseline.detach().float().expand_as(x)
    diff = x - base
    total = torch.zeros_like(x)
    with torch.enable_grad():
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (base + a * diff).requires_grad_(True)
            out = model(xi)
            (g,) = torch.autograd.grad(out.sum(), xi)
            total += g
        attr = diff * total / steps
    with torch.no_grad():
        delta = model(x) - model(base)
    err = (attr.sum(dim=(1, 2)) - delta).abs()
    return attr.detach(), err.detach()


def integrated_gradients_with_delta(model: nn.Module, x: torch.Tensor, steps: int = 32,
                                    baseline: torch.Tensor | None = None
                                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Like `integrated_gradients`, also returning F(x) - F(baseline) for relative completeness."""
    attr, err = integrated_gradients(model, x, steps, baseline)
    base = torch.zeros_like(x) if baseline is None else baseline.detach().float().expand_as(x)
    with torch.no_grad():
        delta = (model(x.detach().float()) - model(base)).float()
    return attr, err, delta


def relative_completeness(err: np.ndarray, delta: np.ndarray, min_delta: float = 0.1) -> dict:
    """Prereg §9: 95th percentile of |sum IG - dF| / |dF| over windows with |dF| >= min_delta."""
    err, delta = np.asarray(err, float), np.asarray(delta, float)
    ok = np.abs(delta) >= min_delta
    rel = err[ok] / np.abs(delta[ok])
    return {"p95_relative": float(np.percentile(rel, 95)) if ok.any() else float("nan"),
            "median_relative": float(np.median(rel)) if ok.any() else float("nan"),
            "n_used": int(ok.sum()), "n_excluded_small_delta": int((~ok).sum())}


def lowpass_baseline(x: np.ndarray, sfreq: float, cutoff_hz: float = 4.0) -> np.ndarray:
    """Prereg §9 second IG baseline: the input low-pass filtered at 4 Hz (Butterworth 4, zero phase)."""
    from scipy import signal

    sos = signal.butter(4, cutoff_hz, btype="lowpass", fs=sfreq, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1).astype(np.float32)


def channel_importance(attr: np.ndarray) -> np.ndarray:
    """[B, C, T] -> [B, C], |A| summed over time, rows sum to 1."""
    imp = np.abs(attr).sum(axis=-1)
    s = imp.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return imp / s


def region_importance(ch_imp: np.ndarray, channels: list[str]) -> dict[str, np.ndarray]:
    return {r: ch_imp[:, [channels.index(c) for c in chain if c in channels]].sum(axis=1)
            for r, chain in REGIONS.items()}


def spectral_share(attr: np.ndarray, sfreq: float, bands: dict = BANDS) -> dict[str, np.ndarray]:
    """[B, C, T] -> {band: [B]} share of attribution energy per band (over all channels)."""
    spec = np.abs(np.fft.rfft(attr, axis=-1)) ** 2          # [B, C, F]
    f = np.fft.rfftfreq(attr.shape[-1], d=1.0 / sfreq)
    energy = spec.sum(axis=1)                                # [B, F]
    per_band = {b: energy[:, (f >= lo) & (f < hi)].sum(axis=1) for b, (lo, hi) in bands.items()}
    total = sum(per_band.values())
    total = np.where(total == 0, 1.0, total)
    return {b: v / total for b, v in per_band.items()}
