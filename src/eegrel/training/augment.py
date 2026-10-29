"""Training-time data augmentation (pure numpy, applied per batch on the CPU).

Why (ADR 0007, evidence from the stress tests of the baseline, ADR 0006):
  * Dropping the LEFT parasagittal chain cost ΔAUROC −0.21 while the right chain
    cost −0.07, for a dataset whose seizures are not left-lateralised -> the
    baseline leans on a few specific channels (a shortcut).
    -> CHANNEL / REGION DROPOUT: zero random channels or a whole chain, so no
       single channel can be indispensable.
  * 97 % of false alarms came from 4 subjects; chb15's vanished when beta
    (13-30 Hz) was removed -> the model reacts to fragile fast activity.
    -> BAND-LIMITED NOISE (13-45 Hz) at random SNR on random channels, so fast
       activity alone is not evidence for a seizure.

Rules that keep the augmentation honest:
  1. Applied to ictal AND inter-ictal windows with the same probabilities, so the
     augmentation itself carries no label information.
  2. Applied to TRAINING batches only; validation (model selection, threshold)
     and test always see clean data.
  3. Stress tests that resemble an augmentation (drop_*, emg) are no longer
     out-of-distribution for the augmented model; shuffle, band_stop and gaussian
     remain unseen perturbations and are reported separately.

All functions take x of shape [batch, channels, samples] (float32, normalised).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    p_channel_drop: float = 0.0               # P(a window loses 1..max_channels_dropped random channels)
    max_channels_dropped: int = 6
    p_region_drop: float = 0.0                # P(a window loses one whole longitudinal chain)
    p_band_noise: float = 0.0                 # P(a window gets band-limited noise)
    band_noise_hz: tuple[float, float] = (13.0, 45.0)
    snr_db_range: tuple[float, float] = (0.0, 20.0)
    noise_channel_fraction: tuple[float, float] = (0.2, 1.0)   # share of channels that get the noise

    @classmethod
    def from_dict(cls, d: dict | None) -> AugmentConfig:
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"unknown augment option(s): {sorted(unknown)}")
        for k in ("band_noise_hz", "snr_db_range", "noise_channel_fraction"):
            if k in d:
                d[k] = tuple(float(v) for v in d[k])
        return cls(**d)

    @property
    def enabled(self) -> bool:
        return max(self.p_channel_drop, self.p_region_drop, self.p_band_noise) > 0

    def as_dict(self) -> dict:
        return asdict(self)


def band_noise(shape: tuple[int, ...], sfreq: float, band: tuple[float, float],
               rng: np.random.Generator) -> np.ndarray:
    """Gaussian noise restricted to `band` Hz (ideal FFT mask), unit variance per row."""
    n = shape[-1]
    spec = np.fft.rfft(rng.standard_normal(shape), axis=-1)
    f = np.fft.rfftfreq(n, d=1.0 / sfreq)
    spec[..., (f < band[0]) | (f > band[1])] = 0.0
    y = np.fft.irfft(spec, n=n, axis=-1)
    sd = y.std(axis=-1, keepdims=True)
    sd[sd == 0] = 1.0
    return y / sd


def augment_batch(x: np.ndarray, sfreq: float, cfg: AugmentConfig, rng: np.random.Generator,
                  regions: list[list[int]] | None = None) -> np.ndarray:
    """Return an augmented COPY of x [B, C, T]. Noise first, then dropout (dropped = 0)."""
    y = np.array(x, dtype=np.float32, copy=True)
    if not cfg.enabled:
        return y
    b, c, _ = y.shape

    # ---- band-limited noise, SNR relative to each channel's own power in this window
    idx = np.flatnonzero(rng.random(b) < cfg.p_band_noise)
    if len(idx):
        noise = band_noise((len(idx), c, y.shape[2]), sfreq, cfg.band_noise_hz, rng)
        sig_var = y[idx].astype(np.float64).var(axis=2, keepdims=True)
        snr_db = rng.uniform(*cfg.snr_db_range, size=(len(idx), 1, 1))
        frac = rng.uniform(*cfg.noise_channel_fraction, size=(len(idx), 1, 1))
        on = rng.random((len(idx), c, 1)) < frac
        y[idx] += (noise * np.sqrt(sig_var / 10 ** (snr_db / 10)) * on).astype(np.float32)

    # ---- random channel dropout
    k_max = max(1, min(cfg.max_channels_dropped, c - 1))
    for i in np.flatnonzero(rng.random(b) < cfg.p_channel_drop):
        k = int(rng.integers(1, k_max + 1))
        y[i, rng.choice(c, size=k, replace=False)] = 0.0

    # ---- whole-region dropout
    if regions:
        for i in np.flatnonzero(rng.random(b) < cfg.p_region_drop):
            y[i, regions[int(rng.integers(len(regions)))]] = 0.0
    return y
