"""Controlled perturbations of EEG recordings (pure numpy / scipy).

Each perturbation answers one question about WHAT the model relies on:

  gaussian_noise   generic robustness to broadband sensor noise
  emg_noise        muscle-like noise (20-45 Hz, the part of EMG that survives our
                   0.5-45 Hz filter; EMG spans ~20-300 Hz, Muthukumaraswamy 2013),
                   added on fronto-temporal channels where scalp muscles sit
                   -> does muscle activity alone trigger "seizure"?
  drop_channels    zero channels / whole regions -> how much spatial redundancy?
  shuffle_channels random permutation -> does the model use WHERE activity is?
  band_stop        remove one frequency band -> which band carries the decision?

All functions take x [channels, samples] (float32, normalised) and return a NEW array.
Noise levels are given as SNR in dB relative to each channel's own power:
    noise_power = signal_power / 10**(snr_db / 10)
"""

from __future__ import annotations

import numpy as np
from scipy import signal

# 18-channel double banana, grouped by longitudinal chain
REGIONS = {
    "left_temporal": ["FP1-F7", "F7-T7", "T7-P7", "P7-O1"],
    "left_parasagittal": ["FP1-F3", "F3-C3", "C3-P3", "P3-O1"],
    "right_parasagittal": ["FP2-F4", "F4-C4", "C4-P4", "P4-O2"],
    "right_temporal": ["FP2-F8", "F8-T8", "T8-P8", "P8-O2"],
    "midline": ["FZ-CZ", "CZ-PZ"],
}
# where facial / jaw / temporal muscles project (frontopolar + anterior temporal pairs)
MUSCLE_CHANNELS = ["FP1-F7", "F7-T7", "FP2-F8", "F8-T8", "FP1-F3", "FP2-F4"]

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}


def _scaled_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    sig_p = x.astype(np.float64).var(axis=1, keepdims=True)
    noi_p = noise.var(axis=1, keepdims=True)
    noi_p[noi_p == 0] = 1.0
    return noise * np.sqrt(sig_p / noi_p / 10 ** (snr_db / 10))


def gaussian_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(x.shape)
    return (x + _scaled_noise(x, noise, snr_db)).astype(np.float32)


def emg_noise(x: np.ndarray, sfreq: float, snr_db: float, channel_idx: list[int],
              rng: np.random.Generator, band=(20.0, 45.0), burst_s: tuple[float, float] | None = (1.0, 4.0),
              duty: float = 0.3) -> np.ndarray:
    """Band-limited noise on selected channels; optionally in bursts (like clenching / chewing)."""
    y = x.astype(np.float32, copy=True)
    if not channel_idx:
        return y
    sos = signal.butter(4, band, btype="bandpass", fs=sfreq, output="sos")
    noise = signal.sosfiltfilt(sos, rng.standard_normal((len(channel_idx), x.shape[1])), axis=-1)
    if burst_s is not None:
        env = np.zeros(x.shape[1])
        t, n = 0, x.shape[1]
        while t < n:
            dur = int(rng.uniform(*burst_s) * sfreq)
            if rng.random() < duty:
                env[t:t + dur] = 1.0
            t += dur
        noise = noise * env
    sub = x[channel_idx]
    # scale so that, WHILE the noise is on, its power relative to the channel matches snr_db
    on = noise.any(axis=0)
    if on.any():
        sig_p = sub[:, on].astype(np.float64).var(axis=1, keepdims=True)
        noi_p = noise[:, on].var(axis=1, keepdims=True)
        noi_p[noi_p == 0] = 1.0
        noise = noise * np.sqrt(sig_p / noi_p / 10 ** (snr_db / 10))
    y[channel_idx] += noise.astype(np.float32)
    return y


def drop_channels(x: np.ndarray, channel_idx: list[int]) -> np.ndarray:
    y = x.copy()
    y[channel_idx] = 0.0          # 0 = the channel median after robust normalisation
    return y


def shuffle_channels(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return x[rng.permutation(x.shape[0])].copy()


def band_stop(x: np.ndarray, sfreq: float, lo: float, hi: float) -> np.ndarray:
    """Remove [lo, hi] Hz with a zero-phase Butterworth (high-pass if lo is ~0)."""
    if lo <= 0.5:
        sos = signal.butter(4, hi, btype="highpass", fs=sfreq, output="sos")
    else:
        sos = signal.butter(4, [lo, hi], btype="bandstop", fs=sfreq, output="sos")
    return signal.sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def channel_indices(channels: list[str], names: list[str]) -> list[int]:
    return [channels.index(n) for n in names if n in channels]


def apply(condition: dict, x: np.ndarray, sfreq: float, channels: list[str],
          rng: np.random.Generator) -> np.ndarray:
    """Dispatch a condition dict, e.g. {"kind": "emg", "snr_db": 0}."""
    k = condition["kind"]
    if k == "clean":
        return x
    if k == "gaussian":
        return gaussian_noise(x, condition["snr_db"], rng)
    if k == "emg":
        idx = channel_indices(channels, condition.get("channels", MUSCLE_CHANNELS))
        return emg_noise(x, sfreq, condition["snr_db"], idx, rng,
                         burst_s=None if condition.get("continuous") else (1.0, 4.0))
    if k == "drop_region":
        return drop_channels(x, channel_indices(channels, REGIONS[condition["region"]]))
    if k == "drop_random":
        return drop_channels(x, list(rng.choice(x.shape[0], condition["n"], replace=False)))
    if k == "shuffle":
        return shuffle_channels(x, rng)
    if k == "band_stop":
        lo, hi = BANDS[condition["band"]]
        return band_stop(x, sfreq, lo, hi)
    raise ValueError(f"unknown perturbation '{k}'")


def condition_name(c: dict) -> str:
    extra = [f"{k}={v}" for k, v in c.items() if k != "kind"]
    return c["kind"] + (f"[{','.join(extra)}]" if extra else "")
