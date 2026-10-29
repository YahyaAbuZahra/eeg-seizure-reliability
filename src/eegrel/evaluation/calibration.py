"""Post-hoc calibration and patient-adaptive thresholds (pure numpy / scipy).

The trained models are NOT changed. Everything operates on the saved window
probabilities of validation and test subjects (ADR 0008).

Three questions
  1. Are the probabilities honest?  -> reliability diagram, expected calibration error (ECE),
     Brier score, on window level.
  2. Temperature scaling (Guo et al., ICML 2017): p' = sigmoid(logit(p) / T), one T per
     fold fitted on VALIDATION windows by minimising the negative log-likelihood. Monotonic:
     it cannot change AUROC / AUPRC; it changes what the numbers mean and where the
     event threshold lands.
  3. Recording-adaptive scores (no labels used): express each window's logit relative to the
     model's own output distribution on that recording,
         z = (logit - median) / (IQR / 1.349)
     so that a subject whose outputs are globally shifted (chb12) is judged against its own
     baseline. Two variants:
       offline - median / IQR over the whole recording (retrospective review)
       causal  - median / IQR over the preceding `causal_window_s` only (usable online)
     The event threshold on z is chosen on validation subjects, exactly like the raw one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

EPS = 1e-6
IQR_TO_STD = 1.349
MIN_SCALE = 0.25          # logit units: a flat output history must not turn tiny wiggles into alarms
MIN_SAMPLES = 30          # windows of history needed before a causal baseline exists


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


# ----------------------------------------------------------------------------- measuring
def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width bins on [0, 1]: mean predicted probability vs observed ictal fraction."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append(
            {
                "bin_lo": edges[b],
                "bin_hi": edges[b + 1],
                "n": int(m.sum()),
                "mean_predicted": float(p[m].mean()) if m.any() else np.nan,
                "observed_fraction": float(y[m].mean()) if m.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    t = reliability_table(y, p, n_bins)
    t = t[t["n"] > 0]
    return float((t["n"] * (t["mean_predicted"] - t["observed_fraction"]).abs()).sum() / t["n"].sum())


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


# ----------------------------------------------------------------------------- temperature scaling
def fit_temperature(y: np.ndarray, p: np.ndarray, bounds: tuple[float, float] = (0.05, 50.0)) -> float:
    """T minimising the binary NLL of sigmoid(logit(p) / T) on (validation) windows."""
    z = logit(p)
    y = np.asarray(y, dtype=float)

    def nll(log_t: float) -> float:
        s = z / np.exp(log_t)
        # log(1 + exp(-s)) for y=1, log(1 + exp(s)) for y=0, numerically stable
        return float(np.mean(np.logaddexp(0, -s) * y + np.logaddexp(0, s) * (1 - y)))

    r = minimize_scalar(nll, bounds=np.log(bounds), method="bounded")
    return float(np.exp(r.x))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    return sigmoid(logit(p) / t).astype(np.float32)


# ----------------------------------------------------------------------------- recording-adaptive
def robust_z(z: np.ndarray) -> np.ndarray:
    med = np.median(z)
    q75, q25 = np.percentile(z, [75, 25])
    scale = max((q75 - q25) / IQR_TO_STD, MIN_SCALE)
    return (z - med) / scale


def recording_z_offline(p: np.ndarray) -> np.ndarray:
    return robust_z(logit(p)).astype(np.float32)


def recording_z_causal(
    p: np.ndarray, starts_s: np.ndarray, window_s: float = 1800.0, min_history_s: float = 300.0
) -> np.ndarray:
    """z of each window relative to the PRECEDING `window_s` seconds of the same recording only.

    Windows with less than `min_history_s` of history use the history available so far
    (the first MIN_SAMPLES windows have no baseline and get z = 0, i.e. no alarm).
    """
    z = logit(p)
    starts_s = np.asarray(starts_s, dtype=float)
    step = float(np.median(np.diff(starts_s))) if len(starts_s) > 1 else 1.0
    n = max(1, int(round(window_s / step)))
    min_n = max(1, int(round(min_history_s / step)))
    s = pd.Series(z)
    past = s.shift(1)  # strictly the past
    med = past.rolling(n, min_periods=min_n).median()
    iqr = past.rolling(n, min_periods=min_n).quantile(0.75) - past.rolling(n, min_periods=min_n).quantile(
        0.25
    )
    # before min_history_s: expanding statistics once MIN_SAMPLES windows of history exist
    k = min(MIN_SAMPLES, min_n)
    med_e = past.expanding(min_periods=k).median()
    iqr_e = past.expanding(min_periods=k).quantile(0.75) - past.expanding(min_periods=k).quantile(0.25)
    med = med.fillna(med_e)
    iqr = iqr.fillna(iqr_e)
    scale = (iqr / IQR_TO_STD).clip(lower=MIN_SCALE)
    out = ((s - med) / scale).fillna(0.0).to_numpy()
    return out.astype(np.float32)


Z_GRID = np.round(np.arange(1.0, 30.01, 0.5), 2)


# ----------------------------------------------------------------------------- per-fold driver
METHODS = ("raw", "temperature", "z_offline", "z_causal")


def load_split(fold_dir, split: str, seizures: pd.DataFrame, win_s: float, durations: dict | None = None):
    """predictions_<split>.npz -> list[RecordingPrediction] (seizures from the processed catalogue).

    `durations` (file -> seconds) gives the exact recording length used for false alarms per hour;
    without it the end of the last window is used (shorter by < one step).
    """
    from pathlib import Path

    from .metrics import RecordingPrediction

    z = np.load(Path(fold_dir) / f"predictions_{split}.npz")
    cut = np.cumsum(z["lengths"])[:-1]
    out = []
    for f, s, st, p, y in zip(
        z["files"],
        z["subjects"],
        np.split(z["starts_s"], cut),
        np.split(z["probs"], cut),
        np.split(z["labels"], cut),
        strict=True,
    ):
        sz = seizures[seizures["file"] == str(f)]
        out.append(
            RecordingPrediction(
                str(s),
                str(f),
                st.astype(float),
                p.astype(np.float32),
                y,
                list(zip(sz["start_s"].astype(float), sz["end_s"].astype(float), strict=True)),
                float(durations[str(f)])
                if durations and str(f) in durations
                else (float(st[-1] + win_s) if len(st) else 0.0),
            )
        )
    return out


def with_scores(recs, fn):
    from dataclasses import replace

    return [replace(r, probs=fn(r)) for r in recs]


def calibrate_fold(val, test, ecfg, raw_threshold: float, causal_window_s: float = 1800.0) -> dict:
    """Evaluate the four methods on one fold. Thresholds are always chosen on `val` only."""
    from .metrics import THRESHOLD_GRID, evaluate, select_threshold

    yv = np.concatenate([r.labels for r in val])
    pv = np.concatenate([r.probs for r in val])
    t = fit_temperature(yv, pv)
    variants = {
        "raw": (val, test, None),
        "temperature": (
            with_scores(val, lambda r: apply_temperature(r.probs, t)),
            with_scores(test, lambda r: apply_temperature(r.probs, t)),
            THRESHOLD_GRID,
        ),
        "z_offline": (
            with_scores(val, lambda r: recording_z_offline(r.probs)),
            with_scores(test, lambda r: recording_z_offline(r.probs)),
            Z_GRID,
        ),
        "z_causal": (
            with_scores(val, lambda r: recording_z_causal(r.probs, r.starts_s, causal_window_s)),
            with_scores(test, lambda r: recording_z_causal(r.probs, r.starts_s, causal_window_s)),
            Z_GRID,
        ),
    }
    out = {"T": t}
    for name, (v, te, grid) in variants.items():
        thr = raw_threshold if name == "raw" else select_threshold(v, ecfg, grid)[0]
        out[name] = {"threshold": float(thr), "test": evaluate(te, thr, ecfg)}
        if name in ("raw", "temperature"):
            y = np.concatenate([r.labels for r in te])
            p = np.concatenate([r.probs for r in te])
            out[name]["ece"] = expected_calibration_error(y, p)
            out[name]["brier"] = brier(y, p)
            out[name]["reliability"] = reliability_table(y, p)
    return out
