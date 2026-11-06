"""Official SzCORE event scoring (`timescoring` package, default parameters) — prereg §5.

Reported next to our own scoring; never used for any decision. If `timescoring` is not installed the
step is skipped and recorded (the caller writes "skipped").

Hypothesis given to SzCORE: the supra-threshold windows of the SMOOTHED probability (same smoothing
and threshold as our scoring), as contiguous intervals [start, start + win). SzCORE then applies its
own defaults (tolerance −30/+60 s, any overlap, events merged if < 90 s apart, split at 300 s).
Causal models (prereg A1): only the evaluable time is scored; the recording is cropped to
[evaluable_from, end) before scoring (seizures ending before it are dropped, partial ones clipped).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..evaluation.metrics import EventConfig, RecordingPrediction, smooth

FS = 10  # Hz of the annotation masks (SzCORE resamples to 10 Hz internally)


def available() -> bool:
    try:
        import timescoring  # noqa: F401
    except ImportError:
        return False
    return True


def window_intervals(starts_s: np.ndarray, active: np.ndarray, win_s: float) -> list[tuple[float, float]]:
    """Union of [s, s + win) over active windows (overlapping / touching windows are joined)."""
    t = np.asarray(starts_s, float)[np.asarray(active, bool)]
    if len(t) == 0:
        return []
    brk = np.flatnonzero(t[1:] > t[:-1] + win_s) + 1
    on, off = t[np.r_[0, brk]], t[np.r_[brk - 1, len(t) - 1]] + win_s
    return list(zip(on.tolist(), off.tolist(), strict=True))


def score_recording(
    rec: RecordingPrediction, threshold: float, cfg: EventConfig, crop_from_s: float = 0.0
) -> dict:
    from timescoring import scoring
    from timescoring.annotations import Annotation

    t0 = float(crop_from_s)
    dur = max(0.0, rec.duration_s - t0)
    n = max(1, int(math.ceil(dur * FS)))
    sm = smooth(rec.probs, cfg.smoothing_windows)
    hyp = [
        (max(0.0, a - t0), min(dur, b - t0))
        for a, b in window_intervals(rec.starts_s, sm >= threshold, cfg.win_s)
    ]
    ref = [(max(0.0, a - t0), min(dur, b - t0)) for a, b in rec.seizures if b > t0]
    hyp = [(a, b) for a, b in hyp if b > a]
    ref = [(a, b) for a, b in ref if b > a]
    s = scoring.EventScoring(Annotation(ref, FS, n), Annotation(hyp, FS, n))
    return {
        "subject": rec.subject,
        "file": rec.file,
        "tp": int(s.tp),
        "fp": int(s.fp),
        "ref_true": int(s.refTrue),
        "hours": dur / 3600,
    }


def _summary(g: pd.DataFrame) -> dict:
    tp, fp, ref, hours = (
        int(g["tp"].sum()),
        int(g["fp"].sum()),
        int(g["ref_true"].sum()),
        float(g["hours"].sum()),
    )
    sens = tp / ref if ref else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    if ref and (tp + fp) == 0:
        f1 = 0.0  # prereg A4: >= 1 seizure, 0 detections
    elif np.isnan(sens) or np.isnan(prec) or (sens + prec) == 0:
        f1 = 0.0 if (ref or tp + fp) else float("nan")
    else:
        f1 = 2 * sens * prec / (sens + prec)
    return {
        "tp": tp,
        "fp": fp,
        "ref_true": ref,
        "hours": hours,
        "sensitivity": sens,
        "precision": prec,
        "f1": f1,
        "fp_per_hour": fp / hours if hours else float("nan"),
    }


def szcore_run(
    recs_by_fold: list[list[RecordingPrediction]],
    thresholds: dict[int, float],
    folds: list[int],
    cfg: EventConfig,
    crop_from_s: float = 0.0,
) -> dict | None:
    """Per-subject and pooled SzCORE scores over all folds, or None if timescoring is missing."""
    if not available():
        return None
    rows = []
    for recs, k in zip(recs_by_fold, folds, strict=True):
        for r in recs:
            rows.append({"fold": k, **score_recording(r, thresholds[k], cfg, crop_from_s)})
    t = pd.DataFrame(rows)
    per_subject = pd.DataFrame([{"subject": s, **_summary(g)} for s, g in t.groupby("subject")])
    return {"per_recording": t, "per_subject": per_subject, "pooled": _summary(t)}
