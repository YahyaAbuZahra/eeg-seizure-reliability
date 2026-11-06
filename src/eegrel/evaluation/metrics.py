"""Clinical evaluation metrics (pure numpy).

Two levels, both reported:

* **Window level** — AUROC, AUPRC (threshold-free; AUPRC is informative under the
  ~0.3 % ictal prevalence), sensitivity / specificity / precision at the threshold.
* **Event level** — what a clinician experiences, following the any-overlap
  scoring used by SzCORE (Dan et al.):
    1. smooth window probabilities (moving average),
    2. threshold -> contiguous detections; merge detections closer than `merge_gap_s`;
       split detections longer than `max_event_s` (otherwise an alarm that never
       switches off would count as ONE correct detection with zero false alarms),
    3. a true seizure is DETECTED if any detection overlaps
       [onset - tol_pre, offset + tol_post],
    4. a detection overlapping no (tolerance-extended) seizure is a FALSE ALARM,
    5. report sensitivity, false alarms per hour, precision, F1, detection latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata


# ----------------------------------------------------------------------------- window level
def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under ROC via the Mann-Whitney statistic (ties handled by average ranks)."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision (step-wise area under the precision-recall curve)."""
    y = np.asarray(y).astype(bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(p), kind="mergesort")
    y_sorted, p_sorted = y[order], np.asarray(p)[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    # evaluate only at the last index of each distinct score (ties form one step)
    last = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def window_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "auroc": auroc(y, p), "auprc": auprc(y, p),
        "sensitivity": sens,
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": prec,
        "f1": _f1(prec, sens),
        "prevalence": float(y.mean()), "n_windows": int(len(y)),
    }


def _f1(prec: float, sens: float) -> float:
    if np.isnan(prec) or np.isnan(sens) or prec + sens == 0:
        return 0.0
    return 2 * prec * sens / (prec + sens)


# ----------------------------------------------------------------------------- event level
@dataclass
class EventConfig:
    win_s: float = 4.0
    smoothing_windows: int = 3
    merge_gap_s: float = 10.0
    min_event_s: float = 0.0
    max_event_s: float = 300.0     # longer detections are split: a constant alarm cannot score well
    tol_pre_s: float = 30.0
    tol_post_s: float = 60.0


def smooth(p: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average that keeps the length and is unbiased at the edges."""
    if k <= 1 or len(p) == 0:
        return np.asarray(p, dtype=float)
    kernel = np.ones(k)
    return np.convolve(p, kernel, mode="same") / np.convolve(np.ones(len(p)), kernel, mode="same")


def detections(starts_s: np.ndarray, p: np.ndarray, threshold: float, cfg: EventConfig,
               smoothed: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Contiguous supra-threshold windows -> (onset, offset) events in seconds (vectorised).

    Identical to `detections_reference` (the original loop, kept as the test oracle): an active
    window joins the current event if its start is at most `merge_gap_s` after the event's end.
    `smoothed` may be passed to avoid re-smoothing when sweeping many thresholds.
    """
    sm = smooth(p, cfg.smoothing_windows) if smoothed is None else smoothed
    ta = np.asarray(starts_s, dtype=float)[sm >= threshold]
    if len(ta) == 0:
        return []
    brk = np.flatnonzero(ta[1:] - (ta[:-1] + cfg.win_s) > cfg.merge_gap_s) + 1
    on = ta[np.r_[0, brk]]
    off = ta[np.r_[brk - 1, len(ta) - 1]] + cfg.win_s
    out = []
    for a, b in zip(on.tolist(), off.tolist(), strict=True):
        if b - a < cfg.min_event_s:
            continue
        while b - a > cfg.max_event_s:            # split over-long detections
            out.append((a, a + cfg.max_event_s))
            a += cfg.max_event_s
        out.append((a, b))
    return out


def detections_reference(starts_s: np.ndarray, p: np.ndarray, threshold: float, cfg: EventConfig
                         ) -> list[tuple[float, float]]:
    """Original loop implementation (audit-baseline); kept only to test `detections`."""
    active = smooth(p, cfg.smoothing_windows) >= threshold
    events: list[list[float]] = []
    for t, a in zip(starts_s, active, strict=True):
        if not a:
            continue
        on, off = float(t), float(t) + cfg.win_s
        if events and on - events[-1][1] <= cfg.merge_gap_s:
            events[-1][1] = max(events[-1][1], off)
        else:
            events.append([on, off])
    out = []
    for a, b in events:
        if b - a < cfg.min_event_s:
            continue
        while b - a > cfg.max_event_s:            # split over-long detections
            out.append((a, a + cfg.max_event_s))
            a += cfg.max_event_s
        out.append((a, b))
    return out


def match_events(true: list[tuple[float, float]], pred: list[tuple[float, float]], cfg: EventConfig,
                 ignored: list[tuple[float, float]] | None = None) -> dict:
    """`ignored` seizures (outside the evaluable time, prereg A1) are neither counted nor allowed
    to turn an overlapping detection into a false alarm."""
    ext = [(s - cfg.tol_pre_s, e + cfg.tol_post_s) for s, e in true]
    ext_all = ext + [(s - cfg.tol_pre_s, e + cfg.tol_post_s) for s, e in (ignored or [])]

    def hits(a, b):
        return a[0] < b[1] and b[0] < a[1]

    detected, latencies = 0, []
    for (s, _), xs in zip(true, ext, strict=True):
        overlapping = [p for p in pred if hits(p, xs)]
        if overlapping:
            detected += 1
            latencies.append(min(p[0] for p in overlapping) - s)
    false_alarms = sum(1 for p in pred if not any(hits(p, xs) for xs in ext_all))
    # detections touching only ignored seizures are neither true nor false: left out of precision
    only_ignored = sum(1 for p in pred if not any(hits(p, xs) for xs in ext)
                       and any(hits(p, xs) for xs in ext_all))
    return {"n_seizures": len(true), "detected": detected, "false_alarms": false_alarms,
            "n_detections": len(pred) - only_ignored, "latencies_s": latencies}


@dataclass
class RecordingPrediction:
    subject: str
    file: str
    starts_s: np.ndarray
    probs: np.ndarray
    labels: np.ndarray
    seizures: list[tuple[float, float]]
    duration_s: float
    ignored_seizures: list[tuple[float, float]] = field(default_factory=list)


def event_metrics(recs: list[RecordingPrediction], threshold: float, cfg: EventConfig) -> dict:
    tot = {"n_seizures": 0, "detected": 0, "false_alarms": 0, "n_detections": 0, "hours": 0.0}
    lat: list[float] = []
    for r in recs:
        m = match_events(r.seizures, detections(r.starts_s, r.probs, threshold, cfg), cfg, r.ignored_seizures)
        for k in ("n_seizures", "detected", "false_alarms", "n_detections"):
            tot[k] += m[k]
        tot["hours"] += r.duration_s / 3600
        lat += m["latencies_s"]
    sens = tot["detected"] / tot["n_seizures"] if tot["n_seizures"] else float("nan")
    true_det = tot["n_detections"] - tot["false_alarms"]
    prec = true_det / tot["n_detections"] if tot["n_detections"] else float("nan")
    return {**tot, "sensitivity": sens, "precision": prec, "f1": _f1(prec, sens),
            "fp_per_hour": tot["false_alarms"] / tot["hours"] if tot["hours"] else float("nan"),
            "median_latency_s": float(np.median(lat)) if lat else float("nan")}


# Preregistration §3 (v1.0): 0.05 ... 0.95 in steps of 0.05, then 1 - 10^-k for
# k = 1.5, 2, 2.5, 3, 3.5, 4. History: v5 ended at 0.95, v6 at 0.99 (both saturated, audit §8).
GRID_K = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
THRESHOLD_GRID = np.r_[np.round(np.arange(0.05, 0.951, 0.05), 2), 1.0 - 10.0 ** -np.asarray(GRID_K)]
LEGACY_GRID_V6 = np.round(np.r_[np.arange(0.05, 0.951, 0.05), 0.97, 0.98, 0.99], 2)


def select_threshold(recs: list[RecordingPrediction], cfg: EventConfig,
                     grid: np.ndarray | None = None) -> tuple[float, dict]:
    """Threshold maximising event-level F1 on VALIDATION data (ties -> fewer false alarms)."""
    grid = THRESHOLD_GRID if grid is None else grid
    best_t, best_m = float(grid[-1]), None
    for t in grid:
        m = event_metrics(recs, float(t), cfg)
        if best_m is None or (m["f1"], -m["fp_per_hour"]) > (best_m["f1"], -best_m["fp_per_hour"]):
            best_t, best_m = float(t), m
    return best_t, best_m


def threshold_curve(recs: list[RecordingPrediction], cfg: EventConfig,
                    grid: np.ndarray | None = None):
    """Event metrics at every grid threshold (a pandas DataFrame) — shows how flat/peaked F1 is."""
    import pandas as pd

    grid = THRESHOLD_GRID if grid is None else grid
    rows = []
    for t in grid:
        m = event_metrics(recs, float(t), cfg)
        rows.append({"threshold": float(t), "f1": m["f1"], "sensitivity": m["sensitivity"],
                     "fp_per_hour": m["fp_per_hour"], "detected": m["detected"],
                     "false_alarms": m["false_alarms"]})
    return pd.DataFrame(rows)


def evaluate(recs: list[RecordingPrediction], threshold: float, cfg: EventConfig) -> dict:
    """Pooled + per-subject metrics."""
    y = np.concatenate([r.labels for r in recs])
    p = np.concatenate([r.probs for r in recs])
    out = {"threshold": threshold, "window": window_metrics(y, p, threshold),
           "event": event_metrics(recs, threshold, cfg), "per_subject": {}}
    for subj in sorted({r.subject for r in recs}):
        rs = [r for r in recs if r.subject == subj]
        ys = np.concatenate([r.labels for r in rs])
        ps = np.concatenate([r.probs for r in rs])
        out["per_subject"][subj] = {"window": window_metrics(ys, ps, threshold),
                                    "event": event_metrics(rs, threshold, cfg)}
    return out


# ----------------------------------------------------------------------------- evaluable time (prereg A1)
def restrict_to_evaluable(recs: list[RecordingPrediction], from_s: float) -> list[RecordingPrediction]:
    """Keep only windows whose target starts at or after `from_s` (causal models give no score
    before their running baseline exists). A seizure lying entirely before `from_s` is moved to
    `ignored_seizures`; a seizure that ends after `from_s` is kept (and listed by
    `excluded_time_report` as partially scored). Hours are counted from `from_s` on."""
    from dataclasses import replace

    if not from_s:
        return recs
    out = []
    for r in recs:
        keep = np.asarray(r.starts_s) >= from_s
        out.append(replace(
            r, starts_s=np.asarray(r.starts_s)[keep], probs=np.asarray(r.probs)[keep],
            labels=np.asarray(r.labels)[keep],
            seizures=[(a, b) for a, b in r.seizures if b > from_s],
            ignored_seizures=list(r.ignored_seizures) + [(a, b) for a, b in r.seizures if b <= from_s],
            duration_s=max(0.0, r.duration_s - from_s)))
    return out


def excluded_time_report(recs: list[RecordingPrediction], from_s: float) -> dict:
    """Seizures and hours outside the evaluable time, pooled and per subject."""
    rows: dict[str, dict] = {}
    for r in recs:
        d = rows.setdefault(r.subject, {"excluded_seizures": 0, "partial_seizures": 0, "excluded_hours": 0.0,
                                        "seizures": 0, "hours": 0.0})
        d["seizures"] += len(r.seizures)
        d["hours"] += r.duration_s / 3600
        d["excluded_hours"] += min(from_s, r.duration_s) / 3600
        d["excluded_seizures"] += sum(1 for _, b in r.seizures if b <= from_s)
        d["partial_seizures"] += sum(1 for a, b in r.seizures if a < from_s < b)
    total = {k: sum(v[k] for v in rows.values()) for k in
             ("excluded_seizures", "partial_seizures", "excluded_hours", "seizures", "hours")}
    return {"from_s": from_s, "total": total, "per_subject": rows}
