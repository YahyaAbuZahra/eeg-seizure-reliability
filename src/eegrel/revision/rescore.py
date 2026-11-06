"""Re-threshold and re-score saved predictions (Phase 1; reused for every later run and for Siena).

Nothing here touches a model: inputs are `predictions_{val,test}.npz` of each fold. For causal
models the evaluable-time rule (prereg A1) is applied to validation AND test before anything else.

Outputs per run (directory `out`):
  thresholds.json          per-fold thresholds on the (extended) grid
  per_subject_test.csv     per subject: event + window metrics, window confusion counts
  pooled_test.json         pooled event + window metrics over all folds
  matched_fp_subject.csv   per subject: sensitivity at FP/h ≤ 0.1 / 0.25 / 0.5 / 1.0 (descriptive)
  matched_fp_pooled.csv    pooled operating curve (descriptive)
  szcore_*.csv/json        official SzCORE (timescoring) event scores, if available
  excluded_time.json       causal models: seizures / hours outside the evaluable time
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.calibration import load_split
from ..evaluation.metrics import (
    EventConfig,
    RecordingPrediction,
    _f1,
    auprc,
    auroc,
    detections,
    excluded_time_report,
    match_events,
    restrict_to_evaluable,
    smooth,
)

MATCHED_FP_TARGETS = (0.1, 0.25, 0.5, 1.0)


def sweep_thresholds() -> np.ndarray:
    """Dense, logit-spaced thresholds for operating curves (descriptive analyses only)."""
    z = np.linspace(-9.2, 16.2, 400)  # p from 1e-4 to 1 - 1e-7
    return np.r_[1.0 / (1.0 + np.exp(-z)), 1.0 + 1e-9]  # last one: above every score -> no detection


# ----------------------------------------------------------------------------- fast event evaluation
class EventEvaluator:
    """Event metrics of many thresholds on fixed recordings, identical to `event_metrics`.

    Smoothing is computed once per recording; `metrics(t)` returns pooled and per-subject counts.
    """

    def __init__(self, recs: list[RecordingPrediction], cfg: EventConfig):
        self.recs, self.cfg = recs, cfg
        self.sm = [smooth(r.probs, cfg.smoothing_windows) for r in recs]
        self._cache: dict[float, tuple[dict, dict[str, dict]]] = {}

    def per_recording(self, threshold: float) -> list[dict]:
        out = []
        for r, sm in zip(self.recs, self.sm, strict=True):
            m = match_events(
                r.seizures,
                detections(r.starts_s, r.probs, threshold, self.cfg, smoothed=sm),
                self.cfg,
                r.ignored_seizures,
            )
            out.append({"subject": r.subject, "file": r.file, "hours": r.duration_s / 3600, **m})
        return out

    @staticmethod
    def _summary(rows: list[dict]) -> dict:
        n_sz = sum(r["n_seizures"] for r in rows)
        det = sum(r["detected"] for r in rows)
        fa = sum(r["false_alarms"] for r in rows)
        ndet = sum(r["n_detections"] for r in rows)
        hours = sum(r["hours"] for r in rows)
        lat = [x for r in rows for x in r["latencies_s"]]
        sens = det / n_sz if n_sz else float("nan")
        prec = (ndet - fa) / ndet if ndet else float("nan")
        f1 = _f1(prec, sens) if n_sz or ndet else float("nan")  # prereg A4
        return {
            "n_seizures": n_sz,
            "detected": det,
            "false_alarms": fa,
            "n_detections": ndet,
            "hours": hours,
            "sensitivity": sens,
            "precision": prec,
            "f1": f1,
            "fp_per_hour": fa / hours if hours else float("nan"),
            "median_latency_s": float(np.median(lat)) if lat else float("nan"),
        }

    def metrics(self, threshold: float) -> tuple[dict, dict[str, dict]]:
        key = float(threshold)
        if key not in self._cache:  # grid extension re-visits the same thresholds
            rows = self.per_recording(key)
            per_subj: dict[str, list] = {}
            for r in rows:
                per_subj.setdefault(r["subject"], []).append(r)
            self._cache[key] = (self._summary(rows), {s: self._summary(v) for s, v in per_subj.items()})
        return self._cache[key]

    def select(self, grid: np.ndarray) -> float:
        """Max pooled event-F1, ties -> lower FP/h (same rule as metrics.select_threshold)."""
        best_t, best = float(grid[-1]), None
        for t in grid:
            m, _ = self.metrics(float(t))
            f1 = -1.0 if np.isnan(m["f1"]) else m["f1"]
            key = (f1, -m["fp_per_hour"])
            if best is None or key > best:
                best_t, best = float(t), key
        return best_t


# ----------------------------------------------------------------------------- loading
@dataclass
class FoldData:
    fold: int
    val: list[RecordingPrediction]
    test: list[RecordingPrediction]
    test_unmasked: list[RecordingPrediction]


def load_run(
    run_dir: Path,
    seizures: pd.DataFrame,
    durations: dict[str, float],
    win_s: float,
    evaluable_from_s: float = 0.0,
) -> list[FoldData]:
    folds = []
    for fd in sorted(Path(run_dir).glob("fold_*"), key=lambda p: int(p.name.split("_")[1])):
        if not (fd / "predictions_test.npz").exists():
            raise FileNotFoundError(f"missing predictions in {fd}")
        val = load_split(fd, "val", seizures, win_s, durations)
        test = load_split(fd, "test", seizures, win_s, durations)
        folds.append(
            FoldData(
                int(fd.name.split("_")[1]),
                restrict_to_evaluable(val, evaluable_from_s),
                restrict_to_evaluable(test, evaluable_from_s),
                test,
            )
        )
    return folds


# ----------------------------------------------------------------------------- per-subject tables
def window_table(recs: list[RecordingPrediction], threshold: float) -> dict[str, dict]:
    by: dict[str, list] = {}
    for r in recs:
        by.setdefault(r.subject, []).append(r)
    out = {}
    for s, rs in by.items():
        y = np.concatenate([r.labels for r in rs]).astype(bool)
        p = np.concatenate([r.probs for r in rs])
        pred = p >= threshold
        out[s] = {
            "window_auroc": auroc(y, p),
            "window_auprc": auprc(y, p),
            "n_windows": int(len(y)),
            "n_ictal": int(y.sum()),
            "tp": int((pred & y).sum()),
            "fp": int((pred & ~y).sum()),
            "fn": int((~pred & y).sum()),
            "tn": int((~pred & ~y).sum()),
        }
    return out


def subject_rows(
    recs: list[RecordingPrediction], threshold: float, cfg: EventConfig, fold: int
) -> list[dict]:
    _, ev = EventEvaluator(recs, cfg).metrics(threshold)
    win = window_table(recs, threshold)
    rows = []
    for s in sorted(ev):
        e = ev[s]
        rows.append(
            {
                "subject": s,
                "fold": fold,
                "threshold": threshold,
                "n_seizures": e["n_seizures"],
                "detected": e["detected"],
                "false_alarms": e["false_alarms"],
                "n_detections": e["n_detections"],
                "hours": e["hours"],
                "sensitivity": e["sensitivity"],
                "precision": e["precision"],
                "event_f1": e["f1"],
                "fp_per_hour": e["fp_per_hour"],
                "median_latency_s": e["median_latency_s"],
                **win[s],
            }
        )
    return rows


SEIZURE_COLUMNS = ["subject", "file", "fold", "onset_s", "offset_s", "detected", "latency_s"]


def seizure_rows(
    recs: list[RecordingPrediction], threshold: float, cfg: EventConfig, fold: int
) -> list[dict]:
    """One row per scored seizure: detected (any overlap with the tolerance-extended seizure), latency."""
    rows = []
    for r in recs:
        det = detections(r.starts_s, r.probs, threshold, cfg)
        for s, e in r.seizures:
            lo, hi = s - cfg.tol_pre_s, e + cfg.tol_post_s
            hit = [a for a, b in det if a < hi and lo < b]
            rows.append(
                {
                    "subject": r.subject,
                    "file": r.file,
                    "fold": fold,
                    "onset_s": s,
                    "offset_s": e,
                    "detected": bool(hit),
                    "latency_s": (min(hit) - s) if hit else float("nan"),
                }
            )
    return rows


def pooled_from_subjects(t: pd.DataFrame) -> dict:
    n_sz, det, fa = t["n_seizures"].sum(), t["detected"].sum(), t["false_alarms"].sum()
    ndet, hours = t["n_detections"].sum(), t["hours"].sum()
    sens = det / n_sz if n_sz else np.nan
    prec = (ndet - fa) / ndet if ndet else np.nan
    return {
        "n_subjects": int(len(t)),
        "n_seizures": int(n_sz),
        "detected": int(det),
        "false_alarms": int(fa),
        "hours": float(hours),
        "sensitivity": float(sens),
        "precision": float(prec),
        "event_f1": float(_f1(prec, sens)),
        "fp_per_hour": float(fa / hours) if hours else np.nan,
        "tp": int(t["tp"].sum()),
        "fp": int(t["fp"].sum()),
        "fn": int(t["fn"].sum()),
        "tn": int(t["tn"].sum()),
    }


def subject_means(t: pd.DataFrame) -> dict:
    cols = ["sensitivity", "fp_per_hour", "event_f1", "median_latency_s", "window_auroc", "window_auprc"]
    return {c: float(t[c].mean(skipna=True)) for c in cols} | {
        f"n_defined_{c}": int(t[c].notna().sum()) for c in cols
    }


# ----------------------------------------------------------------------------- matched false-alarm rate
def matched_fp(
    recs_by_fold: list[list[RecordingPrediction]],
    cfg: EventConfig,
    targets=MATCHED_FP_TARGETS,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive operating curve on TEST data (never used for selection, prereg §5).

    Per subject: sensitivity at FP/h ≤ target = max sensitivity over thresholds with FP/h ≤ target
    (always defined: a threshold above all scores gives 0 / 0). Pooled: the same on pooled counts.
    """
    thresholds = sweep_thresholds() if thresholds is None else thresholds
    evals = [EventEvaluator(r, cfg) for r in recs_by_fold]
    curve, subj_pts = [], []
    for t in thresholds:
        rows = [row for ev in evals for row in ev.per_recording(float(t))]
        pooled = EventEvaluator._summary(rows)
        curve.append(
            {
                "threshold": float(t),
                "sensitivity": pooled["sensitivity"],
                "fp_per_hour": pooled["fp_per_hour"],
            }
        )
        by: dict[str, list] = {}
        for r in rows:
            by.setdefault(r["subject"], []).append(r)
        for s, v in by.items():
            m = EventEvaluator._summary(v)
            subj_pts.append(
                {
                    "subject": s,
                    "threshold": float(t),
                    "sensitivity": m["sensitivity"],
                    "fp_per_hour": m["fp_per_hour"],
                }
            )
    curve = pd.DataFrame(curve)
    pts = pd.DataFrame(subj_pts)
    out_s = []
    for s, g in pts.groupby("subject"):
        row = {"subject": s}
        for tg in targets:
            ok = g[g["fp_per_hour"] <= tg + 1e-12]
            row[f"sens_at_{tg}fph"] = float(ok["sensitivity"].max()) if len(ok) else 0.0
        out_s.append(row)
    pooled_rows = []
    for tg in targets:
        ok = curve[curve["fp_per_hour"] <= tg + 1e-12]
        pooled_rows.append(
            {
                "target_fp_per_hour": tg,
                "pooled_sensitivity": float(ok["sensitivity"].max()) if len(ok) else 0.0,
            }
        )
    pooled = pd.concat(
        [curve.assign(row="curve"), pd.DataFrame(pooled_rows).assign(row="matched")], ignore_index=True
    )
    return pd.DataFrame(out_s), pooled


# ----------------------------------------------------------------------------- one run
def rescore_run(
    folds: list[FoldData],
    thresholds: dict[int, float],
    cfg: EventConfig,
    out: Path,
    evaluable_from_s: float = 0.0,
    szcore: bool = True,
    matched: bool = True,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in folds:
        rows += subject_rows(f.test, thresholds[f.fold], cfg, f.fold)
    t = pd.DataFrame(rows).sort_values("subject")
    t.to_csv(out / "per_subject_test.csv", index=False)
    sz_rows = [row for f in folds for row in seizure_rows(f.test, thresholds[f.fold], cfg, f.fold)]
    pd.DataFrame(sz_rows, columns=SEIZURE_COLUMNS).to_csv(out / "per_seizure_test.csv", index=False)
    summary = {
        "pooled": pooled_from_subjects(t),
        "subject_mean": subject_means(t),
        "thresholds": {int(k): float(v) for k, v in thresholds.items()},
    }
    if matched:
        ms, curve = matched_fp([f.test for f in folds], cfg)
        ms.to_csv(out / "matched_fp_subject.csv", index=False)
        curve.to_csv(out / "matched_fp_pooled.csv", index=False)
    if szcore:
        from .szcore import szcore_run

        # unmasked recordings + crop: SzCORE has no notion of ignored seizures (prereg A1)
        sz = szcore_run(
            [f.test_unmasked for f in folds],
            thresholds,
            [f.fold for f in folds],
            cfg,
            crop_from_s=evaluable_from_s,
        )
        if sz is not None:
            sz["per_subject"].to_csv(out / "szcore_per_subject.csv", index=False)
            summary["szcore"] = sz["pooled"]
        else:
            summary["szcore"] = "timescoring not available — skipped (prereg §5)"
    if evaluable_from_s:
        rep = excluded_time_report([r for f in folds for r in f.test_unmasked], evaluable_from_s)
        summary["excluded_time_test"] = rep["total"]
        (out / "excluded_time.json").write_text(json.dumps(rep, indent=2, default=float))
    (out / "pooled_test.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
