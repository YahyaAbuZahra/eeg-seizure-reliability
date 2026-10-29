"""When and what are the false alarms? (step 11, pure numpy / pandas / scipy)

Questions (from the baseline stress tests, ADR 0006):
  * Delta-driven false alarms (chb17, chb07): removing 0.5-4 Hz removed most of
    them. Slow waves are the hallmark of deep (N3) sleep, so do these false
    alarms cluster at NIGHT?
  * Beta-driven false alarms (chb15): fast activity (muscle, drowsiness spindles,
    medication effects) — what is its time profile?

Method
  1. Re-create the detections of the FROZEN model on the test predictions with the
     frozen validation threshold (same EventConfig as scoring).
  2. A detection that overlaps no tolerance-extended seizure is a false alarm.
  3. Clock time = "File Start Time" from the summary file + offset in the file
     (CHB-MIT writes times past midnight as 25:00:13 -> modulo 24 h).
  4. Rates are normalised by EXPOSURE: hours of recording at each clock hour.
     Raw counts would be misleading because recordings are not uniform over the day.
  5. Band signature of every false alarm: relative power in delta / theta / alpha /
     beta / gamma (Welch, mean over channels) on the processed signal.

Caveat (stated in the report): clock time is a PROXY for sleep; CHB-MIT has no
sleep staging. The clinical partner can confirm sleep on the actual traces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import chi2

from ..data.summary_parser import parse_summary_file
from ..evaluation.metrics import EventConfig, detections

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}
NIGHT_HOURS = (22, 7)          # 22:00 - 06:59 counts as night


# ----------------------------------------------------------------------------- clock
def clock_to_seconds(s: str | None) -> float:
    """'25:00:13' -> 3613.0 (seconds after midnight, wrapped to one day). None/'' -> NaN."""
    if not s:
        return float("nan")
    parts = [int(p) for p in s.strip().split(":")]
    while len(parts) < 3:
        parts.append(0)
    h, m, sec = parts[:3]
    return float((h * 3600 + m * 60 + sec) % 86400)


def is_night(hour: np.ndarray | float, night: tuple[int, int] = NIGHT_HOURS) -> np.ndarray:
    h = np.asarray(hour) % 24
    start, end = night
    return (h >= start) | (h < end) if start > end else (h >= start) & (h < end)


def file_start_times(raw_dir: Path) -> dict[str, float]:
    """file name -> clock seconds after midnight, from every chbXX-summary.txt."""
    out: dict[str, float] = {}
    for summary in sorted(Path(raw_dir).glob("chb*/chb*-summary.txt")):
        for rec in parse_summary_file(summary)[0]:
            out[rec.file_name] = clock_to_seconds(rec.file_start)
    return out


def exposure_by_hour(starts_clock_s: np.ndarray, durations_s: np.ndarray) -> np.ndarray:
    """Hours of recording falling in each of the 24 clock hours (handles midnight wrap)."""
    hours = np.zeros(24)
    for t0, dur in zip(starts_clock_s, durations_s, strict=True):
        if not np.isfinite(t0):
            continue
        t, end = float(t0), float(t0) + float(dur)
        while t < end:
            h = int(t // 3600) % 24
            nxt = min(end, (np.floor(t / 3600) + 1) * 3600)
            hours[h] += (nxt - t) / 3600
            t = nxt
    return hours


# ----------------------------------------------------------------------------- detections
@dataclass
class FoldPredictions:
    fold: int
    threshold: float
    files: np.ndarray
    subjects: np.ndarray
    starts_s: list[np.ndarray]
    probs: list[np.ndarray]


def load_fold_predictions(fold_dir: Path, threshold: float, fold: int, split: str = "test"
                          ) -> FoldPredictions:
    z = np.load(Path(fold_dir) / f"predictions_{split}.npz", allow_pickle=False)
    cut = np.cumsum(z["lengths"])[:-1]
    return FoldPredictions(fold, threshold, z["files"], z["subjects"],
                           np.split(z["starts_s"], cut), np.split(z["probs"], cut))


def classify_detections(fp: FoldPredictions, seizures: pd.DataFrame, cfg: EventConfig) -> pd.DataFrame:
    """One row per detection: onset/offset in the file, peak probability, true vs false alarm."""
    rows = []
    for f, subj, st, pr in zip(fp.files, fp.subjects, fp.starts_s, fp.probs, strict=True):
        sz = seizures[seizures["file"] == f]
        ext = [(s - cfg.tol_pre_s, e + cfg.tol_post_s)
               for s, e in zip(sz["start_s"], sz["end_s"], strict=True)]
        dur = float(st[-1] + cfg.win_s) if len(st) else 0.0
        for a, b in detections(st, pr, fp.threshold, cfg):
            inside = (st >= a) & (st < b)
            peak = float(pr[inside].max()) if inside.any() else float("nan")
            hit = any(a < xe and xs < b for xs, xe in ext)
            rows.append({"fold": fp.fold, "subject": str(subj), "file": str(f), "onset_s": a, "offset_s": b,
                         "duration_s": b - a, "peak_prob": peak, "kind": "true" if hit else "false_alarm",
                         "file_duration_s": dur})
    out = pd.DataFrame(rows, columns=["fold", "subject", "file", "onset_s", "offset_s", "duration_s",
                                      "peak_prob", "kind", "file_duration_s"])
    # numeric dtypes even when a fold has no detection (an empty frame is all-object, and concat
    # with it would turn the numeric columns of the other folds into object -> NaN math fails)
    return out.astype({"fold": int, "onset_s": float, "offset_s": float, "duration_s": float,
                       "peak_prob": float, "file_duration_s": float})


def recording_table(fp: FoldPredictions, win_s: float) -> pd.DataFrame:
    return pd.DataFrame({"fold": fp.fold, "subject": fp.subjects.astype(str), "file": fp.files.astype(str),
                         "duration_s": [float(s[-1] + win_s) if len(s) else 0.0 for s in fp.starts_s]})


# ----------------------------------------------------------------------------- band signature
def band_fractions(x: np.ndarray, sfreq: float, bands: dict = BANDS) -> dict[str, float]:
    """Relative band power (sums to 1 over the bands), Welch PSD averaged over channels."""
    nper = int(min(x.shape[-1], 2 * sfreq))
    f, pxx = signal.welch(np.asarray(x, dtype=np.float64), fs=sfreq, nperseg=nper, axis=-1)
    pxx = pxx.mean(axis=0)
    power = {b: float(pxx[(f >= lo) & (f < hi)].sum()) for b, (lo, hi) in bands.items()}
    total = sum(power.values()) or 1.0
    return {b: v / total for b, v in power.items()}


def add_band_signature(events: pd.DataFrame, load_signal, sfreq_of, max_s: float = 30.0) -> pd.DataFrame:
    """Add delta..gamma fractions and the dominant band for each event.

    load_signal(file) -> [channels, samples] array (memory-mapped is fine); sfreq_of(file) -> Hz.
    Only the first `max_s` seconds of long events are analysed.
    """
    out = events.copy()
    for b in BANDS:
        out[f"rel_{b}"] = np.nan
    for i, r in out.iterrows():
        sf = sfreq_of(r.file)
        x = load_signal(r.file)
        a = int(r.onset_s * sf)
        b = int(min(r.offset_s, r.onset_s + max_s) * sf)
        if b - a < sf:                       # need at least 1 s
            continue
        for band, v in band_fractions(np.asarray(x[:, a:b]), sf).items():
            out.at[i, f"rel_{band}"] = v
    rel = out[[f"rel_{b}" for b in BANDS]].to_numpy(dtype=float)
    names = np.array(list(BANDS), dtype=object)
    ok = ~np.isnan(rel).all(axis=1)
    dom = np.full(len(out), None, dtype=object)
    if ok.any():
        dom[ok] = names[np.nanargmax(rel[ok], axis=1)]
    out["dominant_band"] = dom
    return out


# ----------------------------------------------------------------------------- statistics
def rate_ratio_test(k_night: int, h_night: float, k_day: int, h_day: float) -> dict:
    """Poisson rate ratio night/day with a likelihood-ratio test (H0: equal rates)."""
    rn = k_night / h_night if h_night else float("nan")
    rd = k_day / h_day if h_day else float("nan")
    k, h = k_night + k_day, h_night + h_day
    if k == 0 or not h_night or not h_day:
        return {"rate_night": rn, "rate_day": rd, "rate_ratio": float("nan"), "p_value": float("nan")}

    def ll(kk, hh, rate):
        return kk * np.log(rate * hh) - rate * hh if kk > 0 else -rate * hh

    pooled = k / h
    lr = 2 * (ll(k_night, h_night, rn) + ll(k_day, h_day, rd)
              - ll(k_night, h_night, pooled) - ll(k_day, h_day, pooled))
    ratio = rn / rd if rd > 0 else float("inf")
    return {"rate_night": rn, "rate_day": rd, "rate_ratio": float(ratio),
            "p_value": float(chi2.sf(max(lr, 0.0), df=1))}


def timing_tables(events: pd.DataFrame, recordings: pd.DataFrame, file_start: dict[str, float]
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(events with clock time, hourly table, per-subject night/day table)."""
    ev = events.copy()
    ev["onset_s"] = pd.to_numeric(ev["onset_s"], errors="coerce")
    ev["file_start_clock_s"] = ev["file"].map(file_start).astype(float)
    ev["clock_s"] = (ev["file_start_clock_s"] + ev["onset_s"]) % 86400
    ev["hour"] = np.floor(ev["clock_s"] / 3600)
    ev["night"] = is_night(ev["hour"].fillna(-1)) & ev["hour"].notna()

    rec = recordings.copy()
    rec["file_start_clock_s"] = rec["file"].map(file_start).astype(float)
    fa = ev[(ev["kind"] == "false_alarm") & ev["hour"].notna()]

    expo = exposure_by_hour(rec["file_start_clock_s"].to_numpy(), rec["duration_s"].to_numpy())
    counts = np.bincount(fa["hour"].astype(int), minlength=24)[:24] if len(fa) else np.zeros(24, int)
    hourly = pd.DataFrame({"hour": np.arange(24), "recorded_hours": expo, "false_alarms": counts})
    hourly["fa_per_hour"] = np.where(expo > 0, counts / np.maximum(expo, 1e-12), np.nan)
    hourly["night"] = is_night(hourly["hour"])

    rows = []
    for subj, rs in rec.groupby("subject"):
        e = exposure_by_hour(rs["file_start_clock_s"].to_numpy(), rs["duration_s"].to_numpy())
        night = is_night(np.arange(24))
        f = fa[fa["subject"] == subj]
        k_n, k_d = int(f["night"].sum()), int((~f["night"]).sum())
        rows.append({"subject": subj, "hours_night": e[night].sum(), "hours_day": e[~night].sum(),
                     "fa_night": k_n, "fa_day": k_d,
                     "hours_without_clock": float(rs.loc[rs["file_start_clock_s"].isna(), "duration_s"].sum()
                                                  / 3600),
                     **rate_ratio_test(k_n, e[night].sum(), k_d, e[~night].sum())})
    return ev, hourly, pd.DataFrame(rows)
