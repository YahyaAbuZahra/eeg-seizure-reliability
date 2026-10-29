"""Back-end logic of the reliability lab (framework-free, numpy only).

The web server (`server.py`) is a thin layer over `LabService`; everything here can be
tested without a web framework and without PyTorch. Model inference is delegated to an
injected `runner` object (see `models.py`) so that the service stays torch-free.

Scientific rules the service enforces
  * OUT-OF-SAMPLE ONLY: a recording is always scored by the fold model for which its
    subject was a TEST subject, with that fold's frozen validation threshold.
  * The unperturbed timeline is read from the saved `predictions_test.npz`, i.e. it is
    exactly what the reported metrics were computed from.
  * Perturbations are the same functions as the stress tests (robustness/perturbations.py),
    applied in robust-normalised space, then mapped back to µV for display.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

from ..data.processed import ProcessedDataset
from ..data.windows import IQR_TO_STD, context_window, input_samples, robust_normalise
from ..evaluation.metrics import EventConfig, detections, match_events
from ..robustness.perturbations import BANDS, REGIONS, apply, condition_name

# Approximate 2-D scalp positions of the 10-20 electrodes (nose up, left on the left),
# unit circle, used only for drawing the head map.
ELECTRODES_2D = {
    "FP1": (-0.30, 0.90), "FP2": (0.30, 0.90),
    "F7": (-0.75, 0.55), "F3": (-0.38, 0.48), "FZ": (0.0, 0.45), "F4": (0.38, 0.48), "F8": (0.75, 0.55),
    "T7": (-0.95, 0.0), "C3": (-0.45, 0.0), "CZ": (0.0, 0.0), "C4": (0.45, 0.0), "T8": (0.95, 0.0),
    "P7": (-0.75, -0.55), "P3": (-0.38, -0.48), "PZ": (0.0, -0.45), "P4": (0.38, -0.48), "P8": (0.75, -0.55),
    "O1": (-0.30, -0.90), "O2": (0.30, -0.90),
}
ALLOWED_KINDS = {"clean", "gaussian", "emg", "drop_region", "drop_channels", "shuffle", "band_stop"}


class LabError(ValueError):
    """A request the lab cannot serve (unknown file/run, bad parameter). Message is user-facing."""


@dataclass
class Run:
    name: str
    path: Path
    folds: dict[int, dict]          # fold -> {"config", "fold", "metrics"}

    @property
    def cfg(self) -> dict:
        return next(iter(self.folds.values()))["config"]

    def fold_of_subject(self, subject: str) -> int | None:
        for k, f in self.folds.items():
            if subject in f["fold"]["test"]:
                return k
        return None


# ----------------------------------------------------------------------------- helpers
def event_config(cfg: dict) -> EventConfig:
    e = cfg["eval"]
    return EventConfig(win_s=cfg["data"]["window_s"], smoothing_windows=e["smoothing_windows"],
                       merge_gap_s=e["merge_gap_s"], min_event_s=e["min_event_s"],
                       max_event_s=e["max_event_s"], tol_pre_s=e["tolerance_pre_s"],
                       tol_post_s=e["tolerance_post_s"])


def parse_condition(c: dict | None, channels: list[str]) -> dict:
    """Validate a perturbation coming from the browser and normalise it to the stress-test format."""
    c = dict(c or {"kind": "clean"})
    kind = c.get("kind", "clean")
    if kind not in ALLOWED_KINDS:
        raise LabError(f"unknown perturbation '{kind}'")
    if kind in ("gaussian", "emg"):
        snr = float(c.get("snr_db", 0.0))
        if not -20 <= snr <= 40:
            raise LabError("snr_db must be between -20 and 40 dB")
        out = {"kind": kind, "snr_db": snr}
        if kind == "emg" and c.get("continuous"):
            out["continuous"] = True
        return out
    if kind == "drop_region":
        if c.get("region") not in REGIONS:
            raise LabError(f"region must be one of {sorted(REGIONS)}")
        return {"kind": kind, "region": c["region"]}
    if kind == "drop_channels":
        names = [n for n in c.get("channels", []) if n in channels]
        if not names:
            raise LabError("choose at least one channel to drop")
        return {"kind": kind, "channels": names}
    if kind == "band_stop":
        if c.get("band") not in BANDS:
            raise LabError(f"band must be one of {sorted(BANDS)}")
        return {"kind": kind, "band": c["band"]}
    return {"kind": kind}


def perturb(cond: dict, x_norm: np.ndarray, sfreq: float, channels: list[str], seed: int = 7) -> np.ndarray:
    """Apply a validated condition to a normalised [C, T] array (fixed seed -> reproducible)."""
    if cond["kind"] == "clean":
        return x_norm
    if cond["kind"] == "drop_channels":
        y = x_norm.copy()
        y[[channels.index(n) for n in cond["channels"]]] = 0.0
        return y
    return apply(cond, x_norm, sfreq, channels, np.random.default_rng(seed))


def _round(a: np.ndarray, d: int = 3) -> list:
    return np.round(np.asarray(a, dtype=float), d).tolist()


# ----------------------------------------------------------------------------- service
class LabService:
    def __init__(self, processed_root: Path, results_root: Path, splits_path: Path | None = None,
                 runner: Any = None, clip: float = 20.0):
        self.ds = ProcessedDataset.load(processed_root)
        self.results_root = Path(results_root)
        self.channels: list[str] = list(self.ds.channels)
        self.clip = clip
        self.runner = runner
        self.splits = json.loads(Path(splits_path).read_text()) if splits_path else None
        self._runs = self._discover_runs()

    # ------------------------------------------------------------------ discovery
    def _discover_runs(self) -> dict[str, Run]:
        runs = {}
        for d in sorted((self.results_root / "runs").glob("*")):
            if d.name.endswith("_quick"):          # 2-epoch smoke tests are not results
                continue
            folds = {}
            for f in sorted(d.glob("fold_*")):
                if not (f / "metrics.json").exists() or not (f / "predictions_test.npz").exists():
                    continue
                meta = json.loads((f / "config.json").read_text())
                m = json.loads((f / "metrics.json").read_text())
                folds[int(m["fold"])] = {"config": meta["config"], "fold": meta["fold"], "metrics": m,
                                         "dir": f}
            if folds:
                runs[d.name] = Run(d.name, d, folds)
        return runs

    def refresh(self) -> None:
        self._runs = self._discover_runs()
        self._predictions.cache_clear()

    def _run(self, name: str) -> Run:
        if name not in self._runs:
            raise LabError(f"unknown run '{name}'")
        return self._runs[name]

    def _rec(self, file: str) -> pd.Series:
        r = self.ds.recordings[self.ds.recordings["file"] == file]
        if r.empty:
            raise LabError(f"unknown recording '{file}'")
        return r.iloc[0]

    # ------------------------------------------------------------------ catalogue endpoints
    def montage(self) -> dict:
        pairs = [c.split("-") for c in self.channels]
        return {"channels": self.channels, "pairs": pairs,
                "electrodes": {k: list(v) for k, v in ELECTRODES_2D.items()},
                "regions": REGIONS, "bands": BANDS}

    def runs(self) -> list[dict]:
        # a run folder deleted while the server is running must not break the page
        if any(not r.path.exists() for r in self._runs.values()):
            self.refresh()
        out = []
        for r in self._runs.values():
            cfg = r.cfg
            subj = pd.concat([pd.read_csv(f["dir"] / "per_subject.csv") for f in r.folds.values()])
            out.append({
                "name": r.name, "model": cfg["model"]["name"], "window_s": cfg["data"]["window_s"],
                "context_s": cfg["data"].get("context_s"),
                "augment": cfg.get("augment"), "folds": sorted(r.folds),
                "thresholds": {k: f["metrics"]["threshold"] for k, f in r.folds.items()},
                "seizures_detected": int(subj["detected"].sum()), "n_seizures": int(subj["n_seizures"].sum()),
                "subject_mean": {m: float(subj[m].mean()) for m in
                                 ["sensitivity", "fp_per_hour", "event_f1", "window_auroc", "window_auprc"]},
                "has_stress": (r.path / "stress" / "per_subject_all.csv").exists(),
                "has_explain": (r.path / "explain" / "laterality.csv").exists(),
            })
        return out

    def recordings(self) -> list[dict]:
        rec = self.ds.recordings.sort_values(["subject", "file"])
        out = []
        for _, r in rec.iterrows():
            sz = self.ds.seizures_of(r.file)
            out.append({"subject": r.subject, "file": r.file, "duration_s": float(r.duration_s),
                        "sfreq": float(r.sfreq), "seizures": sz,
                        "test_fold": {name: run.fold_of_subject(r.subject)
                                      for name, run in self._runs.items()}})
        return out

    # ------------------------------------------------------------------ signals
    @lru_cache(maxsize=8)  # noqa: B019 — the service lives for the whole server process
    def _normalised(self, file: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        r = self._rec(file)
        stats = json.loads(Path(r.npy_path).with_suffix(".json").read_text())["stats"]
        x = np.load(r.npy_path)
        med = np.asarray(stats["median"], dtype=np.float32)
        scale = np.asarray(stats["iqr"], dtype=np.float32) / IQR_TO_STD
        scale[scale < 1e-6] = 1.0
        return robust_normalise(x, stats["median"], stats["iqr"], self.clip), med, scale, float(r.sfreq)

    def segment(self, file: str, start_s: float, dur_s: float, condition: dict | None = None,
                max_points: int = 4000) -> dict:
        """Signal page in µV (filtered, normalisation undone), optionally perturbed."""
        if not 0 < dur_s <= 120:
            raise LabError("page length must be between 0 and 120 s")
        xn, med, scale, sf = self._normalised(file)
        cond = parse_condition(condition, self.channels)
        n = xn.shape[1]
        a = int(np.clip(round(start_s * sf), 0, max(0, n - 1)))
        b = int(min(n, a + round(dur_s * sf)))
        if cond["kind"] == "clean":
            seg = xn[:, a:b]
        else:
            # perturb a context of ±10 s so filters and noise scaling see realistic data
            pa, pb = max(0, a - int(10 * sf)), min(n, b + int(10 * sf))
            seg = perturb(cond, xn[:, pa:pb], sf, self.channels)[:, a - pa:b - pa]
        uv = seg * scale[:, None] + med[:, None]
        step = max(1, int(np.ceil(uv.shape[1] / max_points)))
        return {"file": file, "start_s": a / sf, "sfreq": sf / step, "channels": self.channels,
                "condition": condition_name(cond), "uv": [_round(ch, 2) for ch in uv[:, ::step]],
                "seizures": self.ds.seizures_of(file)}

    def spectrum(self, file: str, start_s: float, dur_s: float, condition: dict | None = None,
                 channels: list[str] | None = None) -> dict:
        """Welch PSD (µV²/Hz) of the page, mean over the chosen channels, clean vs perturbed."""
        xn, med, scale, sf = self._normalised(file)
        cond = parse_condition(condition, self.channels)
        idx = [self.channels.index(c) for c in (channels or self.channels) if c in self.channels]
        if not idx:
            raise LabError("no valid channels selected")
        n = xn.shape[1]
        a = int(np.clip(round(start_s * sf), 0, n - 1))
        b = int(min(n, a + round(max(dur_s, 2.0) * sf)))
        clean = xn[:, a:b]
        pert = perturb(cond, xn[:, max(0, a - int(10 * sf)):min(n, b + int(10 * sf))], sf, self.channels)
        off = a - max(0, a - int(10 * sf))
        pert = pert[:, off:off + (b - a)]
        nper = int(min(b - a, 2 * sf))

        def psd(z):
            f, p = signal.welch((z * scale[:, None])[idx].astype(np.float64), fs=sf, nperseg=nper, axis=-1)
            return f, p.mean(axis=0)

        f, pc = psd(clean)
        _, pp = psd(pert)
        keep = f <= 60
        return {"freqs": _round(f[keep], 2), "clean": _round(np.log10(pc[keep] + 1e-12), 4),
                "perturbed": _round(np.log10(pp[keep] + 1e-12), 4), "condition": condition_name(cond),
                "unit": "log10 µV²/Hz", "channels": [self.channels[i] for i in idx], "bands": BANDS}

    # ------------------------------------------------------------------ predictions
    @lru_cache(maxsize=64)  # noqa: B019
    def _predictions(self, run: str, fold: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        z = np.load(self._run(run).folds[fold]["dir"] / "predictions_test.npz")
        cut = np.cumsum(z["lengths"])[:-1]
        return {str(f): (s, p) for f, s, p in zip(z["files"], np.split(z["starts_s"], cut),
                                                  np.split(z["probs"], cut), strict=True)}

    def timeline(self, run: str, file: str, condition: dict | None = None) -> dict:
        """Whole-recording probability of the out-of-sample fold model + detections."""
        r = self._run(run)
        rec = self._rec(file)
        fold = r.fold_of_subject(rec.subject)
        if fold is None:
            raise LabError(f"{rec.subject} is not a test subject in any finished fold of {run}")
        f = r.folds[fold]
        cfg, thr = f["config"], float(f["metrics"]["threshold"])
        cond = parse_condition(condition, self.channels)
        if cond["kind"] == "clean":
            starts, probs = self._predictions(run, fold)[file]
            source = "saved test predictions"
        else:
            if self.runner is None:
                raise LabError("model inference is not available (PyTorch not loaded on this server)")
            xn, _, _, sf = self._normalised(file)
            starts, probs = self.runner.predict(run, fold, f["dir"], cfg,
                                                perturb(cond, xn, sf, self.channels), sf)
            source = "live inference"
        ecfg = event_config(cfg)
        det = detections(np.asarray(starts), np.asarray(probs), thr, ecfg)
        sz = self.ds.seizures_of(file)
        m = match_events(sz, det, ecfg)
        hours = (float(starts[-1]) + ecfg.win_s) / 3600 if len(starts) else 0.0
        return {"run": run, "file": file, "subject": rec.subject, "fold": fold, "threshold": thr,
                "window_s": ecfg.win_s, "smoothing_windows": ecfg.smoothing_windows,
                "condition": condition_name(cond), "source": source,
                "starts_s": _round(starts, 2), "probs": _round(probs, 4),
                "detections": [list(map(float, d)) for d in det], "seizures": sz,
                "summary": {"seizures": len(sz), "detected": m["detected"], "false_alarms": m["false_alarms"],
                            "hours": hours, "fp_per_hour": m["false_alarms"] / hours if hours else None}}

    def explain(self, run: str, file: str, start_s: float, condition: dict | None = None,
                bins: int = 32) -> dict:
        """Integrated Gradients for the model window starting at start_s."""
        if self.runner is None:
            raise LabError("model inference is not available (PyTorch not loaded on this server)")
        r = self._run(run)
        rec = self._rec(file)
        fold = r.fold_of_subject(rec.subject)
        if fold is None:
            raise LabError(f"{rec.subject} is not a test subject in any finished fold of {run}")
        f = r.folds[fold]
        cfg = f["config"]
        xn, _, _, sf = self._normalised(file)
        cond = parse_condition(condition, self.channels)
        n_win = int(round(cfg["data"]["window_s"] * sf))
        n_in = input_samples(cfg["data"], sf)          # long-context models see more than the window
        a = int(np.clip(round(start_s * sf), 0, xn.shape[1] - n_win))
        c = a - (n_in - n_win) // 2                     # first sample of the model input
        pa, pb = max(0, c - int(10 * sf)), min(xn.shape[1], c + n_in + int(10 * sf))
        seg = perturb(cond, xn[:, pa:pb], sf, self.channels)
        win = context_window(seg, a - pa, n_win, n_in) if n_in > n_win else seg[:, a - pa:a - pa + n_win]
        res = self.runner.explain(run, fold, f["dir"], cfg, win, sf)
        attr = np.abs(res["attribution"])                                   # [C, T]
        prof = attr[:, : (attr.shape[1] // bins) * bins].reshape(attr.shape[0], bins, -1).mean(axis=2)
        prof = prof / (prof.max() or 1.0)
        imp = attr.sum(axis=1)
        imp = imp / (imp.sum() or 1.0)
        return {"run": run, "file": file, "start_s": c / sf, "window_s": n_in / sf, "fold": fold,
                "target_start_s": a / sf, "target_s": n_win / sf,
                "prob": res["prob"], "condition": condition_name(cond),
                "completeness_error": res["completeness_error"], "channels": self.channels,
                "importance": _round(imp, 4), "profile": [_round(p, 3) for p in prof],
                "regions": {k: float(sum(imp[self.channels.index(c)] for c in v if c in self.channels))
                            for k, v in REGIONS.items()},
                "spectral": res.get("spectral")}

    # ------------------------------------------------------------------ results tab
    def results(self) -> dict:
        """Everything the 'Results' tab shows, read from finished pipeline outputs."""
        runs = self.runs()
        stress = {}
        for r in self._runs.values():
            p = r.path / "stress" / "per_subject_all.csv"
            if not p.exists():
                continue
            st = pd.read_csv(p)
            clean = st[st["condition"] == "clean"].set_index("subject")
            rows = []
            for cond, g in st.groupby("condition", sort=False):
                g = g.set_index("subject")
                rows.append({"condition": cond,
                             "auroc": float(g["window_auroc"].mean()),
                             "delta_auroc": float((g["window_auroc"] - clean["window_auroc"]).mean()),
                             "delta_sensitivity": float((g["sensitivity"] - clean["sensitivity"]).mean()),
                             "fp_per_hour": float(g["fp_per_hour"].mean()),
                             "delta_fp_per_hour": float((g["fp_per_hour"] - clean["fp_per_hour"]).mean())})
            stress[r.name] = rows
        per_subject = {}
        for r in self._runs.values():
            subj = pd.concat([pd.read_csv(f["dir"] / "per_subject.csv") for f in r.folds.values()])
            per_subject[r.name] = subj.sort_values("subject").replace({np.nan: None}).to_dict("records")
        laterality = {}
        for r in self._runs.values():
            p = r.path / "explain" / "laterality.csv"
            if p.exists():
                laterality[r.name] = pd.read_csv(p).replace({np.nan: None}).to_dict("records")
        return {"runs": runs, "stress": stress, "per_subject": per_subject, "laterality": laterality}
