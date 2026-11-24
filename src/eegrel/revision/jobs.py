"""The individual steps of the revision pipeline (called by scripts/revision_job.py).

Every function reads its inputs from disk and writes its outputs under `results/revision/` (or
the run folder for stress / IG), so each step can be re-run on its own and the pipeline can resume.
GPU steps receive a physical GPU index and pin it (`pin_gpu`) before any CUDA call.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, SMOKE_ENV, load_config, load_run_config
from ..data.processed import ProcessedDataset
from .runs import ALL_MODELS, FOLDS, LEGACY, LEGACY_CONFIGS, MODELS, PHASE2, SEEDS

DS = load_config("configs/dataset.yaml")
PP = load_config("configs/preprocess.yaml")
RESULTS = DS["paths"]["results"]
REV = RESULTS / "revision"
CHB_PROCESSED = DS["paths"]["processed"] / PP["tag"]
SIENA_RAW = DS["paths"]["raw"].parent / "siena"
SIENA_PROCESSED = DS["paths"]["processed"] / f"siena_{PP['tag']}"
STRESS_CFG = "configs/stress.yaml"


class MissingOutputError(RuntimeError):
    """Gate c: a fold has no predictions or a checkpoint is missing."""


# ----------------------------------------------------------------------------- run registry
def run_name(model: str, seed: int) -> str:
    return f"{load_config(MODELS[model].config)['run_name']}_s{seed}"


def all_runs(include_legacy: bool = True) -> list[dict]:
    """Every run of the revision: 12 models × 3 seeds (+ the five legacy seed-42 runs)."""
    out = [
        {"run": run_name(m, s), "model": m, "seed": s, "config": MODELS[m].config, "legacy": False}
        for m in ALL_MODELS
        for s in SEEDS
    ]
    if include_legacy:
        out += [
            {"run": r, "model": k, "seed": 42, "config": LEGACY_CONFIGS[k], "legacy": True}
            for k, r in LEGACY.items()
        ]
    return out


def run_config(run: dict) -> dict:
    return load_run_config(run["config"], None if run["legacy"] else run["seed"])


def evaluable_from(cfg: dict) -> float:
    return float(cfg["data"].get("evaluable_from_s", 0.0))


def catalogue(processed: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    ds = ProcessedDataset.load(processed)
    return ds.seizures, dict(
        zip(ds.recordings["file"], ds.recordings["duration_s"].astype(float), strict=True)
    )


def fold_dir(run: str, fold: int) -> Path:
    return RESULTS / "runs" / run / f"fold_{fold}"


def check_fold_outputs(run: str, fold: int) -> bool:
    d = fold_dir(run, fold)
    return all(
        (d / f).exists() for f in ("model.pt", "metrics.json", "predictions_val.npz", "predictions_test.npz")
    )


def load_thresholds() -> dict[str, dict[int, float]]:
    t = json.loads((REV / "thresholds.json").read_text())["runs"]
    return {r: {int(k): float(v) for k, v in f.items()} for r, f in t.items()}


def dir_size_gb(path: Path, pattern: str = "*") -> float:
    p = Path(path)
    return sum(f.stat().st_size for f in p.rglob(pattern) if f.is_file()) / 1e9 if p.exists() else 0.0


def require_disk(extra_gb: float, path: Path = PROJECT_ROOT) -> None:
    """Gate g: free space must exceed the margin MIN_FREE_GB (default 30) + the expected output size."""
    import os

    from .pipeline import DiskSpaceError

    margin = float(os.environ.get("MIN_FREE_GB", 30))
    free = shutil.disk_usage(path).free / 1e9
    if free < margin + extra_gb:
        raise DiskSpaceError(
            f"DiskSpaceError: {free:.1f} GB free at {path} < margin {margin:.0f} GB + "
            f"{extra_gb:.1f} GB expected output"
        )


# ------------------------------------------------------------ thresholds (Phase 1.1 / common grid)
def select_thresholds(runs: list[dict], log: logging.Logger) -> dict:
    """Validation thresholds of all `runs` on ONE grid, extended for all alike (prereg §3, gate b)."""
    from ..training.train import event_config
    from .grids import THRESHOLD_GRID, boundary_hits, select_with_extension
    from .rescore import EventEvaluator, load_run

    sz, dur = catalogue(CHB_PROCESSED)
    evals: list[tuple[str, int, EventEvaluator]] = []
    for r in runs:
        cfg = run_config(r)
        folds = load_run(RESULTS / "runs" / r["run"], sz, dur, cfg["data"]["window_s"], evaluable_from(cfg))
        if len(folds) != len(FOLDS):
            raise MissingOutputError(
                f"{r['run']}: {len(folds)} folds with predictions, expected {len(FOLDS)} "
                "(missing predictions)"
            )
        for f in folds:
            evals.append((r["run"], f.fold, EventEvaluator(f.val, event_config(cfg))))
        log.info("loaded validation predictions of %s", r["run"])

    saved = []
    for r in runs:
        for k in FOLDS:
            saved.append(json.loads((fold_dir(r["run"], k) / "metrics.json").read_text())["threshold"])
    before = boundary_hits(saved, np.asarray(THRESHOLD_GRID))
    res = select_with_extension(lambda grid: [ev.select(grid) for _, _, ev in evals])
    if "smoke_gate_b_override" in res:  # EEGREL_SMOKE=1 only (refused for real runs)
        log.warning("SMOKE: gate b would stop here: %s", res["smoke_gate_b_override"])
        flag = REV / "state" / "flags" / "smoke_gate_b.json"
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text(
            json.dumps({"message": "SMOKE ONLY — gate b overridden: " + res["smoke_gate_b_override"]})
        )
    by_run: dict[str, dict[int, float]] = {}
    for (run, k, _), t in zip(evals, res["thresholds"], strict=True):
        by_run.setdefault(run, {})[k] = t
    return {
        "grid": res["grid"],
        "history": res["history"],
        "saved_thresholds_boundary_hits_on_v1.0_grid": before,
        "runs": by_run,
    }


def job_thresholds(log: logging.Logger) -> None:
    REV.mkdir(parents=True, exist_ok=True)
    res = select_thresholds(all_runs(), log)
    (REV / "thresholds.json").write_text(json.dumps(res, indent=1))
    h = res["history"]
    log.info(
        "common grid: %d iterations; final boundary hits %s; grid max %.10g",
        len(h),
        h[-1]["hits"],
        h[-1]["grid_max"],
    )


# ----------------------------------------------------------------------------- re-scoring
def rescore_one(run: dict, thresholds: dict[int, float], out: Path, processed: Path = CHB_PROCESSED) -> dict:
    from ..training.train import event_config
    from .rescore import load_run, rescore_run

    cfg = run_config(run)
    sz, dur = catalogue(processed)
    folds = load_run(RESULTS / "runs" / run["run"], sz, dur, cfg["data"]["window_s"], evaluable_from(cfg))
    return rescore_run(folds, thresholds, event_config(cfg), out, evaluable_from(cfg))


def job_rescore(run_id: str, log: logging.Logger) -> None:
    run = next(r for r in all_runs() if r["run"] == run_id)
    s = rescore_one(run, load_thresholds()[run_id], REV / "rescore" / run_id)
    log.info(
        "%s pooled %s",
        run_id,
        {k: s["pooled"][k] for k in ("detected", "n_seizures", "false_alarms", "event_f1")},
    )


def job_rescore_legacy(log: logging.Logger) -> None:
    """Phase 1: legacy seed-42 runs re-thresholded on the preregistered grid (extended among themselves)."""
    out = REV / "phase1"
    out.mkdir(parents=True, exist_ok=True)
    legacy = [r for r in all_runs() if r["legacy"]]
    res = select_thresholds(legacy, log)
    (out / "thresholds_legacy.json").write_text(json.dumps(res, indent=1))
    rows = []
    for r in legacy:
        s = rescore_one(r, res["runs"][r["run"]], out / r["run"])
        rows.append(
            {
                "run": r["run"],
                "model": r["model"],
                **{f"pooled_{k}": v for k, v in s["pooled"].items()},
                **{f"mean_{k}": v for k, v in s["subject_mean"].items()},
            }
        )
    pd.DataFrame(rows).to_csv(out / "legacy_main_table.csv", index=False)
    log.info("Phase 1 legacy rescoring written to %s", out)


def job_gate_d(log: logging.Logger) -> None:
    """Report-only flag (A4): new seed-42 vs legacy seed-42 subject-mean AUROC."""
    rows = []
    for m in PHASE2:
        if m not in LEGACY:
            continue
        new = pd.read_csv(REV / "rescore" / run_name(m, 42) / "per_subject_test.csv")
        old = pd.read_csv(REV / "rescore" / LEGACY[m] / "per_subject_test.csv")
        a, b = old["window_auroc"].mean(), new["window_auroc"].mean()
        rows.append(
            {
                "model": m,
                "legacy_run": LEGACY[m],
                "new_run": run_name(m, 42),
                "legacy_auroc": a,
                "new_auroc": b,
                "abs_diff": abs(b - a),
                "flag": abs(b - a) > 0.10,
                "legacy_f1": old["event_f1"].mean(),
                "new_f1": new["event_f1"].mean(),
            }
        )
    t = pd.DataFrame(rows)
    (REV / "tables").mkdir(parents=True, exist_ok=True)
    t.to_csv(REV / "tables" / "seed42_new_vs_legacy.csv", index=False)
    flagged = t[t["flag"]]
    flag_file = REV / "state" / "flags" / "seed42_vs_legacy.json"
    if len(flagged):
        flag_file.parent.mkdir(parents=True, exist_ok=True)
        flag_file.write_text(
            json.dumps(
                {
                    "message": "REPORT-ONLY (A4): new seed-42 subject-mean AUROC differs from "
                    "legacy by > 0.10 for "
                    + ", ".join(
                        f"{r.model} ({r.legacy_auroc:.3f} -> {r.new_auroc:.3f})" for r in flagged.itertuples()
                    )
                }
            )
        )
    log.info("seed-42 new vs legacy:\n%s", t.to_string())


# ----------------------------------------------------------------------------- causal normalisation caches
def job_causal_cache(dataset: str, log: logging.Logger, n_jobs: int = 8) -> None:
    from ..data.windows import build_causal_cache

    if dataset == "siena":
        from .siena import assert_models_frozen

        assert_models_frozen(RESULTS)
    proc = CHB_PROCESSED if dataset == "chb" else SIENA_PROCESSED
    require_disk(1.05 * dir_size_gb(proc / "signals", "*.npy"))  # the cache has the size of the signals
    n = build_causal_cache(ProcessedDataset.load(proc), clip=20.0, n_jobs=n_jobs)
    log.info("causal normalisation cache (%s): %d files written", dataset, n)


# ----------------------------------------------------------------------------- Siena
def job_siena_preprocess(log: logging.Logger, n_jobs: int = 4) -> None:
    from .siena import preprocess_siena

    require_disk(0.6 * dir_size_gb(SIENA_RAW, "*.edf"))  # float32 at 256 Hz ≈ half of 512 Hz EDF
    rec = preprocess_siena(
        SIENA_RAW, SIENA_PROCESSED, RESULTS, DS["montage"]["pairs"], PP, log, n_jobs=n_jobs
    )
    log.info("Siena: %d recordings, %d usable", len(rec), int(rec["status"].isin(["ok", "cached"]).sum()))


def _model_for(cfg: dict, fdir: Path, sf: float, n_ch: int, device):
    from ..robustness.stress import load_fold_model

    return load_fold_model(fdir, cfg, n_ch, int(round(cfg["data"]["window_s"] * sf)), sf, device)


def job_siena_predict(model: str, seed: int, fold: int, gpu: str, log: logging.Logger) -> None:
    import torch

    from ..data.windows import RecordingStore
    from ..gpu import pin_gpu
    from ..training.train import data_options, predict, save_predictions
    from .siena import assert_models_frozen

    assert_models_frozen(RESULTS)  # gate f
    d_ = pin_gpu(gpu)
    dev = torch.device(d_ if (d_ == "cpu" or torch.cuda.is_available()) else "cpu")
    run = run_name(model, seed)
    cfg = load_run_config(MODELS[model].config, seed)
    d, ev = cfg["data"], cfg["eval"]
    opt = data_options(d)
    ds = ProcessedDataset.load(SIENA_PROCESSED)
    store = RecordingStore(ds, ds.subjects, clip=d["clip"], normalisation=opt["normalisation"])
    first = store.recordings[0]
    net = _model_for(cfg, fold_dir(run, fold), first.sfreq, first.x.shape[0], dev)
    amp = cfg["optim"].get("amp") == "bf16" and dev.type == "cuda"
    preds = predict(
        net,
        store,
        list(range(len(store.recordings))),
        d["window_s"],
        ev["test_step_s"],
        d["label_overlap"],
        dev,
        ev["batch_size"],
        amp,
        opt["context_s"],
        opt["align"],
    )
    if not preds or any(len(p.probs) == 0 for p in preds):
        raise MissingOutputError(f"{run} fold {fold}: a Siena recording produced no predictions")
    out = REV / "siena" / "pred" / run / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)
    save_predictions(out / "predictions_test.npz", preds)
    log.info("Siena predictions %s fold %d: %d recordings", run, fold, len(preds))


def job_siena_rescore(
    model: str, seed: int, log: logging.Logger, seizures: pd.DataFrame | None = None, root: Path | None = None
) -> None:
    """A2: each fold model with its own threshold; per-subject means over fold models (primary);
    the 5-model probability ensemble with the median threshold (secondary, descriptive).
    `seizures` / `root` (G1, prereg v1.5): relabel with another seizure table and write under `root`;
    the saved predictions are always read from results/revision/siena/pred."""
    from dataclasses import replace

    from ..evaluation.calibration import load_split
    from ..evaluation.metrics import restrict_to_evaluable
    from ..training.train import event_config
    from .rescore import pooled_from_subjects, subject_rows
    from .szcore import szcore_run

    run = run_name(model, seed)
    cfg = load_run_config(MODELS[model].config, seed)
    ecfg, from_s = event_config(cfg), evaluable_from(cfg)
    sz, dur = catalogue(SIENA_PROCESSED)
    changed: set[str] = set()
    if seizures is not None:

        def _set(t: pd.DataFrame) -> set:
            return {
                (str(f), float(a), float(b))
                for f, a, b in zip(t["file"], t["start_s"], t["end_s"], strict=True)
            }

        changed = {t[0] for t in _set(sz) ^ _set(seizures)}
        sz = seizures
    thr = load_thresholds()[run]
    out = (root if root is not None else REV / "siena") / "rescore" / run
    out.mkdir(parents=True, exist_ok=True)
    rows, pooled, sz_pooled, preds_by_fold = [], [], [], {}
    for k in FOLDS:
        p = load_split(REV / "siena" / "pred" / run / f"fold_{k}", "test", sz, cfg["data"]["window_s"], dur)
        if seizures is not None:  # G1: window labels follow the corrected seizure table too
            from ..data.windows import window_labels

            w, ov = cfg["data"]["window_s"], cfg["data"]["label_overlap"]
            relab = [replace(r, labels=window_labels(r.starts_s, w, r.seizures, ov)) for r in p]
            for r0, r1 in zip(p, relab, strict=True):  # unchanged files must keep their saved labels exactly
                if r0.file not in changed and not np.array_equal(r0.labels, r1.labels):
                    raise MissingOutputError(f"G1: relabelling changed {r0.file}, which has no correction")
            p = relab
        preds_by_fold[k] = p
        recs = restrict_to_evaluable(p, from_s)
        r = subject_rows(recs, thr[k], ecfg, k)
        rows += r
        pooled.append({"fold": k, **pooled_from_subjects(pd.DataFrame(r))})
        s = szcore_run([p], {k: thr[k]}, [k], ecfg, crop_from_s=from_s)
        if s is not None:
            sz_pooled.append({"fold": k, **s["pooled"]})
            s["per_subject"].assign(fold=k).to_csv(out / f"szcore_per_subject_fold{k}.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(out / "per_subject_by_fold.csv", index=False)
    num = [c for c in t.columns if c not in ("subject", "fold") and pd.api.types.is_numeric_dtype(t[c])]
    t.groupby("subject")[num].mean().reset_index().to_csv(
        out / "per_subject_mean_over_folds.csv", index=False
    )
    pd.DataFrame(pooled).to_csv(out / "pooled_by_fold.csv", index=False)
    if sz_pooled:
        pd.DataFrame(sz_pooled).to_csv(out / "szcore_pooled_by_fold.csv", index=False)

    # secondary: probability ensemble (identical windows in every fold model) + median threshold
    base = preds_by_fold[FOLDS[0]]
    if any(
        len(preds_by_fold[k]) != len(base)
        or any(len(a.probs) != len(b.probs) for a, b in zip(preds_by_fold[k], base, strict=True))
        for k in FOLDS
    ):
        raise MissingOutputError(f"{run}: Siena fold predictions do not cover identical windows")
    ens = []
    for i, r0 in enumerate(base):
        probs = np.mean([preds_by_fold[k][i].probs for k in FOLDS], axis=0)
        ens.append(replace(r0, probs=probs.astype(np.float32)))
    med = float(np.median([thr[k] for k in FOLDS]))
    e = pd.DataFrame(subject_rows(restrict_to_evaluable(ens, from_s), med, ecfg, -1))
    e.to_csv(out / "ensemble_per_subject.csv", index=False)
    (out / "ensemble_pooled.json").write_text(
        json.dumps({"median_threshold": med, **pooled_from_subjects(e)}, indent=1, default=float)
    )
    log.info("Siena rescoring %s: mean event F1 over folds %.3f", run, t["event_f1"].mean())


# ----------------------------------------------------------------------------- stress / IG
def job_stress(model: str, seed: int, fold: int, gpu: str, dataset: str, log: logging.Logger) -> None:
    from ..gpu import pin_gpu
    from ..robustness.stress import run_stress_fold

    device = pin_gpu(gpu)
    run = run_name(model, seed)
    cfg = load_run_config(MODELS[model].config, seed)
    st = load_config(STRESS_CFG)
    thr = load_thresholds()[run][fold]
    require_disk(1)
    if dataset == "siena":
        from .siena import assert_models_frozen

        assert_models_frozen(RESULTS)
        subjects = ProcessedDataset.load(SIENA_PROCESSED).subjects
        out = REV / "siena" / "stress" / run / f"fold_{fold}"
        run_stress_fold(
            cfg, st, fold_dir(run, fold), SIENA_PROCESSED, out, device, log, subjects=subjects, threshold=thr
        )
    else:
        out = RESULTS / "runs" / run / "stress" / f"fold_{fold}"
        subjects = None  # the fold's test subjects
        if os.environ.get(SMOKE_ENV) == "1":  # synthetic CPU smoke test only: one subject per fold
            subjects = json.loads((fold_dir(run, fold) / "config.json").read_text())["fold"]["test"][:1]
        run_stress_fold(
            cfg, st, fold_dir(run, fold), CHB_PROCESSED, out, device, log, subjects=subjects, threshold=thr
        )
    log.info("stress %s %s fold %d -> %s", dataset, run, fold, out)


def job_explain(run_id: str, fold: int, gpu: str, log: logging.Logger) -> None:
    from ..explain.run import explain_fold
    from ..gpu import pin_gpu

    device = pin_gpu(gpu)
    run = next(r for r in all_runs() if r["run"] == run_id)
    cfg = run_config(run)
    thr = load_thresholds()[run_id][fold]
    require_disk(1)
    explain_fold(
        cfg,
        fold_dir(run_id, fold),
        CHB_PROCESSED,
        RESULTS / "runs" / run_id / "explain" / f"fold_{fold}",
        device,
        log,
        steps=None,
        threshold=thr,
        # prereg: up to 2000 windows per group; the synthetic CPU smoke test only checks the plumbing
        **(  # prereg: all ictal windows, <= 2000 per other group, ladder 32..256; the CPU smoke test is tiny
            {"max_per_group": 8, "max_ictal": 8, "ladder": (4, 8), "calibration_windows": 8}
            if os.environ.get(SMOKE_ENV) == "1"
            else {}
        ),
    )


# ----------------------------------------------------------------------------- F5 (hard subjects)
def preictal_ok(
    onset: float,
    file_dur: float,
    seizures: list[tuple[float, float]],
    pre_s: float = 60.0,
    gap_s: float = 10.0,
    post_s: float = 60.0,
) -> bool:
    """A3: [onset − 70 s, onset − 10 s) inside the file and free of any seizure or 60 s post-ictal period."""
    a, b = onset - pre_s - gap_s, onset - gap_s
    if a < 0 or b > file_dur:
        return False
    return all(not (a < e + post_s and s < b) for s, e in seizures)


def band_log_power(x: np.ndarray, sf: float, lo: float = 0.5, hi: float = 8.0) -> float:
    from scipy import signal

    f, p = signal.welch(x, fs=sf, nperseg=min(x.shape[-1], int(2 * sf)), axis=-1)
    band = (f >= lo) & (f <= hi)
    return float(np.log10(np.mean(np.trapezoid(p[:, band], f[band], axis=-1)) + 1e-12))


def job_f5(log: logging.Logger) -> None:
    from .stats import cluster_bootstrap_diff

    ds = ProcessedDataset.load(CHB_PROCESSED)
    durations = dict(zip(ds.recordings["file"], ds.recordings["duration_s"].astype(float), strict=True))
    # detection status per seizure, seed-averaged per Phase 2 model
    det = []
    for m in PHASE2:
        for s in SEEDS:
            t = pd.read_csv(REV / "rescore" / run_name(m, s) / "per_seizure_test.csv")
            det.append(t.assign(model=m, seed=s))
    det = pd.concat(det, ignore_index=True)
    det["key"] = det["file"] + "@" + det["onset_s"].round(3).astype(str)
    by_model = det.groupby(["key", "model"])["detected"].mean().unstack("model")
    missed_all = (by_model[list(PHASE2)] == 0).all(axis=1)

    rows = []
    for f, g in ds.seizures.groupby("file"):
        szs = list(zip(g["start_s"].astype(float), g["end_s"].astype(float), strict=True))
        x = ds.signal(f)
        sf = ds.sfreq(f)
        for s, e in szs:
            key = f"{f}@{round(s, 3)}"
            subj = g["subject"].iloc[0]
            ok = preictal_ok(s, durations[f], szs)
            row = {
                "subject": subj,
                "file": f,
                "onset_s": s,
                "offset_s": e,
                "included": ok,
                "missed_by_all_phase2": bool(missed_all.get(key, False)),
                "in_detection_table": key in missed_all,
            }
            if ok:
                pre = np.asarray(x[:, int((s - 70) * sf) : int((s - 10) * sf)], float)
                ict = np.asarray(x[:, int(s * sf) : int(min(s + 30, e) * sf)], float)
                row["log_power_pre"] = band_log_power(pre, sf)
                row["log_power_ictal"] = band_log_power(ict, sf)
                row["delta_log_power"] = row["log_power_ictal"] - row["log_power_pre"]
            rows.append(row)
    t = pd.DataFrame(rows)
    out = REV / "f5"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "per_seizure.csv", index=False)
    inc = t[t["included"] & t["in_detection_table"]]
    res = cluster_bootstrap_diff(inc["delta_log_power"], inc["missed_by_all_phase2"], inc["subject"])
    excl = (
        t.groupby("subject")
        .agg(
            seizures=("onset_s", "size"),
            excluded=("included", lambda v: int((~v).sum())),
            missed_by_all=("missed_by_all_phase2", "sum"),
        )
        .reset_index()
    )
    excl.to_csv(out / "exclusions_per_subject.csv", index=False)
    res["ci_excludes_zero"] = bool(res["ci_low"] > 0 or res["ci_high"] < 0)
    (out / "f5_result.json").write_text(json.dumps(res, indent=1, default=float))
    log.info("F5: %s", res)
