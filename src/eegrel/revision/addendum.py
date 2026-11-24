"""Post-run addendum D1–D7 (prereg v1.3 §11a): checks of the frozen `paper-v1` results.

The addendum READS the outputs of the `paper-v1` pipeline and never rewrites them. Everything it
writes goes under `results/revision/addendum/`. Gates:
    h  a frozen paper-v1 output the addendum reads differs from the returned package
    i  the legacy checkpoints do not reproduce their legacy predictions (D3)

Steps (called by scripts/revision_job.py):
    verify-frozen                gate h
    legacy-repro  --model --fold D3, GPU
    replicate-score --model --rep D4 thresholds on the frozen grid + scoring (training: 07_train)
    claim-checks                 D1 + D2 (post-hoc mean-sign appendix)
    near-seizure-auprc           D5
    f5-sensitivity               D6
    training-curves              D7
    addendum-report              all tables -> report_addendum.md + decisions.json
    addendum-package             tar.gz + .sha256
"""

from __future__ import annotations

import hashlib
import json
import logging
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_run_config
from .jobs import (
    CHB_PROCESSED,
    DS,
    RESULTS,
    REV,
    SIENA_PROCESSED,
    MissingOutputError,
    catalogue,
    fold_dir,
    run_name,
)
from .runs import F1, FOLDS, LEGACY, LEGACY_CONFIGS, MODELS, S1, SEEDS

ADD = REV / "addendum"
TABLES = ADD / "tables"
PACKAGE = RESULTS / "revision_package.tar.gz"
# the package returned from the server and checked on 2026-11-09 (prereg §11a)
PAPER_V1_PACKAGE_SHA = "b165cbd7e791a7cd9161ed74127a06b36008b7482bd91ead9e2cb0c1b0403fd9"
REPRO_TOL = 1e-4  # D3: max |Δp| per window
REPLICATES = (("ctxtf_aug", 1), ("ctxtf_aug", 2), ("cnn1d_aug", 1))  # D4
D4_LEGACY_GAP = 0.5266 - 0.4702  # ctxtf_aug legacy vs new seed-42 subject-mean F1
D5_MODELS = ("ctxtf_aug", "cnn1d_aug", "ctxtf_4s")
D5_COMPARISONS = (("C1", "ctxtf_aug", "cnn1d_aug"), ("C3", "ctxtf_aug", "ctxtf_4s"))
D5_MARGIN_S = 28.0  # 60 s centred input = [start-28, start+32)
D5_MARGIN_DESCRIPTIVE_S = 120.0
SIENA_REQUIRED = {"C1", "C3", "C6"}  # prereg §7 (+ the F4 between-model C1 pair)

# frozen inputs the addendum reads (prefixes of package members; logs and progress files excluded)
READ_PREFIXES = (
    "results/revision/rescore/",
    "results/revision/siena/rescore/",
    "results/revision/siena/stress/",
    "results/revision/tables/",
    "results/revision/f5/",
    "results/revision/thresholds.json",
    "results/revision/artefacts_sha256.csv",
    "results/runs/",
)


class FrozenOutputError(RuntimeError):
    """Gate h: a paper-v1 output read by the addendum is not the one in the returned package."""


class ReproductionError(RuntimeError):
    """Gate i (D3): legacy checkpoints do not reproduce their legacy predictions."""


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def replicate_run(model: str, rep: int) -> str:
    return f"{run_name(model, 42)}r{rep}"


def _write(t: pd.DataFrame, name: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / name, index=False)
    return TABLES / name


# ----------------------------------------------------------------------------- gate h
def large_inputs() -> list[Path]:
    """Large paper-v1 files read by the addendum (checked against artefacts_sha256.csv)."""
    out = []
    for run in LEGACY.values():
        for k in FOLDS:
            out += [fold_dir(run, k) / "model.pt", fold_dir(run, k) / "predictions_test.npz"]
    for m in D5_MODELS:
        for s in SEEDS:
            for k in FOLDS:
                out.append(fold_dir(run_name(m, s), k) / "predictions_test.npz")
                out.append(REV / "siena" / "pred" / run_name(m, s) / f"fold_{k}" / "predictions_test.npz")
    for m in {m for m, _ in REPLICATES}:
        for k in FOLDS:
            out.append(fold_dir(run_name(m, 42), k) / "predictions_test.npz")
    return sorted(set(out))


def verify_frozen(
    log: logging.Logger,
    package: Path = PACKAGE,
    expected: str = PAPER_V1_PACKAGE_SHA,
    root: Path = PROJECT_ROOT,
) -> dict:
    """Gate h. The package must be the returned one; every small file the addendum reads must be
    byte-identical to its package member; every large one must match artefacts_sha256.csv."""
    if not package.exists():
        raise FrozenOutputError(f"gate h: {package} is missing")
    got = sha256_path(package)
    if got != expected:
        raise FrozenOutputError(f"gate h: package SHA-256 {got} != expected {expected}")
    small_bad, n_small = [], 0
    with tarfile.open(package, "r:gz") as tar:
        art = None
        for mem in tar.getmembers():
            if not mem.isfile() or not mem.name.startswith(READ_PREFIXES):
                continue
            data = tar.extractfile(mem).read()
            if mem.name.endswith("artefacts_sha256.csv"):
                art = data
            n_small += 1
            disk = root / mem.name
            if not disk.exists() or disk.read_bytes() != data:
                small_bad.append(mem.name)
    if art is None:
        raise FrozenOutputError("gate h: artefacts_sha256.csv not in the package")
    import io

    listed = pd.read_csv(io.BytesIO(art)).set_index("path")["sha256"].to_dict()
    large_bad, n_large = [], 0
    for p in large_inputs():
        rel = str(p.relative_to(root)) if p.is_absolute() else str(p)
        if rel not in listed:
            large_bad.append(f"{rel} (not listed)")
            continue
        n_large += 1
        if not (root / rel).exists() or sha256_path(root / rel) != listed[rel]:
            large_bad.append(rel)
    res = {
        "package_sha256": got,
        "small_checked": n_small,
        "large_checked": n_large,
        "small_mismatch": small_bad,
        "large_mismatch": large_bad,
    }
    ADD.mkdir(parents=True, exist_ok=True)
    (ADD / "frozen_check.json").write_text(json.dumps(res, indent=1))
    if small_bad or large_bad:
        raise FrozenOutputError(
            f"gate h: {len(small_bad)} small and {len(large_bad)} large paper-v1 outputs differ "
            f"(first: {(small_bad + large_bad)[:3]})"
        )
    log.info("gate h passed: package %s, %d small + %d large inputs identical", got[:12], n_small, n_large)
    return res


def job_verify_frozen(log: logging.Logger) -> dict:
    """Gate h as a pipeline step. The expected SHA is the returned paper-v1 package; only the
    synthetic smoke test (EEGREL_SMOKE=1, refused for real runs) checks its own package instead."""
    import os

    from ..config import SMOKE_ENV

    smoke = os.environ.get(SMOKE_ENV) == "1"
    expected = sha256_path(PACKAGE) if smoke and PACKAGE.exists() else PAPER_V1_PACKAGE_SHA
    if smoke:
        log.warning("SMOKE: gate h checks the local synthetic package %s", expected[:12])
    return verify_frozen(log, PACKAGE, expected)


# ----------------------------------------------------------------------------- D3 legacy reproduction
def compare_predictions(old: dict, new: dict) -> dict:
    """old/new: file -> (starts_s, probs). Same files and starts are required."""
    if set(old) != set(new):
        return {"same_windows": False, "files_old": len(old), "files_new": len(new)}
    n, worst, ndiff = 0, 0.0, 0
    for f in old:
        so, po = old[f]
        sn, pn = new[f]
        if len(so) != len(sn) or not np.array_equal(np.round(so, 3), np.round(sn, 3)):
            return {"same_windows": False, "file": f}
        d = np.abs(po.astype(np.float64) - pn.astype(np.float64))
        n += len(d)
        ndiff += int((d > 0).sum())
        worst = max(worst, float(d.max()) if len(d) else 0.0)
    return {"same_windows": True, "n_windows": n, "max_abs_dp": worst, "n_windows_differing": ndiff}


def _npz_by_file(path: Path) -> dict:
    z = np.load(path)
    cut = np.cumsum(z["lengths"])[:-1]
    return {
        str(f): (s, p)
        for f, s, p in zip(z["files"], np.split(z["starts_s"], cut), np.split(z["probs"], cut), strict=True)
    }


def job_legacy_repro(model: str, fold: int, gpu: str, log: logging.Logger, tol: float = REPRO_TOL) -> dict:
    import torch

    from ..data.processed import ProcessedDataset
    from ..data.windows import RecordingStore
    from ..evaluation.metrics import auroc
    from ..gpu import pin_gpu
    from ..robustness.stress import load_fold_model
    from ..training.train import data_options, predict

    run = LEGACY[model]
    fd = fold_dir(run, fold)
    stored = json.loads((fd / "config.json").read_text())
    cfg, fold_def = stored["config"], stored["fold"]
    current = load_run_config(LEGACY_CONFIGS[model])
    keys = ("data", "model", "eval", "optim")
    config_same = all(
        json.dumps(cfg.get(k), sort_keys=True, default=str)
        == json.dumps(current.get(k), sort_keys=True, default=str)
        for k in keys
    )
    d_ = pin_gpu(gpu)
    dev = torch.device(d_ if (d_ == "cpu" or torch.cuda.is_available()) else "cpu")
    d, ev = cfg["data"], cfg["eval"]
    opt = data_options(d)
    ds = ProcessedDataset.load(CHB_PROCESSED)
    store = RecordingStore(ds, list(fold_def["test"]), clip=d["clip"], normalisation=opt["normalisation"])
    first = store.recordings[0]
    net = load_fold_model(
        fd, cfg, first.x.shape[0], int(round(d["window_s"] * first.sfreq)), first.sfreq, dev
    )
    amp = cfg.get("optim", {}).get("amp") == "bf16" and dev.type == "cuda"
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
    new = {p.file: (p.starts_s.astype(np.float32), p.probs) for p in preds}
    old = _npz_by_file(fd / "predictions_test.npz")
    res = {
        "model": model,
        "run": run,
        "fold": fold,
        "device": str(dev),
        "amp": bool(amp),
        "config_identical_to_current_yaml": bool(config_same),
        **compare_predictions(old, new),
    }
    if res["same_windows"]:
        zo = np.load(fd / "predictions_test.npz")
        y = zo["labels"].astype(int)
        po = zo["probs"]
        pn = np.concatenate([new[str(f)][1] for f in zo["files"]])
        res["auroc_legacy"], res["auroc_new"] = auroc(y, po), auroc(y, pn)
    res["pass"] = bool(res["same_windows"] and res["max_abs_dp"] <= tol)
    out = ADD / "d3"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model}_fold{fold}.json").write_text(json.dumps(res, indent=1, default=float))
    log.info("D3 %s fold %d: %s", model, fold, res)
    if not res["pass"]:
        raise ReproductionError(f"gate i: {run} fold {fold} does not reproduce its legacy predictions: {res}")
    return res


# ----------------------------------------------------------------------------- D4 replicates
def job_replicate_score(model: str, rep: int, log: logging.Logger) -> dict:
    from ..training.train import event_config
    from .grids import boundary_hits
    from .rescore import EventEvaluator, load_run, rescore_run

    run = replicate_run(model, rep)
    cfg = load_run_config(MODELS[model].config, 42, rep)
    sz, dur = catalogue(CHB_PROCESSED)
    folds = load_run(RESULTS / "runs" / run, sz, dur, cfg["data"]["window_s"])
    if len(folds) != len(FOLDS):
        raise MissingOutputError(f"{run}: {len(folds)} folds with predictions (missing predictions)")
    grid = np.asarray(json.loads((REV / "thresholds.json").read_text())["grid"], float)
    ecfg = event_config(cfg)
    thr = {f.fold: float(EventEvaluator(f.val, ecfg).select(grid)) for f in folds}
    out = ADD / "d4" / run
    summary = rescore_run(folds, thr, ecfg, out, 0.0)
    hits = boundary_hits(list(thr.values()), grid)
    (out / "thresholds.json").write_text(json.dumps({"thresholds": thr, "boundary_hits": hits}, indent=1))
    log.info(
        "D4 %s: thresholds %s, boundary hits %s, pooled F1 %.4f",
        run,
        thr,
        hits,
        summary["pooled"]["event_f1"],
    )
    return summary


def replicate_table() -> pd.DataFrame:
    rows = []
    for model in sorted({m for m, _ in REPLICATES}):
        reps = [r for m, r in REPLICATES if m == model]
        variants = [
            ("legacy", REV / "rescore" / LEGACY[model]),
            ("s42", REV / "rescore" / run_name(model, 42)),
        ]
        variants += [(f"r{r}", ADD / "d4" / replicate_run(model, r)) for r in reps]
        for name, d in variants:
            t = pd.read_csv(d / "per_subject_test.csv")
            row = {
                "model": model,
                "variant": name,
                "subjmean_event_f1": t["event_f1"].mean(),
                "subjmean_window_auroc": t["window_auroc"].mean(),
                "subjmean_window_auprc": t["window_auprc"].mean(),
            }
            if name.startswith("r"):
                rr = replicate_run(model, int(name[1:]))
                a = [_npz_by_file(fold_dir(run_name(model, 42), k) / "predictions_test.npz") for k in FOLDS]
                b = [_npz_by_file(fold_dir(rr, k) / "predictions_test.npz") for k in FOLDS]
                pa = np.concatenate([x[f][1] for x in a for f in sorted(x)])
                pb = np.concatenate([x[f][1] for x in b for f in sorted(x)])
                row["max_abs_dp_vs_s42"] = float(np.max(np.abs(pa.astype(float) - pb.astype(float))))
                row["pearson_r_vs_s42"] = float(np.corrcoef(pa, pb)[0, 1])
            rows.append(row)
    return pd.DataFrame(rows)


def d4_decision(t: pd.DataFrame, gap: float = D4_LEGACY_GAP) -> dict:
    """Prereg D4: non-determinism is a sufficient explanation if the largest same-code difference
    among {s42, r1, r2} of ctxtf_aug is at least half the legacy-vs-new gap."""
    v = t[(t["model"] == "ctxtf_aug") & t["variant"].isin(["s42", "r1", "r2"])]["subjmean_event_f1"]
    spread = float(v.max() - v.min()) if len(v) else float("nan")
    return {
        "same_code_spread_f1": spread,
        "legacy_gap_f1": gap,
        "threshold": gap / 2,
        "nondeterminism_sufficient": bool(spread >= gap / 2),
    }


# ----------------------------------------------------------------------------- D1 / D2 claim checks
def _per_subject(run: str, source: str = "chb") -> pd.DataFrame:
    from .analysis import per_subject

    return per_subject(run, source)


def _seed_avg(model: str, source: str = "chb") -> pd.DataFrame:
    from .analysis import seed_avg

    return seed_avg(model, source)


def _stress_by_seed(model: str, seed: int, source: str) -> pd.DataFrame:
    from .analysis import stress_deltas

    r = run_name(model, seed)
    root = (RESULTS / "runs" / r / "stress") if source == "chb" else (REV / "siena" / "stress" / r)
    d = stress_deltas(r, root)
    return d.groupby(["condition", "subject"])[["d_auroc", "d_sensitivity"]].mean()


def _sign(v: float) -> int:
    return 0 if (v == 0 or np.isnan(v)) else int(np.sign(v))


def _seed_cols(diffs: list[pd.Series]) -> dict:
    med = [float(np.median(d.dropna())) if len(d.dropna()) else np.nan for d in diffs]
    mean = [float(np.mean(d.dropna())) if len(d.dropna()) else np.nan for d in diffs]
    out = {}
    for s, m, mu in zip(SEEDS, med, mean, strict=True):
        out[f"s{s}_median"], out[f"s{s}_mean"] = m, mu
    out["holds_median"] = bool(len({_sign(m) for m in med}) == 1 and _sign(med[0]) != 0)
    out["holds_mean_posthoc"] = bool(len({_sign(m) for m in mean}) == 1 and _sign(mean[0]) != 0)
    return out


def _pair_diff(a: pd.Series, b: pd.Series) -> pd.Series:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return j["b"] - j["a"]


def claim_checks() -> pd.DataFrame:
    """D1 (+ D2 columns): one row per Holm-significant result of F1, F2, F4; all of F1."""
    t1 = pd.read_csv(REV / "tables" / "F1_primary.csv")
    t2 = pd.read_csv(REV / "tables" / "F2_secondary.csv")
    t4 = pd.read_csv(REV / "tables" / "F4_within_model.csv")
    t4b = pd.read_csv(REV / "tables" / "F4_between.csv")
    comps = {cid: (b, a) for cid, b, a in (*F1, S1)}
    rows = []

    def chb_seed(b: str, a: str, metric: str) -> list[pd.Series]:
        return [
            _pair_diff(_per_subject(run_name(a, s))[metric], _per_subject(run_name(b, s))[metric])
            for s in SEEDS
        ]

    def siena(b: str, a: str, metric: str) -> float:
        try:
            d = _pair_diff(_seed_avg(a, "siena")[metric], _seed_avg(b, "siena")[metric])
        except (KeyError, FileNotFoundError):
            return float("nan")
        return float(np.median(d)) if len(d) else float("nan")

    for fam, tab, metric_col in (("F1", t1, None), ("F2", t2, "metric")):
        for r in tab.itertuples():
            if fam == "F2" and not r.significant_holm:
                continue
            metric = "event_f1" if metric_col is None else getattr(r, metric_col)
            b, a = comps[r.id]
            sm = siena(b, a, metric)
            rows.append(
                {
                    "family": fam,
                    "id": r.id,
                    "comparison": f"{b} - {a}",
                    "condition": "",
                    "metric": metric,
                    "median_diff": r.median_diff,
                    "p_holm": r.p_holm,
                    "holm_significant": bool(r.significant_holm),
                    **_seed_cols(chb_seed(b, a, metric)),
                    "siena_median": sm,
                    "siena_required": r.id in SIENA_REQUIRED,
                }
            )
    for r in t4[t4["significant_holm"]].itertuples():
        per = [_stress_by_seed(r.model, s, "chb").xs(r.condition, level="condition")[r.metric] for s in SEEDS]
        sie = pd.concat(
            [
                _stress_by_seed(r.model, s, "siena").xs(r.condition, level="condition")[r.metric]
                for s in SEEDS
            ],
            axis=1,
        ).mean(axis=1)
        rows.append(
            {
                "family": "F4-within",
                "id": r.model,
                "comparison": f"{r.model} vs clean",
                "condition": r.condition,
                "metric": r.metric,
                "median_diff": r.median_diff,
                "p_holm": r.p_holm,
                "holm_significant": True,
                **_seed_cols(per),
                "siena_median": float(np.median(sie.dropna())),
                "siena_required": False,
            }
        )
    for r in t4b[t4b["significant_holm"]].itertuples():
        per = [
            _pair_diff(
                _stress_by_seed(r.A, s, "chb").xs(r.condition, level="condition")[r.metric],
                _stress_by_seed(r.B, s, "chb").xs(r.condition, level="condition")[r.metric],
            )
            for s in SEEDS
        ]

        def sv(m: str, r=r) -> pd.Series:
            return pd.concat(
                [_stress_by_seed(m, s, "siena").xs(r.condition, level="condition")[r.metric] for s in SEEDS],
                axis=1,
            ).mean(axis=1)

        d = _pair_diff(sv(r.A), sv(r.B))
        rows.append(
            {
                "family": "F4-between",
                "id": "C1 pair",
                "comparison": f"{r.B} - {r.A}",
                "condition": r.condition,
                "metric": r.metric,
                "median_diff": r.median_diff,
                "p_holm": r.p_holm,
                "holm_significant": True,
                **_seed_cols(per),
                "siena_median": float(np.median(d)) if len(d) else np.nan,
                "siena_required": True,
            }
        )
    t = pd.DataFrame(rows)
    ref = np.where(t["median_diff"] != 0, np.sign(t["median_diff"]), np.sign(t["s42_mean"]))
    t["siena_same_sign"] = [
        bool(_sign(s) == int(r) and int(r) != 0) for s, r in zip(t["siena_median"], ref, strict=True)
    ]
    t["claim"] = t["holm_significant"] & t["holds_median"] & (t["siena_same_sign"] | ~t["siena_required"])
    t["status"] = np.where(
        t["claim"], "claim", np.where(t["holm_significant"], "exploratory", "not significant")
    )
    return t


def f5_claim_row() -> dict:
    r = json.loads((REV / "f5" / "f5_result.json").read_text())
    return {
        "family": "F5",
        "id": "F5",
        "comparison": "missed by all - others",
        "metric": "delta_log_power",
        "median_diff": r["diff"],
        "ci_low": r["ci_low"],
        "ci_high": r["ci_high"],
        "claim": bool(r["ci_excludes_zero"]),
        "status": "claim" if r["ci_excludes_zero"] else "not significant",
    }


def job_claim_checks(log: logging.Logger) -> None:
    t = claim_checks()
    _write(t.drop(columns=["holds_mean_posthoc"]), "d1_claim_checks.csv")
    post = t[
        [
            "family",
            "id",
            "comparison",
            "condition",
            "metric",
            "median_diff",
            "p_holm",
            *[f"s{s}_mean" for s in SEEDS],
            "holds_median",
            "holds_mean_posthoc",
        ]
    ]
    _write(
        post.assign(note="POST-HOC (prereg §11a D2): mean sign; changes no claim"), "d2_mean_rule_posthoc.csv"
    )
    claims = pd.concat([t[t["status"] == "claim"], pd.DataFrame([f5_claim_row()])], ignore_index=True)
    _write(claims, "d1_claims.csv")
    log.info("D1: %d rows, %d claims (incl. F5)", len(t), len(claims))


# ----------------------------------------------------------------------------- D5 near-seizure AUPRC
def near_seizure_mask(
    starts_s: np.ndarray, labels: np.ndarray, seizures, margin_s: float, win_s: float = 4.0
) -> np.ndarray:
    """True = KEEP. A non-ictal window is dropped if [start - margin, start + win + margin) overlaps
    a seizure; ictal windows are always kept (prereg §11a D5)."""
    keep = np.ones(len(starts_s), bool)
    lo, hi = starts_s - margin_s, starts_s + win_s + margin_s
    for on, off in seizures:
        keep &= ~((lo < off) & (hi > on)) | (labels == 1)
    return keep


def subject_auprc(recs, margin_s: float | None) -> dict[str, float]:
    from ..evaluation.metrics import auprc

    by: dict[str, list] = {}
    for r in recs:
        if margin_s is None:
            k = np.ones(len(r.probs), bool)
        else:
            k = near_seizure_mask(np.asarray(r.starts_s), np.asarray(r.labels), r.seizures, margin_s)
        by.setdefault(r.subject, []).append((r.labels[k], r.probs[k]))
    out = {}
    for s, parts in by.items():
        y = np.concatenate([p[0] for p in parts]).astype(int)
        p = np.concatenate([p[1] for p in parts])
        out[s] = auprc(y, p) if y.sum() > 0 else np.nan
    return out


def _starts_key(recs) -> dict:
    return {r.file: np.round(np.asarray(r.starts_s), 3) for r in recs}


def d5_per_subject(margin_s: float, source: str = "chb") -> pd.DataFrame:
    from ..evaluation.calibration import load_split

    processed = CHB_PROCESSED if source == "chb" else SIENA_PROCESSED
    sz, dur = catalogue(processed)
    rows, ref_starts = [], {}
    for m in D5_MODELS:
        cfg = load_run_config(MODELS[m].config, 42)
        for s in SEEDS:
            run = run_name(m, s)
            per_fold = []
            for k in FOLDS:
                fd = fold_dir(run, k) if source == "chb" else REV / "siena" / "pred" / run / f"fold_{k}"
                recs = load_split(fd, "test", sz, cfg["data"]["window_s"], dur)
                key = (source, k) if source == "chb" else (source, "all")
                st = _starts_key(recs)
                if key in ref_starts:
                    a = ref_starts[key]
                    if set(a) != set(st) or any(not np.array_equal(a[f], st[f]) for f in a):
                        raise MissingOutputError(f"D5: window sets differ between models ({run} fold {k})")
                else:
                    ref_starts[key] = st
                per_fold.append(pd.Series(subject_auprc(recs, margin_s)))
            v = pd.concat(per_fold, axis=1).mean(axis=1) if source != "chb" else pd.concat(per_fold)
            rows += [{"model": m, "seed": s, "subject": subj, "auprc": float(x)} for subj, x in v.items()]
    return pd.DataFrame(rows)


def d5_table(per: pd.DataFrame, source: str) -> pd.DataFrame:
    from .stats import compare, family_table

    avg = per.groupby(["model", "subject"])["auprc"].mean().unstack("model")
    rows = [
        {
            "id": cid,
            "B": b,
            "A": a,
            "metric": "window_auprc_no_near_seizure",
            "source": source,
            **compare(avg[a], avg[b]),
        }
        for cid, b, a in D5_COMPARISONS
    ]
    return family_table(rows)


def job_near_seizure_auprc(log: logging.Logger) -> None:
    out = []
    for margin, label in ((D5_MARGIN_S, "primary"), (D5_MARGIN_DESCRIPTIVE_S, "descriptive")):
        for source in ("chb", "siena"):
            per = d5_per_subject(margin, source)
            _write(per.assign(margin_s=margin), f"d5_per_subject_{source}_{int(margin)}s.csv")
            out.append(d5_table(per, source).assign(margin_s=margin, role=label))
    t = pd.concat(out, ignore_index=True)
    _write(t, "d5_auprc_near_seizure.csv")
    log.info("D5:\n%s", t[["id", "source", "margin_s", "median_diff", "wilcoxon_p", "p_holm"]].to_string())


def d5_decision(t: pd.DataFrame) -> dict:
    """A claim keeps its wording only if Holm-significant on CHB-MIT at the primary margin, same sign."""
    prim = t[(t["source"] == "chb") & (t["role"] == "primary")].set_index("id")
    f2 = pd.read_csv(REV / "tables" / "F2_secondary.csv")
    f2 = f2[f2["metric"] == "window_auprc"].set_index("id")
    out = {}
    for cid in prim.index:
        same = np.sign(prim.loc[cid, "median_diff"]) == np.sign(f2.loc[cid, "median_diff"])
        out[cid] = {
            "holm_p": float(prim.loc[cid, "p_holm"]),
            "median_diff": float(prim.loc[cid, "median_diff"]),
            "keeps_wording": bool(prim.loc[cid, "significant_holm"] and same),
        }
    return out


# ----------------------------------------------------------------------------- D6 F5 without chb12
def job_f5_sensitivity(log: logging.Logger) -> dict:
    from .stats import cluster_bootstrap_diff

    t = pd.read_csv(REV / "f5" / "per_seizure.csv")
    inc = t[t["included"] & t["in_detection_table"]]
    wo = inc[inc["subject"] != "chb12"]
    res = cluster_bootstrap_diff(wo["delta_log_power"], wo["missed_by_all_phase2"], wo["subject"])
    res["ci_excludes_zero"] = bool(res["ci_low"] > 0 or res["ci_high"] < 0)
    loso = []
    for s in sorted(inc["subject"].unique()):
        g = inc[inc["subject"] != s]
        a = g.loc[g["missed_by_all_phase2"], "delta_log_power"].mean()
        b = g.loc[~g["missed_by_all_phase2"], "delta_log_power"].mean()
        loso.append({"left_out": s, "diff": float(a - b)})
    lt = pd.DataFrame(loso)
    _write(lt, "d6_f5_loso.csv")
    res["computable"] = bool(np.isfinite(res["ci_low"]) and np.isfinite(res["ci_high"]))
    res.update(
        {
            "loso_min": float(lt["diff"].min()),
            "loso_max": float(lt["diff"].max()),
            "claim6_restricted_to_chb12": not res["ci_excludes_zero"],
        }
    )
    ADD.mkdir(parents=True, exist_ok=True)
    (ADD / "d6_f5_without_chb12.json").write_text(json.dumps(res, indent=1, default=float))
    log.info("D6: %s", res)
    return res


# ----------------------------------------------------------------------------- D7 training curves
def job_training_curves(log: logging.Logger) -> None:
    from .jobs import all_runs

    rows, long = [], []
    for r in all_runs():
        for k in FOLDS:
            fd = fold_dir(r["run"], k)
            if not (fd / "history.csv").exists():
                continue
            h = pd.read_csv(fd / "history.csv")
            best = json.loads((fd / "metrics.json").read_text()).get("best_epoch")
            rows.append(
                {
                    "run": r["run"],
                    "model": r["model"],
                    "seed": r["seed"],
                    "legacy": r["legacy"],
                    "fold": k,
                    "best_epoch": best,
                    "epochs_run": int(h["epoch"].max()),
                    "val_auprc_best": float(h["val_auprc"].max()),
                    "val_auprc_last": float(h["val_auprc"].iloc[-1]),
                    "train_loss_first": float(h["train_loss"].iloc[0]),
                    "train_loss_last": float(h["train_loss"].iloc[-1]),
                }
            )
            long.append(h.assign(run=r["run"], model=r["model"], seed=r["seed"], fold=k))
    t = pd.DataFrame(rows)
    _write(t, "d7_training_summary.csv")
    _write(pd.concat(long, ignore_index=True), "d7_training_curves_long.csv")
    per_model = (
        t[~t["legacy"]]
        .groupby("model")
        .agg(
            folds=("fold", "size"),
            best_epoch_median=("best_epoch", "median"),
            share_best_le3=("best_epoch", lambda v: float((v <= 3).mean())),
            epochs_run_median=("epochs_run", "median"),
        )
        .reset_index()
    )
    _write(per_model, "d7_best_epoch_by_model.csv")
    log.info("D7:\n%s", per_model.to_string())


# ----------------------------------------------------------------------------- report + package
def job_addendum_report(log: logging.Logger) -> dict:
    d3 = pd.DataFrame([json.loads(p.read_text()) for p in sorted((ADD / "d3").glob("*.json"))])
    _write(d3, "d3_legacy_reproduction.csv")
    rep = replicate_table()
    _write(rep, "d4_replicates.csv")
    d5 = pd.read_csv(TABLES / "d5_auprc_near_seizure.csv")
    dec = {
        "d3_all_pass": bool(d3["pass"].all()),
        "d3_max_abs_dp": float(d3["max_abs_dp"].max()),
        "d4": d4_decision(rep),
        "d5": d5_decision(d5),
        "d6": json.loads((ADD / "d6_f5_without_chb12.json").read_text()),
        "frozen": json.loads((ADD / "frozen_check.json").read_text()),
    }
    (ADD / "decisions.json").write_text(json.dumps(dec, indent=1, default=float))
    claims = pd.read_csv(TABLES / "d1_claims.csv")
    checks = pd.read_csv(TABLES / "d1_claim_checks.csv")
    d7 = pd.read_csv(TABLES / "d7_best_epoch_by_model.csv")

    def md(t: pd.DataFrame) -> str:
        cols = list(t.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in t.itertuples(index=False):
            lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    text = "\n\n".join(
        [
            "# Addendum D1–D7 (prereg v1.3 §11a) — checks of the paper-v1 results",
            f"Gate h: package {dec['frozen']['package_sha256']}; {dec['frozen']['small_checked']} small and "
            f"{dec['frozen']['large_checked']} large inputs identical.",
            "## D3 legacy reproduction (gate i)",
            md(d3),
            "## D4 same-seed replicates",
            md(rep),
            "Decision: " + json.dumps(dec["d4"]),
            "## D1 claim checks (all Holm-significant results)",
            md(checks),
            "## Claims after D1 (claim rule + F5)",
            md(claims),
            "## D5 window AUPRC without near-seizure windows",
            md(d5),
            "Decision: " + json.dumps(dec["d5"]),
            "## D6 F5 without chb12",
            "```\n" + json.dumps(dec["d6"], indent=1, default=float) + "\n```",
            "## D7 best epochs (new runs)",
            md(d7),
            "## D2 (post hoc, appendix only)",
            "See tables/d2_mean_rule_posthoc.csv — changes no claim.",
        ]
    )
    (ADD / "report_addendum.md").write_text(text + "\n")
    log.info("addendum report written; decisions %s", {k: dec[k] for k in ("d3_all_pass", "d4", "d5")})
    return dec


def job_addendum_package(log: logging.Logger) -> Path:
    from ..provenance import git_state

    (ADD / "package_git.json").write_text(json.dumps(git_state(), indent=1))
    files = [p for p in sorted(ADD.rglob("*")) if p.is_file() and p.suffix not in (".npz", ".pt")]
    logs = DS["paths"]["logs"] / "addendum"
    files += sorted(logs.rglob("*.log")) if logs.exists() else []
    for run in (replicate_run(m, r) for m, r in REPLICATES):
        for k in FOLDS:
            for name in ("metrics.json", "history.csv", "config.json", "run_manifest.json"):
                if (fold_dir(run, k) / name).exists():
                    files.append(fold_dir(run, k) / name)
    prog = RESULTS / "addendum_progress.md"
    if prog.exists():
        files.append(prog)
    out = RESULTS / "addendum_package.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(PROJECT_ROOT)))
    digest = sha256_path(out)
    (out.parent / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    log.info(
        "addendum package: %s (%.1f MB, %d files) sha256 %s",
        out,
        out.stat().st_size / 1e6,
        len(files),
        digest,
    )
    return out


# ----------------------------------------------------------------------------- E1 (post hoc, prereg v1.4)
PAPER_V11_PACKAGE = RESULTS / "addendum_package.tar.gz"
PAPER_V11_PACKAGE_SHA = "332035223ea6e6f9ee4067bc904cba6183cc7338afa5ebd3129ea267209b413b"
E1_DIR = ADD / "e1"
E1_TOP = 0.01
E1_READ_PREFIXES = ("results/revision/addendum/d4/", "results/revision/addendum/tables/")


def check_members(package: Path, expected: str, prefixes: tuple[str, ...], root: Path = PROJECT_ROOT) -> dict:
    """Gate h for a later package: its SHA, and byte identity of the members under `prefixes`."""
    if not package.exists():
        raise FrozenOutputError(f"gate h: {package} is missing")
    got = sha256_path(package)
    if got != expected:
        raise FrozenOutputError(f"gate h: {package.name} SHA-256 {got} != expected {expected}")
    bad, n = [], 0
    with tarfile.open(package, "r:gz") as tar:
        for mem in tar.getmembers():
            if mem.isfile() and mem.name.startswith(prefixes):
                n += 1
                disk = root / mem.name
                if not disk.exists() or disk.read_bytes() != tar.extractfile(mem).read():
                    bad.append(mem.name)
    if bad:
        raise FrozenOutputError(f"gate h: {len(bad)} {package.name} members differ (first: {bad[:3]})")
    return {"package": package.name, "sha256": got, "members_checked": n}


def e1_variants(model: str) -> dict[str, tuple[Path, str]]:
    """variant -> (folder with per_seizure_test.csv, run name holding predictions_test.npz)."""
    v = {
        "legacy": (REV / "rescore" / LEGACY[model], LEGACY[model]),
        "s42": (REV / "rescore" / run_name(model, 42), run_name(model, 42)),
    }
    for m, r in REPLICATES:
        if m == model:
            v[f"r{r}"] = (ADD / "d4" / replicate_run(m, r), replicate_run(m, r))
    return v


def seizure_agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    key = ["subject", "file", "onset_s"]
    ka, kb = a.set_index(key)["detected"].astype(bool), b.set_index(key)["detected"].astype(bool)
    if set(ka.index) != set(kb.index):
        raise MissingOutputError("E1: the two runs do not score the same seizures")
    kb = kb.loc[ka.index]
    both, only_a, only_b = int((ka & kb).sum()), int((ka & ~kb).sum()), int((~ka & kb).sum())
    union = both + only_a + only_b
    return {
        "n_seizures": int(len(ka)),
        "detected_a": int(ka.sum()),
        "detected_b": int(kb.sum()),
        "both": both,
        "only_a": only_a,
        "only_b": only_b,
        "jaccard": both / union if union else float("nan"),
    }


def window_agreement(pa: np.ndarray, pb: np.ndarray, labels: np.ndarray, top: float = E1_TOP) -> dict:
    from scipy.stats import spearmanr

    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    ict, non = labels == 1, labels != 1
    qa, qb = np.quantile(pa[non], 1 - top), np.quantile(pb[non], 1 - top)
    sel = ict | (non & ((pa >= qa) | (pb >= qb)))
    return {
        "n_windows": int(len(pa)),
        "n_ictal": int(ict.sum()),
        "n_selected": int(sel.sum()),
        "spearman_ictal_plus_top1pct": float(spearmanr(pa[sel], pb[sel]).statistic),
        "spearman_ictal_only": float(spearmanr(pa[ict], pb[ict]).statistic),
        "pearson_all_windows": float(np.corrcoef(pa, pb)[0, 1]),
    }


def run_windows(run: str) -> tuple[np.ndarray, np.ndarray, list]:
    """All test windows of a run, folds in order and files sorted within a fold (as in D4)."""
    probs, labels, key = [], [], []
    for k in FOLDS:
        z = np.load(fold_dir(run, k) / "predictions_test.npz")
        cut = np.cumsum(z["lengths"])[:-1]
        parts = {
            str(f): (s, p, y)
            for f, s, p, y in zip(
                z["files"],
                np.split(z["starts_s"], cut),
                np.split(z["probs"], cut),
                np.split(z["labels"], cut),
                strict=True,
            )
        }
        for f in sorted(parts):
            s, p, y = parts[f]
            probs.append(p)
            labels.append(y)
            key.append((k, f, len(s), float(s[0]) if len(s) else -1.0, float(s[-1]) if len(s) else -1.0))
    return np.concatenate(probs), np.concatenate(labels).astype(int), key


def job_e1(log: logging.Logger) -> dict:
    import itertools
    import os

    from ..config import SMOKE_ENV

    smoke = os.environ.get(SMOKE_ENV) == "1"
    expected = (
        sha256_path(PAPER_V11_PACKAGE) if smoke and PAPER_V11_PACKAGE.exists() else PAPER_V11_PACKAGE_SHA
    )
    frozen = check_members(PAPER_V11_PACKAGE, expected, E1_READ_PREFIXES)
    d4 = pd.read_csv(TABLES / "d4_replicates.csv")
    srows, wrows = [], []
    for model in sorted({m for m, _ in REPLICATES}):
        var = e1_variants(model)
        win = {name: run_windows(run) for name, (_, run) in var.items()}
        sz = {name: pd.read_csv(folder / "per_seizure_test.csv") for name, (folder, _) in var.items()}
        # integrity of the replicate predictions: the D4 correlation must be reproduced exactly
        for name in [n for n in var if n.startswith("r")]:
            r = float(np.corrcoef(win["s42"][0].astype(float), win[name][0].astype(float))[0, 1])
            ref = d4[(d4["model"] == model) & (d4["variant"] == name)]["pearson_r_vs_s42"].iloc[0]
            if abs(r - ref) > 1e-9:
                raise FrozenOutputError(f"gate h: {model} {name} predictions differ from D4 (r {r} vs {ref})")
        for a, b in itertools.combinations(var, 2):
            if win[a][2] != win[b][2] or not np.array_equal(win[a][1], win[b][1]):
                raise MissingOutputError(f"E1: {model} {a} and {b} do not share the same test windows")
            srows.append({"model": model, "pair": f"{a} vs {b}", **seizure_agreement(sz[a], sz[b])})
            wrows.append(
                {"model": model, "pair": f"{a} vs {b}", **window_agreement(win[a][0], win[b][0], win[a][1])}
            )
    E1_DIR.mkdir(parents=True, exist_ok=True)
    st = pd.DataFrame(srows).assign(note="POST HOC (prereg v1.4 E1), descriptive")
    wt = pd.DataFrame(wrows).assign(note="POST HOC (prereg v1.4 E1), descriptive")
    st.to_csv(E1_DIR / "e1_seizure_agreement.csv", index=False)
    wt.to_csv(E1_DIR / "e1_window_agreement.csv", index=False)
    (E1_DIR / "frozen_check_paper_v1_1.json").write_text(json.dumps(frozen, indent=1))
    log.info("E1 seizures:\n%s", st.to_string())
    log.info("E1 windows:\n%s", wt.to_string())
    return {"seizures": srows, "windows": wrows}


def job_e1_package(log: logging.Logger) -> Path:
    from ..provenance import git_state

    E1_DIR.mkdir(parents=True, exist_ok=True)
    (E1_DIR / "package_git.json").write_text(json.dumps(git_state(), indent=1))
    files = sorted(p for p in E1_DIR.rglob("*") if p.is_file())
    logs = DS["paths"]["logs"] / "e1"
    files += sorted(logs.rglob("*.log")) if logs.exists() else []
    out = RESULTS / "e1_package.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(PROJECT_ROOT)))
    digest = sha256_path(out)
    (out.parent / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    log.info("E1 package: %s (%d files) sha256 %s", out, len(files), digest)
    return out
