"""The revision pipeline as an ordered list of phases and jobs (prereg v1.2 §10a).

Order: 1 → 2 → 3 → (3b common thresholds, re-scoring) → 4 (Siena) → 5 (stress, IG, F5, TUAR) →
6 analysis → 7 independent verification → 8 package. Phase barriers keep every dependency simple:
a phase starts only when the previous one has finished.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ..config import PROJECT_ROOT
from .jobs import (
    CHB_PROCESSED,
    REV,
    SIENA_PROCESSED,
    SIENA_RAW,
    all_runs,
    check_fold_outputs,
    dir_size_gb,
    run_name,
)
from .pipeline import Job
from .runs import ALL_MODELS, FOLDS, MODELS, PHASE2, PHASE3, SEEDS

PY = sys.executable
JOB = str(PROJECT_ROOT / "scripts" / "revision_job.py")


def _j(*args: str) -> list[str]:
    return [PY, JOB, *args]


def _train_jobs(models) -> list[Job]:
    jobs = []
    for m in models:
        spec = MODELS[m]
        for s in SEEDS:
            run = run_name(m, s)
            for k in FOLDS:
                jobs.append(
                    Job(
                        f"train/{m}/s{s}/f{k}",
                        "",
                        [
                            PY,
                            str(PROJECT_ROOT / "scripts" / "07_train.py"),
                            "--config",
                            spec.config,
                            "--fold",
                            str(k),
                            "--seed",
                            str(s),
                        ],
                        gpu=True,
                        need_mb=spec.gpu_gb * 1024,
                        est_min=spec.est_train_min,
                        kind=f"train:{m}",
                        disk_gb=1.0,
                        outputs_ok=(lambda r=run, f=k: check_fold_outputs(r, f)),
                    )
                )
    return jobs


def _per_fold(kind: str, models, est_attr: str, *extra: str, label: str | None = None) -> list[Job]:
    """One GPU job per model × seed × fold. `label` makes the job ID unique when the same command
    runs on two datasets (stress on CHB-MIT and on Siena)."""
    label = label or kind
    jobs = []
    for m in models:
        spec = MODELS[m]
        for s in SEEDS:
            for k in FOLDS:
                jobs.append(
                    Job(
                        f"{label}/{m}/s{s}/f{k}",
                        "",
                        _j(kind, "--model", m, "--seed", str(s), "--fold", str(k), *extra),
                        gpu=True,
                        need_mb=spec.gpu_gb * 1024,
                        est_min=getattr(spec, est_attr),
                        kind=f"{label}:{m}",
                        disk_gb=0.5,
                    )
                )
    return jobs


def build_phases(env: dict | None = None) -> list[tuple[str, str, list[Job]]]:
    env = env if env is not None else dict(os.environ)
    siena_dl_gb = (  # 20.3 GB database, minus what is there; nothing to fetch with SIENA_SKIP_DOWNLOAD=1
        0.0 if env.get("SIENA_SKIP_DOWNLOAD") == "1" else max(0.0, 21.0 - dir_size_gb(SIENA_RAW))
    )
    tuar = env.get("TUAR_DIR", "")
    phases: list[tuple[str, str, list[Job]]] = []

    def add(ph, title, jobs):
        for j in jobs:
            j.phase = ph
        phases.append((ph, title, jobs))

    add(
        "1",
        "Phase 1 — legacy runs re-thresholded and re-scored (no training)",
        [Job("phase1/rescore-legacy", "", _j("rescore-legacy"), est_min=45, kind="rescore-legacy")],
    )
    add(
        "2",
        "Phase 2 — cnn1d, cnn1d_aug, eegnet, ctxtf_aug × seeds 42/43/44 × 5 folds",
        _train_jobs(PHASE2)
        + [
            Job(
                "siena/download-early",
                "",
                ["bash", str(PROJECT_ROOT / "scripts" / "siena_download.sh")],
                est_min=120,
                optional=True,
                kind="download",
                disk_gb=siena_dl_gb,
            )
        ],
    )
    add(
        "3a",
        "Phase 3 — causal normalisation cache (CHB-MIT)",
        [
            Job(
                "data/causal-cache-chb",
                "",
                _j("causal-cache", "--dataset", "chb"),
                est_min=40,
                disk_gb=dir_size_gb(CHB_PROCESSED / "signals", "*.npy") or 70.0,
            )
        ],
    )
    add(
        "3",
        "Phase 3 — ablations: ctx_cnn, ctx_cnn_4s, ctxtf_4s, causal ×2, cnn1d_aug_mo, 16 s, 30 s",
        _train_jobs(PHASE3),
    )
    runs = all_runs()
    add(
        "3b",
        "Common threshold grid over all runs (gate b)",
        [Job("rescore/thresholds", "", _j("thresholds"), est_min=60)],
    )
    add(
        "3c",
        "Re-scoring of every run (CHB-MIT test) + SzCORE + matched FP/h",
        [
            Job(f"rescore/{r['run']}", "", _j("rescore", "--run", r["run"]), est_min=20, kind="rescore")
            for r in runs
        ],
    )
    add(
        "3d",
        "Report-only flag: new seed 42 vs legacy (A4)",
        [Job("rescore/gate-d", "", _j("gate-d"), est_min=1)],
    )
    add(
        "4a",
        "Phase 4 — Siena download + checksum, preprocessing (gates e, f), causal cache",
        [
            Job(
                "siena/download",
                "",
                ["bash", str(PROJECT_ROOT / "scripts" / "siena_download.sh")],
                est_min=60,
                disk_gb=siena_dl_gb,
                kind="download",
            )
        ],
    )
    add(
        "4b",
        "Phase 4 — Siena preprocessing",
        [
            Job(
                "siena/preprocess",
                "",
                _j("siena-preprocess"),
                est_min=40,
                disk_gb=0.6 * dir_size_gb(SIENA_RAW, "*.edf") or 12.0,
            )
        ],
    )
    add(
        "4c",
        "Phase 4 — Siena causal normalisation cache",
        [
            Job(
                "siena/causal-cache",
                "",
                _j("causal-cache", "--dataset", "siena"),
                est_min=10,
                disk_gb=dir_size_gb(SIENA_PROCESSED / "signals", "*.npy") or 10.0,
            )
        ],
    )
    add(
        "4d",
        "Phase 4 — Siena predictions (every fold model separately, A2)",
        _per_fold("siena-predict", ALL_MODELS, "est_siena_min"),
    )
    add(
        "4e",
        "Phase 4 — Siena re-scoring (primary rule + ensemble)",
        [
            Job(
                f"siena-rescore/{m}/s{s}",
                "",
                _j("siena-rescore", "--model", m, "--seed", str(s)),
                est_min=3,
                kind="siena-rescore",
            )
            for m in ALL_MODELS
            for s in SEEDS
        ],
    )
    add(
        "4f",
        "Phase 4 — Siena stress tests (20 conditions, all models and seeds, B3)",
        _per_fold("stress", ALL_MODELS, "est_siena_stress_min", "--dataset", "siena", label="siena-stress"),
    )
    add(
        "5a",
        "Phase 5 — CHB-MIT stress tests (20 conditions, all models and seeds, B1)",
        _per_fold("stress", ALL_MODELS, "est_stress_min", "--dataset", "chb", label="stress-chb"),
    )
    ig = [
        Job(
            f"explain/{r['run']}/f{k}",
            "",
            _j("explain", "--run", r["run"], "--fold", str(k)),
            gpu=True,
            need_mb=MODELS[r["model"]].gpu_gb * 1024 if r["model"] in MODELS else 4096,
            est_min=MODELS[r["model"]].est_ig_min if r["model"] in MODELS else 10,
            kind=f"explain:{r['model']}",
            disk_gb=0.3,
        )
        for r in runs
        if not r["legacy"] or r["model"] == "cnn1d_aug_w8"
        for k in FOLDS
    ]
    add("5b", "Phase 5 — Integrated Gradients (all models and seeds + aug_w8 legacy, B1)", ig)
    add(
        "5c",
        "Phase 5 — hard subjects (F5) and real muscle artefacts (TUAR, optional)",
        [
            Job("f5/hard-subjects", "", _j("f5"), est_min=20),
            Job(
                "tuar/fp-rates",
                "",
                _j("tuar"),
                gpu=True,
                need_mb=10240,
                est_min=240,
                optional=True,
                skip_if=(
                    lambda: (
                        None
                        if tuar and Path(tuar).is_dir()
                        else "TUAR_DIR not set (or not a directory) — restricted EMG claim applies (B4)"
                    )
                ),
            ),
        ],
    )
    add(
        "6",
        "Analysis — all preregistered tables, families F1–F5, claim rule",
        [Job("analysis/tables", "", _j("analysis"), est_min=30)],
    )
    add(
        "7",
        "Independent verification (no project metrics/statistics code)",
        [
            Job(
                "verify/independent",
                "",
                [PY, str(PROJECT_ROOT / "scripts" / "verify_independent.py")],
                est_min=30,
            )
        ],
    )
    add("8", "Package for the final report", [Job("package", "", _j("package"), est_min=15, disk_gb=2)])
    return phases


REV_STATE = REV / "state"


# ----------------------------------------------------------------------------- addendum (prereg v1.3 §11a)
ADD_STATE = REV / "addendum" / "state"


def build_addendum_phases() -> list[tuple[str, str, list[Job]]]:
    """D1–D7 on the frozen paper-v1 outputs. Order: gate h → D3 (gate i) → D4 training → D4
    scoring + D1/D2/D5/D6/D7 → report → independent check of D5 → package."""
    from .addendum import REPLICATES, replicate_run
    from .runs import LEGACY

    phases: list[tuple[str, str, list[Job]]] = []

    def add(ph, title, jobs):
        for j in jobs:
            j.phase = ph
        phases.append((ph, title, jobs))

    add(
        "h",
        "Gate h — frozen paper-v1 outputs identical to the returned package",
        [Job("h/verify-frozen", "", _j("verify-frozen"), est_min=20, kind="verify-frozen")],
    )
    add(
        "D3",
        "D3 — legacy checkpoints reproduce their legacy predictions (gate i)",
        [
            Job(
                f"d3/{m}/f{k}",
                "",
                _j("legacy-repro", "--model", m, "--fold", str(k)),
                gpu=True,
                need_mb=(MODELS[m].gpu_gb if m in MODELS else 4) * 1024,
                est_min=8 if m == "ctxtf_aug" else 3,
                kind=f"d3:{m}",
            )
            for m in LEGACY
            for k in FOLDS
        ],
    )
    train = []
    for m, rep in REPLICATES:
        spec, run = MODELS[m], replicate_run(m, rep)
        for k in FOLDS:
            train.append(
                Job(
                    f"d4/train/{m}/r{rep}/f{k}",
                    "",
                    [
                        PY,
                        str(PROJECT_ROOT / "scripts" / "07_train.py"),
                        "--config",
                        spec.config,
                        "--fold",
                        str(k),
                        "--seed",
                        "42",
                        "--replicate",
                        str(rep),
                    ],
                    gpu=True,
                    need_mb=spec.gpu_gb * 1024,
                    est_min=spec.est_train_min,
                    kind=f"train:{m}",
                    disk_gb=1.0,
                    outputs_ok=(lambda r=run, f=k: check_fold_outputs(r, f)),
                )
            )
    add("D4", "D4 — same-seed replicate training (ctxtf_aug r1, r2; cnn1d_aug r1)", train)
    add(
        "D",
        "D1/D2 claim checks, D4 scoring, D5 AUPRC without near-seizure windows, D6 F5 w/o chb12, D7 curves",
        [
            Job(
                f"d4/score/{m}/r{rep}",
                "",
                _j("replicate-score", "--model", m, "--rep", str(rep)),
                est_min=10,
                kind="replicate-score",
            )
            for m, rep in REPLICATES
        ]
        + [
            Job("d1/claim-checks", "", _j("claim-checks"), est_min=15, kind="claim-checks"),
            Job("d5/near-seizure-auprc", "", _j("near-seizure-auprc"), est_min=30, kind="d5"),
            Job("d6/f5-sensitivity", "", _j("f5-sensitivity"), est_min=10, kind="d6"),
            Job("d7/training-curves", "", _j("training-curves"), est_min=5, kind="d7"),
        ],
    )
    add("R", "Addendum report", [Job("addendum/report", "", _j("addendum-report"), est_min=10)])
    add(
        "V",
        "Independent verification of D5 (no project code)",
        [
            Job(
                "addendum/verify",
                "",
                [PY, str(PROJECT_ROOT / "scripts" / "verify_independent.py"), "--addendum"],
                est_min=20,
            )
        ],
    )
    add("P", "Addendum package", [Job("addendum/package", "", _j("addendum-package"), est_min=5)])
    return phases


# ----------------------------------------------------------------------------- E1 (post hoc, prereg v1.4)
E1_STATE = REV / "addendum" / "e1" / "state"


def build_e1_phases() -> list[tuple[str, str, list[Job]]]:
    """Replicate agreement (post hoc): gate h on paper-v1, then E1 (gate h on paper-v1.1 inside), package."""
    jobs = [
        (
            "h",
            "Gate h — frozen paper-v1 outputs identical to the returned package",
            Job("h/verify-frozen", "h", _j("verify-frozen"), est_min=20, kind="verify-frozen"),
        ),
        (
            "E1",
            "E1 — replicate agreement (post hoc): seizure Jaccard, Spearman on ictal + top-1 % windows",
            Job("e1/agreement", "E1", _j("e1"), est_min=15, kind="e1"),
        ),
        ("P", "E1 package", Job("e1/package", "P", _j("e1-package"), est_min=2)),
    ]
    return [(ph, title, [job]) for ph, title, job in jobs]


# ----------------------------------------------------------------------------- G1 (post hoc, prereg v1.5)
G1_STATE = REV / "siena_g1" / "state"


def build_g1_phases() -> list[tuple[str, str, list[Job]]]:
    """Siena with corrected annotations: gate h, rescoring of every model and seed, tables, package."""
    return [
        (
            "h",
            "Gate h — frozen paper-v1 outputs identical to the returned package",
            [Job("h/verify-frozen", "h", _j("verify-frozen"), est_min=20, kind="verify-frozen")],
        ),
        (
            "G",
            "G1 — Siena rescoring with corrected annotations (all models, all seeds)",
            [
                Job(
                    f"g1-rescore/{m}/s{s}",
                    "G",
                    _j("g1-rescore", "--model", m, "--seed", str(s)),
                    est_min=3,
                    kind="g1-rescore",
                )
                for m in ALL_MODELS
                for s in SEEDS
            ],
        ),
        (
            "T",
            "G1 — tables (F3, Siena main table, Siena AUPRC for C1/C3), side by side with the prereg",
            [Job("g1/tables", "T", _j("g1-tables"), est_min=3, kind="g1-tables")],
        ),
        ("P", "G1 package", [Job("g1/package", "P", _j("g1-package"), est_min=1)]),
    ]
