"""Pack everything the final report needs into results/revision_package.tar.gz (+ .sha256).

Included: all revision tables/statistics/flags/progress, per-fold metrics, histories, manifests and
configs of every run, stress and IG summaries, Siena reports and scores, job logs, a fresh results
snapshot. NOT included (too large): checkpoints and raw window predictions — they are listed with
their SHA-256 in `artefacts_sha256.csv` instead.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tarfile
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT
from ..provenance import _versions, environment_info, git_state
from ..snapshot import build_snapshot, sha256_file
from .jobs import CHB_PROCESSED, DS, RESULTS, REV, SIENA_PROCESSED

SMALL_RUN_FILES = (
    "metrics.json",
    "history.csv",
    "per_subject.csv",
    "threshold_curve.csv",
    "run_manifest.json",
    "config.json",
    "conditions.csv",
    "ig_steps.json",
)
BIG_SUFFIXES = (".pt", ".npz", ".npy")


def _ig_summary(explain_fold: Path) -> Path | None:
    w = explain_fold / "windows.csv.gz"
    if not w.exists():
        return None
    t = pd.read_csv(w)
    cols = [c for c in t.columns if c not in ("subject", "file", "group", "start_s", "label", "fold")]
    out = explain_fold / "ig_summary_by_group_subject.csv"
    t.groupby(["group", "subject"])[cols].mean().reset_index().to_csv(out, index=False)
    return out


def collect(root: Path = PROJECT_ROOT) -> tuple[list[Path], list[Path]]:
    small, big = [], []
    for p in sorted(REV.rglob("*")):
        if p.is_file():
            (big if p.suffix in BIG_SUFFIXES else small).append(p)
    for p in sorted((RESULTS / "runs").rglob("*")):
        if not p.is_file():
            continue
        if p.suffix in BIG_SUFFIXES:
            big.append(p)
        elif p.name in SMALL_RUN_FILES or p.name == "ig_summary_by_group_subject.csv":
            small.append(p)
    for proc in (CHB_PROCESSED, SIENA_PROCESSED):
        for name in (
            "recordings.csv",
            "seizures.csv",
            "siena_report.md",
            "annotation_problems.csv",
            "preprocess_report.md",
            "excluded.csv",
        ):
            if (proc / name).exists():
                small.append(proc / name)
    logs = DS["paths"]["logs"] / "revision"
    small += sorted(p for p in logs.rglob("*.log")) if logs.exists() else []
    for extra in (RESULTS / "revision_progress.md",):
        if extra.exists():
            small.append(extra)
    return small, big


def job_package(log: logging.Logger) -> Path:
    for fold in sorted((RESULTS / "runs").glob("*/explain/fold_*")):
        _ig_summary(fold)
    snap = build_snapshot(
        RESULTS,
        PROJECT_ROOT / "configs/splits/subject_k5_seed42.json",
        git=git_state(),
        environment={"packages": _versions(), **environment_info()},
        hash_artefacts=False,
    )
    (REV / "final_snapshot.json").write_text(json.dumps(snap, indent=1, default=float))
    small, big = collect()
    rows = [
        {"path": str(p.relative_to(PROJECT_ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p in big
    ]
    art = REV / "artefacts_sha256.csv"
    pd.DataFrame(rows, columns=["path", "bytes", "sha256"]).to_csv(art, index=False)
    (REV / "package_git.json").write_text(json.dumps(git_state(), indent=1))
    small = sorted(set(small) | {art, REV / "final_snapshot.json", REV / "package_git.json"})
    out = RESULTS / "revision_package.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for p in small:
            tar.add(p, arcname=str(p.relative_to(PROJECT_ROOT)))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    log.info(
        "package: %s (%.1f MB, %d files, %d large artefacts listed) sha256 %s",
        out,
        out.stat().st_size / 1e6,
        len(small),
        len(big),
        digest,
    )
    return out
