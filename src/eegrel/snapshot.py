"""Compact, committable snapshot of everything the server knows about finished runs (Phase 0.4).

The full results (checkpoints, window predictions) stay on the server. The snapshot keeps what an
auditor needs to resolve the open questions of the technical audit, and pins the large artefacts
by SHA-256 so that later re-analyses can prove they used the same files:

  * split file (content + SHA-256) and the fold compositions;
  * per run / fold: fold definition, threshold, best epoch, parameter count, pooled validation AND
    test metrics, window counts per class (val / test), per-subject test and validation metrics,
    training history, run manifest (library versions), SHA-256 of model.pt and predictions;
  * environment of the machine that made the snapshot (torch / CUDA / cuDNN / driver / packages).

Pure standard library + pandas; never imports torch unless asked for the environment block.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ARTEFACTS = ("model.pt", "predictions_val.npz", "predictions_test.npz")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _records(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def _window_counts(split_metrics: dict | None) -> dict | None:
    """n windows and n ictal windows from pooled window metrics (prevalence × n, exact integer)."""
    if not split_metrics or "window" not in split_metrics:
        return None
    w = split_metrics["window"]
    n = int(w["n_windows"])
    n_ictal = int(round(float(w["prevalence"]) * n))
    return {"n_windows": n, "n_ictal": n_ictal, "n_interictal": n - n_ictal, "prevalence": w["prevalence"]}


def _pooled(split_metrics: dict | None) -> dict | None:
    if not split_metrics:
        return None
    return {k: v for k, v in split_metrics.items() if k != "per_subject"}


def _per_subject_compact(split_metrics: dict | None) -> list[dict] | None:
    if not split_metrics or "per_subject" not in split_metrics:
        return None
    rows = []
    for subj, m in split_metrics["per_subject"].items():
        e, w = m["event"], m["window"]
        rows.append(
            {
                "subject": subj,
                "n_seizures": e["n_seizures"],
                "detected": e["detected"],
                "false_alarms": e["false_alarms"],
                "hours": e["hours"],
                "sensitivity": e["sensitivity"],
                "fp_per_hour": e["fp_per_hour"],
                "event_f1": e["f1"],
                "median_latency_s": e["median_latency_s"],
                "window_auroc": w["auroc"],
                "window_auprc": w["auprc"],
                "n_windows": w["n_windows"],
                "prevalence": w["prevalence"],
            }
        )
    return rows


def fold_snapshot(fold_dir: Path, hash_artefacts: bool = True) -> dict:
    metrics = _json(fold_dir / "metrics.json") or {}
    cfg = _json(fold_dir / "config.json") or {}
    out = {
        "fold": metrics.get("fold"),
        "fold_definition": cfg.get("fold"),
        "quick": cfg.get("quick"),
        "threshold": metrics.get("threshold"),
        "threshold_at_grid_edge": metrics.get("threshold_at_grid_edge"),
        "best_epoch": metrics.get("best_epoch"),
        "n_parameters": metrics.get("n_parameters"),
        "augment": metrics.get("augment"),
        "window_counts": {
            "val": _window_counts(metrics.get("val")),
            "test": _window_counts(metrics.get("test")),
        },
        "val": _pooled(metrics.get("val")),
        "test": _pooled(metrics.get("test")),
        "per_subject_val": _per_subject_compact(metrics.get("val")),
        "per_subject_test": _per_subject_compact(metrics.get("test")),
        "history": _records(fold_dir / "history.csv"),
        "manifest": _json(fold_dir / "run_manifest.json"),
        "files_present": sorted(p.name for p in fold_dir.iterdir() if p.is_file()),
    }
    if hash_artefacts:
        out["sha256"] = {a: sha256_file(fold_dir / a) for a in ARTEFACTS if (fold_dir / a).exists()}
    return out


def run_snapshot(run_dir: Path, hash_artefacts: bool = True) -> dict:
    folds = sorted(run_dir.glob("fold_*"), key=lambda p: int(p.name.split("_")[1]))
    first_cfg = _json(folds[0] / "config.json") if folds else None
    return {
        "run": run_dir.name,
        "config": (first_cfg or {}).get("config"),
        "analyses_present": sorted(
            p.name for p in run_dir.iterdir() if p.is_dir() and not p.name.startswith("fold_")
        ),
        "folds": [fold_snapshot(f, hash_artefacts) for f in folds],
    }


def split_snapshot(splits_path: Path) -> dict:
    content = json.loads(splits_path.read_text())
    table = pd.DataFrame(content.get("subject_table", []))
    parts = []
    if not table.empty:
        table = table.set_index("subject")
        for f in content["folds"]:
            row = {"fold": f["fold"]}
            for part in ("train", "val", "test"):
                subs = f[part]
                row[f"{part}_subjects"] = len(subs)
                row[f"{part}_hours"] = float(table.loc[subs, "hours"].sum())
                row[f"{part}_seizures"] = int(table.loc[subs, "n_seizures"].sum())
            parts.append(row)
    return {
        "path": str(splits_path),
        "sha256": sha256_file(splits_path),
        "content": content,
        "per_fold_totals": parts,
    }


def build_snapshot(
    results_root: Path,
    splits_path: Path,
    git: dict | None = None,
    environment: dict | None = None,
    hash_artefacts: bool = True,
) -> dict:
    runs_root = Path(results_root) / "runs"
    runs = (
        sorted(p for p in runs_root.iterdir() if p.is_dir() and not p.name.endswith("_quick"))
        if runs_root.exists()
        else []
    )
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git,
        "environment": environment,
        "splits": split_snapshot(Path(splits_path)),
        "runs": [run_snapshot(r, hash_artefacts) for r in runs],
    }


def _f(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def snapshot_markdown(s: dict) -> str:
    """Short human-readable view of a snapshot (the JSON is the record)."""
    sp = s["splits"]
    lines = [
        f"# Results snapshot ({s['created_utc']})",
        "",
        f"- git: `{(s.get('git') or {}).get('commit')}` dirty={(s.get('git') or {}).get('dirty')}",
        f"- environment: {json.dumps(s.get('environment'), ensure_ascii=False)}",
        f"- splits: `{sp['path']}` sha256 `{sp['sha256']}`",
        "",
        "## Folds",
        "",
        "| fold | test subjects | val subjects | seizures train/val/test | hours train/val/test |",
        "|---|---|---|---|---|",
    ]
    tot = {r["fold"]: r for r in sp["per_fold_totals"]}
    for f in sp["content"]["folds"]:
        t = tot.get(f["fold"], {})
        lines.append(
            f"| {f['fold']} | {', '.join(f['test'])} | {', '.join(f['val'])} | "
            f"{t.get('train_seizures')}/{t.get('val_seizures')}/{t.get('test_seizures')} | "
            f"{_f(t.get('train_hours'), 1)}/{_f(t.get('val_hours'), 1)}/{_f(t.get('test_hours'), 1)} |"
        )
    for r in s["runs"]:
        lines += [
            "",
            f"## {r['run']}  (analyses: {', '.join(r['analyses_present']) or '—'})",
            "",
            "| fold | thr | best ep | epochs | val win n / ictal | test win n / ictal | "
            "val F1 | val sens | val FP/h | test F1 | test sens | test FP/h | torch / cuda | trained from |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for f in r["folds"]:
            wc = f["window_counts"]
            ve = (f.get("val") or {}).get("event", {})
            te = (f.get("test") or {}).get("event", {})
            man = f.get("manifest") or {}
            pk = man.get("packages", {})
            env = man.get("environment") or {}
            vw = wc.get("val") or {}
            tw = wc.get("test") or {}
            lines.append(
                f"| {f['fold']} | {_f(f['threshold'], 2)} | {f['best_epoch']} | {len(f['history'] or [])} | "
                f"{vw.get('n_windows')} / {vw.get('n_ictal')} | "
                f"{tw.get('n_windows')} / {tw.get('n_ictal')} | "
                f"{_f(ve.get('f1'))} | {_f(ve.get('sensitivity'))} | {_f(ve.get('fp_per_hour'))} | "
                f"{_f(te.get('f1'))} | {_f(te.get('sensitivity'))} | {_f(te.get('fp_per_hour'))} | "
                f"{pk.get('torch')} / {env.get('cuda_runtime')} | {man.get('git_commit')} |"
            )
    return "\n".join(lines) + "\n"
