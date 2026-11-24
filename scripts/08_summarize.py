#!/usr/bin/env python
"""Step 08 — Combine the 5 folds into one subject-level results table.

Usage:  python scripts/08_summarize.py [--config configs/train.yaml]
Output: results/runs/<run_name>/summary.md, per_subject_all.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import load_config  # noqa: E402


def _md(df: pd.DataFrame) -> str:
    """Markdown table without extra dependencies."""

    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _ms(s: pd.Series, fmt: str = ".2f") -> str:
    s = s.dropna()
    return f"{s.mean():{fmt}} ± {s.std():{fmt}}" if len(s) > 1 else (f"{s.mean():{fmt}}" if len(s) else "–")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg, ds_cfg = load_config(args.config), load_config(args.dataset_config)
    run = cfg["run_name"] + ("_quick" if args.quick else "")
    run_dir = ds_cfg["paths"]["results"] / "runs" / run
    folds = sorted(run_dir.glob("fold_*/metrics.json"))
    if not folds:
        sys.exit(f"no finished folds in {run_dir}")

    subj = pd.concat([pd.read_csv(p.parent / "per_subject.csv") for p in folds], ignore_index=True)
    subj.to_csv(run_dir / "per_subject_all.csv", index=False)
    fold_rows = []
    for p in folds:
        m = json.loads(p.read_text())
        e, w = m["test"]["event"], m["test"]["window"]
        fold_rows.append(
            {
                "fold": m["fold"],
                "threshold": m["threshold"],
                "best_epoch": m["best_epoch"],
                "seizures": f"{e['detected']}/{e['n_seizures']}",
                "fp_per_hour": e["fp_per_hour"],
                "event_f1": e["f1"],
                "window_auroc": w["auroc"],
                "window_auprc": w["auprc"],
            }
        )
    folds_df = pd.DataFrame(fold_rows).sort_values("fold")

    total_sz, total_det = subj["n_seizures"].sum(), subj["detected"].sum()
    pct = 100 * total_det / max(total_sz, 1)
    lines = [
        f"# Results — `{run}`",
        "",
        f"Model: **{cfg['model']['name']}** · folds finished: {len(folds)}/5 · subjects: {len(subj)}",
        "",
        "## Subject-level summary (mean ± std across test subjects)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| seizures detected (pooled) | {total_det}/{total_sz} ({pct:.1f} %) |",
        f"| event sensitivity | {_ms(subj['sensitivity'])} |",
        f"| false alarms per hour | {_ms(subj['fp_per_hour'])} |",
        f"| event F1 | {_ms(subj['event_f1'])} |",
        f"| median detection latency (s) | {_ms(subj['median_latency_s'], '.1f')} |",
        f"| window AUROC | {_ms(subj['window_auroc'], '.3f')} |",
        f"| window AUPRC | {_ms(subj['window_auprc'], '.3f')} |",
        "",
        "## Per fold",
        "",
        _md(folds_df),
        "",
        "## Per subject",
        "",
        _md(subj.sort_values("subject")),
        "",
        "_Sensitivity / F1 are event-level (any-overlap, tolerances in config). "
        "Thresholds were chosen on validation subjects only._",
    ]
    (run_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:16]))
    print(f"\nFull report: {run_dir / 'summary.md'}")
    if np.isnan(subj["sensitivity"]).any():
        print("note: some subjects have no seizures in their test recordings")


if __name__ == "__main__":
    main()
