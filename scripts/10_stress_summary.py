#!/usr/bin/env python
"""Step 10 — Combine stress tests of all folds: tables + figures.

Usage:  python scripts/10_stress_summary.py [--config configs/train.yaml]
Output: results/runs/<run_name>/stress/{summary.md, conditions_all.csv, per_subject_all.csv, *.png}
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = ap.parse_args()
    cfg, ds_cfg = load_config(args.config), load_config(args.dataset_config)
    sdir = ds_cfg["paths"]["results"] / "runs" / cfg["run_name"] / "stress"
    cond_files = sorted(sdir.glob("fold_*/conditions.csv"))
    if not cond_files:
        sys.exit(f"no stress results in {sdir}")

    cond = pd.concat([pd.read_csv(f) for f in cond_files], ignore_index=True)
    subj = pd.concat([pd.read_csv(f.parent / "per_subject.csv") for f in cond_files], ignore_index=True)
    cond.to_csv(sdir / "conditions_all.csv", index=False)
    subj.to_csv(sdir / "per_subject_all.csv", index=False)

    # subject-level change vs. clean (paired: same subject, same model)
    cols = ["window_auroc", "fp_per_hour", "sensitivity"]
    clean = subj[subj.condition == "clean"].set_index("subject")[cols]
    subj = subj.join(clean, on="subject", rsuffix="_clean")
    subj["d_auroc"] = subj["window_auroc"] - subj["window_auroc_clean"]
    subj["d_fp_per_hour"] = subj["fp_per_hour"] - subj["fp_per_hour_clean"]
    subj["d_sensitivity"] = subj["sensitivity"] - subj["sensitivity_clean"]

    order = list(dict.fromkeys(cond["condition"]))
    pooled = cond.groupby("condition").agg(detected=("detected", "sum"), n_seizures=("n_seizures", "sum"))
    agg = (
        subj.groupby("condition")
        .agg(
            auroc=("window_auroc", "mean"),
            d_auroc=("d_auroc", "mean"),
            d_auroc_sd=("d_auroc", "std"),
            fp_per_hour=("fp_per_hour", "mean"),
            d_fp_per_hour=("d_fp_per_hour", "mean"),
            sensitivity=("sensitivity", "mean"),
            d_sensitivity=("d_sensitivity", "mean"),
        )
        .join(pooled)
        .reindex(order)
    )

    fig, ax = plt.subplots(1, 3, figsize=(16, 0.32 * len(agg) + 1.5), sharey=True)
    y = np.arange(len(agg))
    for a, col, title, color in (
        (ax[0], "d_auroc", "Δ window AUROC", "#2c6e9b"),
        (ax[1], "d_sensitivity", "Δ event sensitivity", "#27ae60"),
        (ax[2], "d_fp_per_hour", "Δ false alarms / hour", "#c0392b"),
    ):
        a.barh(y, agg[col], color=color)
        a.axvline(0, c="k", lw=0.8)
        a.set_title(title)
    ax[0].set_yticks(y, agg.index)
    ax[0].invert_yaxis()
    fig.suptitle(f"{cfg['run_name']}: change vs. clean, mean over test subjects")
    fig.savefig(sdir / "stress_overview.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    piv = subj.pivot_table(index="subject", columns="condition", values="d_auroc").reindex(columns=order[1:])
    fig, ax = plt.subplots(figsize=(0.45 * piv.shape[1] + 3, 0.3 * piv.shape[0] + 2))
    v = np.nanmax(np.abs(piv.values)) or 1
    im = ax.imshow(piv.values, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=90)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    fig.colorbar(im, label="Δ AUROC vs clean")
    ax.set_title("Per-subject sensitivity of the model to each perturbation")
    fig.savefig(sdir / "stress_per_subject.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    def fmt(v):
        return f"{v:+.3f}" if isinstance(v, float) else str(v)

    lines = [
        f"# Stress tests — `{cfg['run_name']}`",
        "",
        "Δ = perturbed − clean, averaged over test subjects (paired). Threshold frozen from validation.",
        "",
        "| condition | AUROC | ΔAUROC | Δsens | FP/h | ΔFP/h | seizures detected |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, r in agg.iterrows():
        det = f"{int(r.detected)}/{int(r.n_seizures)}"
        lines.append(
            f"| {c} | {r.auroc:.3f} | {fmt(r.d_auroc)} | {fmt(r.d_sensitivity)} | "
            f"{r.fp_per_hour:.2f} | {fmt(r.d_fp_per_hour)} | {det} |"
        )
    (sdir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
