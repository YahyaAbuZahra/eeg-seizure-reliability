#!/usr/bin/env python
"""Step 12 — Integrated-Gradients explanations: which channels / regions / bands drive the model?

Usage:
    python scripts/12_explain.py --fold 0 --gpu 0 [--config configs/train.yaml]   # one fold
    python scripts/12_explain.py --summarize [--config ...]                       # combine folds
Outputs: results/runs/<run_name>/explain/
    fold_<k>/windows.csv          per explained window
    subject_channels.csv          mean channel importance per subject (ictal windows)
    laterality.csv                left vs right importance per subject (ictal windows)
    channels_heatmap.png, regions_by_group.png, spectral_by_group.png, summary.md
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
from eegrel.gpu import pin_gpu  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402
from eegrel.robustness.perturbations import BANDS, REGIONS  # noqa: E402

GROUPS = ["ictal", "false_alarm", "background"]


def _md(df: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def summarize(exp_dir: Path, run_name: str) -> None:
    files = sorted(exp_dir.glob("fold_*/windows.csv"))
    if not files:
        sys.exit(f"no explanations in {exp_dir}")
    w = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    imp_cols = [c for c in w.columns if c.startswith("imp_")]
    reg_cols = [f"reg_{r}" for r in REGIONS]
    spec_cols = [f"spec_{b}" for b in BANDS]
    ictal = w[w["group"] == "ictal"]

    # subject-level means (each subject weighs the same, as in the main results)
    subj_ch = ictal.groupby("subject")[imp_cols].mean()
    subj_ch.columns = [c.removeprefix("imp_") for c in subj_ch.columns]
    subj_ch.to_csv(exp_dir / "subject_channels.csv")

    reg = ictal.groupby("subject")[reg_cols].mean()
    left = reg["reg_left_temporal"] + reg["reg_left_parasagittal"]
    right = reg["reg_right_temporal"] + reg["reg_right_parasagittal"]
    lat = pd.DataFrame(
        {
            "left": left,
            "right": right,
            "laterality_index": (left - right) / (left + right),
            "para_LI": (reg["reg_left_parasagittal"] - reg["reg_right_parasagittal"])
            / (reg["reg_left_parasagittal"] + reg["reg_right_parasagittal"]),
        }
    ).reset_index()
    lat.to_csv(exp_dir / "laterality.csv", index=False)

    # ---- figures
    fig, ax = plt.subplots(figsize=(12, 0.35 * len(subj_ch) + 2))
    im = ax.imshow(subj_ch.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(subj_ch.shape[1]), subj_ch.columns, rotation=90)
    ax.set_yticks(range(len(subj_ch)), subj_ch.index)
    fig.colorbar(im, ax=ax, label="share of attribution (ictal windows)")
    ax.set_title(f"{run_name}: which channels carry the evidence for 'seizure'?")
    fig.tight_layout()
    fig.savefig(exp_dir / "channels_heatmap.png", dpi=150)
    plt.close(fig)

    for cols, name, label in [
        (reg_cols, "regions_by_group.png", "region"),
        (spec_cols, "spectral_by_group.png", "band"),
    ]:
        by = w.groupby(["group", "subject"])[cols].mean().groupby("group").agg(["mean", "std"])
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(cols))
        for k, g in enumerate([g for g in GROUPS if g in by.index]):
            mu = by.loc[g].xs("mean", level=1).to_numpy()
            sd = by.loc[g].xs("std", level=1).to_numpy()
            ax.bar(x + (k - 1) * 0.27, mu, 0.27, yerr=sd, capsize=2, label=g)
        ax.set_xticks(x, [c.split("_", 1)[1] for c in cols], rotation=20)
        ax.set_ylabel(f"share of attribution per {label}")
        ax.legend()
        ax.set_title(f"{run_name}: mean over subjects ± SD")
        fig.tight_layout()
        fig.savefig(exp_dir / name, dpi=150)
        plt.close(fig)

    group_reg = w.groupby(["group", "subject"])[reg_cols + spec_cols].mean().groupby("group").mean()
    lines = [
        f"# Integrated-Gradients explanations — `{run_name}`",
        "",
        "Windows: " + ", ".join(f"{g} {int((w['group'] == g).sum())}" for g in GROUPS),
        "",
        "IG completeness error (|sum IG − ΔF|, logit units): "
        f"median {w['ig_completeness_error'].median():.4f}, "
        f"95th pct {w['ig_completeness_error'].quantile(0.95):.4f}",
        "",
        "## Region and band shares by window group (mean over subjects)",
        "",
        _md(group_reg.reset_index()),
        "",
        "## Laterality of the evidence on ictal windows",
        "",
        "LI = (left − right) / (left + right); 0 = symmetric. `para_LI` uses parasagittal chains only.",
        "",
        f"Mean LI {lat['laterality_index'].mean():+.3f}, mean para_LI {lat['para_LI'].mean():+.3f} "
        f"(subjects with para_LI > 0.1: {int((lat['para_LI'] > 0.1).sum())}/{len(lat)})",
        "",
        _md(lat),
        "",
        "Clinical check: compare each subject's LI with the seizure lateralisation seen on the EEG.",
    ]
    (exp_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print((exp_dir / "summary.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--steps", type=int, default=32, help="IG integration steps")
    ap.add_argument("--max-per-group", type=int, default=2000)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    cfg, ds_cfg = load_config(args.config), load_config(args.dataset_config)
    run_dir = ds_cfg["paths"]["results"] / "runs" / cfg["run_name"]
    exp_dir = run_dir / "explain"
    if args.summarize:
        summarize(exp_dir, cfg["run_name"])
        return
    if args.fold is None:
        sys.exit("give --fold K or --summarize")

    from eegrel.explain.run import explain_fold  # torch only needed here

    fold_dir = run_dir / f"fold_{args.fold}"
    if not (fold_dir / "model.pt").exists():
        sys.exit(f"no trained model in {fold_dir} — run step 07 first")
    out_dir = exp_dir / f"fold_{args.fold}"
    log = setup_logging(ds_cfg["paths"]["logs"], f"12_explain_{cfg['run_name']}_fold{args.fold}")
    device = pin_gpu(args.gpu)  # physical GPU args.gpu, seen as cuda:0
    explain_fold(
        cfg,
        fold_dir,
        ds_cfg["paths"]["processed"] / cfg["data"]["preprocess_tag"],
        out_dir,
        device,
        log,
        steps=args.steps,
        max_per_group=args.max_per_group,
    )
    write_manifest(
        out_dir,
        "12_explain",
        {"train": cfg, "dataset": ds_cfg},
        extra={"fold": args.fold, "steps": args.steps},
    )


if __name__ == "__main__":
    main()
