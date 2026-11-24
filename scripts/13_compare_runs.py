#!/usr/bin/env python
"""Step 13 — Compare finished runs side by side (baseline vs. v6 ablations vs. EEGNet).

Usage:
    python scripts/13_compare_runs.py --configs configs/train.yaml configs/train_cnn1d_aug.yaml \
        configs/train_cnn1d_aug_w8.yaml configs/train_eegnet.yaml
Output: results/comparison/{comparison.md, subject_metrics.csv, stress_deltas.csv, compare_*.png}

Everything is SUBJECT-level and PAIRED: the same test subjects are scored by every run,
so differences are tested with the Wilcoxon signed-rank test on per-subject values.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import load_config  # noqa: E402

METRICS = ["window_auroc", "window_auprc", "sensitivity", "fp_per_hour", "event_f1"]
KEY_STRESS = [
    "shuffle",
    "drop_random[n=9]",
    "drop_region[region=left_parasagittal]",
    "drop_region[region=right_parasagittal]",
    "band_stop[band=delta]",
    "band_stop[band=beta]",
    "emg[snr_db=-10]",
    "gaussian[snr_db=0]",
]


def _md(df: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _paired(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(j) < 5 or np.allclose(j["a"], j["b"]):
        return float((j["b"] - j["a"]).mean()) if len(j) else float("nan"), float("nan"), len(j)
    return float((j["b"] - j["a"]).mean()), float(wilcoxon(j["a"], j["b"]).pvalue), len(j)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True, help="first one = reference")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = ap.parse_args()
    ds_cfg = load_config(args.dataset_config)
    runs_root = ds_cfg["paths"]["results"] / "runs"
    out = ds_cfg["paths"]["results"] / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    subj, pooled, stress, lat = [], [], [], []
    names = []
    for c in args.configs:
        run = load_config(c)["run_name"]
        rd = runs_root / run
        folds = sorted(rd.glob("fold_*/metrics.json"))
        if not folds:
            print(f"skip {run}: no finished folds")
            continue
        names.append(run)
        s = pd.concat([pd.read_csv(p.parent / "per_subject.csv") for p in folds], ignore_index=True)
        subj.append(s.assign(run=run))
        det = sum(json.loads(p.read_text())["test"]["event"]["detected"] for p in folds)
        n_sz = sum(json.loads(p.read_text())["test"]["event"]["n_seizures"] for p in folds)
        thr = [json.loads(p.read_text())["threshold"] for p in folds]
        pooled.append(
            {
                "run": run,
                "seizures_detected": f"{det}/{n_sz}",
                "thresholds": " ".join(f"{t:.2f}" for t in thr),
                **{m: s[m].mean() for m in METRICS},
            }
        )
        sp = rd / "stress" / "per_subject_all.csv"
        if sp.exists():
            st = pd.read_csv(sp)
            clean = st[st["condition"] == "clean"].set_index("subject")["window_auroc"]
            for cond in KEY_STRESS:
                v = st[st["condition"] == cond].set_index("subject")["window_auroc"]
                stress.append({"run": run, "condition": cond, "delta_auroc": float((v - clean).mean())})
        lp = rd / "explain" / "laterality.csv"
        if lp.exists():
            lat.append(pd.read_csv(lp).assign(run=run))
    if not names:
        sys.exit("no runs to compare")

    subj = pd.concat(subj, ignore_index=True)
    subj.to_csv(out / "subject_metrics.csv", index=False)
    ref = names[0]
    tests = []
    for run in names[1:]:
        for m in METRICS:
            a = subj[subj["run"] == ref].set_index("subject")[m]
            b = subj[subj["run"] == run].set_index("subject")[m]
            diff, p, n = _paired(a, b)
            tests.append(
                {"run": run, "metric": m, f"mean_diff_vs_{ref}": diff, "wilcoxon_p": p, "n_subjects": n}
            )

    lines = [
        f"# Run comparison (reference: `{ref}`)",
        "",
        f"Subject-level means over {subj['subject'].nunique()} test subjects (each subject counted once).",
        "",
        _md(pd.DataFrame(pooled)),
        "",
    ]
    if tests:
        lines += [
            "## Paired differences vs. reference (Wilcoxon signed-rank, per subject)",
            "",
            _md(pd.DataFrame(tests)),
            "",
        ]
    if stress:
        sd = pd.DataFrame(stress).pivot(index="condition", columns="run", values="delta_auroc")
        sd = sd.reindex(KEY_STRESS)[[n for n in names if n in sd.columns]]
        sd.to_csv(out / "stress_deltas.csv")
        lines += [
            "## Stress tests: ΔAUROC vs. each run's own clean score",
            "",
            "Note: drop_* and emg resemble the v6 augmentations (in-distribution for those runs); "
            "shuffle, band_stop and gaussian were never seen in training.",
            "",
            _md(sd.reset_index()),
            "",
        ]
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(sd))
        wd = 0.8 / sd.shape[1]
        for k, run in enumerate(sd.columns):
            ax.barh(x + k * wd, sd[run], wd, label=run)
        ax.set_yticks(x + 0.4 - wd / 2, sd.index)
        ax.axvline(0, color="k", lw=0.8)
        ax.invert_yaxis()
        ax.set_xlabel("Δ window AUROC vs. clean (mean over subjects)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "compare_stress.png", dpi=150)
        plt.close(fig)
    if lat:
        la = pd.concat(lat, ignore_index=True)
        lines += [
            "## Laterality of IG evidence on ictal windows",
            "",
            _md(
                la.groupby("run")[["laterality_index", "para_LI"]]
                .agg(["mean", "std"])
                .round(3)
                .reset_index()
                .set_axis(["run", "LI mean", "LI sd", "para_LI mean", "para_LI sd"], axis=1)
            ),
            "",
        ]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 4))
    for ax, m in zip(axes, METRICS, strict=True):
        data = [subj.loc[subj["run"] == r, m].dropna() for r in names]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=30, ha="right", fontsize=7)
        ax.set_title(m)
    fig.tight_layout()
    fig.savefig(out / "compare_metrics.png", dpi=150)
    plt.close(fig)

    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    print((out / "comparison.md").read_text())


if __name__ == "__main__":
    main()
