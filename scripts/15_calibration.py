#!/usr/bin/env python
"""Step 15 — Calibration and patient-adaptive thresholds on the saved predictions (no retraining).

Usage:
    python scripts/15_calibration.py --configs configs/train.yaml configs/train_cnn1d_aug_w8.yaml
Needs:  results/runs/<run>/fold_*/{config.json, metrics.json, predictions_val.npz, predictions_test.npz}
Output: results/runs/<run>/calibration/
          methods.csv       pooled test metrics per fold and method
          per_subject.csv   subject-level metrics for every method
          reliability.png   reliability diagram before / after temperature scaling
          summary.md
Methods (ADR 0008): raw (as reported) · temperature scaling · recording z-score offline · causal.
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

from eegrel.app.service import event_config  # noqa: E402  (numpy-only helper)
from eegrel.config import load_config  # noqa: E402
from eegrel.evaluation.calibration import METHODS, calibrate_fold, load_split  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402

METRICS = ["sensitivity", "fp_per_hour", "event_f1", "window_auroc", "window_auprc"]
LABEL = {
    "raw": "as reported",
    "temperature": "temperature scaling",
    "z_offline": "recording z (offline)",
    "z_causal": "recording z (causal, 30 min)",
}


def _md(df: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def subject_rows(fold: int, method: str, ev: dict) -> list[dict]:
    rows = []
    for subj, m in ev["per_subject"].items():
        e, w = m["event"], m["window"]
        rows.append(
            {
                "fold": fold,
                "method": method,
                "subject": subj,
                "n_seizures": e["n_seizures"],
                "detected": e["detected"],
                "sensitivity": e["sensitivity"],
                "false_alarms": e["false_alarms"],
                "fp_per_hour": e["fp_per_hour"],
                "event_f1": e["f1"],
                "median_latency_s": e["median_latency_s"],
                "window_auroc": w["auroc"],
                "window_auprc": w["auprc"],
            }
        )
    return rows


def run_one(cfg_path: str, ds_cfg: dict, seizures: pd.DataFrame, durations: dict, log) -> None:
    run = load_config(cfg_path)["run_name"]
    run_dir = ds_cfg["paths"]["results"] / "runs" / run
    folds = sorted(p.parent for p in run_dir.glob("fold_*/metrics.json"))
    if not folds:
        log.warning("skip %s: no finished folds", run)
        return
    out = run_dir / "calibration"
    out.mkdir(exist_ok=True)

    pooled, subj, rel = [], [], []
    for fd in folds:
        meta = json.loads((fd / "config.json").read_text())
        m = json.loads((fd / "metrics.json").read_text())
        ecfg = event_config(meta["config"])
        val = load_split(fd, "val", seizures, ecfg.win_s, durations)
        test = load_split(fd, "test", seizures, ecfg.win_s, durations)
        res = calibrate_fold(val, test, ecfg, m["threshold"])
        if not 0.051 < res["T"] < 49.9:
            log.warning(
                "fold %s: temperature %.3f hit its search bound — calibration unreliable", m["fold"], res["T"]
            )
        # sanity: "raw" must reproduce the reported test metrics exactly
        rep, ours = m["test"]["event"], res["raw"]["test"]["event"]
        if (rep["detected"], rep["false_alarms"]) != (ours["detected"], ours["false_alarms"]):
            log.error(
                "fold %s: raw re-evaluation differs from metrics.json (%s vs %s)",
                m["fold"],
                (rep["detected"], rep["false_alarms"]),
                (ours["detected"], ours["false_alarms"]),
            )
        for meth in METHODS:
            e = res[meth]["test"]["event"]
            pooled.append(
                {
                    "fold": m["fold"],
                    "method": meth,
                    "threshold": res[meth]["threshold"],
                    "temperature": res["T"] if meth == "temperature" else np.nan,
                    "detected": e["detected"],
                    "n_seizures": e["n_seizures"],
                    "false_alarms": e["false_alarms"],
                    "fp_per_hour": e["fp_per_hour"],
                    "event_f1": e["f1"],
                    "ece": res[meth].get("ece", np.nan),
                    "brier": res[meth].get("brier", np.nan),
                }
            )
            subj += subject_rows(m["fold"], meth, res[meth]["test"])
        for meth in ("raw", "temperature"):
            rel.append(res[meth]["reliability"].assign(fold=m["fold"], method=meth))
        log.info(
            "%s fold %s: T = %.2f | %s",
            run,
            m["fold"],
            res["T"],
            " | ".join(
                f"{k} {res[k]['test']['event']['detected']}/{res[k]['test']['event']['n_seizures']}"
                f" FA {res[k]['test']['event']['false_alarms']}"
                for k in METHODS
            ),
        )

    pooled, subj, rel = pd.DataFrame(pooled), pd.DataFrame(subj), pd.concat(rel, ignore_index=True)
    pooled.to_csv(out / "methods.csv", index=False)
    subj.to_csv(out / "per_subject.csv", index=False)
    rel.to_csv(out / "reliability.csv", index=False)

    # ---- reliability diagram (all folds pooled, weighted by bin counts)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect calibration")
    for meth, colour in [("raw", "#a8322a"), ("temperature", "#1f4e8c")]:
        r = rel[(rel["method"] == meth) & (rel["n"] > 0)]
        g = r.assign(wp=r["mean_predicted"] * r["n"], wo=r["observed_fraction"] * r["n"]).groupby("bin_lo")
        agg = g[["wp", "wo", "n"]].sum()
        ece = pooled.loc[pooled["method"] == meth, "ece"].mean()
        ax.plot(
            agg["wp"] / agg["n"],
            agg["wo"] / agg["n"],
            marker="o",
            color=colour,
            label=f"{LABEL[meth]} (ECE {ece:.3f})",
        )
    ax.set_xlabel("predicted probability (window)")
    ax.set_ylabel("observed fraction of ictal windows")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(run, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)

    # ---- summary
    rows, tests = [], []
    for meth in METHODS:
        s = subj[subj["method"] == meth]
        p = pooled[pooled["method"] == meth]
        rows.append(
            {
                "method": LABEL[meth],
                "detected": f"{int(p['detected'].sum())}/{int(p['n_seizures'].sum())}",
                "false_alarms": int(p["false_alarms"].sum()),
                **{k: float(s[k].mean()) for k in METRICS},
                "thresholds": " ".join(f"{t:g}" for t in p["threshold"]),
            }
        )
        if meth != "raw":
            base = subj[subj["method"] == "raw"].set_index("subject")
            cur = s.set_index("subject")
            for k in ["sensitivity", "fp_per_hour", "event_f1"]:
                j = pd.concat([base[k], cur[k]], axis=1, keys=["a", "b"]).dropna()
                pv = (
                    float(wilcoxon(j["a"], j["b"]).pvalue)
                    if (j["a"] != j["b"]).any() and len(j) >= 5
                    else np.nan
                )
                tests.append(
                    {
                        "method": LABEL[meth],
                        "metric": k,
                        "mean_diff_vs_reported": float((j["b"] - j["a"]).mean()),
                        "wilcoxon_p": pv,
                    }
                )
    hard = ["chb06", "chb12", "chb13", "chb14", "chb16"]
    hard_tab = subj[subj["subject"].isin(hard)].pivot_table(
        index="subject", columns="method", values="detected", aggfunc="sum"
    )
    hard_tab = hard_tab[[m for m in METHODS if m in hard_tab.columns]]
    hard_tab.insert(
        0,
        "seizures",
        subj[(subj["method"] == "raw") & subj["subject"].isin(hard)].set_index("subject")["n_seizures"],
    )
    temps = pooled[pooled["method"] == "temperature"][["fold", "temperature"]]
    lines = [
        f"# Calibration and patient-adaptive thresholds — `{run}`",
        "",
        "The model is unchanged. All methods re-use the saved predictions; every threshold is chosen on",
        "validation subjects only. AUROC/AUPRC cannot change under temperature scaling (monotonic).",
        "",
        "## Test results (subject means)",
        "",
        _md(pd.DataFrame(rows)),
        "",
        "## Paired differences vs. as reported (Wilcoxon, per subject)",
        "",
        _md(pd.DataFrame(tests)),
        "",
        "## Calibration of window probabilities (test)",
        "",
        f"- ECE as reported {pooled.loc[pooled.method == 'raw', 'ece'].mean():.4f}, "
        "after temperature scaling "
        f"{pooled.loc[pooled.method == 'temperature', 'ece'].mean():.4f}",
        f"- Brier as reported {pooled.loc[pooled.method == 'raw', 'brier'].mean():.4f}, after "
        f"{pooled.loc[pooled.method == 'temperature', 'brier'].mean():.4f}",
        "- temperatures per fold: "
        + ", ".join(f"fold {int(f)} T={t:.2f}" for f, t in temps.itertuples(index=False)),
        "",
        "## Hard subjects: seizures detected",
        "",
        _md(hard_tab.reset_index()),
        "",
        "Figure: `reliability.png`.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    write_manifest(out, "15_calibration", {"train": load_config(cfg_path), "dataset": ds_cfg})
    print((out / "summary.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["configs/train.yaml"])
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = ap.parse_args()
    ds_cfg = load_config(args.dataset_config)
    log = setup_logging(ds_cfg["paths"]["logs"], "15_calibration")
    tag = load_config(args.configs[0])["data"]["preprocess_tag"]
    seizures = pd.read_csv(ds_cfg["paths"]["processed"] / tag / "seizures.csv")
    recs = pd.read_csv(ds_cfg["paths"]["processed"] / tag / "recordings.csv")
    durations = dict(zip(recs["file"], recs["duration_s"], strict=True))
    for c in args.configs:
        run_one(c, ds_cfg, seizures, durations, log)


if __name__ == "__main__":
    main()
