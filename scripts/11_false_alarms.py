#!/usr/bin/env python
"""Step 11 — When do false alarms happen, and what do they look like spectrally?

Usage:  python scripts/11_false_alarms.py [--config configs/train.yaml]
Needs:  results/runs/<run_name>/fold_*/{metrics.json, predictions_test.npz}
Output: results/runs/<run_name>/false_alarms/
          events.csv            every detection (true / false alarm), clock time, band signature
          hourly.csv            false alarms per recorded hour, for each clock hour
          per_subject.csv       night vs day rates + Poisson rate-ratio test
          fa_by_hour.png, fa_band_signature.png, summary.md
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.analysis.false_alarms import (  # noqa: E402
    BANDS,
    NIGHT_HOURS,
    add_band_signature,
    classify_detections,
    file_start_times,
    load_fold_predictions,
    rate_ratio_test,
    recording_table,
    timing_tables,
)
from eegrel.config import load_config  # noqa: E402
from eegrel.data.processed import ProcessedDataset  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402
from eegrel.training.train import event_config  # noqa: E402


def _md(df: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = ap.parse_args()
    cfg, ds_cfg = load_config(args.config), load_config(args.dataset_config)
    run_dir = ds_cfg["paths"]["results"] / "runs" / cfg["run_name"]
    out = run_dir / "false_alarms"
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(ds_cfg["paths"]["logs"], f"11_false_alarms_{cfg['run_name']}")

    ds = ProcessedDataset.load(ds_cfg["paths"]["processed"] / cfg["data"]["preprocess_tag"])
    ecfg = event_config(cfg)
    starts = file_start_times(ds_cfg["paths"]["raw"])
    log.info("clock start times for %d files", sum(np.isfinite(v) for v in starts.values()))

    events, recs = [], []
    for fold_dir in sorted(run_dir.glob("fold_*")):
        if not (fold_dir / "predictions_test.npz").exists():
            continue
        m = json.loads((fold_dir / "metrics.json").read_text())
        fp = load_fold_predictions(fold_dir, m["threshold"], m["fold"])
        events.append(classify_detections(fp, ds.seizures, ecfg))
        recs.append(recording_table(fp, ecfg.win_s))
    if not events:
        sys.exit(f"no finished folds in {run_dir}")
    events, recs = pd.concat(events, ignore_index=True), pd.concat(recs, ignore_index=True)
    log.info("%d detections, %d false alarms", len(events), int((events["kind"] == "false_alarm").sum()))

    events = add_band_signature(events, lambda f: ds.signal(f, mmap=True), ds.sfreq)
    ev, hourly, per_subj = timing_tables(events, recs, starts)
    ev.to_csv(out / "events.csv", index=False)
    hourly.to_csv(out / "hourly.csv", index=False)
    per_subj.to_csv(out / "per_subject.csv", index=False)

    # ---- pooled night/day test
    fa = ev[(ev["kind"] == "false_alarm") & ev["hour"].notna()]
    night_h = hourly.loc[hourly["night"], "recorded_hours"].sum()
    day_h = hourly.loc[~hourly["night"], "recorded_hours"].sum()
    pooled = rate_ratio_test(int(fa["night"].sum()), night_h, int((~fa["night"]).sum()), day_h)

    # ---- figure 1: FA rate per clock hour (exposure-normalised)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].bar(hourly["hour"], hourly["recorded_hours"], color="#999")
    ax[0].set_ylabel("recorded hours")
    ax[1].bar(hourly["hour"], hourly["fa_per_hour"], color=np.where(hourly["night"], "#2c5d8a", "#e0a030"))
    ax[1].set_ylabel("false alarms / recorded hour")
    ax[1].set_xlabel(f"clock hour (blue = night {NIGHT_HOURS[0]}:00-{NIGHT_HOURS[1]:02d}:00)")
    ax[1].set_xticks(range(24))
    fig.suptitle(f"{cfg['run_name']}: when do false alarms happen?")
    fig.tight_layout()
    fig.savefig(out / "fa_by_hour.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: band signature, false alarms vs true detections, per subject with >= 5 FAs
    rel_cols = [f"rel_{b}" for b in BANDS]
    top = fa["subject"].value_counts()
    top = top[top >= 5].index.tolist()
    groups = [("true detections", ev[ev["kind"] == "true"])]
    groups += [(f"FA {s}", fa[fa["subject"] == s]) for s in top]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(groups) + 1.5))
    left = np.zeros(len(groups))
    colours = ["#2c5d8a", "#4f9bd1", "#7fbf7f", "#e0a030", "#c0392b"]
    for b, col, c in zip(BANDS, rel_cols, colours, strict=True):
        vals = np.array([g[col].mean() if len(g) else 0.0 for _, g in groups])
        ax.barh(range(len(groups)), vals, left=left, color=c, label=b)
        left += np.nan_to_num(vals)
    ax.set_yticks(range(len(groups)), [f"{n} (n={len(g)})" for n, g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("mean relative band power")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "fa_band_signature.png", dpi=150)
    plt.close(fig)

    # ---- report
    sig = fa.groupby("subject")[rel_cols + ["duration_s", "peak_prob"]].mean()
    sig["n_fa"] = fa.groupby("subject").size()
    sig["dominant"] = fa.groupby("subject")["dominant_band"].agg(
        lambda s: s.value_counts().index[0] if s.notna().any() else "–"
    )
    sig = sig.sort_values("n_fa", ascending=False).reset_index()
    n_true = int((ev["kind"] == "true").sum())
    n_noclock = int(((ev["kind"] == "false_alarm") & ev["hour"].isna()).sum())
    lines = [
        f"# False-alarm analysis — `{cfg['run_name']}`",
        "",
        f"Detections: {len(ev)} ({n_true} true, {len(fa)} false alarms with clock time; "
        f"{n_noclock} false alarms without a clock time).",
        "",
        f"Night = {NIGHT_HOURS[0]}:00-{NIGHT_HOURS[1]:02d}:00 "
        "(a proxy for sleep; no sleep staging in CHB-MIT).",
        "",
        "## Pooled night vs day",
        "",
        f"- recorded hours: night {night_h:.1f}, day {day_h:.1f}",
        f"- false alarms / hour: night {pooled['rate_night']:.2f}, day {pooled['rate_day']:.2f}",
        f"- rate ratio night/day {pooled['rate_ratio']:.2f}, likelihood-ratio p = {pooled['p_value']:.2g}",
        "",
        "## Per subject (night vs day)",
        "",
        _md(per_subj.sort_values("fa_night", ascending=False)),
        "",
        "## Band signature of false alarms (mean relative power)",
        "",
        _md(sig),
        "",
        "True detections for comparison: "
        + ", ".join(f"{b} {ev.loc[ev['kind'] == 'true', f'rel_{b}'].mean():.2f}" for b in BANDS),
        "",
        "Figures: `fa_by_hour.png`, `fa_band_signature.png`. "
        "Every event (file, onset, clock time) is in `events.csv` for clinical review.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    write_manifest(out, "11_false_alarms", {"train": cfg, "dataset": ds_cfg}, extra=pooled)
    log.info("pooled night/day: %s", pooled)
    log.info("Results in %s", out)


if __name__ == "__main__":
    main()
