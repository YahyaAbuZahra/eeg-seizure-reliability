"""Results tables of the manuscript, rendered only from files inside the returned packages.

python scripts/manuscript_tables.py --root-v1 <paper-v1> --root-v11 <paper-v1.1> --root-v12 <paper-v1.2>
python scripts/manuscript_tables.py ... --check    # re-render and compare with docs/manuscript/tables/*.md
Rounding as preregistered (§11): metrics 3 decimals, p 4 significant digits.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "docs" / "manuscript" / "tables"
MODELS = [
    "cnn1d",
    "cnn1d_aug",
    "eegnet",
    "cnn1d_aug_mo",
    "ctx_cnn_4s",
    "ctx_cnn",
    "ctxtf_4s",
    "ctxtf_16s",
    "ctxtf_30s",
    "ctxtf_aug",
    "ctxtf_causal",
    "ctxtf_4s_causal",
]
METRIC = {
    "event_f1": "event F1",
    "sensitivity": "sensitivity",
    "fp_per_hour": "FP/h",
    "sens_at_0.25fph": "sens. at 0.25 FP/h",
    "window_auprc": "window AUPRC",
}
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def f3(x) -> str:
    return "—" if pd.isna(x) else f"{x:.3f}".replace("-", "−")


def p4(x) -> str:
    if pd.isna(x):
        return "—"
    return f"{x:.4g}" if x >= 1e-4 else f"{x:.3e}"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def status(checks: pd.DataFrame, family: str, cid: str, metric: str, sig: bool) -> str:
    if not sig:
        return "not significant"
    r = checks[(checks.family == family) & (checks.id == cid) & (checks.metric == metric)]
    return r.status.iloc[0] if len(r) else "?"


def t_f1(v1: Path, v11: Path) -> str:
    t = pd.read_csv(v1 / "results/revision/tables/F1_primary.csv")
    seeds = pd.read_csv(v1 / "results/revision/tables/F1_per_seed.csv")
    checks = pd.read_csv(v11 / "results/revision/addendum/tables/d1_claim_checks.csv")
    rows = []
    for r in t.itertuples():
        s = seeds[seeds.id == r.id].set_index("seed").median_diff
        rows.append(
            {
                "Comparison": f"{r.id} `{r.B}` − `{r.A}`",
                "n": r.n,
                "Median [95 % CI]": f"{f3(r.median_diff)} [{f3(r.ci_low)}, {f3(r.ci_high)}]",
                "Mean": f3(r.mean_diff),
                "p": p4(r.wilcoxon_p),
                "p (Holm/7)": p4(r.p_holm),
                "Seeds 42 / 43 / 44": " / ".join(f3(s[k]) for k in (42, 43, 44)),
                "Status": status(checks, "F1", r.id, "event_f1", r.significant_holm),
            }
        )
    return md(pd.DataFrame(rows))


def t_f2(v1: Path, v11: Path) -> str:
    t = pd.read_csv(v1 / "results/revision/tables/F2_secondary.csv")
    checks = pd.read_csv(v11 / "results/revision/addendum/tables/d1_claim_checks.csv")
    rows = [
        {
            "Comparison": f"{r.id}",
            "Metric": METRIC.get(r.metric, r.metric),
            "n": r.n,
            "Median [95 % CI]": f"{f3(r.median_diff)} [{f3(r.ci_low)}, {f3(r.ci_high)}]",
            "p (Holm/32)": p4(r.p_holm),
            "Status": status(checks, "F2", r.id, r.metric, r.significant_holm),
        }
        for r in t.itertuples()
    ]
    return md(pd.DataFrame(rows))


def t_models(v1: Path) -> str:
    m = pd.read_csv(v1 / "results/revision/tables/main_table.csv").set_index("model")
    s = pd.read_csv(v1 / "results/revision/tables/siena_main.csv").set_index("model")
    rows = [
        {
            "Model": f"`{k}`",
            "F1": f3(m.loc[k, "seedavg_subjmean_event_f1"]),
            "Sens.": f3(m.loc[k, "seedavg_subjmean_sensitivity"]),
            "FP/h": f3(m.loc[k, "seedavg_subjmean_fp_per_hour"]),
            "AUROC": f3(m.loc[k, "seedavg_subjmean_window_auroc"]),
            "AUPRC": f3(m.loc[k, "seedavg_subjmean_window_auprc"]),
            "Siena F1": f3(s.loc[k, "seedavg_subjmean_event_f1"]),
            "Siena FP/h": f3(s.loc[k, "seedavg_subjmean_fp_per_hour"]),
            "Siena AUPRC": f3(s.loc[k, "seedavg_subjmean_window_auprc"]),
        }
        for k in MODELS
    ]
    return md(pd.DataFrame(rows))


def t_f3(v1: Path) -> str:
    t = pd.read_csv(v1 / "results/revision/tables/F3_siena.csv")
    rows = [
        {
            "Comparison": f"{r.id} `{r.B}` − `{r.A}`",
            "n": r.n,
            "Median [95 % CI]": f"{f3(r.median_diff)} [{f3(r.ci_low)}, {f3(r.ci_high)}]",
            "Mean": f3(r.mean_diff),
            "p (Holm/3)": p4(r.p_holm),
            "Verdict": r.siena_verdict,
        }
        for r in t.itertuples()
    ]
    return md(pd.DataFrame(rows))


def t_context(v1: Path) -> str:
    t = pd.read_csv(v1 / "results/revision/tables/context_curve.csv")

    def c(r, k):
        lo, hi = getattr(r, k + "_ci_low"), getattr(r, k + "_ci_high")
        return f"{f3(getattr(r, k + '_mean'))} [{f3(lo)}, {f3(hi)}]"

    rows = [
        {
            "Context (s)": r.context_s,
            "Event F1": c(r, "event_f1"),
            "Sensitivity": c(r, "sensitivity"),
            "FP/h": c(r, "fp_per_hour"),
            "Window AUPRC": c(r, "window_auprc"),
        }
        for r in t.itertuples()
    ]
    return md(pd.DataFrame(rows))


def t_f4_between(v1: Path) -> str:
    t = pd.read_csv(v1 / "results/revision/tables/F4_between.csv")
    rows = [
        {
            "Condition": r.condition,
            "n": r.n,
            "Median [95 % CI]": f"{f3(r.median_diff)} [{f3(r.ci_low)}, {f3(r.ci_high)}]",
            "p (Holm/8)": p4(r.p_holm),
        }
        for r in t.itertuples()
    ]
    return md(pd.DataFrame(rows))


FAMILIES = {
    "CNN1D": ["cnn1d", "cnn1d_aug", "cnn1d_aug_mo"],
    "EEGNet": ["eegnet"],
    "Conv encoder (± Transformer)": [m for m in MODELS if m.startswith("ctx")],
}


def t_ig_ablation(v1: Path) -> str:
    ig = pd.read_csv(v1 / "results/revision/tables/ig_shares.csv")
    ig = ig[(ig.group == "ictal") & ig.model.isin(MODELS)]
    ab = pd.read_csv(v1 / "results/revision/tables/F4_within_model.csv")
    ab = ab[(ab.metric == "d_auroc") & ab.model.isin(MODELS)]

    def rng(x: pd.Series) -> str:
        return f3(x.iloc[0]) if len(x) == 1 else f"{f3(x.median())} [{f3(x.min())}, {f3(x.max())}]"

    rows = []
    for fam, models in FAMILIES.items():
        for b in BANDS:
            sh = ig[ig.model.isin(models)][f"tgt_spec_{b}"]
            d = ab[ab.model.isin(models) & (ab.condition == f"band_stop[band={b}]")]
            neg = d[(d.significant_holm) & (d.median_diff < 0)]
            rows.append(
                {
                    "Family (models)": f"{fam} ({len(models)})",
                    "Band": b,
                    "IG share, ictal": rng(sh),
                    "Band-stop ΔAUROC": rng(d.median_diff),
                    "Holm-significant loss": f"{len(neg)} / {len(d)}",
                }
            )
    return md(pd.DataFrame(rows))


def t_repro(v1: Path, v11: Path, v12: Path) -> str:
    d4 = pd.read_csv(v11 / "results/revision/addendum/tables/d4_replicates.csv")
    sz = pd.read_csv(v12 / "results/revision/addendum/e1/e1_seizure_agreement.csv")
    win = pd.read_csv(v12 / "results/revision/addendum/e1/e1_window_agreement.csv")
    sys.path.insert(0, str(HERE / "scripts"))
    from derived_tables import replicate_summary

    fa = replicate_summary({"v1": v1, "v11": v11}).set_index(["model", "variant"])
    rows = []
    for r in d4.itertuples():
        pair = f"{r.variant} vs s42" if r.variant == "legacy" else f"s42 vs {r.variant}"
        s = sz[(sz.model == r.model) & (sz.pair == pair)]
        w = win[(win.model == r.model) & (win.pair == pair)]
        rows.append(
            {
                "Model": f"`{r.model}`",
                "Run": r.variant,
                "F1": f3(r.subjmean_event_f1),
                "AUROC": f3(r.subjmean_window_auroc),
                "AUPRC": f3(r.subjmean_window_auprc),
                "Seizures detected": fa.loc[(r.model, r.variant), "seizures_detected"],
                "False alarms": fa.loc[(r.model, r.variant), "false_alarms_pooled"],
                "Jaccard vs s42": f3(s.jaccard.iloc[0]) if len(s) else "—",
                "Spearman ictal vs s42": f3(w.spearman_ictal_only.iloc[0]) if len(w) else "—",
                "Spearman ictal + top 1 % vs s42": f3(w.spearman_ictal_plus_top1pct.iloc[0])
                if len(w)
                else "—",
                "Pearson all windows vs s42": f3(w.pearson_all_windows.iloc[0]) if len(w) else "—",
            }
        )
    return md(pd.DataFrame(rows))


def t_g1(v13: Path) -> str:
    t = v13 / "results/revision/siena_g1/tables"
    side = pd.read_csv(t / "g1_vs_prereg.csv")
    models = pd.read_csv(t / "g1_models_vs_prereg.csv").set_index("model")
    rows = []
    for r in side.itertuples():
        what = "event F1 (F3)" if r.table == "F3" else "window AUPRC"
        pre = f"{r.n_prereg}, {f3(r.median_prereg)}, {p4(r.p_holm_prereg)}"
        ci = f"[{f3(r.ci_low_g1)}, {f3(r.ci_high_g1)}]"
        new = f"{r.n_g1}, {f3(r.median_g1)} {ci}, {p4(r.p_holm_g1)}"
        rows.append(
            {
                "Comparison": f"{r.id}, {what}",
                "As preregistered: n, median, p (Holm)": pre,
                "Corrected: n, median [95 % CI], p (Holm)": new,
                "Same sign": "yes" if r.same_sign else "no",
            }
        )
    out = md(pd.DataFrame(rows)) + "\n"
    rows = [
        {
            "Model": f"`{k}`",
            "F1 prereg": f3(models.loc[k, "seedavg_subjmean_event_f1_prereg"]),
            "F1 corrected": f3(models.loc[k, "seedavg_subjmean_event_f1_g1"]),
            "FP/h prereg": f3(models.loc[k, "seedavg_subjmean_fp_per_hour_prereg"]),
            "FP/h corrected": f3(models.loc[k, "seedavg_subjmean_fp_per_hour_g1"]),
            "AUPRC prereg": f3(models.loc[k, "seedavg_subjmean_window_auprc_prereg"]),
            "AUPRC corrected": f3(models.loc[k, "seedavg_subjmean_window_auprc_g1"]),
        }
        for k in MODELS
    ]
    return out + md(pd.DataFrame(rows))


def render(v1: Path, v11: Path, v12: Path, v13: Path | None = None) -> dict[str, str]:
    return {
        "T4_F1_primary.md": t_f1(v1, v11),
        "T5_F2_secondary.md": t_f2(v1, v11),
        "T6_models.md": t_models(v1),
        "T7_F3_siena.md": t_f3(v1),
        "T8_context_curve.md": t_context(v1),
        "T9_F4_between.md": t_f4_between(v1),
        "T10_ig_vs_ablation.md": t_ig_ablation(v1),
        "T11_reproducibility.md": t_repro(v1, v11, v12),
        **({"T12_g1_siena.md": t_g1(v13)} if v13 else {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("v1", "v11", "v12"):
        ap.add_argument(f"--root-{k}", type=Path, required=True)
    ap.add_argument("--root-v13", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tables = render(a.root_v1, a.root_v11, a.root_v12, a.root_v13)
    if a.check:
        bad = [k for k, v in tables.items() if not (OUT / k).exists() or (OUT / k).read_text() != v]
        print("tables identical" if not bad else f"tables differ: {bad}")
        return 1 if bad else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        (OUT / k).write_text(v)
        print(f"## {k}\n{v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
