"""Final tables of the revision (prereg §5–§11): every preregistered comparison, null results included.

Inputs are the outputs of the earlier steps (rescoring, Siena, stress, IG, F5). Outputs:
`results/revision/tables/*.csv` and `results/revision/report_tables.md`.
Unit = subject; per-subject values are averaged over the 3 seeds (defined values only, prereg A4).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .jobs import RESULTS, REV, run_name
from .runs import (
    ALL_MODELS,
    CONTEXT_CURVE,
    F1,
    F2_METRICS,
    F3,
    FOLDS,
    LEGACY,
    MODELS,
    OOD_CONDITIONS,
    S1,
    SEEDS,
)
from .stats import bootstrap_ci, compare, family_table, loso

METRICS = ["event_f1", "sensitivity", "fp_per_hour", "median_latency_s", "window_auroc", "window_auprc"]
FPH = ("0.1", "0.25", "0.5", "1.0")
IN_DIST = ("emg", "drop_random", "drop_region")


# ----------------------------------------------------------------------------- loading
def per_subject(run: str, source: str = "chb", siena_root: Path | None = None) -> pd.DataFrame:
    if source == "chb":
        d = REV / "rescore" / run
        t = pd.read_csv(d / "per_subject_test.csv")
        mf = d / "matched_fp_subject.csv"
        if mf.exists():
            t = t.merge(pd.read_csv(mf), on="subject", how="left")
    else:
        t = pd.read_csv((siena_root or REV / "siena") / "rescore" / run / "per_subject_mean_over_folds.csv")
    return t.set_index("subject")


def seed_avg(model: str, source: str = "chb", seeds=SEEDS, siena_root: Path | None = None) -> pd.DataFrame:
    frames = [per_subject(run_name(model, s), source, siena_root) for s in seeds]
    cols = sorted(set.intersection(*[set(f.select_dtypes("number").columns) for f in frames]))
    stacked = pd.concat([f[cols] for f in frames], keys=list(seeds), names=["seed", "subject"])
    return stacked.groupby("subject").mean()  # NaN-skipping mean over seeds


def _md(t: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "—" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    t = t.reset_index() if t.index.name or isinstance(t.index, pd.MultiIndex) else t
    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    return "\n".join(
        [head, sep] + ["| " + " | ".join(cell(v) for v in r) + " |" for r in t.itertuples(index=False)]
    )


# ----------------------------------------------------------------------------- tables
def main_table(models=ALL_MODELS) -> pd.DataFrame:
    rows = []
    for m in models:
        pooled = [
            json.loads((REV / "rescore" / run_name(m, s) / "pooled_test.json").read_text()) for s in SEEDS
        ]
        smean = [per_subject(run_name(m, s))[METRICS].mean() for s in SEEDS]
        avg = seed_avg(m)
        row = {
            "model": m,
            "phase": MODELS[m].phase,
            "context_s": MODELS[m].context_s,
            "causal": MODELS[m].causal,
        }
        for k in (
            "detected",
            "n_seizures",
            "false_alarms",
            "hours",
            "sensitivity",
            "fp_per_hour",
            "event_f1",
        ):
            v = np.array([p["pooled"][k] for p in pooled], float)
            row[f"pooled_{k}_mean"], row[f"pooled_{k}_sd"] = v.mean(), v.std(ddof=1)
        for k in METRICS:
            v = np.array([s[k] for s in smean], float)
            row[f"subjmean_{k}_mean"], row[f"subjmean_{k}_sd"] = np.nanmean(v), np.nanstd(v, ddof=1)
            row[f"seedavg_subjmean_{k}"] = avg[k].mean()
        rows.append(row)
    for k, r in LEGACY.items():  # legacy rows (Phase 1, report-only)
        d = REV / "rescore" / r
        if not (d / "pooled_test.json").exists():
            continue
        p = json.loads((d / "pooled_test.json").read_text())["pooled"]
        s = per_subject(r)[METRICS].mean()
        row = {"model": f"{k} (legacy s42)", "phase": "legacy"}
        for kk in (
            "detected",
            "n_seizures",
            "false_alarms",
            "hours",
            "sensitivity",
            "fp_per_hour",
            "event_f1",
        ):
            row[f"pooled_{kk}_mean"] = p[kk]
        for kk in METRICS:
            row[f"subjmean_{kk}_mean"] = s[kk]
        rows.append(row)
    return pd.DataFrame(rows)


def seed_table() -> pd.DataFrame:
    rows = []
    for m in ALL_MODELS:
        for s in SEEDS:
            r = run_name(m, s)
            t = per_subject(r)
            p = json.loads((REV / "rescore" / r / "pooled_test.json").read_text())["pooled"]
            be = [
                json.loads((RESULTS / "runs" / r / f"fold_{k}" / "metrics.json").read_text())["best_epoch"]
                for k in FOLDS
            ]
            rows.append(
                {
                    "model": m,
                    "seed": s,
                    "run": r,
                    **{f"subjmean_{k}": t[k].mean() for k in METRICS},
                    "pooled_event_f1": p["event_f1"],
                    "pooled_sensitivity": p["sensitivity"],
                    "pooled_fp_per_hour": p["fp_per_hour"],
                    "best_epochs": " ".join(map(str, be)),
                    "n_best_epoch_le3": int(sum(b <= 3 for b in be)),
                }
            )
    return pd.DataFrame(rows)


def matched_fp_table() -> pd.DataFrame:
    rows = []
    for m in ALL_MODELS:
        row = {"model": m}
        pooled = []
        for s in SEEDS:
            c = pd.read_csv(REV / "rescore" / run_name(m, s) / "matched_fp_pooled.csv")
            pooled.append(c[c["row"] == "matched"].set_index("target_fp_per_hour")["pooled_sensitivity"])
        pooled = pd.concat(pooled, axis=1)
        avg = seed_avg(m)
        for tg in FPH:
            row[f"pooled_sens_at_{tg}fph"] = float(pooled.loc[float(tg)].mean())
            col = f"sens_at_{tg}fph"
            row[f"subjmean_sens_at_{tg}fph"] = float(avg[col].mean()) if col in avg else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_rows(comps, metric: str, source: str = "chb", siena_root: Path | None = None) -> list[dict]:
    rows = []
    cache: dict[str, pd.DataFrame] = {}
    for cid, b, a in comps:
        for m in (a, b):
            if m not in cache:
                cache[m] = seed_avg(m, source, siena_root=siena_root)
        col = metric if metric in cache[a] else None
        if col is None:
            rows.append({"id": cid, "B": b, "A": a, "metric": metric, "n": 0, "wilcoxon_p": np.nan})
            continue
        res = compare(cache[a][col], cache[b][col])
        rows.append({"id": cid, "B": b, "A": a, "metric": metric, **res})
    return rows


def per_seed_consistency(comps, metric: str = "event_f1") -> pd.DataFrame:
    rows = []
    for cid, b, a in comps:
        signs = []
        for s in SEEDS:
            ra, rb = per_subject(run_name(a, s)), per_subject(run_name(b, s))
            res = compare(ra[metric], rb[metric])
            signs.append(np.sign(res["median_diff"]))
            rows.append(
                {"id": cid, "seed": s, **{k: res[k] for k in ("n", "median_diff", "mean_diff", "wilcoxon_p")}}
            )
    t = pd.DataFrame(rows)
    hold = t.groupby("id")["median_diff"].apply(
        lambda v: bool(len(set(np.sign(v))) == 1 and np.sign(v).iloc[0] != 0)
    )
    return t.merge(hold.rename("holds_across_seeds"), left_on="id", right_index=True)


def two_by_two(f1: pd.DataFrame) -> pd.DataFrame:
    cells = {
        ("conv encoder", "4 s"): "ctx_cnn_4s",
        ("conv encoder", "60 s"): "ctx_cnn",
        ("conv + Transformer", "4 s"): "ctxtf_4s",
        ("conv + Transformer", "60 s"): "ctxtf_aug",
    }
    rows = []
    for (arch, ctx), m in cells.items():
        a = seed_avg(m)
        rows.append(
            {
                "architecture": arch,
                "context": ctx,
                "model": m,
                **{
                    f"seedavg_subjmean_{k}": a[k].mean()
                    for k in ("event_f1", "sensitivity", "fp_per_hour", "window_auprc")
                },
            }
        )
    return pd.DataFrame(rows)


def context_curve() -> pd.DataFrame:
    rows = []
    for m, sec in CONTEXT_CURVE:
        a = seed_avg(m)
        row = {"model": m, "context_s": sec}
        for k in ("event_f1", "sensitivity", "fp_per_hour", "window_auprc"):
            v = a[k].dropna().to_numpy()
            lo, hi = bootstrap_ci(v, stat=np.mean)
            row |= {f"{k}_mean": float(v.mean()) if len(v) else np.nan, f"{k}_ci_low": lo, f"{k}_ci_high": hi}
        rows.append(row)
    return pd.DataFrame(rows)


def siena_tables(
    chb_f1: pd.DataFrame, siena_root: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = siena_root or REV / "siena"
    rows = []
    for m in ALL_MODELS:
        pooled = pd.concat(
            [pd.read_csv(root / "rescore" / run_name(m, s) / "pooled_by_fold.csv") for s in SEEDS]
        )
        a = seed_avg(m, "siena", siena_root=siena_root)
        ens = [
            json.loads((root / "rescore" / run_name(m, s) / "ensemble_pooled.json").read_text())
            for s in SEEDS
        ]
        rows.append(
            {
                "model": m,
                **{
                    f"pooled_{k}_mean_over_folds_seeds": pooled[k].mean()
                    for k in ("sensitivity", "fp_per_hour", "event_f1", "detected", "n_seizures")
                },
                **{f"seedavg_subjmean_{k}": a[k].mean() for k in METRICS},
                "ensemble_pooled_event_f1_mean": np.mean([e["event_f1"] for e in ens]),
                "ensemble_pooled_sensitivity_mean": np.mean([e["sensitivity"] for e in ens]),
                "ensemble_pooled_fp_per_hour_mean": np.mean([e["fp_per_hour"] for e in ens]),
            }
        )
    main = pd.DataFrame(rows)
    comps = [c for c in F1 if c[0] in F3]
    f3 = family_table(comparison_rows(comps, "event_f1", "siena", siena_root))
    chb_sign = chb_f1.set_index("id")["median_diff"].apply(np.sign)

    def verdict(r):
        same = np.sign(r["median_diff"]) == chb_sign.get(r["id"], np.nan) and np.sign(r["median_diff"]) != 0
        if same and r["p_holm"] < 0.05:
            return "replicates"
        return "directionally consistent" if same else "not consistent"

    f3["siena_verdict"] = f3.apply(verdict, axis=1)
    ens_rows = []
    for m in ALL_MODELS:
        for s in SEEDS:
            e = json.loads((root / "rescore" / run_name(m, s) / "ensemble_pooled.json").read_text())
            ens_rows.append({"model": m, "seed": s, **e})
    return main, f3, pd.DataFrame(ens_rows)


def stress_deltas(run: str, root: Path) -> pd.DataFrame:
    files = sorted(root.glob("fold_*/per_subject.csv"))
    if not files:
        return pd.DataFrame()
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    clean = t[t["condition"] == "clean"].set_index(["fold", "subject"])
    out = t[t["condition"] != "clean"].join(
        clean[["window_auroc", "sensitivity", "fp_per_hour"]], on=["fold", "subject"], rsuffix="_clean"
    )
    out["d_auroc"] = out["window_auroc"] - out["window_auroc_clean"]
    out["d_sensitivity"] = out["sensitivity"] - out["sensitivity_clean"]
    out["d_fp_per_hour"] = out["fp_per_hour"] - out["fp_per_hour_clean"]
    return out.assign(run=run)


def stress_tables(source: str = "chb") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per_model = {}
    for m in ALL_MODELS:
        ds = []
        for s in SEEDS:
            r = run_name(m, s)
            root = (RESULTS / "runs" / r / "stress") if source == "chb" else (REV / "siena" / "stress" / r)
            d = stress_deltas(r, root)
            if len(d):
                ds.append(d.assign(seed=s))
        if ds:
            d = pd.concat(ds)
            per_model[m] = d.groupby(["condition", "subject"])[
                ["d_auroc", "d_sensitivity", "d_fp_per_hour"]
            ].mean()
    desc, tests, between = [], [], []
    for m, d in per_model.items():
        for cond, g in d.groupby(level="condition"):
            kind = cond.split("[")[0]
            desc.append(
                {
                    "model": m,
                    "condition": cond,
                    "ood": cond in OOD_CONDITIONS,
                    "in_distribution_for_augmented": kind in IN_DIST,
                    **{f"mean_{k}": g[k].mean() for k in g.columns},
                    "n_subjects": len(g),
                }
            )
        if source != "chb":
            continue
        rows = []
        for cond in OOD_CONDITIONS:
            if cond not in d.index.get_level_values("condition"):
                continue
            g = d.xs(cond, level="condition")
            for metric in ("d_auroc", "d_sensitivity"):
                res = compare(pd.Series(0.0, index=g.index), g[metric])
                rows.append({"model": m, "condition": cond, "metric": metric, **res})
        if rows:
            tests.append(family_table(rows))
    if source == "chb" and "ctxtf_aug" in per_model and "cnn1d_aug" in per_model:
        rows = []
        for cond in OOD_CONDITIONS:
            a = per_model["cnn1d_aug"].xs(cond, level="condition")["d_auroc"]
            b = per_model["ctxtf_aug"].xs(cond, level="condition")["d_auroc"]
            rows.append(
                {"condition": cond, "B": "ctxtf_aug", "A": "cnn1d_aug", "metric": "d_auroc", **compare(a, b)}
            )
        between.append(family_table(rows))

    def cat(x):
        return pd.concat(x, ignore_index=True) if x else pd.DataFrame()

    return pd.DataFrame(desc), cat(tests), cat(between)


def ig_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    comp, shares = [], []
    runs = [(m, s, run_name(m, s)) for m in ALL_MODELS for s in SEEDS] + [
        ("cnn1d_aug_w8", 42, LEGACY["cnn1d_aug_w8"])
    ]
    for m, s, r in runs:
        for k in FOLDS:
            d = RESULTS / "runs" / r / "explain" / f"fold_{k}"
            if not (d / "ig_steps.json").exists():
                continue
            j = json.loads((d / "ig_steps.json").read_text())
            comp.append(
                {
                    "model": m,
                    "seed": s,
                    "fold": k,
                    "steps": j["steps"],
                    "criterion_met": j["criterion_met"],
                    "p95_relative_all": j["final_all_windows"]["p95_relative"],
                    "n_used": j["final_all_windows"]["n_used"],
                    "n_small_delta": j["final_all_windows"]["n_excluded_small_delta"],
                }
            )
            w = pd.read_csv(d / "windows.csv.gz")
            cols = [
                c
                for c in w.columns
                if any(
                    c.startswith(p)
                    for p in ("spec_", "reg_", "tgt_spec_", "tgt_reg_", "lp_spec_", "lp_tgt_spec_")
                )
            ]
            g = w.groupby(["group", "subject"])[cols].mean().reset_index()
            shares.append(g.assign(model=m, seed=s))
    comp = pd.DataFrame(comp)
    if not shares:
        return comp, pd.DataFrame()
    sh = pd.concat(shares, ignore_index=True)
    num = [c for c in sh.columns if c not in ("group", "subject", "model", "seed")]
    per_subj = sh.groupby(["model", "group", "subject"])[num].mean()  # seed-averaged
    return comp, per_subj.groupby(["model", "group"]).mean().reset_index()


# ----------------------------------------------------------------------------- driver
def run_analysis(log: logging.Logger) -> dict:
    out = REV / "tables"
    out.mkdir(parents=True, exist_ok=True)
    md = [
        "# Revision results — all preregistered tables",
        "",
        "Unit = subject; per-subject values averaged over seeds 42/43/44. Event metrics are primary; window",
        "AUROC/AUPRC are secondary (context models see neighbouring seizure segments). Every table reports",
        "pooled and subject-mean values. Holm within each preregistered family.",
        "",
    ]

    def put(name: str, t: pd.DataFrame, title: str, note: str = ""):
        t.to_csv(out / f"{name}.csv", index=False)
        md.extend([f"## {title}", "", *([note, ""] if note else []), _md(t), ""])

    thr = json.loads((REV / "thresholds.json").read_text())
    hist = pd.DataFrame(
        [{**{k: v for k, v in h.items() if k != "hits"}, **h["hits"]} for h in thr["history"]]
    )
    put(
        "threshold_grid_extension",
        hist,
        "Threshold grid and boundary hits (prereg §3)",
        "Saved (legacy-code) thresholds at the v1.0 grid boundary: "
        f"{thr['saved_thresholds_boundary_hits_on_v1.0_grid']}",
    )

    main = main_table()
    put("main_table", main, "Main table — CHB-MIT (pooled and subject-mean; mean ± SD over seeds)")
    put(
        "seed_table",
        seed_table(),
        "Seed table",
        "Phase 2.3 flag: n_best_epoch_le3 counts folds whose best epoch ≤ 3.",
    )
    put(
        "matched_fp",
        matched_fp_table(),
        "Sensitivity at matched FP/h (test operating curve; descriptive only)",
    )

    f1 = family_table(comparison_rows(F1, "event_f1"))
    put("F1_primary", f1, "Family F1 — primary (event F1, Holm over 7)")
    cons = per_seed_consistency(F1)
    put("F1_per_seed", cons, "F1 comparisons within each seed")
    lo_rows = []
    for cid in ("C1", "C3", "C6"):
        b, a = next((b, a) for c, b, a in F1 if c == cid)
        r = loso(seed_avg(a)["event_f1"], seed_avg(b)["event_f1"])
        holm_flip = []
        for row in r["rows"]:  # does dropping one subject flip the Holm decision?
            p = f1.set_index("id")["wilcoxon_p"].copy()
            p[cid] = row["wilcoxon_p"]
            from .stats import holm

            adj = dict(zip(p.index, holm(p.tolist()), strict=True))
            if (adj[cid] < 0.05) != bool(f1.set_index("id").loc[cid, "significant_holm"]):
                holm_flip.append(row["left_out"])
        lo_rows.append(
            {
                "id": cid,
                "sign_flips": ";".join(r["sign_flips"]) or "none",
                "holm_decision_flips": ";".join(holm_flip) or "none",
                "p_min": r["p_min"],
                "p_max": r["p_max"],
                "median_diff_min": r.get("median_diff_min"),
                "median_diff_max": r.get("median_diff_max"),
            }
        )
    put("F1_loso", pd.DataFrame(lo_rows), "Leave-one-subject-out influence (C1, C3, C6)")

    f2_rows = []
    for metric in F2_METRICS:
        f2_rows += comparison_rows(F1 + (S1,), metric)
    put(
        "F2_secondary",
        family_table(f2_rows),
        "Family F2 — secondary (Holm over 32)",
        "S1 (cost of causality) differs in context direction, normalisation and evaluable time.",
    )
    put("two_by_two", two_by_two(f1), "2 × 2: architecture × context (TF optimiser set); tests C2–C5 in F1")
    put("context_curve", context_curve(), "Context-length curve (descriptive, inside F2; no test)")

    siena_main, f3, ens = siena_tables(f1)
    put("siena_main", siena_main, "Siena — external validation (A2 primary rule; ensemble secondary)")
    put("F3_siena", f3, "Family F3 — Siena (event F1, Holm over 3)")
    put("siena_ensemble_by_seed", ens, "Siena — 5-model probability ensemble, median threshold (descriptive)")

    d_chb, t_chb, b_chb = stress_tables("chb")
    put(
        "stress_chb_descriptive",
        d_chb,
        "CHB-MIT stress tests — mean Δ per condition (seed-averaged)",
        "in_distribution_for_augmented marks EMG-like and channel/chain dropout (seen in augmentation).",
    )
    put("F4_within_model", t_chb, "Family F4 — OOD conditions vs 0 per model (Holm over 16 within model)")
    put("F4_between", b_chb, "Family F4 — ctxtf_aug vs cnn1d_aug ΔAUROC on OOD conditions (Holm over 8)")
    d_si, _, _ = stress_tables("siena")
    put("stress_siena_descriptive", d_si, "Siena stress tests — mean Δ per condition (descriptive)")

    comp, shares = ig_tables()
    put("ig_completeness", comp, "IG — steps and relative completeness (criterion p95 < 5 %)")
    put(
        "ig_shares",
        shares,
        "IG — region and band shares (full input, target window `tgt_`, low-pass baseline `lp_`)",
        "Band shares are descriptive only; band claims rest on band_stop ablation (prereg §9).",
    )

    f5p = REV / "f5" / "f5_result.json"
    if f5p.exists():
        put("F5_hard_subjects", pd.DataFrame([json.loads(f5p.read_text())]), "Family F5 — hard subjects")
        put(
            "F5_exclusions",
            pd.read_csv(REV / "f5" / "exclusions_per_subject.csv"),
            "F5 — excluded seizures per subject",
        )
    ex = []
    for m in ALL_MODELS:
        if MODELS[m].causal:
            for s in SEEDS:
                p = REV / "rescore" / run_name(m, s) / "excluded_time.json"
                if p.exists():
                    ex.append({"model": m, "seed": s, **json.loads(p.read_text())["total"]})
    if ex:
        put(
            "excluded_time", pd.DataFrame(ex), "Causal models — seizures and hours outside the evaluable time"
        )
    sz = []
    for m in ALL_MODELS:
        for s in SEEDS:
            p = json.loads((REV / "rescore" / run_name(m, s) / "pooled_test.json").read_text())
            if isinstance(p.get("szcore"), dict):
                sz.append({"model": m, "seed": s, **p["szcore"], "ours_event_f1": p["pooled"]["event_f1"]})
    put(
        "szcore",
        pd.DataFrame(sz) if sz else pd.DataFrame([{"note": "timescoring not available — skipped"}]),
        "Official SzCORE scoring (timescoring defaults) next to ours",
    )
    s42 = REV / "tables" / "seed42_new_vs_legacy.csv"
    if s42.exists():
        md.extend(["## New seed-42 vs legacy seed-42 (report-only, A4)", "", _md(pd.read_csv(s42)), ""])
    tu = REV / "tuar" / "tuar_summary.csv"
    md.extend(
        [
            "## Real muscle artefacts (TUAR)",
            "",
            _md(pd.read_csv(tu))
            if tu.exists()
            else "Not run (TUAR_DIR not provided) — EMG claims are restricted "
            "to simulated additive 20–45 Hz noise on six fronto-temporal channels.",
            "",
        ]
    )

    claims = claim_rule(f1, cons, f3)
    put(
        "claim_rule",
        claims,
        "Claim rule (prereg §7): Holm-significant in F1, holds across seeds, Siena consistent",
    )
    (REV / "report_tables.md").write_text("\n".join(md), encoding="utf-8")
    log.info("analysis written: %s", REV / "report_tables.md")
    return {"n_tables": len(list(out.glob("*.csv")))}


def claim_rule(f1: pd.DataFrame, cons: pd.DataFrame, f3: pd.DataFrame) -> pd.DataFrame:
    hold = cons.drop_duplicates("id").set_index("id")["holds_across_seeds"]
    sv = f3.set_index("id")["siena_verdict"] if len(f3) else pd.Series(dtype=str)
    rows = []
    for r in f1.itertuples():
        need_siena = r.id in F3
        siena = sv.get(r.id, "n/a") if need_siena else "not required"
        ok = (
            bool(r.significant_holm)
            and bool(hold.get(r.id, False))
            and (not need_siena or siena in ("replicates", "directionally consistent"))
        )
        rows.append(
            {
                "id": r.id,
                "comparison": f"{r.B} − {r.A}",
                "median_diff": r.median_diff,
                "ci_low": r.ci_low,
                "ci_high": r.ci_high,
                "p_holm": r.p_holm,
                "holm_significant": bool(r.significant_holm),
                "holds_across_seeds": bool(hold.get(r.id, False)),
                "siena": siena,
                "status": "CLAIM" if ok else "exploratory",
            }
        )
    return pd.DataFrame(rows)
