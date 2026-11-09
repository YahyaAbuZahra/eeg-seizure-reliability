#!/usr/bin/env python
"""Independent verification of the revision pipeline (prereg v1.2 §10a, last step).

Written separately from, and WITHOUT importing, the project's metrics / statistics code (no
`eegrel` import at all): only numpy, pandas, yaml and json. From the saved prediction files it
recomputes, per subject:
  * event F1, event sensitivity, FP/h (and the counts behind them) and window AUROC,
for the models of comparisons C1 (ctxtf_aug − cnn1d_aug) and C3 (ctxtf_aug − ctxtf_4s), all seeds and
folds, on CHB-MIT and on Siena, and
  * the Wilcoxon signed-rank p of C1 (seed-averaged per-subject event F1) on CHB-MIT and Siena,
then compares with the pipeline's tables. Failure = any event-count mismatch, |Δ| > 1e-6 in a
window metric or a p-value, or |Δ| > 1e-9 in a count-derived rate. Output:
results/revision/verification/{verification_table.csv, summary.json, summary.md}.

The definitions implemented here are those of the preregistration (§2, §5, A2, A4), coded anew:
  smoothing   centred mean of 3 consecutive window probabilities (fewer at the recording edges)
  detection   windows with smoothed p >= threshold; an active window joins the current event if it
              starts <= merge_gap after the event's end; events longer than max_event are split
  matching    seizure detected if a detection overlaps [onset − tol_pre, offset + tol_post] (strict
              overlap); a detection overlapping no extended seizure is a false alarm
  F1          precision = (detections − false alarms) / detections; F1 = 0 if >= 1 seizure and 0
              detections; undefined if neither seizures nor detections
  AUROC       Mann–Whitney with mid-ranks
  Wilcoxon    zeros dropped; exact null if no ties/zeros, all sign flips if n (incl. zeros) <= 13,
              otherwise normal approximation with tie correction (SciPy's default behaviour)
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "cnn1d_aug": "configs/train_cnn1d_aug.yaml",
    "ctxtf_aug": "configs/train_ctx_transformer.yaml",
    "ctxtf_4s": "configs/train_ctxtf_4s.yaml",
}
COMPARISONS = {"C1": ("ctxtf_aug", "cnn1d_aug"), "C3": ("ctxtf_aug", "ctxtf_4s")}
SEEDS, FOLDS = (42, 43, 44), (0, 1, 2, 3, 4)
TOL_WINDOW, TOL_RATE = 1e-6, 1e-9


class VerificationError(RuntimeError):
    pass


def yml(p: str) -> dict:
    return yaml.safe_load((ROOT / p).read_text())


# ----------------------------------------------------------------------------- definitions, coded anew
def smooth3(p: np.ndarray, k: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if k <= 1 or len(p) == 0:
        return p
    h = k // 2
    s = np.zeros(len(p))
    c = np.zeros(len(p))
    for off in range(-h, k - h):
        lo, hi = max(0, -off), min(len(p), len(p) - off)
        s[lo:hi] += p[lo + off : hi + off]
        c[lo:hi] += 1
    return s / c


def events(starts: np.ndarray, probs: np.ndarray, thr: float, e: dict) -> list[tuple[float, float]]:
    sm = smooth3(probs, e["smoothing_windows"])
    out, cur = [], None
    for t, on in zip(np.asarray(starts, float), sm >= thr, strict=True):
        if not on:
            continue
        if cur is not None and t - cur[1] <= e["merge_gap_s"]:
            cur[1] = t + e["win"]
        else:
            if cur is not None:
                out.append(tuple(cur))
            cur = [t, t + e["win"]]
    if cur is not None:
        out.append(tuple(cur))
    final = []
    for a, b in out:
        if b - a < e["min_event_s"]:
            continue
        while b - a > e["max_event_s"]:
            final.append((a, a + e["max_event_s"]))
            a += e["max_event_s"]
        final.append((a, b))
    return final


def match(seizures, dets, e) -> tuple[int, int, int, int]:
    ext = [(s - e["tolerance_pre_s"], f + e["tolerance_post_s"]) for s, f in seizures]
    detected = sum(1 for lo, hi in ext if any(a < hi and lo < b for a, b in dets))
    fa = sum(1 for a, b in dets if not any(a < hi and lo < b for lo, hi in ext))
    return len(seizures), detected, fa, len(dets)


def f1_from(nsz: int, det: int, fa: int, ndet: int) -> float:
    if nsz == 0 and ndet == 0:
        return float("nan")
    sens = det / nsz if nsz else float("nan")
    prec = (ndet - fa) / ndet if ndet else float("nan")
    if nsz and ndet == 0:
        return 0.0
    if math.isnan(sens) or math.isnan(prec) or sens + prec == 0:
        return 0.0
    return 2 * sens * prec / (sens + prec)


def midranks(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    s = a[o]
    r = np.empty(len(a))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[o[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = midranks(np.asarray(p, np.float64))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def signed_rank_p(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    n_zero = int((d == 0).sum())
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return float("nan")
    r = midranks(np.abs(d))
    rp = r[d > 0].sum()
    ties = len(np.unique(np.abs(d))) < n
    if not ties and n_zero == 0:
        cnt = np.zeros(n * (n + 1) // 2 + 1)
        cnt[0] = 1
        for k in range(1, n + 1):
            new = cnt.copy()
            new[k:] += cnt[:-k]
            cnt = new
        pmf = cnt / 2.0**n
        return float(min(1.0, 2 * min(pmf[int(math.floor(rp)) :].sum(), pmf[: int(math.ceil(rp)) + 1].sum())))
    if n + n_zero <= 13:
        ge = le = tot = 0
        for signs in itertools.product((False, True), repeat=n):
            t = r[np.array(signs)].sum()
            tot += 1
            ge += t >= rp - 1e-12
            le += t <= rp + 1e-12
        return float(min(1.0, 2 * min(ge, le) / tot))
    _, c = np.unique(np.abs(d), return_counts=True)
    se = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - float((c**3 - c).sum()) / 48)
    return float(math.erfc(abs((rp - n * (n + 1) / 4) / se) / math.sqrt(2)))


# ----------------------------------------------------------------------------- recomputation
def per_subject(
    npz: Path, thr: float, e: dict, seizures: pd.DataFrame, dur: dict[str, float]
) -> pd.DataFrame:
    z = np.load(npz)
    cut = np.cumsum(z["lengths"])[:-1]
    acc: dict[str, dict] = {}
    for f, subj, st, pr, lab in zip(
        z["files"],
        z["subjects"],
        np.split(z["starts_s"], cut),
        np.split(z["probs"], cut),
        np.split(z["labels"], cut),
        strict=True,
    ):
        f, subj = str(f), str(subj)
        g = seizures[seizures["file"] == f]
        szs = list(zip(g["start_s"].astype(float), g["end_s"].astype(float), strict=True))
        nsz, det, fa, nd = match(szs, events(st.astype(float), pr, thr, e), e)
        a = acc.setdefault(
            subj,
            {
                "n_seizures": 0,
                "detected": 0,
                "false_alarms": 0,
                "n_detections": 0,
                "hours": 0.0,
                "y": [],
                "p": [],
            },
        )
        a["n_seizures"] += nsz
        a["detected"] += det
        a["false_alarms"] += fa
        a["n_detections"] += nd
        a["hours"] += dur[f] / 3600
        a["y"].append(lab)
        a["p"].append(pr)
    rows = []
    for s, a in acc.items():
        rows.append(
            {
                "subject": s,
                "n_seizures": a["n_seizures"],
                "detected": a["detected"],
                "false_alarms": a["false_alarms"],
                "n_detections": a["n_detections"],
                "sensitivity": a["detected"] / a["n_seizures"] if a["n_seizures"] else float("nan"),
                "fp_per_hour": a["false_alarms"] / a["hours"],
                "event_f1": f1_from(a["n_seizures"], a["detected"], a["false_alarms"], a["n_detections"]),
                "window_auroc": auroc(np.concatenate(a["y"]), np.concatenate(a["p"])),
            }
        )
    return pd.DataFrame(rows)


def compare_rows(mine: pd.DataFrame, ref: pd.DataFrame, keys: list[str], tag: dict) -> list[dict]:
    out = []
    j = mine.merge(ref, on=keys, how="outer", suffixes=("_ind", "_pipe"), indicator=True)
    for rr in j.to_dict("records"):  # (itertuples would rename the "_merge" column)
        if rr["_merge"] != "both":
            out.append(
                {
                    **tag,
                    **{k: rr[k] for k in keys},
                    "quantity": "row present",
                    "pipeline": rr["_merge"],
                    "independent": "",
                    "diff": np.nan,
                    "ok": False,
                }
            )
            continue
        for q, tol in (
            ("n_seizures", 0),
            ("detected", 0),
            ("false_alarms", 0),
            ("n_detections", 0),
            ("sensitivity", TOL_RATE),
            ("fp_per_hour", TOL_RATE),
            ("event_f1", TOL_RATE),
            ("window_auroc", TOL_WINDOW),
        ):
            a, b = float(rr[f"{q}_ind"]), float(rr[f"{q}_pipe"])
            same_nan = math.isnan(a) and math.isnan(b)
            diff = 0.0 if same_nan else abs(a - b)
            out.append(
                {
                    **tag,
                    **{k: rr[k] for k in keys},
                    "quantity": q,
                    "pipeline": b,
                    "independent": a,
                    "diff": diff,
                    "ok": bool(same_nan or diff <= tol),
                }
            )
    return out


def main() -> int:
    ds, pp = yml("configs/dataset.yaml"), yml("configs/preprocess.yaml")
    results = ROOT / ds["paths"]["results"]
    rev = results / "revision"
    thr = json.loads((rev / "thresholds.json").read_text())["runs"]
    sources = {
        "chb": ROOT / ds["paths"]["processed"] / pp["tag"],
        "siena": ROOT / ds["paths"]["processed"] / f"siena_{pp['tag']}",
    }
    rows, f1_by = [], {}
    for src, proc in sources.items():
        sz = pd.read_csv(proc / "seizures.csv")
        rec = pd.read_csv(proc / "recordings.csv")
        rec = rec[rec["status"].isin(["ok", "cached"])]
        dur = dict(zip(rec["file"], rec["duration_s"].astype(float), strict=True))
        for m, cfgp in MODELS.items():
            cfg = yml(cfgp)
            e = {**cfg["eval"], "win": float(cfg["data"]["window_s"])}
            for s in SEEDS:
                run = f"{cfg['run_name']}_s{s}"
                parts = []
                for k in FOLDS:
                    t = float(thr[run][str(k)] if str(k) in thr[run] else thr[run][k])
                    if src == "chb":
                        mine = per_subject(
                            results / "runs" / run / f"fold_{k}" / "predictions_test.npz", t, e, sz, dur
                        )
                        parts.append(mine.assign(fold=k))
                    else:
                        mine = per_subject(
                            rev / "siena" / "pred" / run / f"fold_{k}" / "predictions_test.npz", t, e, sz, dur
                        ).assign(fold=k)
                        ref = pd.read_csv(rev / "siena" / "rescore" / run / "per_subject_by_fold.csv")
                        rows += compare_rows(
                            mine,
                            ref[ref["fold"] == k][mine.columns.tolist()],
                            ["subject", "fold"],
                            {"dataset": src, "model": m, "seed": s, "run": run},
                        )
                        parts.append(mine)
                mine = pd.concat(parts, ignore_index=True)
                if src == "chb":
                    ref = pd.read_csv(rev / "rescore" / run / "per_subject_test.csv")
                    rows += compare_rows(
                        mine.drop(columns="fold"),
                        ref[[c for c in mine.columns if c != "fold"]],
                        ["subject"],
                        {"dataset": src, "model": m, "seed": s, "run": run},
                    )
                    f1_by[(src, m, s)] = mine.set_index("subject")["event_f1"]
                else:  # A2: mean over the 5 fold models
                    f1_by[(src, m, s)] = mine.groupby("subject")["event_f1"].mean()
    # Wilcoxon p of C1 (seed-averaged per-subject event F1), CHB-MIT and Siena
    b, a = COMPARISONS["C1"]
    for src, table in (("chb", "F1_primary.csv"), ("siena", "F3_siena.csv")):
        avg = {mm: pd.concat([f1_by[(src, mm, s)] for s in SEEDS], axis=1).mean(axis=1) for mm in (a, b)}
        j = pd.concat([avg[a].rename("a"), avg[b].rename("b")], axis=1).dropna()
        p_ind = signed_rank_p((j["b"] - j["a"]).to_numpy())
        try:
            ref = pd.read_csv(rev / "tables" / table).set_index("id").loc["C1"]
            p_pipe, n_ok = float(ref["wilcoxon_p"]), int(ref["n"]) == len(j)
        except (FileNotFoundError, KeyError):  # missing table = a failed check, never a silent pass
            p_pipe, n_ok = float("nan"), False
        rows.append(
            {
                "dataset": src,
                "model": "C1",
                "seed": "avg",
                "run": "",
                "subject": "",
                "fold": "",
                "quantity": "wilcoxon_p",
                "pipeline": p_pipe,
                "independent": p_ind,
                "diff": abs(p_ind - p_pipe),
                "ok": bool(n_ok and abs(p_ind - p_pipe) <= TOL_WINDOW),
            }
        )
    t = pd.DataFrame(rows)
    out = rev / "verification"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "verification_table.csv", index=False)
    fails = t[~t["ok"]]
    summ = {
        "n_checks": int(len(t)),
        "n_failures": int(len(fails)),
        "max_diff_window_auroc": float(t.loc[t["quantity"] == "window_auroc", "diff"].max()),
        "max_diff_rates": float(
            t.loc[t["quantity"].isin(["sensitivity", "fp_per_hour", "event_f1"]), "diff"].max()
        ),
        "event_count_mismatches": int(
            (
                ~t.loc[t["quantity"].isin(["n_seizures", "detected", "false_alarms", "n_detections"]), "ok"]
            ).sum()
        ),
        "wilcoxon": t[t["quantity"] == "wilcoxon_p"][
            ["dataset", "pipeline", "independent", "diff", "ok"]
        ].to_dict("records"),
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    by = (
        t.groupby(["dataset", "quantity"])
        .agg(checks=("ok", "size"), failures=("ok", lambda v: int((~v).sum())), max_diff=("diff", "max"))
        .reset_index()
    )
    md = [
        "# Independent verification (no project metrics/statistics code)",
        "",
        f"- checks: {summ['n_checks']}; **failures: {summ['n_failures']}**",
        "",
        "| dataset | quantity | checks | failures | max abs diff |",
        "|---|---|---|---|---|",
    ]
    md += [
        f"| {r.dataset} | {r.quantity} | {r.checks} | {r.failures} | {r.max_diff:.3g} |"
        for r in by.itertuples()
    ]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if len(fails):
        print(fails.head(30).to_string(), file=sys.stderr)
        raise VerificationError(f"VerificationError: {len(fails)} of {len(t)} checks failed — see {out}")
    return 0


# ----------------------------------------------------------------------------- addendum D5 (prereg v1.3)
D5_MARGIN = 28.0  # a non-ictal window is dropped if [start - 28 s, start + 4 s + 28 s) overlaps a seizure


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision coded anew: one step per distinct score, from the highest score down."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return float("nan")
    scores, inv = np.unique(np.asarray(p, dtype=np.float64), return_inverse=True)
    pos = np.bincount(inv, weights=y, minlength=len(scores))[::-1]
    tot = np.bincount(inv, minlength=len(scores))[::-1]
    tp, n = np.cumsum(pos), np.cumsum(tot)
    keep = tot > 0
    prec, rec = tp[keep] / n[keep], tp[keep] / y.sum()
    return float(sum((r1 - r0) * pr for r0, r1, pr in zip(np.r_[0.0, rec[:-1]], rec, prec, strict=True)))


def addendum_main() -> int:
    """Recompute the D5 per-subject window AUPRC (CHB-MIT, 28 s margin) for C1 and C3."""
    ds, pp = yml("configs/dataset.yaml"), yml("configs/preprocess.yaml")
    results = ROOT / ds["paths"]["results"]
    add = results / "revision" / "addendum"
    ref = pd.read_csv(add / "tables" / "d5_per_subject_chb_28s.csv")
    proc = ROOT / ds["paths"]["processed"] / pp["tag"]
    sz = pd.read_csv(proc / "seizures.csv")
    rows = []
    for m, cfgp in MODELS.items():
        cfg = yml(cfgp)
        win = float(cfg["data"]["window_s"])
        for s in SEEDS:
            run = f"{cfg['run_name']}_s{s}"
            acc: dict[str, list] = {}
            for k in FOLDS:
                z = np.load(results / "runs" / run / f"fold_{k}" / "predictions_test.npz")
                cut = np.cumsum(z["lengths"])[:-1]
                for f, subj, st, pr, lab in zip(
                    z["files"],
                    z["subjects"],
                    np.split(z["starts_s"], cut),
                    np.split(z["probs"], cut),
                    np.split(z["labels"], cut),
                    strict=True,
                ):
                    g = sz[sz["file"] == str(f)]
                    drop = np.zeros(len(st), bool)
                    for on, off in zip(g["start_s"].astype(float), g["end_s"].astype(float), strict=True):
                        drop |= (st.astype(float) - D5_MARGIN < off) & (
                            st.astype(float) + win + D5_MARGIN > on
                        )
                    keep = ~drop | (lab == 1)
                    acc.setdefault(str(subj), []).append((lab[keep], pr[keep]))
            for subj, parts in acc.items():
                mine = average_precision(
                    np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
                )
                r = ref[(ref["model"] == m) & (ref["seed"] == s) & (ref["subject"] == subj)]
                theirs = float(r["auprc"].iloc[0]) if len(r) else float("nan")
                both_nan = np.isnan(mine) and np.isnan(theirs)
                diff = 0.0 if both_nan else abs(mine - theirs)
                rows.append(
                    {
                        "model": m,
                        "seed": s,
                        "subject": subj,
                        "independent": mine,
                        "pipeline": theirs,
                        "diff": diff,
                        "ok": bool(both_nan or diff <= TOL_WINDOW),
                    }
                )
    t = pd.DataFrame(rows)
    n_ref = len(ref)
    out = add / "verification"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "d5_verification_table.csv", index=False)
    summ = {
        "n_checks": int(len(t)),
        "n_failures": int((~t["ok"]).sum()),
        "max_diff": float(t["diff"].max()),
        "rows_in_pipeline_table": n_ref,
        "rows_checked_cover_table": bool(len(t) == n_ref),
    }
    (out / "d5_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    if summ["n_failures"] or not summ["rows_checked_cover_table"]:
        raise VerificationError(f"VerificationError: D5 independent check failed — {summ}")
    return 0


if __name__ == "__main__" and "--addendum" in sys.argv:
    try:
        sys.exit(addendum_main())
    except VerificationError as exc:
        print(exc, file=sys.stderr)
        sys.exit(14)

if __name__ == "__main__":
    try:
        sys.exit(main())
    except VerificationError as exc:
        print(exc, file=sys.stderr)
        sys.exit(14)
