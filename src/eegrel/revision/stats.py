"""Paired statistics for every preregistered comparison (prereg §6).

Unit = subject. Per comparison: n, mean and median paired difference, 95 % paired bootstrap CI of
the median difference (percentile, 10,000 resamples, numpy default_rng(2026)), two-sided Wilcoxon
signed-rank p (SciPy default zero handling), Holm within the family, and a leave-one-subject-out
influence check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BOOT_N = 10_000
BOOT_SEED = 2026


def paired_frame(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """Align two per-subject series; drop subjects undefined in either arm (prereg A4)."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    return j.replace([np.inf, -np.inf], np.nan).dropna()


def wilcoxon_p(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    return float(wilcoxon(d).pvalue)


def bootstrap_ci(
    d: np.ndarray, stat=np.median, n: int = BOOT_N, seed: int = BOOT_SEED, level: float = 0.95
) -> tuple[float, float]:
    d = np.asarray(d, float)
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = stat(d[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def compare(a: pd.Series, b: pd.Series) -> dict:
    """B - A for per-subject values (index = subject)."""
    j = paired_frame(a, b)
    d = (j["b"] - j["a"]).to_numpy()
    lo, hi = bootstrap_ci(d)
    return {
        "n": int(len(d)),
        "mean_a": float(j["a"].mean()) if len(j) else np.nan,
        "mean_b": float(j["b"].mean()) if len(j) else np.nan,
        "mean_diff": float(d.mean()) if len(d) else np.nan,
        "median_diff": float(np.median(d)) if len(d) else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        "wilcoxon_p": wilcoxon_p(d),
    }


def holm(pvalues: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (NaN stays NaN and does not count towards m)."""
    p = np.asarray(pvalues, float)
    ok = np.flatnonzero(~np.isnan(p))
    out = np.full(len(p), np.nan)
    m = len(ok)
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def loso(a: pd.Series, b: pd.Series) -> dict:
    """Leave-one-subject-out influence: range of median diff and p; does any subject flip the sign?"""
    j = paired_frame(a, b)
    full = np.median(j["b"] - j["a"]) if len(j) else np.nan
    rows = []
    for s in j.index:
        k = j.drop(index=s)
        d = (k["b"] - k["a"]).to_numpy()
        rows.append({"left_out": s, "median_diff": float(np.median(d)), "wilcoxon_p": wilcoxon_p(d)})
    t = pd.DataFrame(rows)
    if t.empty:
        return {"rows": [], "sign_flips": [], "p_min": np.nan, "p_max": np.nan}
    flips = t.loc[np.sign(t["median_diff"]) != np.sign(full), "left_out"].tolist()
    return {
        "rows": t.to_dict("records"),
        "sign_flips": flips,
        "p_min": float(t["wilcoxon_p"].min()),
        "p_max": float(t["wilcoxon_p"].max()),
        "median_diff_min": float(t["median_diff"].min()),
        "median_diff_max": float(t["median_diff"].max()),
        "left_out_max_p": (  # None when every leave-one-out p is undefined (all differences zero)
            t.loc[t["wilcoxon_p"].idxmax(), "left_out"] if t["wilcoxon_p"].notna().any() else None
        ),
    }


def family_table(rows: list[dict], alpha: float = 0.05) -> pd.DataFrame:
    """rows: dicts with at least 'wilcoxon_p'. Adds Holm-adjusted p and the decision."""
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["wilcoxon_p"].tolist())
    t["significant_holm"] = t["p_holm"] < alpha
    return t


def cluster_bootstrap_diff(
    values: pd.Series, groups: pd.Series, clusters: pd.Series, n: int = BOOT_N, seed: int = BOOT_SEED
) -> dict:
    """Difference in means (group True − group False) with a cluster (subject) bootstrap CI (F5)."""
    df = pd.DataFrame({"v": values.to_numpy(float), "g": groups.to_numpy(bool), "c": clusters.to_numpy()})
    df = df.dropna()

    def diff(d):
        a, b = d.loc[d["g"], "v"], d.loc[~d["g"], "v"]
        return float(a.mean() - b.mean()) if len(a) and len(b) else np.nan

    est = diff(df)
    ids = df["c"].unique()
    by = dict(iter(df.groupby("c")))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        boots.append(diff(pd.concat([by[c] for c in pick], ignore_index=True)))
    boots = np.asarray(boots, float)
    boots = boots[~np.isnan(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
    return {
        "diff": est,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_true": int(df["g"].sum()),
        "n_false": int((~df["g"]).sum()),
        "n_clusters": int(len(ids)),
        "n_boot_valid": int(len(boots)),
    }
