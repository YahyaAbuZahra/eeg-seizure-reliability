"""Exploratory data analysis on the preprocessed recordings (step 05).

Figures are designed to be reused in the paper and in discussions with the
clinical collaborator. Every figure has a matching CSV with the numbers.

  01_dataset_overview      hours, seizures and seizure durations per subject
  02_amplitude_by_subject  signal amplitude (std) per subject  -> need for normalisation
  03_psd_ictal_vs_inter    grand-average spectra, ictal vs inter-ictal
  04_band_change_heatmap   per-subject change in band power during seizures
  05_seizure_examples      18-channel traces around seizure onset (for the clinician)
  06_derivation_check      re-referenced chb12 files vs native bipolar chb12 files
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

from ..data.processed import ProcessedDataset  # noqa: E402

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ICTAL_C, INTER_C = "#c0392b", "#2c6e9b"
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


# ----------------------------------------------------------------------------- helpers
def _windows_inside(intervals, total_s, win_s, step_s):
    """Start times of windows lying fully inside any interval."""
    out = []
    for s, e in intervals:
        t = s
        while t + win_s <= min(e, total_s):
            out.append(t)
            t += step_s
    return out


def _interictal_starts(ds: ProcessedDataset, subject: str, n: int, win_s: float, rng, margin_s=3600):
    """Random windows from the subject's recordings, at least `margin_s` away from any seizure
    in the same file (files without seizures are always eligible)."""
    recs = ds.recordings[ds.recordings["subject"] == subject]
    cands = []
    for _, r in recs.iterrows():
        sz = ds.seizures_of(r.file)
        for _ in range(4):
            t = rng.uniform(10, r.duration_s - win_s - 10)
            if all(t + win_s < s - margin_s or t > e + margin_s for s, e in sz):
                cands.append((r.file, t))
    idx = rng.permutation(len(cands))[:n]
    return [cands[i] for i in idx]


def _psd(x: np.ndarray, sf: float):
    f, p = signal.welch(x, fs=sf, nperseg=int(2 * sf), axis=-1)
    keep = f <= 50
    return f[keep], p[..., keep]


def _band_power(f, p):
    return {b: p[..., (f >= lo) & (f < hi)].mean(axis=-1) for b, (lo, hi) in BANDS.items()}


# ----------------------------------------------------------------------------- figures
def fig_overview(ds: ProcessedDataset, out: Path) -> pd.DataFrame:
    rec, sz = ds.recordings, ds.seizures.copy()
    sz["duration_s"] = sz["end_s"] - sz["start_s"]
    tab = (rec.groupby("subject")["duration_s"].sum().div(3600).rename("hours").to_frame()
           .join(sz.groupby("subject").size().rename("n_seizures"))
           .join(sz.groupby("subject")["duration_s"].median().rename("median_seizure_s"))
           .fillna(0))
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    tab["hours"].plot.bar(ax=ax[0], color="#7f8c8d")
    ax[0].set(title="Recording hours per subject", ylabel="hours", xlabel="")
    tab["n_seizures"].plot.bar(ax=ax[1], color=ICTAL_C)
    ax[1].set(title="Seizures per subject", ylabel="count", xlabel="")
    ax[2].hist(sz["duration_s"], bins=np.logspace(np.log10(5), np.log10(800), 30), color=ICTAL_C)
    ax[2].set(xscale="log", title=f"Seizure duration (n={len(sz)})", xlabel="seconds", ylabel="count")
    ax[2].axvline(10, ls="--", c="k", lw=0.8)
    fig.savefig(out / "01_dataset_overview.png")
    plt.close(fig)
    tab.to_csv(out / "01_dataset_overview.csv")
    return tab


def fig_amplitude(ds: ProcessedDataset, out: Path) -> None:
    rec = ds.recordings.sort_values("subject")
    groups = [g["median_std_uv"].values for _, g in rec.groupby("subject")]
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.boxplot(groups, tick_labels=sorted(rec["subject"].unique()), showfliers=False)
    ax.set(ylabel="median channel std (µV)", title="Signal amplitude per subject (one point = one recording)")
    ax.tick_params(axis="x", rotation=90)
    fig.savefig(out / "02_amplitude_by_subject.png")
    plt.close(fig)
    rec.groupby("subject")["median_std_uv"].describe().to_csv(out / "02_amplitude_by_subject.csv")


def spectral_analysis(ds: ProcessedDataset, out: Path, win_s=4.0, n_inter=200, seed=0,
                      log: logging.Logger | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, curves = [], {}
    for subj in ds.subjects:
        ict, f = [], None
        for file in ds.seizures.loc[ds.seizures["subject"] == subj, "file"].unique():
            x, sf = ds.signal(file), ds.sfreq(file)
            for t in _windows_inside(ds.seizures_of(file), x.shape[1] / sf, win_s, win_s):
                a = int(t * sf)
                f, p = _psd(np.asarray(x[:, a:a + int(win_s * sf)]), sf)
                ict.append(p)
        inter = []
        for file, t in _interictal_starts(ds, subj, n_inter, win_s, rng):
            x, sf = ds.signal(file), ds.sfreq(file)
            a = int(t * sf)
            f, p = _psd(np.asarray(x[:, a:a + int(win_s * sf)]), sf)
            inter.append(p)
        if not ict or not inter:
            continue
        pi, pn = np.mean(ict, axis=0), np.mean(inter, axis=0)      # [channels, freqs]
        curves[subj] = (f, pi.mean(0), pn.mean(0))
        bi, bn = _band_power(f, pi.mean(0)), _band_power(f, pn.mean(0))
        rows.append({"subject": subj, "n_ictal_windows": len(ict), "n_inter_windows": len(inter),
                     **{f"log2_ratio_{b}": float(np.log2(bi[b] / bn[b])) for b in BANDS}})
        if log:
            log.info("  spectra %s: %d ictal / %d inter-ictal windows", subj, len(ict), len(inter))
    tab = pd.DataFrame(rows).set_index("subject")
    tab.to_csv(out / "04_band_change.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    for _, (f, pi, pn) in curves.items():
        ax.semilogy(f, pi, c=ICTAL_C, alpha=0.15, lw=0.7)
        ax.semilogy(f, pn, c=INTER_C, alpha=0.15, lw=0.7)
    f = next(iter(curves.values()))[0]
    geo_ictal = np.exp(np.mean([np.log(c[1]) for c in curves.values()], 0))
    geo_inter = np.exp(np.mean([np.log(c[2]) for c in curves.values()], 0))
    ax.semilogy(f, geo_ictal, c=ICTAL_C, lw=2.5, label="ictal")
    ax.semilogy(f, geo_inter, c=INTER_C, lw=2.5, label="inter-ictal")
    for lo, _ in BANDS.values():
        ax.axvline(lo, c="0.85", lw=0.6, zorder=0)
    ax.set(xlabel="frequency (Hz)", ylabel="power (µV²/Hz)", xlim=(0.5, 45),
           title="Power spectrum: thin = one subject, thick = geometric mean")
    ax.legend()
    fig.savefig(out / "03_psd_ictal_vs_inter.png")
    plt.close(fig)

    cols = [f"log2_ratio_{b}" for b in BANDS]
    fig, ax = plt.subplots(figsize=(5, 0.28 * len(tab) + 1.2))
    vals = tab[cols].to_numpy()               # the SAME matrix feeds colours and labels
    v = np.nanmax(np.abs(vals))
    im = ax.imshow(vals, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(BANDS)), list(BANDS))
    ax.set_yticks(range(len(tab)), tab.index)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:+.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="log2(ictal / inter-ictal power)")
    ax.set_title("Band-power change during seizures")
    fig.savefig(out / "04_band_change_heatmap.png")
    plt.close(fig)
    return tab


def fig_seizure_examples(ds: ProcessedDataset, out: Path, subjects: list[str], before=20, after=40):
    for subj in subjects:
        s = ds.seizures[ds.seizures["subject"] == subj]
        if s.empty:
            continue
        r = s.iloc[0]
        x, sf = ds.signal(r.file), ds.sfreq(r.file)
        a, b = max(0, int((r.start_s - before) * sf)), min(x.shape[1], int((r.start_s + after) * sf))
        seg = np.asarray(x[:, a:b])
        t = np.arange(a, b) / sf
        gap = 4 * np.median(seg.std(axis=1))
        fig, ax = plt.subplots(figsize=(12, 7))
        for c in range(seg.shape[0]):
            ax.plot(t, seg[c] - c * gap, c="k", lw=0.5)
        ax.axvspan(r.start_s, min(r.end_s, t[-1]), color=ICTAL_C, alpha=0.12, label="annotated seizure")
        ax.set_yticks([-c * gap for c in range(seg.shape[0])], ds.channels)
        ax.set(xlabel="time in recording (s)", title=f"{subj} · {r.file} · seizure onset {r.start_s:.0f} s",
               xlim=(t[0], t[-1]))
        ax.plot([t[0] + 1, t[0] + 1], [gap * 0.5, gap * 0.5 - 100], c=ICTAL_C, lw=2)
        ax.text(t[0] + 1.5, gap * 0.5 - 50, "100 µV", color=ICTAL_C, va="center")
        ax.legend(loc="upper right")
        fig.savefig(out / f"05_seizure_example_{subj}.png")
        plt.close(fig)


def derivation_check(ds: ProcessedDataset, out: Path) -> pd.DataFrame | None:
    rec = ds.recordings[ds.recordings["subject"] == "chb12"]
    if rec.empty or "derivation" not in rec:
        return None
    tab = rec.groupby("derivation")["median_std_uv"].describe()
    tab.to_csv(out / "06_derivation_check.csv")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for kind, color in (("bipolar", INTER_C), ("derived", ICTAL_C)):
        files = rec.loc[rec["derivation"] == kind, "file"]
        for file in files:
            x, sf = ds.signal(file), ds.sfreq(file)
            mid = x.shape[1] // 2
            f, p = _psd(np.asarray(x[:, mid:mid + int(60 * sf)]), sf)
            ax.semilogy(f, p.mean(0), c=color, alpha=0.4 if kind == "bipolar" else 0.9,
                        lw=0.7 if kind == "bipolar" else 1.8)
        ax.plot([], [], c=color, label=f"{kind} ({len(files)} files)")
    ax.set(xlabel="Hz", ylabel="µV²/Hz", xlim=(0.5, 45), title="chb12: re-referenced vs native bipolar files")
    ax.legend()
    fig.savefig(out / "06_derivation_check.png")
    plt.close(fig)
    return tab


def run_eda(ds: ProcessedDataset, out: Path, example_subjects: list[str], log: logging.Logger) -> None:
    out.mkdir(parents=True, exist_ok=True)
    steps = [
        ("01 overview", lambda: fig_overview(ds, out)),
        ("02 amplitude", lambda: fig_amplitude(ds, out)),
        ("03-04 spectra", lambda: spectral_analysis(ds, out, log=log)),
        ("05 seizure examples", lambda: fig_seizure_examples(ds, out, example_subjects)),
        ("06 derivation check", lambda: derivation_check(ds, out)),
    ]
    for name, fn in steps:
        log.info(name)
        fn()
