"""Step 04 — turn raw EDF files into analysis-ready continuous arrays.

For every recording:
  1. map channels onto the 18-pair montage (bipolar or derived, see montage.py)
  2. convert V -> uV
  3. zero-phase Butterworth band-pass (+ notch when needed)
  4. store as float32 array [n_channels, n_samples]   (signals/<case>/<file>.npy)
  5. store per-channel robust statistics + quality flags (recordings.csv)

What is deliberately NOT done here:
  * no windowing, no balancing, no normalisation — those are modelling choices
    made later, so this step can be reused by every experiment;
  * no recording is split — continuous data is kept for clinical evaluation.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

from .channels import read_edf_labels
from .montage import MontageError, resolve_montage
from .summary_parser import parse_summary_file

_CASE_RE = re.compile(r"^chb\d+$")


# --------------------------------------------------------------------------- filters
def design_filters(sfreq: float, fcfg: dict[str, Any]) -> list[np.ndarray]:
    """Return second-order sections for band-pass and notch filters."""
    nyq = sfreq / 2
    lo, hi = fcfg["highpass_hz"], fcfg["lowpass_hz"]
    if not 0 < lo < hi < nyq:
        raise ValueError(f"invalid band {lo}-{hi} Hz for sfreq {sfreq}")
    sos = [signal.butter(fcfg["order"], [lo, hi], btype="bandpass", fs=sfreq, output="sos")]
    for f0 in fcfg.get("notch_hz", []):
        if f0 < hi:                      # above the low-pass it is already removed
            b, a = signal.iirnotch(f0, fcfg.get("notch_quality", 30.0), fs=sfreq)
            sos.append(signal.tf2sos(b, a))
    return sos


def apply_filters(x: np.ndarray, sos_list: list[np.ndarray]) -> np.ndarray:
    for sos in sos_list:
        x = signal.sosfiltfilt(sos, x, axis=-1)
    return x


# --------------------------------------------------------------------------- one file
def preprocess_recording(edf: Path, ds_cfg: dict, pp_cfg: dict) -> tuple[np.ndarray, dict]:
    import mne

    mcfg = ds_cfg["montage"]
    labels = read_edf_labels(edf)
    sources = resolve_montage(labels, mcfg["pairs"], mcfg.get("electrode_aliases"),
                              mcfg.get("reference_suffixes"))

    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    needed = sorted({s.index_a for s in sources} | {s.index_b for s in sources if s.index_b is not None})
    block = raw.get_data(picks=needed) * 1e6                 # V -> uV
    row = {idx: k for k, idx in enumerate(needed)}

    x = np.empty((len(sources), block.shape[1]), dtype=np.float64)
    for c, s in enumerate(sources):
        x[c] = block[row[s.index_a]] if s.mode == "bipolar" else block[row[s.index_a]] - block[row[s.index_b]]

    x = apply_filters(x, design_filters(sfreq, pp_cfg["filter"])).astype(pp_cfg["output"]["dtype"])

    q = pp_cfg["quality"]
    std = x.std(axis=1)
    q25, med, q75 = np.percentile(x, [25, 50, 75], axis=1)
    meta = {
        "sfreq": sfreq,
        "n_samples": int(x.shape[1]),
        "duration_s": x.shape[1] / sfreq,
        "derivation": "derived" if any(s.mode == "derived" for s in sources) else "bipolar",
        "source_labels": ";".join(
            labels[s.index_a] if s.mode == "bipolar" else f"{labels[s.index_a]}-{labels[s.index_b]}"
            for s in sources),
        "flat_channels": ";".join(s.pair for s, sd in zip(sources, std, strict=True)
                                  if sd < q["flat_std_uv"]),
        "pct_high_amplitude": float(100 * (np.abs(x) > q["high_amplitude_uv"]).mean()),
        "median_std_uv": float(np.median(std)),
        "stats": {"median": med.tolist(), "iqr": (q75 - q25).tolist(), "std": std.tolist()},
    }
    return x, meta


def _worker(edf: str, out_npy: str, ds_cfg: dict, pp_cfg: dict, overwrite: bool) -> dict:
    out = Path(out_npy)
    meta_path = out.with_suffix(".json")
    if out.exists() and meta_path.exists() and not overwrite:
        return {**json.loads(meta_path.read_text()), "status": "cached"}
    try:
        x, meta = preprocess_recording(Path(edf), ds_cfg, pp_cfg)
    except (MontageError, ValueError, OSError) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, x)
    meta_path.write_text(json.dumps(meta))
    return {**meta, "status": "ok"}


# --------------------------------------------------------------------------- catalogue
def build_catalogue(raw_dir: Path, ds_cfg: dict, cases: list[str] | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """List recordings + seizures and apply the annotation policy of ADR 0002."""
    same = ds_cfg["subjects"]["same_subject"]
    recs, szs, excluded = [], [], []
    for case_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and _CASE_RE.match(p.name)):
        case = case_dir.name
        if cases and case not in cases:
            continue
        summary = case_dir / f"{case}-summary.txt"
        records = {r.file_name: r for r in parse_summary_file(summary)[0]} if summary.exists() else {}
        for edf in sorted(case_dir.glob("*.edf")):
            rec = records.get(edf.name)
            has_sz_file = edf.with_name(edf.name + ".seizures").exists()
            if rec is None and has_sz_file:
                excluded.append({"case": case, "file": edf.name,
                                 "reason": "not in summary but has .seizures file"})
                continue
            seizures = rec.seizures if rec else []
            recs.append({"case": case, "subject": same.get(case, case), "file": edf.name,
                         "edf_path": str(edf), "n_seizures": len(seizures),
                         "annotation_source": "summary" if rec else "unlisted_no_seizure_file"})
            szs += [{"case": case, "subject": same.get(case, case), "file": edf.name,
                     "seizure_idx": k, "start_s": s, "end_s": e}
                    for k, (s, e) in enumerate(seizures, start=1)]
    return (pd.DataFrame(recs), pd.DataFrame(szs, columns=["case", "subject", "file", "seizure_idx",
                                                            "start_s", "end_s"]),
            pd.DataFrame(excluded, columns=["case", "file", "reason"]))


# --------------------------------------------------------------------------- driver
def run_preprocessing(ds_cfg: dict, pp_cfg: dict, raw_dir: Path, out_dir: Path, logger: logging.Logger,
                      n_jobs: int = 8, cases: list[str] | None = None, overwrite: bool = False
                      ) -> pd.DataFrame:
    rec_df, sz_df, excl_df = build_catalogue(raw_dir, ds_cfg, cases)
    logger.info("Catalogue: %d recordings, %d seizures, %d excluded", len(rec_df), len(sz_df), len(excl_df))
    sig_dir = out_dir / "signals"

    results: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = {pool.submit(_worker, r.edf_path, str(sig_dir / r.case / (Path(r.file).stem + ".npy")),
                            ds_cfg, pp_cfg, overwrite): i
                for i, r in rec_df.iterrows()}
        for k, fut in enumerate(as_completed(futs), start=1):
            results[futs[fut]] = fut.result()
            if k % 50 == 0 or k == len(futs):
                logger.info("  processed %d / %d", k, len(futs))

    meta = pd.DataFrame.from_dict(results, orient="index").sort_index()
    rec_df = rec_df.join(meta.drop(columns=["stats"], errors="ignore"))
    rec_df["npy_path"] = [str(sig_dir / c / (Path(f).stem + ".npy")) for c, f in zip(rec_df.case, rec_df.file,
                                                                                    strict=True)]
    failed = rec_df[rec_df["status"] == "error"]
    for _, r in failed.iterrows():
        logger.warning("FAILED %s: %s", r.file, r.error)

    out_dir.mkdir(parents=True, exist_ok=True)
    rec_df.to_csv(out_dir / "recordings.csv", index=False)
    sz_df.to_csv(out_dir / "seizures.csv", index=False)
    excl_df.to_csv(out_dir / "excluded.csv", index=False)
    (out_dir / "channels.json").write_text(json.dumps(ds_cfg["montage"]["pairs"]))
    (out_dir / "preprocess_report.md").write_text(_report(rec_df, sz_df, excl_df, pp_cfg), encoding="utf-8")
    return rec_df


def _report(rec_df: pd.DataFrame, sz_df: pd.DataFrame, excl_df: pd.DataFrame, pp_cfg: dict) -> str:
    ok = rec_df[rec_df["status"].isin(["ok", "cached"])]
    f = pp_cfg["filter"]
    lines = [
        f"# Preprocessing report — `{pp_cfg['tag']}`", "",
        f"- Filter: Butterworth order {f['order']}, {f['highpass_hz']}-{f['lowpass_hz']} Hz, zero-phase; "
        f"notch {[n for n in f.get('notch_hz', []) if n < f['lowpass_hz']] or 'none'}",
        f"- Recordings processed: **{len(ok)} / {len(rec_df)}** "
        f"(failed: {int((rec_df['status'] == 'error').sum())}, excluded before processing: {len(excl_df)})",
        f"- Derived (re-referenced) recordings: {int((ok['derivation'] == 'derived').sum())}",
        f"- Seizure-free files kept from unlisted annotations: "
        f"{int((ok['annotation_source'] == 'unlisted_no_seizure_file').sum())}",
        f"- Total hours: **{ok['duration_s'].sum() / 3600:.1f}** · seizures: **{len(sz_df)}**",
        f"- Recordings with ≥1 flat channel: {int((ok['flat_channels'].fillna('') != '').sum())}",
        "", "## Recordings with the most extreme-amplitude samples", "",
        "| case | file | % samples above threshold | median std (uV) |", "|---|---|---|---|",
    ]
    for _, r in ok.nlargest(10, "pct_high_amplitude").iterrows():
        lines.append(f"| {r.case} | {r.file} | {r.pct_high_amplitude:.3f} | {r.median_std_uv:.1f} |")
    return "\n".join(lines) + "\n"
