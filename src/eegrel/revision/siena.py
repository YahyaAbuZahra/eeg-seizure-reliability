"""Siena Scalp EEG Database — external validation data (prereg §8, Phase 4).

Source: PhysioNet `siena-scalp-eeg` v1.0.0 (Detti 2020, CC BY 4.0): 14 patients (PN00 … PN17, four
IDs absent), EDF at 512 Hz, referential 10-20 electrodes named in the old convention (T3/T4/T5/T6),
one `Seizures-list-PNxx.txt` per patient with registration and seizure clock times "HH.MM.SS".
These facts come from the PhysioNet project page and the PN00 seizure list; everything else is read
from the files at preprocessing time and written to `siena_report.md`.

Preprocessing is identical to CHB-MIT except where the data force a difference (prereg §8):
  1. electrodes -> the same 18 longitudinal bipolar pairs (V(anode) − V(cathode)); old names are
     aliases (T3→T7, T4→T8, T5→P7, T6→P8); no other alias is guessed;
  2. polyphase resampling to 256 Hz BEFORE filtering;
  3. the identical Butterworth 0.5–45 Hz zero-phase filter, then the same per-recording statistics
     (and, for causal models, the same past-only running normalisation cache);
  4. a recording missing > 2 of the 18 pairs is EXCLUDED; ≤ 2 missing pairs are set to 0 (= the
     channel median after normalisation) and flagged.
Gate e: more than half of the recordings excluded -> `SienaGateError`.
Gate f: no Siena signal is read before every Phase 2–3 checkpoint exists (`assert_models_frozen`).
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
TARGET_SFREQ = 256.0
MAX_MISSING_PAIRS = 2
_PATIENT_RE = re.compile(r"^PN\d+$")


class SienaGateError(RuntimeError):
    """Gates e/f of the revision pipeline (Siena)."""


# ----------------------------------------------------------------------------- gate f
def required_checkpoints(results_root: Path) -> list[Path]:
    from ..config import load_config
    from .runs import ALL_MODELS, FOLDS, MODELS, SEEDS

    out = []
    for m in ALL_MODELS:
        run_name = load_config(MODELS[m].config)["run_name"]
        for s in SEEDS:
            for k in FOLDS:
                out.append(Path(results_root) / "runs" / f"{run_name}_s{s}" / f"fold_{k}" / "model.pt")
    return out


def assert_models_frozen(results_root: Path) -> None:
    """Prereg §1: Siena signals are not loaded before ALL Phase 2–3 checkpoints exist (gate f)."""
    missing = [p for p in required_checkpoints(results_root) if not p.exists()]
    if missing:
        shown = "\n  ".join(str(p) for p in missing[:10])
        raise SienaGateError(
            f"gate f: {len(missing)} Phase 2-3 checkpoint(s) missing — Siena signals may not "
            f"be loaded yet (prereg §1). First missing:\n  {shown}"
        )


# ----------------------------------------------------------------------------- annotations
def clock_s(text: str) -> float:
    """'19.39.33' / '19:39:33' / '19.39.33.5' -> seconds after midnight."""
    parts = re.findall(r"\d+(?:,\d+)?", text.strip())
    if len(parts) < 3:
        raise ValueError(f"not a clock time: {text!r}")
    h, m, s = (float(p.replace(",", ".")) for p in parts[:3])
    return h * 3600 + m * 60 + s


_KEYS = [
    ("reg_start", re.compile(r"registration\s+start(\s+time)?\s*[:=]\s*(.+)", re.I)),
    ("reg_end", re.compile(r"registration\s+end(\s+time)?\s*[:=]\s*(.+)", re.I)),
    ("start", re.compile(r"(seizure\s+)?start(\s+time)?\s*[:=]\s*(.+)", re.I)),
    ("end", re.compile(r"(seizure\s+)?end(\s+time)?\s*[:=]\s*(.+)", re.I)),
]


def parse_seizure_list(text: str) -> dict:
    """Seizures-list-PNxx.txt -> {"sfreq", "channels", "seizures": [...]}; each seizure has
    n, file, reg_start, reg_end, start, end."""
    out: dict = {"sfreq": None, "channels": [], "seizures": []}
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.search(r"sampling\s+rate\s*:\s*([\d.]+)", line, re.I)
        if m:
            out["sfreq"] = float(m.group(1))
            continue
        m = re.match(r"channel\s+\d+\s*:\s*(.+)$", line, re.I)
        if m:
            out["channels"].append(m.group(1).strip())
            continue
        m = re.match(r"seizure\s+n\.?\s*(\d+)", line, re.I)
        if m:
            cur = {"n": int(m.group(1))}
            out["seizures"].append(cur)
            continue
        m = re.match(r"file\s*name\s*[:=]\s*(\S+)", line, re.I)
        if m:
            if cur is None or "file" in cur:  # a block without "Seizure n" header
                cur = {"n": len(out["seizures"]) + 1}
                out["seizures"].append(cur)
            cur["file"] = m.group(1).strip()
            continue
        if cur is None:
            continue
        for key, rx in _KEYS:
            if key in ("start", "end") and line.lower().startswith("registration"):
                continue
            mm = rx.match(line)
            if mm and key not in cur:
                try:
                    cur[key] = clock_s(mm.groups()[-1])
                except ValueError:
                    cur.setdefault("problems", []).append(f"unparsable {key}: {line!r}")
                break
    return out


def seizure_offsets(sz: dict, file_start_clock_s: float | None) -> tuple[float, float]:
    """Seizure onset / offset in seconds from the start of its file (midnight roll-over handled)."""
    ref = sz.get("reg_start", file_start_clock_s)
    if ref is None or "start" not in sz or "end" not in sz:
        raise ValueError(f"seizure {sz.get('n')}: missing times")
    on = (sz["start"] - ref) % 86400
    off = (sz["end"] - ref) % 86400
    if off < on:
        off += 86400
    return on, off


# ----------------------------------------------------------------------------- montage
def normalise_label(label: str) -> str:
    s = label.strip().upper()
    s = re.sub(r"^(EEG|EKG|ECG)\s+", "", s)
    s = re.sub(r"[-_ ]?(REF|AVG|LE)$", "", s)
    s = s.replace(" ", "")
    return ALIASES.get(s, s)


def map_pairs(labels: list[str], pairs: list[str]) -> dict:
    """{"pairs": [(anode_idx, cathode_idx) | None], "missing": [...], "electrodes": {...},
    "unused": [...]}."""
    idx: dict[str, int] = {}
    for i, lab in enumerate(labels):
        e = normalise_label(lab)
        if e not in idx:
            idx[e] = i
    out_pairs, missing, used = [], [], set()
    for p in pairs:
        a, b = (x.upper() for x in p.split("-"))
        if a in idx and b in idx:
            out_pairs.append((idx[a], idx[b]))
            used |= {a, b}
        else:
            out_pairs.append(None)
            missing.append(p)
    unused = [lab for lab in labels if normalise_label(lab) not in used]
    return {
        "pairs": out_pairs,
        "missing": missing,
        "electrodes": {k: labels[v] for k, v in idx.items()},
        "unused": unused,
    }


def resample_to(x: np.ndarray, sfreq: float, target: float = TARGET_SFREQ) -> np.ndarray:
    """Polyphase resampling along the last axis (anti-aliasing FIR included)."""
    from scipy import signal

    if abs(sfreq - target) < 1e-9:
        return x
    fr = Fraction(target / sfreq).limit_denominator(1000)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=-1)


# ----------------------------------------------------------------------------- one recording
def preprocess_file(edf: str, out_npy: str, pairs: list[str], pp_cfg: dict, overwrite: bool = False) -> dict:
    import mne

    from ..data.preprocess import apply_filters, design_filters

    out = Path(out_npy)
    meta_path = out.with_suffix(".json")
    if out.exists() and meta_path.exists() and not overwrite:
        return {**json.loads(meta_path.read_text()), "status": "cached"}
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
    labels = list(raw.ch_names)
    sfreq = float(raw.info["sfreq"])
    mp = map_pairs(labels, pairs)
    base = {
        "labels": ";".join(labels),
        "missing_pairs": ";".join(mp["missing"]),
        "n_missing_pairs": len(mp["missing"]),
        "unused_labels": ";".join(mp["unused"]),
        "orig_sfreq": sfreq,
        "meas_time": raw.info["meas_date"].strftime("%H:%M:%S") if raw.info.get("meas_date") else None,
    }
    if len(mp["missing"]) > MAX_MISSING_PAIRS:
        return {**base, "status": "excluded", "error": f"{len(mp['missing'])} of {len(pairs)} pairs missing"}
    need = sorted({i for pr in mp["pairs"] if pr for i in pr})
    block = raw.get_data(picks=need) * 1e6  # V -> uV
    row = {i: k for k, i in enumerate(need)}
    x = np.zeros((len(pairs), block.shape[1]), dtype=np.float64)
    for c, pr in enumerate(mp["pairs"]):
        if pr:
            x[c] = block[row[pr[0]]] - block[row[pr[1]]]
    x = resample_to(x, sfreq)  # prereg §8: before filtering
    x = apply_filters(x, design_filters(TARGET_SFREQ, pp_cfg["filter"])).astype(np.float32)
    for c, pr in enumerate(mp["pairs"]):  # missing pair = exactly 0
        if pr is None:
            x[c] = 0.0
    q25, med, q75 = np.percentile(x, [25, 50, 75], axis=1)
    iqr = q75 - q25
    iqr[[pr is None for pr in mp["pairs"]]] = 1.0  # neutral scale for zeroed pairs
    meta = {
        **base,
        "sfreq": TARGET_SFREQ,
        "n_samples": int(x.shape[1]),
        "duration_s": x.shape[1] / TARGET_SFREQ,
        "stats": {"median": med.tolist(), "iqr": iqr.tolist(), "std": x.std(axis=1).tolist()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, x)
    meta_path.write_text(json.dumps(meta))
    return {**meta, "status": "ok"}


# ----------------------------------------------------------------------------- catalogue + driver
def build_catalogue(raw_dir: Path) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Recordings (one row per EDF) and the raw seizure entries of every patient's list."""
    recs, entries, problems = [], [], []
    for pdir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir() and _PATIENT_RE.match(p.name)):
        edfs = sorted(pdir.glob("*.edf"))
        for e in edfs:
            recs.append({"case": pdir.name, "subject": pdir.name, "file": e.name, "edf_path": str(e)})
        lists = sorted(pdir.glob("Seizures-list-*.txt"))
        if not lists:
            problems.append({"subject": pdir.name, "problem": "no Seizures-list file"})
            continue
        parsed = parse_seizure_list(lists[0].read_text(errors="replace"))
        names = {e.name for e in edfs}
        for sz in parsed["seizures"]:
            f = sz.get("file")
            if f not in names:
                alt = f"{f}.edf" if f and not f.endswith(".edf") else None
                if alt in names:
                    f = alt
                elif len(names) == 1:
                    problems.append(
                        {
                            "subject": pdir.name,
                            "problem": f"seizure {sz['n']}: file {sz.get('file')!r} "
                            f"not found, assigned to the only EDF {next(iter(names))}",
                        }
                    )
                    f = next(iter(names))
                else:
                    problems.append(
                        {
                            "subject": pdir.name,
                            "problem": f"seizure {sz['n']}: file {sz.get('file')!r} "
                            "not found — seizure not used",
                        }
                    )
                    continue
            entries.append({"subject": pdir.name, **{k: v for k, v in sz.items() if k != "file"}, "file": f})
            for pr in sz.get("problems", []):
                problems.append({"subject": pdir.name, "problem": f"seizure {sz['n']}: {pr}"})
    return pd.DataFrame(recs), entries, problems


def preprocess_siena(
    raw_dir: Path,
    out_dir: Path,
    results_root: Path,
    pairs: list[str],
    pp_cfg: dict,
    log: logging.Logger,
    n_jobs: int = 4,
    overwrite: bool = False,
    check_models: bool = True,
) -> pd.DataFrame:
    if check_models:
        assert_models_frozen(results_root)  # gate f
    rec, entries, problems = build_catalogue(raw_dir)
    if rec.empty:
        raise SienaGateError(f"no Siena EDF files under {raw_dir}")
    sig = Path(out_dir) / "signals"
    results: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = {
            pool.submit(
                preprocess_file,
                r.edf_path,
                str(sig / r.case / (Path(r.file).stem + ".npy")),
                pairs,
                pp_cfg,
                overwrite,
            ): i
            for i, r in rec.iterrows()
        }
        for k, fut in enumerate(as_completed(futs), start=1):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as exc:  # unreadable file: excluded, reported
                results[i] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            log.info("  Siena %d / %d  %s  %s", k, len(futs), rec.loc[i, "file"], results[i]["status"])
    meta = pd.DataFrame.from_dict(results, orient="index").sort_index()
    rec = rec.join(meta.drop(columns=["stats"], errors="ignore"))
    rec["npy_path"] = [
        str(sig / c / (Path(f).stem + ".npy")) for c, f in zip(rec.case, rec.file, strict=True)
    ]

    # seizures in seconds from file start, checked against the recording length
    dur = dict(zip(rec["file"], rec.get("duration_s", pd.Series(dtype=float)), strict=False))
    szs = []
    for e in entries:
        try:
            on, off = seizure_offsets(e, None)
        except ValueError as exc:
            problems.append({"subject": e["subject"], "problem": str(exc)})
            continue
        d = dur.get(e["file"])
        if d is not None and not np.isnan(d):
            if on >= d:
                problems.append(
                    {
                        "subject": e["subject"],
                        "problem": f"seizure {e['n']} in {e['file']}: onset "
                        f"{on:.0f} s beyond the recording ({d:.0f} s) — not used",
                    }
                )
                continue
            if off > d:
                problems.append(
                    {
                        "subject": e["subject"],
                        "problem": f"seizure {e['n']} in {e['file']}: offset "
                        f"{off:.0f} s clipped to the recording end ({d:.0f} s)",
                    }
                )
                off = d
        szs.append(
            {
                "case": e["subject"],
                "subject": e["subject"],
                "file": e["file"],
                "seizure_idx": e["n"],
                "start_s": on,
                "end_s": off,
            }
        )
    sz = pd.DataFrame(szs, columns=["case", "subject", "file", "seizure_idx", "start_s", "end_s"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.to_csv(out_dir / "recordings.csv", index=False)
    sz.to_csv(out_dir / "seizures.csv", index=False)
    (out_dir / "channels.json").write_text(json.dumps(pairs))
    pd.DataFrame(problems, columns=["subject", "problem"]).to_csv(
        out_dir / "annotation_problems.csv", index=False
    )
    (out_dir / "siena_report.md").write_text(report(rec, sz, problems), encoding="utf-8")

    n_bad = int((~rec["status"].isin(["ok", "cached"])).sum())
    if n_bad > len(rec) / 2:  # gate e
        raise SienaGateError(
            f"gate e: {n_bad} of {len(rec)} Siena recordings excluded by the montage rule "
            f"(> half). See {out_dir / 'siena_report.md'}"
        )
    return rec


def report(rec: pd.DataFrame, sz: pd.DataFrame, problems: list[dict]) -> str:
    ok = rec[rec["status"].isin(["ok", "cached"])]
    lines = [
        "# Siena preprocessing report",
        "",
        f"- Recordings: {len(rec)}; used: **{len(ok)}**; excluded: {len(rec) - len(ok)}",
        f"- Subjects with ≥ 1 used recording: {ok['subject'].nunique()}",
        f"- Hours used: **{ok['duration_s'].sum() / 3600:.2f}**" if "duration_s" in ok else "- Hours: n/a",
        f"- Seizures used: **{int(sz['file'].isin(ok['file']).sum())}** (of {len(sz)} parsed)",
        f"- Original sampling rates: {sorted(set(rec.get('orig_sfreq', pd.Series(dtype=float)).dropna()))}",
        "",
        "## Recordings",
        "",
        "| subject | file | status | missing pairs | unused labels |",
        "|---|---|---|---|---|",
    ]
    for _, r in rec.iterrows():
        lines.append(
            f"| {r.subject} | {r.file} | {r.status} | {r.get('missing_pairs', '') or '—'} | "
            f"{r.get('unused_labels', '') or '—'} |"
        )
    lines += ["", "## Annotation problems", ""] + (
        [f"- {p['subject']}: {p['problem']}" for p in problems] or ["- none"]
    )
    return "\n".join(lines) + "\n"
