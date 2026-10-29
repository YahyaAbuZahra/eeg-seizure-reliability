"""Dataset audit: verify CHB-MIT from the raw files before using it.

Principle: nothing about the dataset is assumed. Every fact we later rely on
(channel set, seizure times, sampling rate, durations, duplicated subjects,
redundant channels) is measured here from the raw files and written to
``data/interim/audit/``.

Outputs
  recordings.csv   one row per EDF file (metadata + channel coverage + issues)
  seizures.csv     one row per annotated seizure
  redundancy.csv   empirical correlation for suspected redundant channels
  cases.csv        one row per case (per-patient totals)
  audit_report.md  human-readable summary for the lab notebook / paper
  run_manifest.json provenance
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .channels import classify_label, duplicates, normalize_label, read_edf_labels
from .summary_parser import parse_subject_info, parse_summary_file

_CASE_RE = re.compile(r"^chb\d+$")


def _subject_of(case: str, same_subject: dict[str, str]) -> str:
    return same_subject.get(case, case)


def _corr(raw, i: int, j: int, n: int) -> float:
    x, y = raw.get_data(picks=[i, j], start=0, stop=n)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def audit_recording(edf: Path, cfg: dict[str, Any]) -> tuple[dict, list[dict]]:
    """Inspect one EDF file; return a metadata row and redundancy rows."""
    import mne  # imported lazily so the parser can be tested without MNE

    canonical = [normalize_label(c) for c in cfg["channels"]["canonical_bipolar"]]
    canon_set = set(canonical)
    patterns = cfg["channels"]["non_eeg_patterns"]

    labels = read_edf_labels(edf)
    norm = [normalize_label(x) for x in labels]
    classes = [classify_label(x, canon_set, patterns) for x in labels]
    present = {n for n, c in zip(norm, classes, strict=True) if c == "canonical"}

    row: dict[str, Any] = {
        "file": edf.name,
        "n_channels_header": len(labels),
        "n_canonical_present": len(present),
        "missing_canonical": ";".join(c for c in canonical if c not in present),
        "non_eeg_labels": ";".join(lab for lab, c in zip(labels, classes, strict=True) if c == "non_eeg"),
        "other_labels": ";".join(lab for lab, c in zip(labels, classes, strict=True) if c == "other"),
        "duplicate_labels": ";".join(duplicates(labels)),
        "has_seizures_file": edf.with_name(edf.name + ".seizures").exists(),
    }

    red_rows: list[dict] = []
    try:
        raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        row.update(sfreq=sfreq, n_samples=int(raw.n_times),
                   duration_s=raw.n_times / sfreq, read_error="")
        n = int(cfg["audit"]["redundancy_check_seconds"] * sfreq)
        for chk in cfg["channels"]["redundancy_checks"]:
            a, b = normalize_label(chk["a"]), normalize_label(chk["b"])
            ia = [k for k, x in enumerate(norm) if x == a]
            ib = [k for k, x in enumerate(norm) if x == b]
            if a == b:          # duplicated label: compare first two occurrences
                pair = (ia[0], ia[1]) if len(ia) >= 2 else None
            else:
                pair = (ia[0], ib[0]) if ia and ib else None
            if pair:
                red_rows.append({
                    "file": edf.name, "a": chk["a"], "b": chk["b"],
                    "expected_r": chk["expected_r"],
                    "observed_r": _corr(raw, pair[0], pair[1], min(n, raw.n_times)),
                })
    except Exception as exc:  # keep auditing other files, but record failure
        row.update(sfreq=np.nan, n_samples=np.nan, duration_s=np.nan,
                   read_error=f"{type(exc).__name__}: {exc}")
    return row, red_rows


def run_audit(cfg: dict[str, Any], raw_dir: Path, out_dir: Path,
              logger: logging.Logger, cases: list[str] | None = None) -> dict[str, pd.DataFrame]:
    same_subject = cfg["subjects"]["same_subject"]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cases = sorted(p.name for p in raw_dir.iterdir() if p.is_dir() and _CASE_RE.match(p.name))
    if cases:
        all_cases = [c for c in all_cases if c in cases]
    if not all_cases:
        raise FileNotFoundError(f"No chbXX folders found in {raw_dir}")
    logger.info("Found %d case folders in %s", len(all_cases), raw_dir)

    subj_info_path = raw_dir / "SUBJECT-INFO"
    subj_info = parse_subject_info(subj_info_path) if subj_info_path.exists() else {}

    rec_rows, sz_rows, red_rows, summary_issues = [], [], [], []
    for case in all_cases:
        case_dir = raw_dir / case
        summary_path = case_dir / f"{case}-summary.txt"
        records, declared_sfreq = (parse_summary_file(summary_path)
                                   if summary_path.exists() else ([], None))
        if not summary_path.exists():
            summary_issues.append({"case": case, "issue": "summary file missing"})
        by_name = {r.file_name: r for r in records}
        on_disk = {p.name: p for p in sorted(case_dir.glob("*.edf"))}

        for name in sorted(set(by_name) | set(on_disk)):
            rec = by_name.get(name)
            row: dict[str, Any] = {
                "case": case,
                "subject": _subject_of(case, same_subject),
                "file": name,
                "in_summary": rec is not None,
                "on_disk": name in on_disk,
                "summary_sfreq": declared_sfreq,
                "n_seizures_summary": rec.n_seizures_declared if rec else np.nan,
                "summary_issues": "; ".join(rec.issues) if rec else "not in summary",
            }
            if name in on_disk:
                meta, reds = audit_recording(on_disk[name], cfg)
                row.update(meta)
                red_rows.extend({"case": case, **r} for r in reds)
            rec_rows.append(row)

            for k, (s, e) in enumerate(rec.seizures if rec else [], start=1):
                dur = row.get("duration_s", np.nan)
                sz_rows.append({
                    "case": case, "subject": row["subject"], "file": name,
                    "seizure_idx": k, "start_s": s, "end_s": e, "duration_s": e - s,
                    "within_recording": bool(e <= dur) if pd.notna(dur) else np.nan,
                })
        logger.info("  %s: %d files on disk, %d in summary, %d seizures",
                    case, len(on_disk), len(by_name),
                    sum(len(r.seizures) for r in records))

    rec_df = pd.DataFrame(rec_rows)
    sz_df = pd.DataFrame(sz_rows, columns=["case", "subject", "file", "seizure_idx",
                                           "start_s", "end_s", "duration_s", "within_recording"])
    red_df = pd.DataFrame(red_rows, columns=["case", "file", "a", "b", "expected_r", "observed_r"])

    # consistency: summary says seizures <-> .seizures annotation file exists
    if "has_seizures_file" in rec_df:
        has_sz = rec_df["n_seizures_summary"].fillna(0) > 0
        rec_df["seizure_annotation_mismatch"] = (
            rec_df["on_disk"] & (has_sz != rec_df["has_seizures_file"].fillna(False).astype(bool)))

    case_df = _per_case(rec_df, sz_df, subj_info)

    rec_df.to_csv(out_dir / "recordings.csv", index=False)
    sz_df.to_csv(out_dir / "seizures.csv", index=False)
    red_df.to_csv(out_dir / "redundancy.csv", index=False)
    case_df.to_csv(out_dir / "cases.csv", index=False)
    pd.DataFrame(summary_issues, columns=["case", "issue"]).to_csv(
        out_dir / "case_issues.csv", index=False)
    (out_dir / "audit_report.md").write_text(
        build_report(rec_df, sz_df, red_df, case_df, cfg, summary_issues), encoding="utf-8")
    logger.info("Audit written to %s", out_dir)
    return {"recordings": rec_df, "seizures": sz_df, "redundancy": red_df, "cases": case_df}


def _per_case(rec_df: pd.DataFrame, sz_df: pd.DataFrame, subj_info: dict) -> pd.DataFrame:
    disk = rec_df[rec_df["on_disk"]]
    g = disk.groupby("case").agg(
        subject=("subject", "first"),
        n_files=("file", "count"),
        hours=("duration_s", lambda s: s.sum() / 3600),
        files_all_canonical=("missing_canonical", lambda s: int((s == "").sum())),
    )
    sz = sz_df.groupby("case").agg(n_seizures=("seizure_idx", "count"),
                                   seizure_min=("duration_s", lambda s: s.sum() / 60),
                                   shortest_s=("duration_s", "min"),
                                   longest_s=("duration_s", "max"))
    out = g.join(sz, how="left").fillna({"n_seizures": 0, "seizure_min": 0})
    out["ictal_pct"] = 100 * out["seizure_min"] / (out["hours"] * 60)
    out["sex"] = [subj_info.get(c, {}).get("sex") for c in out.index]
    out["age"] = [subj_info.get(c, {}).get("age") for c in out.index]
    return out.reset_index()


def _md_table(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_report(rec_df, sz_df, red_df, case_df, cfg, summary_issues) -> str:
    disk = rec_df[rec_df["on_disk"]]
    tol = cfg["audit"]["correlation_tolerance"]
    total_h = disk["duration_s"].sum() / 3600
    sz_min = sz_df["duration_s"].sum() / 60 if not sz_df.empty else 0.0
    L = ["# CHB-MIT Data Audit Report", ""]

    L += ["## 1. Overview", "",
          f"- Cases (folders): **{rec_df['case'].nunique()}**",
          f"- Distinct subjects (after merging same-subject cases): **{rec_df['subject'].nunique()}**",
          f"- EDF files on disk: **{len(disk)}**",
          f"- Total recording: **{total_h:.1f} h**",
          f"- Annotated seizures: **{len(sz_df)}** ({sz_min:.1f} min, "
          f"{100 * sz_min / (total_h * 60) if total_h else 0:.3f}% of recording time)",
          f"- Sampling rates found: {sorted(disk['sfreq'].dropna().unique().tolist())}", ""]

    L += ["## 2. Per-case summary", "", _md_table(case_df)]

    if not sz_df.empty:
        d = sz_df["duration_s"]
        L += ["## 3. Seizure durations", "",
              f"- min {d.min():.0f} s · median {d.median():.0f} s · max {d.max():.0f} s",
              f"- seizures shorter than 10 s: **{int((d < 10).sum())}**",
              f"- seizures ending after recording end: "
              f"**{int((sz_df['within_recording'] == False).sum())}**", ""]  # noqa: E712

    full = int((disk["missing_canonical"] == "").sum())
    L += ["## 4. Channel coverage", "",
          f"- Files containing all {len(cfg['channels']['canonical_bipolar'])} canonical channels: "
          f"**{full} / {len(disk)}**", ""]
    cols = ["case", "file", "n_canonical_present", "missing_canonical"]
    missing = disk[disk["missing_canonical"] != ""][cols]
    L += ["Files missing canonical channels:", "", _md_table(missing)]
    dup = disk[disk["duplicate_labels"] != ""].groupby("duplicate_labels")["file"].count()
    L += ["Duplicated labels (label -> number of files):", "",
          _md_table(dup.reset_index().rename(columns={"file": "n_files"}))]

    L += ["## 5. Redundant-channel hypotheses (measured, not assumed)", ""]
    if not red_df.empty:
        for (a, b, exp), grp in red_df.groupby(["a", "b", "expected_r"]):
            r = grp["observed_r"].dropna()
            ok = (np.sign(r) == np.sign(exp)) & (r.abs() >= tol)
            L.append(f"- `{a}` vs `{b}` (expected r = {exp:+.0f}): tested in {len(r)} files, "
                     f"confirmed in **{int(ok.sum())}**; observed r range "
                     f"[{r.min():+.4f}, {r.max():+.4f}]")
        L.append("")

    problems = []
    for _, r in rec_df.iterrows():
        msgs = []
        if not r["on_disk"]:
            msgs.append("listed in summary but missing on disk")
        if r.get("summary_issues"):
            msgs.append(r["summary_issues"])
        if isinstance(r.get("read_error"), str) and r["read_error"]:
            msgs.append("read error: " + r["read_error"])
        if r.get("seizure_annotation_mismatch") is True:
            msgs.append("summary seizure count disagrees with .seizures file presence")
        if pd.notna(r.get("sfreq")) and r["sfreq"] != cfg["signal"]["expected_sfreq"]:
            msgs.append(f"sfreq {r['sfreq']}")
        if msgs:
            problems.append({"case": r["case"], "file": r["file"], "issues": " | ".join(msgs)})
    problems += [{"case": s["case"], "file": "-", "issues": s["issue"]} for s in summary_issues]
    issues_df = pd.DataFrame(problems, columns=["case", "file", "issues"])
    L += ["## 6. Issues requiring a decision", "", _md_table(issues_df)]
    return "\n".join(L)
