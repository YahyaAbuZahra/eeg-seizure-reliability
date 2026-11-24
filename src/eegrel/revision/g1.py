"""G1 (prereg v1.5 §11b, post hoc): Siena with corrected annotations, a sensitivity analysis.

Seven Siena seizures were lost to text errors in the source annotation files. G1 adds them from
configs/siena_annotation_corrections.csv and rescores the saved Siena predictions (no retraining,
no new inference). The preregistered results (40 seizures) stay primary; G1 supports no claim.
Writes results/revision/siena_g1/.
"""

from __future__ import annotations

import json
import logging
import tarfile
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT
from .jobs import DS, RESULTS, REV, SIENA_PROCESSED, MissingOutputError, catalogue, job_siena_rescore

G1 = REV / "siena_g1"
CORRECTIONS = PROJECT_ROOT / "configs" / "siena_annotation_corrections.csv"
N_SEIZURES = 47  # PhysioNet Siena Scalp EEG Database v1.0.0
COLS = ["case", "subject", "file", "seizure_idx", "start_s", "end_s"]


def corrected_seizures(
    processed: Path = SIENA_PROCESSED, corrections: Path = CORRECTIONS, expected: int | None = N_SEIZURES
) -> pd.DataFrame:
    sz, dur = catalogue(processed)
    c = pd.read_csv(corrections)
    key = ["subject", "file", "seizure_idx"]
    dup = sz.merge(c[key], on=key)
    if len(dup):
        raise MissingOutputError(f"G1: corrections duplicate parsed seizures: {dup[key].values.tolist()}")
    unknown = sorted(set(c["file"]) - set(dur))
    if unknown:
        raise MissingOutputError(f"G1: corrections name unknown recordings: {unknown}")
    late = c[c["end_s"] > c["file"].map(dur)]
    if len(late):
        raise MissingOutputError(f"G1: corrected seizures beyond the recording: {late[key].values.tolist()}")
    add = c.assign(case=c["subject"])[COLS]
    out = pd.concat([sz[COLS], add], ignore_index=True).sort_values(["subject", "file", "start_s"])
    if expected is not None and len(out) != expected:
        raise MissingOutputError(f"G1: corrected table holds {len(out)} seizures, expected {expected}")
    return out.reset_index(drop=True)


def job_g1_rescore(model: str, seed: int, log: logging.Logger) -> None:
    sz = corrected_seizures()
    G1.mkdir(parents=True, exist_ok=True)
    sz.to_csv(G1 / "seizures_corrected.csv", index=False)
    job_siena_rescore(model, seed, log, seizures=sz, root=G1)


def job_g1_tables(log: logging.Logger) -> dict:
    from .analysis import comparison_rows, siena_tables
    from .runs import F1
    from .stats import family_table

    tables = G1 / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    chb_f1 = pd.read_csv(REV / "tables" / "F1_primary.csv")
    main, f3, ens = siena_tables(chb_f1, siena_root=G1)
    claims = [c for c in F1 if c[0] in ("C1", "C3")]
    auprc = family_table(comparison_rows(claims, "window_auprc", "siena", G1))
    orig = {
        "F3": pd.read_csv(REV / "tables" / "F3_siena.csv"),
        "auprc": family_table(comparison_rows(claims, "window_auprc", "siena")),
        "main": pd.read_csv(REV / "tables" / "siena_main.csv"),
    }
    side = []
    for name, new, old in (("F3", f3, orig["F3"]), ("siena_auprc_C1_C3", auprc, orig["auprc"])):
        for (_, n), (_, o) in zip(new.iterrows(), old.iterrows(), strict=True):
            if n["id"] != o["id"]:
                raise MissingOutputError("G1: comparison order differs from the preregistered table")
            side.append(
                {
                    "table": name,
                    "id": n["id"],
                    "metric": n["metric"],
                    "n_prereg": o["n"],
                    "median_prereg": o["median_diff"],
                    "p_holm_prereg": o["p_holm"],
                    "n_g1": n["n"],
                    "median_g1": n["median_diff"],
                    "ci_low_g1": n["ci_low"],
                    "ci_high_g1": n["ci_high"],
                    "p_holm_g1": n["p_holm"],
                    "verdict_g1": n.get("siena_verdict", ""),
                    "same_sign": bool((n["median_diff"] > 0) == (o["median_diff"] > 0)),
                }
            )
    side = pd.DataFrame(side).assign(note="G1 POST HOC (prereg v1.5 §11b), sensitivity analysis")
    m = main.set_index("model")[
        [
            "seedavg_subjmean_event_f1",
            "seedavg_subjmean_fp_per_hour",
            "seedavg_subjmean_window_auprc",
            "pooled_n_seizures_mean_over_folds_seeds",
        ]
    ]
    o = orig["main"].set_index("model")[m.columns]
    models = m.add_suffix("_g1").join(o.add_suffix("_prereg")).reset_index()
    main.to_csv(tables / "g1_siena_main.csv", index=False)
    f3.to_csv(tables / "g1_F3_siena.csv", index=False)
    auprc.to_csv(tables / "g1_siena_auprc_C1_C3.csv", index=False)
    side.to_csv(tables / "g1_vs_prereg.csv", index=False)
    models.to_csv(tables / "g1_models_vs_prereg.csv", index=False)
    ens.to_csv(tables / "g1_siena_ensemble_by_seed.csv", index=False)
    log.info("G1 vs prereg:\n%s", side.to_string())
    log.info("G1 models:\n%s", models.to_string())
    return {"side": side.to_dict("records")}


def job_g1_package(log: logging.Logger) -> Path:
    from ..provenance import git_state
    from .addendum import sha256_path

    G1.mkdir(parents=True, exist_ok=True)
    (G1 / "package_git.json").write_text(json.dumps(git_state(), indent=1))
    files = sorted(p for p in G1.rglob("*") if p.is_file())
    logs = DS["paths"]["logs"] / "g1"
    files += sorted(logs.rglob("*.log")) if logs.exists() else []
    out = RESULTS / "g1_package.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(PROJECT_ROOT)))
    digest = sha256_path(out)
    (out.parent / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    log.info("G1 package: %s (%d files) sha256 %s", out, len(files), digest)
    return out
