"""Real muscle artefacts — TUH EEG Artifact Corpus (TUAR), optional (prereg §10, B4).

Runs only if the user sets TUAR_DIR to a local copy (TUAR needs registration; never downloaded).
Assumed layout (TUAR v3): `*.edf` with a same-name `*.csv` of artefact annotations; comment lines
start with '#', then the columns `channel,start_time,stop_time,label,confidence`. Any label
containing "musc" is muscle; "clean background" = windows overlapping no annotation at all.

Every EDF goes through the Siena preprocessing (same 18 pairs, polyphase resampling to 256 Hz, the
same filter, per-recording normalisation). For every Phase 2–3 model × seed × fold model:
window-level false-positive rate = fraction of 4 s windows with probability ≥ the fold's
validation threshold, on muscle windows vs clean windows. Files that do not fit the assumed format
are skipped and listed; if nothing fits, the step fails (it is optional: the pipeline continues and
the restricted EMG claim applies).
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


def read_annotations(csv: Path) -> pd.DataFrame:
    lines = [
        ln for ln in csv.read_text(errors="replace").splitlines() if ln.strip() and not ln.startswith("#")
    ]
    t = pd.read_csv(io.StringIO("\n".join(lines)))
    t.columns = [c.strip().lower() for c in t.columns]
    need = {"start_time", "stop_time", "label"}
    if not need <= set(t.columns):
        raise ValueError(f"{csv.name}: columns {list(t.columns)} lack {need}")
    return t


def window_classes(starts: np.ndarray, win_s: float, ann: pd.DataFrame) -> np.ndarray:
    """1 = inside a muscle interval, 0 = overlaps no annotation, -1 = other (excluded)."""
    st = np.asarray(starts, float)
    en = st + win_s
    cls = np.zeros(len(st), dtype=int)
    for a, b, lab in zip(
        ann["start_time"].astype(float), ann["stop_time"].astype(float), ann["label"].astype(str), strict=True
    ):
        overl = (st < b) & (a < en)
        inside = (st >= a) & (en <= b)
        cls[overl & (cls == 0)] = -1
        if "musc" in lab.lower():
            cls[inside] = 1
    return cls


def run_tuar(tuar_dir: Path, gpu: str, out: Path, log: logging.Logger) -> pd.DataFrame:
    import torch

    from ..data.windows import Recording, robust_normalise
    from ..gpu import pin_gpu
    from ..training.train import data_options, predict
    from .jobs import DS, PP, fold_dir, load_thresholds, run_name
    from .runs import ALL_MODELS, FOLDS, MODELS, SEEDS
    from .siena import preprocess_file

    d_ = pin_gpu(gpu)
    dev = torch.device(d_ if (d_ == "cpu" or torch.cuda.is_available()) else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    proc = out / "signals"
    recs, skipped = [], []
    for edf in sorted(Path(tuar_dir).rglob("*.edf")):
        csv = edf.with_suffix(".csv")
        try:
            ann = read_annotations(csv)
            meta = preprocess_file(str(edf), str(proc / (edf.stem + ".npy")), DS["montage"]["pairs"], PP)
            if meta["status"] not in ("ok", "cached"):
                raise ValueError(meta.get("error", meta["status"]))
            x = robust_normalise(
                np.load(proc / (edf.stem + ".npy")), meta["stats"]["median"], meta["stats"]["iqr"], 20.0
            )
            recs.append((Recording(edf.stem, edf.name, 256.0, x, []), ann))
        except Exception as exc:
            skipped.append({"file": str(edf), "reason": f"{type(exc).__name__}: {exc}"})
    pd.DataFrame(skipped, columns=["file", "reason"]).to_csv(out / "skipped.csv", index=False)
    if not recs:
        raise RuntimeError(f"TUAR: no usable file under {tuar_dir} (see {out / 'skipped.csv'})")
    log.info("TUAR: %d usable files, %d skipped", len(recs), len(skipped))

    from ..config import load_run_config
    from ..robustness.stress import _ListStore, load_fold_model

    thr_all = load_thresholds()
    rows = []
    store = _ListStore([r for r, _ in recs])
    for m in ALL_MODELS:
        for s in SEEDS:
            run = run_name(m, s)
            cfg = load_run_config(MODELS[m].config, s)
            d, ev = cfg["data"], cfg["eval"]
            opt = data_options(d)
            for k in FOLDS:
                net = load_fold_model(fold_dir(run, k), cfg, 18, int(round(d["window_s"] * 256)), 256.0, dev)
                amp = cfg["optim"].get("amp") == "bf16" and dev.type == "cuda"
                preds = predict(
                    net,
                    store,
                    list(range(len(recs))),
                    d["window_s"],
                    ev["test_step_s"],
                    d["label_overlap"],
                    dev,
                    ev["batch_size"],
                    amp,
                    opt["context_s"],
                    opt["align"],
                )
                n_m = n_c = fp_m = fp_c = 0
                for p, (_, ann) in zip(preds, recs, strict=True):
                    keep = p.starts_s >= opt["evaluable_from_s"]
                    cls = window_classes(p.starts_s[keep], d["window_s"], ann)
                    pos = p.probs[keep] >= thr_all[run][k]
                    n_m += int((cls == 1).sum())
                    n_c += int((cls == 0).sum())
                    fp_m += int((pos & (cls == 1)).sum())
                    fp_c += int((pos & (cls == 0)).sum())
                rows.append(
                    {
                        "model": m,
                        "seed": s,
                        "fold": k,
                        "muscle_windows": n_m,
                        "clean_windows": n_c,
                        "fp_rate_muscle": fp_m / n_m if n_m else np.nan,
                        "fp_rate_clean": fp_c / n_c if n_c else np.nan,
                    }
                )
                log.info("TUAR %s fold %d: %s", run, k, rows[-1])
    t = pd.DataFrame(rows)
    t.to_csv(out / "tuar_fp_rates.csv", index=False)
    summ = t.groupby("model")[["fp_rate_muscle", "fp_rate_clean"]].mean()
    summ["ratio_muscle_over_clean"] = summ["fp_rate_muscle"] / summ["fp_rate_clean"]
    summ.to_csv(out / "tuar_summary.csv")
    (out / "tuar_meta.json").write_text(
        json.dumps({"tuar_dir": str(tuar_dir), "n_files": len(recs), "n_skipped": len(skipped)}, indent=1)
    )
    return t
