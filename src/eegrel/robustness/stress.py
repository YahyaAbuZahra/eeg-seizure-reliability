"""Run stress-test conditions on a trained fold (step 09).

For every condition the TEST recordings are perturbed, re-scored by the frozen
model, and evaluated with the frozen validation threshold. Output per fold:
  stress/<fold>/conditions.csv     one row per condition (pooled metrics)
  stress/<fold>/per_subject.csv    one row per (condition, subject)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.processed import ProcessedDataset
from ..data.windows import Recording, RecordingStore, input_samples
from ..evaluation.metrics import evaluate, restrict_to_evaluable
from ..models import build_model
from ..training.train import data_options, event_config, predict
from .perturbations import apply, condition_name


class _ListStore:
    """Minimal store interface used by `predict` (only `.recordings` is needed)."""

    def __init__(self, recordings: list[Recording]):
        self.recordings = recordings


def load_fold_model(fold_dir: Path, cfg: dict, n_ch: int, n_win: int, sfreq: float, device: torch.device):
    """Rebuild the fold's model. The input length comes from the config (window or context), so
    `n_win` is only a fallback for configs without a data section."""
    n_in = input_samples(cfg["data"], sfreq) if "data" in cfg else n_win
    model = build_model(cfg["model"]["name"], n_channels=n_ch, n_samples=n_in, sfreq=sfreq,
                        **cfg["model"].get("params", {}))
    model.load_state_dict(torch.load(fold_dir / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


def run_stress_fold(cfg: dict, stress_cfg: dict, fold_dir: Path, processed_root: Path, out_dir: Path,
                    device: str, log: logging.Logger, subjects: list[str] | None = None,
                    threshold: float | None = None) -> pd.DataFrame:
    """`subjects` defaults to the fold's test subjects (CHB-MIT); for external data (Siena) pass all
    subjects. `threshold` defaults to the fold's saved validation threshold; the revision passes the
    Phase-1 re-selected threshold. Metrics use the evaluable time only (causal models, prereg A1)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    meta = json.loads((fold_dir / "metrics.json").read_text())
    fold_def = json.loads((fold_dir / "config.json").read_text())["fold"]
    threshold = meta["threshold"] if threshold is None else float(threshold)
    d, ev = cfg["data"], cfg["eval"]
    opt = data_options(d)

    ds = ProcessedDataset.load(processed_root)
    store = RecordingStore(ds, subjects if subjects is not None else fold_def["test"], clip=d["clip"],
                           normalisation=opt["normalisation"])
    channels = ds.channels
    first = store.recordings[0]
    n_win = int(round(d["window_s"] * first.sfreq))
    model = load_fold_model(fold_dir, cfg, first.x.shape[0], n_win, first.sfreq, dev)
    ecfg = event_config(cfg)
    amp = cfg["optim"].get("amp") == "bf16"
    log.info("fold %s | subjects %s | threshold %.6g | %d conditions", fold_def["fold"],
             subjects if subjects is not None else fold_def["test"], threshold, len(stress_cfg["conditions"]))

    rows, subj_rows = [], []
    for ci, cond in enumerate(stress_cfg["conditions"]):
        t0 = time.time()
        rng = np.random.default_rng(stress_cfg["seed"] + ci)
        perturbed = [Recording(r.subject, r.file, r.sfreq, apply(cond, r.x, r.sfreq, channels, rng),
                               r.seizures) for r in store.recordings]
        preds = predict(model, _ListStore(perturbed), list(range(len(perturbed))), d["window_s"],
                        stress_cfg["step_s"], d["label_overlap"], dev, ev["batch_size"], amp,
                        opt["context_s"], opt["align"])
        preds = restrict_to_evaluable(preds, opt["evaluable_from_s"])
        m = evaluate(preds, threshold, ecfg)
        name = condition_name(cond)
        rows.append({"fold": fold_def["fold"], "condition": name, "kind": cond["kind"],
                     "window_auroc": m["window"]["auroc"], "window_auprc": m["window"]["auprc"],
                     "sensitivity": m["event"]["sensitivity"], "fp_per_hour": m["event"]["fp_per_hour"],
                     "event_f1": m["event"]["f1"], "detected": m["event"]["detected"],
                     "n_seizures": m["event"]["n_seizures"],
                     "mean_prob": float(np.mean(np.concatenate([p.probs for p in preds])))})
        for subj, sm in m["per_subject"].items():
            subj_rows.append({"fold": fold_def["fold"], "condition": name, "subject": subj,
                              "window_auroc": sm["window"]["auroc"],
                              "window_auprc": sm["window"]["auprc"],
                              "sensitivity": sm["event"]["sensitivity"],
                              "fp_per_hour": sm["event"]["fp_per_hour"],
                              "event_f1": sm["event"]["f1"],
                              "n_seizures": sm["event"]["n_seizures"],
                              "detected": sm["event"]["detected"]})
        log.info("  %-45s AUROC %.3f | sens %.2f | FP/h %.2f | %.0f s", name, rows[-1]["window_auroc"],
                 rows[-1]["sensitivity"], rows[-1]["fp_per_hour"], time.time() - t0)
        del perturbed

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "conditions.csv", index=False)
    pd.DataFrame(subj_rows).to_csv(out_dir / "per_subject.csv", index=False)
    return table
