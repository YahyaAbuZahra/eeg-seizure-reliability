"""Run Integrated Gradients on one trained fold (step 12).

Windows explained (all from the TEST subjects, scored with the frozen model):
  ictal        every test window labelled ictal (step = eval.test_step_s)
  false_alarm  inter-ictal windows with probability >= the frozen threshold
               (capped at `max_per_group` per fold, highest probability first)
  background   a random sample of inter-ictal windows (reference)

Output: explain/fold_<k>/windows.csv — one row per window with the probability,
channel importances (imp_<channel>), region importances (reg_<region>), spectral
shares (spec_<band>) and the IG completeness error.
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
from ..data.windows import RecordingStore, input_samples
from ..robustness.stress import load_fold_model
from .attribution import channel_importance, integrated_gradients, region_importance, spectral_share


def _select_windows(z, threshold: float, max_per_group: int, rng: np.random.Generator) -> pd.DataFrame:
    cut = np.cumsum(z["lengths"])[:-1]
    rows = []
    for f, subj, st, pr, lab in zip(z["files"], z["subjects"], np.split(z["starts_s"], cut),
                                    np.split(z["probs"], cut), np.split(z["labels"], cut), strict=True):
        rows.append(pd.DataFrame({"subject": str(subj), "file": str(f), "start_s": st,
                                  "prob": pr, "label": lab}))
    w = pd.concat(rows, ignore_index=True)
    ictal = w[w["label"] == 1].assign(group="ictal")
    fa = w[(w["label"] == 0) & (w["prob"] >= threshold)].sort_values("prob", ascending=False)
    fa = fa.head(max_per_group).assign(group="false_alarm")
    bg_pool = w[(w["label"] == 0) & (w["prob"] < threshold)]
    bg = bg_pool.iloc[rng.choice(len(bg_pool), size=min(max_per_group, len(bg_pool)), replace=False)]
    return pd.concat([ictal, fa, bg.assign(group="background")], ignore_index=True)


def explain_fold(cfg: dict, fold_dir: Path, processed_root: Path, out_dir: Path, device: str,
                 log: logging.Logger, steps: int = 32, batch_size: int = 128, max_per_group: int = 2000,
                 seed: int = 0) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    meta = json.loads((fold_dir / "metrics.json").read_text())
    fold_def = json.loads((fold_dir / "config.json").read_text())["fold"]
    d = cfg["data"]

    ds = ProcessedDataset.load(processed_root)
    store = RecordingStore(ds, fold_def["test"], clip=d["clip"])
    file_idx = {r.file: i for i, r in enumerate(store.recordings)}
    first = store.recordings[0]
    sf, n_ch = first.sfreq, first.x.shape[0]
    n_win = int(round(d["window_s"] * sf))
    n_in = input_samples(d, sf)                   # the explained input includes any context
    model = load_fold_model(fold_dir, cfg, n_ch, n_win, sf, dev)

    z = np.load(fold_dir / "predictions_test.npz")
    win = _select_windows(z, meta["threshold"], max_per_group, np.random.default_rng(seed + meta["fold"]))
    log.info("fold %d: explaining %s windows", meta["fold"], win["group"].value_counts().to_dict())

    channels = ds.channels
    chunks, t0 = [], time.time()
    for a in range(0, len(win), batch_size):
        part = win.iloc[a:a + batch_size]
        xb = np.stack([store.window(file_idx[f], int(round(s * sf)), n_win, n_in)
                       for f, s in zip(part["file"], part["start_s"], strict=True)])
        attr, err = integrated_gradients(model, torch.from_numpy(xb).to(dev), steps=steps)
        attr = attr.cpu().numpy()
        ch = channel_importance(attr)
        extra = {"ig_completeness_error": err.cpu().numpy()}
        extra |= {f"imp_{c}": ch[:, j] for j, c in enumerate(channels)}
        extra |= {f"reg_{r}": v for r, v in region_importance(ch, channels).items()}
        extra |= {f"spec_{b}": v for b, v in spectral_share(attr, sf).items()}
        chunks.append(pd.concat([part.reset_index(drop=True), pd.DataFrame(extra)], axis=1))
        if (a // batch_size) % 20 == 0:
            log.info("  %d / %d windows (%.0f s)", a + len(part), len(win), time.time() - t0)
    table = pd.concat(chunks, ignore_index=True).assign(fold=meta["fold"])
    table.to_csv(out_dir / "windows.csv", index=False)
    log.info("median IG completeness error %.4f (logit units)", table["ig_completeness_error"].median())
    return table
