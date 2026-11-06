"""Run Integrated Gradients on one trained fold (step 12; revision: prereg §9).

Windows explained (all from the TEST subjects, scored with the frozen model):
  ictal        every test window labelled ictal (step = eval.test_step_s)
  false_alarm  inter-ictal windows with probability >= the frozen threshold
               (capped at `max_per_group` per fold, highest probability first)
  background   a random sample of inter-ictal windows (reference)
Causal models: only windows in the evaluable time (prereg A1).

Revision additions (prereg §9):
  * IG steps escalate 32 -> 64 -> 128 -> 256 on a calibration subset until the 95th percentile
    of |sum IG - dF| / |dF| (|dF| >= 0.1 logit) is < 5 %; the chosen steps, the achieved value and
    every value tried are written to `ig_steps.json`.
  * Shares are computed over the full input AND over the target window (`tgt_` columns); the two
    coincide for 4 s models.
  * A second baseline (input low-pass filtered at 4 Hz) is run on the same windows (`lp_` columns).

Output: explain/fold_<k>/windows.csv and ig_steps.json.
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
from ..data.windows import RecordingStore, _lead, input_samples
from ..robustness.stress import load_fold_model
from ..training.train import data_options
from .attribution import (
    channel_importance,
    integrated_gradients_with_delta,
    lowpass_baseline,
    region_importance,
    relative_completeness,
    spectral_share,
)

STEP_LADDER = (32, 64, 128, 256)
TARGET_P95 = 0.05


def _select_windows(z, threshold: float, max_per_group: int, rng: np.random.Generator,
                    min_start_s: float = 0.0, max_ictal: int | None = None) -> pd.DataFrame:
    cut = np.cumsum(z["lengths"])[:-1]
    rows = []
    for f, subj, st, pr, lab in zip(z["files"], z["subjects"], np.split(z["starts_s"], cut),
                                    np.split(z["probs"], cut), np.split(z["labels"], cut), strict=True):
        rows.append(pd.DataFrame({"subject": str(subj), "file": str(f), "start_s": st,
                                  "prob": pr, "label": lab}))
    w = pd.concat(rows, ignore_index=True)
    w = w[w["start_s"] >= min_start_s]
    ictal = w[w["label"] == 1].assign(group="ictal")              # all ictal windows (prereg §9)
    if max_ictal is not None:                                       # synthetic smoke test only
        ictal = ictal.iloc[:max_ictal]
    fa = w[(w["label"] == 0) & (w["prob"] >= threshold)].sort_values("prob", ascending=False)
    fa = fa.head(max_per_group).assign(group="false_alarm")
    bg_pool = w[(w["label"] == 0) & (w["prob"] < threshold)]
    bg = bg_pool.iloc[rng.choice(len(bg_pool), size=min(max_per_group, len(bg_pool)), replace=False)]
    return pd.concat([ictal, fa, bg.assign(group="background")], ignore_index=True)


def _summaries(attr: np.ndarray, channels: list[str], sf: float, prefix: str = "",
               per_channel: bool = True) -> dict:
    ch = channel_importance(attr)
    out = {f"{prefix}imp_{c}": ch[:, j] for j, c in enumerate(channels)} if per_channel else {}
    out |= {f"{prefix}reg_{r}": v for r, v in region_importance(ch, channels).items()}
    out |= {f"{prefix}spec_{b}": v for b, v in spectral_share(attr, sf).items()}
    return out


def choose_steps(run_ig, x_cal: torch.Tensor, ladder=STEP_LADDER, target=TARGET_P95) -> dict:
    """Smallest step count whose relative completeness p95 < target (else the largest, flagged)."""
    tried = []
    for st in ladder:
        _, err, delta = run_ig(x_cal, st)
        rc = relative_completeness(err.cpu().numpy(), delta.cpu().numpy())
        tried.append({"steps": st, **rc})
        if rc["n_used"] == 0:  # no window with |dF| >= 0.1: undefined; more steps cannot help
            return {"steps": st, "criterion_met": None, "criterion_undefined": True, "tried": tried}
        if rc["p95_relative"] < target:
            return {"steps": st, "criterion_met": True, "tried": tried}
    return {"steps": ladder[-1], "criterion_met": False, "tried": tried}


def explain_fold(cfg: dict, fold_dir: Path, processed_root: Path, out_dir: Path, device: str,
                 log: logging.Logger, steps: int | None = None, batch_size: int = 128,
                 max_per_group: int = 2000, seed: int = 0, threshold: float | None = None,
                 calibration_windows: int = 256, lowpass: bool = True, ladder: tuple = STEP_LADDER,
                 max_ictal: int | None = None) -> pd.DataFrame:
    """`steps=None` -> escalate (prereg §9); an int forces a fixed number (legacy behaviour)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    meta = json.loads((fold_dir / "metrics.json").read_text())
    fold_def = json.loads((fold_dir / "config.json").read_text())["fold"]
    d = cfg["data"]
    opt = data_options(d)
    thr = meta["threshold"] if threshold is None else float(threshold)

    ds = ProcessedDataset.load(processed_root)
    store = RecordingStore(ds, fold_def["test"], clip=d["clip"], normalisation=opt["normalisation"])
    file_idx = {r.file: i for i, r in enumerate(store.recordings)}
    first = store.recordings[0]
    sf, n_ch = first.sfreq, first.x.shape[0]
    n_win = int(round(d["window_s"] * sf))
    n_in = input_samples(d, sf)                   # the explained input includes any context
    t0_tgt = _lead(n_win, n_in, opt["align"]) if n_in > n_win else 0
    model = load_fold_model(fold_dir, cfg, n_ch, n_win, sf, dev)

    z = np.load(fold_dir / "predictions_test.npz")
    win = _select_windows(z, thr, max_per_group, np.random.default_rng(seed + meta["fold"]),
                          opt["evaluable_from_s"], max_ictal)
    log.info("fold %d: explaining %s windows", meta["fold"], win["group"].value_counts().to_dict())

    def batch_x(part: pd.DataFrame) -> np.ndarray:
        return np.stack([store.window(file_idx[f], int(round(s * sf)), n_win, n_in, opt["align"])
                         for f, s in zip(part["file"], part["start_s"], strict=True)])

    # memory per window grows with the input length (60 s context = 15x a 4 s window): scale the
    # batch so that every model uses about the same GPU memory. IG is per window and the model is in
    # eval mode, so chunking does not change any number.
    batch_size = max(4, int(batch_size * n_win / n_in))

    def run_ig(x: torch.Tensor, st: int, base: torch.Tensor | None = None):
        outs = [
            integrated_gradients_with_delta(
                model, x[i:i + batch_size].to(dev), steps=st,
                baseline=None if base is None else base[i:i + batch_size].to(dev),
            )
            for i in range(0, len(x), batch_size)
        ]
        return tuple(torch.cat([o[j] for o in outs]) for j in range(3))

    # ---- choose the number of steps on a calibration subset (prereg §9)
    if steps is None:
        cal = win.sample(n=min(calibration_windows, len(win)), random_state=seed + meta["fold"])
        x_cal = torch.from_numpy(batch_x(cal))          # stays on the CPU; run_ig moves chunks
        choice = choose_steps(lambda x, st: run_ig(x, st), x_cal, ladder=ladder)
    else:
        choice = {"steps": int(steps), "criterion_met": None, "tried": []}
    n_steps = choice["steps"]
    log.info("IG steps %d (criterion met: %s)", n_steps, choice["criterion_met"])

    channels = ds.channels
    chunks, t0 = [], time.time()
    errs, deltas = [], []
    for a in range(0, len(win), batch_size):
        part = win.iloc[a:a + batch_size]
        xb_np = batch_x(part)
        xb = torch.from_numpy(xb_np).to(dev)
        attr, err, delta = run_ig(xb, n_steps)
        attr = attr.cpu().numpy()
        extra = {"ig_completeness_error": err.cpu().numpy(), "ig_delta": delta.cpu().numpy()}
        extra |= _summaries(attr, channels, sf)
        extra |= _summaries(attr[:, :, t0_tgt:t0_tgt + n_win], channels, sf, "tgt_")
        errs.append(extra["ig_completeness_error"])
        deltas.append(extra["ig_delta"])
        if lowpass:
            base = torch.from_numpy(lowpass_baseline(xb_np, sf)).to(dev)
            lp_attr, lp_err, lp_delta = run_ig(xb, n_steps, base)
            lp_attr = lp_attr.cpu().numpy()
            extra |= {"lp_completeness_error": lp_err.cpu().numpy(), "lp_delta": lp_delta.cpu().numpy()}
            extra |= _summaries(lp_attr, channels, sf, "lp_", per_channel=False)
            tgt = lp_attr[:, :, t0_tgt:t0_tgt + n_win]
            extra |= _summaries(tgt, channels, sf, "lp_tgt_", per_channel=False)
        chunks.append(pd.concat([part.reset_index(drop=True), pd.DataFrame(extra)], axis=1))
        if (a // batch_size) % 20 == 0:
            log.info("  %d / %d windows (%.0f s)", a + len(part), len(win), time.time() - t0)
    table = pd.concat(chunks, ignore_index=True).assign(fold=meta["fold"])
    table.to_csv(out_dir / "windows.csv.gz", index=False, compression="gzip")
    final = relative_completeness(np.concatenate(errs), np.concatenate(deltas))
    (out_dir / "ig_steps.json").write_text(json.dumps(
        {**choice, "final_all_windows": final, "target_offset_samples": int(t0_tgt),
         "input_samples": int(n_in), "target_samples": int(n_win), "threshold": thr}, indent=2))
    log.info("IG relative completeness on all windows: %s", final)
    return table
