"""Train + evaluate one model on one cross-validation fold (step 07).

Protocol (ADR 0005)
  train subjects -> re-sampled balanced epochs (windows.sample_epoch)
  val subjects   -> model selection (AUPRC on continuous recordings) and
                    decision threshold (event-level F1)
  test subjects  -> touched once, at the end, with the frozen model + threshold

Everything needed to reproduce or re-score the run is written to the fold folder:
  model.pt, history.csv, predictions_{val,test}.npz, metrics.json, per_subject.csv,
  threshold_curve.csv, config.json, run_manifest.json

Optional training-time augmentation (config section `augment`, ADR 0007) is applied
to training batches only; validation and test always see clean data.
"""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.processed import ProcessedDataset
from ..data.windows import (
    RecordingStore,
    input_samples,
    pad_for_context,
    sample_epoch,
    sliding_starts,
    sliding_view,
    window_labels,
)
from ..evaluation.metrics import (
    EventConfig,
    RecordingPrediction,
    auprc,
    auroc,
    evaluate,
    restrict_to_evaluable,
    select_threshold,
    threshold_curve,
)
from ..models import build_model
from ..robustness.perturbations import REGIONS, channel_indices
from .augment import AugmentConfig, augment_batch


# ----------------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NonFiniteLossError(RuntimeError):
    """Gate c of the revision pipeline: training produced a NaN / inf loss."""


def data_options(d: dict) -> dict:
    """Per-run data options with backwards-compatible defaults (legacy configs have none)."""
    return {"context_s": d.get("context_s"), "align": d.get("context_align", "centre"),
            "normalisation": d.get("normalisation", "recording"),
            "evaluable_from_s": float(d.get("evaluable_from_s", 0.0))}


def event_config(cfg: dict) -> EventConfig:
    e = cfg["eval"]
    return EventConfig(win_s=cfg["data"]["window_s"], smoothing_windows=e["smoothing_windows"],
                       merge_gap_s=e["merge_gap_s"], min_event_s=e["min_event_s"],
                       max_event_s=e["max_event_s"],
                       tol_pre_s=e["tolerance_pre_s"], tol_post_s=e["tolerance_post_s"])


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


@torch.inference_mode()
def predict(model: nn.Module, store: RecordingStore, rec_ids: list[int], win_s: float, step_s: float,
            overlap: float, device: torch.device, batch_size: int, amp: bool,
            context_s: float | None = None, align: str = "centre") -> list[RecordingPrediction]:
    """Sliding-window probabilities. Windows (and labels) are always `win_s` long; with `context_s`
    the model additionally sees the surrounding signal, centred on each window (align "centre")
    or only the preceding signal (align "end", causal models)."""
    model.eval()
    out = []
    for i in rec_ids:
        r = store.recordings[i]
        n_win, n_step = int(round(win_s * r.sfreq)), int(round(step_s * r.sfreq))
        n_in = input_samples({"window_s": win_s, "context_s": context_s, "context_align": align}, r.sfreq)
        starts = sliding_starts(r.x.shape[1], n_win, n_step)
        view = sliding_view(pad_for_context(r.x, n_win, n_in, align), n_in, n_step)[:len(starts)]
        probs = np.empty(len(starts), dtype=np.float32)
        for a in range(0, len(starts), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(view[a:a + batch_size])).to(device, non_blocking=True)
            with _autocast(device, amp):
                logits = model(xb)
            probs[a:a + len(xb)] = torch.sigmoid(logits.float()).cpu().numpy()
        starts_s = starts / r.sfreq
        out.append(RecordingPrediction(r.subject, r.file, starts_s, probs,
                                       window_labels(starts_s, win_s, r.seizures, overlap),
                                       r.seizures, r.duration_s))
    return out


def save_predictions(path: Path, preds: list[RecordingPrediction]) -> None:
    np.savez_compressed(
        path,
        files=np.array([p.file for p in preds]),
        subjects=np.array([p.subject for p in preds]),
        lengths=np.array([len(p.probs) for p in preds]),
        starts_s=np.concatenate([p.starts_s for p in preds]).astype(np.float32),
        probs=np.concatenate([p.probs for p in preds]).astype(np.float32),
        labels=np.concatenate([p.labels for p in preds]).astype(np.int8),
    )


def _per_subject_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for subj, m in metrics["per_subject"].items():
        e, w = m["event"], m["window"]
        rows.append({"subject": subj, "n_seizures": e["n_seizures"], "detected": e["detected"],
                     "sensitivity": e["sensitivity"], "false_alarms": e["false_alarms"],
                     "hours": e["hours"], "fp_per_hour": e["fp_per_hour"], "event_f1": e["f1"],
                     "median_latency_s": e["median_latency_s"],
                     "window_auroc": w["auroc"], "window_auprc": w["auprc"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main entry
def train_fold(cfg: dict, splits: dict, fold: int, processed_root: Path, out_dir: Path,
               device: str, log: logging.Logger, quick: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"] + fold)
    torch.set_num_threads(cfg.get("torch_threads", 8))
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    d, s, o, ev = cfg["data"], cfg["sampling"], cfg["optim"], cfg["eval"]

    f = splits["folds"][fold]
    train_s, val_s, test_s = f["train"], f["val"], f["test"]
    if quick:                                     # smoke test: tiny subset, 2 epochs
        train_s, val_s, test_s = train_s[:3], val_s[:1], test_s[:1]
        o = {**o, "max_epochs": 2}
        s = {**s, "positives_per_epoch": 256}
    log.info("fold %d on %s | train %s | val %s | test %s", fold, dev, train_s, val_s, test_s)
    (out_dir / "config.json").write_text(json.dumps(
        {"config": cfg, "fold": f, "quick": quick}, indent=2, default=str))

    # ---- data
    t0 = time.time()
    ds = ProcessedDataset.load(processed_root)
    opt_d = data_options(d)
    store = RecordingStore(ds, train_s + val_s + test_s, clip=d["clip"], normalisation=opt_d["normalisation"])
    val_ids, test_ids = store.by_subject(val_s), store.by_subject(test_s)
    first = store.recordings[0]
    n_ch, sf = first.x.shape[0], first.sfreq
    n_win = int(round(d["window_s"] * sf))
    n_in = input_samples(d, sf)                   # = n_win unless the model uses context
    ctx_s, align, from_s = opt_d["context_s"], opt_d["align"], opt_d["evaluable_from_s"]
    log.info("loaded %d recordings in %.0f s", len(store.recordings), time.time() - t0)

    # ---- model
    model = build_model(cfg["model"]["name"], n_channels=n_ch, n_samples=n_in, sfreq=sf,
                        **cfg["model"].get("params", {})).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("model %s: %d parameters", cfg["model"]["name"], n_params)
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    loss_fn = nn.BCEWithLogitsLoss()
    amp = o.get("amp") == "bf16"
    rng = np.random.default_rng(cfg["seed"] + fold)
    aug = AugmentConfig.from_dict(cfg.get("augment"))
    aug_rng = np.random.default_rng(cfg["seed"] + 1000 + fold)   # separate stream: sampling unchanged
    regions = [channel_indices(ds.channels, chain) for chain in REGIONS.values()]
    log.info("augmentation: %s", aug.as_dict() if aug.enabled else "off")

    # ---- training loop
    history, best, best_state, best_epoch, bad = [], -np.inf, None, 0, 0
    for epoch in range(1, o["max_epochs"] + 1):
        t_ep = time.time()
        idx = sample_epoch(store, train_s, d["window_s"], d["label_overlap"], s["positives_per_epoch"],
                           s["negative_ratio"], s["subject_balanced"], rng, min_start_s=from_s)
        model.train()
        losses = []
        for a in range(0, len(idx.rec), o["batch_size"]):
            sl = slice(a, a + o["batch_size"])
            pairs = zip(idx.rec[sl], idx.start[sl], strict=True)
            xb = np.stack([store.window(r, st, n_win, n_in, align) for r, st in pairs])
            if aug.enabled:
                xb = augment_batch(xb, sf, aug, aug_rng, regions)
            xb = torch.from_numpy(xb).to(dev)
            yb = torch.from_numpy(idx.label[sl].astype(np.float32)).to(dev)
            opt.zero_grad(set_to_none=True)
            with _autocast(dev, amp):
                logits = model(xb)
            loss = loss_fn(logits.float(), yb)
            if not torch.isfinite(loss):
                raise NonFiniteLossError(f"fold {fold} epoch {epoch}: loss = {loss.item()}")
            loss.backward()
            if o.get("grad_clip"):                                 # optional (Transformer runs)
                nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
            opt.step()
            losses.append(loss.item())

        raw_val = predict(model, store, val_ids, d["window_s"], ev["val_step_s"], d["label_overlap"], dev,
                          ev["batch_size"], amp, ctx_s, align)
        val = restrict_to_evaluable(raw_val, from_s)
        y = np.concatenate([p.labels for p in val])
        p = np.concatenate([p.probs for p in val])
        v_auprc, v_auroc = auprc(y, p), auroc(y, p)
        score = v_auprc if np.isfinite(v_auprc) else -np.inf      # NaN-safe model selection
        sched.step(score)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auprc": v_auprc,
                        "val_auroc": v_auroc, "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t_ep})
        log.info("epoch %2d | loss %.4f | val AUPRC %.4f | val AUROC %.4f | %.0f s",
                 epoch, history[-1]["train_loss"], v_auprc, v_auroc, history[-1]["seconds"])

        if best_state is None or score > best:
            best, bad, best_epoch = score, 0, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            torch.save(best_state, out_dir / "model.pt")
        else:
            bad += 1
            if bad >= o["patience"]:
                log.info("early stopping (no val improvement for %d epochs)", bad)
                break
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # ---- final evaluation with the best model
    model.load_state_dict(best_state)
    ecfg = event_config(cfg)
    # predictions are SAVED unmasked; thresholds / metrics use the evaluable time only (prereg A1)
    val_all = predict(model, store, val_ids, d["window_s"], ev["test_step_s"], d["label_overlap"],
                      dev, ev["batch_size"], amp, ctx_s, align)
    val = restrict_to_evaluable(val_all, from_s)
    threshold, _ = select_threshold(val, ecfg)
    curve = threshold_curve(val, ecfg)
    curve.to_csv(out_dir / "threshold_curve.csv", index=False)
    at_edge = threshold >= float(curve["threshold"].max())
    if at_edge:
        log.warning("threshold %.6g is at the top of the grid — the model may be over-confident", threshold)
    test_all = predict(model, store, test_ids, d["window_s"], ev["test_step_s"], d["label_overlap"],
                       dev, ev["batch_size"], amp, ctx_s, align)
    test = restrict_to_evaluable(test_all, from_s)
    save_predictions(out_dir / "predictions_val.npz", val_all)
    save_predictions(out_dir / "predictions_test.npz", test_all)
    if any(len(p.probs) == 0 for p in test_all) or not test_all:
        raise RuntimeError(f"fold {fold}: a test recording produced no predictions")

    metrics = {"fold": fold, "model": cfg["model"]["name"], "n_parameters": n_params,
               "best_epoch": best_epoch,
               "threshold": threshold, "threshold_at_grid_edge": bool(at_edge),
               "augment": aug.as_dict() if aug.enabled else None,
               "val": evaluate(val, threshold, ecfg), "test": evaluate(test, threshold, ecfg)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    _per_subject_table(metrics["test"]).assign(fold=fold).to_csv(out_dir / "per_subject.csv", index=False)

    te = metrics["test"]["event"]
    log.info("TEST fold %d | threshold %.6g | seizures %d/%d detected | FP/h %.2f | event F1 %.3f | "
             "window AUROC %.3f", fold, threshold, te["detected"], te["n_seizures"], te["fp_per_hour"],
             te["f1"], metrics["test"]["window"]["auroc"])
    return metrics
