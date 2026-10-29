# ADR 0007 — v6: targeted augmentation, longer context, diagnostics

Date: 2026-10-19 · Status: accepted · Evidence: baseline `cnn1d_bp0.5-45`, ADR 0006 results

## Context — what the baseline stress tests showed

| observation (paired ΔAUROC, mean over 23 test subjects) | interpretation |
|---|---|
| EMG noise 0 / −10 dB: −0.011 / −0.027, FP/h not increased | the decision is **not** driven by muscle-band power |
| delta removed: −0.166; gamma removed: 0.000 | evidence sits in slow activity |
| channels shuffled: −0.237 | the model uses *where* activity is |
| left parasagittal chain dropped: −0.206; right: −0.069 | **asymmetric reliance** on a few channels — CHB-MIT seizures are not left-lateralised, so this looks like a shortcut |
| chb15 FP/h 14.4 → 0.12 when beta removed; → 1.3 with continuous EMG | false alarms caused by fragile fast activity |
| chb17 FP/h 7.9 → 1.2 when delta removed | false alarms caused by slow waves (sleep?) |
| chb12: 0/40 detected clean, 17/40 with Gaussian noise | threshold (0.9+) does not transfer; validation-chosen thresholds sat at the edge of the grid (0.90–0.95) in every fold |

## Decisions

1. **Channel dropout** during training: P = 0.5 a window loses 1–6 random channels;
   P = 0.25 it loses a whole longitudinal chain (value 0 = channel median after
   robust normalisation, same as the drop stress test).
2. **Band-limited noise** during training: P = 0.5, 13–45 Hz, SNR 0–20 dB relative to
   the window's own power, on 20–100 % of channels.
3. Both augmentations are applied identically to ictal and inter-ictal windows and to
   **training batches only**; validation and test are always clean.
4. **Threshold grid extended** to 0.97 / 0.98 / 0.99; the full validation F1 curve is
   saved (`threshold_curve.csv`) and `threshold_at_grid_edge` is flagged.
5. **Longer context**: 8 s windows (not 12 s — with the 50 % overlap rule a 12 s window
   cannot be labelled ictal for seizures shorter than 6 s, and CHB-MIT has seizures of
   that length). With global average pooling the CNN mainly averages more evidence;
   modelling temporal *evolution* would need a sequence model (future work, only if
   8 s helps).
6. **Ablation, one change at a time** (same splits, seeds, epochs, evaluation):
   - A `cnn1d_aug_bp0.5-45`    = baseline + augmentation (4 s)
   - B `cnn1d_aug_w8_bp0.5-45` = A + 8 s windows
   Compared with the baseline per subject (Wilcoxon signed-rank), `scripts/13_compare_runs.py`.

## Honest-reporting rules

- `drop_*` and `emg` stress conditions resemble the augmentations, so for runs A/B
  they are **in-distribution**; robustness claims rest on the *unseen* conditions
  (shuffle, band_stop, gaussian), reported separately.
- The baseline is not re-run: its v5 numbers (grid ending at 0.95) stay as reported.

## New diagnostics

- **Step 11, false-alarm timing**: every detection mapped to clock time (summary
  "File Start Time"), rates normalised by recorded hours per clock hour; night
  (22:00–07:00) vs day Poisson rate-ratio test; relative band power of each false alarm.
  Pre-registered hypothesis H4: delta-dominant false alarms (chb17, chb07) occur at a
  higher rate at night than during the day. Clock time is only a proxy for sleep.
- **Step 12, Integrated Gradients** (Sundararajan et al., 2017) on logits, zero
  (= median) baseline, 32 steps, completeness error reported per window. Outputs
  channel / region / band shares for ictal, false-alarm and background windows and a
  laterality index. Pre-registered hypothesis H5: in the baseline the left
  parasagittal chain receives more attribution than the right (para_LI > 0) in most
  subjects, and augmentation (run A) moves para_LI towards 0.
