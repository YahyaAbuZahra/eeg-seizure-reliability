# ADR 0008 — Post-hoc calibration and patient-adaptive thresholds

Date: 2026-10-20 · Status: accepted · Evidence: ADR 0007 results

## Context
- Validation-chosen thresholds sit at the top of the grid (0.95 baseline; 0.99 in two folds of the
  augmented runs) → the models are over-confident on inter-ictal data of new subjects.
- chb12: 0/40 seizures detected on recorded data, 17/40 when Gaussian noise raises all outputs → the
  model ranks chb12 seizures above its background, but the whole output distribution is shifted below
  the global threshold. A global threshold cannot serve a subject whose baseline output differs.

## Decision
The trained models are not changed. Step 15 re-scores the saved validation/test predictions with:
1. **Measurement** — reliability diagram, ECE (10 equal-width bins), Brier score on test windows.
2. **Temperature scaling** (Guo et al., 2017): one T per fold, fitted on validation windows by NLL;
   threshold re-selected on validation. Monotonic → AUROC/AUPRC unchanged by construction.
3. **Recording-adaptive score** (no labels): z = (logit − median) / (IQR/1.349) of the model's own
   outputs on the same recording; threshold on z chosen on validation subjects.
   - *offline*: statistics over the whole recording (retrospective review of a long-term EEG);
   - *causal*: statistics over the preceding 30 min only (usable during monitoring);
     z = 0 until 30 windows of history exist; scale floored at 0.25 logit.
4. Sanity check: the "raw" method must reproduce the reported test counts exactly (logged if not).

## Honest-reporting rules
- Paired Wilcoxon per subject vs. the reported results; 3 metrics × 3 methods → treat as exploratory.
- The offline variant uses future data of the same recording (no labels); only the causal variant
  supports a claim about online monitoring.
