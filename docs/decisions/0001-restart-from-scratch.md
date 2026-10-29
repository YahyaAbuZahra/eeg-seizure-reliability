# ADR 0001 — Restart the pipeline from scratch

- **Date:** 2026-10-19
- **Status:** accepted

## Context
A first iteration (Colab, early 2026) produced a single-patient model and a
6-fold cross-patient study (CNN: sensitivity 66.4 ± 17.6 %; CNN+BiLSTM+Attention:
55.7 ± 17.8 %). A review of that work found issues that make its numbers
unsuitable for publication:

1. Window-level random splits within a patient (leakage through 50 %-overlapping windows).
2. Balancing (1:1) applied before splitting, and test sets balanced 50/50 —
   not representative of clinical prevalence (< 1 % ictal).
3. `chb21` (same subject as `chb01`) could fall on the other side of a split.
4. Duplicated `T8-P8` channel fed to the model twice.
5. No per-recording normalisation; inconsistent descriptions across reports
   (filter type, dropout, balancing ratio).
6. "Real-time" demo evaluated on a file that was part of training.

## Decision
Rebuild the pipeline in a versioned repository, starting with an independent
audit of the raw data. Old results are kept **only** as a reference point to
compare against, never reused.

## Consequences
- More upfront work (≈ 1 week) before any model is trained.
- Every later claim can be traced to code, config and data checks.
