# ADR 0009 — A long-context CNN + Transformer detector

Date: 2026-10-20 · Status: accepted · Evidence: ADR 0007/0008 results, literature review

## Context
- All models so far decide from 4 s (or 8 s) of EEG. Every model plateaus at event-F1 ≈ 0.46 and
  window AUROC ≈ 0.90 on unseen subjects; calibration (ADR 0008) cannot move the ranking.
- A clinician never reads 4 s in isolation: onset, evolution and termination take tens of seconds.
- The best systems of the 2025 seizure-detection challenge (SzCORE; Dan et al., ICML 2026) share two
  ideas: a convolutional front end and a Transformer over ~60 s of context (SeizureTransformer,
  Wu et al. 2025, winner, F1 ≈ 0.43 on the hidden set; LookAroundNet, 2026, which shows that looking
  *after* the window also helps). EEG foundation models did not reliably beat such baselines.
- RobustSeiz (arXiv 2609.04007) benchmarks robustness of seizure detectors; our contribution is the
  per-model *mechanistic* reliability analysis (stress × explanation × false-alarm phenotypes ×
  calibration), so a stronger model is a test case for whether reliability findings generalise.

## Decision
1. New model `ctx_transformer` (src/eegrel/models/ctx_transformer.py, ≈ 4.2 M params):
   conv stem + 5 residual conv blocks (×64 down-sampling → one token per 0.25 s) → 4 pre-norm
   Transformer layers (d=256, 4 heads) → head on [mean of the central 4 s tokens ; mean of all tokens].
2. The label, the window grid (1 s test step) and every metric are unchanged: the model is still
   asked "is this 4 s window ictal?", it just sees 28 s before and after (`data.context_s: 60`).
   Inputs beyond the recording edges are zero (= channel median after robust normalisation).
3. Same augmentation as the aug run (applied to the full input). AdamW lr 3e-4, wd 0.01,
   gradient clipping 1.0, batch 128, ≤ 30 epochs, early stopping on validation AUPRC.
4. Not adopted (yet): pre-training on TUSZ/Siena (data licence + changes the comparison),
   patient-specific fine-tuning / mixture of experts (future experiment, needs labelled data of the
   test patient — a different clinical claim).

## Consequences
- Offline / retrospective use: each decision uses 28 s of *future* signal. The reported latency is
  in recording time; in live monitoring the alarm would come up to 28 s later. This is stated next
  to every latency figure; an online variant would use a causal (past-only) context.
- Inference and stress tests are ~15× more expensive per window (overlapping 60 s inputs).
- Comparison against CNN1D-aug with the same paired Wilcoxon + Holm protocol (ADR 0007).
