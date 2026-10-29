# ADR 0005 — Training and evaluation protocol

- **Date:** 2026-10-19
- **Status:** accepted (baseline); values live in `configs/train.yaml`

## Inputs
- 4 s windows (1024 samples × 18 channels); label = ictal if ≥ 50 % of the window
  overlaps an annotated seizure.
- **Per-recording robust normalisation** `(x − median) / (IQR / 1.349)`, clipped at ±20.
  Evidence: median channel std differs 5× between subjects (16 µV chb15 vs 84 µV chb06,
  EDA figure 02). Without it, amplitude identifies the child rather than the seizure.

## Training sampling
- Each epoch is re-drawn: 4 000 ictal windows (any start whose window is ictal →
  continuous time jitter) + 5× as many inter-ictal windows drawn uniformly over all
  inter-ictal time. Over epochs the model sees the full diversity of background EEG,
  unlike a fixed 1:1 undersampled set (iteration 1).
- **Subject-balanced** for both classes, so chb12 (40 seizures) and chb04 (156 h) do
  not dominate.
- No balancing is applied to validation or test.

## Models
- `cnn1d`: the iteration-1 architecture (3 temporal conv blocks, kernels 7/13/25, GAP).
- `eegnet`: EEGNet-8,2 (Lawhern et al., 2018), kernel = sfreq/2 — published reference
  with explicit spatial filters.

## Optimisation
AdamW (lr 1e-3, wd 1e-4), BCE-with-logits, batch 256, bf16 autocast on GPU,
ReduceLROnPlateau on validation AUPRC, early stopping (patience 8, max 40 epochs).

## Model selection and threshold — validation subjects only
- Model selection: **window AUPRC** on continuous validation recordings
  (informative at 0.3 % prevalence; AUROC is reported but saturates).
- Decision threshold: maximises **event-level F1** on validation.
- Test subjects are scored once with the frozen model and threshold.

## Event-level scoring (clinical)
Moving average over 3 windows (short on purpose: chb16 seizures last 6–14 s) →
threshold → detections merged if < 10 s apart → detections longer than 300 s split →
any-overlap matching with tolerance 30 s before onset / 60 s after offset (as in SzCORE).
Reported: sensitivity, false alarms per hour, precision, F1, median latency — pooled and
**per subject**.

### Why detections are split
A unit test revealed that, without splitting, a model raising one alarm that never
switches off scores 1 detection, 0 false alarms, F1 = 1. Splitting makes a constant
alarm cost one false alarm per 5 minutes (`tests/test_metrics.py::test_constant_alarm_is_penalised`).
