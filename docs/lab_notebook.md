# Lab notebook

One entry per working session: what was run, what came out, what was decided.
Newest entry on top.

---

## 2026-11-09 — paper-v1 results reviewed; addendum D1–D7 prepared

**Done**
- paper-v1 run finished on g07 (37 h, ~1,000 jobs, 0 failed, no gate fired); package SHA-256
  `b165cbd7…`; independent verification 6,698 checks, 0 failures. Final report written.
- Main result: no primary comparison passes the claim rule; the single-seed ctxtf advantage does not
  replicate. Six claims pass (AUPRC C1/C3, delta/theta/shuffle reliance, F5).
- Supervisor: seed rule unchanged; claim checks into the pipeline; checks before writing (legacy
  reproduction, same-seed replicates, AUPRC without near-seizure windows, F5 without chb12, training
  curves). Prereg v1.3 (§11a) committed and tagged before the code.
- Static diff v13 → paper-v1 for the ctxtf training path: no change at default options (model,
  windowing, sampler, config identical); D3/D4 test this empirically.

**Next**
- Run the addendum on g07 from tag `paper-v1.1`; update the report; then write the manuscript (JNE).

---

## 2026-11-06 — Revision pipeline (prereg v1.2) implemented

**Done**
- Prereg v1.2 (B1–B5) committed and tagged `prereg-v1.2` before any new code.
- All remaining phases implemented as one resumable pipeline (`scripts/run_revision.sh`,
  `src/eegrel/revision/`): common threshold grid with extension rule, rescoring (event, matched-FP,
  SzCORE), statistics families F1–F5 with Holm, causal normalisation for the causal models,
  context-length curve (4/16/30/60 s), Siena preprocessing behind gate f, stress tests and IG for all
  seeds, F5 hard-subject analysis, optional TUAR, package with SHA-256 manifest.
- Independent verification (`scripts/verify_independent.py`, no project imports).
- End-to-end smoke test on synthetic data (`scripts/dev/smoke_revision.py`) passes all phases.

**Next**
- Run on g07 from tag `paper-v1`; return `results/revision_package.tar.gz` for the final report.

---

## 2026-10-19 (late night) — EEGNet, run A, false-alarm timing, IG; reliability lab built

**Results**
- EEGNet (2.4k params) ≈ CNN1D (244k): AUROC 0.867 vs 0.891, no significant paired difference.
  Same hard subjects (chb06/12/13/14/16) → difficulty is in the data. chb14 EEGNet AUROC 0.10.
- Run A (augmentation): FP/h 1.92 → 0.49, AUPRC 0.347 → 0.394 (raw p 0.031 / 0.015; Holm 0.12 / 0.075),
  sensitivity 0.61 → 0.55, latency 12.8 → 20.7 s. Thresholds 0.99 in two folds (calibration issue).
- Step 11: H4 rejected pooled (night 1.66 vs day 1.75 FA/h, p = 0.28); chb17 night-biased (RR 1.75).
  Three FA phenotypes: night-delta (chb17), day-beta (chb15), day-theta (chb13).
- Step 12: baseline evidence mildly left-lateralised (LI +0.073, p = 0.018); run A MORE lateralised
  (LI +0.095, para_LI +0.101) → H5 second half rejected; left evidence likely reflects the data.

**Built** — reliability lab (step 14): numpy service + torch runner + FastAPI + plain-JS front end.
Out-of-sample only; perturbations identical to the stress tests; 12 service tests.

**Running** — stress tests of run A; run B (8 s windows) training.

---

## 2026-10-19 (evening) — Baseline stress results read; v6 written

**Results (baseline CNN1D, stress tests, 5 folds, step 2 s)**
- EMG has almost no effect → the model does not respond to muscle-band power.
- Delta removal −0.166 ΔAUROC, shuffle −0.237, 9 dropped channels −0.233.
- Left parasagittal drop −0.206 vs right −0.069, harmful in chb02/08/10/19/20/23 → shortcut suspected.
- chb14 collapses under Gaussian 0 dB (AUROC 0.89 → 0.05) and continuous EMG (0.29).
- chb12: 0/40 seizures detected clean, 17/40 with noise → threshold does not transfer.
- Continuous EMG cut chb15 false alarms 14.4 → 1.3 /h; beta removal → 0.12 /h.

**Decided** — ADR 0007: channel/region dropout + 13–45 Hz noise augmentation,
threshold grid to 0.99, 8 s window ablation, false-alarm timing (step 11),
Integrated Gradients (step 12), paired run comparison (step 13).
Hypotheses H4 (night delta false alarms) and H5 (left-parasagittal attribution) written before running.

**Running** — EEGNet 5-fold training (`configs/train_eegnet.yaml`).

---

## 2026-10-19 (night, cont.) — Training launched, stress tests written

- Server: PyTorch 2.14.1+cu130, 6 GPUs visible; 45 tests pass (incl. CPU training test).
- Smoke run (3 train subjects, 2 epochs): pipeline OK, ~2–3 s/epoch on an A6000.
  Illustration of AUROC vs AUPRC under 0.3 % prevalence: val AUROC 0.95, AUPRC 0.06.
  chb12 test AUROC 0.55 even in the smoke run (EDA: little power change in chb12).
- Full CNN1D 5-fold training launched on GPUs 0–4.
- Stress-test module + ADR 0006, hypotheses written down before running.

---

## 2026-10-19 (night) — EDA findings, training pipeline written

**EDA findings (results/eda/bp0.5-45)**
- Ictal power is higher than inter-ictal across 1–45 Hz (largest absolute gap in delta/theta).
- Strong heterogeneity across subjects: broadband increase (chb02/03/05/09/10/19),
  low-frequency-only (chb01/08/24), little change or decrease (chb06/13/14/16).
- chb19: gamma ×128 during seizures — candidate muscle contamination; key case for
  the artifact study. Hypothesis: subjects with small power change will be the hardest.
- Amplitude differs 5× across subjects → per-recording normalisation (ADR 0005).
- Re-referenced chb12 files lie within the spectral range of native files → kept.
- Narrow spectral peaks (~16/28/32/44 Hz) in some inter-ictal spectra → likely
  equipment artifacts; to investigate.
- BUG found by visual review: heatmap cell labels were shifted by two columns
  (colours were right). Fixed — labels and colours now come from one matrix.

**Pipeline**
- Windowing / normalisation / balanced re-sampled epochs, CNN1D + EEGNet,
  training loop with AUPRC model selection and event-F1 threshold, clinical metrics.
- BUG found by a unit test: an always-on alarm scored F1 = 1. Fixed by splitting
  detections > 300 s; regression test added.

---

## 2026-10-19 (evening) — Preprocessing done, EDA and splits ready

**Done**
- `make preprocess`: 686/686 recordings, 982.9 h, 198 seizures, 3 re-referenced
  files (chb12_27–29), 10 chb24 seizure-free files kept, 0 flat channels, 33 s on 32 workers.
- Re-referencing concern for chb12_27 dropped: its extreme-amplitude rate (0.48 %)
  is mid-range for the dataset (max 2.75 %, chb24_21).
- Note for the artifact study: chb24_22 is seizure-free yet in the top-3 for
  extreme amplitudes.
- Wrote EDA (overview, amplitude, ictal vs inter-ictal spectra, band-change
  heatmap, seizure examples, derivation check) and subject-level splits (ADR 0004).
- 26 tests pass.

**Next**
- `make explore`, `make splits` on the server; review figures with the clinical partner.
- Windowed dataset + models + training loop.

---

## 2026-10-19 (afternoon) — Data acquired, audited, decisions taken

**Done**
- Server g07 characterised: 6× RTX A6000 48 GB, 1 TB RAM, 112 threads, Python 3.13 venv.
- Download: wget from physionet.org ran at < 1 MB/min (≈ 40 days for 43 GB);
  switched to PhysioNet's AWS S3 mirror → ~40 MiB/s, finished in minutes.
- `make verify`: 856 files, 0 checksum problems.
- `make audit`: 24 cases / 23 subjects, 686 files, 982.9 h, 198 seizures (0.328 % ictal).
- Follow-up checks: correlation exceptions limited to chb15 and chb12_32…42;
  chb24 unlisted files have no `.seizures` file; chb12_27–29 are referential,
  with an `01`/`O1` typo in the header.

**Decided** — ADR 0002 (18-channel double banana, re-referencing for chb12_27–29,
chb24 unlisted = seizure-free) and ADR 0003 (0.5–45 Hz zero-phase Butterworth,
normalisation deferred to dataset time).

**Next**
- `make preprocess-quick`, inspect, then `make preprocess`.
- EDA figures; subject-level splits.

---

## 2026-10-19 — Project restart

**Done**
- Created repository structure, config, provenance + logging utilities.
- Wrote summary parser (handles un-indexed seizure lines, the chb09_08 index
  typo, montage changes, irregular spacing) — tested on real PhysioNet excerpts.
- Wrote dataset audit (reads raw EDF headers, checks channel coverage,
  duplicates, redundant channels by correlation, seizure annotations).
- 7/7 tests pass (parser + synthetic end-to-end audit).

**Next**
- Step 00–02 on the lab server: specs, download, checksum verification.
- Step 03: `make audit-quick`, then `make audit`; review `audit_report.md`.

**Open questions**
- Is `P7-T7` exactly `-T7-P7` in every file? (audit will measure)
- How to treat chb12 files recorded with a referential montage?

## 2026-10-20 — v13: long-context CNN + Transformer (ADR 0009)
- New model `ctx_transformer`: sees 60 s, decides on the central 4 s. Same protocol as all runs.
- Context plumbing: `data.context_s` → `input_samples`, `context_window`, `pad_for_context`;
  used by training, prediction, stress tests, explanations and the lab.
- Train: `make train-all CONFIG=configs/train_ctx_transformer.yaml GPUS="4 5"`.
