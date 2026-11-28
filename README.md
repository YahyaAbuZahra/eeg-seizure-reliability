# EEG Seizure-Detection Reliability

**Do deep-learning seizure detectors look at the brain — or at the muscles?**

This project assesses the *reliability* of deep-learning models for seizure
detection on the CHB-MIT Scalp EEG Database: generalisation to unseen
patients, robustness to artifacts (EMG, channel loss, spectral ablation) and
physiological plausibility of their explanations, validated with a clinical
collaborator.

> Status: **Phase 2 — baseline training** (data audited & preprocessed, EDA done, subject-level splits, CNN1D + EEGNet, clinical event-level evaluation)

---

## Repository layout

```
eeg-reliability/
├── configs/            all settings (YAML) — the single source of truth
│   ├── dataset.yaml    montage, subjects, annotation policy
│   └── preprocess.yaml filter settings (one tag per variant)
├── scripts/            numbered pipeline steps, run in order
│   ├── 00_check_server.sh
│   ├── 01_download_chbmit.sh
│   ├── 02_verify_checksums.sh
│   ├── 03_audit_dataset.py
│   ├── 04_preprocess.py
│   ├── 05_explore.py
│   ├── 06_make_splits.py
│   ├── 07_train.py / 07_train_all.sh
│   ├── 08_summarize.py
│   ├── 09_stress_test.py / 09_stress_all.sh / 10_stress_summary.py
│   ├── 11_false_alarms.py           when / what are the false alarms
│   ├── 12_explain.py / 12_explain_all.sh   Integrated-Gradients maps
│   ├── 13_compare_runs.py           paired comparison of runs
│   ├── 14_app.py                    start the interactive reliability lab
│   ├── 15_calibration.py            temperature scaling + patient-adaptive thresholds
│   └── 16_snapshot.py               compact results snapshot (audit)
├── src/eegrel/         importable, tested library code
│   ├── config.py       config loading + fingerprint
│   ├── provenance.py   run manifests + logging
│   ├── data/           parser, channels, montage, audit, preprocessing, splits
│   ├── analysis/       exploratory data analysis, false-alarm timing
│   ├── models/         CNN1D, EEGNet, CtxTransformer (60 s context, ADR 0009)
│   ├── training/       training loop, prediction, augmentation
│   ├── evaluation/     window + event-level clinical metrics
│   ├── robustness/     perturbations + stress-test runner
│   ├── explain/        Integrated Gradients (channel / region / band evidence)
│   └── app/            back end of the lab: service (numpy), model runner (torch), HTTP (FastAPI)
├── app/frontend/       the lab's browser interface (plain HTML/JS, no build step)
├── tests/              unit + synthetic end-to-end tests (pytest)
├── docs/
│   ├── decisions/      architecture/method decision records (ADRs)
│   └── lab_notebook.md dated log of what was run and what was learned
├── notebooks/          exploration only — never the source of a result
├── data/               raw / interim / processed   (git-ignored)
├── results/            figures, tables, metrics    (git-ignored)
└── logs/               run logs                    (git-ignored)
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dl]"
make test              # all tests must pass before anything else
make check             # step 00: record server specs
tmux new -s download
make download          # step 01: ~43 GB from PhysioNet's AWS mirror, resumable
make verify            # step 02: SHA256 check of every file
make audit             # step 03: measure everything about the raw data
make preprocess        # step 04: 18-channel montage, filtering, float32 arrays
make explore           # step 05: figures + tables in results/eda/
make splits            # step 06: subject-level 5-fold CV
make train-quick       # step 07: 2-epoch smoke test on one GPU
make train-all         # step 07: 5 folds in parallel (one GPU each)
make summarize         # step 08: subject-level results table
make stress-all        # step 09-10: stress tests on the trained folds
make false-alarms      # step 11: false alarms by clock hour + band signature
make explain-all       # step 12: Integrated-Gradients explanations
make compare           # step 13: baseline vs v6 ablations vs EEGNet
make app GPU=5         # step 14: interactive reliability lab (see below)
make calibrate         # step 15: calibration on saved predictions (no retraining)
```

### Models

| config | model | input the model sees | label |
|---|---|---|---|
| `train.yaml` | CNN1D (244 k params) | 4 s | 4 s window |
| `train_cnn1d_aug.yaml` / `_w8` | CNN1D + augmentation | 4 s / 8 s | 4 s / 8 s |
| `train_eegnet.yaml` | EEGNet-8,2 (2.4 k) | 4 s | 4 s |
| `train_ctx_transformer.yaml` | CNN + Transformer (ADR 0009) | **60 s centred on the window** | 4 s window |

All models share splits, labels, thresholds (chosen on validation subjects), event scoring,
stress tests and explanations; only the model input differs.

## How to reproduce

Every number in the manuscript comes from one of four tagged runs. Each run script checks that the
working tree is clean, that `HEAD` is the expected tag and that the tests pass (gate a), and refuses to
start otherwise. Hardware used: one Linux server with NVIDIA RTX A6000 GPUs (48 GB), Python 3.13.
Use `--estimate-only` with any run script for a wall-time estimate first.

**1. Environment and CHB-MIT data** (about 43 GB; CHB-MIT and Siena are downloaded from PhysioNet,
never stored in this repository)

```bash
git clone <repository-url> eeg-reliability && cd eeg-reliability
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dl]"
make test
make download          # CHB-MIT v1.0.0 from PhysioNet's AWS mirror (resumable)
make verify            # SHA-256 of every file
make audit
make preprocess        # 18-channel montage, 0.5-45 Hz filter, float32 arrays
```

The subject-level splits are frozen in `configs/splits/` (SHA-256 in the table below); do not
regenerate them.

**2. Main results (`paper-v1`)**: 12 models x 3 seeds x 5 folds, stress tests, integrated gradients,
Siena (downloaded by the pipeline), statistics and independent verification.

```bash
git checkout paper-v1
tmux new -s revision
GPUS=0,1 bash scripts/run_revision.sh     # -> results/revision_package.tar.gz (+ .sha256)
```

**3. Post-run checks D1-D7 (`paper-v1.1`)**, **replicate agreement E1 (`paper-v1.2`)** and
**Siena with corrected annotations G1 (`paper-v1.3`)**, each from its own tag, in this order:

```bash
git checkout paper-v1.1 && bash scripts/run_addendum.sh   # -> results/addendum_package.tar.gz
git checkout paper-v1.2 && bash scripts/run_e1.sh         # -> results/e1_package.tar.gz
git checkout paper-v1.3 && bash scripts/run_g1.sh         # -> results/g1_package.tar.gz
```

**4. Check every number in the manuscript** against the four packages:

```bash
git checkout submission-v1.3
for p in revision addendum e1 g1; do mkdir -p pkg/$p && tar xzf results/${p}_package.tar.gz -C pkg/$p; done
R="--root-v1 pkg/revision --root-v11 pkg/addendum --root-v12 pkg/e1 --root-v13 pkg/g1"
python scripts/derived_tables.py --root-v1 pkg/revision --root-v11 pkg/addendum
python scripts/manuscript_tables.py $R --check   # tables identical to docs/manuscript/tables/
python scripts/manuscript_figures.py --root-v1 pkg/revision --root-v11 pkg/addendum --root-v13 pkg/g1
python scripts/check_numbers.py $R               # ends with: ALL NUMBERS MATCH
```

`docs/manuscript/number_sources.csv` maps every number in the text (markers N1-N24) to its file and
column in the packages. The preregistration and all amendments are in `docs/preregistration.md`
(tags `prereg-v1.0` to `prereg-v1.5`).

## Provenance and frozen artefacts (audit revision, Phase 0)

Commit hashes changed once, on 2026-11-28, when the author name and e-mail in the history were
corrected (`git filter-repo --mailmap`; file contents unchanged, tag names unchanged). Hashes recorded
in result packages, run manifests and audit snapshots are the old ones; `docs/provenance/commit_map.csv`
maps every old hash to the new one.

- The code is under git. Every result must come from a commit: `scripts/07_train.py` **refuses to
  train from a working tree with uncommitted or untracked files**, and every `run_manifest.json`
  records the full commit, the dirty flag, and torch / CUDA / cuDNN / driver versions.
- `make snapshot` (step 16) writes a compact, committable record of all finished runs
  (fold compositions, thresholds, best epochs, val/test metrics, window counts per class,
  library versions, SHA-256 of checkpoints and predictions) to `results/snapshot/`.
- Preregistration of the revision experiments: `docs/preregistration.md` (amendments are logged there).

| Frozen artefact | SHA-256 |
|---|---|
| `configs/splits/subject_k5_seed42.json` | `9210724fe059d10c2f4435d3b1ed56cdbfdbad178dd612899f604d970d8c976e` |
| `audit/snapshots/snapshot_20261029T055342Z.json` (results of the 5 legacy runs) | `ae5d4d88a8da50fb3324ceee98e30a74d75f38d516ab5cde0692ab04a57eb458` |

## Revision pipeline (prereg v1.2, phases 1–5 + independent verification)

One command runs everything the preregistration (`docs/preregistration.md`, v1.2) asks for, from the
commit tagged `paper-v1`:

```bash
tmux new -s revision
GPUS=4,5 bash scripts/run_revision.sh          # TUAR_DIR=/path/to/tuar optional, never downloaded
bash scripts/run_revision.sh --estimate-only    # wall-time estimate only
```

- **Phases:** 1 legacy re-thresholding → 2/3 training (12 models × 3 seeds × 5 folds) → common
  threshold grid and rescoring → 4 stress tests and IG (all seeds) → 5 Siena (download, gate f,
  preprocessing, prediction, rescoring, stress), F5, optional TUAR → statistics/tables →
  `scripts/verify_independent.py` → `results/revision_package.tar.gz` (+ `.sha256`).
- **GPUs:** only GPUs with no foreign process and enough free memory are used; each job is pinned
  with `CUDA_VISIBLE_DEVICES`. `GPUS=` restricts the candidates.
- **Resume:** each job writes `results/revision/state/markers/<job>.done` (tied to the commit) and its
  own log in `logs/revision/`. Re-running the same command continues where it stopped (training at
  fold level).
- **Gates that stop the run:** a) dirty tree / HEAD ≠ `paper-v1` / failing tests; b) threshold still at a
  grid boundary after extension; c) non-finite loss, fold without predictions, missing checkpoint;
  e) > half of Siena recordings excluded; f) Siena signals before all Phase 2–3 checkpoints exist;
  g) low disk. Gate d (seed-42 vs legacy AUROC differs by > 0.10) is only a flag.
- **Progress:** `results/revision_progress.md` (phase, job, status, elapsed, ETA, flags).
- Design notes: `docs/decisions/0010-revision-pipeline.md`.

### Post-run addendum D1–D7 (prereg v1.3 §11a, tag `paper-v1.1`)

Post-run checks of the frozen `paper-v1` results (see prereg v1.5 §11b for who requested them); no `paper-v1` output is
rewritten. Run after the revision pipeline, from tag `paper-v1.1`:

```bash
tmux new -s addendum
bash scripts/run_addendum.sh            # ≈ 2–3 h; GPUS=… as above
```

- **Gate h:** every `paper-v1` output the addendum reads must equal the returned package
  (SHA-256 `b165cbd7…`); **gate i:** the legacy checkpoints must reproduce their legacy predictions
  (max |Δp| ≤ 1e-4).
- D1 claim checks in the pipeline · D2 post-hoc mean-sign appendix · D3 legacy reproduction · D4
  same-seed replicates (`ctxtf_aug` ×2, `cnn1d_aug` ×1) · D5 AUPRC without near-seizure windows
  (independently verified) · D6 F5 without chb12 · D7 training curves.
- Output: `results/revision/addendum/` and `results/addendum_package.tar.gz` (+ `.sha256`).

## Research principles

1. **Nothing is assumed.** Every fact about the data is measured by the audit.
2. **One config, no magic numbers.** Code reads all parameters from `configs/`.
3. **Every result is traceable.** Each step writes a `run_manifest.json`
   (git commit, config hash, package versions, command).
4. **Subject-level separation.** Recordings of the same person never appear in
   both training and evaluation (CHB-MIT `chb21` = `chb01`).
5. **Clinically meaningful evaluation.** Continuous recordings, event-level
   sensitivity and false alarms per hour — not balanced window accuracy.
6. **Decisions are written down** in `docs/decisions/` before they are coded.

## Data

CHB-MIT Scalp EEG Database v1.0.0 — PhysioNet
(<https://physionet.org/content/chbmit/1.0.0/>). Please cite:

- Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset
  Detection and Treatment*. PhD thesis, MIT.
- Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
  *Circulation* 101(23):e215–e220.

## The reliability lab (interactive)

A browser tool to inspect any recording with the trained models, out of sample only
(each recording is scored by the fold model for which its subject was a test subject).

- EEG traces (18-channel double banana, µV, 1 s grid) with annotated seizures and detections
- 10-20 head map: select channels; after an explanation, line darkness = share of attribution
- whole-recording probability timeline, decision threshold, detections; a second model for comparison
- live perturbations, identical to the stress tests: broadband noise, muscle noise, removing a region,
  selected channels or a frequency band, shuffling channels; the recording is re-scored on the GPU
- spectrum of the page (recorded vs perturbed), Integrated Gradients for any 4 s window
- Results tab: all runs, stress-test deltas, per-subject table, laterality of evidence

```bash
pip install -e ".[app]"                  # once, on the server
make app GPU=5                           # on the server; keep it running
ssh -N -L 8000:localhost:8000 <server>  # on your laptop, second terminal
# open http://localhost:8000
```
The server listens on 127.0.0.1 only; it is reachable solely through the SSH tunnel.

### Updating the server from Windows (one step)

`tools/windows/deploy.ps1` uploads the newest `eeg-reliability-v*.zip` from Downloads or Desktop,
unpacks it on the server, runs the tests and restarts the lab; `tools/windows/open_lab.ps1` opens it.
```powershell
powershell -ExecutionPolicy Bypass -File .\deploy.ps1
powershell -ExecutionPolicy Bypass -File .\open_lab.ps1
```

