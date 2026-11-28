# Do architecture and context gains in EEG seizure detection survive seeds, subject-level testing and external data?

**A pre-specified reliability study of deep-learning seizure detectors on CHB-MIT, with external validation on Siena.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24632292.svg)](https://doi.org/10.5281/zenodo.24632292)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
![Tests](https://img.shields.io/badge/tests-162%20passed-brightgreen.svg)

Code, preregistration and analysis for the manuscript of the same title (Yahya ABUZAHRA,
INESC-ID, Lisbon; submitted to the *Journal of Neural Engineering*). Every number in the paper is
produced by a tagged commit of this repository and checked automatically against the result packages.

---

## Summary

We trained **12 models** (a 1D CNN and EEGNet up to a 60 s CNN-Transformer) with **3 seeds** each under
**subject-level 5-fold cross-validation** on CHB-MIT (23 subjects, 198 seizures) and applied them
without retraining to the **Siena** database (14 patients). The primary endpoint was per-subject
**event F1**. A result counted as a claim only if it was Holm-significant, had the same sign in every
seed and, for key comparisons, pointed the same way on Siena. The rules were fixed in a
preregistration time-stamped in git before the confirmatory runs.

**Main findings**

- No architecture or context comparison improved event F1, and none replicated on Siena.
- Long context raised window AUPRC in the Transformer (median +0.118 over the same model at 4 s), in
  every seed and on Siena; better window ranking did not give better alarms.
- Removing δ or θ power, or shuffling channels, lowered AUROC in most models; integrated gradients
  pointed to β/γ bands whose removal had no effect.
- Same-seed Transformer retrainings detected nearly the same seizures but placed false alarms
  differently; CNN retrainings were identical.

## Repository at a glance

| Path | Content |
|---|---|
| `docs/preregistration.md` | Preregistration v1.0–v1.5 with every amendment (tags `prereg-v1.0` … `prereg-v1.5`) |
| `src/eegrel/` | Tested library: data parsing and montage, models, training, event scoring, stress tests, integrated gradients, statistics |
| `scripts/` | Numbered pipeline steps and the four tagged run scripts (`run_revision.sh`, `run_addendum.sh`, `run_e1.sh`, `run_g1.sh`) |
| `configs/` | All settings (YAML), frozen subject-level splits, Siena annotation corrections |
| `docs/manuscript/` | Tables, figures, number-to-source map (`number_sources.csv`), reference list |
| `docs/decisions/` | Design decision records (ADRs) |
| `docs/lab_notebook.md` | Dated log of what was run |
| `tests/` | Unit and synthetic end-to-end tests (`pytest`) |

Raw EEG is **not** included; both databases are downloaded from PhysioNet by the scripts.

## Tags

| Tag | What it fixes |
|---|---|
| `prereg-v1.0` … `prereg-v1.5` | Preregistration and its amendments, each committed before the code it governs |
| `paper-v1` | Main confirmatory results (12 models × 3 seeds × 5 folds, Siena, statistics) |
| `paper-v1.1` | Post-run checks D1–D7 |
| `paper-v1.2`, `paper-v1.2.1` | Replicate agreement E1 (post hoc) |
| `paper-v1.3`, `paper-v1.3.1` | Siena with corrected annotations G1 (post hoc) |
| `submission-v1.3` | Version archived on Zenodo with the submitted manuscript |

## How to reproduce

Every number in the manuscript comes from one of four tagged runs. Each run script checks that the
working tree is clean, that `HEAD` is the expected tag and that the tests pass (gate a), and refuses to
start otherwise. Hardware used: one Linux server with NVIDIA RTX A6000 GPUs (48 GB), Python 3.13.
Use `--estimate-only` with any run script for a wall-time estimate first.

**1. Environment and CHB-MIT data** (about 43 GB; CHB-MIT and Siena are downloaded from PhysioNet,
never stored in this repository)

```bash
git clone https://github.com/YahyaAbuZahra/eeg-seizure-reliability.git eeg-reliability && cd eeg-reliability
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

**4. Check every number in the manuscript** against the four packages. The packages are produced by
steps 2-3 and are also archived with this repository on Zenodo (doi:10.5281/zenodo.24632292, files
`*_package.tar.gz` with `SHA256SUMS`); to check the numbers without re-running, download them into `results/`:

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

## Provenance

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

## Data

Both databases are public, de-identified and used under their PhysioNet licences; no new data were
collected.

- **CHB-MIT Scalp EEG Database v1.0.0**: <https://physionet.org/content/chbmit/1.0.0/>
  (Guttag, 2010, doi:10.13026/C2K01R; Shoeb, 2009).
- **Siena Scalp EEG Database v1.0.0**: <https://physionet.org/content/siena-scalp-eeg/1.0.0/>
  (Detti, 2020, doi:10.13026/5d4a-j060; Detti, Vatti and Zabalo Manrique de Lara, 2020,
  *Processes* 8(7), 846).
- PhysioNet: Pollard et al., 2026, *Nature Health*, doi:10.1038/s44360-026-00096-z.

## Citation

If you use this code, please cite the paper and the archived software (see `CITATION.cff`):

> ABUZAHRA, Y. (2026) *Do architecture and context gains in EEG seizure detection survive seeds,
> subject-level testing and external data? A pre-specified reliability study.* Software, Zenodo,
> doi:10.5281/zenodo.24632292.

## Licence

Code: [MIT](LICENSE). The EEG databases keep their own PhysioNet licences.

## Use of generative AI

Claude (Anthropic) was used for design critique, methodological review, code, analysis and drafting;
see the manuscript's statement on the use of generative AI. All results were produced by the code in
this repository and checked by the author.

---

## Further technical documentation

### Research principles

1. **Nothing is assumed.** Every fact about the data is measured by the audit.
2. **One config, no magic numbers.** Code reads all parameters from `configs/`.
3. **Every result is traceable.** Each step writes a `run_manifest.json`
   (git commit, config hash, package versions, command).
4. **Subject-level separation.** Recordings of the same person never appear in
   both training and evaluation (CHB-MIT `chb21` = `chb01`).
5. **Clinically meaningful evaluation.** Continuous recordings, event-level
   sensitivity and false alarms per hour — not balanced window accuracy.
6. **Decisions are written down** in `docs/decisions/` before they are coded.

### Models (legacy configurations)

| config | model | input the model sees | label |
|---|---|---|---|
| `train.yaml` | CNN1D (244 k params) | 4 s | 4 s window |
| `train_cnn1d_aug.yaml` / `_w8` | CNN1D + augmentation | 4 s / 8 s | 4 s / 8 s |
| `train_eegnet.yaml` | EEGNet-8,2 (2.4 k) | 4 s | 4 s |
| `train_ctx_transformer.yaml` | CNN + Transformer (ADR 0009) | **60 s centred on the window** | 4 s window |

All models share splits, labels, thresholds (chosen on validation subjects), event scoring,
stress tests and explanations; only the model input differs.

### Revision pipeline (prereg v1.2, phases 1–5 + independent verification)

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

#### Post-run addendum D1–D7 (prereg v1.3 §11a, tag `paper-v1.1`)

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

### The reliability lab (interactive)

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

#### Updating the server from Windows (one step)

`tools/windows/deploy.ps1` uploads the newest `eeg-reliability-v*.zip` from Downloads or Desktop,
unpacks it on the server, runs the tests and restarts the lab; `tools/windows/open_lab.ps1` opens it.
```powershell
powershell -ExecutionPolicy Bypass -File .\deploy.ps1
powershell -ExecutionPolicy Bypass -File .\open_lab.ps1
```

