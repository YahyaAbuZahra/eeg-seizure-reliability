# Preregistration — revision after the technical audit (Phases 1–5)

Version 1.0 · 2026-10-29 · Status: **committed before any Phase 2–4 experiment**; awaiting
supervisor confirmation. Any later change is recorded in the amendment log (§12) with its date,
reason and the commit that introduced it. Nothing in this document may be edited silently.

---

## 1. Honest statement of what was already known when this was written

This is **not a blind preregistration** for the CHB-MIT cross-validation. Before writing it, we had
seen the cross-validated **test-subject** results of five seed-42 runs:
- `cnn1d_bp0.5-45`
- `eegnet_bp0.5-45`
- `cnn1d_aug_bp0.5-45`
- `cnn1d_aug_w8_bp0.5-45`
- `ctxtf_aug_bp0.5-45`

For these runs we had seen the main metrics, stress tests (not EEGNet), IG explanations (baseline,
aug and ctxtf only), false-alarm analyses (baseline and ctxtf) and calibration (aug_w8 and ctxtf);
see `technical-audit-report.md`.

Earlier design choices were informed by these CV test-subject results:
- the threshold grid;
- the augmentation scheme (ADR 0007);
- the 8 s window;
- the decision to build a 60 s context model (ADR 0009);
- the recording-z calibration variants (ADR 0008).

Every subject of CHB-MIT has therefore served as a test subject during development.

Consequences:
1. **CHB-MIT results are confirmatory only with respect to new runs** (Phase 2 seeds and the Phase 3
   ablations). They remain exposed to design-level selection bias.
2. The **Siena Scalp EEG Database (Phase 4) is the only untouched data** and carries the prospective
   test of the main hypotheses (§7). We commit not to load, inspect or score Siena signals before:
   - this document,
   - the Phase 2–3 models, and
   - the Siena threshold rule

   are committed. Reading the Siena channel lists, sampling rates and annotation format to write
   the loader is allowed and will be logged.

## 2. Frozen elements (unchanged from the audit baseline unless stated)

| Element | Frozen value | Source |
|---|---|---|
| Data | CHB-MIT v1.0.0; 23 subjects (chb21 = chb01) | `configs/dataset.yaml` |
| Montage | 18-pair longitudinal bipolar double banana | `configs/dataset.yaml` |
| Preprocessing | Butterworth order 4, 0.5–45 Hz, zero-phase; per-recording robust normalisation, clip ±20 | `configs/preprocess.yaml`, `src/eegrel/data/windows.py` |
| Splits | `configs/splits/subject_k5_seed42.json` (SHA-256 in README after Phase 0.2) | step 06 |
| Labels | 4 s target window, ictal if ≥ 50 % overlap with an annotation | `windows.py` |
| Event scoring (ours) | smoothing 3 windows, merge 10 s, split > 300 s, any-overlap with −30 s / +60 s tolerance | `src/eegrel/evaluation/metrics.py` |
| Threshold selection | max pooled validation event-F1; ties → lower FP/h | `metrics.select_threshold` |
| Checkpoint | epoch with max validation window AUPRC | `src/eegrel/training/train.py` |
| Code | every reported number comes from one tagged commit (planned tag `paper-v1`); training refuses a dirty tree | `src/eegrel/provenance.py` |

## 3. Threshold grids (Phase 1.1)

- **Probability grid:** 0.05, 0.10, …, 0.95, then 1 − 10^−k for k = 1.5, 2, 2.5, 3, 3.5, 4, i.e.
  0.968377, 0.99, 0.996838, 0.999, 0.999684, 0.9999.
- **Extension rule (fixed in advance):** if any fold of any run selects the largest (or smallest)
  grid value, the grid is extended by k = 4.5, 5, … (or 0.01, 0.02 at the bottom) **for all runs
  alike**, and every run is re-thresholded. This repeats until no fold is at a boundary. The number
  of boundary hits before and after is reported.
- **Recording-z grid (calibration step):** 1.0–10.0 in steps of 0.5, then 12, 15, 20, 25, 30, 40, 50,
  60, 80, 100, 150, 200. The same extension rule applies.

## 4. Models, seeds and hyperparameters

All runs use seeds **42, 43, 44**. Seed-42 runs are **retrained** under the committed code: the legacy
runs were produced without version control, so identity of the code path cannot be proven. Legacy
predictions are used only in Phase 1 (re-thresholding, labelled *legacy*) and as a reproducibility
check against the new seed-42 runs.

| ID | Config | Architecture | Input / target | Optimiser set | Phase |
|---|---|---|---|---|---|
| `cnn1d` | `train.yaml` | CNN1D (≈244k) | 4 s / 4 s | CNN set | 2 |
| `cnn1d_aug` | `train_cnn1d_aug.yaml` | CNN1D + augmentation | 4 s / 4 s | CNN set | 2 |
| `eegnet` | `train_eegnet.yaml` | EEGNet-8,2 | 4 s / 4 s | CNN set | 2 |
| `ctxtf_aug` | `train_ctx_transformer.yaml` | conv encoder + 4-layer Transformer | 60 s centred / 4 s | TF set | 2 |
| `ctx_cnn` | new | same conv encoder, **no Transformer**, same centre+global head | 60 s centred / 4 s | TF set | 3.1 |
| `ctx_cnn_4s` | new (**addition**, see note) | same conv encoder, no Transformer | 4 s / 4 s | TF set | 3 |
| `ctxtf_4s` | new | CtxTransformer | 4 s / 4 s | TF set | 3.2 |
| `ctxtf_causal` | new | CtxTransformer, head on the **last** 16 tokens | 56 s past + 4 s target at the end | TF set | 3.3 |
| `cnn1d_aug_mo` | new | CNN1D + augmentation | 4 s / 4 s | **TF set** | 3.4 |
| `ctxtf_16s`, `ctxtf_30s` | optional | CtxTransformer | 16 s / 30 s centred | TF set | 3.5 |

- **CNN set:** AdamW lr 1e-3, weight decay 1e-4, batch 256, 4000 positives per epoch (+5× negatives),
  ≤ 40 epochs, patience 8, no gradient clipping, validation step 2 s.
- **TF set:** AdamW lr 3e-4, weight decay 1e-2, batch 128, 3000 positives per epoch (+5× negatives),
  ≤ 30 epochs, patience 6, gradient clipping 1.0, validation step 4 s.
- **Both sets:** subject-balanced sampling; ReduceLROnPlateau (factor 0.5, patience 3); bf16
  autocast; final validation and test at a 1 s step.
- **Augmentation** (all `*_aug*` and all Phase 3 models): as ADR 0007 (p 0.5 / 0.5 / 0.25).
- **`aug_w8`** is not part of Phase 2–3. Its legacy seed-42 run is re-thresholded in Phase 1 and
  reported as exploratory.
- **Note on `ctx_cnn_4s`:** the supervisor's Phase 3 list gives three cells of the 2 × 2 table.
  `cnn1d_aug_mo` differs from the conv encoder in architecture as well, so we add `ctx_cnn_4s` to
  complete the 2 × 2 (architecture ∈ {conv encoder, conv encoder + Transformer} ×
  context ∈ {4 s, 60 s}) with **one** encoder. `cnn1d_aug_mo` links the 2 × 2 to the earlier CNN1D
  results.
- **Compute rule:** if compute forces fewer seeds for `cnn1d_aug_mo` or the optional context
  lengths, the minimum is 1 seed. This is reported, and these runs are then exploratory only.
- **No hyperparameter tuning** of any model. Early best epochs are **not** corrected unless an
  amendment is registered before the run (Phase 2.3 flag: report if most `ctxtf_aug` best epochs ≤ 3).

### Causal variant (Phase 3.3)
- Context strictly from the past: input = [t − 56 s, t + 4 s), and the head pools the final 4 s of
  tokens.
- **Normalisation:** past-only running robust statistics, i.e. the per-channel median and IQR of
  the filtered signal over the preceding 30 min. Before 5 min of history exist, no score is
  produced (treated as "no alarm").
- **The 0.5–45 Hz filter remains zero-phase** (a preprocessing change is out of scope). Its
  look-ahead is limited to the filter's impulse response, but this residual non-causality is
  stated as a limitation of every latency claim.

## 5. Endpoints

- **Primary endpoint:** per-subject **event-level F1** (our scoring, §2), at the validation-selected
  threshold, averaged over the 3 seeds for each subject.
- **Secondary endpoints:**
  - event sensitivity;
  - FP/h;
  - sensitivity at matched FP/h ∈ {0.1, 0.25, 0.5, 1.0}, from the test-set operating curve
    (descriptive, never used for selection);
  - median latency;
  - window AUROC and AUPRC.

  Window metrics carry the note that context models see neighbouring seizure segments.
- **Reporting:** every table reports **pooled** (all subjects' events and hours together) **and
  subject-mean** values.
- **Official SzCORE scoring:** the `timescoring` package with default parameters is reported next
  to our scoring for the primary and secondary event metrics. If it cannot be installed this is
  stated and it is skipped. It is not used for any decision.

## 6. Statistical analysis (all comparisons)

- **Unit:** the subject (n = 23 on CHB-MIT). Values are seed-averaged per subject. Tests are paired.
- **Effect size:** median paired difference; mean paired difference also reported.
- **Interval:** 95 % paired bootstrap CI over subjects (percentile method), 10,000 resamples,
  `numpy.random.default_rng(2026)`.
- **Test:** Wilcoxon signed-rank, two-sided (SciPy default zero handling). p is reported with ≥ 4
  significant digits.
- **Multiplicity:** Holm–Bonferroni **within each family below**. Nothing outside a family is
  called significant.
- **Influence (key comparisons C1, C3, C6):** leave-one-subject-out, recomputing the median
  difference and the Wilcoxon p for each left-out subject. We report the range, and whether any
  single subject flips the sign or the Holm decision.
- **Per-seed consistency:** the primary comparisons are also run within each seed. "Holds across
  seeds" means the same sign of the median difference in all three seeds.

## 7. Hypotheses and comparison families

**Family F1 — primary, CHB-MIT CV, endpoint event F1 (Holm over 7):**

| ID | Comparison (B − A) | Question |
|---|---|---|
| C1 | `ctxtf_aug` − `cnn1d_aug` | main model vs the best earlier model |
| C2 | `ctx_cnn` − `ctx_cnn_4s` | effect of 60 s context, conv encoder |
| C3 | `ctxtf_aug` − `ctxtf_4s` | effect of 60 s context, Transformer |
| C4 | `ctxtf_aug` − `ctx_cnn` | effect of the Transformer at 60 s |
| C5 | `ctxtf_4s` − `ctx_cnn_4s` | effect of the Transformer at 4 s |
| C6 | `ctxtf_causal` − `ctxtf_4s` | effect of past-only context |
| C7 | `cnn1d_aug` − `cnn1d` | effect of augmentation |

**Family F2 — secondary, CHB-MIT CV.** C1–C7 × {sensitivity, FP/h, sensitivity at 0.25 FP/h,
AUPRC}, with Holm over 28. All results are labelled secondary.

**Family F3 — external validation (Siena, prospective).** C1, C3 and C6 on event F1, Holm over 3.
- **"Replicates"** = same sign as on CHB-MIT and Holm p < 0.05.
- **"Directionally consistent"** = same sign, not significant.

**Family F4 — robustness (Phase 5.1).**
- Per model: the 8 out-of-distribution conditions (shuffle; band_stop δ/θ/α/β/γ; gaussian 10 dB
  and 0 dB) × {ΔAUROC, Δevent sensitivity} vs 0, with Holm over 16 within each model.
- In-distribution conditions (EMG-like, channel and chain dropout) are reported for the augmented
  models, marked as in-distribution.
- Between models: `ctxtf_aug` vs `cnn1d_aug` per-subject ΔAUROC on the 8 OOD conditions, with Holm
  over 8.

**Family F5 — hard subjects (Phase 5.4).** One test: per seizure, compute the change in log
0.5–8 Hz power from the pre-ictal period (60 s ending 10 s before onset) to the ictal period (first
min(30 s, duration)). Compare seizures missed by all Phase 2 models (seed-averaged detection = 0)
with all other seizures, using the difference in means and a subject-cluster bootstrap 95 % CI
(10,000 resamples). The claim requires the CI to exclude 0.

**Claim rule (Phase 6.3).** A result enters the paper's claims only if:
- it is Holm-significant in its family;
- it holds across seeds; and
- for C1, C3 and C6, it is at least directionally consistent on Siena.

Everything else is labelled exploratory.

## 8. External validation (Phase 4)

- **Dataset:** Siena Scalp EEG Database (PhysioNet). Version, subject count, seizure count,
  sampling rate and channel list will be recorded from the source at download; they are not
  assumed here.
- **Preprocessing:**
  1. Map to the same 18 bipolar pairs. Old 10-20 names are allowed as aliases: T3→T7, T4→T8,
     T5→P7, T6→P8.
  2. Resample to 256 Hz with polyphase resampling, **before** filtering.
  3. Apply the identical filter and per-recording normalisation.
- **Exclusions:** a recording missing more than 2 of the 18 pairs is excluded and reported. A
  missing single pair is set to 0 (the channel median) and flagged. Unmappable channels are
  documented.
- **Models:** Phase 2–3 models are used without any retraining or re-tuning.
- **Prediction rule (fixed):** for each model and seed, average the probabilities of its 5 fold
  models. The threshold is the median of the same 5 folds' validation thresholds after Phase 1
  re-thresholding. Results are reported per seed and as the seed mean.
- **Metrics:** the same event and window metrics, per subject and pooled. Stress tests (all 20
  conditions) are run for `cnn1d`, `cnn1d_aug` and `ctxtf_aug` at minimum.
- **Discussion:** the paediatric → adult shift (CHB-MIT → Siena) is analysed as domain shift; no
  adaptation is attempted.

## 9. Explanations (Phase 5.3)

- **IG steps:** 32 → 64 → 128 → 256, until the 95th percentile of
  |Σ IG − (F(x) − F(baseline))| / |F(x) − F(baseline)| is < 5 % (windows with
  |F(x) − F(baseline)| < 0.1 logit are excluded from the ratio and counted). The final number of
  steps and the achieved percentile are reported.
- **Context models:** attribution shares are reported over the central 4 s target **and** over
  the full input.
- **Second baseline (sanity check of band shares):** the input low-pass filtered at 4 Hz
  (Butterworth, order 4, zero-phase), in addition to the zero baseline.
- **Coverage:** all Phase 2 models (seed 42) plus `aug_w8` (legacy) and the Phase 3 models. Any
  omission is stated with its reason.
- **Rule for claims:** band-level claims rest on ablation (band_stop). IG band shares are reported
  as descriptive only.

## 10. Real muscle artefacts (optional, Phase 5.5)

If the TUH EEG Artifact Corpus is obtained: false-positive window rate on muscle-labelled
segments vs clean background, per model. If it is not done, every EMG claim is restricted to
"simulated additive 20–45 Hz noise on six fronto-temporal channels".

## 11. Reporting commitments

- **Every** pre-declared comparison is reported, including null and negative results.
- Raw numbers are reported without rounding beyond 3 decimals for metrics and 4 significant
  digits for p.
- Source tags are used as in the audit.
- Results package:
  - main table (pooled and subject-mean);
  - matched-FP table;
  - seed table;
  - 2 × 2 ablation;
  - external validation;
  - stress table with significance;
  - IG with completeness statistics.

## 12. Amendment log

| Date | Commit | Section | Change | Reason |
|---|---|---|---|---|
| — | — | — | (none yet) | — |
