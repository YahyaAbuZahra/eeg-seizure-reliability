# Preregistration — revision after the technical audit (Phases 1–5)

Version 1.5 · 2026-11-24 · Status: v1.0 (commit `a4494be`, tag `prereg-v1.0`) **approved by the
supervisor**; v1.1 adds amendments A1–A4 (tag `prereg-v1.1`); v1.2 adds amendments B1–B5 (tag
`prereg-v1.2`). All were committed before any Phase 1–5 code or experiment. v1.3 adds the
post-run addendum D1–D7 (§11a, tag `prereg-v1.3`), decided by the supervisor after reading the
`paper-v1` results and committed before any addendum code. v1.4 adds E1 (post hoc, §11a, tag
`prereg-v1.4`), committed before its code. v1.5 adds G1 (post-hoc Siena annotation sensitivity analysis, §11b, tag `prereg-v1.5`) and a
clarification of the word "supervisor" used in this document (§11b), committed before any G1 code. Any later change is recorded in the amendment log (§12) with its date,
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
| `ctxtf_4s_causal` | new (**A1**) | CtxTransformer; same past-only normalisation and 5-min no-score rule as `ctxtf_causal` | 4 s / 4 s | TF set | 3.3 |
| `cnn1d_aug_mo` | new | CNN1D + augmentation | 4 s / 4 s | **TF set** | 3.4 |
| `ctxtf_16s`, `ctxtf_30s` | **required (B2)** | CtxTransformer | 16 s / 30 s centred / 4 s | TF set | 3.5 |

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
- **Compute rule:** if compute forces fewer seeds for `cnn1d_aug_mo`, the minimum is 1 seed. This
  is reported, and the run is then exploratory only. Since **B2**, `ctxtf_16s` and `ctxtf_30s` are
  required with 3 seeds.
- **Legacy vs new seed 42 (A4).** The comparison between the new seed-42 runs and the legacy
  seed-42 runs is **report-only**: differences are documented, and no decision depends on them.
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
- **Matched causal control (A1).** `ctxtf_4s_causal` uses the identical past-only normalisation and
  5-min no-score rule, with a 4 s input. The two causal models therefore differ **only** in context
  length.
- **Identical evaluable time (A1).** For both causal models, every metric is computed on the same
  evaluable time. This covers validation threshold selection as well as test scoring: windows whose
  target starts in the first 5 min of a recording are removed from both models' predictions before
  thresholding and scoring. A seizure counts as excluded if its onset lies in excluded time. We
  report:
  - the number of excluded seizures and hours, per split and per subject;
  - the excluded seizures that overlap evaluable time and are therefore scored partially. These
    are listed but kept, because the event rule treats them like any other seizure.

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
- **Undefined values (A4).** Every case where a metric is undefined is handled as follows. Each
  exclusion is counted and reported per table.

  | Metric (per subject) | Rule |
  |---|---|
  | Event F1 | ≥ 1 seizure and 0 detections → **F1 = 0**. 0 seizures and 0 detections → undefined. 0 seizures with ≥ 1 detection → F1 = 0 (precision 0). In CHB-MIT every subject has ≥ 1 seizure. |
  | Event sensitivity | Undefined if the subject has 0 seizures (in the evaluated time). |
  | Event precision | Undefined if 0 detections. It is not used as an endpoint, only inside F1. |
  | FP/h | Always defined, because recorded hours > 0. |
  | Median latency | Undefined if no seizure is detected. Excluded from the latency summary; the count of such subjects is reported. |
  | Window AUROC | Undefined if the subject has no ictal or no inter-ictal windows. |
  | Window AUPRC | Undefined if the subject has no ictal windows. |
  | Sensitivity at matched FP/h | Always defined: the maximum sensitivity over thresholds with FP/h ≤ target, where a threshold above all scores gives FP/h = 0 and sensitivity = 0. |

  - **Averaging rules:**
    - Over fold models (Siena, §8) and over seeds, the mean is taken over the defined values only.
    - A subject undefined in every seed (or fold model) is undefined.
  - **Paired tests:** a subject undefined in either arm is dropped from that test, and n is
    reported with every test.
  - **Pooled metrics:** undefined only if their denominator is 0.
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
| C6 | `ctxtf_causal` − `ctxtf_4s_causal` (**A1**) | effect of past-only context, with normalisation and evaluable time held equal |
| C7 | `cnn1d_aug` − `cnn1d` | effect of augmentation |

**Family F2 — secondary, CHB-MIT CV.** C1–C7 and **S1** × {sensitivity, FP/h, sensitivity at
0.25 FP/h, AUPRC}, with **Holm over 32** (A1). All results are labelled secondary.
- **S1 = `ctxtf_causal` − `ctxtf_aug`** ("cost of causality"). It differs in **three** ways at
  once: past-only vs centred context, past-only vs whole-recording normalisation, and evaluable
  time. `ctxtf_causal` is scored on its evaluable time, `ctxtf_aug` on the full recordings, and
  the excluded time is reported.
- **S1 therefore estimates the combined price of an online-compatible design.** It cannot be
  attributed to context direction alone.

**Context-length curve (B2), descriptive, inside F2.** The 3-seed per-subject event F1,
sensitivity, FP/h and AUPRC of `ctxtf_4s`, `ctxtf_16s`, `ctxtf_30s` and `ctxtf_aug` (60 s) are
reported as a curve, with bootstrap CIs.
- **No hypothesis test is attached to the curve and no new Holm family is created.** It is
  descriptive secondary evidence. The 4 s and 60 s end points are already tested in C3.

**Family F3 — external validation (Siena, prospective).** C1, C3 and C6 on event F1, Holm over 3.
- **"Replicates"** = same sign as on CHB-MIT and Holm p < 0.05.
- **"Directionally consistent"** = same sign, not significant.

**Family F4 — robustness (Phase 5.1).** **Coverage (B1):** CHB-MIT stress tests (all 20 conditions)
for **all** Phase 2–3 models on **all 3 seeds**. Per-subject Δ values are seed-averaged before the
tests below.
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
- **Inclusion rule (A3).** A seizure is included only if its pre-ictal window
  [onset − 70 s, onset − 10 s) lies entirely within the same recording **and** overlaps no
  annotated seizure and no 60 s post-ictal period [offset, offset + 60 s) of any seizure.
- **Reporting.** The number of excluded seizures per subject is reported, and the excluded
  seizures' detection status is listed.
- **Stated limitation.** Exclusions are expected to be concentrated in subjects with clustered
  seizures (e.g. chb12) and in seizures near file starts. The analysis therefore under-represents
  exactly the dense-seizure subjects; this is stated as a limitation of F5.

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
- **Primary prediction rule (A2):**
  1. Each of the 5 fold models of a model and seed is applied **separately** to every Siena
     recording, with **its own** Phase-1 validation threshold.
  2. Per-subject metrics are computed per fold model, averaged over the 5 fold models, then
     averaged over the 3 seeds. Undefined values follow §5.
  3. F3 uses these per-subject values.
- **Secondary, descriptive only (A2):** the 5-model probability ensemble (mean probability) with the
  median of the 5 validation thresholds.
- **Why A2:** averaging probabilities compresses extreme values, which makes thresholds near 0.999
  inapplicable. The ensemble result is reported, but nothing is decided on it.
- **Metrics:** the same event and window metrics, per subject and pooled.
- **Siena stress tests (B3):** all 20 conditions, for **all** Phase 2–3 models and **all 3 seeds**,
  each fold model applied separately (as in the primary rule). The robustness conclusions remain
  based on the out-of-distribution conditions (F4).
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
- **Coverage (B1):** all Phase 2 and Phase 3 models on **all 3 seeds**, plus `aug_w8` (legacy,
  seed 42). Any omission is stated with its reason.
- **Rule for claims:** band-level claims rest on ablation (band_stop). IG band shares are reported
  as descriptive only.

## 10. Real muscle artefacts (optional, Phase 5.5)

If the TUH EEG Artifact Corpus is obtained: false-positive window rate on muscle-labelled
segments vs clean background, per model. If it is not done, every EMG claim is restricted to
"simulated additive 20–45 Hz noise on six fronto-temporal channels".
- **Trigger (B4).** The analysis runs **only** if the user sets the environment variable
  `TUAR_DIR` to a local copy of TUAR. TUAR requires registration, so it is never downloaded
  automatically. If `TUAR_DIR` is absent, the step is skipped, this is recorded, and the restricted
  EMG claim applies.

## 10a. Workflow (B5)

- **One pipeline.** Phases 1–5 and an independent verification run unattended in one pipeline
  (`scripts/run_revision.sh`), from one tagged commit (`paper-v1`). Per-phase supervisor review is
  replaced by automatic gates and one final review.
- **Automatic gates — the pipeline stops if:**
  - the tree is dirty, HEAD is not `paper-v1`, or the tests fail at start;
  - any threshold is still at a grid boundary after the extension rule (§3);
  - a loss is NaN or inf, a fold has no predictions, or a checkpoint is missing;
  - more than half of the Siena recordings are excluded by the montage rule (§8);
  - Siena signals would be loaded before all Phase 2–3 checkpoints exist;
  - free disk space is below a safe margin before large outputs are written.
- **Report-only flag (not a stop, per A4):** the new seed-42 subject-mean AUROC differs from the
  legacy seed-42 run by more than 0.10 for any model.
- **Independent verification (last step).** A separate script that does not import the project's
  metrics or statistics code recomputes, from the saved prediction files:
  - event F1, sensitivity, FP/h and window AUROC for C1 and C3, on CHB-MIT and Siena;
  - the Wilcoxon p for C1.

  Any difference > 1e-6 in window metrics, or any mismatch in event counts, is a failure.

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

## 11a. Post-run addendum D1–D7 (v1.3, 2026-11-09)

**Status and honesty.** Unlike §1–§10, this section was written **after** the `paper-v1` results
were seen (commit `fb87cba`, package SHA-256
`b165cbd7e791a7cd9161ed74127a06b36008b7482bd91ead9e2cb0c1b0403fd9`). Its purpose is to check
those results, not to add new claims. **No rule of §5–§7 changes:** the claim rule, the families
and the seed rule (sign of the median, §6) stay exactly as registered. Every check below has its
decision rule fixed here, before its code exists.

**Workflow.** The addendum runs as one unattended pipeline (`scripts/run_addendum.sh`) from tag
`paper-v1.1`. It **reads** the frozen `paper-v1` outputs and never rewrites them. Gate **h** stops
the run if any `paper-v1` output that the addendum reads differs from the returned package (small
files: byte-identical to the package member; large files: SHA-256 equal to
`artefacts_sha256.csv`). Gates a (clean tree, HEAD = `paper-v1.1`, tests), c and g apply as in
§10a. Numbers of the paper therefore come from two tags: `paper-v1` (all of §5–§12) and
`paper-v1.1` (this section only).

**D1 — claim checks inside the pipeline.** The per-seed check (§6) and the Siena direction check
(§7) are computed by the pipeline for **every** Holm-significant result of F1, F2 and F4
(within- and between-model). For F2 the Siena check uses the same metric (per-subject values per
A2). For F4 it uses the Siena stress Δ of the same condition and metric (fold models averaged,
then seeds). The resulting claim table replaces the report-time table of the `paper-v1` report.

**D2 — mean-sign table (post hoc, appendix only).** The same results with "holds across seeds"
computed from the sign of the **mean** paired difference. Labelled *post-hoc*. It changes no claim
and is shown only in an appendix.

**D3 — reproduction of the legacy predictions (gate i).** Each legacy seed-42 checkpoint (5
models × 5 folds) is evaluated by the `paper-v1.1` inference code on its fold's test recordings,
with its legacy config, the same batch size, step and bf16 setting. The probabilities are compared
window by window with the legacy `predictions_test.npz`.
- **Pass:** max |Δp| ≤ 1e-4 in every fold of every legacy run (the same file list and window
  starts are required). The code path is then declared equivalent for inference.
- **Fail:** the pipeline stops (gate i). No paper text is written until the cause is found.
- Reported per fold: windows, max |Δp|, number of windows with |Δp| > 0, window AUROC old/new.

**D4 — same-seed replicate training (descriptive).** `ctxtf_aug` seed 42 is retrained twice
more (replicates r1, r2) and `cnn1d_aug` seed 42 once (r1, control), with the unchanged training
code and config. Replicates are thresholded on the frozen `paper-v1` common grid (no extension;
a boundary hit is reported, not corrected) and scored as in §5.
- Reported: subject-mean event F1 and window AUROC of legacy, s42, r1, r2; window-level max |Δp|
  and Pearson r between s42 and each replicate.
- **Decision rule:** GPU non-determinism is accepted as a sufficient explanation of the
  legacy-vs-new `ctxtf_aug` difference (0.5266 → 0.4702 subject-mean F1) if the largest
  same-code difference among {s42, r1, r2} is at least half of it (≥ 0.0282). Otherwise the
  difference is reported as unexplained. The replicates never enter any family or claim.

**D5 — window AUPRC without near-seizure windows.** For C1 and C3 (the two AUPRC claims), every
**non-ictal** test window whose 60 s centred input span [start − 28 s, start + 32 s) overlaps an
annotated seizure is removed, for **all** compared models alike (identical window sets are
required). Ictal windows are kept. Per-subject AUPRC is seed-averaged; paired Wilcoxon, bootstrap
CI and **Holm over 2** as in §6, on CHB-MIT, plus the Siena direction (A2 averaging).
- **Rule:** a claim keeps its wording only if it stays Holm-significant here, with the same sign.
  Otherwise it is rewritten as "explained by windows next to seizures" and moved to exploratory.
- Descriptive only: the same with a 120 s margin.
- The independent verification (§10a) recomputes the D5 per-subject AUPRC for C1 and C3 on
  CHB-MIT; any difference > 1e-6 is a failure.

**D6 — F5 without chb12 (sensitivity).** The F5 test (§7) is repeated without chb12, with the
same cluster bootstrap. A leave-one-subject-out range of the difference is reported.
- **Rule:** if the CI without chb12 includes 0, claim 6 is restricted to "driven largely by
  chb12".

**D7 — training curves (descriptive).** Per run and fold: best epoch, epochs run, validation
AUPRC per epoch (`history.csv`). Per model: the share of folds with best epoch ≤ 3. Reported as a
limitation; no correction (§4).

**E1 — replicate agreement (post hoc, descriptive; supervisor review of `paper-v1.1`,
2026-11-24).** Added after the D4 results were seen, so it is labelled *post hoc* everywhere and
supports no claim. For every pair of same-model, same-seed runs (`ctxtf_aug`: legacy, s42, r1, r2
→ 6 pairs; `cnn1d_aug`: legacy, s42, r1 → 3 pairs, the deterministic reference), on the CHB-MIT
test seizures and windows:
- (a) **Seizure agreement:** each run's set of detected seizures at its own threshold on the common
  grid (`per_seizure_test.csv`). Reported: Jaccard |A∩B| / |A∪B|, and the numbers detected by
  both, by A only and by B only (of 198).
- (b) **Window agreement where it matters:** Spearman ρ over the ictal windows plus the non-ictal
  windows that fall in the top 1 % of non-ictal scores of either run (union). Also reported: ρ on
  ictal windows only, and Pearson r over all windows (as in D4) for reference. The window sets must
  be identical between the two runs.
It runs from tag `paper-v1.2`, reads the frozen `paper-v1` and `paper-v1.1` outputs (gate h is
extended to the `paper-v1.1` package, SHA-256 `332035223ea6e6f9…`), and writes
`results/revision/addendum/e1/`.

## 11b. Clarification and Siena annotation sensitivity analysis (v1.5, 2026-11-24)

**Clarification of "supervisor".** Throughout this document, "the supervisor" denotes the reviewer
of the study design, the amendments and the post-run checks. That reviewer was an AI assistant
(Claude, Anthropic) used in a review session separate from the implementation; there was no human
supervisor. Every decision recorded here, including every "approved by the supervisor", was taken
by the author. The earlier text is left unchanged, because this document is never edited silently.

**Finding that motivates G1 (seen after the results).** The Siena database lists 47 seizures; the
loader kept 40 (`data/processed/siena_bp0.5-45/annotation_problems.csv`, `paper-v1` package). The
seven losses are text errors in the source annotation files, not judgements:

| Subject | Seizure | Source text | Loader result |
|---|---|---|---|
| PN01 | 1, 2 | file-level "Registration start time: 19.00.44" written before the seizure blocks; file named `PN01.edf` | both "missing times" |
| PN06 | 1, 2, 4 | file names written `PNO6-1.edf`, `PNO6-2.edf`, `PNO6-4.edf` (letter O) | "not found — seizure not used" |
| PN10 | 7 | "Registration start time:1 6.49.25" (stray space) | read as 01.06.49; onset beyond the recording |
| PN12 | 2 | no registration line; same file as seizure 1 (`PN12-1.2.edf`, start 15.51.31) | "missing times" |

As a consequence PN01 entered every Siena analysis with no seizure.

**G1 — Siena with corrected annotations (post hoc, sensitivity analysis).** Decided by the author
on 2026-11-24, after the results were seen; it changes no preregistered result.
- **Primary stays as run.** The preregistered Siena results (F3, the Siena columns of the main
  table, the claim-rule Siena checks) remain those of `paper-v1` with 40 seizures.
- **Corrections** are listed one by one in `configs/siena_annotation_corrections.csv` (subject,
  file, seizure number, onset and offset in seconds from the file start, the source text, the
  reason). Onsets and offsets are computed as in the loader: clock time minus the registration
  start of the file, modulo 24 h. The corrected table must hold 47 seizures with no duplicates.
- **What is recomputed**, from the saved Siena predictions (no retraining, no new inference): the
  A2 per-fold-model rescoring for all 12 models × 3 seeds; F3 (C1, C3, C6, event F1, Holm over 3,
  same verdict rule); the Siena main table; the Siena per-subject window AUPRC comparison for C1
  and C3 (the claim-rule direction check). Siena stress tests and D5 on Siena are not recomputed;
  this is stated.
- **Reporting.** Both versions are reported side by side, labelled "as preregistered (40
  seizures)" and "corrected annotations (47 seizures, post hoc)". G1 can support no new claim; a
  claim whose Siena direction reverses under G1 is reported with that caveat.
- **Unchanged:** the annotation choices the loader already made for seizures it did read (PN10
  seizure 2: first of two end times; PN10 seizure 3: clinical onset; PN00 seizure 3: offset clipped
  to the recording end).

It runs from tag `paper-v1.3`, verifies the frozen `paper-v1` outputs (gate h), and writes
`results/revision/siena_g1/`.

## 12. Amendment log

| Date | Commit | Section | Change | Reason |
|---|---|---|---|---|
| 2026-10-29 | `prereg-v1.0` (`a4494be`) | all | v1.0 approved by the supervisor, including `ctx_cnn_4s`, the primary endpoint and the families | — |
| 2026-10-29 | `prereg-v1.1` | §4, §7 (C6, F2) | **A1:** added `ctxtf_4s_causal` (3 seeds, TF set; same past-only normalisation and 5-min rule). C6 redefined as `ctxtf_causal` − `ctxtf_4s_causal`. Both are scored on identical evaluable time (including validation thresholding); excluded seizures and hours are reported. New S1 = `ctxtf_causal` − `ctxtf_aug` in F2, which grows from 28 to 32 tests. F1 stays at 7 and F3 at 3. | Supervisor: the v1.0 C6 confounded context with normalisation and evaluable time. |
| 2026-10-29 | `prereg-v1.1` | §8 | **A2:** primary Siena rule = each fold model with its own validation threshold; per-subject metrics averaged over fold models, then seeds. The probability ensemble with the median threshold becomes secondary and descriptive. | Supervisor: probability averaging compresses extremes and conflicts with thresholds near 0.999. |
| 2026-10-29 | `prereg-v1.1` | §7 (F5) | **A3:** pre-ictal inclusion rule (window inside the recording; no overlap with any seizure or 60 s post-ictal period); excluded seizures reported per subject; limitation stated. | Supervisor: contaminated or truncated pre-ictal baselines. |
| 2026-10-29 | `prereg-v1.1` | §5, §4 | **A4:** event F1 = 0 for ≥ 1 seizure and 0 detections; undefined-case rules for every metric and for averaging and paired tests; the new-vs-legacy seed-42 comparison is report-only. | Supervisor: definitions. |
| 2026-10-29 | `prereg-v1.2` | §9, §7 (F4) | **B1:** stress tests (20 conditions) and IG on **all 3 seeds** of **all** Phase 2–3 models. | Supervisor: strongest defensible version; ≈ 23 h extra wall clock accepted. |
| 2026-10-29 | `prereg-v1.2` | §4, §7 | **B2:** `ctxtf_16s` and `ctxtf_30s` required (3 seeds, TF set); context-length curve (4/16/30/60 s) reported in F2 as descriptive secondary, with no new Holm family. | Supervisor. |
| 2026-10-29 | `prereg-v1.2` | §8 | **B3:** Siena stress tests for all Phase 2–3 models, all 3 seeds. | Supervisor. |
| 2026-10-29 | `prereg-v1.2` | §10 | **B4:** TUAR analysis only if `TUAR_DIR` is provided; never downloaded automatically; otherwise skipped, with the restricted EMG claim. | TUAR requires registration. |
| 2026-10-29 | `prereg-v1.2` | §10a | **B5:** unattended single pipeline with automatic gates, a report-only seed-42 flag, and an independent verification step; per-phase review replaced by one final review. | Supervisor: change of plan. |
| 2026-11-09 | `prereg-v1.3` | §11a (new) | **D1–D7:** post-run addendum: claim checks in the pipeline; post-hoc mean-sign appendix; legacy-prediction reproduction (gate i); same-seed replicates; AUPRC without near-seizure windows; F5 without chb12; training curves. No rule of §5–§7 changed. | Supervisor review of the `paper-v1` results (2026-11-09). |
| 2026-11-24 | `prereg-v1.4` | §11a | **E1 (post hoc):** replicate agreement for same-seed runs (seizure Jaccard; Spearman over ictal + top-1 % non-ictal windows). Descriptive, no claim. | Supervisor review of the `paper-v1.1` results (2026-11-24). |
| 2026-11-24 | `prereg-v1.5` | §11b (new) | Clarification: "supervisor" in this document denotes an AI assistant used in a separate review session; all decisions were the author's. **G1 (post hoc):** Siena sensitivity analysis with 7 corrected annotations (47 seizures), rescoring only; preregistered Siena results stay primary. | Seven Siena seizures lost to text errors in the source annotation files (found 2026-11-24). |
