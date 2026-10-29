# Phase 0 report — freeze and version

Date: 2026-10-29. Status: **complete except the final server equality check on v17** (one command,
see the end). Source tags as in the audit.

## Summary per item

| Item | Status | Evidence |
|---|---|---|
| 0.1 git; v15 committed as `audit-baseline` | done | commit `91a234e`, tag `audit-baseline` [VERIFIED-CODE] |
| 0.1 server patches replaced by committed code; server == commit | done at `a4494be`; recheck on v17 pending | see "Server equality" [VERIFIED-LOG/OUTPUT] |
| 0.2 splits copied, committed, SHA-256 in README | done | `configs/splits/subject_k5_seed42.json`, SHA-256 `9210724fe059d10c2f4435d3b1ed56cdbfdbad178dd612899f604d970d8c976e`, identical on server and in commit [VERIFIED-LOG/OUTPUT + local `sha256sum`] |
| 0.3 manifest records commit; training refuses a dirty tree | done | `src/eegrel/provenance.py`, `scripts/07_train.py` [VERIFIED-CODE] |
| 0.4 results snapshot committed; [UNKNOWN]s resolved | done | `audit/snapshots/snapshot_20261029T055342Z.{json,md}`; `docs/revision/phase0_resolved_unknowns.md` |
| 0.5 preregistration committed before Phases 2–4 | done (v1.0, awaiting confirmation) | `docs/preregistration.md`, commit `a4494be`, tag `prereg-v1.0` |

## Commits [VERIFIED-CODE]
```
<this commit> phase0: splits + results snapshot committed, unknowns resolved, env info without CUDA init
a4494be preregistration v1.0 for the audit revision (Phases 1-5)
392337e phase0: git provenance, clean-tree rule for training, results snapshot (step 16)
91a234e audit-baseline: code state of package v15 as audited (technical-audit-report.md)
```

## Server equality (0.1) [VERIFIED-LOG/OUTPUT]

v16 was unpacked over `~/eeg-reliability` on g07, together with its `.git` directory, and
`git config core.fileMode false` was set. Then:
```
$ git log --oneline | head -3
a4494be preregistration v1.0 for the audit revision (Phases 1-5)
392337e phase0: git provenance, clean-tree rule for training, results snapshot (step 16)
91a234e audit-baseline: code state of package v15 as audited (technical-audit-report.md)
$ git status --short
?? configs/splits/
?? environment.yml
$ CUDA_VISIBLE_DEVICES="" python -m pytest -q
110 passed, 7 warnings in 50.51s
```

- **No tracked file differs from `a4494be`.** The two in-place patches (false-alarm dtype fix and
  timeline UI) are therefore gone and replaced by the committed code.
- **Untracked items:**
  - `configs/splits/`: now committed (0.2).
  - `environment.yml`: an obsolete conda specification from the project start (Python 3.11, conda,
    `pip -e .[dev]`), not used by the venv on the server. It was moved out of the repository to
    `~/old_files/` and added to `.gitignore`. After the move, `git status --short` showed only
    `?? configs/splits/`.
- The 110 server tests include the torch-dependent ones: model shapes, end-to-end training, IG,
  and the long-context prediction alignment.

**Consequence.** The ctxtf_aug false-alarm analysis (step 11) was produced by the server's inline
patch, not by committed code. It is re-run from the committed code in Phase 1, together with all
re-scoring.

## Code changes [VERIFIED-CODE]

**`src/eegrel/provenance.py`:**
- `DirtyTreeError`.
- `git_state()`: full SHA; the dirty flag counts modified, staged and untracked (non-ignored) files.
- `require_clean_tree()`.
- `environment_info()`.
- `write_manifest` stores `git` and `environment`.

**`environment_info()` was revised in this commit.**
- **Why:** the snapshot run showed that querying cuDNN or devices through torch initialised CUDA on
  all six GPUs. On the shared server this risks the context-OOM failure seen on 2026-10-20.
- **Now:** it reads cuDNN and visible devices only if the process has already initialised CUDA
  (as at the end of training on a pinned GPU). GPU models and the driver come from `nvidia-smi`.

**`scripts/07_train.py`:**
- `require_clean_tree()` is called before anything else; the script exits with "REFUSING TO TRAIN"
  if the tree is dirty.
- The manifest stores `trained_from_commit`.

**`src/eegrel/snapshot.py`, `scripts/16_snapshot.py`, `make snapshot`:** described in
`phase0_resolved_unknowns.md`.

**Tests:** `tests/test_provenance.py` (5) and `tests/test_snapshot.py` (1).
- Local, no torch: 97 passed, 1 skipped.
- Server, v16: 110 passed.

## Resolved audit unknowns (0.4)
See `docs/revision/phase0_resolved_unknowns.md`:
- fold compositions with seizures and hours per part;
- window counts per class for validation and test, per fold and run;
- best epochs and epochs run;
- thresholds and grid-edge flags;
- pooled validation metrics;
- test window sensitivity and specificity;
- library versions at training time (torch 2.14.1, Python 3.13.13, numpy 2.5.4, scipy 1.18.1,
  pandas 3.0.6, mne 1.13.2);
- the current CUDA/cuDNN/driver build.

**New findings from these files:**
1. Test folds hold 1–6 subjects and 23.7–343.9 h; fold 0 is chb12 alone.
2. Validation subjects recur across folds (chb02 in three folds).
3. ctxtf best epochs: 2, 5, **1**, 5, 6.
4. Baseline and EEGNet thresholds sat at the old 0.95 grid top in 9/10 folds.
5. Validation event-F1 is higher than test event-F1 in 24/25 run-folds.

## Deviations
1. **`environment.yml` handling.** It was moved out of the repository rather than committed,
   because it misdescribes the actual environment (conda, Python 3.11).
2. **Commit direction.** Commits are made locally and the server only receives them (one-way flow).
   Data-derived files (split file, snapshot) are returned as files and committed locally. Their
   SHA-256 values were checked on both sides.
3. **Snapshot taken from a dirty tree.** The snapshot was produced while `configs/splits/` was
   untracked (`dirty=True` in the snapshot). It reads results only and does not depend on the
   untracked file except for hashing it, so this is harmless. The rule "no results from a dirty
   tree" applies to training and is enforced there.
4. **Preregistration addition.** `ctx_cnn_4s` was added to the 2 × 2 (preregistration §4).

## Remaining check (to close 0.1 on the final Phase 0 commit)
After unpacking v17 on the server:
```bash
cd ~/eeg-reliability && git log --oneline | head -1 && git status --short && echo "== end of status"
```
Expected: the new commit at the top, and **nothing** between the log line and `== end of status`.

## Appendix A — audit [UNKNOWN]s resolved by the snapshot (0.4)

Source for every number below: `audit/snapshots/snapshot_20261029T055342Z.json` (SHA-256
`ae5d4d88a8da50fb3324ceee98e30a74d75f38d516ab5cde0692ab04a57eb458`). It was produced on g07 by
`scripts/16_snapshot.py` at commit `a4494be`, from the five legacy seed-42 runs' `metrics.json`,
`config.json`, `history.csv` and `run_manifest.json` [VERIFIED-LOG/OUTPUT]. The split file is
`configs/splits/subject_k5_seed42.json` (SHA-256 `9210724f…976e`; identical bytes on the server and
in the commit).

### Audit §2 — data and splits

**Fold compositions and totals** (derived from the split file's own subject table):

| fold | test subjects | validation subjects | seizures train / val / test | hours train / val / test |
|---|---|---|---|---|
| 0 | chb12 | chb02, chb06, chb08, chb14, chb24 | 116 / 42 / 40 | 789.9 / 169.3 / 23.7 |
| 1 | chb11, chb14, chb15, chb18, chb22 | chb01, chb02, chb05, chb20, chb23 | 124 / 34 / 40 | 613.7 / 201.8 / 167.4 |
| 2 | chb03, chb09, chb17, chb20, chb24 | chb02, chb05, chb06, chb07, chb10, chb11, chb19 | 126 / 34 / 38 | 484.4 / 322.8 / 175.8 |
| 3 | chb02, chb06, chb07, chb08, chb10, chb13 | chb01, chb03, chb05, chb19, chb23 | 125 / 33 / 40 | 504.0 / 206.9 / 272.1 |
| 4 | chb01, chb04, chb05, chb16, chb19, chb23 | chb03, chb07, chb08, chb15, chb20 | 115 / 43 / 40 | 446.3 / 192.7 / 343.9 |

Training subjects per fold: 17, 13, 11, 12 and 12 (from the split file).

Observations:
- The test folds are seizure-balanced (38–40) but very unbalanced in **subjects (1–6) and hours
  (23.7–343.9 h)**. Fold 0 is chb12 alone.
- Validation sets are drawn independently per fold, so the same subjects recur: for example,
  chb02 is a validation subject in folds 0, 1 and 2, and chb05 in folds 1, 2 and 3.

**Window counts per class.** These are 4 s windows at a 1 s step, with "ictal" meaning ≥ 50 %
overlap. They are identical for all 4 s models. aug_w8 (8 s windows) differs by a few windows.
- **Pooled test (all folds):** 3,536,509 windows, of which 11,809 ictal (0.334 %).
- **Pooled validation:** 3,933,928 windows, of which 13,089 ictal. Validation subjects recur
  across folds, so this is not a count of distinct windows.
- **aug_w8:** test 3,533,765 / 11,808; validation 3,930,532 / 13,088.
- **Training:** windows are re-sampled each epoch. Per epoch the CNN set draws 24,000 windows
  (4,000 ictal) and the TF set 18,000 (3,000 ictal), drawn from the training subjects (hours and
  seizures as in the table above).

**Was the test set used for selection?** Unchanged from the audit. Per fold, no: the saved
thresholds and best epochs come from the validation sets listed above. Across the project, yes,
indirectly (see the preregistration, §1).

### Audit §4 — training setup

**Library versions at training time** [VERIFIED-LOG/OUTPUT, `run_manifest.json` of all 25 folds]:
- Python 3.13.13 on host g07 (Linux 7.0.2-1-default, glibc 2.43);
- numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, mne 1.13.2, torch 2.14.1.

**CUDA and cuDNN at training time** were not recorded by the legacy manifests. The installed build
at snapshot time is torch 2.14.1+cu130, CUDA runtime 13.0, cuDNN 92400, NVIDIA driver 595.71.05,
on 6 × RTX A6000. Since the torch version string is identical, the same CUDA build is likely, but
**not proven**. New manifests record all of these from Phase 0.3 on.

**Parameter counts** [VERIFIED-LOG/OUTPUT]:
- CNN1D: 244,449 (all three CNN1D runs). This matches the recomputation in the audit.
- EEGNet: 2,417.
- CtxTransformer: 4,246,273.

**Training dates (UTC):**
- baseline: 2026-10-19 12:32–12:37
- EEGNet: 2026-10-19 17:44–17:47
- aug: 2026-10-19 18:21–18:24
- aug_w8: 2026-10-19 18:47–19:02
- ctxtf: 2026-10-20 17:11–17:36

**Best epochs** (from `metrics.json`; the number of epochs run is from `history.csv`):

| run | best epoch per fold (0–4) | epochs run |
|---|---|---|
| cnn1d (baseline) | 8, 13, 12, 7, 2 | 16, 21, 20, 15, 10 |
| eegnet | 15, 5, 7, 4, 9 | 23, 13, 15, 12, 17 |
| cnn1d_aug | 6, 13, 3, 3, 8 | 14, 21, 11, 11, 16 |
| cnn1d_aug_w8 | 10, 8, 7, 3, 26 | 18, 16, 15, 11, 34 |
| ctxtf_aug | **2, 5, 1, 5, 6** | 8, 11, 7, 11, 12 |

**Phase 2.3 flag (legacy run):** 2 of the 5 `ctxtf_aug` folds have their best epoch ≤ 3 (fold 2
selected epoch 1). This is not "most", but model selection for this model happens very early,
consistent with the overfitting noted in the audit.

**Thresholds at the grid edge.**
- Legacy grid ≤ 0.99: cnn1d_aug folds 1 and 4, aug_w8 folds 2 and 4, ctxtf folds 1 and 2.
- The baseline and EEGNet were run with code that did not record the flag, and their grid ended at
  0.95. **9 of their 10 fold thresholds are 0.95, i.e. at that grid's top.**

### Audit §5 — evaluation

Validation metrics are reported here for the first time.

| run | fold | threshold | at grid edge | best epoch / epochs run | device | train windows/epoch | val windows (ictal) | test windows (ictal) |
|---|---|---|---|---|---|---|---|---|
| cnn1d_bp0.5-45 | 0 | 0.95 | None | 8 / 16 | cuda:0 | 24000 (4000 ictal) | 609129 (1966) | 85228 (1515) |
| cnn1d_bp0.5-45 | 1 | 0.95 | None | 13 / 21 | cuda:1 | 24000 (4000 ictal) | 725958 (2123) | 602285 (3528) |
| cnn1d_bp0.5-45 | 2 | 0.95 | None | 12 / 20 | cuda:2 | 24000 (4000 ictal) | 1161484 (2731) | 632414 (1814) |
| cnn1d_bp0.5-45 | 3 | 0.95 | None | 7 / 15 | cuda:3 | 24000 (4000 ictal) | 744176 (2294) | 979047 (2591) |
| cnn1d_bp0.5-45 | 4 | 0.9 | None | 2 / 10 | cuda:4 | 24000 (4000 ictal) | 693181 (3975) | 1237535 (2361) |
| eegnet_bp0.5-45 | 0 | 0.9 | None | 15 / 23 | cuda:0 | 24000 (4000 ictal) | 609129 (1966) | 85228 (1515) |
| eegnet_bp0.5-45 | 1 | 0.95 | None | 5 / 13 | cuda:1 | 24000 (4000 ictal) | 725958 (2123) | 602285 (3528) |
| eegnet_bp0.5-45 | 2 | 0.95 | None | 7 / 15 | cuda:2 | 24000 (4000 ictal) | 1161484 (2731) | 632414 (1814) |
| eegnet_bp0.5-45 | 3 | 0.95 | None | 4 / 12 | cuda:3 | 24000 (4000 ictal) | 744176 (2294) | 979047 (2591) |
| eegnet_bp0.5-45 | 4 | 0.95 | None | 9 / 17 | cuda:4 | 24000 (4000 ictal) | 693181 (3975) | 1237535 (2361) |
| cnn1d_aug_bp0.5-45 | 0 | 0.9 | False | 6 / 14 | cuda:4 | 24000 (4000 ictal) | 609129 (1966) | 85228 (1515) |
| cnn1d_aug_bp0.5-45 | 1 | 0.99 | True | 13 / 21 | cuda:5 | 24000 (4000 ictal) | 725958 (2123) | 602285 (3528) |
| cnn1d_aug_bp0.5-45 | 2 | 0.97 | False | 3 / 11 | cuda:4 | 24000 (4000 ictal) | 1161484 (2731) | 632414 (1814) |
| cnn1d_aug_bp0.5-45 | 3 | 0.95 | False | 3 / 11 | cuda:5 | 24000 (4000 ictal) | 744176 (2294) | 979047 (2591) |
| cnn1d_aug_bp0.5-45 | 4 | 0.99 | True | 8 / 16 | cuda:4 | 24000 (4000 ictal) | 693181 (3975) | 1237535 (2361) |
| cnn1d_aug_w8_bp0.5-45 | 0 | 0.97 | False | 10 / 18 | cuda:4 | 24000 (4000 ictal) | 608641 (1965) | 85132 (1515) |
| cnn1d_aug_w8_bp0.5-45 | 1 | 0.95 | False | 8 / 16 | cuda:5 | 24000 (4000 ictal) | 725206 (2123) | 601613 (3528) |
| cnn1d_aug_w8_bp0.5-45 | 2 | 0.99 | True | 7 / 15 | cuda:4 | 24000 (4000 ictal) | 1160676 (2731) | 631898 (1813) |
| cnn1d_aug_w8_bp0.5-45 | 3 | 0.9 | False | 3 / 11 | cuda:5 | 24000 (4000 ictal) | 743412 (2294) | 978443 (2591) |
| cnn1d_aug_w8_bp0.5-45 | 4 | 0.99 | True | 26 / 34 | cuda:4 | 24000 (4000 ictal) | 692597 (3975) | 1236679 (2361) |
| ctxtf_aug_bp0.5-45 | 0 | 0.85 | False | 2 / 8 | cuda:0 | 18000 (3000 ictal) | 609129 (1966) | 85228 (1515) |
| ctxtf_aug_bp0.5-45 | 1 | 0.99 | True | 5 / 11 | cuda:0 | 18000 (3000 ictal) | 725958 (2123) | 602285 (3528) |
| ctxtf_aug_bp0.5-45 | 2 | 0.99 | True | 1 / 7 | cuda:0 | 18000 (3000 ictal) | 1161484 (2731) | 632414 (1814) |
| ctxtf_aug_bp0.5-45 | 3 | 0.98 | False | 5 / 11 | cuda:0 | 18000 (3000 ictal) | 744176 (2294) | 979047 (2591) |
| ctxtf_aug_bp0.5-45 | 4 | 0.95 | False | 6 / 12 | cuda:0 | 18000 (3000 ictal) | 693181 (3975) | 1237535 (2361) |

| run | fold | VAL AUROC | VAL AUPRC | VAL seizures det. | VAL FAs | VAL hours | VAL event F1 | VAL FP/h | TEST win sens | TEST win spec |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn1d_bp0.5-45 | 0 | 0.8730 | 0.2969 | 25/42 | 223 | 169.30 | 0.1929 | 1.3172 | 0.0106 | 0.99748 |
| cnn1d_bp0.5-45 | 1 | 0.9481 | 0.5744 | 29/34 | 23 | 201.81 | 0.6970 | 0.1140 | 0.4853 | 0.98223 |
| cnn1d_bp0.5-45 | 2 | 0.9393 | 0.4800 | 20/34 | 66 | 322.80 | 0.4019 | 0.2045 | 0.3462 | 0.99360 |
| cnn1d_bp0.5-45 | 3 | 0.9520 | 0.5594 | 26/33 | 67 | 206.87 | 0.4514 | 0.3239 | 0.2431 | 0.99662 |
| cnn1d_bp0.5-45 | 4 | 0.9019 | 0.2233 | 28/43 | 15 | 192.67 | 0.6800 | 0.0779 | 0.1521 | 0.99995 |
| eegnet_bp0.5-45 | 0 | 0.8300 | 0.3789 | 21/42 | 41 | 169.30 | 0.4370 | 0.2422 | 0.0000 | 0.99892 |
| eegnet_bp0.5-45 | 1 | 0.9542 | 0.4601 | 15/34 | 15 | 201.81 | 0.4979 | 0.0743 | 0.0686 | 0.99973 |
| eegnet_bp0.5-45 | 2 | 0.9233 | 0.4247 | 20/34 | 127 | 322.80 | 0.2571 | 0.3934 | 0.4653 | 0.99352 |
| eegnet_bp0.5-45 | 3 | 0.9790 | 0.5892 | 21/33 | 9 | 206.87 | 0.6823 | 0.0435 | 0.1405 | 0.99973 |
| eegnet_bp0.5-45 | 4 | 0.9222 | 0.2094 | 32/43 | 394 | 192.67 | 0.1833 | 2.0449 | 0.3011 | 0.99083 |
| cnn1d_aug_bp0.5-45 | 0 | 0.8493 | 0.3301 | 20/42 | 13 | 169.30 | 0.5378 | 0.0768 | 0.0053 | 0.99957 |
| cnn1d_aug_bp0.5-45 | 1 | 0.9592 | 0.6041 | 21/34 | 5 | 201.81 | 0.7114 | 0.0248 | 0.3002 | 0.99889 |
| cnn1d_aug_bp0.5-45 | 2 | 0.9540 | 0.5736 | 19/34 | 6 | 322.80 | 0.6675 | 0.0186 | 0.1770 | 0.99797 |
| cnn1d_aug_bp0.5-45 | 3 | 0.9624 | 0.5526 | 20/33 | 8 | 206.87 | 0.6704 | 0.0387 | 0.1042 | 0.99913 |
| cnn1d_aug_bp0.5-45 | 4 | 0.9278 | 0.3222 | 31/43 | 21 | 192.67 | 0.6868 | 0.1090 | 0.2253 | 0.99993 |
| cnn1d_aug_w8_bp0.5-45 | 0 | 0.9026 | 0.3779 | 21/42 | 5 | 169.30 | 0.6197 | 0.0295 | 0.0000 | 1.00000 |
| cnn1d_aug_w8_bp0.5-45 | 1 | 0.9665 | 0.6338 | 23/34 | 5 | 201.81 | 0.7468 | 0.0248 | 0.1681 | 0.99936 |
| cnn1d_aug_w8_bp0.5-45 | 2 | 0.9290 | 0.5932 | 18/34 | 17 | 322.80 | 0.5645 | 0.0527 | 0.2443 | 0.99483 |
| cnn1d_aug_w8_bp0.5-45 | 3 | 0.9676 | 0.5496 | 16/33 | 8 | 206.87 | 0.5741 | 0.0387 | 0.1274 | 0.99797 |
| cnn1d_aug_w8_bp0.5-45 | 4 | 0.9476 | 0.3942 | 34/43 | 43 | 192.67 | 0.6169 | 0.2232 | 0.3596 | 0.99875 |
| ctxtf_aug_bp0.5-45 | 0 | 0.9024 | 0.5168 | 20/42 | 9 | 169.30 | 0.5668 | 0.0532 | 0.0000 | 1.00000 |
| ctxtf_aug_bp0.5-45 | 1 | 0.9701 | 0.7676 | 24/34 | 13 | 201.81 | 0.6761 | 0.0644 | 0.6709 | 0.99833 |
| ctxtf_aug_bp0.5-45 | 2 | 0.9623 | 0.6330 | 18/34 | 13 | 322.80 | 0.5651 | 0.0403 | 0.4460 | 0.99625 |
| ctxtf_aug_bp0.5-45 | 3 | 0.9724 | 0.7583 | 23/33 | 5 | 206.87 | 0.7541 | 0.0242 | 0.3385 | 0.99942 |
| ctxtf_aug_bp0.5-45 | 4 | 0.9796 | 0.4670 | 35/43 | 15 | 192.67 | 0.7653 | 0.0779 | 0.4879 | 0.99868 |

Validation event-F1 at the selected threshold is higher than test event-F1 in **24 of 25
run-folds**; the exception is ctxtf_aug fold 1 (0.676 val vs 0.708 test). This is expected,
because the threshold is optimised on validation. For ctxtf_aug the range is 0.567–0.765 on
validation vs 0.000–0.708 on test.

**Window-level confusion counts.** The rates above (window sensitivity and specificity at the
threshold) are now known. Raw tp/fp/fn/tn counts are still not stored. They will be produced by
the Phase 1 re-scoring from `predictions_test.npz`, whose SHA-256 values are pinned in the
snapshot.

**Still [UNKNOWN] after Phase 0** (Phase 1 will produce them):
- window confusion counts;
- exact Wilcoxon p for AUPRC;
- bootstrap CIs;
- official SzCORE scores.

## Appendix B — GPU time estimate for Phases 2–3

**Basis** [VERIFIED-LOG/OUTPUT, snapshot `history.csv` and the training log]:
- The training time per fold is the sum of the `seconds` column of `history.csv`, legacy seed-42
  runs. It does not include the final 1 s-step validation and test inference.
- For ctxtf_aug, the final inference took 7–16 min per fold: the time from "early stopping" to
  "Results in" in the 2026-10-20 log.
- **All timings were measured with 5 folds running in parallel on 2 GPUs (3 + 2) that were shared
  with other users' jobs.** They are wall-clock times per fold under that load, not exclusive GPU
  time.

| run (legacy) | epochs run (folds 0–4) | training time per fold, mean (range) | per epoch |
|---|---|---|---|
| cnn1d | 16, 21, 20, 15, 10 | 4.1 min (1.9–6.9) | 12–21 s |
| eegnet | 23, 13, 15, 12, 17 | 4.8 min (3.5–6.4) | 15–25 s |
| cnn1d_aug | 14, 21, 11, 11, 16 | 5.2 min (3.8–7.2) | 20–28 s |
| cnn1d_aug_w8 | 18, 16, 15, 11, 34 | 14.3 min (8.6–23.3) | 41–59 s |
| ctxtf_aug | 8, 11, 7, 11, 12 | 40.1 min (31.1–47.9) | 229–320 s |

**Assumed time per fold-training, including final inference:**
- **4 s CNN-set models:** about 7 min.
  - The final 1 s-step inference for 4 s models is **not measured**; 2 min is assumed.
- **ctxtf_aug:** 53 min, measured as 40 min of training plus about 13 min of final inference.
- **ctx_cnn (60 s, conv only):** about 45 min.
  - The conv encoder is the larger part of the ctxtf compute. This is an estimate, not a
    measurement.
- **ctxtf_causal:** about 55 min, i.e. ctxtf plus the running normalisation.
- **4 s TF-set models** (ctxtf_4s, ctx_cnn_4s, ctxtf_4s_causal, cnn1d_aug_mo): about 8 min.
  - These have 15× shorter inputs than ctxtf. This is an estimate.

| Phase | model × seeds × folds | fold-trainings | est. time per fold | est. fold-hours |
|---|---|---|---|---|
| 2 | cnn1d, cnn1d_aug, eegnet × 3 × 5 | 45 | 7 min | 5.3 |
| 2 | ctxtf_aug × 3 × 5 | 15 | 53 min | 13.3 |
| 3.1 | ctx_cnn × 3 × 5 | 15 | 45 min | 11.3 |
| 3 | ctx_cnn_4s × 3 × 5 | 15 | 8 min | 2.0 |
| 3.2 | ctxtf_4s × 3 × 5 | 15 | 8 min | 2.0 |
| 3.3 | ctxtf_causal × 3 × 5 | 15 | 55 min | 13.8 |
| 3.3 (A1) | ctxtf_4s_causal × 3 × 5 | 15 | 8 min | 2.0 |
| 3.4 | cnn1d_aug_mo × 3 × 5 | 15 | 8 min | 2.0 |
| **Required total** | | **150** | | **≈ 52 fold-hours** |
| 3.5 (optional) | ctxtf_16s, ctxtf_30s × 3 × 5 | 30 | ≈ 20–35 min | ≈ 10–18 |

**Wall clock.** The per-fold times were measured with 5 folds sharing 2 GPUs, so 5 fold-trainings
run concurrently. ≈ 52 fold-hours therefore correspond to roughly **10–11 h of wall clock on GPUs
4 and 5**. The optional runs add about 2–4 h. This assumes GPUs 4 and 5 stay available; other
users currently occupy GPUs 0–3.

**Not included:**
- the Phase 1 re-scoring (CPU, minutes);
- the Phase 4 Siena inference;
- the Phase 5 stress tests and IG.

These are substantial for 60 s models. The ctxtf_aug stress tests (20 conditions, 2 s step) took
2 h 33 min wall per model-seed with 5 folds on 2 GPUs [VERIFIED-LOG/OUTPUT]. Stress-testing every
60 s model-seed (ctxtf_aug, ctx_cnn, ctxtf_causal × 3 seeds = 9) would add about 23 h of wall
clock. A cheaper preregistered option (e.g. seed 42 only for 60 s models in Phase 5) would need an
amendment before Phase 5.

## Closure — server equality verified on v17 [VERIFIED-LOG/OUTPUT, 2026-10-29]
```
$ git log --oneline | head -1 && git status --short && echo "== end of status"
2d7b1d9 phase0: splits + results snapshot committed, unknowns resolved, env info without CUDA init
== end of status
```
The server working tree equals commit `2d7b1d9` (tag `phase0-complete`), with no modified or untracked
files. **Phase 0 is complete.** Phase 1 does not start before supervisor confirmation of
`docs/preregistration.md`.
