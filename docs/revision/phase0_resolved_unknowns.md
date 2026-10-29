# Phase 0.4 — audit [UNKNOWN]s resolved from the server snapshot

Source for every number below: `audit/snapshots/snapshot_20261029T055342Z.json` (SHA-256
`ae5d4d88a8da50fb3324ceee98e30a74d75f38d516ab5cde0692ab04a57eb458`). It was produced on g07 by
`scripts/16_snapshot.py` at commit `a4494be`, from the five legacy seed-42 runs' `metrics.json`,
`config.json`, `history.csv` and `run_manifest.json` [VERIFIED-LOG/OUTPUT]. The split file is
`configs/splits/subject_k5_seed42.json` (SHA-256 `9210724f…976e`; identical bytes on the server and
in the commit).

## Audit §2 — data and splits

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

## Audit §4 — training setup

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

## Audit §5 — evaluation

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
