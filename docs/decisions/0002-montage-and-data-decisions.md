# ADR 0002 — Montage, channel and annotation decisions

- **Date:** 2026-10-19
- **Status:** accepted
- **Evidence:** `data/interim/audit/` (audit run 2026-10-19 on the full dataset)

## Audit facts (measured, not assumed)

| Fact | Value |
|---|---|
| Cases / distinct subjects | 24 / 23 (chb21 = chb01) |
| EDF files / hours | 686 / 982.9 h |
| Seizures | 198 (193.5 min = 0.328 % of recording time) |
| Sampling rate | 256 Hz in every file |
| Seizure duration | min 6 s · median 46 s · max 752 s (chb11); 10 seizures < 10 s |
| Seizures per subject | from 3 (several) to 40 (chb12 = 20 % of all seizures) |
| Files with all 22 "full" bipolar pairs | 655 / 686 |
| Files missing only the transverse chain (P7-T7, T7-FT9, FT9-FT10, FT10-T8) | 28 (mostly chb13) |
| Files in a referential montage | 3 (chb12_27 `X-CS2`; chb12_28/29 plain electrode labels) — contain 13 seizures |
| `P7-T7 == −T7-P7` exactly (|r| ≥ 0.99) | 630 / 655 files; exceptions all in chb15 (r −0.70 … −0.99) |
| Two `T8-P8` entries identical | 627 / 655 files; exceptions in chb15 and chb12_32…42 (r 0.79 … 0.99) |
| Header typo | `01` instead of `O1` in chb12_28/29 |
| chb24 files absent from summary | 10; none has a `.seizures` file |

Interpretation of the correlation exceptions: in most files the duplicated
channels are digital copies (r = ±1.000). In chb15 and late chb12 files they
were acquired on separate amplifier inputs — same underlying signal, independent
noise — hence r between 0.79 and 0.99.

## Decisions

1. **Montage: 18-channel longitudinal bipolar "double banana"**
   (FP1-F7 … P8-O2, FZ-CZ, CZ-PZ).
   - Covers 683/686 files directly and all 686 with re-referencing.
   - It is the standard clinical montage, which the clinical collaborator reads daily.
   - Removes the ambiguous `P7-T7` and second `T8-P8`.
   - Cost: loss of FT9/FT10 (inferior temporal) information.
2. **Duplicated `T8-P8`:** use the first occurrence in the header (its position in the chain).
3. **Referential files (chb12_27/28/29):** derive each pair as
   `V(anode) − V(cathode)`; the common reference cancels. Alias `01 → O1`.
4. **chb24 unlisted files:** treated as seizure-free, because (a) every one of the
   12 listed chb24 files with seizures has a `.seizures` file, (b) the audit found
   no disagreement between summaries and `.seizures` files anywhere in the
   dataset, and (c) none of the 10 unlisted files has one.
   Any future unlisted file **with** a `.seizures` file is excluded automatically.
5. **Subject identity:** `chb21` is mapped to subject `chb01` everywhere.

## Consequences
- Every recording and every seizure is usable (686 files, 198 seizures).
- Short seizures (chb16) constrain post-processing: smoothing must not exceed a few seconds.
- Strong seizure imbalance across subjects must be handled in splitting and in
  reporting (per-subject metrics, not only pooled ones).
