# ADR 0006 — Stress-test design

- **Date:** 2026-10-19
- **Status:** accepted; conditions in `configs/stress.yaml`

## Principle
The trained model and its validation threshold are **frozen**. Only the TEST
recordings are perturbed, and every metric is compared with the clean score of
the **same subject and model** (paired Δ). A perturbation that leaves performance
unchanged tells us the model does not use that information; one that destroys it
tells us the model depends on it.

## Conditions and the question each answers
| Condition | Question |
|---|---|
| Gaussian noise, SNR 10 / 0 dB | generic robustness to sensor noise |
| EMG-like noise on 6 fronto-temporal channels, bursts 1–4 s (30 % duty), SNR 10 / 0 / −10 dB; and continuous at 0 dB | does muscle activity alone create false alarms or mask seizures? |
| Channel shuffle | does the model use WHERE activity occurs? |
| Drop 3 / 9 random channels; drop each chain (L/R temporal, L/R parasagittal, midline) | spatial redundancy; which regions matter |
| Band-stop delta / theta / alpha / beta / gamma | which frequency band carries the decision |

EMG noise is band-limited to 20–45 Hz: muscle activity spans ≈ 20–300 Hz
(Muthukumaraswamy 2013), but only the 20–45 Hz part survives the acquisition
filter used for these models (ADR 0003). Channels: FP1-F7, F7-T7, FP2-F8, F8-T8,
FP1-F3, FP2-F4 — over frontalis and temporalis muscles.

## Hypotheses fixed BEFORE running (from EDA, lab notebook 2026-10-19)
1. Subjects whose seizures change band power little (chb06, chb13, chb14, chb16) will
   have the lowest clean performance.
2. Detection in chb19 (gamma ×128 during seizures) will be unusually sensitive to
   gamma removal — consistent with reliance on muscle activity.
3. If the model relies on spatial information, channel shuffle will reduce AUROC
   substantially.

## Verification
`tests/test_perturbations.py` checks SNRs, frequency content, channel selection and
burst duty cycle. `tests/test_training.py` checks, on a synthetic 3 Hz "seizure", that
removing delta destroys detection while 20–45 Hz noise does not.
