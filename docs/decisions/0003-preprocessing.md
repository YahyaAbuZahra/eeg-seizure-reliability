# ADR 0003 — Signal preprocessing

- **Date:** 2026-10-19
- **Status:** accepted (main variant); broad-band variant planned for artifact experiments

## Decision
| Step | Choice | Why |
|---|---|---|
| Units | µV | physiological scale (10–100 µV) |
| Band-pass | Butterworth order 4, **0.5–45 Hz**, zero-phase (`sosfiltfilt`) | removes drift (< 0.5 Hz) and most mains / high-frequency EMG; keeps delta…low-gamma; zero phase keeps seizure onset timing intact |
| Notch | 60 Hz, only if below the low-pass | US mains (Boston); unnecessary at 45 Hz low-pass, needed for the broad-band variant |
| Resampling | none (256 Hz kept) | Nyquist 128 Hz is sufficient; avoids an extra processing step |
| Normalisation | **not here** — robust per-recording statistics (median, IQR, std) are stored, normalisation applied at dataset time | lets experiments compare normalisation schemes without reprocessing |
| Windowing / balancing | **not here** | modelling choices; continuous recordings are needed for clinical evaluation |
| Storage | float32 `[18, n_samples]` per recording + JSON sidecar | ≈ 16 GB for the full dataset; fits in RAM on g07 |

## Known limitation
A 45 Hz low-pass does **not** remove muscle activity entirely: EMG spans
≈ 20–300 Hz (Muthukumaraswamy 2013). This is intentional for the main model
(standard practice) and is precisely what the robustness experiments probe.
A second variant `bp0.5-100` (notch at 60 Hz) will be produced to test whether
access to higher frequencies changes what the model relies on.

## Verification (tests/test_preprocess.py)
- 3 Hz and 10 Hz pass with < 5 % amplitude change; 0.05 Hz and 80 Hz are attenuated.
- Broad-band variant: 60 Hz removed (< 5 %), 40 Hz preserved (> 90 %).
- Re-referenced channels match the filtered electrode difference (r > 0.999).
