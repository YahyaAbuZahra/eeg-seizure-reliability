"""Preprocessing: filters behave as designed; derived channels are exact; end-to-end run."""

import logging

import numpy as np
import pytest

from eegrel.config import load_config
from eegrel.data.preprocess import apply_filters, design_filters, run_preprocessing

SF = 256.0
PP = load_config("configs/preprocess.yaml")
DS = load_config()


def _amplitude_after_filter(freq: float, fcfg: dict) -> float:
    t = np.arange(int(60 * SF)) / SF
    x = np.sin(2 * np.pi * freq * t)[None, :]
    y = apply_filters(x, design_filters(SF, fcfg))
    mid = y[0, int(10 * SF):int(50 * SF)]          # ignore edges
    return float(np.sqrt(2) * mid.std())


@pytest.mark.parametrize("freq,lo,hi", [(10, 0.95, 1.05), (3, 0.95, 1.05), (0.05, 0, 0.05), (80, 0, 0.01)])
def test_bandpass_keeps_brain_band_and_removes_rest(freq, lo, hi):
    assert lo <= _amplitude_after_filter(freq, PP["filter"]) <= hi


def test_notch_removes_mains_in_broadband_variant():
    broad = {**PP["filter"], "lowpass_hz": 100.0}
    assert _amplitude_after_filter(60, broad) < 0.05
    assert _amplitude_after_filter(40, broad) > 0.9


def test_invalid_band_is_rejected():
    with pytest.raises(ValueError):
        design_filters(SF, {**PP["filter"], "lowpass_hz": 200})


# ------------------------------------------------------------------ end to end
mne = pytest.importorskip("mne")
pytest.importorskip("edfio")


def _write_edf(path, labels, data):
    uniq = [f"{lab}#{i}" if labels.count(lab) > 1 else lab for i, lab in enumerate(labels)]
    raw = mne.io.RawArray(data, mne.create_info(uniq, SF, "eeg"), verbose="ERROR")
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")
    with open(path, "r+b") as f:
        f.seek(256)
        f.write("".join(f"{lab:<16}"[:16] for lab in labels).encode("latin-1"))


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    n = int(120 * SF)
    root = tmp_path / "raw"
    (root / "chb01").mkdir(parents=True)
    (root / "chb12").mkdir(parents=True)

    pairs = DS["montage"]["pairs"]
    bip = pairs[:15] + ["T8-P8"] + pairs[15:] + ["T8-P8"]
    _write_edf(root / "chb01" / "chb01_01.edf", bip, rng.normal(0, 30e-6, (len(bip), n)))
    _write_edf(root / "chb01" / "chb01_02.edf", bip, rng.normal(0, 30e-6, (len(bip), n)))  # unlisted

    elec = ["FP1", "F7", "T7", "P7", "01", "F3", "C3", "P3", "FP2", "F4", "C4", "P4", "O2",
            "F8", "T8", "P8", "FZ", "CZ", "PZ"]
    ref_data = rng.normal(0, 30e-6, (len(elec), n))
    _write_edf(root / "chb12" / "chb12_28.edf", elec, ref_data)

    (root / "chb01" / "chb01-summary.txt").write_text(
        "File Name: chb01_01.edf\nNumber of Seizures in File: 1\n"
        "Seizure 1 Start Time: 30 seconds\nSeizure 1 End Time: 50 seconds\n")
    (root / "chb01" / "chb01_01.edf.seizures").write_bytes(b"x")
    (root / "chb12" / "chb12-summary.txt").write_text(
        "File Name: chb12_28.edf\nNumber of Seizures in File: 0\n")

    out = tmp_path / "processed"
    rec = run_preprocessing(DS, PP, root, out, logging.getLogger("t"), n_jobs=2)

    assert (rec["status"] == "ok").all() and len(rec) == 3
    assert set(rec.loc[rec.file == "chb01_02.edf", "annotation_source"]) == {"unlisted_no_seizure_file"}
    assert rec.loc[rec.file == "chb12_28.edf", "derivation"].item() == "derived"

    x = np.load(out / "signals" / "chb12" / "chb12_28.npy")
    assert x.shape == (18, n) and x.dtype == np.float32

    # the derived FP1-F7 must equal the filtered difference of the two raw electrodes (EDF is 16-bit,
    # so compare with a correlation rather than exact equality)
    raw_diff = (ref_data[0] - ref_data[1]) * 1e6
    expected = apply_filters(raw_diff[None, :], design_filters(SF, PP["filter"]))[0]
    assert np.corrcoef(expected, x[0])[0, 1] > 0.999

    assert (out / "preprocess_report.md").exists()
