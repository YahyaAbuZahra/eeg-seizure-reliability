"""EDA runs end to end and the spectral analysis detects a planted 3 Hz 'seizure' rhythm."""

import logging

import numpy as np
import pytest

from eegrel.analysis.eda import run_eda
from eegrel.config import load_config
from eegrel.data.preprocess import run_preprocessing
from eegrel.data.processed import ProcessedDataset

mne = pytest.importorskip("mne")
pytest.importorskip("edfio")
SF = 256.0


def _edf(path, labels, data):
    uniq = [f"{x}#{i}" if labels.count(x) > 1 else x for i, x in enumerate(labels)]
    mne.io.RawArray(data, mne.create_info(uniq, SF, "eeg"), verbose="ERROR").export(
        path, fmt="edf", overwrite=True, verbose="ERROR")


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    ds_cfg, pp = load_config(), load_config("configs/preprocess.yaml")
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    pairs = ds_cfg["montage"]["pairs"]
    n = int(600 * SF)
    t = np.arange(n) / SF
    for subj in ("chb01", "chb02"):
        (root / subj).mkdir()
        x = rng.normal(0, 20e-6, (18, n))
        on = (t >= 200) & (t < 260)
        x[:, on] += 80e-6 * np.sin(2 * np.pi * 3 * t[on])          # planted 3 Hz ictal rhythm
        _edf(root / subj / f"{subj}_01.edf", pairs, x)
        _edf(root / subj / f"{subj}_02.edf", pairs, rng.normal(0, 20e-6, (18, n)))
        (root / subj / f"{subj}_01.edf.seizures").write_bytes(b"x")
        (root / subj / f"{subj}-summary.txt").write_text(
            f"File Name: {subj}_01.edf\nNumber of Seizures in File: 1\n"
            "Seizure 1 Start Time: 200 seconds\nSeizure 1 End Time: 260 seconds\n\n"
            f"File Name: {subj}_02.edf\nNumber of Seizures in File: 0\n")
    out = tmp_path_factory.mktemp("proc")
    run_preprocessing(ds_cfg, pp, root, out, logging.getLogger("t"), n_jobs=2)
    return ProcessedDataset.load(out)


def test_eda_outputs_and_planted_rhythm(processed, tmp_path):
    run_eda(processed, tmp_path, ["chb01"], logging.getLogger("t"))
    for name in ["01_dataset_overview.png", "02_amplitude_by_subject.png", "03_psd_ictal_vs_inter.png",
                 "04_band_change_heatmap.png", "05_seizure_example_chb01.png", "04_band_change.csv"]:
        assert (tmp_path / name).exists(), name
    import pandas as pd
    band = pd.read_csv(tmp_path / "04_band_change.csv", index_col=0)
    assert (band["log2_ratio_delta"] > 2).all()           # 3 Hz lives in delta: strong increase
    assert (band["log2_ratio_beta"].abs() < 0.5).all()    # beta untouched
