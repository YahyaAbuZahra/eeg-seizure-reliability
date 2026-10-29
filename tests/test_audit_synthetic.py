"""End-to-end audit on a tiny synthetic CHB-MIT-like dataset.

We build fake EDF files whose ground truth we control (duplicated T8-P8,
P7-T7 = -T7-P7, a missing channel, a seizure) and check the audit finds it.
"""

import logging

import numpy as np
import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("edfio")

from eegrel.config import load_config  # noqa: E402
from eegrel.data.audit import run_audit  # noqa: E402
from eegrel.data.channels import read_edf_labels  # noqa: E402

SF = 256


def _write_edf(path, labels, seconds=30, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 20e-6, (len(labels), SF * seconds))
    idx = {lab: i for i, lab in enumerate(labels)}
    if "T7-P7" in idx and "P7-T7" in idx:
        data[idx["P7-T7"]] = -data[idx["T7-P7"]]
    # MNE needs unique names to build the Raw; we patch the header afterwards
    uniq = [f"{lab}#{i}" if labels.count(lab) > 1 else lab for i, lab in enumerate(labels)]
    dups = [i for i, lab in enumerate(labels) if labels.count(lab) > 1]
    if dups:
        data[dups[1]] = data[dups[0]]
    raw = mne.io.RawArray(data, mne.create_info(uniq, SF, "eeg"), verbose="ERROR")
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")
    # restore the true (duplicated) labels in the EDF header
    with open(path, "r+b") as f:
        f.seek(256)
        f.write("".join(f"{lab:<16}"[:16] for lab in labels).encode("latin-1"))


@pytest.fixture()
def fake_dataset(tmp_path):
    cfg = load_config()
    canon = cfg["channels"]["canonical_bipolar"]
    full = canon[:15] + ["T8-P8"] + canon[15:]          # 23 labels, T8-P8 twice
    root = tmp_path / "chbmit"
    for case in ("chb01", "chb21"):
        (root / case).mkdir(parents=True)
    _write_edf(root / "chb01" / "chb01_01.edf", full)
    _write_edf(root / "chb01" / "chb01_03.edf", full, seed=1)
    (root / "chb01" / "chb01_03.edf.seizures").write_bytes(b"x")
    _write_edf(root / "chb21" / "chb21_01.edf", [c for c in full if c != "FZ-CZ"], seed=2)
    (root / "chb01" / "chb01-summary.txt").write_text(
        "Data Sampling Rate: 256 Hz\n\nChannels in EDF Files:\n**********\n"
        + "".join(f"Channel {i+1}: {c}\n" for i, c in enumerate(full))
        + "\nFile Name: chb01_01.edf\nNumber of Seizures in File: 0\n"
        + "\nFile Name: chb01_03.edf\nNumber of Seizures in File: 1\n"
          "Seizure 1 Start Time: 5 seconds\nSeizure 1 End Time: 15 seconds\n"
        + "\nFile Name: chb01_99.edf\nNumber of Seizures in File: 0\n")
    (root / "chb21" / "chb21-summary.txt").write_text(
        "Data Sampling Rate: 256 Hz\n\nFile Name: chb21_01.edf\nNumber of Seizures in File: 0\n")
    return cfg, root, tmp_path / "out"


def test_header_keeps_duplicate_labels(fake_dataset):
    _, root, _ = fake_dataset
    labels = read_edf_labels(root / "chb01" / "chb01_01.edf")
    assert labels.count("T8-P8") == 2


def test_audit_end_to_end(fake_dataset):
    cfg, root, out = fake_dataset
    t = run_audit(cfg, root, out, logging.getLogger("test"))
    rec = t["recordings"].set_index("file")

    assert t["recordings"]["subject"].nunique() == 1             # chb21 merged into chb01
    assert rec.loc["chb01_01.edf", "duplicate_labels"] == "T8-P8"
    assert rec.loc["chb21_01.edf", "missing_canonical"] == "FZ-CZ"
    assert rec.loc["chb01_01.edf", "n_canonical_present"] == 22
    assert not rec.loc["chb01_99.edf", "on_disk"]                 # listed but missing
    assert rec.loc["chb01_03.edf", "duration_s"] == pytest.approx(30)
    assert len(t["seizures"]) == 1

    red = t["redundancy"]
    inv = red[(red.a == "T7-P7") & (red.b == "P7-T7")]["observed_r"]
    same = red[(red.a == "T8-P8") & (red.b == "T8-P8")]["observed_r"]
    assert (inv < -0.999).all() and (same > 0.999).all()

    report = (out / "audit_report.md").read_text()
    assert "missing on disk" in report
