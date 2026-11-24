"""G1 (prereg v1.5 §11b): corrected Siena annotations."""

from pathlib import Path

import pandas as pd
import pytest

from eegrel.revision import g1

PKG = Path.home() / "work/revpkg/data/processed/siena_bp0.5-45"


def _fake_catalogue(sz, dur):
    return lambda processed: (sz, dur)


def test_corrected_seizures_rules(tmp_path, monkeypatch):
    sz = pd.DataFrame(
        {
            "case": ["A"],
            "subject": ["A"],
            "file": ["A-1.edf"],
            "seizure_idx": [1],
            "start_s": [10.0],
            "end_s": [20.0],
        }
    )
    monkeypatch.setattr(g1, "catalogue", _fake_catalogue(sz, {"A-1.edf": 100.0, "A-2.edf": 50.0}))
    c = tmp_path / "c.csv"
    pd.DataFrame(
        {
            "subject": ["A"],
            "file": ["A-2.edf"],
            "seizure_idx": [2],
            "start_s": [5],
            "end_s": [9],
            "reason": ["typo"],
        }
    ).to_csv(c, index=False)
    out = g1.corrected_seizures(corrections=c, expected=2)
    assert len(out) == 2 and set(out.file) == {"A-1.edf", "A-2.edf"}
    with pytest.raises(g1.MissingOutputError, match="expected"):
        g1.corrected_seizures(corrections=c, expected=47)
    pd.DataFrame(
        {
            "subject": ["A"],
            "file": ["A-1.edf"],
            "seizure_idx": [1],
            "start_s": [5],
            "end_s": [9],
            "reason": ["dup"],
        }
    ).to_csv(c, index=False)
    with pytest.raises(g1.MissingOutputError, match="duplicate"):
        g1.corrected_seizures(corrections=c, expected=None)
    pd.DataFrame(
        {
            "subject": ["A"],
            "file": ["A-2.edf"],
            "seizure_idx": [3],
            "start_s": [40],
            "end_s": [60],
            "reason": ["late"],
        }
    ).to_csv(c, index=False)
    with pytest.raises(g1.MissingOutputError, match="beyond"):
        g1.corrected_seizures(corrections=c, expected=None)
    pd.DataFrame(
        {
            "subject": ["A"],
            "file": ["B-9.edf"],
            "seizure_idx": [1],
            "start_s": [1],
            "end_s": [2],
            "reason": ["x"],
        }
    ).to_csv(c, index=False)
    with pytest.raises(g1.MissingOutputError, match="unknown"):
        g1.corrected_seizures(corrections=c, expected=None)


@pytest.mark.skipif(not PKG.exists(), reason="paper-v1 package not unpacked here")
def test_real_corrections_give_47(monkeypatch):
    sz = pd.read_csv(PKG / "seizures.csv")
    rec = pd.read_csv(PKG / "recordings.csv")
    monkeypatch.setattr(
        g1, "catalogue", _fake_catalogue(sz, dict(zip(rec.file, rec.duration_s, strict=True)))
    )
    out = g1.corrected_seizures()
    assert len(out) == 47
    per = out.groupby("subject").size()
    assert (per["PN01"], per["PN06"], per["PN10"], per["PN12"]) == (2, 5, 10, 4)


def test_g1_plan():
    from eegrel.revision.plan import build_g1_phases

    ph = build_g1_phases()
    assert [p for p, _, _ in ph] == ["h", "G", "T", "P"]
    assert len(ph[1][2]) == 36 and not any(j.gpu for _, _, js in ph for j in js)


def test_rescore_relabels_only_corrected_files(tmp_path, monkeypatch):
    """job_siena_rescore with a seizure table: window labels follow it; unchanged files are checked."""
    import logging

    import numpy as np

    from eegrel.revision import jobs

    base = pd.DataFrame(
        {
            "case": ["A"],
            "subject": ["A"],
            "file": ["a.edf"],
            "seizure_idx": [1],
            "start_s": [8.0],
            "end_s": [16.0],
        }
    )
    dur = {"a.edf": 40.0, "b.edf": 40.0}
    monkeypatch.setattr(jobs, "catalogue", lambda processed: (base, dur))
    monkeypatch.setattr(jobs, "REV", tmp_path)
    monkeypatch.setattr(jobs, "FOLDS", (0,))
    monkeypatch.setattr(jobs, "load_thresholds", lambda: {jobs.run_name("cnn1d", 42): {0: 0.5}})
    starts = np.arange(0, 37, 1.0)
    from eegrel.data.windows import window_labels

    ya, yb = window_labels(starts, 4.0, [(8.0, 16.0)], 0.5), np.zeros(len(starts), np.int8)
    d = tmp_path / "siena" / "pred" / jobs.run_name("cnn1d", 42) / "fold_0"
    d.mkdir(parents=True)
    probs = np.r_[ya, yb].astype(np.float32) * 0.9
    np.savez(
        d / "predictions_test.npz",
        files=np.array(["a.edf", "b.edf"]),
        subjects=np.array(["A", "B"]),
        lengths=np.array([len(starts)] * 2),
        starts_s=np.r_[starts, starts],
        probs=probs,
        labels=np.r_[ya, yb],
    )
    new = pd.concat(
        [
            base,
            pd.DataFrame(
                {
                    "case": ["B"],
                    "subject": ["B"],
                    "file": ["b.edf"],
                    "seizure_idx": [1],
                    "start_s": [20.0],
                    "end_s": [28.0],
                }
            ),
        ]
    )
    jobs.job_siena_rescore("cnn1d", 42, logging.getLogger("t"), seizures=new, root=tmp_path / "g1")
    t = pd.read_csv(
        tmp_path / "g1" / "rescore" / jobs.run_name("cnn1d", 42) / "per_subject_mean_over_folds.csv"
    )
    assert t.set_index("subject").loc["B", "n_seizures"] == 1
    # a seizure table that changes an uncorrected file's labels without listing it is refused
    np.savez(
        d / "predictions_test.npz",
        files=np.array(["a.edf", "b.edf"]),
        subjects=np.array(["A", "B"]),
        lengths=np.array([len(starts)] * 2),
        starts_s=np.r_[starts, starts],
        probs=probs,
        labels=np.r_[yb, yb],
    )
    with pytest.raises(jobs.MissingOutputError, match="no correction"):
        jobs.job_siena_rescore("cnn1d", 42, logging.getLogger("t"), seizures=new, root=tmp_path / "g1")
