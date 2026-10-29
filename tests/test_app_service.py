"""Back end of the reliability lab, on a synthetic processed dataset with a stand-in model (no torch)."""

import json
import logging

import numpy as np
import pandas as pd
import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("edfio")

from eegrel.app.service import LabError, LabService, parse_condition  # noqa: E402
from eegrel.config import load_config  # noqa: E402
from eegrel.data.preprocess import run_preprocessing  # noqa: E402

SF = 256.0
SEIZURE = (100.0, 160.0)


class PowerModel:
    """Stand-in for ModelRunner: probability rises with low-frequency power (like the real models)."""

    def predict(self, run, fold, fold_dir, cfg, x_norm, sfreq):
        n_win, n_step = int(cfg["data"]["window_s"] * sfreq), int(cfg["eval"]["test_step_s"] * sfreq)
        starts = np.arange(0, x_norm.shape[1] - n_win + 1, n_step)
        power = np.array([np.mean(x_norm[:, s:s + n_win] ** 2) for s in starts])
        return starts / sfreq, (1 / (1 + np.exp(-(power - 3)))).astype(np.float32)

    def explain(self, run, fold, fold_dir, cfg, window, sfreq):
        a = window * np.linspace(0.1, 1, window.shape[0])[:, None]
        return {"attribution": a, "prob": 0.7, "completeness_error": 0.01,
                "spectral": {"delta": 0.6, "theta": 0.2, "alpha": 0.1, "beta": 0.05, "gamma": 0.05}}


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lab")
    ds_cfg, pp, cfg = load_config(), load_config("configs/preprocess.yaml"), load_config("configs/train.yaml")
    rng = np.random.default_rng(0)
    raw = tmp / "raw"
    n = int(300 * SF)
    t = np.arange(n) / SF
    subjects = ["chb01", "chb02"]
    for subj in subjects:
        (raw / subj).mkdir(parents=True)
        x = rng.normal(0, 20e-6, (18, n))
        on = (t >= SEIZURE[0]) & (t < SEIZURE[1])
        x[:, on] += 100e-6 * np.sin(2 * np.pi * 3 * t[on])
        mne.io.RawArray(x, mne.create_info(ds_cfg["montage"]["pairs"], SF, "eeg"), verbose="ERROR").export(
            raw / subj / f"{subj}_01.edf", fmt="edf", overwrite=True, verbose="ERROR")
        (raw / subj / f"{subj}_01.edf.seizures").write_bytes(b"x")
        (raw / subj / f"{subj}-summary.txt").write_text(
            f"File Name: {subj}_01.edf\nNumber of Seizures in File: 1\n"
            f"Seizure 1 Start Time: {SEIZURE[0]:.0f} seconds\nSeizure 1 End Time: {SEIZURE[1]:.0f} seconds\n")
    proc = tmp / "proc"
    run_preprocessing(ds_cfg, pp, raw, proc, logging.getLogger("t"), n_jobs=2)

    # a finished "run": fold 0 tests chb01, fold 1 tests chb02, with saved predictions
    results = tmp / "results"
    model = PowerModel()
    svc0 = LabService(proc, results)
    for k, subj in enumerate(subjects):
        d = results / "runs" / "demo_run" / f"fold_{k}"
        d.mkdir(parents=True)
        fold = {"fold": k, "train": [], "val": [], "test": [subj]}
        (d / "config.json").write_text(json.dumps({"config": cfg, "fold": fold}))
        (d / "metrics.json").write_text(json.dumps({"fold": k, "threshold": 0.5}))
        xn = svc0._normalised(f"{subj}_01.edf")[0]
        st, pr = model.predict(None, None, None, cfg, xn, SF)
        lab_ = ((st + 2 >= SEIZURE[0]) & (st + 2 < SEIZURE[1])).astype(np.int8)
        np.savez_compressed(d / "predictions_test.npz", files=np.array([f"{subj}_01.edf"]),
                            subjects=np.array([subj]), lengths=np.array([len(st)]),
                            starts_s=st.astype(np.float32), probs=pr, labels=lab_)
        pd.DataFrame([{"subject": subj, "n_seizures": 1, "detected": 1, "sensitivity": 1.0, "false_alarms": 0,
                       "hours": 300 / 3600, "fp_per_hour": 0.0, "event_f1": 1.0, "median_latency_s": 2.0,
                       "window_auroc": 0.99, "window_auprc": 0.9, "fold": k}]).to_csv(d / "per_subject.csv",
                                                                                    index=False)
    return LabService(proc, results, runner=model)


def test_catalogue(lab):
    m = lab.montage()
    assert len(m["channels"]) == 18 and all(len(p) == 2 for p in m["pairs"])
    assert all(e in m["electrodes"] for p in m["pairs"] for e in p)        # every electrode can be drawn
    recs = lab.recordings()
    assert {r["file"] for r in recs} == {"chb01_01.edf", "chb02_01.edf"}
    assert recs[0]["seizures"] == [SEIZURE] and abs(recs[0]["duration_s"] - 300) < 1
    assert recs[0]["test_fold"] == {"demo_run": 0}
    runs = lab.runs()
    assert runs[0]["name"] == "demo_run" and runs[0]["seizures_detected"] == 2


def test_segment_is_in_microvolts_and_perturbations_apply(lab):
    seg = lab.segment("chb01_01.edf", 120, 10)
    uv = np.array(seg["uv"])
    assert uv.shape == (18, 2560)
    assert 30 < np.abs(uv).max() < 400                       # 100 µV rhythm survives the round trip
    drop = {"kind": "drop_region", "region": "midline"}
    dropped = np.array(lab.segment("chb01_01.edf", 120, 10, drop)["uv"])
    mid = [lab.channels.index("FZ-CZ"), lab.channels.index("CZ-PZ")]
    others = [i for i in range(18) if i not in mid]
    assert np.allclose(dropped[others], uv[others], atol=0.02)
    assert dropped[mid].std(axis=1).max() < 1e-3             # removed channels are flat (channel median)
    noisy = np.array(lab.segment("chb01_01.edf", 0, 10, {"kind": "gaussian", "snr_db": 0})["uv"])
    clean = np.array(lab.segment("chb01_01.edf", 0, 10)["uv"])
    assert noisy.std() > 1.2 * clean.std()


def test_spectrum_shows_the_band_stop(lab):
    sp = lab.spectrum("chb01_01.edf", 110, 40, {"kind": "band_stop", "band": "delta"})
    f = np.array(sp["freqs"])
    c, p = np.array(sp["clean"]), np.array(sp["perturbed"])
    k3 = np.argmin(np.abs(f - 3))
    assert c[k3] - p[k3] > 1.0                                # > 10x power drop at the 3 Hz seizure rhythm
    k10 = np.argmin(np.abs(f - 10))
    assert abs(c[k10] - p[k10]) < 0.3


def test_timeline_is_out_of_sample_and_live_inference_works(lab):
    tl = lab.timeline("demo_run", "chb02_01.edf")
    assert tl["fold"] == 1 and tl["source"] == "saved test predictions"
    assert tl["summary"]["detected"] == 1
    live = lab.timeline("demo_run", "chb02_01.edf", {"kind": "band_stop", "band": "delta"})
    assert live["source"] == "live inference"
    assert max(live["probs"]) < max(tl["probs"])              # removing the 3 Hz rhythm lowers the output


def test_explain(lab):
    ex = lab.explain("demo_run", "chb01_01.edf", 120.0)
    assert abs(sum(ex["importance"]) - 1) < 1e-3 and len(ex["profile"]) == 18
    assert ex["window_s"] == 4.0 and abs(sum(ex["regions"].values()) - 1) < 1e-3


def test_results(lab):
    r = lab.results()
    assert "demo_run" in r["per_subject"] and r["stress"] == {}


@pytest.mark.parametrize("bad", [{"kind": "rm -rf"}, {"kind": "gaussian", "snr_db": 99},
                                 {"kind": "drop_region", "region": "nose"}, {"kind": "drop_channels"},
                                 {"kind": "band_stop", "band": "omega"}])
def test_bad_requests_are_rejected(lab, bad):
    with pytest.raises(LabError):
        parse_condition(bad, lab.channels)


def test_unknown_names(lab):
    with pytest.raises(LabError):
        lab.timeline("nope", "chb01_01.edf")
    with pytest.raises(LabError):
        lab.segment("nope.edf", 0, 10)


def test_http_layer(lab):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from eegrel.app.server import create_app

    c = TestClient(create_app(lab))
    assert c.get("/api/montage").status_code == 200
    assert c.post("/api/timeline", json={"run": "demo_run", "file": "chb01_01.edf"}).json()["fold"] == 0
    r = c.post("/api/segment", json={"file": "chb01_01.edf", "condition": {"kind": "bad"}})
    assert r.status_code == 400 and "unknown perturbation" in r.json()["detail"]
    assert c.get("/").status_code == 200
