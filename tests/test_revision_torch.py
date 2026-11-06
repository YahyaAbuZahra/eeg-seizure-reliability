"""Revision components that need PyTorch / MNE: model variants, past-only prediction, Siena EDF
preprocessing (montage, resampling, exclusion, gate e) and the IG step escalation."""

import logging

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mne = pytest.importorskip("mne")
pytest.importorskip("edfio")

from eegrel.models import build_model  # noqa: E402

SF = 256.0


def test_ctx_cnn_and_end_aligned_variants():
    full = build_model("ctx_transformer", n_channels=18, n_samples=7680, sfreq=SF, target_s=4.0)
    conv = build_model("ctx_cnn", n_channels=18, n_samples=7680, sfreq=SF, target_s=4.0)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(conv) < n(full) and conv.encoder is None
    x = torch.randn(2, 18, 7680)
    assert conv(x).shape == (2,)
    torch.manual_seed(0)
    end = build_model(
        "ctx_transformer", n_channels=18, n_samples=7680, sfreq=SF, target_s=4.0, target_align="end"
    ).eval()
    with torch.no_grad():
        base = end(x)
        z = x.clone()
        z[:, :, -1024:] = 0  # the target = the last 4 s
        assert not torch.allclose(end(z), base)
    with pytest.raises(ValueError):
        build_model("ctx_transformer", n_channels=18, n_samples=1024, sfreq=SF, target_align="middle")


def test_predict_past_only_context_matches_manual_windows():
    from eegrel.data.windows import Recording, context_window
    from eegrel.robustness.stress import _ListStore
    from eegrel.training.train import predict

    torch.manual_seed(1)
    m = build_model(
        "ctx_transformer", n_channels=18, n_samples=3072, sfreq=SF, target_s=4.0, target_align="end"
    ).eval()
    x = np.random.default_rng(0).normal(size=(18, int(40 * SF))).astype(np.float32)
    p = predict(
        m,
        _ListStore([Recording("s", "f", SF, x, [])]),
        [0],
        4.0,
        2.0,
        0.5,
        torch.device("cpu"),
        8,
        False,
        12.0,
        "end",
    )[0]
    for k in [0, 3, len(p.probs) - 1]:
        s = int(round(p.starts_s[k] * SF))
        xb = torch.from_numpy(np.ascontiguousarray(context_window(x, s, 1024, 3072, "end")))[None]
        with torch.no_grad():
            assert float(torch.sigmoid(m(xb))[0]) == pytest.approx(float(p.probs[k]), abs=1e-5)


def _siena_edf(path, labels, data, sf=512.0):
    mne.io.RawArray(data, mne.create_info(labels, sf, "eeg"), verbose="ERROR").export(
        path, fmt="edf", overwrite=True, verbose="ERROR"
    )


SIENA_LABELS = [
    "Fp1",
    "F3",
    "C3",
    "P3",
    "O1",
    "F7",
    "T3",
    "T5",
    "Fz",
    "Cz",
    "Pz",
    "Fp2",
    "F4",
    "C4",
    "P4",
    "O2",
    "F8",
    "T4",
    "T6",
    "EKG 1",
]


def test_siena_preprocess_file(tmp_path):
    from eegrel.config import load_config
    from eegrel.data.preprocess import apply_filters, design_filters
    from eegrel.revision.siena import preprocess_file, resample_to

    ds, pp = load_config(), load_config("configs/preprocess.yaml")
    pairs = ds["montage"]["pairs"]
    rng = np.random.default_rng(0)
    data = rng.normal(0, 20e-6, (len(SIENA_LABELS), int(60 * 512)))
    _siena_edf(tmp_path / "PN00-1.edf", SIENA_LABELS, data)
    meta = preprocess_file(str(tmp_path / "PN00-1.edf"), str(tmp_path / "o" / "x.npy"), pairs, pp)
    assert meta["status"] == "ok" and meta["sfreq"] == 256.0 and meta["n_missing_pairs"] == 0
    x = np.load(tmp_path / "o" / "x.npy")
    assert x.shape == (18, 60 * 256)
    raw = mne.io.read_raw_edf(tmp_path / "PN00-1.edf", preload=True, verbose="ERROR").get_data() * 1e6
    i = {lab: k for k, lab in enumerate(SIENA_LABELS)}
    ref = apply_filters(
        resample_to((raw[i["T3"]] - raw[i["T5"]])[None], 512.0), design_filters(256.0, pp["filter"])
    )
    assert np.allclose(x[pairs.index("T7-P7")], ref[0], atol=1e-3)  # T3 -> T7, T5 -> P7
    # two pairs missing (no O1): kept, zeroed, flagged; four missing: excluded
    no_o1 = [lab for lab in SIENA_LABELS if lab != "O1"]
    _siena_edf(tmp_path / "PN01-1.edf", no_o1, data[[i[lab] for lab in no_o1]])
    m2 = preprocess_file(str(tmp_path / "PN01-1.edf"), str(tmp_path / "o" / "y.npy"), pairs, pp)
    assert m2["status"] == "ok" and set(m2["missing_pairs"].split(";")) == {"P7-O1", "P3-O1"}
    assert np.all(np.load(tmp_path / "o" / "y.npy")[pairs.index("P3-O1")] == 0)
    few = [lab for lab in SIENA_LABELS if lab not in ("O1", "O2")]
    _siena_edf(tmp_path / "PN03-1.edf", few, data[[i[lab] for lab in few]])
    m3 = preprocess_file(str(tmp_path / "PN03-1.edf"), str(tmp_path / "o" / "z.npy"), pairs, pp)
    assert m3["status"] == "excluded" and m3["n_missing_pairs"] == 4


def test_preprocess_siena_catalogue_and_gate_e(tmp_path):
    from eegrel.config import load_config
    from eegrel.data.processed import ProcessedDataset
    from eegrel.revision.siena import SienaGateError, preprocess_siena

    ds, pp = load_config(), load_config("configs/preprocess.yaml")
    rng = np.random.default_rng(1)
    raw = tmp_path / "raw"
    for pn in ("PN00", "PN01"):
        (raw / pn).mkdir(parents=True)
        _siena_edf(
            raw / pn / f"{pn}-1.edf", SIENA_LABELS, rng.normal(0, 20e-6, (len(SIENA_LABELS), 512 * 120))
        )
        (raw / pn / f"Seizures-list-{pn}.txt").write_text(
            f"{pn}\nData Sampling Rate: 512 Hz\nSeizure n 1\nFile name: {pn}-1.edf\n"
            "Registration start time: 10.00.00\nRegistration end time: 10.02.00\n"
            "Seizure start time: 10.00.40\nSeizure end time: 10.01.10\n"
        )
    out = tmp_path / "proc"
    rec = preprocess_siena(
        raw, out, tmp_path, ds["montage"]["pairs"], pp, logging.getLogger("t"), n_jobs=1, check_models=False
    )
    assert (rec["status"] == "ok").all()
    p = ProcessedDataset.load(out)
    assert p.subjects == ["PN00", "PN01"] and p.seizures_of("PN00-1.edf") == [(40.0, 70.0)]
    assert (out / "siena_report.md").exists()
    # gate e: more than half excluded
    bad = [lab for lab in SIENA_LABELS if lab not in ("O1", "O2", "Fz")]
    for pn in ("PN05", "PN06"):
        (raw / pn).mkdir()
        _siena_edf(raw / pn / f"{pn}-1.edf", bad, rng.normal(0, 20e-6, (len(bad), 512 * 30)))
    (raw / "PN07").mkdir()
    _siena_edf(raw / "PN07" / "PN07-1.edf", bad, rng.normal(0, 20e-6, (len(bad), 512 * 30)))
    with pytest.raises(SienaGateError, match="gate e"):
        preprocess_siena(
            raw,
            tmp_path / "proc2",
            tmp_path,
            ds["montage"]["pairs"],
            pp,
            logging.getLogger("t"),
            n_jobs=1,
            check_models=False,
        )


def test_ig_escalation_and_lowpass_baseline():
    from eegrel.explain.attribution import (
        integrated_gradients_with_delta,
        lowpass_baseline,
        relative_completeness,
    )
    from eegrel.explain.run import choose_steps

    torch.manual_seed(0)
    m = build_model("cnn1d", n_channels=18, n_samples=512, sfreq=SF).eval()
    x = torch.randn(16, 18, 512) * 3
    res = choose_steps(lambda xx, st: integrated_gradients_with_delta(m, xx, st), x, ladder=(4, 64, 256))
    assert res["tried"][0]["steps"] == 4 and res["steps"] in (4, 64, 256)
    if res["criterion_met"]:
        assert res["tried"][-1]["p95_relative"] < 0.05
    rc = relative_completeness(np.array([0.01, 0.5]), np.array([1.0, 0.01]))
    assert rc["n_used"] == 1 and rc["n_excluded_small_delta"] == 1 and np.isclose(rc["p95_relative"], 0.01)
    t = np.arange(512) / SF
    sig = np.tile(np.sin(2 * np.pi * 2 * t) + np.sin(2 * np.pi * 30 * t), (18, 1))[None].astype(np.float32)
    lp = lowpass_baseline(sig, SF)
    spec = np.abs(np.fft.rfft(lp[0, 0, 64:-64]))
    f = np.fft.rfftfreq(384, 1 / SF)
    assert spec[np.argmin(abs(f - 30))] < 0.05 * spec[np.argmin(abs(f - 2))]
    attr, err, delta = integrated_gradients_with_delta(
        m, x[:2], 64, torch.from_numpy(lowpass_baseline(x[:2].numpy(), SF))
    )
    assert attr.shape == x[:2].shape and delta.shape == (2,)


def test_ig_is_per_window_so_chunking_changes_nothing():
    """explain_fold chunks IG by input length (memory); the numbers must be identical."""
    from eegrel.explain.attribution import integrated_gradients_with_delta

    torch.manual_seed(0)
    m = build_model("ctx_transformer", n_channels=18, n_samples=3072, sfreq=SF, target_s=4.0).eval()
    x = torch.randn(6, 18, 3072)
    full = integrated_gradients_with_delta(m, x, 8)
    parts = [integrated_gradients_with_delta(m, x[i : i + 2], 8) for i in range(0, 6, 2)]
    for j in range(3):
        assert torch.allclose(full[j], torch.cat([p[j] for p in parts]), atol=1e-5, rtol=1e-4)


def test_choose_steps_stops_when_criterion_undefined():
    from eegrel.explain.run import choose_steps

    calls = []

    def fake(x, st):
        calls.append(st)
        return None, torch.zeros(4), torch.full((4,), 0.01)  # every |dF| < 0.1

    r = choose_steps(fake, torch.zeros(4, 1, 1), ladder=(32, 64, 128))
    assert calls == [32] and r["steps"] == 32 and r["criterion_met"] is None and r["criterion_undefined"]
