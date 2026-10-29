"""Models + full training loop on a tiny synthetic dataset (runs where PyTorch is installed)."""

import logging

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mne = pytest.importorskip("mne")
pytest.importorskip("edfio")

from eegrel.config import load_config  # noqa: E402
from eegrel.data.preprocess import run_preprocessing  # noqa: E402
from eegrel.models import build_model  # noqa: E402
from eegrel.training.train import train_fold  # noqa: E402

SF = 256.0


@pytest.mark.parametrize("name", ["cnn1d", "eegnet"])
@pytest.mark.parametrize("n_samples", [1024, 512])
def test_model_shapes_and_gradients(name, n_samples):
    m = build_model(name, n_channels=18, n_samples=n_samples, sfreq=SF)
    x = torch.randn(4, 18, n_samples, requires_grad=True)
    y = m(x)
    assert y.shape == (4,)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("n_samples", [15360, 7680, 1024])
def test_ctx_transformer_shapes_and_gradients(n_samples):
    m = build_model("ctx_transformer", n_channels=18, n_samples=n_samples, sfreq=SF, target_s=4.0)
    x = torch.randn(2, 18, n_samples, requires_grad=True)
    y = m(x)
    assert y.shape == (2,)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # the decision is about the centre: changing only the target region changes the output
    m.eval()
    with torch.no_grad():
        base = m(x.detach())
        z = x.detach().clone()
        c = n_samples // 2
        z[:, :, c - 512:c + 512] = 0
        assert not torch.allclose(m(z), base)


def test_predict_with_context_matches_manual_windows():
    from eegrel.data.windows import Recording, context_window
    from eegrel.robustness.stress import _ListStore
    from eegrel.training.train import predict

    torch.manual_seed(0)
    m = build_model("ctx_transformer", n_channels=18, n_samples=3072, sfreq=SF, target_s=4.0).eval()
    x = np.random.default_rng(0).normal(size=(18, int(40 * SF))).astype(np.float32)
    rec = Recording("s", "f", SF, x, [])
    p = predict(m, _ListStore([rec]), [0], 4.0, 2.0, 0.5, torch.device("cpu"), 8, False, 12.0)[0]
    assert len(p.probs) == len(np.arange(0, 40 - 4 + 1e-9, 2.0))
    for k in [0, 5, len(p.probs) - 1]:
        s = int(round(p.starts_s[k] * SF))
        xb = torch.from_numpy(np.ascontiguousarray(context_window(x, s, 1024, 3072)))[None]
        with torch.no_grad():
            assert float(torch.sigmoid(m(xb))[0]) == pytest.approx(float(p.probs[k]), abs=1e-5)


def test_ctx_transformer_config_is_consistent():
    cfg = load_config("configs/train_ctx_transformer.yaml")
    assert cfg["model"]["params"]["target_s"] == cfg["data"]["window_s"]
    assert cfg["data"]["context_s"] > cfg["data"]["window_s"]
    assert cfg["eval"]["test_step_s"] == load_config("configs/train_cnn1d_aug.yaml")["eval"]["test_step_s"]


def _edf(path, labels, data):
    mne.io.RawArray(data, mne.create_info(labels, SF, "eeg"), verbose="ERROR").export(
        path, fmt="edf", overwrite=True, verbose="ERROR")


def test_train_fold_end_to_end(tmp_path):
    ds_cfg, pp, cfg = load_config(), load_config("configs/preprocess.yaml"), load_config("configs/train.yaml")
    rng = np.random.default_rng(0)
    raw = tmp_path / "raw"
    pairs = ds_cfg["montage"]["pairs"]
    n = int(300 * SF)
    t = np.arange(n) / SF
    subjects = ["chb01", "chb02", "chb03", "chb04"]
    for subj in subjects:
        (raw / subj).mkdir(parents=True)
        x = rng.normal(0, 20e-6, (18, n))
        on = (t >= 100) & (t < 160)
        x[:, on] += 100e-6 * np.sin(2 * np.pi * 3 * t[on])        # clearly learnable ictal rhythm
        _edf(raw / subj / f"{subj}_01.edf", pairs, x)
        (raw / subj / f"{subj}_01.edf.seizures").write_bytes(b"x")
        (raw / subj / f"{subj}-summary.txt").write_text(
            f"File Name: {subj}_01.edf\nNumber of Seizures in File: 1\n"
            "Seizure 1 Start Time: 100 seconds\nSeizure 1 End Time: 160 seconds\n")
    proc = tmp_path / "proc"
    run_preprocessing(ds_cfg, pp, raw, proc, logging.getLogger("t"), n_jobs=2)

    splits = {"folds": [{"fold": 0, "train": ["chb01", "chb02"], "val": ["chb03"], "test": ["chb04"]}]}
    cfg = {**cfg,
           "sampling": {**cfg["sampling"], "positives_per_epoch": 256},
           "optim": {**cfg["optim"], "max_epochs": 3, "batch_size": 64},
           "eval": {**cfg["eval"], "batch_size": 256}}
    out = tmp_path / "run"
    m = train_fold(cfg, splits, 0, proc, out, "cpu", logging.getLogger("t"))

    for f in ["model.pt", "history.csv", "metrics.json", "per_subject.csv",
              "predictions_val.npz", "predictions_test.npz"]:
        assert (out / f).exists(), f
    assert m["test"]["window"]["auroc"] > 0.9                     # the planted rhythm is learnt
    assert m["test"]["event"]["detected"] == 1
    p = np.load(out / "predictions_test.npz")
    assert p["probs"].shape == p["labels"].shape == p["starts_s"].shape

    # ---- stress tests on the trained fold (step 09)
    from eegrel.robustness.stress import run_stress_fold
    stress = {"seed": 1, "step_s": 2.0, "conditions": [
        {"kind": "clean"}, {"kind": "band_stop", "band": "delta"}, {"kind": "shuffle"},
        {"kind": "emg", "snr_db": 0}]}
    table = run_stress_fold(cfg, stress, out, proc, tmp_path / "stress", "cpu", logging.getLogger("t"))
    assert list(table["condition"]) == ["clean", "band_stop[band=delta]", "shuffle", "emg[snr_db=0]"]
    clean = table.set_index("condition")["window_auroc"]
    # the planted seizure is a 3 Hz rhythm: removing delta must hurt, far more than 20-45 Hz noise
    assert clean["band_stop[band=delta]"] < clean["clean"] - 0.2
    assert clean["emg[snr_db=0]"] > clean["band_stop[band=delta]"]
    assert (tmp_path / "stress" / "per_subject.csv").exists()


@pytest.mark.parametrize("name", ["cnn1d", "eegnet"])
def test_integrated_gradients_completeness(name):
    from eegrel.explain.attribution import channel_importance, integrated_gradients, spectral_share

    torch.manual_seed(0)
    m = build_model(name, n_channels=18, n_samples=512, sfreq=SF).eval()
    x = torch.randn(3, 18, 512)
    attr, err = integrated_gradients(m, x, steps=64)
    assert attr.shape == x.shape
    delta = (m(x) - m(torch.zeros_like(x))).abs()
    assert (err <= 0.05 * delta + 1e-3).all()                     # completeness axiom holds
    ch = channel_importance(attr.numpy())
    assert np.allclose(ch.sum(axis=1), 1.0)
    sp = spectral_share(attr.numpy(), SF)
    assert np.allclose(sum(sp.values()), 1.0, atol=1e-6) or np.allclose(sum(sp.values()), 0.0)
    with pytest.raises(RuntimeError):
        integrated_gradients(m.train(), x)


def test_augmented_configs_load():
    """The v6 configs parse and switch augmentation on (the training path itself is numpy-tested)."""
    cfg = load_config("configs/train_cnn1d_aug.yaml")
    assert cfg["augment"]["p_channel_drop"] > 0
    from eegrel.training.augment import AugmentConfig

    assert AugmentConfig.from_dict(cfg["augment"]).enabled
