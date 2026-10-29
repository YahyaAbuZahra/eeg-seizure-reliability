"""Training augmentation does what ADR 0007 says, and nothing else."""

import numpy as np
import pytest
from scipy import signal

from eegrel.training.augment import AugmentConfig, augment_batch, band_noise

SF = 256.0


def _x(b=64, c=18, t=1024, seed=0):
    return np.random.default_rng(seed).standard_normal((b, c, t)).astype(np.float32)


def test_disabled_is_identity_copy():
    x = _x()
    y = augment_batch(x, SF, AugmentConfig(), np.random.default_rng(0))
    assert np.array_equal(x, y) and y is not x


def test_input_never_modified():
    x = _x()
    x0 = x.copy()
    augment_batch(x, SF, AugmentConfig(p_channel_drop=1, p_band_noise=1, p_region_drop=1),
                  np.random.default_rng(0), regions=[[0, 1, 2, 3]])
    assert np.array_equal(x, x0)


def test_band_noise_is_band_limited_and_unit_variance():
    n = band_noise((4, 3, 4096), SF, (13.0, 45.0), np.random.default_rng(1))
    assert np.allclose(n.std(axis=-1), 1.0, atol=1e-6)
    f, p = signal.welch(n, fs=SF, nperseg=512, axis=-1)
    p = p.mean(axis=(0, 1))
    inside = p[(f > 15) & (f < 43)].sum()
    outside = p[(f < 10) | (f > 50)].sum()
    assert outside < 0.01 * inside


def test_channel_dropout_counts():
    cfg = AugmentConfig(p_channel_drop=1.0, max_channels_dropped=6)
    y = augment_batch(_x(b=500), SF, cfg, np.random.default_rng(2))
    dropped = (np.abs(y).sum(axis=-1) == 0).sum(axis=1)
    assert dropped.min() >= 1 and dropped.max() <= 6
    assert len(set(dropped.tolist())) == 6                 # 1..6 all occur


def test_region_dropout_zeroes_a_whole_region():
    regions = [[0, 1, 2, 3], [4, 5, 6, 7]]
    y = augment_batch(_x(b=200), SF, AugmentConfig(p_region_drop=1.0), np.random.default_rng(3), regions)
    zero = np.abs(y).sum(axis=-1) == 0
    for row in zero:
        assert row[:4].all() != row[4:8].all()             # exactly one of the two regions
        assert not row[8:].any()


def test_band_noise_snr():
    cfg = AugmentConfig(p_band_noise=1.0, snr_db_range=(10.0, 10.0), noise_channel_fraction=(1.0, 1.0))
    x = _x(b=32)
    y = augment_batch(x, SF, cfg, np.random.default_rng(4))
    snr = 10 * np.log10(x.var(axis=-1) / (y - x).var(axis=-1))
    assert np.allclose(snr, 10.0, atol=0.2)


def test_probabilities_are_respected():
    cfg = AugmentConfig(p_channel_drop=0.3)
    y = augment_batch(_x(b=4000, t=64), SF, cfg, np.random.default_rng(5))
    frac = ((np.abs(y).sum(axis=-1) == 0).any(axis=1)).mean()
    assert abs(frac - 0.3) < 0.03


def test_unknown_option_rejected():
    with pytest.raises(KeyError):
        AugmentConfig.from_dict({"p_chanel_drop": 0.5})


def test_from_dict_roundtrip():
    cfg = AugmentConfig.from_dict({"p_band_noise": 0.5, "band_noise_hz": [13, 45]})
    assert cfg.enabled and cfg.band_noise_hz == (13.0, 45.0)
