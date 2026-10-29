"""Perturbations do exactly what they claim (SNR, frequency content, spatial changes)."""

import numpy as np
import pytest
from scipy import signal

from eegrel.robustness.perturbations import (
    MUSCLE_CHANNELS,
    REGIONS,
    apply,
    band_stop,
    channel_indices,
    condition_name,
    emg_noise,
    gaussian_noise,
)

SF = 256.0
CH = [c for chain in REGIONS.values() for c in chain]          # the 18 montage channels


def _x(seconds=120, seed=0):
    return np.random.default_rng(seed).standard_normal((18, int(seconds * SF))).astype(np.float32)


def test_montage_regions_cover_18_channels():
    assert len(CH) == 18 and len(set(CH)) == 18
    assert set(MUSCLE_CHANNELS) <= set(CH)


@pytest.mark.parametrize("snr", [10, 0, -10])
def test_gaussian_snr_is_exact(snr):
    x = _x()
    y = gaussian_noise(x, snr, np.random.default_rng(1))
    noise = y - x
    measured = 10 * np.log10(x.var(axis=1) / noise.var(axis=1))
    assert np.allclose(measured, snr, atol=0.2)


def test_emg_only_touches_muscle_channels_and_lives_in_20_45_hz():
    x = _x()
    idx = channel_indices(CH, MUSCLE_CHANNELS)
    y = emg_noise(x, SF, 0, idx, np.random.default_rng(2), burst_s=None)
    noise = y - x
    others = [i for i in range(18) if i not in idx]
    assert np.allclose(noise[others], 0)
    f, p = signal.welch(noise[idx[0]], fs=SF, nperseg=512)
    in_band = p[(f >= 20) & (f <= 45)].sum() / p.sum()
    assert in_band > 0.9
    measured = 10 * np.log10(x[idx].var(axis=1) / noise[idx].var(axis=1))
    assert np.allclose(measured, 0, atol=0.3)


def test_emg_bursts_are_intermittent():
    x = _x(300)
    y = emg_noise(x, SF, 0, [0], np.random.default_rng(3), burst_s=(1, 4), duty=0.3)
    on = np.abs(y[0] - x[0]) > 0
    assert 0.1 < on.mean() < 0.6


def test_band_stop_removes_alpha_and_keeps_delta():
    t = np.arange(int(60 * SF)) / SF
    x = np.vstack([np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 2 * t)] * 18).astype(np.float32)
    y = band_stop(x, SF, 8, 13)
    f, p = signal.welch(y[0], fs=SF, nperseg=1024)
    f0, p0 = signal.welch(x[0], fs=SF, nperseg=1024)
    k10, k2 = np.argmin(abs(f - 10)), np.argmin(abs(f - 2))
    assert p[k10] < 1e-3 * p0[k10] and p[k2] > 0.8 * p0[k2]


def test_drop_region_zeroes_exactly_that_region():
    x = _x(10)
    y = apply({"kind": "drop_region", "region": "left_temporal"}, x, SF, CH, np.random.default_rng(0))
    idx = channel_indices(CH, REGIONS["left_temporal"])
    assert np.all(y[idx] == 0) and np.array_equal(np.delete(y, idx, 0), np.delete(x, idx, 0))


def test_shuffle_is_a_permutation_and_clean_is_identity():
    x = _x(10)
    y = apply({"kind": "shuffle"}, x, SF, CH, np.random.default_rng(0))
    assert sorted(map(tuple, y[:, :5].round(5))) == sorted(map(tuple, x[:, :5].round(5)))
    assert apply({"kind": "clean"}, x, SF, CH, np.random.default_rng(0)) is x


def test_condition_names_are_readable():
    assert condition_name({"kind": "emg", "snr_db": 0}) == "emg[snr_db=0]"
    assert condition_name({"kind": "clean"}) == "clean"
