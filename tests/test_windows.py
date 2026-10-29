"""Windowing, labels, normalisation and epoch sampling."""

import numpy as np
import pytest

from eegrel.data.windows import (
    EpochIndex,
    Recording,
    RecordingStore,
    overlap_fraction,
    robust_normalise,
    sample_epoch,
    sliding_starts,
    sliding_view,
    window_labels,
)

SF = 256.0


def test_overlap_rule():
    starts = np.array([0.0, 8.0, 9.0, 10.0, 18.0])
    frac = overlap_fraction(starts, 4.0, [(10.0, 20.0)])
    assert np.allclose(frac, [0, 0.5, 0.75, 1.0, 0.5])
    assert list(window_labels(starts, 4.0, [(10.0, 20.0)], 0.5)) == [0, 1, 1, 1, 1]


def test_robust_normalise_is_amplitude_invariant():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, (2, 10000)).astype(np.float32)
    big = x * 5
    def stats(a):
        q25, med, q75 = np.percentile(a, [25, 50, 75], axis=1)
        return med, q75 - q25
    a = robust_normalise(x.copy(), *stats(x), clip=None)
    b = robust_normalise(big.copy(), *stats(big), clip=None)
    assert np.allclose(a, b, atol=1e-4)                      # a 5x louder child looks identical
    assert abs(a.std() - 1) < 0.05 and abs(np.median(a)) < 0.05


def test_sliding_view_matches_starts():
    x = np.arange(2 * 20, dtype=np.float32).reshape(2, 20)
    v = sliding_view(x, 8, 4)
    s = sliding_starts(20, 8, 4)
    assert v.shape == (len(s), 2, 8)
    for k, st in enumerate(s):
        assert np.array_equal(v[k], x[:, st:st + 8])


def _store():
    """Two subjects; subject A has many seizures, B only one."""
    rng = np.random.default_rng(1)
    st = RecordingStore.__new__(RecordingStore)
    st.recordings = [
        Recording("A", "A_1.edf", SF, rng.normal(size=(2, int(600 * SF))).astype(np.float32),
                  [(50.0, 80.0), (150.0, 180.0), (250.0, 280.0), (350.0, 380.0)]),
        Recording("B", "B_1.edf", SF, rng.normal(size=(2, int(600 * SF))).astype(np.float32),
                  [(300.0, 310.0)]),
        Recording("B", "B_2.edf", SF, rng.normal(size=(2, int(600 * SF))).astype(np.float32), []),
    ]
    return st


def _labels_ok(st, idx: EpochIndex, win_s=4.0):
    for r, s, y in zip(idx.rec, idx.start, idx.label, strict=True):
        f = overlap_fraction([s / SF], win_s, st.recordings[r].seizures)[0]
        assert (f >= 0.5) == bool(y)


def test_sample_epoch_labels_are_correct_and_ratio_respected():
    st = _store()
    idx = sample_epoch(st, ["A", "B"], 4.0, 0.5, n_pos=400, neg_ratio=3, subject_balanced=True,
                       rng=np.random.default_rng(0))
    assert idx.label.sum() == 400 and len(idx.label) == 1600
    _labels_ok(st, idx)


def test_subject_balancing_equalises_positive_share():
    st = _store()
    rng = np.random.default_rng(0)
    bal = sample_epoch(st, ["A", "B"], 4.0, 0.5, 4000, 1, True, rng)
    raw = sample_epoch(st, ["A", "B"], 4.0, 0.5, 4000, 1, False, rng)
    def share_b(idx):
        pos = idx.rec[idx.label == 1]
        return np.isin(pos, [1, 2]).mean()
    assert share_b(bal) == pytest.approx(0.5, abs=0.05)       # balanced: half from B
    assert share_b(raw) < 0.15                                # natural: B has ~8 % of ictal time


def test_unknown_subjects_raise():
    with pytest.raises((ValueError, IndexError)):
        sample_epoch(_store(), ["Z"], 4.0, 0.5, 10, 1, True, np.random.default_rng(0))


# ----------------------------------------------------------------------------- long context (v13, ADR 0009)
def test_input_samples_symmetric_context():
    from eegrel.data.windows import input_samples
    assert input_samples({"window_s": 4.0}, SF) == 1024
    assert input_samples({"window_s": 4.0, "context_s": None}, SF) == 1024
    assert input_samples({"window_s": 4.0, "context_s": 2.0}, SF) == 1024     # shorter context ignored
    assert input_samples({"window_s": 4.0, "context_s": 60.0}, SF) == 15360
    n = input_samples({"window_s": 4.0, "context_s": 60.0}, 255.0)            # odd difference made even
    assert (n - 1020) % 2 == 0


def test_context_window_is_centred_and_padded():
    from eegrel.data.windows import context_window
    x = np.arange(100, dtype=np.float32)[None].repeat(2, 0)
    c = context_window(x, 40, 10, 30)                       # target 40..49, context 30..59
    assert c.shape == (2, 30) and c[0, 0] == 30 and c[0, -1] == 59
    assert np.array_equal(c[:, 10:20], x[:, 40:50])         # target sits exactly in the middle
    e = context_window(x, 2, 10, 30)                        # starts before the recording
    assert e.shape == (2, 30) and (e[:, :8] == 0).all() and e[0, 8] == 0 and e[0, 10] == 2
    t = context_window(x, 88, 10, 30)                       # runs past the end
    assert (t[:, 22:] == 0).all() and t[0, 10] == 88


def test_pad_for_context_lines_up_with_sliding_targets():
    from eegrel.data.windows import context_window, pad_for_context
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 500)).astype(np.float32)
    n_win, n_ctx, step = 20, 60, 7
    xp = pad_for_context(x, n_win, n_ctx)
    assert xp.shape[1] == 500 + n_ctx - n_win
    for k, s in enumerate(range(0, 500 - n_win + 1, step)):
        a = k * step
        assert np.array_equal(xp[:, a:a + n_ctx], context_window(x, s, n_win, n_ctx))
    assert pad_for_context(x, 20, 20) is x


def test_store_window_with_context():
    st = _store()
    w = st.window(0, 1000, 1024)
    c = st.window(0, 1000, 1024, 3072)
    assert w.shape == (2, 1024) and c.shape == (2, 3072)
    assert np.array_equal(c[:, 1024:2048], w)
