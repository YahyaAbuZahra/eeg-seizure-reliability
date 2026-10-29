"""Calibration: temperature scaling recovers over-confidence; recording z-scores fix a shifted subject."""

import numpy as np

from eegrel.evaluation.calibration import (
    apply_temperature,
    calibrate_fold,
    expected_calibration_error,
    fit_temperature,
    logit,
    recording_z_causal,
    recording_z_offline,
    reliability_table,
    sigmoid,
)
from eegrel.evaluation.metrics import EventConfig, RecordingPrediction, auroc


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 200_000)
    y = rng.random(z.size) < sigmoid(z)                   # true probability sigmoid(z)
    p_over = sigmoid(3 * z)                               # model is 3x over-confident
    t = fit_temperature(y, p_over)
    assert 2.7 < t < 3.3
    p_cal = apply_temperature(p_over, t)
    assert expected_calibration_error(y, p_cal) < 0.3 * expected_calibration_error(y, p_over)
    assert np.isclose(auroc(y, p_cal), auroc(y, p_over), atol=1e-4)    # monotonic: ranking unchanged


def test_reliability_table_bins():
    t = reliability_table(np.array([0, 1, 1, 0]), np.array([0.05, 0.95, 0.91, 0.15]), n_bins=10)
    assert t["n"].sum() == 4 and t.loc[9, "observed_fraction"] == 1.0


def test_offline_z_removes_a_constant_shift():
    rng = np.random.default_rng(1)
    p = sigmoid(rng.normal(-3, 1, 3000))
    shifted = sigmoid(logit(p) - 4)                       # same pattern, outputs 4 logits lower
    assert np.allclose(recording_z_offline(p), recording_z_offline(shifted), atol=1e-3)


def test_causal_z_uses_only_the_past():
    rng = np.random.default_rng(2)
    st = np.arange(4000.0)
    p = sigmoid(rng.normal(-3, 1, st.size))
    a = recording_z_causal(p, st, window_s=600, min_history_s=60)
    q = p.copy()
    q[3000:] = 0.999                                      # change the future only
    b = recording_z_causal(q, st, window_s=600, min_history_s=60)
    assert np.array_equal(a[:3000], b[:3000])          # window 3000 itself changed
    assert np.abs(a).max() < 50                           # no blow-up from a short history
    assert (a[:30] == 0.0).all()                          # no baseline yet -> no alarm


def _rec(subject, shift, rng, seizure=(1800.0, 1860.0), n=3600):
    st = np.arange(0.0, n - 4 + 1, 1.0)
    z = rng.normal(-4, 0.7, st.size) + shift
    lab = ((st + 2 >= seizure[0]) & (st + 2 < seizure[1])).astype(np.int8)
    z[lab == 1] += 7                                      # clear ictal rise above the own baseline
    p = sigmoid(z).astype(np.float32)
    return RecordingPrediction(subject, f"{subject}.edf", st, p, lab, [seizure], float(n))


def test_shifted_subject_is_rescued_by_recording_z():
    rng = np.random.default_rng(3)
    cfg = EventConfig(win_s=4.0, smoothing_windows=3)
    val = [_rec(f"v{i}", 0.0, rng) for i in range(4)]
    test = [_rec("normal", 0.0, rng), _rec("shifted", -5.0, rng)]   # like chb12: outputs globally low
    res = calibrate_fold(val, test, cfg, raw_threshold=0.5)
    det = {m: {s: res[m]["test"]["per_subject"][s]["event"]["detected"] for s in ("normal", "shifted")}
           for m in ("raw", "z_offline", "z_causal")}
    assert det["raw"]["normal"] == 1 and det["raw"]["shifted"] == 0
    assert det["z_offline"]["shifted"] == 1 and det["z_causal"]["shifted"] == 1
    assert res["z_offline"]["test"]["event"]["false_alarms"] <= 2
    assert 0.05 <= res["T"] <= 50
