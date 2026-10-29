"""Evaluation metrics: known values and clinically meaningful edge cases."""

import numpy as np
import pytest

from eegrel.evaluation.metrics import (
    EventConfig,
    RecordingPrediction,
    auprc,
    auroc,
    detections,
    evaluate,
    match_events,
    select_threshold,
    smooth,
)


def test_auroc_known_values():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5          # ties -> chance


def test_auprc_known_values():
    assert auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # ranking 1,0,1: precision at recalls .5 and 1 = 1 and 2/3 -> AP = .5*1 + .5*2/3
    assert auprc([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx(0.5 + 0.5 * 2 / 3)
    rng = np.random.default_rng(0)
    y = rng.random(20000) < 0.01
    assert auprc(y, rng.random(20000)) == pytest.approx(0.01, abs=0.01)  # random -> prevalence


def test_smooth_keeps_length_and_constant():
    p = np.ones(10)
    assert np.allclose(smooth(p, 3), 1.0) and len(smooth(p, 3)) == 10


CFG = EventConfig(win_s=4, smoothing_windows=1, merge_gap_s=10, tol_pre_s=30, tol_post_s=60)


def test_detections_merge_close_events():
    starts = np.arange(0, 100, 1.0)
    p = np.zeros(100)
    p[10:13] = 1      # event 1: 10-16 s
    p[20:22] = 1      # gap 4 s -> merged with event 1
    p[60:62] = 1      # far -> separate event
    ev = detections(starts, p, 0.5, CFG)
    assert ev == [(10.0, 25.0), (60.0, 65.0)]


def test_matching_tolerances_false_alarms_and_latency():
    true = [(100.0, 140.0)]
    pred = [(95.0, 120.0), (300.0, 305.0), (175.0, 180.0)]    # 175 is inside the +60 s tolerance
    m = match_events(true, pred, CFG)
    assert m["detected"] == 1 and m["false_alarms"] == 1 and m["latencies_s"] == [-5.0]


def _rec(subject, probs, seizures, step=1.0):
    starts = np.arange(len(probs)) * step
    labels = np.array([any(s <= t + 2 and t + 2 < e for s, e in seizures) for t in starts], np.int8)
    return RecordingPrediction(subject, f"{subject}.edf", starts, np.asarray(probs, float), labels,
                               seizures, len(probs) * step)


def test_constant_alarm_is_penalised():
    """Regression test: a model that is 'always on' must not get a perfect score."""
    p = np.ones(3600)
    rec = _rec("s1", p, [(1000.0, 1040.0)])
    m = evaluate([rec], 0.5, CFG)["event"]
    assert m["detected"] == 1 and m["false_alarms"] >= 10 and m["f1"] < 0.2


def test_threshold_selection_prefers_clean_detection():
    p = np.full(3600, 0.3)          # 1 h of background at 0.3
    p[1000:1040] = 0.9              # true seizure
    p[2500:2505] = 0.6              # artifact
    rec = _rec("s1", p, [(1000.0, 1040.0)])
    thr, m = select_threshold([rec], CFG)
    assert 0.6 < thr <= 0.9 and m["detected"] == 1 and m["false_alarms"] == 0


def test_evaluate_reports_per_subject_and_fp_rate():
    a = _rec("a", np.r_[np.zeros(1800), np.ones(20), np.zeros(1780)], [(1800.0, 1820.0)])
    b = _rec("b", np.r_[np.zeros(3000), np.ones(10), np.zeros(590)], [])          # one false alarm in 1 h
    out = evaluate([a, b], 0.5, CFG)
    assert out["event"]["detected"] == 1 and out["event"]["false_alarms"] == 1
    assert out["event"]["fp_per_hour"] == pytest.approx(0.5)
    assert out["per_subject"]["b"]["event"]["fp_per_hour"] == pytest.approx(1.0)
    assert np.isnan(out["per_subject"]["b"]["event"]["sensitivity"])                # no seizures
