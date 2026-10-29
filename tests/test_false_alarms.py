"""False-alarm timing: clock parsing, exposure, classification, rate-ratio test."""

from pathlib import Path

import numpy as np
import pandas as pd

from eegrel.analysis.false_alarms import (
    FoldPredictions,
    add_band_signature,
    band_fractions,
    classify_detections,
    clock_to_seconds,
    exposure_by_hour,
    file_start_times,
    is_night,
    rate_ratio_test,
    timing_tables,
)
from eegrel.evaluation.metrics import EventConfig

FIX = Path(__file__).parent / "fixtures"
SF = 256.0


def test_clock_wraps_past_midnight():
    assert clock_to_seconds("25:00:13") == 3613.0
    assert clock_to_seconds("00:20:27") == 1227.0
    assert np.isnan(clock_to_seconds(None))


def test_night_definition():
    assert is_night(np.array([22, 23, 0, 6])).all()
    assert not is_night(np.array([7, 12, 21])).any()


def test_exposure_splits_across_hours_and_midnight():
    e = exposure_by_hour(np.array([23.5 * 3600]), np.array([3600.0]))
    assert np.isclose(e[23], 0.5) and np.isclose(e[0], 0.5) and np.isclose(e.sum(), 1.0)
    assert exposure_by_hour(np.array([np.nan]), np.array([100.0])).sum() == 0


def test_start_times_from_real_summary(tmp_path):
    d = tmp_path / "chb09"
    d.mkdir()
    (d / "chb09-summary.txt").write_text((FIX / "chb09-summary.txt").read_text(encoding="latin-1"))
    t = file_start_times(tmp_path)
    assert len(t) > 0 and all(0 <= v < 86400 for v in t.values() if np.isfinite(v))


def _fold():
    st = np.arange(0, 3600, 1.0)
    pr = np.zeros_like(st)
    pr[1000:1060] = 0.99          # true detection (seizure 1000-1060 s)
    pr[2000:2010] = 0.99          # false alarm
    return FoldPredictions(0, 0.5, np.array(["a.edf"]), np.array(["chb01"]), [st], [pr])


def test_classify_detections():
    sz = pd.DataFrame({"file": ["a.edf"], "start_s": [1000.0], "end_s": [1060.0]})
    ev = classify_detections(_fold(), sz, EventConfig(win_s=4.0, smoothing_windows=1))
    assert list(ev["kind"]) == ["true", "false_alarm"]
    assert ev.loc[1, "onset_s"] == 2000.0


def test_timing_tables_and_band_signature():
    sz = pd.DataFrame({"file": ["a.edf"], "start_s": [1000.0], "end_s": [1060.0]})
    ev = classify_detections(_fold(), sz, EventConfig(win_s=4.0, smoothing_windows=1))
    t = np.arange(int(3600 * SF)) / SF
    x = np.tile(np.sin(2 * np.pi * 2.0 * t), (2, 1))          # pure 2 Hz -> delta dominant
    ev = add_band_signature(ev, lambda f: x, lambda f: SF)
    assert (ev["dominant_band"] == "delta").all()
    rec = pd.DataFrame({"fold": [0], "subject": ["chb01"], "file": ["a.edf"], "duration_s": [3600.0]})
    e, hourly, per = timing_tables(ev, rec, {"a.edf": 23 * 3600.0})   # starts 23:00
    fa = e[e["kind"] == "false_alarm"].iloc[0]
    assert fa["hour"] == 23 and bool(fa["night"])
    assert np.isclose(hourly["recorded_hours"].sum(), 1.0)
    assert per.loc[0, "fa_night"] == 1 and per.loc[0, "fa_day"] == 0


def test_band_fractions_sum_to_one():
    t = np.arange(int(10 * SF)) / SF
    fr = band_fractions(np.sin(2 * np.pi * 20 * t)[None], SF)
    assert np.isclose(sum(fr.values()), 1.0) and max(fr, key=fr.get) == "beta"


def test_rate_ratio():
    eq = rate_ratio_test(10, 10.0, 10, 10.0)
    assert np.isclose(eq["rate_ratio"], 1.0) and eq["p_value"] > 0.9
    big = rate_ratio_test(50, 10.0, 5, 10.0)
    assert big["rate_ratio"] == 10.0 and big["p_value"] < 1e-6


def test_fold_without_any_detection_does_not_break_the_pipeline():
    """Regression (ctx_transformer run): fold 0 = chb12 had no detection at all."""
    sz = pd.DataFrame({"file": ["a.edf"], "start_s": [1000.0], "end_s": [1060.0]})
    cfg = EventConfig(win_s=4.0, smoothing_windows=1)
    st = np.arange(0, 3600, 1.0)
    empty = classify_detections(FoldPredictions(1, 0.5, np.array(["b.edf"]), np.array(["chb12"]),
                                                [st], [np.zeros_like(st)]), sz, cfg)
    assert len(empty) == 0 and empty["onset_s"].dtype == float
    ev = pd.concat([empty, classify_detections(_fold(), sz, cfg)], ignore_index=True)
    assert ev["onset_s"].dtype == float
    t = np.arange(int(3600 * SF)) / SF
    x = np.tile(np.sin(2 * np.pi * 2.0 * t), (2, 1))
    ev = add_band_signature(ev, lambda f: x, lambda f: SF)
    rec = pd.DataFrame({"fold": [0, 1], "subject": ["chb01", "chb12"], "file": ["a.edf", "b.edf"],
                        "duration_s": [3600.0, 3600.0]})
    e, hourly, per = timing_tables(ev, rec, {"a.edf": 23 * 3600.0, "b.edf": float("nan")})
    assert e.loc[e["kind"] == "false_alarm", "hour"].iloc[0] == 23
    assert set(per["subject"]) == {"chb01", "chb12"}
