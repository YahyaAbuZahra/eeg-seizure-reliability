"""Revision components without PyTorch: grids, matched FP, statistics, causal normalisation and the
evaluable-time mask, context alignment, Siena parsing / montage / resampling, SzCORE wrapper, GPU
selection, the job runner (gates, resume, progress), F5 rules, and the independent verification
functions against the pipeline's own implementations."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegrel.evaluation.metrics import (
    THRESHOLD_GRID,
    EventConfig,
    RecordingPrediction,
    auroc,
    detections,
    detections_reference,
    event_metrics,
    excluded_time_report,
    match_events,
    restrict_to_evaluable,
    smooth,
)

ROOT = Path(__file__).resolve().parents[1]


def _verify_module():
    spec = importlib.util.spec_from_file_location(
        "verify_independent", ROOT / "scripts" / "verify_independent.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rec(probs, seizures=(), start=0.0, step=1.0, subj="s1", file="f1", dur=None, win=4.0):
    p = np.asarray(probs, np.float32)
    st = start + step * np.arange(len(p))
    lab = np.array([any(a < t + win and t < b for a, b in seizures) for t in st], np.int8)
    return RecordingPrediction(subj, file, st, p, lab, list(seizures), dur or float(st[-1] + win))


# ----------------------------------------------------------------------------- grids (prereg §3)
def test_probability_grid_is_preregistered():
    from eegrel.revision.grids import probability_grid

    g = probability_grid()
    assert np.allclose(g, np.sort(THRESHOLD_GRID))
    assert np.isclose(g.max(), 0.9999) and np.isclose(g.min(), 0.05)
    assert any(np.isclose(g, 1 - 10**-1.5)) and len(g) == 19 + 6


def test_grid_extension_rule():
    from eegrel.revision.grids import GridBoundaryError, select_with_extension

    calls = []

    def sel(grid):  # one fold insists on "the top" until 1 - 10^-5 exists
        calls.append(grid.max())
        return [min(grid.max(), 1 - 1e-5), 0.5]

    r = select_with_extension(sel)
    assert np.isclose(max(r["grid"]), 1 - 10**-5.5) and len(r["history"]) == 4  # 4.0, 4.5, 5.0, 5.5
    assert r["history"][0]["hits"]["top"] == 1 and r["history"][-1]["hits"]["top"] == 0
    with pytest.raises(GridBoundaryError):
        select_with_extension(lambda g: [g.max()])  # never satisfied -> gate b
    r = select_with_extension(lambda g: [max(g.min(), 0.015), 0.5])
    assert np.isclose(min(r["grid"]), 0.01)  # bottom extension 0.02 -> 0.01
    rz = select_with_extension(lambda g: [min(g.max(), 250.0)], kind="z")
    assert max(rz["grid"]) == 300.0


# ----------------------------------------------------------------------------- detections / evaluable time
def test_vectorised_detections_equal_reference():
    rng = np.random.default_rng(0)
    cfg = EventConfig(max_event_s=60.0, min_event_s=3.0)
    for _ in range(200):
        n = int(rng.integers(5, 400))
        p = rng.random(n) ** rng.uniform(0.3, 3)
        st = np.cumsum(rng.choice([1.0, 1.0, 2.0, 15.0], n))
        t = float(rng.uniform(0.2, 0.95))
        assert detections(st, p, t, cfg) == detections_reference(st, p, t, cfg)


def test_restrict_to_evaluable_and_ignored_seizures():
    r = _rec(np.r_[np.full(50, 0.9), np.zeros(400)], seizures=[(10, 30), (305, 320), (420, 440)], dur=460)
    m = restrict_to_evaluable([r], 300.0)[0]
    assert m.starts_s.min() >= 300 and m.ignored_seizures == [(10, 30)]
    assert m.seizures == [(305, 320), (420, 440)] and np.isclose(m.duration_s, 160)
    cfg = EventConfig()
    # a detection touching only an ignored seizure is neither true nor false
    out = match_events([(305, 320)], [(15, 25)], cfg, ignored=[(10, 30)])
    assert out["false_alarms"] == 0 and out["n_detections"] == 0
    rep = excluded_time_report([r], 300.0)
    assert rep["total"]["excluded_seizures"] == 1 and rep["total"]["partial_seizures"] == 0
    assert restrict_to_evaluable([r], 0.0)[0] is r


def test_event_evaluator_equals_event_metrics():
    from eegrel.revision.rescore import EventEvaluator

    rng = np.random.default_rng(1)
    recs = [
        _rec(rng.random(500) ** 3, seizures=[(100, 160)], subj=f"s{i % 2}", file=f"f{i}") for i in range(4)
    ]
    cfg = EventConfig()
    ev = EventEvaluator(recs, cfg)
    for t in (0.3, 0.6, 0.9):
        a, _ = ev.metrics(t)
        b = event_metrics(recs, t, cfg)
        for k in ("n_seizures", "detected", "false_alarms", "n_detections"):
            assert a[k] == b[k]
        assert np.isclose(a["fp_per_hour"], b["fp_per_hour"])


def test_f1_zero_for_missed_seizures_and_undefined_without_events():
    from eegrel.revision.rescore import EventEvaluator

    s = EventEvaluator._summary(
        [
            {
                "n_seizures": 2,
                "detected": 0,
                "false_alarms": 0,
                "n_detections": 0,
                "hours": 1.0,
                "latencies_s": [],
            }
        ]
    )
    assert s["f1"] == 0.0 and np.isnan(s["median_latency_s"])
    s = EventEvaluator._summary(
        [
            {
                "n_seizures": 0,
                "detected": 0,
                "false_alarms": 0,
                "n_detections": 0,
                "hours": 1.0,
                "latencies_s": [],
            }
        ]
    )
    assert np.isnan(s["f1"])


# ----------------------------------------------------------------------------- matched FP (descriptive)
def test_matched_fp_curve():
    from eegrel.revision.rescore import matched_fp

    p = np.zeros(3600)
    p[100:130] = 0.95  # the seizure
    p[2000:2010] = 0.6  # one weaker false alarm
    r = _rec(p, seizures=[(100, 140)], dur=3604.0)
    subj, pooled = matched_fp([[r]], EventConfig())
    row = subj.iloc[0]
    assert row["sens_at_0.1fph"] == 1.0  # threshold above 0.6 keeps the seizure, no alarm
    m = pooled[pooled["row"] == "matched"].set_index("target_fp_per_hour")["pooled_sensitivity"]
    assert m.loc[0.1] == 1.0 and (np.diff(m.to_numpy()) >= 0).all()
    none = _rec(np.zeros(100), seizures=[(10, 20)])
    s2, _ = matched_fp([[none]], EventConfig())
    assert s2.iloc[0]["sens_at_0.1fph"] == 0.0  # always defined


# ----------------------------------------------------------------------------- statistics
def test_bootstrap_holm_compare_loso():
    from eegrel.revision.stats import bootstrap_ci, compare, family_table, holm, loso, wilcoxon_p

    rng = np.random.default_rng(2)
    d = rng.normal(0.1, 0.2, 23)
    lo, hi = bootstrap_ci(d)
    assert lo < np.median(d) < hi and bootstrap_ci(d) == (lo, hi)  # deterministic seed
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    h = holm([0.01, np.nan, 0.02])
    assert np.isnan(h[1]) and np.allclose([h[0], h[2]], [0.02, 0.02])
    a = pd.Series(rng.normal(size=23), index=[f"s{i}" for i in range(23)])
    b = a + 0.5 + rng.normal(0, 0.1, 23)
    b.iloc[0] = np.nan  # undefined -> dropped (A4)
    c = compare(a, b)
    assert c["n"] == 22 and c["median_diff"] > 0.3 and c["wilcoxon_p"] < 1e-3
    assert np.isnan(wilcoxon_p(np.zeros(5)))
    lo_ = loso(a, b)
    assert lo_["sign_flips"] == [] and len(lo_["rows"]) == 22
    t = family_table([{"wilcoxon_p": 0.01}, {"wilcoxon_p": 0.2}])
    assert list(t["significant_holm"]) == [True, False]


def test_cluster_bootstrap():
    from eegrel.revision.stats import cluster_bootstrap_diff

    rng = np.random.default_rng(3)
    subj = np.repeat([f"s{i}" for i in range(12)], 4)
    g = rng.random(48) < 0.4
    v = np.where(g, -1.0, 1.0) + rng.normal(0, 0.3, 48)
    r = cluster_bootstrap_diff(pd.Series(v), pd.Series(g), pd.Series(subj), n=500)
    assert r["diff"] < -1.5 and r["ci_high"] < 0 and r["n_clusters"] == 12


# ----------------------------------------------------------------------------- causal normalisation, context
def test_causal_normalisation_uses_only_the_past():
    from eegrel.data.windows import causal_normalise

    sf = 16.0
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (2, int(1200 * sf))).astype(np.float32)
    y = causal_normalise(x, sf, clip=None, window_s=600, update_s=60, min_history_s=300, subsample=1)
    assert np.all(y[:, : int(300 * sf)] == 0)  # no baseline yet
    x2 = x.copy()
    x2[:, int(700 * sf) :] *= 50  # change the future only
    y2 = causal_normalise(x2, sf, clip=None, window_s=600, update_s=60, min_history_s=300, subsample=1)
    assert np.array_equal(y[:, : int(700 * sf)], y2[:, : int(700 * sf)])
    blk = slice(int(360 * sf), int(420 * sf))  # block normalised by [0, 360) s
    q25, med, q75 = np.percentile(x[:, : int(360 * sf)].astype(np.float64), [25, 50, 75], axis=1)
    assert np.allclose(y[:, blk], (x[:, blk] - med[:, None]) / ((q75 - q25) / 1.349)[:, None], atol=1e-5)


def test_end_aligned_context():
    from eegrel.data.windows import context_window, input_samples, pad_for_context

    x = np.arange(100, dtype=np.float32)[None]
    c = context_window(x, 40, 10, 30, "end")
    assert c.shape == (1, 30) and c[0, -1] == 49 and c[0, 0] == 20  # target = last 10 samples
    e = context_window(x, 5, 10, 30, "end")
    assert (e[0, :15] == 0).all() and e[0, 20] == 5  # zero-padded past
    assert input_samples({"window_s": 4.0, "context_s": 60.0, "context_align": "end"}, 256.0) == 15360
    xp = pad_for_context(x, 10, 30, "end")
    for k, s in enumerate(range(0, 91, 7)):
        assert np.array_equal(xp[:, 7 * k : 7 * k + 30], context_window(x, s, 10, 30, "end"))


def test_revision_configs_are_consistent():
    from eegrel.config import load_config, load_run_config
    from eegrel.revision.runs import ALL_MODELS, MODELS

    names = set()
    for m in ALL_MODELS:
        c = load_config(MODELS[m].config)
        names.add(c["run_name"])
        d = c["data"]
        assert d["window_s"] == 4.0 and c["eval"]["test_step_s"] == 1.0
        assert (d.get("context_s") or 4.0) == MODELS[m].context_s
        assert (d.get("normalisation") == "causal") == MODELS[m].causal
        if MODELS[m].causal:
            assert d["evaluable_from_s"] == 300.0
        if MODELS[m].id != "cnn1d_aug" and MODELS[m].phase != "2":  # Phase 3: TF optimiser set
            assert c["optim"]["lr"] == 3e-4 and c["optim"]["grad_clip"] == 1.0
    assert len(names) == len(ALL_MODELS)
    assert load_config("configs/train_ctxtf_causal.yaml")["data"]["context_align"] == "end"
    r = load_run_config("configs/train.yaml", 43)
    assert r["seed"] == 43 and r["run_name"].endswith("_s43")


# ----------------------------------------------------------------------------- Siena
PN00 = """PN00
Data Sampling Rate: 512 Hz
*************************

Channels in EDF Files:
**********************
Channel 1: Fp1
Channel 2: F3
Channel 3: T3
Channel 30: EKG 1

Seizure n 1
File name: PN00-1.edf
Registration start time: 19.39.33
Registration end time:  20.22.58
Seizure start time: 19.58.36
Seizure end time: 19.59.46

Seizure n 2
File name: PN00-2.edf
Registration start time: 23.50.00
Registration end time: 01.10.00
Seizure start time: 00.05.10
Seizure end time: 00.06.00
"""


def test_siena_seizure_list_and_times():
    from eegrel.revision.siena import clock_s, parse_seizure_list, seizure_offsets

    p = parse_seizure_list(PN00)
    assert p["sfreq"] == 512 and p["channels"][:3] == ["Fp1", "F3", "T3"]
    s1, s2 = p["seizures"]
    assert s1["file"] == "PN00-1.edf" and s1["start"] == clock_s("19.58.36")
    assert seizure_offsets(s1, None) == (19 * 60 + 3, 19 * 60 + 3 + 70)
    on, off = seizure_offsets(s2, None)  # across midnight
    assert on == 15 * 60 + 10 and off == on + 50


def test_siena_montage_mapping():
    from eegrel.revision.siena import map_pairs, normalise_label

    assert (
        normalise_label("EEG T3") == "T7"
        and normalise_label("Fp1") == "FP1"
        and normalise_label("T5-REF") == "P7"
    )
    pairs = ["FP1-F7", "F7-T7", "T7-P7", "FZ-CZ"]
    m = map_pairs(["EEG Fp1", "EEG F7", "EEG T3", "EEG T5", "EEG Cz", "EKG 1"], pairs)
    assert m["pairs"][0] == (0, 1) and m["pairs"][2] == (2, 3) and m["missing"] == ["FZ-CZ"]
    assert "EKG 1" in m["unused"]


def test_resample_before_filter():
    from eegrel.revision.siena import resample_to

    t = np.arange(512 * 20) / 512
    x = np.sin(2 * np.pi * 5 * t)[None]
    y = resample_to(x, 512.0)
    assert y.shape[1] == 256 * 20
    t2 = np.arange(256 * 20) / 256
    assert np.allclose(y[0, 256:-256], np.sin(2 * np.pi * 5 * t2)[256:-256], atol=1e-3)
    assert resample_to(x, 256.0) is x


def test_gate_f_requires_every_checkpoint(tmp_path):
    from eegrel.revision.siena import SienaGateError, assert_models_frozen, required_checkpoints

    req = required_checkpoints(tmp_path)
    assert len(req) == 12 * 3 * 5
    with pytest.raises(SienaGateError, match="gate f"):
        assert_models_frozen(tmp_path)
    for p in req:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    assert_models_frozen(tmp_path)
    req[7].unlink()
    with pytest.raises(SienaGateError):
        assert_models_frozen(tmp_path)


def test_siena_preprocess_reads_no_signal_before_gate_f(tmp_path, monkeypatch):
    from eegrel.revision import siena

    called = []
    monkeypatch.setattr(siena, "build_catalogue", lambda *a, **k: called.append(1))
    with pytest.raises(siena.SienaGateError, match="gate f"):
        siena.preprocess_siena(tmp_path, tmp_path / "out", tmp_path / "results", ["FP1-F7"], {}, None)
    assert called == []  # nothing was read


# ----------------------------------------------------------------------------- SzCORE wrapper
def test_szcore_wrapper():
    from eegrel.revision import szcore

    assert szcore.window_intervals(np.array([0, 1, 2, 10]), np.array([1, 1, 0, 1], bool), 4.0) == [
        (0, 5),
        (10, 14),
    ]
    if not szcore.available():
        pytest.skip("timescoring not installed")
    p = np.zeros(1000)
    p[200:240] = 1.0
    p[700:705] = 1.0
    r = _rec(p, seizures=[(205, 250)], dur=1004.0)
    s = szcore.score_recording(r, 0.5, EventConfig())
    assert s["tp"] == 1 and s["fp"] == 1 and s["ref_true"] == 1
    out = szcore.szcore_run([[r]], {0: 0.5}, [0], EventConfig())
    assert out["pooled"]["sensitivity"] == 1.0 and np.isclose(out["pooled"]["precision"], 0.5)
    crop = szcore.score_recording(r, 0.5, EventConfig(), crop_from_s=300.0)  # seizure before -> dropped
    assert crop["ref_true"] == 0 and crop["fp"] == 1


# ----------------------------------------------------------------------------- GPUs
GPU_CSV = "0, GPU-a, 48000, 49140\n4, GPU-e, 5, 49140\n5, GPU-f, 3000, 49140\n"


def test_gpu_selection():
    from eegrel.revision.gpus import candidate_list, parse_gpus, usable

    gpus = parse_gpus(GPU_CSV, "GPU-a, 111, 48000\nGPU-f, 222, 3000\n")
    assert [g.index for g in gpus] == [0, 4, 5]
    assert usable(gpus, set(), {}, {}, 4096, 3) == [4]  # 0 full + foreign, 5 foreign
    assert usable(gpus, {222}, {5: 1}, {5: 3000}, 4096, 3) == [4, 5]  # 222 is ours
    assert usable(gpus, {222}, {5: 3}, {5: 3000}, 4096, 3) == [4]  # max jobs per GPU
    assert usable(gpus, set(), {}, {}, 4096, 3, candidates=[5]) == []
    assert usable(gpus, set(), {}, {}, 4096, 3, candidates=[5], allow_shared=True) == [5]
    assert usable(gpus, set(), {}, {}, 60000, 3) == []  # not enough memory
    hidden = parse_gpus(GPU_CSV, "GPU-f, [N/A], 3000\n")
    assert hidden[2].pids is None and usable(hidden, set(), {}, {}, 1024, 3) == [4]
    nopids = parse_gpus(GPU_CSV, None)
    assert usable(nopids, set(), {}, {}, 1024, 3) == [4]  # memory rule: 5 has 3 GB foreign
    assert candidate_list({"GPUS": "4, 5"}) == [4, 5] and candidate_list({}) is None


# ----------------------------------------------------------- runner: gates, resume, progress
def _runner(tmp_path, **kw):
    from eegrel.revision.gpus import GPU
    from eegrel.revision.pipeline import Runner

    return Runner(
        root=tmp_path,
        state_dir=tmp_path / "state",
        log_dir=tmp_path / "logs",
        progress_path=tmp_path / "progress.md",
        commit="abc",
        poll_s=0.05,
        gpu_query=lambda: [GPU(7, "u", 0, 48000, [])],
        env={"PATH": "/usr/bin:/bin"},
        **kw,
    )


def _py(code):
    return [sys.executable, "-c", code]


def test_runner_runs_resumes_and_stops(tmp_path):
    from eegrel.revision.pipeline import Job, PipelineError

    out = tmp_path / "out"
    out.mkdir()
    r = _runner(tmp_path)
    ok_gpu = (
        f"import os, sys; assert sys.argv[-2:] == ['--gpu', '7']; "
        f"open('{out}/' + os.environ['CUDA_VISIBLE_DEVICES'], 'w')"
    )
    r.phases = [
        (
            "1",
            "cpu",
            [Job(f"a{i}", "1", _py(f"open('{out}/a{i}','w')"), est_min=1, kind="a") for i in range(3)],
        ),
        ("2", "gpu", [Job("g", "2", _py(ok_gpu), gpu=True, need_mb=1000)]),
        (
            "3",
            "fail",
            [
                Job("bad", "3", _py("raise SystemExit('GridBoundaryError: top')")),
                Job("never", "3", _py("pass")),
            ],
        ),
    ]
    r.max_cpu_jobs = 1  # "never" must not start after "bad" failed
    with pytest.raises(PipelineError) as e:
        r.run()
    assert e.value.job == "bad" and e.value.gate.startswith("b")
    assert (out / "7").exists()  # GPU job saw CUDA_VISIBLE_DEVICES=7 (+ --gpu 7)
    assert r.status.get("never", "pending") == "pending"  # never launched
    prog = (tmp_path / "progress.md").read_text()
    assert "STOPPED" in prog and "`bad`" in prog
    # resume: finished jobs are not repeated
    for f in out.iterdir():
        f.unlink()
    r2 = _runner(tmp_path)
    r2.phases = [
        ("1", "cpu", [Job(f"a{i}", "1", _py(f"open('{out}/a{i}','w')")) for i in range(3)]),
        ("3", "fixed", [Job("bad", "3", _py("pass")), Job("never", "3", _py(f"open('{out}/n','w')"))]),
    ]
    r2.run()
    assert sorted(p.name for p in out.iterdir()) == ["n"]
    # a different commit invalidates the markers
    r3 = _runner(tmp_path)
    r3.commit = "other"
    assert not r3.is_done(r2.phases[0][2][0])


def test_runner_gate_c_optional_skip_and_disk(tmp_path):
    from eegrel.revision.pipeline import Job, PipelineError

    r = _runner(tmp_path)
    r.phases = [
        (
            "1",
            "x",
            [
                Job("opt", "1", _py("raise SystemExit(3)"), optional=True),
                Job("skip", "1", _py("raise SystemExit(5)"), skip_if=lambda: "TUAR_DIR not set"),
                Job("noout", "1", _py("pass"), outputs_ok=lambda: False),
            ],
        )
    ]
    with pytest.raises(PipelineError) as e:
        r.run()
    assert e.value.job == "noout" and e.value.gate.startswith("c")
    assert r.status["opt"] == "skipped" and r.status["skip"] == "skipped"
    assert any("TUAR_DIR" in f for f in r.flags()) and any("opt" in f for f in r.flags())
    r = _runner(tmp_path, min_free_gb=1e9)
    r.phases = [("9", "disk", [Job("big", "9", _py("pass"), disk_gb=1)])]
    with pytest.raises(PipelineError) as e:
        r.run()
    assert e.value.gate.startswith("g")
    # an OPTIONAL job short of disk is skipped with a flag; the required ones still run
    r = _runner(tmp_path / "o", min_free_gb=1e9)
    r.phases = [
        ("9", "disk", [Job("dl", "9", _py("pass"), disk_gb=1, optional=True), Job("ok", "9", _py("pass"))])
    ]
    r.run()
    assert r.status["dl"] == "skipped" and r.status["ok"] == "done"
    assert any("dl" in f and "DiskSpaceError" in f for f in r.flags())


def test_estimate_report_and_plan():
    from eegrel.revision.plan import build_phases

    phases = build_phases({})
    ids = [j.id for _, _, jobs in phases for j in jobs]
    assert len(ids) == len(set(ids))
    n_train = sum(1 for i in ids if i.startswith("train/"))
    assert n_train == 12 * 3 * 5
    order = [p for p, _, _ in phases]
    assert order.index("2") < order.index("3") < order.index("4d") < order.index("5a") < order.index("7")
    tuar = next(j for _, _, js in phases for j in js if j.id == "tuar/fp-rates")
    assert tuar.skip_if() and tuar.optional


# ----------------------------------------------------------------------------- F5
def test_preictal_rule_and_power():
    from eegrel.revision.jobs import band_log_power, preictal_ok

    assert preictal_ok(100, 1000, [(100, 120)])
    assert not preictal_ok(60, 1000, [(60, 80)])  # starts before the file
    assert not preictal_ok(200, 1000, [(100, 130), (200, 220)])  # post-ictal of the previous one
    assert preictal_ok(300, 1000, [(100, 130), (300, 320)])
    sf = 256.0
    t = np.arange(int(10 * sf)) / sf
    lo = band_log_power(np.tile(np.sin(2 * np.pi * 3 * t), (2, 1)), sf)
    hi = band_log_power(np.tile(np.sin(2 * np.pi * 30 * t), (2, 1)), sf)
    assert lo > hi + 2


# ----------------------------------------------------------------------------- independent verification code
def test_independent_definitions_match_pipeline():
    from scipy.stats import wilcoxon

    v = _verify_module()
    rng = np.random.default_rng(5)
    e = {
        "smoothing_windows": 3,
        "merge_gap_s": 10.0,
        "min_event_s": 0.0,
        "max_event_s": 300.0,
        "win": 4.0,
        "tolerance_pre_s": 30.0,
        "tolerance_post_s": 60.0,
    }
    cfg = EventConfig()
    for _ in range(100):
        n = int(rng.integers(3, 600))
        p = (rng.random(n) ** 3).astype(np.float32)
        st = np.arange(n, dtype=float)
        assert np.allclose(v.smooth3(p, 3), smooth(p, 3), atol=1e-12)
        t = float(rng.uniform(0.1, 0.95))
        assert v.events(st, p, t, e) == detections(st, p, t, cfg)
        y = rng.random(n) < 0.2
        a, b = v.auroc(y, p), auroc(y, p)
        assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-12
        szs = [(float(rng.uniform(0, n)), 0.0)]
        szs = [(s, s + 30) for s, _ in szs]
        dets = detections(st, p, t, cfg)
        m = match_events(szs, dets, cfg)
        assert v.match(szs, dets, e) == (m["n_seizures"], m["detected"], m["false_alarms"], m["n_detections"])
    for _ in range(300):
        n = int(rng.choice([6, 12, 13, 14, 23]))
        d = rng.normal(size=n) if rng.random() < 0.4 else np.round(rng.normal(size=n), 1)
        if rng.random() < 0.3:
            d[:2] = 0
        assert abs(v.signed_rank_p(d) - wilcoxon(d).pvalue) < 1e-12


def test_verify_script_imports_no_project_code():
    src = (ROOT / "scripts" / "verify_independent.py").read_text()
    assert "eegrel" not in src.split('"""', 2)[2]  # only in the docstring
    json.loads("{}")


def test_loso_all_zero_differences_is_undefined_not_a_crash():
    from eegrel.revision.stats import loso

    a = pd.Series([0.5, 0.2, 0.7, 0.1], index=list("abcd"))
    r = loso(a, a.copy())
    assert np.isnan(r["p_max"]) and r["left_out_max_p"] is None and r["sign_flips"] == []


def test_sigterm_stops_running_jobs_no_orphans(tmp_path):
    """kill / SSH hang-up of the pipeline must not leave jobs running (a re-run would duplicate them)."""
    import os
    import signal
    import subprocess
    import time

    src = Path(__file__).resolve().parents[1] / "src"
    pidfile = tmp_path / "child.pid"
    prog = f"""
import signal, sys
sys.path.insert(0, {str(src)!r})
from pathlib import Path
from eegrel.revision.pipeline import Job, Runner
def stop(s, f):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM, stop)
T = Path({str(tmp_path)!r})
r = Runner(root=T, state_dir=T / "st", log_dir=T / "lg",
           progress_path=T / "p.md", commit="c", poll_s=0.05, gpu_query=lambda: [],
           env={{"PATH": "/usr/bin:/bin"}})
code = "import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
r.phases = [("1", "x", [Job("sleep", "1", [sys.executable, "-c", code])])]
try:
    r.run()
except KeyboardInterrupt:
    sys.exit(130)
"""
    p = subprocess.Popen([sys.executable, "-c", prog])
    for _ in range(200):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.05)
    child = int(pidfile.read_text())
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=60) == 130
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    assert "interrupted" in (tmp_path / "p.md").read_text()


def test_killed_job_is_reported_as_signal(tmp_path):
    from eegrel.revision.pipeline import Job, PipelineError

    r = _runner(tmp_path)
    r.phases = [("1", "x", [Job("oom", "1", _py("import os, signal; os.kill(os.getpid(), signal.SIGKILL)"))])]
    with pytest.raises(PipelineError) as e:
        r.run()
    assert e.value.job == "oom" and "signal 9" in e.value.gate
