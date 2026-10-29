"""Results snapshot (Phase 0.4) on a synthetic results tree."""

import hashlib
import json

import pandas as pd

from eegrel.snapshot import build_snapshot, snapshot_markdown


def _metrics(fold, n, prev, thr=0.9):
    split = {
        "window": {"auroc": 0.9, "auprc": 0.4, "n_windows": n, "prevalence": prev},
        "event": {
            "n_seizures": 2,
            "detected": 1,
            "false_alarms": 3,
            "hours": 10.0,
            "sensitivity": 0.5,
            "fp_per_hour": 0.3,
            "f1": 0.4,
            "median_latency_s": 5.0,
        },
        "per_subject": {
            "chbX": {
                "window": {"auroc": 0.9, "auprc": 0.4, "n_windows": n, "prevalence": prev},
                "event": {
                    "n_seizures": 2,
                    "detected": 1,
                    "false_alarms": 3,
                    "hours": 10.0,
                    "sensitivity": 0.5,
                    "fp_per_hour": 0.3,
                    "f1": 0.4,
                    "median_latency_s": 5.0,
                },
            }
        },
    }
    return {
        "fold": fold,
        "threshold": thr,
        "best_epoch": 3,
        "n_parameters": 10,
        "val": split,
        "test": split,
    }


def _tree(tmp_path):
    splits = {
        "folds": [
            {"fold": 0, "train": ["a", "b"], "val": ["c"], "test": ["d"]},
            {"fold": 1, "train": ["a", "d"], "val": ["c"], "test": ["b"]},
        ],
        "subject_table": [
            {"subject": s, "hours": 10.0, "n_seizures": i} for i, s in enumerate(["a", "b", "c", "d"])
        ],
    }
    sp = tmp_path / "splits.json"
    sp.write_text(json.dumps(splits))
    for run in ["runA", "runA_quick"]:
        for k in range(2):
            d = tmp_path / "results" / "runs" / run / f"fold_{k}"
            d.mkdir(parents=True)
            (d / "metrics.json").write_text(json.dumps(_metrics(k, 1000, 0.0033)))
            (d / "config.json").write_text(
                json.dumps({"config": {"run_name": run}, "fold": splits["folds"][k]})
            )
            pd.DataFrame({"epoch": [1, 2], "val_auprc": [0.1, 0.2]}).to_csv(d / "history.csv", index=False)
            (d / "model.pt").write_bytes(b"weights")
    (tmp_path / "results" / "runs" / "runA" / "stress").mkdir()
    return tmp_path / "results", sp


def test_snapshot_contents(tmp_path):
    results, sp = _tree(tmp_path)
    s = build_snapshot(results, sp, git={"commit": "abc", "dirty": False}, environment={"torch": "x"})
    assert [r["run"] for r in s["runs"]] == ["runA"]  # *_quick runs are skipped
    f0 = s["runs"][0]["folds"][0]
    assert f0["window_counts"]["test"] == {
        "n_windows": 1000,
        "n_ictal": 3,
        "n_interictal": 997,
        "prevalence": 0.0033,
    }
    assert f0["best_epoch"] == 3 and f0["history"][1]["val_auprc"] == 0.2
    assert "per_subject" not in f0["val"] and f0["per_subject_val"][0]["subject"] == "chbX"
    assert f0["sha256"]["model.pt"] == hashlib.sha256(b"weights").hexdigest()
    assert s["splits"]["sha256"] == hashlib.sha256(sp.read_bytes()).hexdigest()
    assert s["splits"]["per_fold_totals"][0]["test_seizures"] == 3  # subject d has 3 seizures
    assert s["runs"][0]["analyses_present"] == ["stress"]
    md = snapshot_markdown(s)
    assert "| 0 | d | c |" in md and "runA" in md
