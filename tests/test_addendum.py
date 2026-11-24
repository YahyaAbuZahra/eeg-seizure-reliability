"""Post-run addendum D1–D7 (prereg v1.3 §11a): gates h/i, reproduction comparison, replicate naming,
near-seizure mask, independent average precision, decision rules, claim-check sign rules, plan."""

import hashlib
import importlib.util
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegrel.revision import addendum as ad

ROOT = Path(__file__).resolve().parents[1]


def test_replicate_run_naming():
    from eegrel.config import load_run_config

    c = load_run_config("configs/train_ctx_transformer.yaml", 42, 1)
    assert c["run_name"].endswith("_s42r1") and c["seed"] == 42 and c["replicate"] == 1
    assert load_run_config("configs/train_ctx_transformer.yaml", 42)["run_name"].endswith("_s42")
    with pytest.raises(ValueError):
        load_run_config("configs/train_ctx_transformer.yaml", None, 1)
    assert ad.replicate_run("ctxtf_aug", 2).endswith("_s42r2")


def test_compare_predictions():
    s = np.arange(10, dtype=np.float32)
    p = np.linspace(0, 1, 10).astype(np.float32)
    old = {"a.edf": (s, p), "b.edf": (s, p)}
    same = ad.compare_predictions(old, {k: (v[0].copy(), v[1].copy()) for k, v in old.items()})
    assert same["same_windows"] and same["max_abs_dp"] == 0 and same["n_windows_differing"] == 0
    q = p.copy()
    q[3] += 0.01
    d = ad.compare_predictions(old, {"a.edf": (s, p), "b.edf": (s, q)})
    assert (
        d["same_windows"]
        and d["max_abs_dp"] == pytest.approx(0.01, abs=1e-6)
        and d["n_windows_differing"] == 1
    )
    assert not ad.compare_predictions(old, {"a.edf": (s, p)})["same_windows"]
    assert not ad.compare_predictions(old, {"a.edf": (s, p), "b.edf": (s + 1, p)})["same_windows"]


def test_near_seizure_mask():
    starts = np.arange(0, 200, 1.0)
    labels = ((starts >= 100) & (starts < 140)).astype(int)
    keep = ad.near_seizure_mask(starts, labels, [(100.0, 140.0)], 28.0, 4.0)
    assert keep[labels == 1].all()  # ictal windows always kept
    # [s-28, s+32) overlaps [100,140) for 68 < s < 168 -> non-ictal ones dropped
    dropped = starts[~keep]
    assert dropped.min() == 69 and dropped.max() == 167
    assert keep[starts <= 68].all() and keep[starts >= 168].all()


def _verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_independent", ROOT / "scripts" / "verify_independent.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_independent_average_precision_matches_project():
    from eegrel.evaluation.metrics import auprc

    v = _verifier()
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = (rng.random(300) < 0.1).astype(int)
        p = np.round(rng.random(300), 2)  # many ties
        assert v.average_precision(y, p) == pytest.approx(auprc(y, p), abs=1e-12)
    assert np.isnan(v.average_precision(np.zeros(5), np.ones(5)))


def test_d4_decision():
    t = pd.DataFrame(
        {
            "model": ["ctxtf_aug"] * 4,
            "variant": ["legacy", "s42", "r1", "r2"],
            "subjmean_event_f1": [0.5266, 0.4702, 0.50, 0.46],
        }
    )
    d = ad.d4_decision(t)
    assert d["same_code_spread_f1"] == pytest.approx(0.04) and d["nondeterminism_sufficient"]
    t.loc[2, "subjmean_event_f1"] = 0.475
    t.loc[3, "subjmean_event_f1"] = 0.468
    assert not ad.d4_decision(t)["nondeterminism_sufficient"]


def test_seed_cols_median_and_posthoc_mean_rules():
    a = [pd.Series([0, 0, 0, -1.0, -1.0]), pd.Series([-1.0, -1, -1, 0, 0]), pd.Series([0.0, 0, 0, 0, -1])]
    c = ad._seed_cols(a)
    assert c["s42_median"] == 0 and not c["holds_median"]  # prereg rule: median sign
    assert c["holds_mean_posthoc"]  # D2 post-hoc: mean sign
    c2 = ad._seed_cols([pd.Series([1.0, 2, 3])] * 3)
    assert c2["holds_median"] and c2["holds_mean_posthoc"]


def _tar_with(path: Path, members: dict[str, bytes]) -> str:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verify_frozen_gate_h(tmp_path, monkeypatch):
    log = __import__("logging").getLogger("t")
    monkeypatch.setattr(ad, "ADD", tmp_path / "add")
    big = tmp_path / "results/runs/x/fold_0/model.pt"
    big.parent.mkdir(parents=True)
    big.write_bytes(b"weights")
    monkeypatch.setattr(ad, "large_inputs", lambda: [big])
    small = {"results/revision/tables/F1_primary.csv": b"id,p\nC1,1\n"}
    art = f"path,bytes,sha256\nresults/runs/x/fold_0/model.pt,7,{hashlib.sha256(b'weights').hexdigest()}\n"
    members = {
        **small,
        "results/revision/artefacts_sha256.csv": art.encode(),
        "logs/revision/x.log": b"changed",
    }
    for name, data in members.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    (tmp_path / "logs/revision/x.log").write_bytes(b"logs may change")  # not read -> not checked
    pkg = tmp_path / "pkg.tar.gz"
    sha = _tar_with(pkg, members)
    res = ad.verify_frozen(log, pkg, sha, tmp_path)
    assert res["small_checked"] == 2 and res["large_checked"] == 1
    with pytest.raises(ad.FrozenOutputError, match="gate h"):
        ad.verify_frozen(log, pkg, "0" * 64, tmp_path)  # not the returned package
    (tmp_path / "results/revision/tables/F1_primary.csv").write_bytes(b"id,p\nC1,0.5\n")
    with pytest.raises(ad.FrozenOutputError, match="1 small"):
        ad.verify_frozen(log, pkg, sha, tmp_path)
    (tmp_path / "results/revision/tables/F1_primary.csv").write_bytes(
        small["results/revision/tables/F1_primary.csv"]
    )
    big.write_bytes(b"retrained")
    with pytest.raises(ad.FrozenOutputError, match="1 large"):
        ad.verify_frozen(log, pkg, sha, tmp_path)


def test_gates_h_and_i_are_recognised(tmp_path):
    import re

    from eegrel.revision.pipeline import GATES

    for text, gate in (("FrozenOutputError: gate h: x", "h —"), ("ReproductionError: gate i: y", "i —")):
        hit = next(g for pat, g in GATES if re.search(pat, text))
        assert hit.startswith(gate)


def test_addendum_plan():
    from eegrel.revision.plan import build_addendum_phases

    phases = build_addendum_phases()
    assert [p for p, _, _ in phases] == ["h", "D3", "D4", "D", "R", "V", "P"]
    jobs = [j for _, _, js in phases for j in js]
    assert len({j.id for j in jobs}) == len(jobs) == 1 + 25 + 15 + 3 + 4 + 1 + 1 + 1
    d4 = [j for j in jobs if j.id.startswith("d4/train/")]
    assert all("--replicate" in j.cmd and "--seed" in j.cmd for j in d4)
    assert sum("ctxtf_aug" in j.id for j in d4) == 10 and all(j.gpu for j in d4)
    assert any("--addendum" in j.cmd for j in jobs)


# ----------------------------------------------------------------------------- E1 (post hoc, prereg v1.4)
def test_seizure_agreement():
    k = {"subject": ["a", "a", "b", "b"], "file": ["f1", "f1", "f2", "f2"], "onset_s": [1.0, 2.0, 3.0, 4.0]}
    a = pd.DataFrame({**k, "detected": [True, True, False, False]})
    b = pd.DataFrame({**k, "detected": [True, False, True, False]}).iloc[::-1]  # order does not matter
    r = ad.seizure_agreement(a, b)
    assert (r["both"], r["only_a"], r["only_b"], r["n_seizures"]) == (1, 1, 1, 4)
    assert r["jaccard"] == pytest.approx(1 / 3)
    with pytest.raises(ad.MissingOutputError):
        ad.seizure_agreement(a, b.iloc[:3])


def test_window_agreement_selects_ictal_and_top_non_ictal():
    rng = np.random.default_rng(0)
    n = 10_000
    labels = np.zeros(n, int)
    labels[:100] = 1
    pa = rng.random(n) * 0.01
    pa[:100] = np.linspace(0.5, 1, 100)
    pb = pa.copy()
    r = ad.window_agreement(pa, pb, labels)
    assert r["spearman_ictal_plus_top1pct"] == pytest.approx(1.0) and r[
        "spearman_ictal_only"
    ] == pytest.approx(1.0)
    assert 100 + 99 <= r["n_selected"] <= 100 + 2 * 100
    pb2 = pa.copy()
    pb2[:100] = pb2[:100][::-1]  # reversed ranking on ictal windows
    assert ad.window_agreement(pa, pb2, labels)["spearman_ictal_only"] == pytest.approx(-1.0)


def test_check_members(tmp_path):
    members = {
        "results/revision/addendum/d4/x/per_seizure_test.csv": b"a,b\n1,2\n",
        "results/revision/addendum/e9/other.csv": b"not read",
    }
    for name, data in members.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    pkg = tmp_path / "p.tar.gz"
    sha = _tar_with(pkg, members)
    assert ad.check_members(pkg, sha, ad.E1_READ_PREFIXES, tmp_path)["members_checked"] == 1
    (tmp_path / "results/revision/addendum/e9/other.csv").write_bytes(b"changed but not read")
    ad.check_members(pkg, sha, ad.E1_READ_PREFIXES, tmp_path)
    (tmp_path / "results/revision/addendum/d4/x/per_seizure_test.csv").write_bytes(b"a,b\n1,3\n")
    with pytest.raises(ad.FrozenOutputError, match="gate h"):
        ad.check_members(pkg, sha, ad.E1_READ_PREFIXES, tmp_path)
    with pytest.raises(ad.FrozenOutputError, match="SHA-256"):
        ad.check_members(pkg, "0" * 64, ad.E1_READ_PREFIXES, tmp_path)


def test_job_e1_end_to_end(tmp_path, monkeypatch):
    import logging

    rev, add = tmp_path / "rev", tmp_path / "rev" / "addendum"
    monkeypatch.setattr(ad, "REV", rev)
    monkeypatch.setattr(ad, "ADD", add)
    monkeypatch.setattr(ad, "TABLES", add / "tables")
    monkeypatch.setattr(ad, "E1_DIR", add / "e1")
    monkeypatch.setattr(ad, "FOLDS", (0, 1))
    monkeypatch.setattr(ad, "LEGACY", {"m": "m_legacy"})
    monkeypatch.setattr(ad, "REPLICATES", (("m", 1),))
    monkeypatch.setattr(ad, "run_name", lambda m, s: f"{m}_s{s}")
    monkeypatch.setattr(ad, "replicate_run", lambda m, r: f"{m}_s42r{r}")
    monkeypatch.setattr(ad, "fold_dir", lambda run, k: tmp_path / "runs" / run / f"fold_{k}")
    monkeypatch.setattr(ad, "check_members", lambda *a, **k: {"members_checked": 0})
    rng = np.random.default_rng(1)
    base = {k: rng.random(300) for k in (0, 1)}
    runs = {"m_legacy": 0.0, "m_s42": 0.0, "m_s42r1": 0.3}
    labels = (np.arange(300) % 50 < 5).astype(np.int8)
    for run, noise in runs.items():
        for k in (0, 1):
            d = tmp_path / "runs" / run / f"fold_{k}"
            d.mkdir(parents=True)
            p = np.clip(base[k] + noise * rng.random(300), 0, 1).astype(np.float32)
            np.savez(
                d / "predictions_test.npz",
                files=np.array([f"f{k}a", f"f{k}b"]),
                lengths=np.array([150, 150]),
                starts_s=np.tile(np.arange(150, dtype=np.float32), 2),
                probs=p,
                labels=labels,
            )
    seiz = pd.DataFrame({"subject": ["s"] * 4, "file": ["f0a"] * 4, "onset_s": [1.0, 2, 3, 4], "fold": 0})
    det = {"m_legacy": [1, 1, 0, 0], "m_s42": [1, 1, 0, 0], "m_s42r1": [1, 0, 1, 0]}
    for run, folder in (
        ("m_legacy", rev / "rescore" / "m_legacy"),
        ("m_s42", rev / "rescore" / "m_s42"),
        ("m_s42r1", add / "d4" / "m_s42r1"),
    ):
        folder.mkdir(parents=True)
        seiz.assign(detected=np.array(det[run], bool)).to_csv(folder / "per_seizure_test.csv", index=False)
    s42, r1 = ad.run_windows("m_s42")[0], ad.run_windows("m_s42r1")[0]
    (add / "tables").mkdir(parents=True)
    pd.DataFrame(
        [{"model": "m", "variant": "r1", "pearson_r_vs_s42": float(np.corrcoef(s42, r1)[0, 1])}]
    ).to_csv(add / "tables" / "d4_replicates.csv", index=False)
    res = ad.job_e1(logging.getLogger("t"))
    s = pd.read_csv(add / "e1" / "e1_seizure_agreement.csv").set_index("pair")
    w = pd.read_csv(add / "e1" / "e1_window_agreement.csv").set_index("pair")
    assert list(s.index) == ["legacy vs s42", "legacy vs r1", "s42 vs r1"] and len(res["windows"]) == 3
    assert s.loc["legacy vs s42", "jaccard"] == 1.0 and s.loc["s42 vs r1", "jaccard"] == pytest.approx(1 / 3)
    assert w.loc["legacy vs s42", "spearman_ictal_only"] == pytest.approx(1.0)
    assert w.loc["s42 vs r1", "pearson_all_windows"] < 1.0
    # a changed replicate prediction file fires gate h
    z = dict(np.load(tmp_path / "runs/m_s42r1/fold_0/predictions_test.npz"))
    z["probs"] = z["probs"][::-1].copy()
    np.savez(tmp_path / "runs/m_s42r1/fold_0/predictions_test.npz", **z)
    with pytest.raises(ad.FrozenOutputError, match="differ from D4"):
        ad.job_e1(logging.getLogger("t"))


def test_e1_plan():
    from eegrel.revision.plan import build_e1_phases

    ph = build_e1_phases()
    assert [p for p, _, _ in ph] == ["h", "E1", "P"] and not any(j.gpu for _, _, js in ph for j in js)
