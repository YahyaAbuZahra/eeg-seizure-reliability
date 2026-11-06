#!/usr/bin/env python
"""End-to-end smoke test of the WHOLE revision pipeline on synthetic data, CPU only.

Copies the repository (tracked files) to a scratch folder, commits it there (so the clean-tree rule
holds), builds a synthetic CHB-MIT-like dataset (23 subjects with the real split file) and a
synthetic Siena-like dataset (512 Hz, T3/T5 names, seizure lists), trains the five legacy runs,
then runs scripts/revision_pipeline.py with EEGREL_SMOKE=1 (tiny training) and fake GPUs. Every
phase, gate check, the independent verification and the package are exercised; the numbers are
meaningless. Usage:  python scripts/dev/smoke_revision.py /path/to/scratch
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
SF = 256.0


def sh(cmd, cwd, env=None, check=True):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=check)


def edf(path, labels, data, sf):
    import mne

    mne.io.RawArray(data, mne.create_info(labels, sf, "eeg"), verbose="ERROR").export(
        path, fmt="edf", overwrite=True, verbose="ERROR"
    )


def main(scratch: Path) -> int:
    if scratch.exists():
        shutil.rmtree(scratch)
    files = subprocess.run(
        ["git", "ls-files"], cwd=SRC, capture_output=True, text=True, check=True
    ).stdout.split()
    files += subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=SRC,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for f in files:
        (scratch / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / f, scratch / f)
    sh(["git", "init", "-q", "-b", "main"], scratch)
    sh(["git", "-c", "user.email=t@t", "-c", "user.name=smoke", "add", "-A"], scratch)
    sh(["git", "-c", "user.email=t@t", "-c", "user.name=smoke", "commit", "-q", "-m", "smoke"], scratch)

    sys.path.insert(0, str(scratch / "src"))
    from eegrel.config import load_config

    ds = load_config(scratch / "configs/dataset.yaml")
    pairs = ds["montage"]["pairs"]
    splits = json.loads((scratch / "configs/splits/subject_k5_seed42.json").read_text())
    subjects = [r["subject"] for r in splits["subject_table"]]
    rng = np.random.default_rng(0)
    raw = scratch / "data/raw/chbmit"
    n = int(1500 * SF)  # long enough that an always-on detector scores badly (as on real data)
    t = np.arange(n) / SF
    for s in subjects:
        (raw / s).mkdir(parents=True, exist_ok=True)
        x = rng.normal(0, 20e-6, (18, n))
        on, off = 900 + rng.integers(0, 300), 0
        off = on + 40
        m = (t >= on) & (t < off)
        x[:, m] += rng.uniform(50e-6, 150e-6) * np.sin(2 * np.pi * 3 * t[m])
        # seizure-like artefact bursts outside the seizure, so the validation optimum is not a trivial
        # "every threshold is perfect" (which would rightly fire gate b at the bottom of the grid)
        for b0 in rng.uniform(20, 850, size=6):
            mb = (t >= b0) & (t < b0 + rng.uniform(6, 20))
            x[:, mb] += rng.uniform(30e-6, 130e-6) * np.sin(2 * np.pi * rng.uniform(2.5, 4) * t[mb])
        edf(raw / s / f"{s}_01.edf", pairs, x, SF)
        (raw / s / f"{s}_01.edf.seizures").write_bytes(b"x")
        (raw / s / f"{s}-summary.txt").write_text(
            f"File Name: {s}_01.edf\nNumber of Seizures in File: 1\n"
            f"Seizure 1 Start Time: {on} seconds\nSeizure 1 End Time: {off} seconds\n"
        )
    labels = [
        "Fp1",
        "F3",
        "C3",
        "P3",
        "O1",
        "F7",
        "T3",
        "T5",
        "Fz",
        "Cz",
        "Pz",
        "Fp2",
        "F4",
        "C4",
        "P4",
        "O2",
        "F8",
        "T4",
        "T6",
        "EKG 1",
    ]
    sraw = scratch / "data/raw/siena"
    for pn in ("PN00", "PN01", "PN03"):
        (sraw / pn).mkdir(parents=True, exist_ok=True)
        ns = int(480 * 512)
        ts = np.arange(ns) / 512
        y = rng.normal(0, 20e-6, (len(labels), ns))
        m = (ts >= 340) & (ts < 380)
        y[:19, m] += 120e-6 * np.sin(2 * np.pi * 3 * ts[m]) * np.linspace(1, 2, 19)[:, None]
        edf(sraw / pn / f"{pn}-1.edf", labels, y, 512.0)
        (sraw / pn / f"Seizures-list-{pn}.txt").write_text(
            f"{pn}\nData Sampling Rate: 512 Hz\nSeizure n 1\nFile name: {pn}-1.edf\n"
            "Registration start time: 23.55.00\nRegistration end time: 00.03.00\n"
            "Seizure start time: 00.00.40\nSeizure end time: 00.01.20\n"
        )

    env = {
        **os.environ,
        "EEGREL_SMOKE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "SIENA_SKIP_DOWNLOAD": "1",
        "MIN_FREE_GB": "1",
    }
    py = sys.executable
    sh([py, "scripts/04_preprocess.py", "--n-jobs", "4"], scratch, env)
    for cfg in (
        "train.yaml",
        "train_eegnet.yaml",
        "train_cnn1d_aug.yaml",
        "train_cnn1d_aug_w8.yaml",
        "train_ctx_transformer.yaml",
    ):
        for k in range(5):
            sh(
                [py, "scripts/07_train.py", "--config", f"configs/{cfg}", "--fold", str(k), "--gpu", "cpu"],
                scratch,
                env,
            )
    env["EEGREL_FAKE_GPUS"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    r = sh(
        [py, "scripts/revision_pipeline.py", "--no-gate-a", "--max-cpu-jobs", "2", "--max-jobs-per-gpu", "2"],
        scratch,
        env,
        check=False,
    )
    print("pipeline exit code", r.returncode)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
