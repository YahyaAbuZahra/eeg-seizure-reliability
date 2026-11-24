#!/usr/bin/env python
"""Step 04 — Preprocess all recordings into continuous float32 arrays.

Usage (from the project root):
    python scripts/04_preprocess.py --cases chb01 chb12     # quick check
    python scripts/04_preprocess.py --n-jobs 32             # full dataset
Outputs go to data/processed/<tag>/ (tag from configs/preprocess.yaml).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import load_config  # noqa: E402
from eegrel.data.preprocess import run_preprocessing  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument("--raw-dir", type=Path)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ds = load_config(args.dataset_config)
    pp = load_config(args.config)
    raw_dir = args.raw_dir or ds["paths"]["raw"]
    out_dir = ds["paths"]["processed"] / pp["tag"]
    log = setup_logging(ds["paths"]["logs"], "04_preprocess")
    log.info("Preprocessing %s -> %s with %d workers", raw_dir, out_dir, args.n_jobs)

    rec = run_preprocessing(
        ds, pp, raw_dir, out_dir, log, n_jobs=args.n_jobs, cases=args.cases, overwrite=args.overwrite
    )
    write_manifest(
        out_dir,
        "04_preprocess",
        {"dataset": ds, "preprocess": pp},
        extra={
            "n_recordings": int(rec["status"].isin(["ok", "cached"]).sum()),
            "n_failed": int((rec["status"] == "error").sum()),
        },
    )
    log.info("Done. Open %s", out_dir / "preprocess_report.md")


if __name__ == "__main__":
    main()
