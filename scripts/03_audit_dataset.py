#!/usr/bin/env python
"""Step 03 — Audit the raw CHB-MIT dataset.

Usage (from the project root):
    python scripts/03_audit_dataset.py                 # all cases
    python scripts/03_audit_dataset.py --cases chb01 chb02   # quick test
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import load_config  # noqa: E402
from eegrel.data.audit import run_audit  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--raw-dir", type=Path, help="override paths.raw from the config")
    ap.add_argument("--cases", nargs="*", help="only audit these cases (e.g. chb01)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_dir = args.raw_dir or cfg["paths"]["raw"]
    out_dir = cfg["paths"]["interim"] / "audit"
    log = setup_logging(cfg["paths"]["logs"], "03_audit")

    tables = run_audit(cfg, raw_dir, out_dir, log, cases=args.cases)
    write_manifest(
        out_dir,
        "03_audit_dataset",
        cfg,
        extra={
            "raw_dir": str(raw_dir),
            "n_files": int(tables["recordings"]["on_disk"].sum()),
            "n_seizures": len(tables["seizures"]),
        },
    )
    log.info("Done. Open %s", out_dir / "audit_report.md")


if __name__ == "__main__":
    main()
