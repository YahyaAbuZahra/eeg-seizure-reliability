#!/usr/bin/env python
"""Step 05 — Exploratory figures + tables on the preprocessed data.

Usage:
    python scripts/05_explore.py                       # all subjects
    python scripts/05_explore.py --examples chb01 chb05 chb16
Outputs: results/eda/<tag>/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.analysis.eda import run_eda  # noqa: E402
from eegrel.config import load_config  # noqa: E402
from eegrel.data.processed import ProcessedDataset  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument("--examples", nargs="*", default=["chb01", "chb05", "chb12", "chb15", "chb16"])
    args = ap.parse_args()

    ds_cfg, pp = load_config(args.dataset_config), load_config(args.config)
    ds = ProcessedDataset.load(ds_cfg["paths"]["processed"] / pp["tag"])
    out = ds_cfg["paths"]["results"] / "eda" / pp["tag"]
    log = setup_logging(ds_cfg["paths"]["logs"], "05_explore")
    log.info(
        "%d recordings, %d subjects, %d seizures", len(ds.recordings), len(ds.subjects), len(ds.seizures)
    )
    run_eda(ds, out, args.examples, log)
    write_manifest(out, "05_explore", {"dataset": ds_cfg, "preprocess": pp})
    log.info("Figures in %s", out)


if __name__ == "__main__":
    main()
