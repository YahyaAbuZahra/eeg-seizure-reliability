#!/usr/bin/env python
"""Step 09 — Stress-test the trained model of one fold.

Usage:
    python scripts/09_stress_test.py --fold 0 --gpu 0
    python scripts/09_stress_test.py --fold 0 --gpu 0 --config configs/train_eegnet.yaml
Outputs: results/runs/<run_name>/stress/fold_<k>/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import load_config  # noqa: E402
from eegrel.gpu import pin_gpu  # noqa: E402
from eegrel.provenance import setup_logging, write_manifest  # noqa: E402
from eegrel.robustness.stress import run_stress_fold  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--stress-config", default="configs/stress.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    cfg, st = load_config(args.config), load_config(args.stress_config)
    ds_cfg = load_config(args.dataset_config)
    run_dir = ds_cfg["paths"]["results"] / "runs" / cfg["run_name"]
    fold_dir = run_dir / f"fold_{args.fold}"
    if not (fold_dir / "model.pt").exists():
        sys.exit(f"no trained model in {fold_dir} — run step 07 first")
    out_dir = run_dir / "stress" / f"fold_{args.fold}"
    log = setup_logging(ds_cfg["paths"]["logs"], f"09_stress_{cfg['run_name']}_fold{args.fold}")
    device = pin_gpu(args.gpu)                    # physical GPU args.gpu, seen as cuda:0

    run_stress_fold(cfg, st, fold_dir, ds_cfg["paths"]["processed"] / cfg["data"]["preprocess_tag"],
                    out_dir, device, log)
    write_manifest(out_dir, "09_stress_test", {"train": cfg, "stress": st, "dataset": ds_cfg},
                   extra={"fold": args.fold})
    log.info("Results in %s", out_dir)


if __name__ == "__main__":
    main()
