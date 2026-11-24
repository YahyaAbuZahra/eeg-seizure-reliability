#!/usr/bin/env python
"""Step 07 — Train and evaluate one model on one fold.

Usage:
    python scripts/07_train.py --fold 0 --gpu 0                    # one fold
    python scripts/07_train.py --fold 0 --gpu 0 --quick            # 2-epoch smoke test
    python scripts/07_train.py --fold 0 --gpu 0 --config configs/train_eegnet.yaml
Outputs: results/runs/<run_name>/fold_<k>/
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import PROJECT_ROOT, load_config, load_run_config  # noqa: E402
from eegrel.gpu import pin_gpu  # noqa: E402
from eegrel.provenance import DirtyTreeError, require_clean_tree, setup_logging, write_manifest  # noqa: E402
from eegrel.training.train import train_fold  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", default="0", help="GPU index, or 'cpu'")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    ap.add_argument("--seed", type=int, help="override the config seed; the run is named <run_name>_s<seed>")
    ap.add_argument(
        "--replicate",
        type=int,
        help="same-seed replicate (prereg §11a D4); the run is named <run_name>_s<seed>r<n>",
    )
    args = ap.parse_args()
    try:  # preregistration: results only from committed code
        git = require_clean_tree()
    except DirtyTreeError as exc:
        sys.exit(f"REFUSING TO TRAIN: {exc}")

    cfg, ds_cfg = load_run_config(args.config, args.seed, args.replicate), load_config(args.dataset_config)
    splits = json.loads((PROJECT_ROOT / cfg["data"]["splits"]).read_text())
    run = cfg["run_name"] + ("_quick" if args.quick else "")
    out_dir = ds_cfg["paths"]["results"] / "runs" / run / f"fold_{args.fold}"
    device = pin_gpu(args.gpu)  # physical GPU args.gpu, seen as cuda:0
    log = setup_logging(ds_cfg["paths"]["logs"], f"07_train_{run}_fold{args.fold}")

    metrics = train_fold(
        cfg,
        splits,
        args.fold,
        ds_cfg["paths"]["processed"] / cfg["data"]["preprocess_tag"],
        out_dir,
        device,
        log,
        quick=args.quick,
    )
    write_manifest(
        out_dir,
        "07_train",
        {"train": cfg, "dataset": ds_cfg},
        extra={
            "fold": args.fold,
            "device": device,
            "best_epoch": metrics["best_epoch"],
            "trained_from_commit": git["commit"],
        },
    )
    log.info("Results in %s", out_dir)


if __name__ == "__main__":
    main()
