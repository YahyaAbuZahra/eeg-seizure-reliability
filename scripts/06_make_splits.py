#!/usr/bin/env python
"""Step 06 — Create subject-level cross-validation splits.

Usage:  python scripts/06_make_splits.py [--k 5] [--seed 42]
Output: configs/splits/subject_k<K>_seed<SEED>.json  (versioned with the code)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import PROJECT_ROOT, load_config  # noqa: E402
from eegrel.data.processed import ProcessedDataset  # noqa: E402
from eegrel.data.splits import check_splits, make_splits, save_splits, subject_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds_cfg, pp = load_config(args.dataset_config), load_config(args.config)
    ds = ProcessedDataset.load(ds_cfg["paths"]["processed"] / pp["tag"])
    table = subject_table(ds.recordings, ds.seizures)
    splits = make_splits(table, args.k, args.seed)
    check_splits(splits, list(table.index))
    splits["subject_table"] = table.reset_index().to_dict(orient="records")

    path = PROJECT_ROOT / "configs" / "splits" / f"subject_k{args.k}_seed{args.seed}.json"
    save_splits(splits, path)

    print(f"{len(table)} subjects, {int(table.n_seizures.sum())} seizures -> {path}\n")
    print(f"{'fold':<5}{'test subjects':<44}{'seizures train/val/test'}")
    for f in splits["folds"]:
        n = f["n_seizures"]
        print(f"{f['fold']:<5}{', '.join(f['test']):<44}{n['train']}/{n['val']}/{n['test']}")
    print("\nAll checks passed: no subject overlap, every subject tested exactly once.")


if __name__ == "__main__":
    main()
