#!/usr/bin/env python
"""Step 16 — Compact results snapshot for the audit (Phase 0.4). Runs on the server, no GPU needed.

Usage:  python scripts/16_snapshot.py            # or: make snapshot
Output: results/snapshot/snapshot_<UTC>.json  (the record: send this file back for committing)
        results/snapshot/snapshot_<UTC>.md    (short readable view, also printed)
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import PROJECT_ROOT, load_config  # noqa: E402
from eegrel.provenance import _versions, environment_info, git_state  # noqa: E402
from eegrel.snapshot import build_snapshot, snapshot_markdown  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--splits", default="configs/splits/subject_k5_seed42.json")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 of checkpoints / predictions")
    args = ap.parse_args()

    ds_cfg = load_config(args.dataset_config)
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _versions(),
        **environment_info(),
    }
    snap = build_snapshot(
        ds_cfg["paths"]["results"],
        PROJECT_ROOT / args.splits,
        git=git_state(),
        environment=env,
        hash_artefacts=not args.no_hash,
    )
    out = ds_cfg["paths"]["results"] / "snapshot"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    js, md = out / f"snapshot_{stamp}.json", out / f"snapshot_{stamp}.md"
    js.write_text(json.dumps(snap, indent=1, default=float))
    md.write_text(snapshot_markdown(snap), encoding="utf-8")
    print(md.read_text(encoding="utf-8"))
    print(f"\nSnapshot: {js}  ({js.stat().st_size / 1024:.0f} KB)\nSummary:  {md}")


if __name__ == "__main__":
    main()
