"""Configuration loading.

Every script reads its settings from YAML files in ``configs/``.
Paths in the YAML are relative to the project root; this module turns them
into absolute paths so scripts can be launched from any directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/dataset.yaml") -> dict[str, Any]:
    """Load a YAML config and resolve ``paths`` entries to absolute paths."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved = {}
    for key, rel in cfg.get("paths", {}).items():
        p = Path(rel)
        resolved[key] = p if p.is_absolute() else PROJECT_ROOT / p
    cfg["paths"] = resolved
    cfg["_source"] = str(path)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Short, stable fingerprint of a config (stored with every result)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


SMOKE_ENV = "EEGREL_SMOKE"


def load_run_config(
    path: str | Path, seed: int | None = None, replicate: int | None = None
) -> dict[str, Any]:
    """A training config, optionally re-seeded. A re-seeded run is named <run_name>_s<seed> so that
    it never overwrites the legacy seed-42 run of the same config (prereg §4). A same-seed
    replicate (prereg §11a, D4) is named <run_name>_s<seed>r<replicate>: identical config and seeds,
    so it differs from <run_name>_s<seed> only by GPU non-determinism.

    EEGREL_SMOKE=1 (local end-to-end test of the pipeline ONLY; refused by scripts/run_revision.sh
    and recorded in every manifest through the config) shrinks training and the context models so
    that the full plan runs on a CPU in minutes."""
    import os

    cfg = load_config(path)
    if seed is not None:
        cfg = {**cfg, "seed": int(seed), "run_name": f"{cfg['run_name']}_s{int(seed)}"}
    if replicate is not None:
        if seed is None:
            raise ValueError("a replicate needs an explicit seed")
        cfg = {**cfg, "replicate": int(replicate), "run_name": f"{cfg['run_name']}r{int(replicate)}"}
    if os.environ.get(SMOKE_ENV) == "1":
        cfg = _smoke(cfg)
    return cfg


def _smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = json.loads(json.dumps(cfg, default=str))
    cfg["smoke_test"] = True
    cfg["sampling"]["positives_per_epoch"] = 16
    cfg["optim"].update(max_epochs=2, patience=1, batch_size=32)
    cfg["eval"].update(batch_size=64, val_step_s=8.0, test_step_s=2.0)
    if cfg["model"]["name"] in ("ctx_transformer", "ctx_cnn"):
        cfg["model"]["params"] = {**cfg["model"].get("params", {}), "widths": [8, 8, 8, 8, 8, 16],
                                  "d_model": 16, "heads": 2, "layers": 1, "ff": 32}
    cfg["paths"] = {k: Path(v) for k, v in cfg.get("paths", {}).items()}
    return cfg
