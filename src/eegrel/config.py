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
