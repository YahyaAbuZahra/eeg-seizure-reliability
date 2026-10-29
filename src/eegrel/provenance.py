"""Run provenance: who/what/when produced a result.

Every script writes a ``run_manifest.json`` next to its outputs so that any
number in the paper can be traced back to the exact code, config and
library versions that produced it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, config_hash

TRACKED_PACKAGES = ["numpy", "scipy", "pandas", "mne", "torch", "braindecode"]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def _versions() -> dict[str, str]:
    v = {}
    for pkg in TRACKED_PACKAGES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            v[pkg] = metadata.version(pkg)
    return v


def write_manifest(out_dir: Path, step: str, cfg: dict[str, Any],
                   extra: dict[str, Any] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "step": step,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "config_source": cfg.get("_source") or {k: v.get("_source") for k, v in cfg.items()
                                                if isinstance(v, dict) and "_source" in v},
        "config_hash": config_hash(cfg),
        "packages": _versions(),
        "command": " ".join(sys.argv),
    }
    if extra:
        manifest.update(extra)
    path = out_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return path


def setup_logging(log_dir: Path, name: str) -> logging.Logger:
    """Log to console and to logs/<name>_<timestamp>.log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(log_dir / f"{name}_{stamp}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger
