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

TRACKED_PACKAGES = ["numpy", "scipy", "pandas", "mne", "torch", "fastapi", "edfio"]


class DirtyTreeError(RuntimeError):
    """Raised when a result-producing step is started from uncommitted code."""


def git_state(root: Path | None = None) -> dict[str, Any]:
    """{"commit": full sha | None, "short": ..., "dirty": bool | None, "dirty_files": [...]}.

    `dirty` counts modified, staged AND untracked (not ignored) files: a result must be
    reproducible from the commit alone.
    """
    root = Path(root or PROJECT_ROOT)
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.splitlines()
    except Exception:
        return {"commit": None, "short": None, "dirty": None, "dirty_files": []}
    files = [line[3:] for line in status if line.strip()]
    return {"commit": sha, "short": sha[:7], "dirty": bool(files), "dirty_files": files[:50]}


def _git_commit() -> str | None:
    g = git_state()
    if g["commit"] is None:
        return None
    return g["short"] + ("-dirty" if g["dirty"] else "")


def require_clean_tree(root: Path | None = None) -> dict[str, Any]:
    """Refuse to produce results from code that is not exactly a commit (preregistration rule)."""
    g = git_state(root)
    if g["commit"] is None:
        raise DirtyTreeError("not a git repository (or git not installed): results must come from a commit")
    if g["dirty"]:
        shown = "\n  ".join(g["dirty_files"])
        raise DirtyTreeError(f"working tree differs from commit {g['short']} — commit or remove:\n  {shown}")
    return g


def environment_info() -> dict[str, Any]:
    """Torch / CUDA / cuDNN / GPU / driver versions (empty fields when unavailable).

    Never initialises CUDA itself (a context on another user's full GPU fails with OOM):
    cuDNN and the visible devices are only read when this process already uses CUDA
    (e.g. at the end of training); GPU models and the driver come from nvidia-smi.
    """
    env: dict[str, Any] = {}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_initialized():
            env["cudnn"] = torch.backends.cudnn.version()
            env["gpus_visible"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=10)
        out = res.stdout.strip().splitlines()
        rows = [[c.strip() for c in line.split(",")] for line in out if line.strip()]
        env["nvidia_driver"] = rows[0][1] if rows else None
        env["gpus_installed"] = [r[0] for r in rows]
    except Exception:
        env["nvidia_driver"] = None
    return env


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
        "git": {k: v for k, v in git_state().items() if k != "dirty_files"},
        "environment": environment_info(),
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
