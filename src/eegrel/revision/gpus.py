"""Free-GPU detection on a shared server, without ever opening a CUDA context (pure nvidia-smi).

A GPU is usable for a new job if
  * it is in the candidate list (env GPUS="4,5" overrides; default: all GPUs),
  * it runs no compute process of another user — i.e. every listed compute PID belongs to this
    pipeline (env GPUS_ALLOW_SHARED=1 relaxes this for GPUs named in GPUS),
  * its free memory ≥ the job's need + a safety margin, and
  * it runs fewer than `max_jobs` of our jobs.
If nvidia-smi does not report PIDs (containers, permissions), memory used by others is estimated as
used − (our reservations) and must stay below `foreign_mb`.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

MARGIN_MB = 2048
FOREIGN_MB = 1024


@dataclass
class GPU:
    index: int
    uuid: str
    used_mb: float
    total_mb: float
    pids: list[int] | None = field(default=None)  # None = nvidia-smi did not report processes

    @property
    def free_mb(self) -> float:
        return self.total_mb - self.used_mb


def _run(args: list[str]) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=30).stdout


def parse_gpus(gpu_csv: str, apps_csv: str | None) -> list[GPU]:
    gpus, by_uuid = [], {}
    for line in gpu_csv.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        g = GPU(
            int(parts[0]), parts[1], float(parts[2]), float(parts[3]), [] if apps_csv is not None else None
        )
        gpus.append(g)
        by_uuid[g.uuid] = g
    if apps_csv is not None:
        for line in apps_csv.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2 or parts[0] not in by_uuid:
                continue
            try:
                by_uuid[parts[0]].pids.append(int(parts[1]))
            except ValueError:  # "[N/A]": PIDs hidden -> fall back to memory rule
                by_uuid[parts[0]].pids = None
    return gpus


def query_gpus() -> list[GPU]:
    """Current state of every GPU; [] if nvidia-smi is unavailable."""
    try:
        g = _run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"]
        )
    except Exception:
        return []
    try:
        a = _run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]
        )
    except Exception:
        a = None
    return parse_gpus(g, a)


def candidate_list(env: dict | None = None) -> list[int] | None:
    v = (env if env is not None else os.environ).get("GPUS", "").replace(" ", ",").strip(",")
    return [int(x) for x in v.split(",") if x != ""] or None


def usable(
    gpus: list[GPU],
    own_pids: set[int],
    own_jobs: dict[int, int],
    own_reserved_mb: dict[int, float],
    need_mb: float,
    max_jobs: int,
    candidates: list[int] | None = None,
    allow_shared: bool = False,
) -> list[int]:
    """Indices of GPUs that can take one more job of `need_mb`, least loaded (by our jobs) first."""
    ok = []
    for g in gpus:
        if candidates is not None and g.index not in candidates:
            continue
        if own_jobs.get(g.index, 0) >= max_jobs:
            continue
        if g.pids is not None:
            foreign = [p for p in g.pids if p not in own_pids]
            if foreign and not (allow_shared and candidates is not None):
                continue
        elif g.used_mb - own_reserved_mb.get(g.index, 0.0) > FOREIGN_MB and not (allow_shared and candidates):
            continue
        if g.free_mb < need_mb + MARGIN_MB:
            continue
        ok.append(g.index)
    return sorted(ok, key=lambda i: (own_jobs.get(i, 0), i))


def free_at_start(env: dict | None = None) -> list[int]:
    """GPUs usable right now by a fresh pipeline (no own jobs yet) — for the start-up estimate."""
    env = env if env is not None else os.environ
    return usable(
        query_gpus(), set(), {}, {}, 0.0, 1, candidate_list(env), env.get("GPUS_ALLOW_SHARED") == "1"
    )
