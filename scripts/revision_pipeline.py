#!/usr/bin/env python
"""The revision pipeline, Phases 1–5 + analysis + independent verification + package (prereg v1.2).

Normally started by scripts/run_revision.sh (which checks gate a first). Re-running resumes.

    python scripts/revision_pipeline.py                  # run / resume
    python scripts/revision_pipeline.py --estimate-only  # print the wall-time estimate and exit
    python scripts/revision_pipeline.py --plan addendum  # addendum D1-D7 (prereg v1.3, tag paper-v1.1)

Environment: GPUS="4,5" (candidate GPUs; default all), GPUS_ALLOW_SHARED=1 (use the listed GPUs even
if another user's process is on them), TUAR_DIR=/path/to/tuar (optional TUAR step), MIN_FREE_GB.
"""

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegrel.config import PROJECT_ROOT  # noqa: E402
from eegrel.provenance import DirtyTreeError, require_clean_tree  # noqa: E402
from eegrel.revision.gpus import free_at_start  # noqa: E402
from eegrel.revision.jobs import DS, RESULTS  # noqa: E402
from eegrel.revision.pipeline import PipelineError, Runner  # noqa: E402
from eegrel.revision.plan import (  # noqa: E402
    ADD_STATE,
    E1_STATE,
    G1_STATE,
    REV_STATE,
    build_addendum_phases,
    build_e1_phases,
    build_g1_phases,
    build_phases,
)

PLANS = {  # plan -> (tag HEAD must carry, state dir, log sub-folder, progress file, package)
    "revision": ("paper-v1", REV_STATE, "revision", "revision_progress.md", "revision_package.tar.gz"),
    "addendum": ("paper-v1.1", ADD_STATE, "addendum", "addendum_progress.md", "addendum_package.tar.gz"),
    "e1": ("paper-v1.2", E1_STATE, "e1", "e1_progress.md", "e1_package.tar.gz"),
    "g1": ("paper-v1.3", G1_STATE, "g1", "g1_progress.md", "g1_package.tar.gz"),
}
TAG = "paper-v1"


def gate_a() -> str:
    try:
        g = require_clean_tree()
    except DirtyTreeError as exc:
        sys.exit(f"GATE a — {exc}")
    try:
        tagged = subprocess.run(
            ["git", "rev-list", "-n", "1", TAG], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except subprocess.CalledProcessError:
        sys.exit(f"GATE a — tag {TAG} does not exist in this repository")
    if tagged != g["commit"]:
        sys.exit(f"GATE a — HEAD {g['short']} is not the tagged commit {TAG} ({tagged[:7]})")
    return g["commit"]


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--max-jobs-per-gpu", type=int, default=int(os.environ.get("MAX_JOBS_PER_GPU", 3)))
    ap.add_argument("--max-cpu-jobs", type=int, default=int(os.environ.get("MAX_CPU_JOBS", 4)))
    ap.add_argument("--plan", choices=sorted(PLANS), default="revision")
    ap.add_argument("--no-gate-a", action="store_true", help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args()
    global TAG
    TAG, state_dir, log_sub, progress_name, package_name = PLANS[a.plan]
    # SIGTERM / SIGHUP (kill, SSH dropped outside tmux) -> same clean stop as Ctrl-C: running jobs are
    # terminated and marked pending, so a re-run never finds orphan jobs writing the same outputs.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)

    commit = "test" if a.no_gate_a else gate_a()
    runner = Runner(
        root=PROJECT_ROOT,
        state_dir=state_dir,
        log_dir=DS["paths"]["logs"] / log_sub,
        progress_path=RESULTS / progress_name,
        commit=commit,
        max_jobs_per_gpu=a.max_jobs_per_gpu,
        max_cpu_jobs=a.max_cpu_jobs,
        min_free_gb=float(os.environ.get("MIN_FREE_GB", 30)),
    )
    runner.phases = {
        "revision": build_phases,
        "addendum": build_addendum_phases,
        "e1": build_e1_phases,
        "g1": build_g1_phases,
    }[a.plan]()
    fake = os.environ.get("EEGREL_FAKE_GPUS", "")
    if fake and a.no_gate_a:  # local end-to-end test only
        from eegrel.revision.gpus import GPU

        runner.gpu_query = lambda: [GPU(int(i), f"fake-{i}", 0.0, 200000.0, []) for i in fake.split(",")]
        free = [int(i) for i in fake.split(",")]
    else:
        free = free_at_start()
    if os.environ.get("EEGREL_SMOKE") == "1":
        if not a.no_gate_a:
            print("REFUSED: EEGREL_SMOKE=1 is for the synthetic smoke test only (unset it)", flush=True)
            return 1
        print("WARNING: EEGREL_SMOKE=1 — shrunken smoke-test configs (never for real results)", flush=True)
    print(f"commit {commit[:7]} ({TAG}) · free GPUs now: {free or 'none'}", flush=True)
    print(runner.estimate_report(max(1, len(free))), flush=True)
    if a.estimate_only:
        return 0
    if not free:
        print(
            "No free GPU right now — the pipeline will wait for one (CPU phases run meanwhile).", flush=True
        )
    print(f"Progress: {runner.progress_path}\nJob logs: {runner.log_dir}", flush=True)
    try:
        runner.run()
    except PipelineError as exc:
        print("\n" + "=" * 78, file=sys.stderr)
        print(f"PIPELINE STOPPED — {exc}", file=sys.stderr)
        if exc.gate:
            print(f"Gate: {exc.gate}", file=sys.stderr)
        if exc.log:
            print(f"Log:  {exc.log}", file=sys.stderr)
        print(f"Progress file: {runner.progress_path}", file=sys.stderr)
        print(
            "Fix the cause, then run the same command again: finished jobs are not repeated.", file=sys.stderr
        )
        print("=" * 78, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume.", file=sys.stderr)
        return 130
    print(f"\nALL PHASES DONE. Package: {RESULTS / package_name} (+ .sha256)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
