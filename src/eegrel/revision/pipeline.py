"""Unattended job runner for the revision pipeline (prereg §10a).

* Phases run in order; inside a phase, jobs run in parallel: GPU jobs on free GPUs only (see
  `gpus.py`, one physical GPU per process via CUDA_VISIBLE_DEVICES), CPU jobs with CUDA hidden.
* Every finished job writes a done-marker (with the commit it ran at). A re-run skips jobs whose
  marker exists for the CURRENT commit, so the pipeline resumes from the failed step — also at
  fold level, because every training fold is its own job.
* On a failed job no new job is started; running jobs are allowed to finish (their results are
  kept), then the runner stops with the job, the gate it hit and the path of its log.
* `results/revision_progress.md` is rewritten after every job: phase, job, status, elapsed time,
  estimated remaining time (learned from finished jobs of the same kind) and flags.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .gpus import GPU, candidate_list, query_gpus, usable

GATES = [  # (pattern in the job log, gate)
    (r"GridBoundaryError", "b — threshold still at a grid boundary after the preregistered extension"),
    (
        r"NonFiniteLossError|MissingOutputError|produced no predictions|missing predictions",
        "c — NaN/inf loss, a fold without predictions, or a missing checkpoint",
    ),
    (r"gate e:", "e — more than half of the Siena recordings excluded by the montage rule"),
    (r"gate f:", "f — Siena signals requested before all Phase 2–3 checkpoints exist"),
    (r"DiskSpaceError", "g — free disk space below the safe margin"),
    (r"REFUSING TO TRAIN", "a — working tree is not clean"),
    (r"VerificationError", "independent verification failed"),
    (r"FrozenOutputError|gate h:", "h — a frozen paper-v1 output differs from the returned package"),
    (r"ReproductionError|gate i:", "i — legacy checkpoints do not reproduce their legacy predictions"),
]


class PipelineError(RuntimeError):
    def __init__(self, msg: str, job: str | None = None, log: Path | None = None, gate: str | None = None):
        super().__init__(msg)
        self.job, self.log, self.gate = job, log, gate


class DiskSpaceError(RuntimeError):
    """Gate g."""


@dataclass
class Job:
    id: str
    phase: str
    cmd: list[str]
    gpu: bool = False
    need_mb: float = 0.0
    est_min: float = 1.0
    kind: str = ""
    outputs_ok: Callable[[], bool] | None = None
    disk_gb: float = 0.0
    optional: bool = False
    skip_if: Callable[[], str | None] | None = None  # returns a reason to skip (e.g. TUAR_DIR unset)

    @property
    def safe_id(self) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "__", self.id)


@dataclass
class _Running:
    job: Job
    proc: subprocess.Popen
    gpu: int | None
    t0: float
    log: Path


@dataclass
class Runner:
    root: Path
    state_dir: Path
    log_dir: Path
    progress_path: Path
    commit: str
    max_jobs_per_gpu: int = 3
    max_cpu_jobs: int = 4
    poll_s: float = 10.0
    min_free_gb: float = 30.0
    gpu_query: Callable[[], list[GPU]] = query_gpus
    env: dict = field(default_factory=lambda: dict(os.environ))
    phases: list[tuple[str, str, list[Job]]] = field(default_factory=list)  # (phase, title, jobs)

    def __post_init__(self):
        for d in (self.state_dir / "markers", self.state_dir / "flags", self.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.t_start = time.time()
        self.history: list[dict] = []
        self.durations: dict[str, list[float]] = {}
        self.status: dict[str, str] = {}
        self.failure: dict | None = None
        self.capacity_gpu = 1
        self.waiting_since: float | None = None
        self.candidates = candidate_list(self.env)
        self.allow_shared = self.env.get("GPUS_ALLOW_SHARED") == "1"

    # ------------------------------------------------------------------ markers
    def marker(self, job: Job) -> Path:
        return self.state_dir / "markers" / f"{job.safe_id}.done"

    def is_done(self, job: Job) -> bool:
        m = self.marker(job)
        if not m.exists():
            return False
        try:
            return json.loads(m.read_text()).get("commit") == self.commit
        except json.JSONDecodeError:
            return False

    def _mark(self, job: Job, elapsed: float, note: str = "") -> None:
        self.marker(job).write_text(
            json.dumps(
                {
                    "job": job.id,
                    "commit": self.commit,
                    "elapsed_s": elapsed,
                    "finished_utc": _now(),
                    "note": note,
                }
            )
        )

    # ------------------------------------------------------------------ estimates
    def est(self, job: Job) -> float:
        d = self.durations.get(job.kind or job.id)
        return (sum(d) / len(d)) / 60 if d else job.est_min

    def remaining_minutes(self) -> float:
        total = 0.0
        for _, _, jobs in self.phases:
            g = [self.est(j) for j in jobs if self.status.get(j.id) in (None, "pending", "running") and j.gpu]
            c = [
                self.est(j)
                for j in jobs
                if self.status.get(j.id) in (None, "pending", "running") and not j.gpu
            ]
            total += sum(g) / max(1, self.capacity_gpu) + sum(c) / max(1, self.max_cpu_jobs)
        return total

    def estimate_report(self, n_gpus: int) -> str:
        cap = max(1, n_gpus * self.max_jobs_per_gpu)
        self.capacity_gpu = cap  # until the first scheduling pass measures it
        lines = [
            f"Estimated wall time with {n_gpus} free GPU(s) × {self.max_jobs_per_gpu} jobs each "
            f"(estimates from Phase 0 App. B; refined while running):"
        ]
        tot = 0.0
        for ph, title, jobs in self.phases:
            todo = [j for j in jobs if not self.is_done(j)]
            m = (
                sum(j.est_min for j in todo if j.gpu) / cap
                + sum(j.est_min for j in todo if not j.gpu) / self.max_cpu_jobs
            )
            tot += m
            lines.append(f"  phase {ph:<4} {title:<58} {len(todo):>4} jobs  ≈ {_hm(m)}")
        lines.append(f"  TOTAL ≈ {_hm(tot)}  (≈ {tot / 60 / 24:.1f} days)")
        return "\n".join(lines)

    # ------------------------------------------------------------------ progress file
    def flags(self) -> list[str]:
        out = []
        for f in sorted((self.state_dir / "flags").glob("*.json")):
            try:
                out.append(json.loads(f.read_text()).get("message", f.name))
            except json.JSONDecodeError:
                out.append(f.name)
        return out

    def write_progress(self, current_phase: str = "", note: str = "") -> None:
        el = (time.time() - self.t_start) / 60
        lines = [
            "# Revision pipeline — progress",
            "",
            f"- commit: `{self.commit}`  ·  updated: {_now()}  ·  elapsed: {_hm(el)}  ·  "
            f"estimated remaining: **{_hm(self.remaining_minutes())}**",
            f"- GPUs considered: {self.candidates or 'all'}; jobs per GPU ≤ {self.max_jobs_per_gpu}; "
            f"CPU jobs ≤ {self.max_cpu_jobs}; current phase: **{current_phase or '—'}**",
        ]
        if self.waiting_since:
            lines.append(f"- waiting for a free GPU since {_hm((time.time() - self.waiting_since) / 60)}")
        if note:
            lines.append(f"- {note}")
        if self.failure:
            f = self.failure
            lines += [
                "",
                "## STOPPED",
                "",
                f"- job: `{f['job']}`",
                f"- gate: {f.get('gate') or 'job failed'}",
                f"- exit code: {f.get('code')}",
                f"- log: `{f.get('log')}`",
                "",
                "```",
                f.get("tail", ""),
                "```",
            ]
        fl = self.flags()
        lines += ["", "## Flags", ""] + ([f"- ⚠ {x}" for x in fl] or ["- none"])
        lines += [
            "",
            "## Phases",
            "",
            "| phase | title | done | running | failed | pending | total |",
            "|---|---|---|---|---|---|---|",
        ]
        for ph, title, jobs in self.phases:
            st = [self.status.get(j.id, "pending") for j in jobs]
            lines.append(
                f"| {ph} | {title} | {st.count('done') + st.count('skipped')} | {st.count('running')} | "
                f"{st.count('failed')} | {st.count('pending')} | {len(jobs)} |"
            )
        lines += [
            "",
            "## Recent jobs",
            "",
            "| finished (UTC) | phase | job | status | elapsed | GPU |",
            "|---|---|---|---|---|---|",
        ]
        for h in self.history[-40:][::-1]:
            lines.append(
                f"| {h['t']} | {h['phase']} | `{h['job']}` | {h['status']} | {_hm(h['min'])} | "
                f"{'' if h['gpu'] is None else h['gpu']} |"
            )
        tmp = self.progress_path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.progress_path)

    # ------------------------------------------------------------------ running
    def _launch(self, job: Job, gpu: int | None) -> _Running:
        log = self.log_dir / f"{job.safe_id}.log"
        env = dict(self.env)
        cmd = list(job.cmd)
        if gpu is None:
            env["CUDA_VISIBLE_DEVICES"] = ""  # CPU jobs never touch a GPU
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cmd += ["--gpu", str(gpu)]
        fh = open(log, "w")  # noqa: SIM115 - handed to the child, closed when it ends
        fh.write(f"# {_now()}  commit {self.commit}  gpu {gpu}\n# {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(
            cmd, cwd=self.root, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True
        )
        fh.close()
        self.status[job.id] = "running"
        return _Running(job, proc, gpu, time.time(), log)

    def _gate_for(self, log: Path) -> str | None:
        try:
            text = log.read_text(errors="replace")[-20000:]
        except OSError:
            return None
        for pat, gate in GATES:
            if re.search(pat, text):
                return gate
        return None

    def _finish(self, r: _Running, code: int | str | None) -> bool:
        el = time.time() - r.t0
        ok = code == 0
        if ok and r.job.outputs_ok is not None and not r.job.outputs_ok():
            ok, code = False, "outputs missing"
            with open(r.log, "a") as fh:
                fh.write("\nMissingOutputError: the job exited 0 but its expected outputs are missing\n")
        if ok:
            self._mark(r.job, el)
            self.durations.setdefault(r.job.kind or r.job.id, []).append(el)
            self.status[r.job.id] = "done"
        elif r.job.optional:
            self.status[r.job.id] = "skipped"
            (self.state_dir / "flags" / f"{r.job.safe_id}.json").write_text(
                json.dumps(
                    {"message": f"optional job {r.job.id} failed (exit {code}) — skipped; see {r.log}"}
                )
            )
        else:
            self.status[r.job.id] = "failed"
            tail = "\n".join(r.log.read_text(errors="replace").splitlines()[-25:]) if r.log.exists() else ""
            self.failure = {
                "job": r.job.id,
                "code": code,
                "log": str(r.log),
                "gate": (
                    f"killed by signal {-code} (9 = probably out of memory)"
                    if isinstance(code, int) and code < 0
                    else self._gate_for(r.log)
                ),
                "tail": tail,
            }
        self.history.append(
            {
                "t": _now(),
                "phase": r.job.phase,
                "job": r.job.id,
                "status": self.status[r.job.id],
                "min": el / 60,
                "gpu": r.gpu,
            }
        )
        return ok or r.job.optional

    def check_disk(self, job: Job) -> None:
        if job.disk_gb <= 0:
            return
        free = shutil.disk_usage(self.root).free / 1e9
        if free < self.min_free_gb + job.disk_gb:
            raise DiskSpaceError(
                f"DiskSpaceError: {free:.0f} GB free < margin {self.min_free_gb:.0f} GB + "
                f"{job.disk_gb:.0f} GB expected for {job.id}"
            )

    def _disk_ok(self, job: Job) -> bool:
        """Gate g. A required job raises DiskSpaceError (stop); an optional one is skipped with a flag."""
        try:
            self.check_disk(job)
            return True
        except DiskSpaceError as exc:
            if not job.optional:
                raise
            self.status[job.id] = "skipped"
            (self.state_dir / "flags" / f"{job.safe_id}.json").write_text(
                json.dumps({"message": f"optional job {job.id} skipped: {exc}"})
            )
            return False

    def run(self) -> None:
        for _ph, _title, jobs in self.phases:
            for j in jobs:
                if self.is_done(j):
                    self.status[j.id] = "done"
        self.write_progress()
        for ph, title, jobs in self.phases:
            self._run_phase(ph, title, jobs)

    def _run_phase(self, ph: str, title: str, jobs: list[Job]) -> None:
        pending = [j for j in jobs if self.status.get(j.id) != "done"]
        for j in list(pending):
            reason = j.skip_if() if j.skip_if else None
            if reason:
                self.status[j.id] = "skipped"
                self._mark(j, 0.0, f"skipped: {reason}")
                (self.state_dir / "flags" / f"{j.safe_id}.json").write_text(
                    json.dumps({"message": f"{j.id} skipped — {reason}"})
                )
                pending.remove(j)
        running: list[_Running] = []
        stopping = False
        self.write_progress(ph)
        try:
            while pending or running:
                for r in list(running):
                    code = r.proc.poll()
                    if code is None:
                        continue
                    running.remove(r)
                    if not self._finish(r, code):
                        stopping = True
                    self.write_progress(ph, "stopping after the running jobs finish" if stopping else "")
                if stopping:
                    if not running:
                        break
                    time.sleep(self.poll_s)
                    continue
                launched = self._launch_ready(pending, running)
                if not launched:
                    time.sleep(self.poll_s)
        except KeyboardInterrupt:
            for r in running:
                _kill(r.proc)
                self.status[r.job.id] = "pending"
            self.write_progress(ph, "interrupted by the user — re-run the same command to resume")
            raise
        except DiskSpaceError as exc:
            self.failure = {
                "job": "(before launch)",
                "code": None,
                "log": "",
                "gate": self._gate_for_text(str(exc)),
                "tail": str(exc),
            }
            for r in running:
                r.proc.wait()
                self._finish(r, r.proc.returncode)
        self.write_progress(ph)
        if self.failure:
            f = self.failure
            raise PipelineError(
                f"phase {ph}: job {f['job']} failed",
                f["job"],
                Path(f["log"]) if f["log"] else None,
                f.get("gate"),
            )

    def _gate_for_text(self, text: str) -> str | None:
        for pat, gate in GATES:
            if re.search(pat, text):
                return gate
        return None

    def _launch_ready(self, pending: list[Job], running: list[_Running]) -> bool:
        launched = False
        n_cpu = sum(1 for r in running if r.gpu is None)
        for j in [j for j in pending if not j.gpu]:
            if n_cpu >= self.max_cpu_jobs:
                break
            if not self._disk_ok(j):
                pending.remove(j)
                continue
            running.append(self._launch(j, None))
            pending.remove(j)
            n_cpu += 1
            launched = True
        gpu_jobs = [j for j in pending if j.gpu]
        if gpu_jobs:
            gpus = self.gpu_query()
            own_pids = {r.proc.pid for r in running}
            own_jobs, reserved = {}, {}
            for r in running:
                if r.gpu is not None:
                    own_jobs[r.gpu] = own_jobs.get(r.gpu, 0) + 1
                    reserved[r.gpu] = reserved.get(r.gpu, 0.0) + r.job.need_mb
            usable_now = usable(
                gpus,
                own_pids,
                own_jobs,
                reserved,
                0.0,
                self.max_jobs_per_gpu,
                self.candidates,
                self.allow_shared,
            )
            hosting = set(own_jobs)
            self.capacity_gpu = max(1, len(set(usable_now) | hosting) * self.max_jobs_per_gpu)
            for j in gpu_jobs:
                ok = usable(
                    gpus,
                    own_pids,
                    own_jobs,
                    reserved,
                    j.need_mb,
                    self.max_jobs_per_gpu,
                    self.candidates,
                    self.allow_shared,
                )
                if not ok:
                    continue
                if not self._disk_ok(j):
                    pending.remove(j)
                    continue
                g = ok[0]
                r = self._launch(j, g)
                running.append(r)
                pending.remove(j)
                own_pids.add(r.proc.pid)
                own_jobs[g] = own_jobs.get(g, 0) + 1
                reserved[g] = reserved.get(g, 0.0) + j.need_mb
                for x in gpus:  # book the memory until nvidia-smi sees the process
                    if x.index == g:
                        x.used_mb += j.need_mb
                        if x.pids is not None:
                            x.pids.append(r.proc.pid)
                launched = True
            stuck = [j for j in pending if j.gpu] and not any(r.gpu is not None for r in running)
            self.waiting_since = (self.waiting_since or time.time()) if stuck else None
        return launched


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, signal.SIGKILL)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _hm(minutes: float) -> str:
    m = int(round(minutes))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"
