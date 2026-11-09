# ADR 0010 — One unattended, resumable revision pipeline

Date: 2026-11-06 · Status: accepted · Evidence: supervisor change of plan; prereg v1.2 (B1–B5)

## Context
- The supervisor asked for phases 1–6 to be run in one package, with automatic gates and one final review
  instead of a stop after each phase (prereg amendment B5).
- B1–B3 increase the work a lot: stress tests and IG on all 3 seeds, ctxtf_16s/30s as required runs,
  and Siena stress tests for all models and seeds. That is ≈ 1000 jobs over several days on 2 GPUs.
- g07 is shared: GPUs 0–3 are often busy with other users, and VPN/SSH sessions drop.

## Decision
1. **One entry point**, `scripts/run_revision.sh`. It runs gate a (clean tree, HEAD = `paper-v1`, tests
   pass), then `scripts/revision_pipeline.py`, which runs the phases built in `eegrel.revision.plan`.
   Each job is one call of `scripts/revision_job.py <step> …` or `scripts/07_train.py`. Each call is
   a separate process, so a crash affects one job only.
2. **Phases are barriers.** A phase starts only when the one before it is complete. The common
   threshold grid (prereg §3) is chosen once over all 41 runs, after training ends. Phase 1 re-thresholds
   only the 5 legacy runs, on their own.
3. **GPU use.** GPUs are read from `nvidia-smi` before each launch. A GPU is used only if no foreign
   process is on it and its free memory covers the job estimate plus a margin. Each job is pinned with
   `CUDA_VISIBLE_DEVICES`; CPU jobs get an empty value, so no job opens a CUDA context on a busy GPU.
   Up to 3 jobs share one free GPU.
4. **Resume.** Done-markers record the commit. A marker from another commit does not count. Training
   resumes per fold, because each fold is its own job.
5. **Gates.**
   - These stop the run: a, b, c, e, f, g. Gate f is enforced inside `siena.preprocess_siena`
     (`assert_models_frozen`), not only by job order.
   - Gate d is a flag in the progress file only.
   - When a gate fires, running jobs finish, then the pipeline stops and prints the failing job and its log.
6. **Verification.**
   - `scripts/verify_independent.py` re-implements smoothing, event merging, any-overlap matching,
     AUROC (mid-ranks) and the signed-rank test with numpy only.
   - It recomputes C1/C3 on CHB-MIT and Siena from the saved predictions.
   - It fails on a window-metric difference > 1e-6 or on any event-count mismatch.
7. **Smoke mode** (`EEGREL_SMOKE=1`: tiny models, 2 epochs) is used only by
   `scripts/dev/smoke_revision.py` on synthetic data. `run_revision.sh` unsets it.

8. **Stopping cleanly.** Ctrl-C, SIGTERM and SIGHUP (an SSH drop outside tmux) all stop the run the same
   way: running jobs are terminated and marked pending. A re-run never finds orphan jobs writing the same
   outputs. A job killed by a signal (e.g. out of memory, exit −9) is reported as such.
9. **Implementation clarifications found by the end-to-end smoke test (no change to any preregistered rule):**
   - IG runs in chunks whose size scales with the input length (128 windows for 4 s, ≈ 8 for 60 s).
     IG is computed per window with the model in eval mode, so chunking gives the same numbers (tested).
     It keeps the GPU memory of the 60 s context models within one shared A6000.
   - If no calibration window has |ΔF| ≥ 0.1, the completeness criterion (prereg §9) is undefined, and
     more steps cannot change that. The first rung (32 steps) is kept and the case is recorded as
     `criterion_undefined` in `ig_steps.json`; it is reported, not hidden.
   - An optional job (the early Siena download) that is short of disk is skipped with a flag; the required
     download in Phase 4 still applies gate g.

## Consequences
- One run gives a package with every number, all from one tagged commit.
- A gate stop needs a person: fix the cause, or record an amendment, then re-run the same command.
  Finished jobs are not repeated.
- Smoke mode and the fake-GPU switch exist in the code. Gate a and `run_revision.sh` stop them from
  affecting a real run.

## Addendum (2026-11-09, prereg v1.3 §11a)
After reading the `paper-v1` results, the supervisor asked for checks (D1–D7). They run as a second
plan of the same runner (`scripts/run_addendum.sh`, `--plan addendum`) from tag `paper-v1.1`, with
their own state, logs, progress file and package. The `paper-v1` outputs are inputs only: gate h
compares every file the addendum reads with the returned package (byte-identical, or SHA-256 equal
to `artefacts_sha256.csv` for large files), so a paper number can always be traced to either
`paper-v1` or `paper-v1.1`. Gate i stops the addendum if the legacy checkpoints do not reproduce
their legacy predictions with the current inference code.

