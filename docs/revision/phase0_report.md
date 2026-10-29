# Phase 0 report — freeze and version

Date: 2026-10-29. Status: **complete except the final server equality check on v17** (one command,
see the end). Source tags as in the audit.

## Summary per item

| Item | Status | Evidence |
|---|---|---|
| 0.1 git; v15 committed as `audit-baseline` | done | commit `91a234e`, tag `audit-baseline` [VERIFIED-CODE] |
| 0.1 server patches replaced by committed code; server == commit | done at `a4494be`; recheck on v17 pending | see "Server equality" [VERIFIED-LOG/OUTPUT] |
| 0.2 splits copied, committed, SHA-256 in README | done | `configs/splits/subject_k5_seed42.json`, SHA-256 `9210724fe059d10c2f4435d3b1ed56cdbfdbad178dd612899f604d970d8c976e`, identical on server and in commit [VERIFIED-LOG/OUTPUT + local `sha256sum`] |
| 0.3 manifest records commit; training refuses a dirty tree | done | `src/eegrel/provenance.py`, `scripts/07_train.py` [VERIFIED-CODE] |
| 0.4 results snapshot committed; [UNKNOWN]s resolved | done | `audit/snapshots/snapshot_20261029T055342Z.{json,md}`; `docs/revision/phase0_resolved_unknowns.md` |
| 0.5 preregistration committed before Phases 2–4 | done (v1.0, awaiting confirmation) | `docs/preregistration.md`, commit `a4494be`, tag `prereg-v1.0` |

## Commits [VERIFIED-CODE]
```
<this commit> phase0: splits + results snapshot committed, unknowns resolved, env info without CUDA init
a4494be preregistration v1.0 for the audit revision (Phases 1-5)
392337e phase0: git provenance, clean-tree rule for training, results snapshot (step 16)
91a234e audit-baseline: code state of package v15 as audited (technical-audit-report.md)
```

## Server equality (0.1) [VERIFIED-LOG/OUTPUT]

v16 was unpacked over `~/eeg-reliability` on g07, together with its `.git` directory, and
`git config core.fileMode false` was set. Then:
```
$ git log --oneline | head -3
a4494be preregistration v1.0 for the audit revision (Phases 1-5)
392337e phase0: git provenance, clean-tree rule for training, results snapshot (step 16)
91a234e audit-baseline: code state of package v15 as audited (technical-audit-report.md)
$ git status --short
?? configs/splits/
?? environment.yml
$ CUDA_VISIBLE_DEVICES="" python -m pytest -q
110 passed, 7 warnings in 50.51s
```

- **No tracked file differs from `a4494be`.** The two in-place patches (false-alarm dtype fix and
  timeline UI) are therefore gone and replaced by the committed code.
- **Untracked items:**
  - `configs/splits/`: now committed (0.2).
  - `environment.yml`: an obsolete conda specification from the project start (Python 3.11, conda,
    `pip -e .[dev]`), not used by the venv on the server. It was moved out of the repository to
    `~/old_files/` and added to `.gitignore`. After the move, `git status --short` showed only
    `?? configs/splits/`.
- The 110 server tests include the torch-dependent ones: model shapes, end-to-end training, IG,
  and the long-context prediction alignment.

**Consequence.** The ctxtf_aug false-alarm analysis (step 11) was produced by the server's inline
patch, not by committed code. It is re-run from the committed code in Phase 1, together with all
re-scoring.

## Code changes [VERIFIED-CODE]

**`src/eegrel/provenance.py`:**
- `DirtyTreeError`.
- `git_state()`: full SHA; the dirty flag counts modified, staged and untracked (non-ignored) files.
- `require_clean_tree()`.
- `environment_info()`.
- `write_manifest` stores `git` and `environment`.

**`environment_info()` was revised in this commit.**
- **Why:** the snapshot run showed that querying cuDNN or devices through torch initialised CUDA on
  all six GPUs. On the shared server this risks the context-OOM failure seen on 2026-10-20.
- **Now:** it reads cuDNN and visible devices only if the process has already initialised CUDA
  (as at the end of training on a pinned GPU). GPU models and the driver come from `nvidia-smi`.

**`scripts/07_train.py`:**
- `require_clean_tree()` is called before anything else; the script exits with "REFUSING TO TRAIN"
  if the tree is dirty.
- The manifest stores `trained_from_commit`.

**`src/eegrel/snapshot.py`, `scripts/16_snapshot.py`, `make snapshot`:** described in
`phase0_resolved_unknowns.md`.

**Tests:** `tests/test_provenance.py` (5) and `tests/test_snapshot.py` (1).
- Local, no torch: 97 passed, 1 skipped.
- Server, v16: 110 passed.

## Resolved audit unknowns (0.4)
See `docs/revision/phase0_resolved_unknowns.md`:
- fold compositions with seizures and hours per part;
- window counts per class for validation and test, per fold and run;
- best epochs and epochs run;
- thresholds and grid-edge flags;
- pooled validation metrics;
- test window sensitivity and specificity;
- library versions at training time (torch 2.14.1, Python 3.13.13, numpy 2.5.4, scipy 1.18.1,
  pandas 3.0.6, mne 1.13.2);
- the current CUDA/cuDNN/driver build.

**New findings from these files:**
1. Test folds hold 1–6 subjects and 23.7–343.9 h; fold 0 is chb12 alone.
2. Validation subjects recur across folds (chb02 in three folds).
3. ctxtf best epochs: 2, 5, **1**, 5, 6.
4. Baseline and EEGNet thresholds sat at the old 0.95 grid top in 9/10 folds.
5. Validation event-F1 is higher than test event-F1 in 24/25 run-folds.

## Deviations
1. **`environment.yml` handling.** It was moved out of the repository rather than committed,
   because it misdescribes the actual environment (conda, Python 3.11).
2. **Commit direction.** Commits are made locally and the server only receives them (one-way flow).
   Data-derived files (split file, snapshot) are returned as files and committed locally. Their
   SHA-256 values were checked on both sides.
3. **Snapshot taken from a dirty tree.** The snapshot was produced while `configs/splits/` was
   untracked (`dirty=True` in the snapshot). It reads results only and does not depend on the
   untracked file except for hashing it, so this is harmless. The rule "no results from a dirty
   tree" applies to training and is enforced there.
4. **Preregistration addition.** `ctx_cnn_4s` was added to the 2 × 2 (preregistration §4).

## Remaining check (to close 0.1 on the final Phase 0 commit)
After unpacking v17 on the server:
```bash
cd ~/eeg-reliability && git log --oneline | head -1 && git status --short && echo "== end of status"
```
Expected: the new commit at the top, and **nothing** between the log line and `== end of status`.

## Closure — server equality verified on v17 [VERIFIED-LOG/OUTPUT, 2026-10-29]
```
$ git log --oneline | head -1 && git status --short && echo "== end of status"
2d7b1d9 phase0: splits + results snapshot committed, unknowns resolved, env info without CUDA init
== end of status
```
The server working tree equals commit `2d7b1d9` (tag `phase0-complete`), with no modified or untracked
files. **Phase 0 is complete.** Phase 1 does not start before supervisor confirmation of
`docs/preregistration.md`.
