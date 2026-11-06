#!/usr/bin/env bash
# =============================================================================
# One command for the whole audit revision (preregistration v1.2, §10a).
#
#   bash scripts/run_revision.sh                 # run / resume (inside tmux, see README)
#   bash scripts/run_revision.sh --estimate-only # wall-time estimate only
#
# Optional environment:
#   GPUS=4,5              candidate GPUs (default: every GPU without other users' processes)
#   GPUS_ALLOW_SHARED=1   also use the GPUs listed in GPUS when another user's process is on them
#   TUAR_DIR=/path        local TUH EEG Artifact Corpus -> real-muscle-artefact step (else skipped)
#   MIN_FREE_GB=30        disk margin (gate g)
#   MAX_JOBS_PER_GPU=3    MAX_CPU_JOBS=4
#
# Gate a (checked here, before anything else): clean working tree, HEAD == tag paper-v1, tests pass.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p logs/revision results
unset EEGREL_SMOKE EEGREL_FAKE_GPUS          # test-only switches can never reach a real run

# official SzCORE scoring package (prereg §5); installed once if missing, version pinned
python -c "import timescoring" 2>/dev/null || pip install -q "timescoring==0.0.7" || \
  echo "WARNING: could not install timescoring — SzCORE scores will be recorded as skipped"

stop() { echo; echo "=============================================================================="; \
         echo "PIPELINE NOT STARTED — GATE a: $1"; echo "=============================================================================="; exit 1; }

dirty=$(git status --porcelain --untracked-files=all)
[ -z "$dirty" ] || stop "the working tree is not clean:
$dirty"
tag_commit=$(git rev-list -n 1 paper-v1 2>/dev/null) || stop "tag paper-v1 not found"
head=$(git rev-parse HEAD)
[ "$tag_commit" = "$head" ] || stop "HEAD ${head:0:7} is not the tagged commit paper-v1 (${tag_commit:0:7})"
echo "gate a: tree clean, HEAD = paper-v1 = ${head:0:7}"

if [ "${1:-}" != "--estimate-only" ]; then
  echo "gate a: running the test suite (CPU only) ..."
  if ! CUDA_VISIBLE_DEVICES="" python -m pytest -q -x > logs/revision/tests_at_start.log 2>&1; then
    tail -n 30 logs/revision/tests_at_start.log
    stop "tests failed — see logs/revision/tests_at_start.log"
  fi
  tail -n 1 logs/revision/tests_at_start.log
fi

python scripts/revision_pipeline.py "$@"
