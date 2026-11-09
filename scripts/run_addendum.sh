#!/usr/bin/env bash
# =============================================================================
# Post-run addendum D1-D7 (preregistration v1.3, §11a): checks of the frozen paper-v1 results.
#
#   bash scripts/run_addendum.sh                 # run / resume (inside tmux)
#   bash scripts/run_addendum.sh --estimate-only # wall-time estimate only
#
# Reads the paper-v1 outputs (results/revision/, results/runs/) and the returned package
# results/revision_package.tar.gz; never rewrites them. Writes results/revision/addendum/ and
# results/addendum_package.tar.gz (+ .sha256).
#
# Optional environment: GPUS=4,5   GPUS_ALLOW_SHARED=1   MIN_FREE_GB=30   MAX_JOBS_PER_GPU=3
# Gate a (checked here): clean working tree, HEAD == tag paper-v1.1, tests pass.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p logs/addendum results
unset EEGREL_SMOKE EEGREL_FAKE_GPUS          # test-only switches can never reach a real run

stop() { echo; echo "=============================================================================="; \
         echo "ADDENDUM NOT STARTED — GATE a: $1"; echo "=============================================================================="; exit 1; }

dirty=$(git status --porcelain --untracked-files=all)
[ -z "$dirty" ] || stop "the working tree is not clean:
$dirty"
tag_commit=$(git rev-list -n 1 paper-v1.1 2>/dev/null) || stop "tag paper-v1.1 not found"
head=$(git rev-parse HEAD)
[ "$tag_commit" = "$head" ] || stop "HEAD ${head:0:7} is not the tagged commit paper-v1.1 (${tag_commit:0:7})"
echo "gate a: tree clean, HEAD = paper-v1.1 = ${head:0:7}"
[ -f results/revision_package.tar.gz ] || stop "results/revision_package.tar.gz (paper-v1) not found"

if [ "${1:-}" != "--estimate-only" ]; then
  echo "gate a: running the test suite (CPU only) ..."
  if ! CUDA_VISIBLE_DEVICES="" python -m pytest -q -x > logs/addendum/tests_at_start.log 2>&1; then
    tail -n 30 logs/addendum/tests_at_start.log
    stop "tests failed — see logs/addendum/tests_at_start.log"
  fi
  tail -n 1 logs/addendum/tests_at_start.log
fi

python scripts/revision_pipeline.py --plan addendum "$@"
