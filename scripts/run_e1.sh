#!/usr/bin/env bash
# =============================================================================
# E1 replicate agreement (preregistration v1.4, §11a): POST HOC, descriptive, supports no claim.
#
#   bash scripts/run_e1.sh                 # run / resume (minutes, CPU only)
#   bash scripts/run_e1.sh --estimate-only
#
# Reads the frozen paper-v1 outputs (results/revision/rescore, results/runs/*/predictions_test.npz)
# and paper-v1.1 outputs (results/revision/addendum/d4, replicate predictions), checked against the
# two returned packages (gate h). Writes results/revision/addendum/e1/ and
# results/e1_package.tar.gz (+ .sha256).
#
# Gate a (checked here): clean working tree, HEAD == tag paper-v1.2, tests pass.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p logs/e1 results
unset EEGREL_SMOKE EEGREL_FAKE_GPUS          # test-only switches can never reach a real run

stop() { echo; echo "=============================================================================="; \
         echo "E1 NOT STARTED — GATE a: $1"; echo "=============================================================================="; exit 1; }

dirty=$(git status --porcelain --untracked-files=all)
[ -z "$dirty" ] || stop "the working tree is not clean:
$dirty"
tag_commit=$(git rev-list -n 1 paper-v1.2 2>/dev/null) || stop "tag paper-v1.2 not found"
head=$(git rev-parse HEAD)
[ "$tag_commit" = "$head" ] || stop "HEAD ${head:0:7} is not the tagged commit paper-v1.2 (${tag_commit:0:7})"
echo "gate a: tree clean, HEAD = paper-v1.2 = ${head:0:7}"
[ -f results/revision_package.tar.gz ] || stop "results/revision_package.tar.gz (paper-v1) not found"
[ -f results/addendum_package.tar.gz ] || stop "results/addendum_package.tar.gz (paper-v1.1) not found"

if [ "${1:-}" != "--estimate-only" ]; then
  echo "gate a: running the test suite (CPU only) ..."
  if ! CUDA_VISIBLE_DEVICES="" python -m pytest -q -x > logs/e1/tests_at_start.log 2>&1; then
    tail -n 30 logs/e1/tests_at_start.log
    stop "tests failed — see logs/e1/tests_at_start.log"
  fi
  tail -n 1 logs/e1/tests_at_start.log
fi

python scripts/revision_pipeline.py --plan e1 "$@"
