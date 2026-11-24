#!/usr/bin/env bash
# =============================================================================
# G1 Siena with corrected annotations (preregistration v1.5, §11b): POST HOC sensitivity analysis.
#
#   bash scripts/run_g1.sh                 # run / resume (CPU only, about 2 h)
#   bash scripts/run_g1.sh --estimate-only
#
# Reads the saved Siena predictions (results/revision/siena/pred) and the frozen paper-v1 outputs
# (gate h); never rewrites them. Writes results/revision/siena_g1/ and
# results/g1_package.tar.gz (+ .sha256).
#
# Gate a (checked here): clean working tree, HEAD == tag paper-v1.3, tests pass.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p logs/g1 results
unset EEGREL_SMOKE EEGREL_FAKE_GPUS          # test-only switches can never reach a real run

stop() { echo; echo "=============================================================================="; \
         echo "G1 NOT STARTED — GATE a: $1"; echo "=============================================================================="; exit 1; }

dirty=$(git status --porcelain --untracked-files=all)
[ -z "$dirty" ] || stop "the working tree is not clean:
$dirty"
tag_commit=$(git rev-list -n 1 paper-v1.3 2>/dev/null) || stop "tag paper-v1.3 not found"
head=$(git rev-parse HEAD)
[ "$tag_commit" = "$head" ] || stop "HEAD ${head:0:7} is not the tagged commit paper-v1.3 (${tag_commit:0:7})"
echo "gate a: tree clean, HEAD = paper-v1.3 = ${head:0:7}"
[ -f results/revision_package.tar.gz ] || stop "results/revision_package.tar.gz (paper-v1) not found"

if [ "${1:-}" != "--estimate-only" ]; then
  echo "gate a: running the test suite (CPU only) ..."
  if ! CUDA_VISIBLE_DEVICES="" python -m pytest -q -x > logs/g1/tests_at_start.log 2>&1; then
    tail -n 30 logs/g1/tests_at_start.log
    stop "tests failed — see logs/g1/tests_at_start.log"
  fi
  tail -n 1 logs/g1/tests_at_start.log
fi

python scripts/revision_pipeline.py --plan g1 "$@"
