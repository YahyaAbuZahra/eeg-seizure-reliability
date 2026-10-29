#!/usr/bin/env bash
# Run ON THE SERVER after a new version has been unpacked (deploy.ps1 does this for you):
# installs the web dependencies, runs the tests, restarts the reliability lab.
#   bash scripts/update_server.sh [GPU]        (default GPU 5)
set -euo pipefail
GPU=${1:-5}
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs

echo "== installing web dependencies (quiet) =="
pip install -q fastapi uvicorn httpx

echo "== running tests =="
# tests run on the CPU only: other users may have filled the GPUs (a CUDA context alone can fail then)
if ! CUDA_VISIBLE_DEVICES="" pytest -q -x > logs/last_tests.log 2>&1; then
  tail -30 logs/last_tests.log
  echo "TESTS FAILED - the lab was NOT restarted. Send logs/last_tests.log."
  exit 1
fi
tail -1 logs/last_tests.log

echo "== restarting the lab on GPU ${GPU} =="
pkill -f "scripts/14_app.py" || true
sleep 1
setsid nohup python scripts/14_app.py --gpu "${GPU}" > logs/app.out 2>&1 < /dev/null &
for _ in $(seq 1 90); do
  if curl -s -o /dev/null localhost:8000/api/runs; then
    echo "Lab is running. $(head -1 logs/app.out)"
    echo "On your laptop: run open_lab.ps1 (or: ssh -N -L 8000:localhost:8000 inesc-g07) and open http://localhost:8000"
    exit 0
  fi
  sleep 1
done
echo "The lab did not answer within 90 s. Last lines of logs/app.out:"
tail -20 logs/app.out
exit 1
