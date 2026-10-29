#!/usr/bin/env bash
# Train all 5 folds in parallel, one GPU per fold.
#   bash scripts/07_train_all.sh                       # GPUs 0-4, default config
#   GPUS="1 2 3 4 5" CONFIG=configs/train_eegnet.yaml bash scripts/07_train_all.sh
# Check `nvidia-smi` first: only use GPUs that nobody else is using.
set -uo pipefail
cd "$(dirname "$0")/.."
# use the project's environment even if it was not activated
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
command -v python >/dev/null || { echo "python not found - run: source .venv/bin/activate"; exit 1; }

GPUS=(${GPUS:-0 1 2 3 4})
CONFIG=${CONFIG:-configs/train.yaml}
mkdir -p logs
TAG=$(basename "$CONFIG" .yaml)     # separate console logs per config

pids=(); logs_=()
for fold in 0 1 2 3 4; do
  gpu=${GPUS[$((fold % ${#GPUS[@]}))]}
  echo "fold $fold -> GPU $gpu"
  python scripts/07_train.py --config "$CONFIG" --fold "$fold" --gpu "$gpu" \
      > "logs/${TAG}_train_fold${fold}_console.log" 2>&1 &
  pids+=($!); logs_+=("logs/${TAG}_train_fold${fold}_console.log")
done
failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "FAILED: fold $i - last lines of ${logs_[$i]}:"; tail -n 5 "${logs_[$i]}"; failed=1
  fi
done
if [ "$failed" -ne 0 ]; then echo "Some folds failed (see above)."; exit 1; fi
echo "All folds finished. Next: python scripts/08_summarize.py --config $CONFIG"
