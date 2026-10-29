#!/usr/bin/env bash
# Integrated-Gradients explanations for all 5 folds in parallel, then summarise.
#   bash scripts/12_explain_all.sh
#   GPUS="1 2 3 4 5" CONFIG=configs/train_cnn1d_aug.yaml bash scripts/12_explain_all.sh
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
  echo "explain fold $fold -> GPU $gpu"
  python scripts/12_explain.py --config "$CONFIG" --fold "$fold" --gpu "$gpu" \
      > "logs/${TAG}_explain_fold${fold}_console.log" 2>&1 &
  pids+=($!); logs_+=("logs/${TAG}_explain_fold${fold}_console.log")
done
failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "FAILED: fold $i - last lines of ${logs_[$i]}:"; tail -n 5 "${logs_[$i]}"; failed=1
  fi
done
if [ "$failed" -ne 0 ]; then echo "Some folds failed (see above)."; exit 1; fi
python scripts/12_explain.py --config "$CONFIG" --summarize
