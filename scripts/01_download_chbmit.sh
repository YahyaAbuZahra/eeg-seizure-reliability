#!/usr/bin/env bash
# Step 01 — Download CHB-MIT v1.0.0 (~43 GB).
#
# Primary source: PhysioNet's official mirror on AWS Open Data (S3).
#   Measured on g07: ~40 MiB/s, versus < 1 MB/min with wget from physionet.org.
# Fallback: wget from physionet.org (very slow, but needs no extra tool).
#
# Both methods are resumable — re-running only fetches missing/changed files.
# Run inside tmux:   tmux new -s download ; bash scripts/01_download_chbmit.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="data/raw/chbmit"
LOG="logs/download_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$DEST" logs

AWS_BIN="$(command -v aws || true)"
[[ -z "$AWS_BIN" && -x "$HOME/tools/awscli/bin/aws" ]] && AWS_BIN="$HOME/tools/awscli/bin/aws"

if [[ -z "$AWS_BIN" ]]; then
  echo "AWS CLI not found. Install it once in its own venv (recommended):"
  echo "  python3 -m venv ~/tools/awscli && ~/tools/awscli/bin/pip install awscli"
  echo "Falling back to wget (slow)..."
  wget -r -N -c -np -nH --cut-dirs=3 --reject "index.html*" \
       --tries=10 --waitretry=10 --timeout=60 \
       -P "$DEST" "https://physionet.org/files/chbmit/1.0.0/" 2>&1 | tee "$LOG"
else
  echo "Using $AWS_BIN  (log: $LOG)"
  "$AWS_BIN" s3 sync --no-sign-request \
       s3://physionet-open/chbmit/1.0.0/ "$DEST/" 2>&1 | tee "$LOG"
fi

echo "Download finished. Next: make verify"
