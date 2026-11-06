#!/usr/bin/env bash
# Siena Scalp EEG Database v1.0.0 (PhysioNet, CC BY 4.0, ~20 GB) -> data/raw/siena, then SHA-256 check.
# Only transfers files: no signal is read here (prereg §1 — signals are read only after all
# Phase 2-3 checkpoints exist, enforced in code by gate f). Resumable: re-running fetches what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="data/raw/siena"
mkdir -p "$DEST" logs

# Offline servers: copy the database to data/raw/siena yourself and set SIENA_SKIP_DOWNLOAD=1
if [[ "${SIENA_SKIP_DOWNLOAD:-}" == "1" ]]; then
  n_edf=$(find "$DEST" -name "*.edf" | wc -l)
  echo "SIENA_SKIP_DOWNLOAD=1 — using the local copy ($n_edf EDF files)"
  [[ "$n_edf" -gt 0 ]] || { echo "no EDF in $DEST"; exit 1; }
  if [[ -f "$DEST/SHA256SUMS.txt" ]]; then (cd "$DEST" && sha256sum -c --quiet SHA256SUMS.txt) && echo "SHA-256 verified"; fi
  exit 0
fi

AWS_BIN="$(command -v aws || true)"
[[ -z "$AWS_BIN" && -x "$HOME/tools/awscli/bin/aws" ]] && AWS_BIN="$HOME/tools/awscli/bin/aws"
if [[ -n "$AWS_BIN" ]]; then
  echo "AWS mirror via $AWS_BIN"
  "$AWS_BIN" s3 sync --no-sign-request --only-show-errors s3://physionet-open/siena-scalp-eeg/1.0.0/ "$DEST/" || {
    echo "AWS sync failed — falling back to wget"; AWS_BIN=""; }
fi
if [[ -z "$AWS_BIN" ]]; then
  wget -r -N -c -np -nH --cut-dirs=3 --reject "index.html*" --tries=10 --waitretry=10 --timeout=60 -q \
       -P "$DEST" "https://physionet.org/files/siena-scalp-eeg/1.0.0/"
fi

n_edf=$(find "$DEST" -name "*.edf" | wc -l)
echo "EDF files: $n_edf"
[[ "$n_edf" -gt 0 ]] || { echo "no EDF downloaded"; exit 1; }
if [[ -f "$DEST/SHA256SUMS.txt" ]]; then
  (cd "$DEST" && sha256sum -c --quiet SHA256SUMS.txt) && echo "SHA-256: all files verified"
else
  echo "WARNING: SHA256SUMS.txt not found — integrity not verified"
fi
