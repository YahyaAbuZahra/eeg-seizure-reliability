#!/usr/bin/env bash
# Step 02 — Verify every downloaded file against PhysioNet's SHA256SUMS.txt.
# A corrupted EDF would silently poison every later result, so we never skip this.
set -uo pipefail
cd "$(dirname "$0")/../data/raw/chbmit"

if [[ ! -f SHA256SUMS.txt ]]; then
  echo "SHA256SUMS.txt not found — download it first (step 01)."; exit 1
fi

REPORT="../../../logs/checksums_$(date +%Y%m%d_%H%M%S).txt"
sha256sum -c SHA256SUMS.txt > "$REPORT" 2>&1
FAILED=$(grep -c -v ": OK$" "$REPORT" || true)
TOTAL=$(wc -l < SHA256SUMS.txt)

echo "Checked $TOTAL files — problems: $FAILED   (full report: $REPORT)"
if [[ "$FAILED" -gt 0 ]]; then
  grep -v ": OK$" "$REPORT" | head -20
  echo "Re-run step 01 to repair, then verify again."; exit 1
fi
echo "All files verified ✔"
