#!/usr/bin/env bash
# Step 00 — Record the compute environment (goes into logs/ for provenance).
# Usage: bash scripts/00_check_server.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
OUT="logs/server_info_$(date +%Y%m%d_%H%M%S).txt"

{
  echo "== host ==";        hostname; date
  echo; echo "== os ==";    uname -a; cat /etc/os-release 2>/dev/null | head -3
  echo; echo "== cpu ==";   nproc; lscpu 2>/dev/null | grep -E "Model name|Socket|Thread" || true
  echo; echo "== ram ==";   free -h
  echo; echo "== disk (project) =="; df -h .
  echo; echo "== gpu ==";   nvidia-smi 2>/dev/null || echo "nvidia-smi not found"
  echo; echo "== python =="; command -v python3 && python3 --version
  echo; echo "== conda ==";  command -v conda && conda --version || echo "conda not found"
  echo; echo "== scheduler =="; command -v sbatch && sinfo 2>/dev/null | head || echo "no SLURM"
  echo; echo "== tools ==";  for t in wget tmux git sha256sum; do printf "%-10s" "$t"; command -v $t || echo "MISSING"; done
} | tee "$OUT"

echo; echo "Saved to $OUT"
