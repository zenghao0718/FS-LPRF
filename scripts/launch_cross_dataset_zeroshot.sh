#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/FS-LPRF
OUT=/root/autodl-tmp/fs_lprf_runs/main/cross_dataset_zeroshot_generalization
mkdir -p "$OUT/logs"
cd "$ROOT"
export OMP_NUM_THREADS=1
exec python scripts/run_cross_dataset_zeroshot.py --skip-preflight >>"$OUT/logs/pipeline.log" 2>&1
