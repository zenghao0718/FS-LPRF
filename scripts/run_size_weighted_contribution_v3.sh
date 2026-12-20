#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/FS-LPRF
CFG="$ROOT/configs/interpretability/size_weighted_contribution_v3_seed42.json"
LOGDIR=/root/autodl-tmp/fs_lprf_runs/interpretability/size_weighted_contribution/logs
mkdir -p "$LOGDIR"
cd "$ROOT"
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
exec python scripts/size_weighted_contribution_v3.py --config "$CFG" --update-existing >>"$LOGDIR/fs_lprf_contribution_v3_layout_s42.log" 2>&1
