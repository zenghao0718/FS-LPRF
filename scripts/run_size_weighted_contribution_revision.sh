#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/FS-LPRF
CFG="$ROOT/configs/interpretability/size_weighted_contribution_revision_seed42.json"
LOGDIR=/root/autodl-tmp/fs_lprf_runs/interpretability/size_weighted_contribution/logs
mkdir -p "$LOGDIR"
cd "$ROOT"
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
exec python scripts/size_weighted_contribution_revision.py --config "$CFG" >>"$LOGDIR/fs_lprf_contribution_revision_s42.log" 2>&1
