#!/bin/bash
# Full ASVspoof5 seed-42 layer extraction, verification, figures, and packages.
set -uo pipefail
BASE="/root/autodl-tmp/fs_lprf_runs/interpretability/layer_discriminability"
PY="/root/miniconda3/bin/python"
cd "$BASE"
mkdir -p logs
{
  echo "wrapper_start $(date -Is)"
  "$PY" -u scripts/extract_layer_scores.py
  extract_exit=$?
  echo "extract_exit ${extract_exit} $(date -Is)"
  if [[ "$extract_exit" -ne 0 ]]; then
    echo "$extract_exit" > logs/exit_code.txt
    exit "$extract_exit"
  fi
  "$PY" -u scripts/analyze_layer_importance.py
  analyze_exit=$?
  echo "analyze_exit ${analyze_exit} $(date -Is)"
  if [[ "$analyze_exit" -ne 0 ]]; then
    echo "$analyze_exit" > logs/exit_code.txt
    exit "$analyze_exit"
  fi
  "$PY" -u scripts/package_results.py
  package_exit=$?
  echo "package_exit ${package_exit} $(date -Is)"
  echo "$package_exit" > logs/exit_code.txt
  echo "wrapper_end $(date -Is)"
  exit "$package_exit"
} >> logs/wrapper.log 2>&1
