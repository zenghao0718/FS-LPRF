#!/usr/bin/env bash
# Parent remains available for an IDE completion notification; screen owns the job.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || { (( $# == 1 )) && [[ "$1" != --resume ]]; }; then
    printf 'Usage: %s [--resume]\n' "$0" >&2
    exit 2
fi

out=results/combination_exhaustive/seed42_v1
archive=../../analysis_packages/interpretability/layer_discriminability/FS_LPRF_Seed42_Exhaustive_Contributions_v1.tar.zst
if (( $# == 0 )); then
    [[ ! -e "$out" && ! -e "$archive" ]] || { printf 'Target already exists; use --resume for this run.\n' >&2; exit 2; }
fi
session=fs_lprf_exhaustive_seed42_v1
log="$(realpath logs)/combination_exhaustive_seed42_$(date +%Y%m%d_%H%M%S)_$$.log"
[[ ! -e "$log" ]]
printf 'screen=%s\nlog=%s\nresults=%s/%s\n' "$session" "$log" "$PWD" "$out"
screen -L -Logfile "$log" -D -m -S "$session" bash -c '
    env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python -u scripts/run_combination_exhaustive.py "$@"
    rc=$?
    printf "exit_code=%s\n" "$rc"
    exit "$rc"
' bash "$@"
python - "$out" <<'PY'
import json
import sys
from pathlib import Path

progress = Path(sys.argv[1]) / "progress.json"
if not progress.exists():
    raise SystemExit("Stopped before the first checkpoint; see the screen log.")
state = json.loads(progress.read_text())
print(json.dumps(state, ensure_ascii=False))
if state["status"] != "complete":
    raise SystemExit("Not complete. Review the log and resume the same result directory.")
PY
