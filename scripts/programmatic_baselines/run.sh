#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
case "${1:-}" in smoke|full) scope="$1";; *) echo "Usage: bash run.sh {smoke|full} [sp_chm|pgu_check]" >&2; exit 2;; esac
cd "$here/../.."
python_bin="${AE4_PYTHON:-python}"
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
if [[ "$#" == 2 ]]; then
  "$python_bin" "$here/run.py" --scope "$scope" --method "$2"
elif [[ "$#" == 1 ]]; then
  for method in sp_chm pgu_check; do "$python_bin" "$here/run.py" --scope "$scope" --method "$method"; done
else
  echo "Expected scope and optional method" >&2; exit 2
fi
