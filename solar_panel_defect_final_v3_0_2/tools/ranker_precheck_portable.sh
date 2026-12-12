#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 2 ]] || { echo 'Usage: bash tools/ranker_precheck_portable.sh FEATURES.csv NEW_OUTPUT_DIR' >&2; exit 2; }
F=$(realpath -- "$1"); O=$(realpath -m -- "$2")
[[ -f "$F" && ! -e "$O" && ! -L "$O" ]] || exit 2
case "$O/" in "$ROOT/"*) exit 2;; esac
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" -B "$ROOT/src/postprocess/IR_PU_ABSOLUTE_CLUSTER_RANKER_v1.py" --features "$F" --out-dir "$O" --precheck
