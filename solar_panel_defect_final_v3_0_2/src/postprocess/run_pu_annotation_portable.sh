#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: bash $0 FEATURES.csv NEW_OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$1" ]] || { echo "Missing feature CSV: $1" >&2; exit 2; }
[[ ! -e "$2" && ! -L "$2" ]] || { echo "Output already exists; refusing overwrite: $2" >&2; exit 2; }
features=$(realpath -- "$1")
out=$(realpath -m -- "$2")
exec "${PYTHON:-python}" -B "$here/IR_TRAIN_PU_ANNOTATION_AUDIT_v1.py" --features "$features" --out-dir "$out"
