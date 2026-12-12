#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 1 ]] || { echo 'Usage: bash tools/verify_replay_portable.sh NEW_OUTPUT_DIR' >&2; exit 2; }
OUT=$(realpath -m -- "$1")
[[ ! -e "$OUT" && ! -L "$OUT" ]] || { echo 'Output already exists' >&2; exit 2; }
case "$OUT/" in "$ROOT/"*) echo 'Output must be outside package' >&2; exit 2;; esac
umask 077
mkdir -- "$OUT"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
PYTHON=${PYTHON:-python}
"$PYTHON" -B "$ROOT/replay/reproduce_final_submission.py" --package-root "$ROOT" --out "$OUT/REPRODUCED_FINAL_SUBMISSION.json"
printf '%s  %s\n' 8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a "$OUT/REPRODUCED_FINAL_SUBMISSION.json" | sha256sum -c -
"$PYTHON" -B "$ROOT/tools/official_checker/make_submission.py" --check "$OUT/REPRODUCED_FINAL_SUBMISSION.json" --test-images "$ROOT/tools/official_checker/test_images.csv"
echo FROZEN_REPLAY_AND_FORMAT_CHECK_PASS
