#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEST_ROOT="${1:-/path/to/official/test}"
OUT="${2:-$ROOT/output_submission.json}"

python "$ROOT/src/core/predict_submit.py" \
  --eo-weights "$ROOT/weights/detector/EO_yolo11s-obb-3_best.pt" \
  --eo-images "$TEST_ROOT/EO/image" \
  --eo-classifier "$ROOT/weights/classifier/clf_EO_v08.pt" \
  --eo-imgsz 1536 \
  --ir-weights "$ROOT/weights/detector/IR_yolo11s-obb_best.pt" \
  --ir-images "$TEST_ROOT/IR/image" \
  --ir-classifier "$ROOT/weights/classifier/clf_IR_sim.pt" \
  --ir-imgsz 640 \
  --ir-grayscale \
  --out "$OUT"

echo "Generated: $OUT"
