#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-/home/user/work/aicup_solar_defect}"
PYTHON="${PYTHON:-/home/owner/miniconda3/envs/aicup_a0/bin/python}"
FEATURES="${FEATURES:-$PROJECT/experiments/ir_canonical_scene_residual_dataset_v1/CANONICAL_RESIDUAL_FEATURES.csv}"
OUT="${OUT:-$PROJECT/experiments/ir_train_pu_annotation_audit_v1}"
SCRIPT="$SCRIPT_DIR/IR_TRAIN_PU_ANNOTATION_AUDIT_v1.py"
function banner(){ echo; echo "===================================================================================================="; echo "$1"; echo "===================================================================================================="; }
function req(){ test -f "$1" || { echo "MISSING $1" >&2; exit 2; }; }
req "$SCRIPT"; req "$FEATURES"
banner "IR_TRAIN_PU_ANNOTATION_AUDIT_v1"
echo "FEATURES=$FEATURES"; echo "OUT=$OUT"; echo "PUBLIC=LOCKED; diagnostic only; no manual relabel used for training"
banner "1. STATIC CHECK"
"$PYTHON" -m py_compile "$SCRIPT"
banner "2. PRECHECK"
rm -rf "$OUT"; mkdir -p "$OUT"
"$PYTHON" -u "$SCRIPT" --features "$FEATURES" --out-dir "$OUT" --precheck
banner "3. FULL 428-POSITIVE-SCENE QUANTITATIVE AUDIT"
"$PYTHON" -u "$SCRIPT" --features "$FEATURES" --out-dir "$OUT"
banner "4. REQUIRED OUTPUTS"
for f in PRECHECK.json TRAIN_PANEL_PU_FEATURES.csv LABELED_HOTSPOT_AUDIT.csv POSITIVE_SCENE_SUMMARY.csv NEGATIVE_SCENE_SUMMARY.csv BLIND_REVIEW_SAMPLE.csv BLIND_REVIEW_KEY.csv READOUT.json MANIFEST.json; do req "$OUT/$f"; echo "PASS $f"; done
banner "5. FINAL READOUT"
"$PYTHON" - <<PY
import json
p='$OUT/READOUT.json'; d=json.load(open(p)); print('STATUS:',d['status']); print('NEXT STAGE AUTHORIZED:',d['next_stage_authorized']); print('METRICS:'); [print(' ',k,':',v) for k,v in d['metrics'].items()]
PY
echo "PASS_IR_TRAIN_PU_ANNOTATION_AUDIT_v1"
