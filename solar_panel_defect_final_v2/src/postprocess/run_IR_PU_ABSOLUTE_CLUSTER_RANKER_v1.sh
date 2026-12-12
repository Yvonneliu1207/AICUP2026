#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-/home/user/work/aicup_solar_defect}"
PYTHON="${PYTHON:-/home/owner/miniconda3/envs/aicup_a0/bin/python}"
FEATURES="${FEATURES:-$PROJECT/experiments/ir_canonical_scene_residual_dataset_v1/CANONICAL_RESIDUAL_FEATURES.csv}"
OUT="${OUT:-$PROJECT/experiments/ir_pu_absolute_cluster_ranker_v1}"
AUTHORIZE_RETRAIN="${AUTHORIZE_RETRAIN:-0}"
SCRIPT="$SCRIPT_DIR/IR_PU_ABSOLUTE_CLUSTER_RANKER_v1.py"
function banner(){ echo; echo "===================================================================================================="; echo "$1"; echo "===================================================================================================="; }
function req(){ test -f "$1" || { echo "MISSING $1" >&2; exit 2; }; }
req "$SCRIPT"; req "$FEATURES"
banner "IR_PU_ABSOLUTE_CLUSTER_RANKER_v1"
echo "FEATURES=$FEATURES"; echo "OUT=$OUT"; echo "AUTHORIZE_RETRAIN=$AUTHORIZE_RETRAIN"; echo "PUBLIC=LOCKED; no submission JSON"
banner "1. STATIC CHECK"
"$PYTHON" -m py_compile "$SCRIPT"
banner "2. PRECHECK / PREREGISTERED GATES"
mkdir -p "$OUT"
"$PYTHON" -u "$SCRIPT" --features "$FEATURES" --out-dir "$OUT" --precheck
if [[ "$AUTHORIZE_RETRAIN" != "1" ]]; then
  echo; echo "HOLD: retrain is intentionally not run yet."; echo "Review S/N Public result + Train PU audit, then rerun with AUTHORIZE_RETRAIN=1."; exit 0
fi
banner "3. PU-AWARE TRAIN-ONLY MODEL SELECTION + OOF + TEST STABILITY"
rm -rf "$OUT"; mkdir -p "$OUT"
"$PYTHON" -u "$SCRIPT" --features "$FEATURES" --out-dir "$OUT" --authorize-retrain
banner "4. REQUIRED OUTPUTS"
for f in PRECHECK.json CONFIG_SELECTION.csv OOF_PANEL_SCORES.csv FINAL_TEST_SCORES.csv FOLD_METRICS.csv FINAL_MODEL.pkl MODEL_CARD.json READOUT.json MANIFEST.json; do req "$OUT/$f"; echo "PASS $f"; done
banner "5. FINAL READOUT"
"$PYTHON" - <<PY
import json
r=json.load(open('$OUT/READOUT.json')); print('STATUS:',r['status']); print('SELECTED:',r['selected_config']); print('OOF:',r['oof_preregistered_metrics']); print('TEST STABILITY:',r['test_stability']); print('DOMAIN AUC:',r['score_domain_auc_directionfree']); print('GATES:',r['gates'])
PY
