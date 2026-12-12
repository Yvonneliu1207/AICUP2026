#!/usr/bin/env bash
set -euo pipefail

VERSION="1.0.2"

# Keep the project/data location independent from the login user's $HOME.
if [[ -n "${PROJECT:-}" ]]; then
  PROJECT="$PROJECT"
elif [[ -d /home/user/work/aicup_solar_defect ]]; then
  PROJECT=/home/user/work/aicup_solar_defect
else
  PROJECT="$HOME/work/aicup_solar_defect"
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT:-$SCRIPT_DIR/IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1.py}"

if [[ -x /home/owner/miniconda3/envs/aicup_a0/bin/python ]]; then
  PYTHON="${PYTHON:-/home/owner/miniconda3/envs/aicup_a0/bin/python}"
else
  PYTHON="${PYTHON:-python}"
fi

OUT="${OUT:-$PROJECT/experiments/ir_canonical_scene_residual_dataset_v1}"
TRAIN_IMAGE_ROOT="${TRAIN_IMAGE_ROOT:-/home/user/work/solar_2026/9_16_train_set/train/IR/image}"
TEST_IMAGE_ROOT="${TEST_IMAGE_ROOT:-/home/user/work/solar_2026/9_30_test_set/test/IR/image}"

# Canonical source binding.  Do not let a TEST_* artifact be auto-selected as Train.
CANON_TRAIN_INDEX="$PROJECT/experiments/ir_class_independent_panel_geometry_audit_v5/GT_TO_PRED_MATCHES.csv"
CANON_TEST_INDEX="$PROJECT/experiments/ir_train_test_domain_shift_attribution_v6/TEST_TRANSFER_SCORES.csv"
if [[ -z "${TRAIN_INDEX:-}" && -f "$CANON_TRAIN_INDEX" ]]; then TRAIN_INDEX="$CANON_TRAIN_INDEX"; fi
if [[ -z "${TEST_INDEX:-}" && -f "$CANON_TEST_INDEX" ]]; then TEST_INDEX="$CANON_TEST_INDEX"; fi

WIDTH="${WIDTH:-128}"
HEIGHT="${HEIGHT:-64}"
BORDER_FRAC="${BORDER_FRAC:-0.06}"
MAD_FLOOR="${MAD_FLOOR:-1.5}"
Z_CLIP="${Z_CLIP:-8.0}"
MIN_SCENE_PANELS="${MIN_SCENE_PANELS:-2}"
SAVE_MAPS="${SAVE_MAPS:-1}"
DOMAIN_FOLDS="${DOMAIN_FOLDS:-5}"
SEED="${SEED:-9100}"
EXPECT_TRAIN_MIN="${EXPECT_TRAIN_MIN:-26000}"
EXPECT_TEST_MIN="${EXPECT_TEST_MIN:-28000}"
EXPECT_TRAIN_POSITIVES="${EXPECT_TRAIN_POSITIVES:-444}"
PRECHECK="${PRECHECK:-1}"
MAX_SCENES="${MAX_SCENES:-0}"

TRAIN_INDEX_ARG=()
TEST_INDEX_ARG=()
TRAIN_LABELS_ARG=()
[[ -n "${TRAIN_INDEX:-}" ]] && TRAIN_INDEX_ARG=(--train-index "$TRAIN_INDEX")
[[ -n "${TEST_INDEX:-}" ]] && TEST_INDEX_ARG=(--test-index "$TEST_INDEX")
[[ -n "${TRAIN_LABELS:-}" ]] && TRAIN_LABELS_ARG=(--train-labels "$TRAIN_LABELS")

need_file() {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: missing file: $1" >&2
    exit 2
  fi
}

need_file "$SCRIPT"
mkdir -p "$OUT"

cat <<EOF
====================================================================================================
IR_CANONICAL_SCENE_RESIDUAL_DATASET_v${VERSION}
PROJECT=$PROJECT
SCRIPT=$SCRIPT
OUT=$OUT
PYTHON=$PYTHON
TRAIN_IMAGE_ROOT=$TRAIN_IMAGE_ROOT
TEST_IMAGE_ROOT=$TEST_IMAGE_ROOT
CANONICAL=${WIDTH}x${HEIGHT} BORDER_FRAC=$BORDER_FRAC
MAD_FLOOR=$MAD_FLOOR Z_CLIP=$Z_CLIP MIN_SCENE_PANELS=$MIN_SCENE_PANELS
SAVE_MAPS=$SAVE_MAPS DOMAIN_FOLDS=$DOMAIN_FOLDS SEED=$SEED
EXPECT_TRAIN_MIN=$EXPECT_TRAIN_MIN EXPECT_TEST_MIN=$EXPECT_TEST_MIN EXPECT_TRAIN_POSITIVES=$EXPECT_TRAIN_POSITIVES
PRECHECK=$PRECHECK MAX_SCENES=$MAX_SCENES
TRAIN_INDEX=${TRAIN_INDEX:-AUTO}
TEST_INDEX=${TEST_INDEX:-AUTO}
TRAIN_LABELS=${TRAIN_LABELS:-AUTO}
====================================================================================================
EOF

COMMON=(
  --project "$PROJECT"
  --out-dir "$OUT"
  --train-image-root "$TRAIN_IMAGE_ROOT"
  --test-image-root "$TEST_IMAGE_ROOT"
  --width "$WIDTH"
  --height "$HEIGHT"
  --border-frac "$BORDER_FRAC"
  --mad-floor "$MAD_FLOOR"
  --z-clip "$Z_CLIP"
  --min-scene-panels "$MIN_SCENE_PANELS"
  --save-maps "$SAVE_MAPS"
  --domain-folds "$DOMAIN_FOLDS"
  --seed "$SEED"
  --expect-train-min "$EXPECT_TRAIN_MIN"
  --expect-test-min "$EXPECT_TEST_MIN"
  --expect-train-positives "$EXPECT_TRAIN_POSITIVES"
  --max-scenes "$MAX_SCENES"
  "${TRAIN_INDEX_ARG[@]}"
  "${TEST_INDEX_ARG[@]}"
  "${TRAIN_LABELS_ARG[@]}"
)

# Empty array expansions above are safe in bash, but remove empty strings defensively.
ARGS=()
for x in "${COMMON[@]}"; do
  [[ -n "$x" ]] && ARGS+=("$x")
done

if [[ "$PRECHECK" == "1" ]]; then
  echo
  echo "===================================================================================================="
  echo "1. PRECHECK / SOURCE-SCHEMA CONTRACT"
  echo "===================================================================================================="
  "$PYTHON" -u "$SCRIPT" "${ARGS[@]}" --precheck-only 2>&1 | tee "$OUT/precheck.log"
  grep -q "PRECHECK ONLY: PASS" "$OUT/precheck.log"
  echo "PASS_PRECHECK"
fi

echo
echo "===================================================================================================="
echo "2. BUILD CANONICAL SCENE-RESIDUAL DATASET"
echo "===================================================================================================="
"$PYTHON" -u "$SCRIPT" "${ARGS[@]}" 2>&1 | tee "$OUT/console.log"

echo
echo "===================================================================================================="
echo "3. REQUIRED OUTPUT CONTRACT"
echo "===================================================================================================="
for f in \
  PRECHECK.json \
  TRAIN_PANEL_INDEX.csv \
  TEST_PANEL_INDEX.csv \
  CANONICAL_RESIDUAL_FEATURES.csv \
  DOMAIN_AUC_AUDIT.csv \
  TRAIN_SIGNAL_AUDIT.csv \
  SCENE_SUMMARY.csv \
  READOUT.json \
  DATASET_MANIFEST.json; do
  if [[ ! -s "$OUT/$f" ]]; then
    echo "FAIL missing/empty output: $OUT/$f" >&2
    exit 3
  fi
  echo "PASS $f"
done

echo
echo "===================================================================================================="
echo "4. FINAL READOUT"
echo "===================================================================================================="
"$PYTHON" - "$OUT/READOUT.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
r = json.loads(p.read_text(encoding="utf-8"))
print("STATUS                 :", r["status"])
print("NEXT STAGE AUTHORIZED  :", str(r["next_stage_authorized"]).lower())
print("PUBLIC AUTHORIZED      :", str(r["public_authorized"]).lower())
for k,v in r["domain_auc"].items():
    print(f"{k:28s}: {v}")
print("counts                  :", r["counts"])
PY

echo
echo "PASS_IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1"
echo "NOTE: no hotspot classifier was trained and no submission JSON was generated."
