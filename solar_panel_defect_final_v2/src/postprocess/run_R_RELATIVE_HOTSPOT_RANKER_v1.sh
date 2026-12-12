#!/usr/bin/env bash
set -euo pipefail

STAGE="R_RELATIVE_HOTSPOT_RANKER_v1"
VERSION="1.0.0"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-/home/user/work/aicup_solar_defect}"
PYTHON="${PYTHON:-/home/owner/miniconda3/envs/aicup_a0/bin/python}"
SCRIPT="${SCRIPT:-$CODE_ROOT/R_RELATIVE_HOTSPOT_RANKER_v1.py}"
SOURCE="${SOURCE:-$PROJECT/experiments/ir_canonical_scene_residual_dataset_v1/CANONICAL_RESIDUAL_FEATURES.csv}"
PARETO_READOUT="${PARETO_READOUT:-$PROJECT/experiments/ir_canonical_scene_rank_pareto_audit_v1/READOUT.json}"
OUT="${OUT:-$PROJECT/experiments/r_relative_hotspot_ranker_v1}"

EXPECT_TRAIN="${EXPECT_TRAIN:-26664}"
EXPECT_TEST="${EXPECT_TEST:-28195}"
EXPECT_POS="${EXPECT_POS:-444}"
ROBUSTZ_CLIP="${ROBUSTZ_CLIP:-8.0}"
OUTER_FOLDS="${OUTER_FOLDS:-5}"
INNER_FOLDS="${INNER_FOLDS:-3}"
ACQ_CLUSTERS="${ACQ_CLUSTERS:-5}"
MIN_ACQ_POS_SCENES="${MIN_ACQ_POS_SCENES:-3}"
TEST_TOP_K="${TEST_TOP_K:-515}"
GATE_TARGET_RECALL="${GATE_TARGET_RECALL:-0.95}"
SEED="${SEED:-9300}"

MIN_OOF_F1="${MIN_OOF_F1:-0.990991}"
MIN_PAIRWISE="${MIN_PAIRWISE:-0.98}"
MIN_WORST_ACQ="${MIN_WORST_ACQ:-0.75}"
MIN_TEST_SPEARMAN="${MIN_TEST_SPEARMAN:-0.85}"
MIN_TEST_TOPK_JACCARD="${MIN_TEST_TOPK_JACCARD:-0.85}"
MAX_NORMAL_SCENE_FPR="${MAX_NORMAL_SCENE_FPR:-0.25}"
MAX_SCORE_DOMAIN_AUC="${MAX_SCORE_DOMAIN_AUC:-0.75}"

banner() {
  echo "===================================================================================================="
  echo "$1"
  echo "===================================================================================================="
}

banner "$STAGE v$VERSION"
echo "PROJECT=$PROJECT"
echo "SCRIPT=$SCRIPT"
echo "SOURCE=$SOURCE"
echo "PARETO_READOUT=$PARETO_READOUT"
echo "OUT=$OUT"
echo "PYTHON=$PYTHON"
echo "EXPECT_TRAIN=$EXPECT_TRAIN EXPECT_TEST=$EXPECT_TEST EXPECT_POS=$EXPECT_POS"
echo "OUTER_FOLDS=$OUTER_FOLDS INNER_FOLDS=$INNER_FOLDS ACQ_CLUSTERS=$ACQ_CLUSTERS"
echo "TEST_TOP_K=$TEST_TOP_K GATE_TARGET_RECALL=$GATE_TARGET_RECALL SEED=$SEED"
echo "GATES: F1>=$MIN_OOF_F1 pair>=$MIN_PAIRWISE worst_acq>=$MIN_WORST_ACQ spearman>=$MIN_TEST_SPEARMAN topk_jaccard>=$MIN_TEST_TOPK_JACCARD normalFPR<=$MAX_NORMAL_SCENE_FPR scoreDomain<=$MAX_SCORE_DOMAIN_AUC"
echo "PUBLIC=LOCKED; no submission JSON will be generated"

for p in "$PYTHON" "$SCRIPT" "$SOURCE" "$PARETO_READOUT"; do
  if [ ! -e "$p" ]; then
    echo "ERROR missing required path: $p" >&2
    exit 2
  fi
done

mkdir -p "$OUT"
rm -f "$OUT/console.log"

COMMON=(
  --input "$SOURCE"
  --pareto-readout "$PARETO_READOUT"
  --out-dir "$OUT"
  --expect-train "$EXPECT_TRAIN"
  --expect-test "$EXPECT_TEST"
  --expect-positives "$EXPECT_POS"
  --robustz-clip "$ROBUSTZ_CLIP"
  --outer-folds "$OUTER_FOLDS"
  --inner-folds "$INNER_FOLDS"
  --acquisition-clusters "$ACQ_CLUSTERS"
  --min-acq-positive-scenes "$MIN_ACQ_POS_SCENES"
  --test-top-k "$TEST_TOP_K"
  --gate-target-recall "$GATE_TARGET_RECALL"
  --seed "$SEED"
  --min-oof-f1 "$MIN_OOF_F1"
  --min-pairwise "$MIN_PAIRWISE"
  --min-worst-acq-pairwise "$MIN_WORST_ACQ"
  --min-test-spearman "$MIN_TEST_SPEARMAN"
  --min-test-topk-jaccard "$MIN_TEST_TOPK_JACCARD"
  --max-normal-scene-fpr "$MAX_NORMAL_SCENE_FPR"
  --max-score-domain-auc "$MAX_SCORE_DOMAIN_AUC"
)

banner "1. PRECHECK / SOURCE CONTRACT"
"$PYTHON" -u "$SCRIPT" "${COMMON[@]}" --precheck 2>&1 | tee "$OUT/precheck.log"

echo
banner "2. NESTED RELATIVE HOTSPOT RANKER DEVELOPMENT"
"$PYTHON" -u "$SCRIPT" "${COMMON[@]}" --overwrite 2>&1 | tee "$OUT/console.log"

echo
banner "3. REQUIRED OUTPUT CONTRACT"
required=(
  PRECHECK.json
  ACQUISITION_SCENE_CLUSTERS.csv
  ACQUISITION_CLUSTER_META.json
  NESTED_CONFIG_AUDIT.csv
  FINAL_CONFIG_SELECTION.csv
  OOF_PANEL_PREDICTIONS.csv
  SCENE_GATE_OOF.csv
  ACQUISITION_CLUSTER_AUDIT_UNGATED.csv
  ACQUISITION_CLUSTER_AUDIT_GATED.csv
  TEST_SCENE_GATE_SCORES.csv
  TEST_SPLIT_SCORES.csv
  TEST_STABILITY_PAIRWISE.csv
  FINAL_TEST_SCORES.csv
  FINAL_MODEL.pkl
  READOUT.json
  MANIFEST.json
)
for f in "${required[@]}"; do
  test -s "$OUT/$f" || { echo "FAIL missing/empty $OUT/$f" >&2; exit 3; }
  echo "PASS $f"
done

banner "4. FINAL READOUT"
"$PYTHON" - "$OUT/READOUT.json" <<'PY'
import json, sys
p=sys.argv[1]
r=json.load(open(p, encoding='utf-8'))
print('STATUS                     :', r['status'])
print('NEXT STAGE AUTHORIZED      :', str(r['next_stage_authorized']).lower())
print('PUBLIC AUTHORIZED          :', str(r['public_authorized']).lower())
print('selected scoring variant   :', r['selected_scoring_variant'])
print('final config               :', r['final_config'])
print('OOF fixed-K                :', r['selected']['fixed_k'])
print('within-scene pairwise      :', r['selected']['pairwise']['auc'])
print('worst acquisition pairwise :', r['selected']['worst_acquisition_pairwise'])
print('scene gate                 :', {k:r['scene_gate'][k] for k in ['auc','positive_scene_recall','normal_scene_fpr','threshold_at_target_recall']})
print('test stability             :', r['test_stability'])
print('score domain AUC (df)      :', r['selected']['score_domain_auc_direction_free'])
print('gates                      :', r['gates'])
PY

echo
echo "PASS_R_RELATIVE_HOTSPOT_RANKER_v1"
echo "NOTE: offline development only; no submission JSON was generated."
