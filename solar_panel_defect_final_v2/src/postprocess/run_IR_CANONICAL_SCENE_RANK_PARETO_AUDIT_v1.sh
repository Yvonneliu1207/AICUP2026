#!/usr/bin/env bash
set -euo pipefail

VERSION="1.0.0"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PROJECT="${PROJECT:-/home/user/work/aicup_solar_defect}"
SCRIPT="${SCRIPT:-$SCRIPT_DIR/IR_CANONICAL_SCENE_RANK_PARETO_AUDIT_v1.py}"
PYTHON="${PYTHON:-/home/owner/miniconda3/envs/aicup_a0/bin/python}"
SOURCE="${SOURCE:-$PROJECT/experiments/ir_canonical_scene_residual_dataset_v1/CANONICAL_RESIDUAL_FEATURES.csv}"
OUT="${OUT:-$PROJECT/experiments/ir_canonical_scene_rank_pareto_audit_v1}"

EXPECT_TRAIN="${EXPECT_TRAIN:-26664}"
EXPECT_TEST="${EXPECT_TEST:-28195}"
EXPECT_POS="${EXPECT_POS:-444}"
DOMAIN_FOLDS="${DOMAIN_FOLDS:-5}"
RF_TREES="${RF_TREES:-200}"
SEED="${SEED:-9200}"
ROBUSTZ_CLIP="${ROBUSTZ_CLIP:-8.0}"
STRONG_DOMAIN_MAX="${STRONG_DOMAIN_MAX:-0.70}"
MODERATE_DOMAIN_MAX="${MODERATE_DOMAIN_MAX:-0.75}"
PAIRWISE_MIN="${PAIRWISE_MIN:-0.90}"
ELITE_SIGNAL_MIN="${ELITE_SIGNAL_MIN:-0.95}"
SMALLSET_DOMAIN_MAX="${SMALLSET_DOMAIN_MAX:-0.80}"
MAX_SMALLSET_FEATURES="${MAX_SMALLSET_FEATURES:-6}"
OVERWRITE="${OVERWRITE:-1}"

banner() {
  echo "===================================================================================================="
  echo "$*"
  echo "===================================================================================================="
}

banner "IR_CANONICAL_SCENE_RANK_PARETO_AUDIT_v1.${VERSION}"
echo "PROJECT=$PROJECT"
echo "SCRIPT=$SCRIPT"
echo "SOURCE=$SOURCE"
echo "OUT=$OUT"
echo "PYTHON=$PYTHON"
echo "EXPECT_TRAIN=$EXPECT_TRAIN EXPECT_TEST=$EXPECT_TEST EXPECT_POS=$EXPECT_POS"
echo "DOMAIN_FOLDS=$DOMAIN_FOLDS RF_TREES=$RF_TREES SEED=$SEED"
echo "ROBUSTZ_CLIP=$ROBUSTZ_CLIP"
echo "GATES: strong_domain<=$STRONG_DOMAIN_MAX moderate_domain<=$MODERATE_DOMAIN_MAX pairwise>=$PAIRWISE_MIN elite_signal>=$ELITE_SIGNAL_MIN smallset_domain<=$SMALLSET_DOMAIN_MAX"
echo "PUBLIC=LOCKED; no submission JSON will be generated"
banner ""

[[ -x "$PYTHON" ]] || { echo "ERROR: python not executable: $PYTHON" >&2; exit 2; }
[[ -f "$SCRIPT" ]] || { echo "ERROR: missing script: $SCRIPT" >&2; exit 2; }
[[ -f "$SOURCE" ]] || { echo "ERROR: missing source features: $SOURCE" >&2; exit 2; }
mkdir -p "$OUT"

COMMON=(
  --input "$SOURCE"
  --out-dir "$OUT"
  --expect-train "$EXPECT_TRAIN"
  --expect-test "$EXPECT_TEST"
  --expect-positives "$EXPECT_POS"
  --robustz-clip "$ROBUSTZ_CLIP"
  --domain-folds "$DOMAIN_FOLDS"
  --rf-trees "$RF_TREES"
  --seed "$SEED"
  --strong-domain-max "$STRONG_DOMAIN_MAX"
  --moderate-domain-max "$MODERATE_DOMAIN_MAX"
  --signal-pairwise-min "$PAIRWISE_MIN"
  --elite-signal-min "$ELITE_SIGNAL_MIN"
  --smallset-domain-max "$SMALLSET_DOMAIN_MAX"
  --max-smallset-features "$MAX_SMALLSET_FEATURES"
)

banner "1. PRECHECK / SOURCE CONTRACT"
"$PYTHON" -u "$SCRIPT" "${COMMON[@]}" --precheck 2>&1 | tee "$OUT/PRECHECK_console.log"

banner "2. SCENE-RANK / ROBUST-Z PARETO AUDIT"
EXTRA=()
if [[ "$OVERWRITE" == "1" ]]; then EXTRA+=(--overwrite); fi
"$PYTHON" -u "$SCRIPT" "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee "$OUT/console.log"

banner "3. REQUIRED OUTPUT CONTRACT"
required=(
  PRECHECK.json
  SCALAR_PARETO_AUDIT.csv
  PARETO_FRONTIER.csv
  SCENE_RANK_FEATURES.csv
  SMALL_SET_AUDIT.csv
  SELECTED_CANDIDATES.csv
  READOUT.json
  MANIFEST.json
)
for f in "${required[@]}"; do
  [[ -s "$OUT/$f" ]] || { echo "FAIL missing/empty $OUT/$f" >&2; exit 3; }
  echo "PASS $f"
done

banner "4. FINAL READOUT"
"$PYTHON" - "$OUT/READOUT.json" <<'PY'
import json, sys
p=sys.argv[1]
d=json.load(open(p,encoding='utf-8'))
print('STATUS                 :', d['status'])
print('NEXT STAGE AUTHORIZED  :', str(d['next_stage_authorized']).lower())
print('PUBLIC AUTHORIZED      :', str(d['public_authorized']).lower())
s=d['scene_rank']
print('scene-rank strong      :', s['n_strong'])
print('scene-rank moderate    :', s['n_moderate'])
print('scene-rank elite       :', s['n_elite'])
print('best feature           :', s['best_feature'])
print('best domain AUC (df)   :', s['best_domain_auc_direction_free'])
print('best pairwise (df)     :', s['best_pairwise_direction_free'])
print('domain reduction       :', s['best_domain_reduction_vs_raw'])
print('best small set         :', d.get('small_set'))
PY

echo
echo "PASS_IR_CANONICAL_SCENE_RANK_PARETO_AUDIT_v1"
echo "NOTE: representation audit only; no deployable hotspot model and no submission JSON were generated."
