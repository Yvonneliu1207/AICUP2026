#!/usr/bin/env bash
set -euo pipefail
STAGE="IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1"
EXPECTED_GOLDEN_SHA="3c782dbf917d4fd444d8017676e40f3433baf8ce6ec1bf20681e1504afde11a5"
EXPECTED_FULL701_SHA="cf758b7e12ce93524851387ad43c5db5edb8455c91a6e66b60ec98067619b926"
EXPECTED_CHAMPION_SHA="45658c1a803bde4c5929cff9ae55134ac094115ef0a98fbe1fc8ca512ddd78c1"
EXPECTED_ABS20_SHA="2cba276dff4e2e3ed6f81f2a8d3a43cd9145d7b3b55048aa43cec9b8d7eddc10"
banner(){ echo; echo "===================================================================================================="; echo "$1"; echo "===================================================================================================="; }
req(){ [[ -f "$1" ]] || { echo "FAIL missing file: $1" >&2; exit 3; }; }
sha(){ sha256sum "$1"|awk '{print $1}'; }
chk(){ local l="$1" p="$2" e="$3" a; a="$(sha "$p")"; printf '%-26s actual=%s\n' "$l" "$a"; printf '%-26s expect=%s\n' "" "$e"; [[ "$a" == "$e" ]] || { echo "FAIL SHA mismatch: $l" >&2; exit 3; }; }
resolve_project(){ if [[ -n "${PROJECT:-}" ]]; then echo "$PROJECT"; elif [[ -d /home/user/work/aicup_solar_defect ]]; then echo /home/user/work/aicup_solar_defect; else echo "$HOME/work/aicup_solar_defect"; fi; }
resolve_python(){ if [[ -n "${PYTHON:-}" ]]; then echo "$PYTHON"; elif [[ -x /home/owner/miniconda3/envs/aicup_a0/bin/python ]]; then echo /home/owner/miniconda3/envs/aicup_a0/bin/python; else command -v python; fi; }
resolve_checker(){ for p in "${OFFICIAL_CHECKER:-}" /home/user/work/solar_2026/9_16_train_set/make_submission.py /home/owner/work/solar_2026/9_16_train_set/make_submission.py "$HOME/work/solar_2026/9_16_train_set/make_submission.py"; do [[ -n "$p" && -f "$p" ]] && { echo "$p"; return; }; done; echo "ERROR checker not found" >&2; exit 2; }
resolve_test_images(){ for p in "${TEST_IMAGES:-}" /home/user/work/aicup_solar_defect/experiments/sub19_k6/test_images.csv /home/user/work/solar_2026/9_30_test_set/test_images.csv "$HOME/work/aicup_solar_defect/experiments/sub19_k6/test_images.csv"; do [[ -n "$p" && -f "$p" ]] && { echo "$p"; return; }; done; echo "ERROR test_images not found" >&2; exit 2; }
PROJECT="$(resolve_project)"; PYTHON="$(resolve_python)"; CHECKER="$(resolve_checker)"; TEST_IMAGES="$(resolve_test_images)"; CODE_PROJECT="${CODE_PROJECT:-$HOME/work/aicup_solar_defect}"
SCRIPT="$CODE_PROJECT/IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1.py"; AUDIT="$CODE_PROJECT/IR_PU_ABS_CLUSTER_LOCAL_SEARCH_FINAL_AUDIT_v1.py"; TEST="$CODE_PROJECT/test_IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1.py"
GOLDEN="$PROJECT/experiments/ir_hotspot_k_expansion_audit_v1_0_3/public_A_GOLDEN_K1000/SUBMISSION_HOTSPOT_KEXP_A_GOLDEN_K1000.json"
FULLDIR="$PROJECT/experiments/ir_pu_abs_cluster_top1000_submission_build_v1"; FULL701="$FULLDIR/SUBMISSION_PU_ABS_CLUSTER_TOP1000_READY.json"; CROSSWALK="$FULLDIR/ANCHOR_MODEL_CROSSWALK.csv"
CHAMPION="$PROJECT/experiments/ir_drp_next3_singletons_build_v1/SUBMISSION_DRP_NEXT3_SINGLETON_MINCHAMP_READY.json"
ABS20="$PROJECT/experiments/ir_pu_abs_cluster_tomorrow3_build_v1/SUBMISSION_B_CHAMPION_ABS20_K1004_READY.json"
OUT="$PROJECT/experiments/ir_pu_abs_cluster_local_search_build_v1"
banner "$STAGE v1.0.0"; printf 'PROJECT=%s\nCODE_PROJECT=%s\nOUT=%s\n' "$PROJECT" "$CODE_PROJECT" "$OUT"; echo "CANDIDATES=ABS15 ABS18 ABS22 ABS25 ABS27; Public best reference=ABS20"
banner "1. REQUIRED FILES + FROZEN SHA + SYNTHETIC"
for f in "$SCRIPT" "$AUDIT" "$TEST" "$GOLDEN" "$FULL701" "$CROSSWALK" "$CHAMPION" "$ABS20" "$CHECKER" "$TEST_IMAGES"; do req "$f"; done
chk "Golden K1000" "$GOLDEN" "$EXPECTED_GOLDEN_SHA"; chk "Full701" "$FULL701" "$EXPECTED_FULL701_SHA"; chk "Original champion" "$CHAMPION" "$EXPECTED_CHAMPION_SHA"; chk "Public-best ABS20" "$ABS20" "$EXPECTED_ABS20_SHA"
"$PYTHON" -m py_compile "$SCRIPT" "$AUDIT" "$TEST"; "$PYTHON" "$TEST"
COMMON=(--golden-json "$GOLDEN" --full701-json "$FULL701" --champion-json "$CHAMPION" --abs20-json "$ABS20" --crosswalk-csv "$CROSSWALK" --out-dir "$OUT" --expect-golden-sha256 "$EXPECTED_GOLDEN_SHA" --expect-full701-sha256 "$EXPECTED_FULL701_SHA" --expect-champion-sha256 "$EXPECTED_CHAMPION_SHA" --expect-abs20-sha256 "$EXPECTED_ABS20_SHA")
banner "2. PRECHECK / EXACT ABS20 + LOCAL BRACKET"
rm -rf "$OUT"; mkdir -p "$OUT"; "$PYTHON" -u "$SCRIPT" "${COMMON[@]}" --precheck
banner "3. BUILD FIVE FROZEN CANDIDATES + INTERNAL CHECKER"
"$PYTHON" -u "$SCRIPT" "${COMMON[@]}" --checker "$CHECKER" --test-images "$TEST_IMAGES" --overwrite
banner "4. SECOND OFFICIAL CHECK + INDEPENDENT AUDIT"
for spec in \
  "25:SUBMISSION_A_CHAMPION_ABS25_K1004_READY.json" \
  "15:SUBMISSION_B_CHAMPION_ABS15_K1004_READY.json" \
  "18:SUBMISSION_C_CHAMPION_ABS18_K1004_READY.json" \
  "22:SUBMISSION_D_CHAMPION_ABS22_K1004_READY.json" \
  "27:SUBMISSION_E_CHAMPION_ABS27_K1004_READY.json"; do
  n="${spec%%:*}"; f="${spec#*:}"; req "$OUT/$f"; "$PYTHON" "$CHECKER" --check "$OUT/$f" --test-images "$TEST_IMAGES"; "$PYTHON" "$AUDIT" --champion "$CHAMPION" --candidate "$OUT/$f" --expect-swaps "$n"; done
banner "5. REQUIRED OUTPUT CONTRACT"
for f in PRECHECK.json AUDIT.json MANIFEST.json NEXT_ROUND_DECISION.json FULL701_RANKED_CHANGESET.csv ABS15_SELECTED.csv ABS18_SELECTED.csv ABS22_SELECTED.csv ABS25_SELECTED.csv ABS27_SELECTED.csv SUBMISSION_A_CHAMPION_ABS25_K1004_READY.json SUBMISSION_B_CHAMPION_ABS15_K1004_READY.json SUBMISSION_C_CHAMPION_ABS18_K1004_READY.json SUBMISSION_D_CHAMPION_ABS22_K1004_READY.json SUBMISSION_E_CHAMPION_ABS27_K1004_READY.json; do req "$OUT/$f"; echo "PASS $f"; done
banner "6. FINAL SHA256 / NEXT ROUND"
sha256sum "$OUT"/SUBMISSION_*_READY.json
echo; echo "UPLOAD #1 = A_ABS25"; echo "Then follow NEXT_ROUND_DECISION.json; upload at most 3 total."; echo "MANUAL UPLOAD ONLY."; echo "PASS_IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1"
