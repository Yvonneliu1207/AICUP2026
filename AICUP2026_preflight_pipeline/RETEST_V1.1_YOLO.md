# v1.1 Retest Guide

## 1. Environment

```bash
cd AICUP2026_preflight_pipeline
pip install -r requirements-yolo.txt
export PYTHONPATH="$PWD"
pytest -q
```

Confirm the local Qwen endpoint if a fresh Stage 00-05 run is required:

```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

## 2. Recommended full run

Use the same pretrained YOLO11n checkpoint used for v1.0 when possible so the comparison isolates v1.1 training policy.

```bash
python scripts/run_v11_yolo.py \
  runs/local_qwen_v11_adaptive_failure_specific \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

Expected default epoch budget:

- Phase 1: 70
- Phase 2: 50
- Phase 3F finger localization: 20
- Phase 3S snail classification: 20

The two Phase-3 branches start independently from the same Phase-2 checkpoint.

## 3. Reuse compatible Stage 02/03 data

For an A/B test against v1.0 data, the accepted defect and hard-negative manifests may be linked into a new v1.1 run directory. This avoids another Qwen Quality Gate pass while keeping v1.1 detector artifacts separate.

```bash
mkdir -p runs/local_qwen_v11_reuse_v10
ln -s /absolute/path/to/v10/run/02_generate_synthetic runs/local_qwen_v11_reuse_v10/02_generate_synthetic
ln -s /absolute/path/to/v10/run/03_quality_gate runs/local_qwen_v11_reuse_v10/03_quality_gate

python scripts/run_v11_yolo.py \
  runs/local_qwen_v11_reuse_v10 \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

## 4. Inspect adaptive selection

```bash
python scripts/select_yolo_v11_champion.py \
  runs/local_qwen_v11_adaptive_failure_specific \
  --device 0
```

Read:

```text
yolo_v11_model_selection.json
```

Check that:

- `selection_scope` is `val_only`,
- `unseen_used_for_selection` is `false`,
- all three candidate checkpoints are listed,
- candidates report their own calibrated threshold and Normal FPR,
- the selected champion satisfies the regression guard unless no candidate satisfies the configured constraints.

## 5. Inspect failure mining

```text
yolo_v11_failure_mining.json
```

Finger branch should report localization-driven reasons such as:

```text
low_localization_iou
```

Snail branch should report classification-driven reasons such as:

```text
snail_class_confusion
low_snail_confidence
```

## 6. Final champion calibration and evaluation

```bash
python scripts/sweep_yolo_v11_confidence.py runs/local_qwen_v11_adaptive_failure_specific
python scripts/evaluate_yolo_v11.py runs/local_qwen_v11_adaptive_failure_specific --use-balanced
python scripts/report_v11_adaptive.py runs/local_qwen_v11_adaptive_failure_specific
```

The final sweep/evaluation defaults to:

```text
yolo_v11_runs/champion/weights/best.pt
```

not to whichever specialist trained last.

## 7. Mixed-defect benchmark

```bash
python scripts/build_v11_mixed_matrix.py runs/local_qwen_v11_adaptive_failure_specific
python scripts/evaluate_v11_mixed_matrix.py runs/local_qwen_v11_adaptive_failure_specific
```

## 8. Optional real EL benchmark

Validate the manifest first:

```bash
python scripts/validate_real_eval_manifest.py /path/to/real_eval.jsonl
```

Then:

```bash
python scripts/evaluate_yolo_v11.py \
  runs/local_qwen_v11_adaptive_failure_specific \
  --use-balanced \
  --real-manifest /path/to/real_eval.jsonl
```

Real rows are never used for training, adaptive candidate selection, or confidence calibration.

## 9. What to send back for review

The most useful files/log sections are:

```text
yolo_v11_dataset_audit.json
yolo_v11_failure_mining.json
yolo_v11_training.json
yolo_v11_model_selection.json
yolo_v11_confidence_sweep.json
yolo_v11_evaluation.json
yolo_v11_mixed_matrix_evaluation.json
```
