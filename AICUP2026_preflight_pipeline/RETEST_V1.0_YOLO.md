# v1.0 retest guide

## 1. Install / verify

```bash
pip install -r requirements-yolo.txt
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

## 2. Formal clean v1.0 run

```bash
rm -rf runs/local_qwen_v10_domain_generalization
python scripts/run_v10_yolo.py \
  runs/local_qwen_v10_domain_generalization \
  --device 0 \
  --pretrained-policy required
```

Default workload:

- 18 clean/mock source panels;
- 1200 synthetic defects;
- 1200 hard-negative normals;
- local Qwen quality gate;
- source-group-aware train/val/unseen split;
- 70 + 50 + 25 YOLO epochs;
- dynamic fine-line confusion mining;
- val-only confidence calibration;
- unseen-background evaluation;
- 90-pair mixed-defect matrix.

## 3. Reuse compatible Stage 02/03 artifacts

For a fast ablation, v1.0 can reuse an existing accepted manifest + hard-negative manifest as long as their `source_image` files still exist and there are at least three distinct clean-source groups. Link/copy them into the new run directory, then run with `--no-auto-prepare`.

The v1.0 exporter ignores the old per-image train/test split and creates its own source-group split.

## 4. Quick training smoke test

```bash
python scripts/run_v10_yolo.py \
  runs/local_qwen_v10_domain_generalization \
  --device 0 \
  --epochs 30 \
  --skip-mixed-matrix
```

The total override is divided across all three phases according to the default 70:50:25 ratio.

## 5. Optional real benchmark

```bash
python scripts/validate_real_eval_manifest.py /data/real_eval.jsonl
python scripts/run_v10_yolo.py \
  runs/local_qwen_v10_domain_generalization \
  --device 0 \
  --pretrained-policy required \
  --real-manifest /data/real_eval.jsonl
```

## 6. Reports to preserve / send for review

```text
yolo_v10_dataset_audit.json
yolo_v10_training.json
yolo_v10_confusion_mining.json
yolo_v10_confidence_sweep.json
yolo_v10_evaluation.json
yolo_v10_mixed_matrix_evaluation.json
yolo_v10_runs/phase1_base/results.csv
yolo_v10_runs/phase2_curriculum/results.csv
yolo_v10_runs/phase3_fine_line/results.csv
```

Summary command:

```bash
python scripts/report_v10_generalization.py runs/local_qwen_v10_domain_generalization
```
