# v1.2 retest guide

## A. Recommended zero-retrain A/B from the completed v1.1 run

Create a new v1.2 run and link the same Stage 02/03 artifacts:

```bash
mkdir -p runs/local_qwen_v12_reuse_v11

ln -s /absolute/path/to/v11/run/02_generate_synthetic \
  runs/local_qwen_v12_reuse_v11/02_generate_synthetic
ln -s /absolute/path/to/v11/run/03_quality_gate \
  runs/local_qwen_v12_reuse_v11/03_quality_gate
```

Then import the exact v1.1 detector checkpoints and run only the new v1.2 logic:

```bash
python scripts/run_v12_yolo.py \
  runs/local_qwen_v12_reuse_v11 \
  --device 0 \
  --reuse-v11-detectors /absolute/path/to/v11/run
```

This rebuilds the v1.2 dataset metadata, trains the crop-level pairwise classifier, performs native-resolution + multi-fold stable selection, recalibrates confidence, evaluates UNSEEN, and runs the mixed matrix. It does not repeat Phase 1/2/3 detector training.

## B. Full v1.2 training

```bash
python scripts/run_v12_yolo.py \
  runs/local_qwen_v12_stable_pairwise \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

## C. Inspect results

```bash
python scripts/report_v12_adaptive.py runs/local_qwen_v12_reuse_v11
```

Review these files:

```text
yolo_v12_pairwise/dataset_summary.json
yolo_v12_pairwise/training_report.json
yolo_v12_model_selection.json
yolo_v12_confidence_sweep.json
yolo_v12_evaluation.json
yolo_v12_mixed_matrix_evaluation.json
```

The expected console output for candidate selection includes candidate `imgsz`, E2E, FPR, FingerLoc, SnailCls, mAP50-95, fold mean/std, and final stable score.

## D. Important interpretation

- UNSEEN is report-only and must not be used to tune the pairwise probability threshold, detector confidence threshold, or champion.
- A Phase-2 champion again is not a failure; it means the new mechanisms correctly rejected changes that were not stably better.
- The crop-level pairwise classifier is an auxiliary experiment, not a replacement for real EL validation.
