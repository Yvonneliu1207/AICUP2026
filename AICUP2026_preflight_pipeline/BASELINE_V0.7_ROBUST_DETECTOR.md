# v0.7 Robust Detector Baseline

v0.7 keeps the v0.6 robustness generator and changes the detector side rather than making synthetic defects easier.

## Main changes

- Adds an explicit `normal` class from degraded hard negatives.
- Splits hard negatives into normal training / mining / calibration pools.
- Performs hard-negative mining and retraining when a normal sample is classified as a defect.
- Calibrates `P(any defect) = 1 - P(normal)` against a held-out normal pool.
- Emits `detector_calibration.json` and `hard_negative_mining.jsonl`.
- Treats a defect-eval image rejected as normal as a real false negative in stage 09.
- Adds threshold-sweep reporting so FPR and defect recall can be traded off explicitly.
- Adds an Ultralytics YOLO dataset exporter. The RF remains the executable reference adapter; YOLO training is optional and requires an external `ultralytics` install/GPU.

## Qwen test

```bash
rm -rf runs/local_qwen_v07_robust_detector
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.v07-robust-detector.yaml
python scripts/report_quality_by_class.py runs/local_qwen_v07_robust_detector
python scripts/report_detector_robustness.py runs/local_qwen_v07_robust_detector
python scripts/evaluate_hard_negatives.py runs/local_qwen_v07_robust_detector
python scripts/sweep_detector_thresholds.py runs/local_qwen_v07_robust_detector
```

## Optional YOLO export

```bash
python scripts/export_yolo_dataset.py runs/local_qwen_v07_robust_detector
pip install ultralytics
# Example only; tune image size/batch/epochs for your GPU.
yolo detect train data=runs/local_qwen_v07_robust_detector/yolo_dataset/dataset.yaml model=yolo11n.pt imgsz=768 epochs=80
```
