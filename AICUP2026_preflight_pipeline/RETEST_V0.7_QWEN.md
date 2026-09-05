# v0.7 Local Qwen / Robust Detector Retest

```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
rm -rf runs/local_qwen_v07_robust_detector
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.v07-robust-detector.yaml
python scripts/report_quality_by_class.py runs/local_qwen_v07_robust_detector
python scripts/report_detector_robustness.py runs/local_qwen_v07_robust_detector
python scripts/evaluate_hard_negatives.py runs/local_qwen_v07_robust_detector
python scripts/sweep_detector_thresholds.py runs/local_qwen_v07_robust_detector
```

Inspect:
- `06_train_smoke_detector/detector_calibration.json`
- `06_train_smoke_detector/hard_negative_mining.jsonl`
- `09_evaluate/hard_negative_report.json`
- `09_evaluate/threshold_sweep.json`

The default threshold remains 0.65. The calibration stage emits a recommendation but does not silently apply it unless `detector.use_calibrated_threshold: true` is set.

Optional YOLO11 track:
```bash
python scripts/export_yolo_dataset.py runs/local_qwen_v07_robust_detector
pip install ultralytics
python scripts/train_yolo_baseline.py runs/local_qwen_v07_robust_detector --model yolo11n.pt --epochs 80 --imgsz 768 --batch 8
```
