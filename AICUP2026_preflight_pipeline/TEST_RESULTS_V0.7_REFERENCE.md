# v0.7 Reference Smoke Test

The executable reference adapter was tested with deterministic mock VLM data. It is intentionally **not** presented as a competition-quality detector.

Mini run: 50 robustness defect samples + 20 normal hard negatives.

- 10 defect classes + explicit normal class = 11 classes in detector training.
- Normal training samples: 12.
- Hard-negative mining found 1 false-positive sample and oversampled it for retraining.
- Runtime defect threshold: 0.65 (calibrated threshold is advisory by default).
- All 11 pipeline stages completed.
- The lightweight RF detector still performs poorly on robust defect classification/localization; this is expected and is the reason v0.7 also ships YOLO export/training helpers.
- Hard-negative reference FPR at 0.65: 10% on only 20 samples; threshold sweep correctly shows the recall/FPR trade-off.
- Unit tests: 6 passed.

The meaningful local test is therefore:
1. Qwen quality report on 300 robust defect samples.
2. v0.7 normal-aware RF vs v0.6 RF FPR/recall comparison.
3. Optional YOLO11 baseline trained from the exported dataset.
