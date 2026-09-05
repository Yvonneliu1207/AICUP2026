# v0.8 reference validation performed in packaging environment

The packaging environment does not provide the user's CUDA GPU/Ultralytics training environment, so no fabricated YOLO accuracy is reported.

Validated locally:
- Python compilation of all new v0.8 scripts: PASS
- Existing project tests: 6 passed
- v0.7 mini robustness pipeline used as an export fixture: completed
- v0.8 YOLO exporter: PASS
- Export fixture: 50 accepted defect images + 20 normal hard negatives -> 55 train images / 15 validation images
- Normal hard negatives exported as empty label/background images: PASS
- `dataset.yaml`, `metadata.jsonl`, and `dataset_summary.json`: generated successfully

GPU-dependent steps intentionally left for the user's machine:
- Download/load YOLO11 pretrained weights
- CUDA training
- YOLO validation/prediction
- per-condition robustness evaluation and confidence sweep
