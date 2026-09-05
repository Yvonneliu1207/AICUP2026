# v0.8 YOLO Robust Detector Baseline

## Goal
v0.8 replaces the v0.7 reference subtraction + RandomForest detector with a real object detector (Ultralytics YOLO11) while preserving the validated Qwen3-VL Quality Gate and v0.6/v0.7 robustness generator.

## Design
- 10 bbox defect classes: broken_cell, dead_cell, delamination, discoloration, finger_failure, hotspot, micro_crack, pid, snail_trail, solder_failure.
- `normal` is **not** an 11th bbox class. Normal/hard-negative images are YOLO background images with empty label files.
- Qwen3-VL remains the synthetic Quality Gate before detector training.
- Robustness metadata are preserved in `yolo_v08_dataset/metadata.jsonl` so evaluation can be broken down by weak defect, blur, noise, affine, downsample, mixed defects, etc.
- Confidence sweep reports the trade-off among defect classification, Recall@IoU>=0.3 and Normal FPR.

## Recommended first run
- 500 defect images
- 200 normal hard negatives
- YOLO11n, 120 epochs, imgsz 768
- Start with `conf=0.25`; choose the final operating threshold only after reviewing the confidence sweep.

## v0.7 reference values to beat
- threshold 0.70: Defect recall 85.0%, Normal FPR 5.0%, but RF defect class accuracy only 36.7%.
- robustness localization remained weak: affine/downsample/mixed Recall@0.3 = 0%; blur = 11.1%; weak_defect = 25%.

## v0.8 success targets
- Nominal Recall@0.3 >= 75%
- Weak defect Recall@0.3 >= 60%
- Blur Recall@0.3 >= 60%
- Affine Recall@0.3 >= 60%
- Downsample Recall@0.3 >= 60%
- Mixed defect Recall@0.3 >= 50%
- Normal FPR <= 5% at the selected confidence threshold
- Per-class localization and classification should improve substantially over RF, not merely reduce FPR by rejecting more images.

## Important interpretation
This remains a synthetic/robustness engineering baseline, not an official competition benchmark. The next major domain-gap reduction should use real clean/defect EL or RGB images once available.


## v0.8.3 offline initialization note
The robust detector workflow is now offline-safe. A local `yolo11n.pt` is preferred; pass it with `--weights /path/to/yolo11n.pt` or place it under `weights/`. If no checkpoint is available, the training script uses the vendored `configs/yolo11n.yaml` architecture and trains from scratch instead of contacting GitHub. `--allow-download` explicitly restores Ultralytics automatic checkpoint download behavior.
