# v0.9 Pretrained + Hard-Class Curriculum Baseline

## Why v0.9 exists

The v0.8 scratch-50 YOLO11n run established that an object detector is the correct direction: nominal, affine, downsample, mixed-defect and vignetting robustness improved sharply relative to the RF smoke detector. The remaining weaknesses were concentrated in fine/weak morphology: `finger_failure` was not learned, `snail_trail` and `hotspot` remained weak, and `weak_defect` recall did not improve.

Observed v0.8 scratch-50 reference:

- Ultralytics validation: P=0.519, R=0.524, mAP50=0.553, mAP50-95=0.347.
- end-to-end robustness evaluator: overall 53.5%, nominal 72.9%, affine 66.7%, blur 40.0%, downsample 50.0%, mixed defect 47.4%, weak defect 25.0%.
- hard classes: finger_failure 0%, snail_trail 20%, hotspot 33.3%.
- normal FPR: 4% at the evaluator operating point; confidence sweep showed 67.7% end-to-end recall with 4% FPR at conf=0.15.

## v0.9 design

### 1. Pretrained-first initialization

`configs/yolo.v09.yaml` defaults to `pretrained_policy: preferred`.

Resolution order:

1. explicit `--weights /path/to/yolo11n.pt`;
2. local `yolo11n.pt` in current/project/weights/run locations;
3. Ultralytics pretrained download;
4. if policy is `preferred` and download fails, explicit architecture-scratch fallback;
5. if policy is `required`, failure to obtain pretrained weights aborts the experiment.

For a publication/competition A/B run, use `--pretrained-policy required` so the experiment cannot silently change initialization mode.

### 2. Two-stage curriculum

Phase 1 (`phase1_base`):

- nominal and medium-visibility defects;
- severe weak examples (`robustness_defect_keep < 0.55`) are withheld;
- moderate augmentation.

Phase 2 (`phase2_curriculum`):

- starts from Phase-1 `best.pt`;
- all training defects are restored;
- hard classes are oversampled;
- weak/very-weak examples are oversampled;
- compound hard-negative backgrounds are oversampled;
- geometry augmentation is reduced to protect fine line morphology.

Default repeat factors:

- finger_failure x4
- snail_trail x3
- hotspot x3
- micro_crack x2
- broken_cell x2
- weak examples at least x2
- very weak (`keep<=0.45`) at least x3

### 3. Thin-defect annotation contract

The image/mask/Qwen records are unchanged. Only YOLO training/evaluation boxes receive extra context:

- finger_failure: +6 px horizontal / +8 px vertical
- snail_trail: +5 / +6
- micro_crack: +4 / +4
- solder_failure: +3 / +3

This avoids nearly degenerate detection boxes without artificially strengthening image pixels.

### 4. Larger normal validation

Default generation:

- 800 defect images
- 800 hard-negative normal images
- 80/20 defect split
- 37.5/62.5 normal split => approximately 300 normal train / 500 normal validation

Normal images remain empty YOLO labels/background, not an 11th object class.

### 5. Metric decomposition

v0.9 no longer conflates recognition and localization. It reports:

- `LocalizationRecall@0.3`: any predicted class overlaps GT at IoU>=0.3.
- `End2EndRecall@0.3`: correct class overlaps GT at IoU>=0.3.
- `ClsAcc|Localized`: class correctness among samples that were localized.
- `MeanIoU(any)`: localization quality independent of class.
- normal FPR.

A localized confusion matrix is also written into `yolo_v09_evaluation.json`.

## Suggested v0.9 targets

These are engineering targets, not guaranteed outcomes:

- mAP50 >= 0.65
- mAP50-95 >= 0.40
- nominal end-to-end recall >= 80%
- weak-defect end-to-end recall >= 45%
- finger_failure >= 40%
- snail_trail >= 45%
- hotspot >= 50%
- balanced normal FPR <= 5%
- strict normal FPR <= 2%

## Main commands

```bash
python scripts/run_v09_yolo.py \
  runs/local_qwen_v09_pretrained_curriculum \
  --device 0 \
  --pretrained-policy required
```

Manual steps:

```bash
python scripts/export_yolo_v09_dataset.py runs/local_qwen_v09_pretrained_curriculum
python scripts/audit_yolo_v09_dataset.py runs/local_qwen_v09_pretrained_curriculum
python scripts/train_yolo_v09.py runs/local_qwen_v09_pretrained_curriculum --device 0 --pretrained-policy required
python scripts/evaluate_yolo_v09.py runs/local_qwen_v09_pretrained_curriculum
python scripts/sweep_yolo_v09_confidence.py runs/local_qwen_v09_pretrained_curriculum
```
