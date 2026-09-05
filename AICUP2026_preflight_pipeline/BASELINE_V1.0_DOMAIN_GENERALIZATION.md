# v1.0 Domain Generalization + Fine-Line Discrimination Baseline

## Why v1.0 exists

v0.9 solved the synthetic-domain detector bottleneck: pretrained YOLO11n + two-stage curriculum produced strong localization, weak-defect robustness, and low normal false-positive rates. The next risk is no longer basic detector capacity; it is whether the result survives a clean-source/background shift and whether the three line-like classes remain separable.

v1.0 therefore changes the experimental contract rather than merely increasing epochs.

## 1. Source-group-aware split

Every synthetic defect and hard-negative normal inherits a `source_image`. v1.0 hashes the content of that clean source and assigns the entire source group to exactly one split:

- `train`: model fitting only;
- `val`: YOLO model selection and confidence calibration;
- `unseen`: report-only holdout, never used for training, early stopping, or threshold selection.

Default full run uses 18 clean panels and deterministically resolves to 12 train / 3 val / 3 unseen groups. `audit_yolo_v10_dataset.py` aborts if any source group overlaps across splits.

This removes the background-family leakage that can occur when synthetic images from one clean panel are randomly split at image level.

## 2. Three-stage training

### Phase 1 — base morphology

Pretrained YOLO11n, moderate augmentation, strongest/medium-visibility defects.

### Phase 2 — robust curriculum

Restores weak examples, oversamples hard classes and hard-negative normals, and reduces geometry augmentation.

### Phase 3 — fine-line discrimination

Starts from Phase-2 `best.pt`, uses very low geometry augmentation, and emphasizes:

- `finger_failure`
- `micro_crack`
- `snail_trail`

All other classes remain as replay samples to reduce catastrophic forgetting.

## 3. Dynamic hard-confusion mining

After Phase 2, v1.0 predicts the unique fine-line training candidates and mines cases where:

- the target is not localized at IoU >= 0.3;
- the localized class is wrong; or
- the correct-class confidence is below the configured threshold.

Those samples are replayed extra times in Phase 3. The audit is written to:

`yolo_v10_confusion_mining.json`

## 4. Calibration without holdout leakage

`sweep_yolo_v10_confidence.py` chooses balanced/strict confidence thresholds **only from the `val` source groups**. It reports `unseen` results at the chosen threshold, but unseen performance never participates in selection.

## 5. Systematic mixed-defect matrix

After training, `build_v10_mixed_matrix.py` generates every ordered primary/secondary class pair on unseen clean-source groups. With 10 classes and two repeats per ordered pair, the default benchmark contains 180 images across 90 pairs.

The primary defect remains the scoring target. The secondary defect is a controlled confounder.

Outputs:

- `yolo_v10_mixed_matrix/metadata.jsonl`
- `yolo_v10_mixed_matrix_evaluation.json`

## 6. Optional real EL benchmark

v1.0 accepts a user-supplied JSONL manifest. Real images are never used for training or threshold selection.

Normal row:

```json
{"image_path":"/data/real/normal_001.png","kind":"normal"}
```

Defect row:

```json
{"image_path":"/data/real/crack_001.png","kind":"defect","defect_type":"micro_crack","bbox_xyxy":[120,80,260,190]}
```

Validate first:

```bash
python scripts/validate_real_eval_manifest.py /path/to/real_eval.jsonl
```

Then pass it to the one-command workflow with `--real-manifest`.

## Recommended full run

```bash
python scripts/run_v10_yolo.py \
  runs/local_qwen_v10_domain_generalization \
  --device 0 \
  --pretrained-policy required
```

If local pretrained weights are available:

```bash
python scripts/run_v10_yolo.py \
  runs/local_qwen_v10_domain_generalization \
  --device 0 \
  --weights /path/to/yolo11n.pt
```

## Recommended engineering targets

These are forward targets, not claimed results:

- source-group leakage = 0;
- val normal FPR <= 5% at balanced threshold;
- unseen normal FPR <= 7%;
- unseen end-to-end recall >= 80%;
- unseen fine-line end-to-end recall >= 75%;
- mixed-matrix end-to-end recall >= 75%;
- val-to-unseen E2E gap <= 10 percentage points.

The first real-data run should be treated as a domain-gap measurement, not expected to match synthetic metrics.
