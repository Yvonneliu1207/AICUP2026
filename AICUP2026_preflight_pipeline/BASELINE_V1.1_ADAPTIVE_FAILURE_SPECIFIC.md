# v1.1 Adaptive Model Selection + Failure-Specific Curriculum

v1.1 builds directly on the v1.0 group-aware domain-generalization baseline. The detector family stays YOLO11n; the change is in **training policy and model selection**.

## Why v1.1 exists

The v1.0 full run showed three stable facts:

- `finger_failure` was primarily a localization/visibility problem once detected.
- `snail_trail` was primarily a classification-confusion problem after localization.
- the generic Phase-3 fine-line model did not reliably beat the Phase-2 curriculum model on validation metrics.

Therefore v1.1 does **not** force every fine-line class through one identical Phase-3 recipe.

## Training graph

```text
pretrained YOLO11n
      |
      v
Phase 1: base morphology
      |
      v
Phase 2: robust curriculum
      |-------------------------------|
      |                               |
      v                               v
Phase 3F                         Phase 3S
finger localization             snail classification
specialist                      specialist
      |                               |
      |---------------|---------------|
                      v
           Adaptive VAL-only selector
                      |
                      v
                 CHAMPION
                      |
            threshold calibration
                      |
           unseen / mixed / real eval
```

Both specialist branches start from the **same Phase-2 best checkpoint**. The snail branch is not initialized from the finger branch and vice versa, so their effects can be compared cleanly.

## Failure-specific curricula

### Finger-localization branch

Target: increase recall and IoU for `finger_failure` without over-optimizing classification.

Static replay prioritizes:

- weak finger defects,
- small-scale finger defects,
- small bounding boxes,
- blur/downsample/noise/affine cases.

Dynamic mining replays samples when the Phase-2 detector has low best-IoU localization. It does not treat every class confusion as a finger-localization failure.

The default specialist also uses a larger `imgsz=896`, stronger box/DFL weighting, lower classification weighting, and morphology-preserving augmentation.

### Snail-classification branch

Target: separate `snail_trail` from the line-like confusion set:

- `snail_trail`,
- `micro_crack`,
- `finger_failure`.

Static replay includes both positives and contrastive classes. Dynamic mining focuses on localized class confusions and low-confidence correct snail decisions. Pure localization misses are not replayed by default because that would blur the failure definition.

The branch uses stronger classification loss weighting and zero mosaic/mixup.

## Adaptive model selection

Candidates:

1. `phase2_curriculum`
2. `phase3_finger_localization`
3. `phase3_snail_classification`

Each candidate receives its own confidence calibration on the **VAL source groups only**. UNSEEN metrics are not used by the selector.

Default selection features:

- overall VAL E2E recall,
- fine-line E2E recall,
- finger localization recall,
- snail class accuracy given localization,
- Ultralytics mAP50-95 on the same VAL set,
- mean IoU,
- normal specificity.

Hard guardrails:

- preferred candidates must meet Normal FPR <= 5%,
- a specialist cannot win if its overall E2E regresses more than 1.5 percentage points from the best feasible candidate.

The winner is copied to:

```text
<run>/yolo_v11_runs/champion/weights/best.pt
```

and the full decision is stored in:

```text
<run>/yolo_v11_model_selection.json
```

## Generalization policy

The v1.0 source-group rules are preserved:

- clean-source content hashes define groups,
- train/val/unseen source groups are disjoint,
- VAL is used for candidate selection and threshold calibration,
- UNSEEN is report-only,
- optional real EL manifests are evaluation-only.

## Default run

```bash
python scripts/run_v11_yolo.py \
  runs/local_qwen_v11_adaptive_failure_specific \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

For a shorter functional run:

```bash
python scripts/run_v11_yolo.py \
  runs/local_qwen_v11_adaptive_smoke \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt \
  --epochs 40 \
  --skip-mixed-matrix
```

## Important outputs

```text
yolo_v11_dataset/
  dataset_base.yaml
  dataset_curriculum.yaml
  dataset_finger_localization.yaml
  dataset_snail_classification.yaml
  source_group_split.json
  evaluation_metadata.jsonl
  finger_localization_candidates.jsonl
  snail_classification_candidates.jsonl

yolo_v11_runs/
  phase1_base/weights/best.pt
  phase2_curriculum/weights/best.pt
  phase3_finger_localization/weights/best.pt
  phase3_snail_classification/weights/best.pt
  champion/weights/best.pt

yolo_v11_failure_mining.json
yolo_v11_training.json
yolo_v11_model_selection.json
yolo_v11_confidence_sweep.json
yolo_v11_evaluation.json
yolo_v11_mixed_matrix_evaluation.json
```

## How to interpret v1.1

A successful v1.1 run does not require either specialist to win. If Phase 2 remains the champion, that is a valid result: it means the targeted branch did not deliver enough improvement without a general-performance regression. The selector exists specifically to prevent a later fine-tune from being promoted merely because it was trained last.
