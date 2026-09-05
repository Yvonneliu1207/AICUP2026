# v1.2 — Multi-Split Stable Selection + Resolution-Aware Inference + Confusion-Pair Learning

## Motivation

v1.1 correctly retained Phase 2 as champion, but the experiment exposed three issues that should be fixed before increasing model capacity:

1. the finger specialist was trained/validated at 896 while downstream custom inference could fall back to an implicit Ultralytics prediction resolution;
2. champion selection depended on only three VAL source groups, so per-class percentages could move sharply when only one or two images changed;
3. snail-trail remained a localized classification problem and simple class oversampling did not improve it.

v1.2 therefore treats **evaluation contract and selection stability as first-class model components**.

## 1. Resolution contract

Every detector candidate carries its native inference resolution from its training report. `predict_raw()` requires `imgsz`; implicit Ultralytics defaults are not used by v1.2 code paths.

The same champion `imgsz` is written to `yolo_v12_model_selection.json` and reused for:

- candidate E2E/FPR calibration;
- Ultralytics mAP validation;
- final confidence sweep;
- VAL/UNSEEN/real evaluation;
- mixed-defect matrix evaluation;
- deployment metadata.

This specifically makes the 896-pixel finger branch comparable without silently evaluating it at another resolution.

## 2. VAL source-group stability

UNSEEN remains report-only. Within VAL, complete source groups are assigned deterministically to up to three selection folds. Each candidate gets:

- pooled VAL score;
- fold mean score;
- fold score standard deviation;
- stability-adjusted score = `mean - penalty * std`.

The final selection score combines pooled performance and stability. This does not create new independent data, but it reduces the chance that one favorable source group determines the champion.

## 3. Fine-line confusion-pair reclassifier

A lightweight crop classifier is trained only on TRAIN source groups for:

- `finger_failure`
- `micro_crack`
- `snail_trail`

It uses CLAHE-normalized HOG + gradient/morphology profile features with a class-balanced RBF SVM. Four deterministic training augmentations are used by default. VAL determines whether the reclassifier variant should be selected; UNSEEN never trains or selects it.

The reclassifier only changes a fine-line detection's class label. It does **not** create detections, change bounding boxes, or alter detector confidence, so normal-image FPR is structurally unchanged by the reclassification step.

Pairwise probability thresholds `[0.50, 0.58, 0.65, 0.72]` are calibrated on VAL and stored as part of the champion contract when a pairwise candidate wins.

## 4. Candidate pool

When the pairwise model is available, selection compares six candidates:

- Phase 2
- Phase 2 + pairwise
- Finger specialist
- Finger specialist + pairwise
- Snail specialist
- Snail specialist + pairwise

The existing normal-FPR constraint and maximum overall-E2E regression guard are retained.

## 5. Recommended first experiment

The highest-value first v1.2 experiment is to reuse the exact v1.1 detector checkpoints and Stage 02/03 data. This holds the detector constant and measures only:

- explicit-resolution correction;
- stable source-group selection;
- pairwise reclassification.

If that improves or changes the champion, retrain the full v1.2 detector workflow afterward.

## 6. Success criteria

Do not judge v1.2 only by mAP. Review:

- champion identity and native `imgsz`;
- pooled VAL E2E/FPR;
- fold score mean and standard deviation;
- UNSEEN E2E/FPR and VAL→UNSEEN gap;
- finger localization on VAL and UNSEEN;
- snail `Cls|Localized` on VAL and UNSEEN;
- whether a pairwise candidate is selected;
- pairwise VAL vs UNSEEN crop-classification confusion matrices;
- mixed matrix `snail_trail` and `finger_failure` rows.

A pairwise model that does not win is a valid result; adaptive selection is intentionally designed to reject it.
