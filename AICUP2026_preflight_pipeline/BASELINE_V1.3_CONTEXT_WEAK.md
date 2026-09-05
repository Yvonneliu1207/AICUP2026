# v1.3 — Context-Aware Fine-Line Expert + Weak-Signal Curriculum

## Why v1.3 exists

v1.2 established three useful negative/positive results on the current group-aware synthetic benchmark:

- Phase-2 remained the stable champion.
- Native 896 inference improved strict localization quality for the finger specialist but did not recover finger detection/generalization recall.
- The 96x96 HOG/SVM pairwise reclassifier reduced end-to-end performance and therefore must not be deployed.
- The remaining repeatable failure modes are: unseen `finger_failure` localization, `snail_trail` fine-grained classification, and very-weak/low-SNR defects.

v1.3 changes the representation and the data, not merely the number of specialist epochs.

## Architecture

```text
Pretrained YOLO11n
      |
      +--> Phase 1: base morphology
      |
      +--> Phase 2: robust curriculum --------------------+
      |                                                   |
      |                                                   +--> candidate: Phase2
      |
      +--> Phase 3W: genuinely perturbed weak-signal -----+--> candidate: WeakSignal
                                                          |
TRAIN-only fine-line GT crops                             |
      |                                                   |
      +--> 2-view context CNN (224x224) ------------------+
              context scale 3.2x                           |
              tight scale 1.4x                             |
                                                          v
                                           VAL-only stable selection
                                      detector x {no expert, context expert}
                                                          |
                                           source-group fold stability
                                                          |
                                                      CHAMPION
                                                          |
                                         confidence calibration on VAL
                                                          |
                                        UNSEEN + mixed matrix report-only
```

## 1. Weak-signal detector branch

Unlike v1.0-v1.2 class repetition, v1.3 creates new train images for selected weak/finger cases. Inside the defect ROI it attenuates high-frequency contrast toward a locally blurred background and optionally applies mild blur, downsample-upsample, gamma and noise. The bounding box and class remain unchanged.

Selection priority includes:

- `finger_failure`
- very-weak rows (`weak_keep <= 0.45`)
- medium weak rows (`weak_keep < 0.60`)
- small-scale defects
- blur/downsample/noise stress cases

Every original TRAIN defect is still present once in Phase 3W. Generated variants are additional images, not repeated links to the same pixels.

## 2. Context-aware learned expert

The classical HOG/SVM path remains in historical v1.2 files but is not used by v1.3.

The v1.3 expert is a compact PyTorch CNN receiving two grayscale views of the same detector box:

- context view: approximately 3.2x the detected region
- tight view: approximately 1.4x the detected region

Both are resized to 224x224. This allows the expert to learn local morphology together with grid/cell surroundings.

The expert handles only:

- `finger_failure`
- `micro_crack`
- `snail_trail`

It never creates detections and never changes boxes. It may only relabel an already detected fine-line box.

## 3. Conservative learned-expert gate

The expert is not automatically trusted. VAL searches a gate over:

- minimum expert probability
- minimum probability margin over the second class
- maximum detector confidence allowed to be overridden

A detector prediction is relabeled only when all gate conditions are met. If the learned expert hurts E2E, its candidate is rejected.

## 4. TRAIN / VAL / UNSEEN contract

- YOLO fits TRAIN groups.
- Context CNN fits only TRAIN source groups.
- A group-disjoint subset of TRAIN groups is used for context-CNN early stopping.
- VAL is used for context-gate tuning, confidence thresholding and champion selection.
- UNSEEN is report-only.
- Real EL manifest remains report-only.

The internal context-dev split is class-preserving: a source group is not held out if doing so would remove a fine-line class entirely from expert TRAIN.

## 5. Stable champion selection

Candidate family in a full v1.3 run:

1. Phase2
2. Phase2 + ContextExpert
3. Phase3WeakSignal
4. Phase3WeakSignal + ContextExpert

For the fast reuse experiment only the first two exist, intentionally isolating the value of the learned context representation.

The stable score includes:

- overall E2E
- fine-line E2E
- finger localization
- snail classification given localization
- very-weak E2E
- detector mAP50-95
- mean IoU
- normal specificity
- source-group fold stability penalty

The existing overall-E2E regression guard and normal-FPR constraint remain active.

## 6. Storage behavior

Base and Phase-2 repeated images use hardlinks on the same filesystem and symlinks across filesystems. Only new weak-signal variants occupy additional image bytes. This prevents curriculum repetition from multiplying disk use.

## 7. Recommended experiment order

First run a clean representation A/B using the exact v1.2 Phase-2 checkpoint. This asks only whether the learned context expert improves fine-line classification without changing the detector.

Then run the full v1.3 detector training using the same Stage 02/03 artifacts. This asks whether genuinely new weak-signal variants improve finger/very-weak detection.

Do not claim real-domain generalization until a real EL manifest is evaluated.
