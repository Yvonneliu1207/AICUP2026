# v1.1 Build Validation

This package was validated in the build environment without claiming a real CUDA/Ultralytics training result.

## Static and unit tests

```text
python -m compileall -q aicup_pipeline scripts tests   PASS
pytest -q                                               32 passed
PYTHONPATH=. pytest -q                                  32 passed
```

## Mini preflight smoke test

Config:

```text
configs/pipeline.demo.v11-mini.yaml
```

Observed:

```text
clean source groups        6
synthetic defects          90
hard negatives             90
Qwen-mock accepted         90/90
source groups              4 train / 1 val / 1 unseen
source leakage             0
```

The v1.1 exporter successfully created all four trainable datasets:

```text
dataset_base.yaml
dataset_curriculum.yaml
dataset_finger_localization.yaml
dataset_snail_classification.yaml
```

Example mini counts confirmed the failure-specific policies differ:

```text
finger-localization branch:
  finger_failure 53
  normal         18

snail-classification branch:
  snail_trail    31
  finger_failure 21
  micro_crack     6
  normal         15
```

These are smoke-test counts only; they are not model-accuracy results.

## Selector validation

Unit tests verify:

- the selector's overall-E2E regression guard,
- VAL-only candidate scoring logic,
- missing specialist classes in tiny VAL sets do not become artificial zero scores,
- four training phases are created with independent finger/snail branches.

## Not executed in the build environment

No real GPU training was executed here. Therefore this package does not claim v1.1 mAP, unseen E2E, FPR, or specialist gains. Those metrics must be produced on the user's CUDA/Ultralytics environment.

## Mixed-matrix construction smoke test

The mini source-group split was also used to build the v1.1 systematic mixed benchmark:

```text
ordered primary->secondary pairs  90
repeats per pair                   2
total mixed images               180
```

Only benchmark construction was validated in this environment; no real YOLO accuracy is claimed from the fake/smoke inference harness.


## Failure-mining unit validation

A focused test verifies that the two dynamic mining policies are behaviorally different:

```text
finger candidate: spatial miss -> low_localization_iou -> replayed
snail candidate: localized as micro_crack -> snail_class_confusion -> replayed
```

The configured replay counts were also verified.

## End-to-end orchestration smoke harness

A fake-Ultralytics harness was used only to validate orchestration contracts (not accuracy):

```text
mini Stage 00-05                 PASS
base/curriculum export           PASS
Phase 1/2 training calls         PASS
independent finger branch        PASS
independent snail branch         PASS
adaptive champion selection      PASS
champion copy                    PASS
VAL-only threshold calibration   PASS
unseen report path               PASS
mixed-matrix build/eval path     PASS
summary report                   PASS
```

Any 100% values produced by that fake harness are synthetic tool-contract checks and must not be interpreted as detector performance.
