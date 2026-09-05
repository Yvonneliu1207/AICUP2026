# HOTFIX v0.8.5 - Missing YOLO Training Config Recovery

## Problem

When users copied only the newer `train_yolo_v08.py` into an older v0.8.2 tree, the trainer could fail with:

```text
FileNotFoundError: configs/yolo.v08.yaml
```

This is a version-mixing issue: the newer offline-safe trainer expects the packaged YOLO training config, while the older working tree may not contain it.

## Fix

`train_yolo_v08.py` now has built-in v0.8 training defaults. If `configs/yolo.v08.yaml` is missing, it will:

1. create `configs/` if needed;
2. write a default `configs/yolo.v08.yaml`;
3. continue training with those defaults.

This is in addition to the v0.8.4 recovery path for missing `configs/yolo11n.yaml`.

## Practical effect

The trainer can now recover from both common version-mixing failures:

- missing `configs/yolo.v08.yaml`;
- missing `configs/yolo11n.yaml`.

If no local `yolo11n.pt` exists and downloads are disabled, it falls back to architecture-only YOLO11n initialization without contacting GitHub.
