# v0.8.3 YOLO offline-model hotfix

## Problem fixed
v0.8.2 successfully prepared the Qwen/generation artifacts and exported the YOLO dataset, but `YOLO("yolo11n.pt")` caused Ultralytics to download the pretrained checkpoint from GitHub whenever the checkpoint was not already present locally. In offline/DNS-restricted environments this stopped the workflow before training.

## New behavior
`train_yolo_v08.py` is now offline-safe by default:

1. If a local pretrained checkpoint exists, it is used.
2. You can explicitly select a local checkpoint with `--weights /path/to/yolo11n.pt`.
3. If the requested `.pt` is missing and downloads are not allowed, v0.8.3 falls back to the vendored `configs/yolo11n.yaml` architecture and trains from scratch. No network request is made.
4. If internet access is intentionally available, pass `--allow-download` to retain Ultralytics' automatic checkpoint download behavior.

The runner forwards both `--weights` and `--allow-download`.

## Recommended modes

### Offline, pretrained (recommended if you have the checkpoint)
```bash
python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

### Offline, no checkpoint available
```bash
python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust --device 0
```
This automatically uses `configs/yolo11n.yaml` and trains from scratch.

### Online, permit Ultralytics download
```bash
python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --allow-download
```

## Important interpretation
Training from scratch is a functional fallback, not an equivalent replacement for pretrained initialization. For the competition baseline, a local pretrained YOLO11 checkpoint is preferred whenever possible.
