# v0.8.4 YOLO architecture recovery hotfix

## Problem fixed
A user can copy the v0.8.3 training scripts into an older v0.8.2 checkout without also copying `configs/yolo11n.yaml`. In that mixed-version state, offline fallback stopped with `Offline YOLO architecture file is missing`.

## Fix
The trainer now resolves offline YOLO11n architecture in this order:

1. local pretrained `.pt` checkpoint (`--weights`, `weights/`, `YOLO_WEIGHTS_DIR`, etc.),
2. project-vendored `configs/yolo11n.yaml`,
3. if the project YAML is missing, the official `cfg/models/11/yolo11.yaml` bundled inside the already-installed `ultralytics` Python package is located and copied to `<run>/yolo_v08_offline/yolo11n.yaml`,
4. only when `--allow-download` is explicitly supplied may Ultralytics download a missing `.pt` checkpoint.

No network request is required for steps 2 or 3.

## Recommended use
Use the complete v0.8.4 package to avoid mixed-version installations. If pretrained `yolo11n.pt` is available locally, prefer `--weights /path/to/yolo11n.pt`. Otherwise the workflow can train from architecture-only initialization.
