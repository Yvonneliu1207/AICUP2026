# v0.8.6 YOLO Ray/NumPy compatibility hotfix

## Symptom

YOLO reaches Ultralytics Trainer construction and fails while importing Ray Tune with:

```text
AttributeError: module 'numpy' has no attribute 'bool8'
```

## Root cause

Ray Tune is an optional Ultralytics integration and is not used by this baseline. An installed older Ray release can still reference `np.bool8`, which is absent in NumPy 2.x. Ultralytics loads integration callbacks when Trainer is constructed, so merely having the incompatible Ray package installed can abort normal YOLO training.

## Fix

- Ray Tune integration is disabled by default inside `train_yolo_v08.py` before Trainer construction.
- No NumPy downgrade is required.
- `--enable-raytune` is available for users who really need Ray Tune. When enabled, v0.8.6 installs a process-local `np.bool8 = np.bool_` compatibility alias before Ray is imported.
- `run_v08_yolo.py` forwards `--enable-raytune`.
- Training metadata records the integration state.

## Recommended command

```bash
python scripts/run_v08_yolo.py \
  runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --epochs 50
```

Do **not** add `--enable-raytune` for the AICUP baseline.

## Immediate workaround on an older tree

If you do not want to replace the scripts yet, this persistent Ultralytics setting normally avoids importing Ray Tune:

```bash
yolo settings raytune=False
```

Then rerun training. v0.8.6 is still preferred because it enforces the setting inside the training process and records it.
