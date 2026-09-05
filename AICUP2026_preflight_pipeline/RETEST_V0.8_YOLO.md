# v0.8.4 local Qwen3-VL + YOLO11 retest

## 1. Install
```bash
pip install -r requirements-yolo.txt
```

## 2. Verify Qwen endpoint
```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

## 3. Recommended one-command workflow
v0.8.4 prepares Stage 00-05 when required manifests are absent and is offline-safe for YOLO model initialization.

```bash
rm -rf runs/local_qwen_v08_yolo_robust
python scripts/run_v08_yolo.py \
  runs/local_qwen_v08_yolo_robust \
  --device 0
```

Execution order:
```text
00_bootstrap_data -> 01_data_profile -> 02_generate_synthetic
-> 03_quality_gate -> 04_vlm_instruction_data -> 05_build_rag
-> YOLO export -> YOLO train -> robustness evaluation -> confidence sweep
```

If `yolo11n.pt` is not present locally, the default command does **not** contact GitHub. It falls back to `configs/yolo11n.yaml` and trains from scratch.

## 4. Recommended pretrained offline workflow
Pretrained initialization is preferred for the actual detector baseline. Copy `yolo11n.pt` to this machine first, then run:

```bash
python scripts/run_v08_yolo.py \
  runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

The runner also searches common local paths automatically when the configured model is `yolo11n.pt`:
- current working directory
- project root
- `weights/yolo11n.pt`
- `<run_dir>/weights/yolo11n.pt`
- `$YOLO_WEIGHTS_DIR/yolo11n.pt` when `YOLO_WEIGHTS_DIR` is set

## 5. Permit automatic download only when desired
If the machine has working internet/DNS and you explicitly want Ultralytics to download the checkpoint:

```bash
python scripts/run_v08_yolo.py \
  runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --allow-download
```

## 6. Faster first check
```bash
python scripts/run_v08_yolo.py \
  runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --epochs 50
```

## 7. Optional manual preparation
Do not use `--stages 05_build_rag` as shorthand for stages 00-05. In this pipeline `--stages` selects named stages plus declared dependencies. Use the explicit list:

```bash
PYTHONPATH=. python -m aicup_pipeline.cli run \
  --config configs/pipeline.local-qwen.v08-yolo-robust.yaml \
  --stages \
    00_bootstrap_data \
    01_data_profile \
    02_generate_synthetic \
    03_quality_gate \
    04_vlm_instruction_data \
    05_build_rag
```

Then:
```bash
python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust --device 0
```

## 8. Individual commands
```bash
python scripts/export_yolo_v08_dataset.py runs/local_qwen_v08_yolo_robust
python scripts/train_yolo_v08.py runs/local_qwen_v08_yolo_robust --device 0
python scripts/evaluate_yolo_v08.py runs/local_qwen_v08_yolo_robust
python scripts/sweep_yolo_v08_confidence.py runs/local_qwen_v08_yolo_robust
```

For an explicit local pretrained checkpoint:
```bash
python scripts/train_yolo_v08.py runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

## 9. Files to share for analysis
- `runs/local_qwen_v08_yolo_robust/yolo_v08_training.json`
- `runs/local_qwen_v08_yolo_robust/yolo_v08_evaluation.json`
- `runs/local_qwen_v08_yolo_robust/yolo_v08_confidence_sweep.json`
- `runs/local_qwen_v08_yolo_robust/yolo_v08_runs/robust_detector/results.csv`
- console output from evaluation and confidence sweep


## v0.8.4 architecture recovery
If `configs/yolo11n.yaml` is missing, the trainer automatically locates the YOLO11 YAML bundled with the installed `ultralytics` package and copies it to `<run>/yolo_v08_offline/yolo11n.yaml`. This path is offline-safe.


## v0.8.6: Ray Tune / NumPy 2.x compatibility

Ray Tune is disabled by default by `train_yolo_v08.py`; no NumPy downgrade is required. Run the normal command:

```bash
python scripts/run_v08_yolo.py \
  runs/local_qwen_v08_yolo_robust \
  --device 0 \
  --epochs 50
```

Expected startup message:

```text
[compat] Ultralytics Ray Tune integration disabled for this training process ...
```

Only use `--enable-raytune` when Ray Tune hyperparameter search is intentionally required.
