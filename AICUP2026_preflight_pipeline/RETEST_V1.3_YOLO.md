# v1.3 retest guide

## A. Highest-value first test: reuse v1.2 detector

Use the exact Stage 02/03 data and Phase-2 checkpoint from the completed v1.2 run:

```bash
V12=/absolute/path/to/v12/run

python scripts/run_v13_yolo.py \
  runs/local_qwen_v13_reuse_v12 \
  --device 0 \
  --reuse-prerequisites-from "$V12" \
  --reuse-v12-detectors "$V12" \
  --no-auto-prepare
```

This does not retrain YOLO. It rebuilds the v1.3 group-aware export, trains the learned 224px two-view context expert, compares `Phase2` vs `Phase2+Context`, calibrates confidence, evaluates UNSEEN, and runs the mixed matrix.

The decisive values are:

- context expert standalone VAL / UNSEEN accuracy
- Phase2 vs Phase2+Context E2E
- snail `Cls|Localized`
- fold mean / std
- selected context gate
- UNSEEN E2E/FPR

## B. Full v1.3 weak-signal run

Keep the same Stage 02/03 source data for a clean training-policy A/B:

```bash
V12=/absolute/path/to/v12/run

python scripts/run_v13_yolo.py \
  runs/local_qwen_v13_context_weak_full \
  --device 0 \
  --reuse-prerequisites-from "$V12" \
  --weights /absolute/path/to/yolo11n.pt \
  --pretrained-policy required \
  --no-auto-prepare
```

The full candidate family is Phase2, Phase2+Context, Phase3WeakSignal, and Phase3WeakSignal+Context.

Review especially:

- `weak_signal_generated_variants`
- `val:weak:very` and `unseen:weak:very`
- unseen `finger_failure` localization
- snail VAL/UNSEEN `Cls|Localized`
- source-group fold standard deviation
- whether Phase3WeakSignal is accepted or rejected by the regression guard

## Resume after interruption

v1.3 adds a conservative resume mode:

```bash
python scripts/run_v13_yolo.py \
  runs/local_qwen_v13_context_weak_full \
  --device 0 \
  --resume \
  --no-auto-prepare
```

It skips completed artifacts only when their expected files already exist. Do not use `--resume` after changing the dataset/training configuration unless you intentionally want to keep old artifacts.

## Disk-saving behavior

Dataset duplicates are hardlinks/symlinks. New weak-signal variants are real new PNG files. Inspect their size with:

```bash
du -sh runs/<run>/yolo_v13_dataset/weak_signal
find runs/<run>/yolo_v13_dataset/weak_signal/images/train -type f | wc -l
```
