# v0.8.1 Hotfix

Fixes `FileNotFoundError: .../03_quality_gate/accepted_manifest.jsonl` when `scripts/run_v08_yolo.py` is executed before the Qwen preflight stages.

## Changes
- `run_v08_yolo.py` now checks for the accepted Quality Gate manifest and hard-negative manifest.
- If either is missing, the runner automatically executes the dependency-aware pipeline through `05_build_rag` using `configs/pipeline.local-qwen.v08-yolo-robust.yaml`.
- All subprocesses receive an absolute run directory to avoid working-directory ambiguity.
- `export_yolo_v08_dataset.py` now reports an actionable prerequisite error instead of a raw `FileNotFoundError`.
- Added `--pipeline-config` and `--no-auto-prepare` options.
- Package version updated to 0.8.1.

## Recommended command
```bash
python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust --device 0
```
