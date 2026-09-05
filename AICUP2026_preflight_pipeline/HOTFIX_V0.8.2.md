# v0.8.2 YOLO prerequisite hotfix

## Root cause
`python -m aicup_pipeline.cli run --stages 05_build_rag` does **not** mean "run through stage 05". It selects stage 05 plus only dependencies declared by that stage. `05_build_rag` is intentionally independent and declares no dependency on `03_quality_gate`, so only RAG was executed and `03_quality_gate/accepted_manifest.jsonl` was never created.

## Fix
`run_v08_yolo.py` now explicitly selects stages 00 through 05:

```bash
python -m aicup_pipeline.cli run \
  --config configs/pipeline.local-qwen.v08-yolo-robust.yaml \
  --stages 00_bootstrap_data 01_data_profile 02_generate_synthetic 03_quality_gate 04_vlm_instruction_data 05_build_rag
```

The runner then verifies both required artifacts before starting YOLO export:
- `03_quality_gate/accepted_manifest.jsonl`
- `02_generate_synthetic/hard_negatives/hard_negative_manifest.jsonl`
