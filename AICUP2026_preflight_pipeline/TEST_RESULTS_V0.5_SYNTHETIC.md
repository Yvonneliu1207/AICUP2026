# v0.5 Synthetic Baseline - Validation Results

## Purpose
v0.5 is a focused response to the user's real Qwen3-VL v0.4 result: `broken_cell` acceptance was 60% (9/15), with rejected predictions dominated by `micro_crack` (3), plus `finger_failure` (1) and `unknown` (2). The other nine classes were 100% accepted.

## Implementation changes
- Rebuilt `broken_cell` as `broken_cell_fragment_v2`.
- Three subtypes: `corner_break`, `edge_fragment`, `internal_shatter`.
- The filled inactive fragment and jagged boundary are now the dominant cue.
- Secondary cracks are limited to 0-2 one-pixel lines.
- Added two RAG differential entries:
  - `broken_cell` vs `micro_crack`
  - `broken_cell` vs `finger_failure`
- Quality report now emits a full VLM confusion matrix and generator-subtype diagnostics.
- Added a 300-image controlled-Qwen comparison config.

## Offline end-to-end smoke test
This environment cannot access the user's local Qwen3-VL server, so the following uses the deterministic mock VLM. It validates contracts and orchestration, not real-Qwen recognition.

- generated: 100 / 10 classes
- quality accepted: 100 / 100
- instruction data: 80 train / 20 eval
- RAG entries: 12
- smoke detector: 10 classes
- mean train bbox IoU: 0.83312
- eval class accuracy: 0.95
- eval mean bbox IoU: 0.829155
- recall @ IoU 0.3: 1.0
- RCA abstain rate: 0.0
- pipeline passed: true
- unit tests: 5 passed

Mock subtype coverage for `broken_cell`:
- corner_break: 3/3 accepted
- edge_fragment: 2/2 accepted
- internal_shatter: 6/6 accepted

## Real-Qwen comparison procedure
Do not compare v0.4 real-Qwen results directly to the mock-v0.5 numbers as a model-quality claim. Run v0.5 on the same local Qwen endpoint first.

Quick run (100 initial samples):
```bash
rm -rf runs/local_qwen_preflight
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.yaml
python scripts/report_quality_by_class.py runs/local_qwen_preflight
python scripts/compare_quality_baselines.py \
  baselines/v0.4_qwen_observed_quality_report.json \
  runs/local_qwen_preflight
```

Higher-confidence controlled comparison (300 initial samples):
```bash
rm -rf runs/local_qwen_v05_compare
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.v05-compare.yaml
python scripts/report_quality_by_class.py runs/local_qwen_v05_compare
python scripts/compare_quality_baselines.py \
  baselines/v0.4_qwen_observed_quality_report.json \
  runs/local_qwen_v05_compare
```

## Target for v0.5 real-Qwen validation
- `broken_cell` acceptance >= 80%
- `broken_cell -> micro_crack` confusion materially lower than 3/15
- other nine classes remain >= 90%
- quota_satisfied = true
