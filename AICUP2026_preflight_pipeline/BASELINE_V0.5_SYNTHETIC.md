# v0.5 Synthetic Baseline

Focus: improve `broken_cell` after real Qwen3-VL v0.4 showed 60% acceptance and confusion with `micro_crack` (3), `finger_failure` (1), and `unknown` (2).

## Changes
- `broken_cell_fragment_v2` with 3 subtypes: `corner_break`, `edge_fragment`, `internal_shatter`.
- Fragment area/irregular boundary is the dominant cue; only 0–2 thin secondary fracture lines.
- Tightened `broken_cell` heuristic area range.
- Added RAG differential entries for broken-cell vs micro-crack and broken-cell vs finger-failure.
- Quality report now contains a full VLM confusion matrix.
- Added `scripts/compare_quality_baselines.py`.
- Historical v0.4 real-Qwen report is stored in `baselines/v0.4_qwen_observed_quality_report.json`.

## Controlled local-Qwen retest
```bash
rm -rf runs/local_qwen_preflight
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.yaml
python scripts/report_quality_by_class.py runs/local_qwen_preflight
python scripts/compare_quality_baselines.py \
  baselines/v0.4_qwen_observed_quality_report.json \
  runs/local_qwen_preflight
```

Target: broken_cell acceptance >= 80%, with fewer broken_cell -> micro_crack errors, while the other nine classes remain >= 90%.
