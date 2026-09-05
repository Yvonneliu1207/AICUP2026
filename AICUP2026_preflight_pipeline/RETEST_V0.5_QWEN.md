# v0.5 Qwen3-VL Retest Guide

1. Confirm server:
```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

2. Quick v0.5 run:
```bash
rm -rf runs/local_qwen_preflight
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.yaml
python scripts/report_quality_by_class.py runs/local_qwen_preflight
```

3. Compare against the stored v0.4 observed Qwen report:
```bash
python scripts/compare_quality_baselines.py \
  baselines/v0.4_qwen_observed_quality_report.json \
  runs/local_qwen_preflight
```

4. For a stronger comparison, run 300 generated samples:
```bash
rm -rf runs/local_qwen_v05_compare
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.v05-compare.yaml
python scripts/report_quality_by_class.py runs/local_qwen_v05_compare
python scripts/compare_quality_baselines.py \
  baselines/v0.4_qwen_observed_quality_report.json \
  runs/local_qwen_v05_compare
```

Inspect especially:
- broken_cell subtype acceptance
- broken_cell -> micro_crack
- broken_cell -> finger_failure
- unknown predictions
- overall acceptance and quota status
