# Retest v0.6 with local Qwen3-VL

v0.6 is a stress baseline. Do **not** expect the v0.5 100% acceptance result to remain unchanged; the purpose is to measure degradation by condition.

## 1. Verify server

```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

## 2. Remove old robustness run

```bash
rm -rf runs/local_qwen_v06_robustness
```

## 3. Run the robustness baseline

```bash
python -m aicup_pipeline.cli run \
  --config configs/pipeline.local-qwen.v06-robustness.yaml
```

## 4. Inspect Qwen quality by class, subtype, and stress condition

```bash
python scripts/report_quality_by_class.py runs/local_qwen_v06_robustness
```

Pay special attention to:

- `weak_defect`
- `blur`
- `noise`
- `gamma`
- `illumination_gradient`
- `vignetting`
- `banding`
- `downsample`
- `jpeg`
- `affine`
- `mixed_defect`
- small / nominal / large scale buckets

## 5. Inspect detector robustness

```bash
python scripts/report_detector_robustness.py runs/local_qwen_v06_robustness
```

## 6. Inspect normal hard-negative false positives

```bash
python scripts/evaluate_hard_negatives.py \
  runs/local_qwen_v06_robustness \
  --confidence-threshold 0.65
```

## Compare with v0.5

v0.5 Qwen synthetic golden result supplied by the user:

- 100/100 accepted
- 10/10 classes at 100% acceptance
- broken_cell 11/11, including all three subtypes
- no off-diagonal VLM confusion
- regeneration 0

A useful v0.6 result is **not** necessarily high overall acceptance. The useful result is a ranked list of stress conditions that reduce Qwen quality acceptance, detector localization/classification, or increase abstention/false positives. Those conditions become the curriculum for v0.7 and for the future official-data adaptation.
