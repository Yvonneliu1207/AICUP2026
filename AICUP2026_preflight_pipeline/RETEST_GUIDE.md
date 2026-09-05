# Qwen Quality-Gate Retest Guide (v0.3.0)

This build specifically addresses the failure pattern observed in the prior run:

- `finger_failure`: frequently classified as `dead_cell` or `unknown`.
- `pid`: frequently classified as `dead_cell`.
- `micro_crack` / `hotspot`: often too small to recognize from the full panel.
- Global filtering silently collapsed five generated classes to only three training classes.

## Changes in v0.3.0

1. **Full image + enlarged ROI for Qwen quality checks**
   - First image: full EL-like panel.
   - Second image: padded, enlarged defect ROI.
   - The prompt tells Qwen to use ROI morphology for classification and the full image for context.

2. **Finger-failure generator v2**
   - Simulates local interruption of existing horizontal finger electrodes instead of adding thick black stripes.

3. **PID generator v2**
   - Simulates a smooth module-edge degradation field spanning multiple neighbouring cells instead of darkening one rectangular cell.

4. **Micro-crack / hotspot visibility improvements**
   - Cracks are longer/branched while remaining thin.
   - Hotspots have a slightly larger minimum footprint.

5. **Class-aware quality quota + regeneration loop**
   - `min_accepted_per_class: 3`
   - Up to two regeneration rounds.
   - Only classes below quota are regenerated.
   - The pipeline does not silently train on only the surviving classes.

6. **Quality diagnostics**
   - Every rejected record now includes `rejection_reasons`.
   - `quality_report.json` includes per-class counts, rejection reasons, rejected VLM predictions, and quota status.

7. **RCA smoke threshold**
   - `root_cause.abstain_threshold` is temporarily `0.20` in the local-Qwen preflight config so the RCA path can be exercised.
   - This is not a competition-ready calibrated threshold; recalibrate it with real validation data.

## Before the retest

Make sure llama.cpp is still serving the model:

```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

The returned model ID should include:

```text
Qwen3-VL-30B-A3B-Instruct
```

## Use a fresh run directory

The code fingerprint has been bumped to `0.3.0`, so old stage caches should not match. For the cleanest comparison, remove only the previous local run or change `run.run_id`.

```bash
rm -rf runs/local_qwen_preflight
```

Then run:

```bash
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.yaml
```

## Inspect the new class-level report

```bash
python scripts/report_quality_by_class.py runs/local_qwen_preflight
```

Also inspect the raw JSON:

```bash
cat runs/local_qwen_preflight/03_quality_gate/quality_report.json | python -m json.tool
```

Key fields to compare with the previous run:

- `class_stats.*.accepted`
- `class_stats.*.acceptance_rate`
- `class_stats.*.rejection_reasons`
- `class_stats.*.rejected_vlm_predictions`
- `regenerated_total`
- `quota_satisfied`

## What would count as improvement

The prior run was approximately:

- dead_cell: 100%
- hotspot: 53.8%
- micro_crack: 18.2%
- finger_failure: 0%
- pid: 0%

For this retest, first aim for:

- all five classes have at least 3 accepted training samples;
- `finger_failure` and `pid` are no longer 0%;
- fewer `micro_crack` / `hotspot` samples are rejected as `unknown`;
- detector reports `train_classes: 5`.

Do not interpret the smoke-detector metrics as competition accuracy; this run still uses mock/bootstrap EL-like source images unless `dataset.input_dir` points to real data.
