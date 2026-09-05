# v0.6 Offline Robustness Smoke Test

Environment: deterministic mock VLM (the packaging container cannot access the user's local Qwen3-VL server).

Config: `configs/pipeline.demo.yaml`

## End-to-end run

- Generated defects: 200 (10 classes)
- Normal hard negatives: 40
- Quality accepted: 200/200 (mock VLM contract check only; **not** model-quality evidence)
- Train / eval: 160 / 40
- RAG entries: 12
- Detector train classes: 10
- Mean train bbox IoU: 0.19888
- Eval class accuracy: 0.3500
- Eval mean bbox IoU: 0.201841
- Detection recall @ IoU >= 0.3: 0.2250
- RCA abstain rate: 0.7000
- Pipeline quality gate: `passed=False`

The failure is intentional and useful: the stress distribution exposes weaknesses that the v0.5 easy synthetic baseline hid. In particular, the lightweight reference-subtraction smoke detector is highly sensitive to global field and registration changes.

## Selected detector stress breakdown

Small evaluation buckets are directional only, but the failure modes are clear:

- JPEG: class accuracy 62.5%, recall 62.5%
- noise: class accuracy 40.0%, recall 30.0%
- banding: class accuracy 36.4%, recall 18.2%
- vignetting: class accuracy 28.6%, recall 14.3%
- weak defect: class accuracy 18.2%, recall 9.1%
- affine misregistration: class accuracy 14.3%, recall 0.0%
- blur: class accuracy 11.1%, recall 0.0%
- illumination gradient: class accuracy 20.0%, recall 0.0%
- downsample: class accuracy 33.3%, recall 0.0%
- mixed defect: class accuracy 0.0%, recall 0.0%

These results should not be used as competition estimates. They are evidence that the v0.6 stress generator is successfully breaking shortcuts in the smoke adapter.

## Hard negatives

At smoke-detector confidence threshold 0.65:

- hard negatives: 40
- false positives: 2
- false-positive rate: 5.0%

The hard-negative set now includes exposure/noise/blur plus illumination gradients, vignetting, fixed-pattern banding, resolution loss, JPEG, affine registration error, and benign smudge-like artifacts.

## Validation

- Python compile: PASS
- `PYTHONPATH=. pytest -q`: 6 passed
- 11-stage orchestration: completed
- ZIP integrity: checked before delivery
