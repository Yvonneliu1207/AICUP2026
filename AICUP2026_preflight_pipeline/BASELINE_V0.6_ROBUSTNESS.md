# v0.6 Robustness Baseline

v0.6 starts from the v0.5 10-class synthetic golden baseline and deliberately makes the generated data harder and closer to field acquisition conditions. The goal is **not** to preserve 100% synthetic accuracy; it is to reveal where the detector/VLM stack degrades before the official dataset arrives.

## Stress dimensions

Each synthetic record can carry one or more controlled perturbations, all written to `parameters` so reports can stratify results by condition:

- weak-defect contrast attenuation (`robustness_defect_keep`)
- local defect scale jitter (0.60x to 1.40x for compact defects)
- Gaussian blur / defocus
- sensor-like Gaussian noise
- gamma / exposure shift
- low-frequency illumination gradient
- vignetting / edge falloff
- row/column fixed-pattern banding
- downsample + upsample resolution loss
- JPEG compression
- mild affine camera/module misregistration (rotation / translation / scale; mask and bbox are transformed consistently)
- mixed secondary defect (weaker confounder while retaining one primary label)
- normal-but-degraded hard negatives
- benign soft smudge/dust-like artifacts in the hard-negative set

The original random cell selection provides additional location variation across the module grid.

## Why mixed defects remain a stress test instead of full multi-label training

The current preflight contract is still one primary `defect_type` + one primary bbox per synthetic record. v0.6 may add a weaker secondary morphology as a confounder, but it does not promote that secondary defect to a second target. This is intentional: the current experiment measures whether the model can retain the dominant class under visual interference. A future multi-label baseline should extend the annotation contract rather than silently overloading this one.

## Why hard negatives are separate

The smoke detector in this preflight package is a defect-only random-forest adapter, not a competition detector with a learned `normal` class. v0.6 therefore keeps normal hard negatives out of supervised defect training and evaluates them separately with a confidence threshold. This exposes false-positive risk without breaking the 10-class training contract.

## New diagnostics

- `quality_report.json -> robustness_condition_stats`
- `scripts/report_detector_robustness.py`
- `scripts/evaluate_hard_negatives.py`
- `09_evaluate/robustness_breakdown.json`
- `09_evaluate/hard_negative_report.json`
- `artifacts/v0.6_robustness_montage.png`

## Local Qwen configuration

Use `configs/pipeline.local-qwen.v06-robustness.yaml`:

- 300 initial defect samples
- 40 normal hard negatives
- minimum 20 accepted train samples/class
- real Qwen3-VL quality check through `http://127.0.0.1:8080/v1`

Interpret the real-Qwen result **by stress condition**, not only by overall acceptance. A drop from the v0.5 100% golden synthetic result is expected and useful if it identifies weak-defect, blur, noise, illumination, registration, or mixed-defect failure modes.
