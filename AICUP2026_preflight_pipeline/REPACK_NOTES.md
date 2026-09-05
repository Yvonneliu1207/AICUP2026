# Repack Notes — v0.6.1 Robustness Baseline

This archive is the v0.6 robustness extension of the v0.5 10-class synthetic golden baseline.

## Preserved from v0.5

- 10 defect generators and the repaired Qwen taxonomy alignment.
- `broken_cell_fragment_v2` with corner / edge / internal-shatter subtypes.
- Full-image + enlarged-ROI VLM quality check.
- Per-class quota/regeneration, rejection reasons, confusion matrix, and differential RAG entries.
- Local llama.cpp Qwen endpoint: `http://127.0.0.1:8080/v1`.

## v0.6 additions

- weak-defect contrast attenuation
- local defect scale jitter
- blur and sensor-like Gaussian noise
- gamma / exposure shift
- low-frequency illumination gradients
- vignetting
- row/column fixed-pattern banding
- downsample/upsample resolution loss
- JPEG compression
- mild affine rotation/translation/scale with transformed mask+bbox
- weaker mixed secondary-defect confounders
- 40 normal-but-degraded hard negatives in the local robustness config
- benign smudge/dust-like hard-negative artifacts
- robustness condition statistics in quality/evaluation reports
- detector robustness report and hard-negative false-positive report

## Validation before packaging

- `python -m compileall`: PASS
- `PYTHONPATH=. pytest -q`: 6 passed
- deterministic 11-stage robustness demo: completed
- expected robustness gate result: `passed=False` (the stress suite intentionally breaks the smoke detector)
- ZIP integrity check: PASS

The packaging environment cannot execute the user's local Qwen3-VL server. Use `RETEST_V0.6_QWEN.md` for the live 300-sample Qwen robustness run.


## v0.6.1 hotfix

- Fixed `scripts/evaluate_hard_negatives.py` so it can be executed directly as documented:
  `python scripts/evaluate_hard_negatives.py <run_dir> --confidence-threshold 0.65`.
- The script now inserts the project root into `sys.path` before importing `aicup_pipeline`; this removes the `ModuleNotFoundError: No module named 'aicup_pipeline'` seen when the project is not installed editable.
- Verified with a fresh 30-sample robustness pipeline plus 8 hard negatives; the evaluator produced `hard_negative_report.json` successfully.
