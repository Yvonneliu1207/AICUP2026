# v0.9 reference validation

This package cannot run a real CUDA/Ultralytics training job in the build environment because Ultralytics/GPU is not installed there. The following offline validations were executed.

## Static/unit tests

- Python compileall: PASS
- pytest: 21 passed
- v0.9 asset presence: PASS
- hard-class repeat policy: PASS
- weak/very-weak repeat policy: PASS
- thin-defect annotation context: PASS
- localization/classification metric decomposition: PASS
- FPR-constrained threshold selector: PASS
- offline YOLO11 architecture resolution: PASS

## Mini pipeline/export smoke test

Configuration: `configs/pipeline.demo.v09-mini.yaml`

- generated defects: 60
- hard negatives: 40
- quality accepted: 60/60
- train/eval VLM records: 48/12
- RAG entries: 12
- v0.9 normal split: 15 train / 25 validation
- Phase-1 exported train images: 54
- Phase-2 curriculum train images: 128
- dataset audit: PASS

A real pretrained YOLO run must be performed on the target GPU machine before claiming v0.9 detector accuracy.
