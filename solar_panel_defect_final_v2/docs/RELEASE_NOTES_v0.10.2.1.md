# Release Notes — v0.10.2.1

## Purpose
Correctness hotfix and repository integration of the training-grounded TEXT-v2 candidate, while keeping the Public-best D pipeline unchanged.

## Verified Public baseline
- Score: 0.295676
- F1_TIoU: 0.42239
- TIoU solar_panel: 0.89982
- TIoU hotspot: 0.36735
- TIoU crack: 0.0
- F1_TEXT: 0.0

## Changes
- Fixed `train_classifier.evaluate()` with `@torch.no_grad()`.
- Added a regression test that statically verifies the no-grad decorator.
- Corrected STATUS/README conclusions: crack=0 remains an open diagnosis; TEXT-v2 has not yet been Public-validated.
- Integrated TEXT-v2 tools and bank:
  - `build_reason_bank_v2.py`
  - `reason_bank_v2.json`
  - `text_reason_router_v2.py`
  - `TEXT_STRENGTH_REPORT.md`
- Added `scikit-learn` dependency for rebuilding the medoid reason bank.
- TEXT-v2 router defaults to `root_cause` so it preserves the current golden leaderboard schema.

## Release QA
- `python -m py_compile *.py tests/test_core.py`: PASS
- `python -m pytest tests/ -q`: 9 passed
- TEXT-v2 dry-run on the exact 0.295676 D submission:
  - 1392 images / 65183 objects
  - 574 anomalies
  - labels/polygons/object counts/order unchanged
  - 59 crack medoid / 102 bypass-string hotspot / 413 hidden-electrical hotspot

See `QUICKSTART_v0.10.2.1.md` and `STATUS.md` for the recommended workflow.
