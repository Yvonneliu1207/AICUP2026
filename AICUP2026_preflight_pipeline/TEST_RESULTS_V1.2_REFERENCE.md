# v1.2 package verification

This file records software/package checks only. It is **not** a GPU accuracy benchmark.

Verified in the build environment:

- `python -m compileall -q .` — PASS
- `pytest -q` — 39 passed
- v1.2 mini mock pipeline Stage 00→05 — PASS
- 90 synthetic defects / 90 hard negatives — PASS
- mock Quality Gate 90/90 — PASS
- source-group split 4/1/1 with leakage=0 — PASS
- base/curriculum/finger/snail dataset export — PASS
- pairwise crop dataset build — PASS
- pairwise feature extraction + SVM fit — PASS
- explicit `imgsz` forwarding unit test — PASS
- deterministic group-fold assignment unit test — PASS
- champion resolution/reclassifier contract unit test — PASS
- native 896 candidate-resolution enumeration unit test — PASS

The mini pairwise dataset is intentionally too small for accuracy conclusions (only 14 unique fine-line TRAIN crops in this smoke run). Its scores must not be interpreted as model quality. The real v1.2 result must come from the user's full source-group dataset and GPU-trained detector checkpoints.
