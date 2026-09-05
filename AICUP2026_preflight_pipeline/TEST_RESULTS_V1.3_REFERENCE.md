# v1.3 package verification

This file records package/software verification only. It does not claim GPU model accuracy.

Verified in the assistant build environment:

- Python `compileall` — PASS
- full pytest suite — 48 PASS at the time of initial v1.3 build
- mini mock pipeline Stage 00 through 05 — PASS
- mini synthetic defects — 90
- mini hard negatives — 90
- mock Quality Gate — 90/90 accepted
- source-group split — 4 train / 1 val / 1 unseen
- source leakage — 0
- context expert leakage — 0
- v1.3 base export — PASS
- v1.3 Phase-2 curriculum export — PASS
- v1.3 weak-signal export — PASS
- mini weak-signal generated variants — 97
- hardlink/symlink image storage path — PASS
- 224x224 two-view context crop — PASS
- compact CNN forward pass — PASS
- TRAIN-only context fitting + internal group holdout — PASS
- context confidence/margin/detector-confidence gate unit test — PASS
- v1.3 champion contract roundtrip — PASS
- 90 ordered mixed-defect pairs x 2 repeats = 180 images — PASS

A one-epoch/two-epoch CPU context-expert smoke run was used only to verify training, checkpoint save/load and evaluation plumbing. Its tiny-data accuracy is not a model-quality result.

Ultralytics GPU Phase1/Phase2/Phase3Weak training is not executed in the assistant environment because Ultralytics/CUDA are not installed there. Real v1.3 model scores must come from the user's GPU run.
