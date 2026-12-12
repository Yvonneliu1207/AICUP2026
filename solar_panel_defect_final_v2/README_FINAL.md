# AI CUP 2026 Solar Panel Defect Detection
## Official Reproducibility Package

This package contains the source code, trained weights, configuration,
environment records and final-submission provenance for the submitted system.

## Final pipeline

### EO

1. YOLO11s-OBB panel localization
2. Perspective-corrected module crop
3. EO classifier
4. Crack classification / reason generation

Final detector:
`weights/detector/EO_yolo11s-obb-3_best.pt`

Detector inference size:
`1536`

Final classifier:
`weights/classifier/clf_EO_v08.pt`

### IR

1. YOLO11s-OBB panel localization
2. Perspective-corrected module crop
3. IR classifier / thermal features
4. Scene-relative hotspot ranking
5. Frozen final hotspot membership
6. Reason generation

Final detector:
`weights/detector/IR_yolo11s-obb_best.pt`

Detector inference size:
`640`

Final classifier:
`weights/classifier/clf_IR_sim.pt`

IR classifier input mode:
`grayscale`

## Source layout

- `src/core/`
  Original detector, classifier, preprocessing and inference code.

- `src/postprocess/`
  Final IR scene-relative ranking and submission refinement code.

- `weights/`
  Final detector and classifier weights.

- `config/`
  Frozen detector training arguments/results.

- `environment/`
  Python/Conda dependency records.

- `final_submission/`
  Frozen final valid competition submission.

- `provenance/`
  SHA / manifest evidence.

## Dataset

The official AI CUP dataset is NOT redistributed in this package.

Expected user-provided dataset layout should follow the original competition
training/test package. See `docs/README.md` for the original commands.

## Important

No API keys, credentials, official training images, test images, local caches,
or Conda environments are included.

---

## V2 reproducibility additions

V2 adds:

- byte-exact final-stage replay;
- frozen ABS18/ABS19/ABS20/ABS21 anchors;
- official checker and frozen test image key list;
- final text/reason routing source and reason bank;
- recovered exact Ultralytics version (`8.4.157`);
- corrected base inference CLI (`--out`);
- portability documentation.

### Two reproduction levels

#### Level A - Base model inference

Run:

    ./run_inference_template.sh /path/to/official/test base_output.json

This executes the detector/classifier pipeline.

#### Level B - Final competition artifact

Run:

    python replay/reproduce_final_submission.py

This deterministically reconstructs the final competition JSON from frozen
final-stage anchors and verifies the exact final SHA256.
