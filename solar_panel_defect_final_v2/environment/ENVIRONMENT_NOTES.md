# Environment Notes

The solution evolved through two execution stages.

## 1. Detector / classifier pipeline

Source:
- train.py
- build_crops.py
- train_classifier.py
- predict_submit.py

This stage uses Ultralytics YOLO11 OBB together with a timm classifier.
See `requirements_original_pipeline.txt` and detector `args.yaml`.

Final detector settings:
- EO: YOLO11s-OBB, imgsz 1536
- IR: YOLO11s-OBB, imgsz 640

Final classifiers:
- EO: clf_EO_v08.pt
- IR: clf_IR_sim.pt
- IR inference uses grayscale mode.

## 2. Final IR ranking / submission refinement

The late IR ranking and submission-building pipeline ran in:

- conda environment: aicup_a0
- Python: 3.11.17

Exact environment snapshots are included:
- aicup_a0_pip_freeze.txt
- aicup_a0_environment.yml
- aicup_a0_from_history.yml

The historical detector environment is no longer installed on the current
machine, therefore the original project requirements and frozen training
arguments are supplied instead of modifying the final aicup_a0 environment.

## Recovered detector runtime version

Both frozen final YOLO detector checkpoints contain the embedded
Ultralytics version string:

    8.4.157

Therefore `requirements_detector_recovered_exact.txt` pins:

    ultralytics==8.4.157

The original historical requirements file is preserved unchanged for
provenance.
