# TEAM_11320 Report Reproduction Guide

This document maps the final competition report to reproducible files and commands.

It is designed so an advisor or reviewer can clone the GitHub repository and independently verify the evidence used in the report.

---

## 1. Clone

```bash
git clone https://github.com/Yvonneliu1207/AICUP2026.git
cd AICUP2026/solar_panel_defect_final_v2
```

---

## 2. Verify the GitHub Snapshot

```bash
sha256sum -c SHA256SUMS.txt
```

Expected final-submission SHA256:

```text
8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
```

```bash
sha256sum final_submission/FINAL_SUBMISSION.json
```

---

## 3. Environment Evidence

The final report records:

```text
OS: Ubuntu 24.04.5 LTS
CPU: Intel Core i5-14400F
CPU cores / threads: 10 / 16
RAM: 62 GiB
GPU: NVIDIA GeForce RTX 5060 Ti
VRAM: 16311 MiB
```

On another Linux system, record comparable information with:

```bash
cat /etc/os-release
lscpu
free -h

nvidia-smi \
  --query-gpu=name,memory.total,driver_version \
  --format=csv,noheader
```

Frozen software environment files:

```text
environment/aicup_a0_environment.yml
environment/aicup_a0_from_history.yml
environment/aicup_a0_pip_freeze.txt
environment/requirements_detector_recovered_exact.txt
environment/requirements_original_pipeline.txt
environment/ENVIRONMENT_NOTES.md
```

---

## 4. Detector Training-Time Evidence

The report does not estimate detector training time. It reads the cumulative time field from the frozen Ultralytics training results.

Files:

```text
config/detector/EO_results.csv
config/detector/IR_results.csv
```

Expected values:

```text
EO YOLO11s-OBB
  epochs = 150
  cumulative_seconds = 7607.34
  cumulative_hms = 02:06:47.34

IR YOLO11s-OBB
  epochs = 111
  cumulative_seconds = 997.725
  cumulative_hms = 00:16:37.73
```

Example extraction:

```bash
python - <<'PY'
import csv
from pathlib import Path

for label, fn in [
    ("EO", "config/detector/EO_results.csv"),
    ("IR", "config/detector/IR_results.csv"),
]:
    rows = list(csv.DictReader(open(fn, encoding="utf-8-sig")))
    print(label, "epochs =", len(rows), "time =", rows[-1]["time"])
PY
```

---

## 5. Classifier Reproducibility Rerun

Recorded final classifier rerun:

```text
EO classifier
  efficientnet_b0
  imgsz = 224
  epochs = 30
  batch = 64
  train time = 348.230 s
  peak GPU memory = 12222 MiB

IR classifier
  efficientnet_b0
  imgsz = 224
  epochs = 30
  batch = 64
  erasing = 0
  selection metric = pr_auc
  train time = 385.200 s
  peak GPU memory = 12213 MiB
```

Final checkpoints:

```text
weights/classifier/clf_EO_v08.pt
weights/classifier/clf_IR_sim.pt
```

These rerun times are hardware-dependent measurements and should be described as reproducibility benchmark values, not immutable properties of the model.

---

## 6. Base Image Inference Benchmark

Recorded benchmark:

```text
EO_IMAGES                 = 696
IR_IMAGES                 = 696
TOTAL_IMAGES              = 1392
INFERENCE_TOTAL_SEC       = 86.780
INFERENCE_TOTAL_MIN       = 1.446
AVG_SEC_PER_IMAGE         = 0.062342
AVG_MS_PER_IMAGE          = 62.342
THROUGHPUT_IMAGES_PER_SEC = 16.041
GPU_BASELINE_MIB          = 461
GPU_PEAK_TOTAL_MIB        = 3215
GPU_PEAK_INCREMENT_MIB    = 2754
GPU_UTIL_PEAK_PERCENT     = 94
```

This is Stage-1 + Stage-2 base image inference.

It is intentionally reported separately from final deterministic artifact replay.

The full image benchmark requires organizer test images and the local dataset paths expected by `run_inference_template.sh`.

---

## 7. Reproduce the Exact Final Artifact

No organizer images are required for this step because the final replay uses frozen anchors.

```bash
python replay/reproduce_final_submission.py \
  --package-root "$PWD" \
  --out replay/REPRODUCED_FINAL_SUBMISSION.json
```

Verify:

```bash
sha256sum replay/REPRODUCED_FINAL_SUBMISSION.json
sha256sum final_submission/FINAL_SUBMISSION.json
```

Both should be:

```text
8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
```

Recorded replay timing:

```text
REAL_SEC = 1.60
```

This is artifact reconstruction time, not image inference time.

---

## 8. Run the Organizer Checker

```bash
python tools/official_checker/make_submission.py \
  --check replay/REPRODUCED_FINAL_SUBMISSION.json \
  --test-images tools/official_checker/test_images.csv
```

Expected final structure:

```text
images      = 1392
objects     = 65183
solar_panel = 64126
crack       = 53
hotspot     = 1004
anomaly     = 1057
```

---

## 9. Success / Failure Case Evidence

The final report contains 3 success and 3 failure validation examples.

Selected cases:

```text
SUCCESS
S1 EO train_0523  crack   -> crack        IoU=0.981 p=0.9962
S2 IR train_0615  hotspot -> hotspot      IoU=0.973 p=1.0000
S3 EO train_0351  crack   -> crack        IoU=0.976 p=1.0000

FAILURE
F1 EO train_0328  crack       -> solar_panel IoU=0.956 p=0.0083
F2 IR train_0746  solar_panel -> hotspot     IoU=0.975 p=0.9983
F3 EO train_0992  crack       -> solar_panel IoU=0.965 p=0.0716
```

Interpretation:

- Localization remained strong in the failure cases.
- Failure analysis therefore pointed mainly to Stage-2 anomaly classification.
- EO failures were crack false negatives.
- IR failure was a normal panel receiving an excessively high hotspot probability.

The polygon IoU shown in the report is an internal case-analysis overlap metric, not the organizer's official TIoU.

---

## 10. Leaderboard Evidence Used by the Report

```text
Last valid Public Overall = 0.7996040

Public component metrics:
F1_TEXT            = 0.99228
F1_TIoU            = 0.71702
TIoU_crack         = 0.80372
TIoU_hotspot       = 0.44755
TIoU_solar_panel   = 0.89979

Private Overall    = 0.8434020
Private Rank       = 62
```

Private component-level scores were not supplied in the leaderboard screenshot and are therefore not inferred.

---

## 11. Report Document

The final report document is not included in this public repository to protect team contact information.

This reproduction guide documents the quantitative evidence, experimental artifacts, and procedures required to independently review the reported results.

---

## 12. Reproducibility Boundary

Three different claims are intentionally separated:

1. **Frozen artifact reproducibility**  
   Can be verified without organizer images using `replay/`.

2. **Image inference reproducibility**  
   Requires organizer EO/IR test images.

3. **Training reproducibility**  
   Requires organizer training data and the corresponding training environment.

The GitHub repository does not redistribute organizer datasets.
