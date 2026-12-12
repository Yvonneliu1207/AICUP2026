# AI CUP 2026 Solar Panel Defect Detection & Root-Cause Analysis

**Team:** TEAM_11320  
**Repository path:** `solar_panel_defect_final_v2/`  
**Private Leaderboard:** **0.8434020 / Rank 62**  
**Last valid Public snapshot:** **0.7996040**

This directory contains the final reproducibility package for TEAM_11320's AI CUP 2026 Solar Panel Defect Detection & Root-Cause Analysis solution.

The pipeline combines:

- EO/RGB YOLO11s-OBB panel localization
- Thermal IR YOLO11s-OBB panel localization
- Perspective-normalized panel crops
- EfficientNet-B0 Stage-2 classification
- Scene-relative IR hotspot ranking
- Instance-level root-cause text routing
- Deterministic final submission replay
- SHA256 and organizer-checker verification

> Organizer training/test images are not redistributed in this repository.

---

## Quick Start for Advisor / Reviewer

Clone the repository:

```bash
git clone https://github.com/Yvonneliu1207/AICUP2026.git
cd AICUP2026/solar_panel_defect_final_v2
```

Verify the repository snapshot:

```bash
sha256sum -c SHA256SUMS.txt
```

Reproduce the exact final submission artifact:

```bash
python replay/reproduce_final_submission.py \
  --package-root "$PWD" \
  --out replay/REPRODUCED_FINAL_SUBMISSION.json
```

Expected SHA256:

```text
8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
```

Check:

```bash
sha256sum replay/REPRODUCED_FINAL_SUBMISSION.json
sha256sum final_submission/FINAL_SUBMISSION.json
```

Run the bundled submission checker:

```bash
python tools/official_checker/make_submission.py \
  --check replay/REPRODUCED_FINAL_SUBMISSION.json \
  --test-images tools/official_checker/test_images.csv
```

Expected frozen final counts:

```text
images      = 1392
objects     = 65183
solar_panel = 64126
crack       = 53
hotspot     = 1004
anomaly     = 1057
```

---

## Report Reproduction

The competition report can be independently reviewed using:

```text
docs/report/REPORT_REPRODUCTION.md
docs/report/TEAM_11320_Final_Report_EDITABLE.docx
```

`REPORT_REPRODUCTION.md` explains where every quantitative result in the report comes from, including:

- hardware / software environment
- detector training times
- classifier rerun times
- full EO+IR inference benchmark
- peak GPU memory
- byte-exact final replay
- success/failure case mining
- Public / Private leaderboard values
- file and artifact SHA256 checks

The editable Word file is included as the current report source so an advisor can inspect or revise the report directly.

---

## Final Model Artifacts

| Component | Artifact | Main setting |
|---|---|---|
| EO detector | `weights/detector/EO_yolo11s-obb-3_best.pt` | YOLO11s-OBB, `imgsz=1536` |
| IR detector | `weights/detector/IR_yolo11s-obb_best.pt` | YOLO11s-OBB, `imgsz=640` |
| EO classifier | `weights/classifier/clf_EO_v08.pt` | EfficientNet-B0 |
| IR classifier | `weights/classifier/clf_IR_sim.pt` | EfficientNet-B0 |
| Relative hotspot ranker | `weights/ranking/r_relative_hotspot_ranker_v1/FINAL_MODEL.pkl` | scene-relative |
| Absolute-cluster ranker | `weights/ranking/ir_pu_absolute_cluster_ranker_v1/FINAL_MODEL.pkl` | stability analysis |
| Text assets | `text/` | reason routing / retrieval |

---

## Repository Layout

```text
solar_panel_defect_final_v2/
├── README.md
├── README_FINAL.md
├── PORTABILITY.md
├── FINAL_MODEL_MANIFEST.txt
├── SHA256SUMS.txt
├── run_inference_template.sh
├── config/
├── docs/
│   └── report/
├── environment/
├── final_submission/
├── provenance/
├── replay/
├── src/
├── text/
├── tools/
└── weights/
```

---

## Environment

Recorded final environment files are under `environment/`.

Key versions:

| Component | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| Python | 3.11.17 |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| Ultralytics | 8.4.157 |
| timm | 1.0.16 |
| NumPy | 1.26.4 |
| pandas | 1.5.3 |
| scikit-learn | 1.9.1 |

Benchmark workstation:

- CPU: Intel Core i5-14400F, 10 cores / 16 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 16,311 MiB VRAM
- RAM: 62 GiB

---

## Recorded Training / Inference Evidence

Detector training durations from the frozen detector `results.csv` files:

| Model | Epochs recorded | Training time |
|---|---:|---:|
| EO YOLO11s-OBB | 150 | 2:06:47.34 |
| IR YOLO11s-OBB | 111 | 0:16:37.73 |

Classifier reproducibility rerun:

| Classifier | Runtime | Peak GPU memory |
|---|---:|---:|
| EO EfficientNet-B0 | 348.23 s | 12,222 MiB |
| IR EfficientNet-B0 | 385.20 s | 12,213 MiB |

Full EO+IR base image inference benchmark:

```text
EO images                 = 696
IR images                 = 696
Total images              = 1392
Inference total           = 86.780 s
Average                   = 62.342 ms/image
Throughput                = 16.041 images/s
Peak GPU memory           = 3215 MiB
Peak GPU utilization      = 94%
```

Deterministic final artifact replay:

```text
REAL_SEC = 1.60
```

The replay time is artifact reconstruction time and must not be confused with image inference time.

---

## Competition Result

| Split | Overall | Rank |
|---|---:|---:|
| Last valid Public snapshot | 0.7996040 | 73 / 214 at recorded snapshot |
| Private Leaderboard | **0.8434020** | **62** |

Public component metrics:

| Metric | Score |
|---|---:|
| F1_TEXT | 0.99228 |
| F1_TIoU | 0.71702 |
| TIoU_crack | 0.80372 |
| TIoU_hotspot | 0.44755 |
| TIoU_solar_panel | 0.89979 |

Private component-level metrics were not shown in the supplied leaderboard evidence, so Public component metrics are not reused as Private metrics.

---

## Integrity

Final submission SHA256:

```text
8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
```

Use:

```bash
sha256sum -c SHA256SUMS.txt
```

The final package workflow verifies:

- runtime-junk cleanup
- credential scan
- internal file SHA manifest
- clean extraction
- final artifact SHA
- byte-exact replay
- organizer checker
- final object counts

---

## Data and Licensing

- Organizer data are not redistributed.
- Final trained weights used by the solution are included.
- Third-party software and pretrained models remain subject to their own licenses.
- No project-wide open-source license is implied unless a dedicated `LICENSE` file is later added.

---

## Team

**TEAM_11320**  
AI CUP 2026 Solar Panel Defect Detection & Root-Cause Analysis
