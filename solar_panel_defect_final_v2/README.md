# AI CUP 2026 Solar Panel Defect Detection & Root-Cause Analysis

[English](#english) | [繁體中文](#繁體中文)

<a id="english"></a>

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

The final report document is not included in this public repository to protect team contact information. The reproduction guide provides the evidence and procedures needed to independently review the reported results.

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

---

<a id="繁體中文"></a>

# AI CUP 2026 太陽能板缺陷偵測與根因分析

**隊伍：** TEAM_11320  
**Repository 路徑：** `solar_panel_defect_final_v2/`  
**Private Leaderboard：** **0.8434020 / 第 62 名**  
**最後有效的 Public 成績快照：** **0.7996040**

本目錄收錄 TEAM_11320 參加 AI CUP 2026「太陽能板缺陷偵測與根因分析」之最終可重現性套件。

整體流程整合：

- EO/RGB YOLO11s-OBB 太陽能板定位
- 熱紅外線 IR YOLO11s-OBB 太陽能板定位
- 透視校正後的 panel crop
- EfficientNet-B0 Stage-2 分類
- 場景相對式 IR hotspot 排序
- Instance-level 根因文字路由
- 可決定性重現的最終 submission replay
- SHA256 與主辦單位 checker 驗證

> 本 Repository 不重新散布主辦單位提供的訓練／測試影像。

---

## 指導老師／審查者快速開始

Clone Repository：

```bash
git clone https://github.com/Yvonneliu1207/AICUP2026.git
cd AICUP2026/solar_panel_defect_final_v2
```

驗證 Repository snapshot：

```bash
sha256sum -c SHA256SUMS.txt
```

重現完全相同的最終 submission artifact：

```bash
python replay/reproduce_final_submission.py \
  --package-root "$PWD" \
  --out replay/REPRODUCED_FINAL_SUBMISSION.json
```

預期 SHA256：

```text
8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
```

核對：

```bash
sha256sum replay/REPRODUCED_FINAL_SUBMISSION.json
sha256sum final_submission/FINAL_SUBMISSION.json
```

執行套件內附的 submission checker：

```bash
python tools/official_checker/make_submission.py \
  --check replay/REPRODUCED_FINAL_SUBMISSION.json \
  --test-images tools/official_checker/test_images.csv
```

預期凍結後的最終統計：

```text
images      = 1392
objects     = 65183
solar_panel = 64126
crack       = 53
hotspot     = 1004
anomaly     = 1057
```

---

## 報告重現

競賽報告可透過下列檔案獨立審查：

```text
docs/report/REPORT_REPRODUCTION.md
```

`REPORT_REPRODUCTION.md` 說明報告中各項量化結果的來源，包括：

- 硬體／軟體環境
- Detector 訓練時間
- Classifier 重跑時間
- 完整 EO+IR inference benchmark
- GPU peak memory
- Byte-exact 最終 replay
- 成功／失敗案例探勘
- Public / Private leaderboard 數值
- 檔案與 artifact SHA256 檢查

為保護團隊聯絡資料，本公開儲存庫不包含最終報告文件。評審與指導老師仍可透過報告重現指南，獨立檢視報告結果所對應的證據與重現流程。

---

## 最終模型檔案

| 元件 | Artifact | 主要設定 |
|---|---|---|
| EO detector | `weights/detector/EO_yolo11s-obb-3_best.pt` | YOLO11s-OBB, `imgsz=1536` |
| IR detector | `weights/detector/IR_yolo11s-obb_best.pt` | YOLO11s-OBB, `imgsz=640` |
| EO classifier | `weights/classifier/clf_EO_v08.pt` | EfficientNet-B0 |
| IR classifier | `weights/classifier/clf_IR_sim.pt` | EfficientNet-B0 |
| Relative hotspot ranker | `weights/ranking/r_relative_hotspot_ranker_v1/FINAL_MODEL.pkl` | scene-relative |
| Absolute-cluster ranker | `weights/ranking/ir_pu_absolute_cluster_ranker_v1/FINAL_MODEL.pkl` | stability analysis |
| Text assets | `text/` | reason routing / retrieval |

---

## Repository 目錄結構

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

## 執行環境

最終環境紀錄檔位於 `environment/`。

主要版本：

| 元件 | 版本 |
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

Benchmark 工作站：

- CPU：Intel Core i5-14400F，10 cores / 16 threads
- GPU：NVIDIA GeForce RTX 5060 Ti，16,311 MiB VRAM
- RAM：62 GiB

---

## 已記錄的訓練／推論證據

由凍結的 detector `results.csv` 所得到的訓練時間：

| 模型 | 記錄 Epoch 數 | 訓練時間 |
|---|---:|---:|
| EO YOLO11s-OBB | 150 | 2:06:47.34 |
| IR YOLO11s-OBB | 111 | 0:16:37.73 |

Classifier 可重現性重跑：

| Classifier | Runtime | Peak GPU memory |
|---|---:|---:|
| EO EfficientNet-B0 | 348.23 s | 12,222 MiB |
| IR EfficientNet-B0 | 385.20 s | 12,213 MiB |

完整 EO+IR base image inference benchmark：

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

可決定性最終 artifact replay：

```text
REAL_SEC = 1.60
```

此 replay 時間代表 artifact reconstruction 所需時間，不應與影像 inference 時間混為一談。

---

## 競賽成績

| Split | Overall | 名次 |
|---|---:|---:|
| 最後有效的 Public snapshot | 0.7996040 | 記錄當時 73 / 214 |
| Private Leaderboard | **0.8434020** | **62** |

Public component metrics：

| Metric | Score |
|---|---:|
| F1_TEXT | 0.99228 |
| F1_TIoU | 0.71702 |
| TIoU_crack | 0.80372 |
| TIoU_hotspot | 0.44755 |
| TIoU_solar_panel | 0.89979 |

所提供的 leaderboard 證據中並未顯示 Private component-level metrics，因此本專案不會將 Public component metrics 誤當作 Private metrics 使用。

---

## 完整性驗證

最終 submission SHA256：

```text
8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
```

執行：

```bash
sha256sum -c SHA256SUMS.txt
```

最終套件流程會驗證：

- Runtime junk 清除
- Credential scan
- 內部檔案 SHA manifest
- Clean extraction
- 最終 artifact SHA
- Byte-exact replay
- 主辦單位 checker
- 最終 object counts

---

## 資料與授權

- 不重新散布主辦單位資料。
- 本解法實際使用的最終訓練權重已包含於套件中。
- 第三方軟體與 pretrained models 仍受其各自授權條款約束。
- 除非後續加入專用 `LICENSE` 檔，否則不代表整個專案已採用任何特定開源授權。

---

## 隊伍

**TEAM_11320**  
AI CUP 2026 太陽能板缺陷偵測與根因分析
