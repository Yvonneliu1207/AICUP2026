# AI CUP 2026 — TEAM_11320

太陽能板瑕疵檢測與根因分析比賽

Solar Panel Defect Detection and Root-Cause Analysis

## Final Version / 最終交付版本：v3.1.0

| Leaderboard | Score | Rank |
|---|---:|---:|
| Private | 0.8434020 | 62 / 368 |
| Public | 0.7996040 | 165 / 368 |

## Download / 程式碼下載

- [下載完整程式碼 ZIP](https://github.com/Yvonneliu1207/AICUP2026/releases/download/solar-v3.1.0-final/TEAM_11320_Source_Code.zip)
- [GitHub ZIP File](releases/v3.1.0/TEAM_11320_Source_Code.zip)
- [TRAINING.md 訓練說明](solar_panel_defect_final_v3_1_0/TRAINING.md)
- [English README](solar_panel_defect_final_v3_1_0/README.md)
- [繁體中文操作說明](solar_panel_defect_final_v3_1_0/README_ZH_TW.md)

Package: TEAM_11320_Source_Code.zip

Size: 238,319,225 bytes

ZIP SHA256:

    53dd89fb690a9a05ed9931ecf65d058b0543c94d432b69d3afac8455e1f7fa8d

## Quick Start / 快速重現

Download and extract the ZIP, prepare the environments
and official datasets according to TRAINING.md.

From the extracted TEAM_11320_Source_Code directory:

~~~bash
bash reproduce_submission.sh \
    --train-root /path/to/train \
    --test-root /path/to/test \
    --output ./output
~~~

Output:

    output/submission.json

The output directory must not already exist.

## Reproduction Results / 重現成果

| Item | Result |
|---|---:|
| Test images | 1,392 |
| Total objects | 65,183 |
| Normal solar panels | 64,126 |
| Crack | 53 |
| Hotspot | 1,004 |
| Official format check | PASS |
| Historical reproduction | Byte-exact PASS |

Final submission SHA256:

    8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a

## Method / 方法

- YOLO11s-OBB panel localization
- EfficientNet-B0 defect classification
- IR canonical and scene-relative features
- 16-dimensional PU ranking
- Historical postprocessing and submission generation

## Reproduction Scope / 重現範圍

Integrated historical reproduction was verified on Ubuntu
using original IR images, preserved historical geometry,
intermediate artifacts and recorded candidate-selection decisions.

Historical candidate selection used Public Leaderboard feedback.

Full independent image-to-final inference, fresh environment
installation and complete historical retraining have not
been fully verified.

## Future Work / 未來研究方向

Hotspot reason text was held constant during later development
to reduce experimental variables affecting JSON validation,
text evaluation and visual model development.

Future work includes:

- Image-specific root-cause generation
- Visual-semantic consistency verification
- Independent JSON and content validation
- Improved cross-scene generalization
- Complete image-to-final inference

根因文字於開發後期暫時固定，以控制實驗變因，
個別化根因生成列為未來研究方向。

Competition compliance remains subject to organizer review.

## Competition Report / 競賽報告

The current competition report corresponds to v3.1.0
and is provided through the official submission process.

## Previous Versions / 歷史版本

v2 and v3.0.2 have been superseded by v3.1.0
and are retained for historical reference only.

正式交付及重現請使用 v3.1.0 ZIP。

## Distribution / 發布說明

Public distribution has been approved by the team.

The ZIP preserves historical files and verification records.
Current public documentation supersedes archived
development-stage distribution status descriptions.


## Backup Download / 備援下載

- [Git LFS ZIP](https://media.githubusercontent.com/media/Yvonneliu1207/AICUP2026/edfee174be128130eb98a49dd018301d12fbbbf9/releases/v3.1.0/TEAM_11320_Source_Code.zip)

The GitHub Release ZIP is the primary download.
Both files have the same SHA256.

GitHub Release 為主要下載管道，
Git LFS 為備援下載管道。
