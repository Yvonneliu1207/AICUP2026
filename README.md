# AICUP2026

[English](#english) | [繁體中文](#繁體中文)

<a id="english"></a>

## English

Repository for AI CUP 2026 work and reproducibility packages.

### Projects

#### Solar Panel Defect Detection & Root-Cause Analysis - TEAM_11320

Final reproducibility package:

[`solar_panel_defect_final_v2/`](solar_panel_defect_final_v2/)

Key result:

- Private Leaderboard: **0.8434020 / Rank 62**
- Last valid Public snapshot: **0.7996040**

Advisor / reviewer quick start:

```bash
git clone https://github.com/Yvonneliu1207/AICUP2026.git
cd AICUP2026/solar_panel_defect_final_v2

sha256sum -c SHA256SUMS.txt

python replay/reproduce_final_submission.py \
  --package-root "$PWD" \
  --out replay/REPRODUCED_FINAL_SUBMISSION.json

python tools/official_checker/make_submission.py \
  --check replay/REPRODUCED_FINAL_SUBMISSION.json \
  --test-images tools/official_checker/test_images.csv
```

The report reproduction guide and editable report are under:

```text
solar_panel_defect_final_v2/docs/report/
```

### Existing Material

The pre-existing repository material remains under:

[`AICUP2026_preflight_pipeline/`](AICUP2026_preflight_pipeline/)

---

<a id="繁體中文"></a>

## 繁體中文

本 Repository 收錄 **AI CUP 2026** 競賽相關成果與可重現性（reproducibility）套件。

### 專案

#### 太陽能板缺陷偵測與根因分析 — TEAM_11320

最終可重現性套件位於：

[`solar_panel_defect_final_v2/`](solar_panel_defect_final_v2/)

主要競賽成果：

- Private Leaderboard：**0.8434020 / 第 62 名**
- 最後有效的 Public 成績快照：**0.7996040**

指導老師／審查者快速重現方式：

```bash
git clone https://github.com/Yvonneliu1207/AICUP2026.git
cd AICUP2026/solar_panel_defect_final_v2

sha256sum -c SHA256SUMS.txt

python replay/reproduce_final_submission.py \
  --package-root "$PWD" \
  --out replay/REPRODUCED_FINAL_SUBMISSION.json

python tools/official_checker/make_submission.py \
  --check replay/REPRODUCED_FINAL_SUBMISSION.json \
  --test-images tools/official_checker/test_images.csv
```

競賽報告重現說明與可編輯版報告位於：

```text
solar_panel_defect_final_v2/docs/report/
```

其中包含最終模型、重現腳本、驗證工具、環境資訊、SHA256 完整性檢查，以及競賽報告相關資料，可供指導老師、審查者或其他研究人員獨立檢查最終結果。

### 既有資料

原 Repository 中既有的前期資料仍保留於：

[`AICUP2026_preflight_pipeline/`](AICUP2026_preflight_pipeline/)

### 資料與重現性說明

- 本 Repository **不重新散布主辦單位提供的訓練／測試影像資料**。
- 最終重現套件提供提交結果重建與完整性驗證所需的程式、設定與模型成果。
- 建議先執行 `sha256sum -c SHA256SUMS.txt`，確認檔案完整性後，再執行最終 submission replay。
- 更完整的模型、環境、效能與競賽結果說明，請參閱 [`solar_panel_defect_final_v2/README.md`](solar_panel_defect_final_v2/README.md)。
