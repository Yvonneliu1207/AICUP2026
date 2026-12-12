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

<!-- SOLAR_V302_RELEASE_BEGIN -->

---

## AI CUP 2026 — Solar Panel Defect Detection FINAL v3.0.2

### Competition Results

| Metric | Public Leaderboard | Private Leaderboard |
|---|---:|---:|
| Overall Score | 0.7996040 | 0.8434020 |
| Rank | 165 / 368 | 62 / 368 |

- Team: TEAM_11320
- Last valid submission: 2026-11-11 19:35:46 (UTC+8)
- Private ranking percentile: Top 16.85%
- Relative ranking improvement: 103 positions

The Public and Private scores evaluate the submitted
predictions on different evaluation subsets.
The score difference does not establish an independent
algorithmic improvement or prove the absence of overfitting.

### Release Artifacts

- [FINAL v3.0.2 Source Package](solar_panel_defect_final_v3_0_2/)
- [Release Instructions](solar_panel_defect_final_v3_0_2/README_RELEASE_V3_0_2.md)
- [Public Technical Report](docs/report/TEAM_11320_Final_Report_PUBLIC_v3_0_2.pdf)
- [Previous V2 Package](solar_panel_defect_final_v2/)

### Engineering Verification

| Verification | Status |
|---|---|
| Original final submission preserved | PASS |
| Seven model artifacts preserved | PASS |
| Package files | 94 |
| SHA256 manifest | 93 files verified |
| Frozen-anchor replay | Byte-exact PASS |
| Official format checker | PASS |
| Historical base inference benchmark | Verified |
| Full image-to-final reproduction | Not fully verified |
| Full training reproduction | Not fully verified |
| Competition compliance | Subject to organizer review |

### SHA256

Original final submission:

    8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a

FINAL v3.0.2 candidate ZIP:

    8e6a83fca720dfe008fdfae9651922799a78da5d32f2c8610ee47bbec53ae40c

### Historical Benchmark

| Metric | Result |
|---|---:|
| Test images | 1,392 |
| Base inference time | 86.780 s |
| Average latency | 62.342 ms/image |
| Throughput | 16.041 images/s |
| GPU sampled peak memory | 3,215 MiB |
| GPU sampled peak utilization | 94% |
| Frozen replay time | 1.60 s |

Base inference and frozen replay are separate measurements.
Their sum is not a verified end-to-end inference time.

### Limitations

Frozen replay reproduces the original submission from
preserved historical candidate artifacts. It does not
establish complete image-to-final reproducibility.

Some historical intermediate dependencies and root-cause
generation provenance remain unavailable.

Third-party resources remain subject to their respective
licenses and competition data-use requirements.

---

## 繁體中文 — FINAL v3.0.2 版本說明

本專案為 AI CUP 2026 太陽能板瑕疵檢測與根因分析競賽
TEAM_11320 的技術成果及工程重現候選版本。

### 競賽成果

- Public Overall：0.7996040，排名 165 / 368。
- Private Overall：0.8434020，排名 62 / 368。
- Private 排名位於前 16.85%。
- Public 至 Private 相對排名前移 103 名。
- 最後有效提交：2026 年 11 月 11 日 19:35:46。

### 程式碼與技術報告

- [FINAL v3.0.2 程式碼](solar_panel_defect_final_v3_0_2/)
- [最新版操作說明](solar_panel_defect_final_v3_0_2/README_RELEASE_V3_0_2.md)
- [去識別化公開技術報告](docs/report/TEAM_11320_Final_Report_PUBLIC_v3_0_2.pdf)
- [歷史 V2 版本](solar_panel_defect_final_v2/)

### 工程驗收成果

本版本共包含 94 份檔案及 93 筆內容 SHA256。

原始七份模型資源、歷史候選結果及最後有效提交 JSON
保持不變，並已通過 byte-exact frozen replay
及官方提交格式檢查。

### 重現性與限制

Frozen replay 並不等同於完整影像至最終提交結果的重現。
歷史中間資料、完整訓練重現及根因文字生成來源
仍存在尚未完成驗證的部分。

Public 與 Private 使用不同評測子集，
成績差異不應直接解讀為同一資料上的演算法增益。

正式競賽合規及獲獎資格仍以主辦單位審查為準。

### 個人資料保護

本 repository 僅提供去識別化公開技術報告。
正式作者聯絡資料、指導教授聯絡資料及簽署版本
不對外公開。

<!-- SOLAR_V302_RELEASE_END -->


<!-- SOLAR_V302_MAC_REPLAY_BEGIN -->

### Cross-platform Frozen Replay Verification

The FINAL v3.0.2 frozen artifact replay was successfully
verified on the following environments:

| Environment | Verification |
|---|---|
| Original Ubuntu workstation | PASS |
| Independent Linux cleanroom | PASS |
| macOS MacBook, with compatibility tools | PASS |

macOS acceptance date: 2026-12-12.

- Semantic replay: PASS
- Byte-exact replay: PASS
- Official format checker: PASS
- Images: 1,392
- Objects: 65,183
- Anomalies: 1,057
- Exit code: 0

Reproduced final SHA256:

    8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a

On macOS systems without GNU Coreutils, compatibility
wrappers for realpath and sha256sum were used outside
the frozen source package. No original package files
were modified.

This verification covers frozen artifact replay only,
not full image inference or model retraining.

### macOS 跨平台重現驗收

2026 年 12 月 12 日，本隊於 MacBook 成功完成
Frozen Replay、Byte-exact SHA256 驗證及官方格式檢查。

重現結果共包含 1,392 張影像、65,183 個物件，
其中異常物件 1,057 個。

macOS 所需之 realpath 與 sha256sum 相容工具
建立於原始程式封包之外，未修改凍結之模型、
原始預測結果或 94 份程式封包檔案。

此驗收限於 frozen artifact replay，
不代表完整影像推論與模型重新訓練已跨平台驗證。

<!-- SOLAR_V302_MAC_REPLAY_END -->
