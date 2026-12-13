# AI CUP 2026 太陽能板瑕疵檢測與根因分析 — TEAM_11320

## 如何重現最後的 Submission

準備兩套 Python 環境（見下方）及官方 train、test 資料夾，各自包含 `IR/image`。在解壓後的根目錄執行：

```bash
bash reproduce_submission.sh --train-root /path/to/train --test-root /path/to/test --output ./output
```

程式重新生成 IR 特徵、五折 Ranking Scores，並使用封存的歷史 Geometry、GOLDEN、CHAMPION 等中間資料重現 FULL701 與 ABS/Cross 後處理決策，再執行官方格式檢查與 SHA256 驗證。輸出 `output/submission.json`。不會上傳競賽平台。每次須使用新輸出目錄。

預期結果：1,392 張影像、65,183 個物件、53 個 crack、1,004 個 hotspot。
SHA256：`8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a`（本地歷史最終檔案，尚無伺服器 SHA256 證明）。

## 環境

Linux、Python 3.11.17。沿用已驗收的 `aicup_a0`（NumPy 1.26.4、pandas 1.5.3、SciPy 1.17.1、scikit-learn 1.9.1、OpenCV 5.0.0）與 `aicup_solar_bench`（OpenCV 4.11.0）。完整環境資料在內層封包 `environment/`；全新安裝尚待驗證。至少保留 10 GiB 磁碟空間。歷史重現不需 GPU。若無法自動找到環境，附加 `--python /path/to/aicup_a0/bin/python --bench-python /path/to/aicup_solar_bench/bin/python`。入口使用 Python 3.9 以上（可透過 LAUNCHER_PYTHON 指定）。

## 方法與限制

YOLO11-OBB 定位太陽能板，EO 裁切影像分類裂損，IR 場景相對特徵及 Ranking Model 分類熱斑。最後歷史後處理使用保存的中間資料與 Public Leaderboard 回饋形成的物件選取決策，所有最終 hotspot 使用相同代表根因句。本流程是歷史重現，並非完全獨立的原始 EO/IR 影像至最終預測。部分早期文字、EO、DRP 程式及完整訓練重現仍缺漏或未驗證。Crosswalk 映射及分數一致，幾何容許誤差 1e-4；中間 CSV 尚未達成嚴格位元組一致性。原始影像缺乏歷史 SHA256 清冊。公開授權已由團隊確認；官方 checker 僅驗證格式，競賽合規仍以主辦單位審查為準。

原始程式、權重、設定及歷史證據均保存在 `solar_panel_defect_final_v3_1_0/`。其中 `run_inference_template.sh` 為基礎推論入口，並非完整最終重現。詳細限制見 `delivery_v3_1_0/`，驗收見 `historical_evidence/`。新入口僅包裝已驗收的歷史演算法，不新增模型選擇。

若僅要快速驗證歷史中間資料，可執行 `bash reproduce_submission.sh --mode historical --output ./historical_output`；`--mode frozen` 僅重現凍結檔案。兩者皆不取代預設的整合歷史運算。


## 正式程式碼下載

- [v3.1.0 完整 ZIP](https://github.com/Yvonneliu1207/AICUP2026/releases/download/solar-v3.1.0-final/TEAM_11320_Source_Code.zip)
- [TRAINING.md 訓練說明](TRAINING.md)

請下載並解壓完整 ZIP 後執行，
不要直接在本文件目錄執行。

## 未來研究方向

開發後期為降低 JSON 格式驗證、文字評分與視覺模型
效能分析之間的實驗變因，暫時固定熱斑代表根因文字，
使定位、分類及排序模型能在一致條件下持續改善。

未來研究方向：

1. 依個別影像特徵自動生成根因說明。
2. 影像與根因文字的語意一致性。
3. 獨立的 JSON 格式與內容品質驗證。
4. 跨場景泛化能力。
5. 完整影像至最終結果的自動化推論。

目前公開操作說明已取代歷史文件中的開發階段發布狀態。


## Backup Download / 備援下載

- [Git LFS ZIP](https://media.githubusercontent.com/media/Yvonneliu1207/AICUP2026/edfee174be128130eb98a49dd018301d12fbbbf9/releases/v3.1.0/TEAM_11320_Source_Code.zip)

The GitHub Release ZIP is the primary download.
Both files have the same SHA256.

GitHub Release 為主要下載管道，
Git LFS 為備援下載管道。
