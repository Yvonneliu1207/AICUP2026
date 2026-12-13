# TEAM_11320 — Training and Submission Reproduction

AI CUP 2026 太陽能板瑕疵檢測與根因分析比賽 | v3.1.0

本文件說明資料前處理、模型訓練與最後 Submission 的重現方法。若只需重現最後結果，直接依第 1、2 節操作，不必重新訓練 Detector 或 Classifier。第 3–5 節提供重訓與方法說明；不保證重新訓練的權重與歷史權重逐位元相同。

## 1. 環境與資料集 / Environment and data

在解壓後的 `TEAM_11320_Source_Code` 根目錄執行下列設定（Bash）：

```bash
export DELIVERY_ROOT="$PWD"
export PKG="$DELIVERY_ROOT/solar_panel_defect_final_v3_1_0"
export SRC="$PKG/src/core"
export TRAIN_ROOT="/path/to/train"
export TEST_ROOT="/path/to/test"
```

請將兩個資料集路徑換成實際絕對路徑。官方影像及標註由 Reviewer 自行取得，不包含在程式封包中。資料夾結構：

```text
train/
  EO/image/   EO/label/
  IR/image/   IR/label/
test/
  EO/image/
  IR/image/
```

訓練標註為 LabelMe JSON。整合歷史重現使用 IR 影像與封包內的歷史 Geometry，不需要重新生成 EO 偵測結果。

已驗證平台：Ubuntu Linux、Python 3.11.17。使用兩套 Conda 環境，避免合併 OpenCV 版本：

| 套件 | aicup_a0（特徵與 Ranking） | aicup_solar_bench（偵測、分類、幾何） |
|---|---|---|
| NumPy | 1.26.4 | 1.26.4 |
| pandas | 1.5.3 | 1.5.3 |
| SciPy | 1.17.1 | 1.17.1 |
| scikit-learn | 1.9.1 | 1.9.1 |
| OpenCV | 5.0.0.93 | 4.11.0.86 |
| PyTorch | 2.11.0+cu128 | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 | 0.26.0+cu128 |
| timm | 1.0.16 | 1.0.16 |
| Ultralytics | 不需要 | 8.4.157 |

既有環境可直接使用。新環境可依保存的版本清冊嘗試建立：

```bash
conda env create -f "$PKG/environment/ranking_20261212_portable.yml"
conda env create -f "$PKG/environment/detector_20261212_portable.yml"
```

完整版本見 `environment/*_20261212_pip_freeze.txt` 及上述 YAML。全新環境安裝尚未驗收；CUDA wheel 可能需要原相容套件來源，請勿在未重新驗證前任意替換版本。預訓練權重初始化可能需要下載 YOLO 或 timm 權重。歷史重現不需 GPU，至少預留 10 GiB 磁碟空間；深度模型重訓需相容 GPU、額外資料與磁碟空間。歷史工作站使用 RTX 5060 Ti 16 GB。

## 2. 一個指令重現最後 Submission / Reproduce the final submission

```bash
cd "$DELIVERY_ROOT"
bash reproduce_submission.sh \
    --train-root "$TRAIN_ROOT" \
    --test-root "$TEST_ROOT" \
    --output ./output
```

若環境無法自動定位，附加 `--python /path/to/aicup_a0/bin/python --bench-python /path/to/aicup_solar_bench/bin/python`。輸出目錄必須尚未存在。

此流程已在新解壓目錄與既有兩套環境實際驗收：重新生成 IR Canonical Features、五折 Ranking Scores、FULL701 與歷史後處理結果，最後輸出 `output/submission.json` 並自動檢查格式及 SHA256。

```bash
sha256sum output/submission.json
```

預期 SHA256：`8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a`

預期：1,392 張影像、65,183 個物件，其中 solar_panel 64,126、crack 53、hotspot 1,004。此 SHA256 對應本地保存的歷史最後有效檔案，非主辦單位伺服器出具的雜湊證明。不會上傳競賽平台。

## 3. Detector 訓練 / Panel localization

以下為依已保存程式 CLI 與歷史設定整理的重訓指令，尚未重新執行完整訓練驗收。所有訓練輸出寫入新目錄，保留交付權重不變。

```bash
conda activate aicup_solar_bench
WORK=$(mktemp -d "$HOME/TEAM11320_training.XXXXXX")
cd "$WORK"
```

### 3.1 LabelMe → YOLO OBB

```bash
for MOD in EO IR; do
    python "$SRC/convert_labelme_to_yolo_obb.py" \
        --src "$TRAIN_ROOT" --modality "$MOD" \
        --out "yolo_dataset_$MOD" --val-ratio 0.1 --seed 42 --copy
done
```

Detector 為單一 panel 類別的旋轉框定位模型；瑕疵分類由後續模型處理。上述分割方式依原始 CLI，歷史逐檔分割清冊未完整驗證。

### 3.2 EO / IR YOLO11s-OBB

```bash
python "$SRC/train.py" \
    --data yolo_dataset_EO/data_EO.yaml --modality EO \
    --model yolo11s-obb.pt --imgsz 1536 --epochs 150 --batch 8 \
    --nbs 64 --patience 30 --cache ram --workers 8 --device 0

python "$SRC/train.py" \
    --data yolo_dataset_IR/data_IR.yaml --modality IR \
    --model yolo11s-obb.pt --imgsz 640 --epochs 150 --batch 16 \
    --nbs 64 --patience 30 --cache ram --workers 8 --device 0
```

歷史參數保存於 `config/detector/EO_args.yaml`、`IR_args.yaml`，訓練紀錄保存於對應 `*_results.csv`。

| 項目 | EO | IR |
|---|---:|---:|
| Image size | 1536 | 640 |
| Batch | 8 | 16 |
| Epoch 上限 / 實際 | 150 / 150 | 150 / 111 |
| 歷史訓練時間 | 7,607.34 s | 997.725 s |

共用設定：seed 42、AMP、nbs 64、patience 30、optimizer auto、lr0 0.01、lrf 0.01、momentum 0.937、weight decay 0.0005、warmup 3 epochs、cosine LR。旋轉 180°、水平/垂直翻轉各 0.5、mosaic 1.0（最後 15 epochs 關閉）、translate 0.1、scale 0.5、max_det 300。原始程式與 YAML 為完整設定依據；未暴露於 CLI 的參數依原始程式與套件預設值運作。

兩個 Detector 歷史訓練時間合計 8,605.065 s（約 2 小時 23 分 25 秒），不包含其他模型。歷史完整訓練峰值 VRAM 尚無足夠證據。

交付使用原始權重（不要覆蓋）：

- `weights/detector/EO_yolo11s-obb-3_best.pt`
- `weights/detector/IR_yolo11s-obb_best.pt`

## 4. Classifier 訓練 / Crack and hotspot classification

以透視校正裁切產生 ImageFolder 訓練資料，EO 分類 crack / solar_panel，IR 分類 hotspot / solar_panel。以下為已恢復的 v08 基礎重訓方法：

```bash
for MOD in EO IR; do
    python "$SRC/build_crops.py" \
        --src "$TRAIN_ROOT" --modality "$MOD" \
        --out "crops_$MOD" --val-ratio 0.15 \
        --normal-per-anomaly 20 --pad 0 --seed 42
    python "$SRC/train_classifier.py" \
        --data "crops_$MOD" --out "clf_${MOD}_retrained.pt" \
        --model efficientnet_b0 --imgsz 224 --epochs 30 \
        --batch 64 --lr 0.0003 --workers 8 --device cuda \
        --select anomaly_f1 --erasing 0.25
done
```

原始 `build_crops.py` 支援 IR 色彩域模擬 `--sim-colormap INFERNO`（灰階→colormap→灰階）及 `--png`；`train_classifier.py` 支援 `--select pr_auc` 與 `--erasing 0`。這些是已確認的程式功能，不代表已證實最終 IR checkpoint 使用全部上述參數。原始 `synthetic_colormap_val.py` 與完整歷史模擬驗證、最終 IR 訓練命令尚未完整復原；不能將上述基礎重訓視為 `clf_IR_sim.pt` 的精確訓練重現。Classifier 歷史訓練耗時及峰值 VRAM 未完整驗證。

交付權重：`weights/classifier/clf_EO_v08.pt`、`weights/classifier/clf_IR_sim.pt`。基礎推論使用 IR grayscale 模式。

## 5. IR Ranking 與最後後處理 / Historical ranking

第 2 節指令已包含實際 Ranking 重現，不需另行執行歷史 launcher。流程：

1. 讀取官方 IR 影像與保存的歷史 Geometry、訓練標籤。
2. 透視校正為 128×64，border fraction 0.06；場景 pixel median 與 1.4826×MAD 正規化（MAD floor 1.5、z clip 8）。生成 train 26,664、test 28,195 筆特徵。
3. 使用歷史 `LOCAL_PLUS_ABSOLUTE_CLUSTER` 16 維特徵；StandardScaler、Logistic Regression（lbfgs、class_weight=balanced、C=0.1、max_iter=2000），五折 GroupKFold 依場景分組。正例場景中的負例採 PU weight 0.5。重新擬合固定五折，不重新搜尋模型參數。
4. 重新生成 OOF 與 test scores，透過幾何 Crosswalk 對齊歷史 panel，執行 FULL701、ABS18–21 與歷史 Cross 選取決策。
5. 保存原有 EO 結果與根因文字配置，輸出最後 JSON。

原始 Canonical Builder 位於 `src/postprocess/IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1.py`；實際歷史 Ranking 程式 `IR_PU_WEIGHT_FEATURE_ABLATION_v1.py`、FULL701 Builder `IR_PU_ABS_CLUSTER_TOP1000_SUBMISSION_BUILD_v1.py` 及相關來源保存在 `historical_evidence/`。`WP718B_Kit/bindings.json`（交付根目錄下）記錄實際執行來源與雜湊；請依單一入口執行，勿直接啟動含舊工作站路徑的歷史 shell scripts。

已驗證兩份 Ranking CSV（FINAL_TEST_SCORES、OOF_PANEL_SCORES）及最後 JSON 位元組一致。Canonical CSV 僅在所有非路徑欄位一致後，正規化歷史路徑欄位再驗證雜湊。Crosswalk 數值容許誤差 1e-4，嚴格 CSV byte identity 尚未通過。Domain shift 仍存在（最佳相對表示 domain AUC 0.807587）。

## 6. 基礎影像推論 / Optional base inference

若需直接測試原始 Detector 與 Classifier 權重（不是最後 Submission）：

```bash
conda activate aicup_solar_bench
BASE_OUT=$(mktemp -d "$HOME/TEAM11320_base.XXXXXX")
bash "$PKG/run_inference_template.sh" "$TEST_ROOT" "$BASE_OUT/base_submission.json"
```

此指令執行 EO/IR 基礎推論，不會完整執行歷史 Ranking、根因文字及最終候選選取。正式重現仍使用第 2 節。

## 7. 重現範圍與限制 / Reproducibility and limitations

- 交付保存歷史來源、權重與中間資料；單一指令已在 Ubuntu 新解壓目錄成功生成 byte-exact Final JSON。全新環境、異機安裝與完整 Detector/Classifier 重訓尚未驗證。
- 最後結果依賴歷史 Geometry、GOLDEN、CHAMPION、EO 結果與根因配置，不是完全獨立的原始影像到最後結果推論。部分早期 EO、Visual KNN、DRP、合成色彩驗證程式與 SUBMISSION_27 尚未完整恢復；原始影像缺少歷史內容 SHA256 清冊。
- 歷史候選選取曾使用 Public Leaderboard 回饋，包括個別物件成員的選取決策；最終 1,004 個 hotspot 採相同代表根因句。重現保留這些歷史決策，沒有新的模型選擇或競賽提交，不將固定文字描述為逐影像生成的根因。
- 官方格式檢查及本地 SHA256 一致不代表競賽合規已獲認定。完整歷史訓練尚未完全驗證；公開授權已由團隊確認，競賽合規仍以主辦單位審查為準。

完整證據：`config/detector/`、`environment/`、`provenance/`、`historical_evidence/`、`delivery_v3_1_0/`（位於內層程式封包）。本文件為交付補充說明，不修改任何歷史程式或權重。


## 8. 正式程式碼下載 / Final package download

- [TEAM_11320_Source_Code.zip](https://github.com/Yvonneliu1207/AICUP2026/releases/download/solar-v3.1.0-final/TEAM_11320_Source_Code.zip)

請下載並解壓完整 ZIP，再依第 1、2 節執行。

開發後期固定熱斑代表根因文字的目的為控制實驗變因，
個別化根因生成及語意品質驗證列為未來研究方向。

公開授權已由團隊確認；本文件更新取代歷史封包內
開發階段的發布狀態說明，不改變歷史模型與預測結果。


## Backup Download / 備援下載

- [Git LFS ZIP](https://media.githubusercontent.com/media/Yvonneliu1207/AICUP2026/edfee174be128130eb98a49dd018301d12fbbbf9/releases/v3.1.0/TEAM_11320_Source_Code.zip)

The GitHub Release ZIP is the primary download.
Both files have the same SHA256.

GitHub Release 為主要下載管道，
Git LFS 為備援下載管道。
