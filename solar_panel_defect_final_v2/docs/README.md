# Baseline v0：YOLO11-OBB 單一 class(panel) 偵測 + 全 normal + 空 reason

目標：**先跑通整條「訓練 → 推論 → 產生提交檔」的流程**，拿到一版能對照官方格式、
可提交的結果，再往多類別 / 根因文字疊功能。

## 這一版做什麼、不做什麼
- ✅ 用 YOLO11-OBB 偵測影像中「每一片太陽能板模組」(旋轉矩形)
- ✅ 所有偵測框一律當成 `solar_panel`(normal)
- ✅ 根因文字 `reason` 一律給空字串(正常板本來就沒有根因)
- ✅ 輸出成每張圖一個 Labelme 格式 JSON(與訓練標註同 schema)
- ❌ 還不分 crack / hotspot / string_offline(下一版)
- ❌ 還沒產生異常根因文字(下一版)

> 因為異常類別的分數在這版都是 0，這版的 Public 分數**大概率還不會超過 baseline 0.6523**。
> 它的價值是「把管線、座標、提交格式全部驗證正確」，讓下一版加分類/文字時能穩定疊上去。

## 環境
```bash
pip install -r requirements.txt
# 需要 NVIDIA GPU。首次會自動下載 yolo11*-obb.pt 預訓練權重。
```

### ⚠️ RTX 50 系列(Blackwell)必讀
RTX 5070 是 Blackwell 架構(sm_120)，舊版 PyTorch 不支援、會直接報
`no kernel image is available`。請先裝支援 CUDA 12.8 的新版 PyTorch：
```bash
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
確認印出 True 與 RTX 5070 再開始訓練。

## 🖥️ 本機設定範例：RTX 5070 Laptop(8GB VRAM)+ 64GB RAM
8GB VRAM 是瓶頸；策略是「小 real batch 塞進 VRAM，用 nbs 梯度累積維持等效 batch 64，
並用 64GB RAM 開 cache=ram 把 GPU 餵滿」。

```bash
# IR(640x512，輕鬆)
python train.py --data yolo_dataset_IR/data_IR.yaml --modality IR \
    --model yolo11s-obb.pt --imgsz 640 --batch 16 --cache ram --workers 8 \
    --epochs 150 --device 0

# EO(1920x1080，吃緊、小物件多 → 優先保 imgsz)
python train.py --data yolo_dataset_EO/data_EO.yaml --modality EO \
    --model yolo11s-obb.pt --imgsz 1280 --batch 4 --cache ram --workers 8 \
    --epochs 150 --device 0
```
- `--nbs 64` 是預設，等效 batch 會自動維持在 64；即使 real batch 只有 2~4，訓練依然穩定。
- **EO 若 OOM**，依序退：`--batch 2` → `--imgsz 1024 --batch 6` → 換 `yolo11n-obb.pt`。
- 減少記憶體碎片 OOM：訓練前設 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- `--cache ram` 約用 6~7GB 系統記憶體(EO)，你 64GB 沒問題；想省 RAM 可改 `--cache disk`。
- 監看用量：另開終端跑 `nvidia-smi -l 1` 看 VRAM，還有空間就把 batch 往上加一階。

## 資料夾假設
你的 1046 筆訓練資料維持官方結構：
```
train/
  EO/image/train_XXXX.jpg    EO/label/train_XXXX.json
  IR/image/train_XXXX.jpg    IR/label/train_XXXX.json
```

## 步驟

### 1) 轉檔 + 切 train/val(EO、IR 各跑一次)
```bash
python convert_labelme_to_yolo_obb.py --src /path/to/train --out yolo_dataset_EO --modality EO --val-ratio 0.1 --copy
python convert_labelme_to_yolo_obb.py --src /path/to/train --out yolo_dataset_IR --modality IR --val-ratio 0.1 --copy
```
會分別產生 `yolo_dataset_EO/data_EO.yaml`、`yolo_dataset_IR/data_IR.yaml`。
（`--copy` 是複製影像；同一台 Linux 且想省空間可拿掉，改用 symlink。）

### 2) 訓練(EO、IR 各一個模型，建議分開)
指令見上方「🖥️ 本機設定範例」——已針對 8GB VRAM 調好。權重輸出：
`runs/obb/EO_yolo11s-obb/weights/best.pt`、`runs/obb/IR_.../weights/best.pt`。

### 3) 推論、產生官方格式提交檔(EO+IR 合併成單一 JSON)
v0.2 已對齊官方 `make_submission.py` 的格式：單一 JSON、key=影像路徑、
物件只含 `label`/`points`(異常再加 `reason`)、無 confidence 欄位。

**正式提交(9/30 拿到官方 test set 與 test_images.csv 後)：**
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python predict_submit.py \
  --eo-weights runs/obb/.../EO_yolo11s-obb/weights/best.pt --eo-images /path/test/EO/image \
  --ir-weights runs/obb/.../IR_yolo11s-obb/weights/best.pt --ir-images /path/test/IR/image \
  --test-csv /path/test_images.csv \
  --out submission.json --conf 0.4
# 送出前用官方檢查器驗證：
python /path/make_submission.py --check submission.json
```

**9/30 前先驗格式(用 val 影像模擬)：**
```bash
# 先用手邊 val 影像生一份假的 test_images.csv
python make_test_csv.py --eo-images yolo_dataset_EO/images/val \
                        --ir-images yolo_dataset_IR/images/val --out test_images.csv
# 再推論(帶 --test-csv 指向剛生成的假清單)
python predict_submit.py \
  --eo-weights runs/obb/.../EO_yolo11s-obb/weights/best.pt --eo-images yolo_dataset_EO/images/val \
  --ir-weights runs/obb/.../IR_yolo11s-obb/weights/best.pt --ir-images yolo_dataset_IR/images/val \
  --test-csv test_images.csv --out submission.json --conf 0.4
# 丟給官方檢查器(把 make_submission.py 放到與 test_images.csv 同層，或用 --test-images 指定)
python /path/make_submission.py --check submission.json --test-images test_images.csv
```

**重點：`--conf` 建議 0.4~0.5(保守)。** 官方沒有 confidence 欄位、所有送出的框
都計入 Precision 分母，濫送低信心框會拉低分數。v0.1 的 0.25 太寬鬆。

## 提交格式(v0.2 已對齊官方，並通過官方 check())
- 單一 JSON，最外層 dict，key = `test/EO/image/xxx.jpg` 這類影像路徑，須與 test_images.csv 完全一致。
- 每物件：`label`(solar_panel/hotspot/crack，**無 string_offline**)、`points`(2~100 個 [x,y] 像素座標)。
- `reason` 只有 hotspot/crack 要填(≤500 字)；solar_panel 的會被忽略。
- 無 confidence 欄位。未列出的影像視為無偵測。
- v0.3 接分類器時，只要改 `predict_submit.py` 的 `label_for()` / `reason_for()` 兩個函式。

## 疑難排解 Troubleshooting(實戰驗證過)
本機 RTX 5070 Laptop(8GB)+ 64GB RAM 環境實際踩過並解決的問題：

1. **`torch.cuda.is_available()==False` / `Invalid CUDA 'device=0'`**
   多半是裝到 cu130 版 torch，但驅動只到 CUDA 12.8。改裝 cu128：
   ```bash
   pip uninstall -y torch torchvision && pip cache purge
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"  # 要 12.8 / True
   ```

2. **下載 torch/cudnn 一直斷線(BrokenPipe)或卡住(pypi.nvidia.com 很慢)**
   用 aria2c 續傳：
   ```bash
   conda install -c conda-forge aria2 -y
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --dry-run --report /tmp/report.json
   python -c "import json;[print(p['download_info']['url']) for p in json.load(open('/tmp/report.json'))['install']]" > /tmp/urls.txt
   mkdir -p ~/wheels && cd ~/wheels && aria2c -c -x16 -s16 -j4 -i /tmp/urls.txt
   pip install --find-links ~/wheels --index-url https://download.pytorch.org/whl/cu128 torch torchvision
   ```
   斷了就把 `aria2c` 那行再跑一次(會續傳)。

3. **`NumPy 1.x cannot be run in NumPy 2.x` / `numpy.core.multiarray failed to import`**
   NumPy 2.x 與 matplotlib 衝突。降版：`pip install "numpy<2"`。

4. **推論(predict_submit.py)在 EO(imgsz 1280)OOM**
   本版已改為「逐張推論 + 每張清 cache」，配合環境變數即可：
   ```bash
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   ```

5. **輸出路徑出現 `runs/obb/runs/obb/...` 疊兩層**
   因為在含 `runs/obb` 的目錄下跑、`project` 又是相對路徑所致，不影響訓練。
   在意的話用絕對路徑：`--project /abs/path/runs`。權重就在該 run 資料夾的
   `weights/best.pt`。

## review 時請提供給我
1. `train.py` 跑完印出的 **VAL metrics**（mAP50 / mAP50-95 / Precision / Recall）
2. `runs/obb/<modality>_*/` 底下的 **results.png、confusion_matrix、val 批次預測圖**
3. `submission/` 裡任一個 JSON（確認格式）※ v0.1.2 已驗證 EO/IR 皆正確
4. 你的 val 切法（是否按場景切、比例）與 GPU/顯存、實際 imgsz/batch

拿到這些我就能判斷：召回是否夠、有沒有漏框/重複框、imgsz 要不要加大、
以及下一步接多類別分類器該怎麼配。

## ⭐ v0.9.2.1 建議流程(目前版本，含 reviewer hotfix)
重點：先做零額度的 synthetic colormap 驗證證明色彩域假設，再用 detector 彩色/
classifier 灰階(B)當第一個 Public 實驗，最後才疊相對熱度(門檻用 val 校準、不猜)。

0) 改完程式先跑 regression tests：`python tests/test_core.py`(6/6 應全過)

1) ★零額度驗證 synthetic colormap(最有資訊量)：
```bash
python synthetic_colormap_val.py --ir-classifier clf_IR_v08.pt \
  --val-dir yolo_dataset_IR/images/val --gt-src ~/work/solar_2026/9_16_train_set/train --colormap INFERNO
```
看到「A 高、B 崩、C 恢復到接近 A」→ 強力支持色彩域假設 + BGR2GRAY 有效。

2) 離線比較 classifier 灰階(reviewer 的 B 實驗，最乾淨)：
```bash
python predict_submit.py ... --dump-audit audit_A_color.json                 # 對照
python predict_submit.py ... --ir-classifier-grayscale --dump-audit audit_B_clsgray.json  # B
```
先別加 thermal gate，單獨看 classifier 灰階有沒有讓 hotspot 機率分佈變健康。

3) 用 val 2D 校準門檻(prob × local_contrast，不猜)：
```bash
python calibrate_val.py --ir-weights ... --ir-images yolo_dataset_IR/images/val \
  --ir-classifier clf_IR_v08.pt --ir-imgsz 640 --gt-src ~/work/solar_2026/9_16_train_set/train \
  --thresholds 0.4 0.5 0.6 0.7 0.8 0.9 --lc-list 0 10 20 30 40
```

4) 產正式提交(leaderboard 格式；thermal gate 只作用 IR hotspot)：
```bash
python audit_to_submission.py --audit audit_B_clsgray.json --reason-bank reason_bank.json \
  --reason-field root_cause --eo-threshold 0.5 --ir-threshold <校準值> \
  --min-local-contrast <校準值> --out sub_v0921.json
```

reviewer hotfix(本版已修)：thermal gate 只作用 IR hotspot(不誤殺 crack)；thermal_z 不再爆值、
加 p99/top1pct/hot_pixel_frac/local_contrast_norm；local_contrast 可 val 校準；
train_classifier 加 --select pr_auc(重訓 IR 建議 --erasing 0、裁切 --png)；加 6 個 regression tests。
第一個 Public 建議送 B 版(classifier 灰階、gate OFF)，不要一次疊 gate(混淆因果)。

## 🎯 v0.9：YOLO11-seg(攻定位 geometry 天花板)
leaderboard 反推：all-normal=0.199 代表定位佔分數主體，而前段班 0.80 不可能用 OBB 矩形
達成 → 他們用實例分割。v0.8 的 TIoU_solar_panel=0.836、異常≈0.04 的天花板，根源是
**OBB 旋轉矩形不貼合 GT 透視四邊形、TIoU 嚴懲過覆蓋**。v0.9 把 Stage 1 換成 seg，輸出
貼合多邊形，直接拉高定位 TIoU(solar_panel 與異常同時受惠)。**分類器沿用 v0.8，不重訓。**

### 1) 轉 seg 格式(保留完整多邊形)
```bash
python convert_labelme_to_yolo_seg.py --src ~/work/solar_2026/9_16_train_set/train --modality EO --out yolo_seg_EO --val-ratio 0.1 --copy
python convert_labelme_to_yolo_seg.py --src ~/work/solar_2026/9_16_train_set/train --modality IR --out yolo_seg_IR --val-ratio 0.1 --copy
```

### 2) 訓練 seg(8GB：seg 比 OBB 吃記憶體，batch 要小)
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# EO：先試 imgsz 1536 batch 2；若 OOM 退 imgsz 1280 batch 2
python train.py --data yolo_seg_EO/data_EO.yaml --modality EO \
    --model yolo11s-seg.pt --imgsz 1536 --batch 2 --cache ram --device 0 \
    --epochs 150 --project runs/seg
# IR：imgsz 640
python train.py --data yolo_seg_IR/data_IR.yaml --modality IR \
    --model yolo11s-seg.pt --imgsz 640 --batch 8 --cache ram --device 0 \
    --epochs 150 --project runs/seg
```
首次下載 yolo11s-seg.pt。權重在 `runs/seg/EO_yolo11s-seg/weights/best.pt`。
**看 VAL metrics 的 mAP50-95(mask)** —— 這才是 seg 的定位品質。

### 3) 推論(seg 自動辨識 + 沿用 v0.8 分類器 + leaderboard 格式)
`predict_submit.py` 會自動辨識 seg(用 mask 輪廓多邊形，簡化至 ≤80 點)。
**推論 imgsz 必須等於訓練 imgsz**(同 v0.5 教訓)。
```bash
python predict_submit.py \
  --eo-weights runs/seg/EO_yolo11s-seg/weights/best.pt --eo-images .../test/EO/image --eo-classifier clf_EO_v08.pt --eo-imgsz 1536 \
  --ir-weights runs/seg/IR_yolo11s-seg/weights/best.pt --ir-images .../test/IR/image --ir-classifier clf_IR_v08.pt --ir-imgsz 640 \
  --reason-bank reason_bank.json --reason-field root_cause \
  --eo-anomaly-threshold 0.5 --ir-anomaly-threshold 0.5 --conf 0.55 \
  --format leaderboard --out sub_v09_seg.json
```
或先 `--dump-audit audit_v09.json` 再用 `audit_to_submission.py` 離線調門檻(同 v0.8)。

### 預期
- solar_panel TIoU 0.836 → 可能 0.9+(貼合多邊形)。因定位佔 70%，這對總分影響最大。
- 異常框也變貼合 → 配對率上升，異常 TIoU 有機會從 0.04 升到 0.1+。


另一 reviewer 審 v0.7 找到數個影響「機率校準」的真 bug，正是 test 大量 FP、val 樂觀但
test 崩的根源。本版全部修正；**需用修正後的 build_crops + train_classifier 重訓兩個分類器**。

修正(P0)：
1. **解雙重平衡**：`train_classifier.py` 原本同時用 WeightedRandomSampler + 異常 loss×2，
   把稀有類放大兩次、softmax 機率嚴重失真 → 改普通 shuffle + 普通 CrossEntropyLoss。
2. **以異常 F1 選 best**：原本用 val accuracy(不平衡任務會選錯) → 改 anomaly F1。
3. **val 不下採樣**：`build_crops.py` 原本 train/val 都下採樣正常板，使 val 類別先驗失真。
   → 只下採樣 train，**val 保留全部正常板(自然分佈)**，選門檻才可信。
4. **audit 補 p_normal**(每框 detector_conf / anomaly_prob / p_normal / polygon)。
5. **門檻校準**：新增 `calibrate_val.py`，在自然分佈 val 上掃異常門檻、算逐類 F1、選最佳。
6. **正式輸出格式**：`predict_submit.py --format leaderboard`(預設)＝ T1/T2 驗證可過 parser
   的格式(路徑 key、solar_panel/crack/hotspot、points、異常用 root_cause)。old/new 移為 debug。

### 重訓流程(v0.8 必做)
```bash
# 1) 重新裁切(val 不再下採樣)
python build_crops.py --src ~/work/solar_2026/9_16_train_set/train --modality EO --out crops_EO_v08 --normal-per-anomaly 20
python build_crops.py --src ~/work/solar_2026/9_16_train_set/train --modality IR --out crops_IR_v08 --normal-per-anomaly 20
# 2) 重訓(普通 CE、anomaly-F1 選 best)
python train_classifier.py --data crops_EO_v08 --out clf_EO_v08.pt --imgsz 224 --epochs 30 --batch 64 --device cuda
python train_classifier.py --data crops_IR_v08 --out clf_IR_v08.pt --imgsz 224 --epochs 30 --batch 64 --device cuda
# 3) 在自然分佈 val 掃門檻
python calibrate_val.py \
  --eo-weights runs/obb/.../EO_.../weights/best.pt --eo-images yolo_dataset_EO/images/val --eo-classifier clf_EO_v08.pt --eo-imgsz 1536 \
  --ir-weights runs/obb/.../IR_.../weights/best.pt --ir-images yolo_dataset_IR/images/val --ir-classifier clf_IR_v08.pt --ir-imgsz 640 \
  --gt-src ~/work/solar_2026/9_16_train_set/train --thresholds 0.5 0.6 0.7 0.8 0.9 0.95
# 4) audit + 離線生成各版本(見 v0.7.1 段)，--format leaderboard 直接產正式檔
```


首次提交分項 F1_TEXT=0、TIoU_crack/hotspot≈0.04。關鍵認知：**根因文字只對「已配對
的異常」計分，異常定位沒 match 則文字必為 0** → 先修異常定位，別碰 root_cause。
且 T1 驗證：parser 只接受舊類別名(solar_panel/crack/hotspot)、root_cause/reason 皆可，
大寫 Crack/Hot Spot 會被退件。故本版產出沿用「能過 parser 的舊格式」。

### 一次 inference 存 audit(含每框 classifier 機率)
```bash
python predict_submit.py \
  --eo-weights ... --eo-images .../test/EO/image --eo-classifier clf_EO.pt --eo-imgsz 1536 \
  --ir-weights ... --ir-images .../test/IR/image --ir-classifier clf_IR.pt --ir-imgsz 640 \
  --conf 0.55 --dump-audit audit.json
```
會存每框的 detector_conf / anomaly_prob / polygon(已 clip)，並印各門檻的框數速覽。
之後調任何門檻都離線生成，**不用重跑 YOLO**。

### 從 audit 離線生成各版本(audit_to_submission.py)
```bash
# all-normal 診斷版(所有框→solar_panel)：判斷異常目前是加分還扣分
python audit_to_submission.py --audit audit.json --all-normal --out sub_allnormal.json

# 指定門檻(EO=crack 門檻、IR=hotspot 門檻)
python audit_to_submission.py --audit audit.json --reason-bank reason_bank.json \
  --eo-threshold 0.5 --ir-threshold 0.9 --out sub_eo0.5_ir0.9.json

# 一次掃多個 IR 門檻(各出一檔)
python audit_to_submission.py --audit audit.json --reason-bank reason_bank.json \
  --eo-threshold 0.5 --sweep-ir 0.5 0.7 0.9 0.95 --out-prefix sub_ir
```
輸出為舊格式(路徑 key、solar_panel/crack/hotspot、points、root_cause)，即 T1 驗證可過 parser 的格式。

### 明天 3 次額度的診斷式 A/B
1. **all-normal** → 若分數≈現在(0.206)，代表異常目前就是 0 分(類別標籤對不上評分端)；
   若明顯更低，代表異常有貢獻、是 FP 問題。這一份決定病因。
2. 依結果：異常=0 分 → 逼問主辦異常 label 正確字串(改門檻無用)；
   異常有分 → 高 IR 門檻(只留前 ~300 hotspot) A/B。


reviewer 掃描發現首版 submission 有 7010 個負座標(4121 個 polygon、713 張影像)，
來源為 YOLO-OBB 旋轉框在板子貼邊時角點超出影像邊界。官方新說明寫「座標越界可判
submission failed」，且越界框與 GT 比對 IoU 會被拉低(可能也壓低 TIoU)。

v0.7 在 exporter 自動處理(預設開啟，deterministic、非手改 JSON)：
- 所有座標夾進 [0,W]×[0,H]，消除負值與超界。
- clip 後面積過小的退化框丟棄(`--min-area`，預設 4 像素²)。
- 推論時印 clip 統計；可用 `--no-clip` 關閉。對 old/new 格式皆生效。

## 🚨 v0.6：提交格式對齊(舊/新可切換 + 探針)
**背景**：第一次提交(舊格式 label/points/reason)Public 只有 0.2052，分項顯示
F1_TEXT=0、TIoU_crack/hotspot≈0.04、TIoU_solar_panel=0.836。證明**評測端用的是
「上傳格式說明」的新格式**(image_id/modality/predictions/polygon/root_cause/
Normal·Crack·Hot Spot)，舊格式的 reason 與異常類別名都對不上 → 那兩塊 0 分。
(solar_panel 0.836 證明座標與定位本身是對的，只是「信封」寫錯。)

`predict_submit.py` 新增 `--format new` 及各不確定點的可切換參數，方便一次對齊或探針：

```bash
# 新格式提交(先用最可能的預設：list / 不帶副檔名 / RGB / "Hot Spot")
python predict_submit.py \
  --eo-weights ... --eo-images .../test/EO/image --eo-classifier clf_EO.pt --eo-imgsz 1536 \
  --ir-weights ... --ir-images .../test/IR/image --ir-classifier clf_IR.pt --ir-imgsz 640 \
  --reason-bank reason_bank.json --reason-mode retrieval \
  --eo-anomaly-threshold 0.5 --ir-anomaly-threshold 0.9 --conf 0.55 \
  --format new \
  --out submission_new.json
```

新格式可切換參數(探針用，猜錯就改一個再送)：
- `--outer list|dict`：最外層記錄陣列 / 以 image_id__modality 為 key(預設 list)
- `--id-with-ext`：image_id 帶 `.jpg`(預設不帶，即 `test_001`)
- `--modality-style rgb|eo`：EO 的 modality 填 `RGB`(預設) 或 `EO`
- `--hotspot-nospace`：hotspot 類別名用 `Hotspot`(預設 `Hot Spot`)

輸出後會印第一筆記錄供肉眼核對。新格式**無法**用舊 `make_submission.py --check`(那是舊格式檢查器)，
直接送出用 Public 分數反推：F1_TEXT 與 crack/hotspot TIoU 從 0 跳起來 = 結構對了。

**探針順序建議**(省額度)：先送預設組合；若仍 0，依序試 `--id-with-ext`、
`--modality-style eo`、`--outer dict`。最好先在討論區問到官方確切格式再送。


### 根因文字三模式(predict_submit.py --reason-mode)
- `retrieval`(預設)：回傳該類別語意代表句。最穩最快，BERTScore 通常已高。
- `vlm`：本地 Qwen3-VL(llama-server)看裁切影像生成根因。
- `hybrid`：VLM + few-shot(prompt 放該類別參考句)，生成「在分佈內」的文字。★ 推薦先試。

啟動你的 llama-server 後(端點 http://127.0.0.1:8080)：
```bash
python predict_submit.py \
  --eo-weights runs/obb/.../EO_.../weights/best.pt --eo-images /path/test/EO/image --eo-classifier clf_EO.pt --eo-imgsz 1536 \
  --ir-weights runs/obb/.../IR_.../weights/best.pt --ir-images /path/test/IR/image --ir-classifier clf_IR.pt --ir-imgsz 640 \
  --reason-bank reason_bank.json --reason-mode hybrid \
  --vlm-url http://127.0.0.1:8080 --vlm-model Qwen3-VL-30B-A3B-Instruct \
  --test-csv /path/test_images.csv --out submission.json --conf 0.55
```
- 只對「異常裁切」呼叫 VLM(量不大)；任何 VLM 失敗自動退回 retrieval，不會留白。
- 純標準庫 urllib，不需 openai 套件。

⚠️ **VLM 不保證比 retrieval 高**：標準答案 reason 高度模板化，retrieval 代表句的
BERTScore 往往已很高；VLM 自由生成若偏離參考風格反而可能更低。**正解是等官方
evaluation kit(公布 BERTScore 模型與語言)後，用 retrieval / vlm / hybrid 各跑一版 A/B 比較**再決定。

### 定案設定(已寫成預設值)
- EO 推論 **imgsz 1536**(與訓練一致，predict_submit/evaluate_val 預設已改)、IR 640。
- **conf 0.55**(evaluate_val 掃描出的 macro-F1 最高點)。

### 評分辦法要點(來自官方頁面 review)
- `最終 = 0.7×F1_TIoU + 0.3×F1_TEXT`，Baseline 0.6523。
- **定位用 TIoU(不是普通 IoU)**：同時懲罰框太大/太小。因板子是透視四邊形，
  我們的 OBB 旋轉矩形會蓋到多餘區域 → TIoU 會扣分。**若 test set 出來後想再拉定位分，
  值得試把 Stage 1 換成實例分割(YOLO-seg)產生更貼合的多邊形。**(官方 TIoU 實作未公開，先量再換。)
- 定位逐類計分(很可能 macro 平均)→ crack/hotspot 權重與 normal 相同。
- F1_TEXT 只計「配對到的異常」、空白 reason 記 0。
- 規則明文允許外部預訓練模型/合成資料(需在報告說明)；但程式須能在主辦環境或
  Colab 重現 → 用 30B VLM 者要留意重現性，retrieval 後備正好保底。


val 分數(尤其 crack 的 1.000)偏樂觀，因為 train/val 是隨機切、可能有場景洩漏。
v0.4 的重點是「用資料選 conf、並提供穩健性旋鈕」，而不是盲目加東西。

### A) 用 val 估分並掃描最佳 conf(headline)
`evaluate_val.py` 跑完整兩階段 pipeline，用原始 Labelme GT 算逐類 P/R/F1，掃描多個 conf：
```bash
python evaluate_val.py \
  --eo-weights runs/obb/.../EO_.../weights/best.pt --eo-images yolo_dataset_EO/images/val --eo-classifier clf_EO.pt \
  --ir-weights runs/obb/.../IR_.../weights/best.pt --ir-images yolo_dataset_IR/images/val --ir-classifier clf_IR.pt \
  --gt-src ~/work/solar_2026/9_16_train_set/train \
  --conf-list 0.15 0.25 0.35 0.45 0.55 --iou-thr 0.5
```
會印出各 conf 的逐類 P/R/F1 與 macro-F1，並建議 macro-F1 最高的 conf。
把該 conf 用到 `predict_submit.py --conf`。
> 注意：這用「多邊形 IoU」近似官方「TIoU」，數值不等於官方分數，但用於**相對比較**
> 不同 conf/設定的排序與趨勢是可靠的。

### B) 裁切 padding(把模組周邊上下文納入)
細微裂痕可能受惠於一點周邊上下文。訓練與推論用相同 pad(自動經 meta.json→ckpt 傳遞)：
```bash
python build_crops.py --src ... --modality EO --out crops_EO_pad --normal-per-anomaly 20 --pad 0.1
python train_classifier.py --data crops_EO_pad --out clf_EO_pad.pt --epochs 30 --batch 64 --device cuda
# 推論自動用 ckpt 內記錄的 pad，不需另外指定
```
用 `evaluate_val.py` 比較 pad 0.0 vs 0.1 vs 0.15 哪個 macro-F1 高。

### C) 分類器 TTA(測試時翻轉平均，較穩健)
```bash
python predict_submit.py ... --tta
```
對每個裁切平均 [原圖/水平翻/垂直翻] 的機率，通常小幅提升穩健性，代價是稍慢。

### D) 關於「Copy-Paste 合成」的取捨
在本架構(class-agnostic 偵測 + tight-crop 分類)下，字面 copy-paste 效益有限：偵測器
不分類、裁切又移除了場景背景。**正確順序是先用 A 量出哪一類真的弱**(尤其若之後改成
「按場景切 val」後 crack recall 明顯下滑)，再針對該類做資料生成(合成裂痕紋理、
IR 亮斑合成等)。沒有量到弱點就先不做，避免增加噪音與複雜度。


把近乎完美的定位轉成實際異常分數。EO 分 {solar_panel, crack}、IR 分 {solar_panel, hotspot}
(官方確認只有這三類、無 string_offline)。完整 1046 組實測：crack 352、hotspot 444 個實例，
足以訓練;以類別平衡採樣處理 ~1.3% 的極端不平衡。

### A) 裁切模組建分類資料集(EO/IR 各一次)
```bash
python build_crops.py --src ~/work/solar_2026/9_16_train_set/train \
    --modality EO --out crops_EO --val-ratio 0.15 --normal-per-anomaly 20
python build_crops.py --src ~/work/solar_2026/9_16_train_set/train \
    --modality IR --out crops_IR --val-ratio 0.15 --normal-per-anomaly 20
```
`--normal-per-anomaly 20` 表示保留的正常板 = 異常數 × 20(下採樣正常板，異常全留)。

### B) 訓練分類器(timm，8GB 友善)
```bash
python train_classifier.py --data crops_EO --out clf_EO.pt \
    --model efficientnet_b0 --imgsz 224 --epochs 30 --batch 64 --device cuda
python train_classifier.py --data crops_IR --out clf_IR.pt \
    --model efficientnet_b0 --imgsz 224 --epochs 30 --batch 64 --device cuda
```
首次會從 HuggingFace 下載 efficientnet_b0 預訓練權重(需連網)。8GB 可跑 batch 64@224；
OOM 就降 batch 或 imgsz。想更強可換 `--model convnext_nano` 等。

### C) 建根因庫
```bash
python build_reason_bank.py --src ~/work/solar_2026/9_16_train_set/train --out reason_bank.json
```

### D) 推論(偵測 → 分類 → 回填根因 → 官方格式)
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python predict_submit.py \
  --eo-weights runs/obb/.../EO_.../weights/best.pt --eo-images /path/test/EO/image --eo-classifier clf_EO.pt \
  --ir-weights runs/obb/.../IR_.../weights/best.pt --ir-images /path/test/IR/image --ir-classifier clf_IR.pt \
  --reason-bank reason_bank.json --test-csv /path/test_images.csv \
  --out submission.json --conf 0.4
python /path/make_submission.py --check submission.json
```
不給 `--eo-classifier/--ir-classifier` 時，行為同 v0.2(全 solar_panel)。


- Stage 2 分類器：把每個框裁切出來分 normal/crack/hotspot/string_offline
- Copy-Paste 合成資料衝 rare class 召回
- 根因檢索：用 `build_reason_bank.py` 產生的庫，對異常框回填語意代表句
