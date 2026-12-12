# 專案收尾存檔（STATUS）— 2026-10-03

一頁掌握：目前最佳成績、能重現它的「黃金設定」、卡住的原因、以及 evaluation kit
出來後該立刻做什麼。細節見 CHANGELOG.md 與 DEVELOPMENT_LOG.md。

---

## 1. 目前最佳 Public 成績

| 項目 | 值 |
|---|---|
| **Public Score** | **0.295676** |
| 排名 | 約 24/34 |
| F1_TIoU | 0.42239 |
| TIoU_solar_panel | 0.89982 |
| TIoU_hotspot | 0.36735 |
| TIoU_crack | 0.00000 |
| F1_TEXT | 0.00000 |

分數軌跡（一天內兩次躍升，全靠診斷出 IR 色彩域問題）：
```
0.2098  彩色 IR（卡住）
  ↓ 發現：訓練 IR 灰階、test IR 彩色(inferno) → 色彩域不一致
0.2796  B 版：IR classifier 吃灰階          TIoU_hotspot 0.04→0.34
  ↓ 校準發現 hotspot Recall 僅 0.39 → 定位瓶頸在 detector
0.2957  D 版：IR detector + classifier 都灰階 + color→gray 域重訓分類器
        TIoU_hotspot 0.34→0.37、TIoU_solar_panel 0.85→0.90
```

---

## 2. ★黃金設定（能重現 0.2957 的指令）★

**權重 / 檔案：**
- EO 偵測器：`runs/obb/runs/obb/EO_yolo11s-obb-3/weights/best.pt`（OBB、imgsz 1536）
- IR 偵測器：`runs/obb/runs/obb/IR_yolo11s-obb/weights/best.pt`（OBB、imgsz 640）
- EO 分類器：`clf_EO_v08.pt`（crack/solar_panel）
- IR 分類器：`clf_IR_sim.pt`（hotspot/solar_panel，**在 color→gray 域重訓**）
- 根因庫：`reason_bank.json`

**產生 submission（D pipeline）：**
```bash
cd ~/work/aicup_solar_defect
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python predict_submit.py \
  --eo-weights "runs/obb/runs/obb/EO_yolo11s-obb-3/weights/best.pt" --eo-images <TEST>/EO/image --eo-classifier clf_EO_v08.pt --eo-imgsz 1536 \
  --ir-weights "runs/obb/runs/obb/IR_yolo11s-obb/weights/best.pt"   --ir-images <TEST>/IR/image --ir-classifier clf_IR_sim.pt --ir-imgsz 640 --ir-grayscale \
  --reason-bank reason_bank.json --reason-mode retrieval \
  --eo-anomaly-threshold 0.5 --ir-anomaly-threshold 0.5 --conf 0.55 \
  --format leaderboard --out submission.json
```
關鍵：**IR 用 `--ir-grayscale`（detector+classifier 都灰階）+ `clf_IR_sim.pt`**；EO 不灰階。

---

## 3. 為什麼卡在 0.2957：三個「0/低分」都指向評分端，不是模型

| 卡住項 | 佔比 | 自建 val 表現 | Public | 推定病因 | 能自己解？ |
|---|---|---|---|---|---|
| **TIoU_crack = 0** | 定位 1/3 | pipeline F1 **0.974** | **0.0** | 評分端 crack 類別字串與送出的小寫 `crack` 不一致(hotspot 小寫有分、crack 小寫無分) | ❌ 問主辦 |
| **F1_TEXT = 0** | 總分 **30%** | — | **0.0** | 已排除「欄位名(root_cause/reason 同分)」「句子品質(training medoid 仍 0)」→ 疑為 pairing/scoring 條件 | ❌ 等 eval kit |
| hotspot 殘差 | — | val F1 0.98(模擬域) | TIoU 0.37 | OBB geometry + 真實色盤與 cv2-inferno 微差 | ⚠️ 空間小 |

**最大的兩個加分空間（crack 的 ~+0.07、文字的 30%）都不在我們手上**，是官方 parser/scorer
不一致 + evaluation kit 未公布造成的天花板。

### 關鍵對照（crack 類別問題的鐵證）
同為小寫異常類別：`hotspot` → TIoU 0.367（有分）；`crack` → TIoU 0.0（無分），
而 crack 在 val pipeline F1 達 0.974。模型沒問題 → 指向評分端 crack 類別字串。

---

## 4. 已送主辦的問題（等回覆）

1. **crack 類別字串**：hotspot 小寫有分、crack 小寫無分且 crack val F1 0.97，請問評測端 crack 期待的 label？
2. **F1_TEXT 評分條件**：root_cause/reason 皆 0、training medoid 也 0，請問文字計分的 instance-pairing/BERTScore 條件？
3. **正式 submission 格式 / evaluation kit**：請提供與評測端一致的 sample 與 kit。

---

## 5. evaluation kit / 主辦回覆後，立刻做（已備好工具，不需重訓）

- **F1_TEXT（30%，最大礦）— 下一步先試 Probe A(schema 完整性，最低風險、官方規格有依據)**：
  官方要求 Normal 的 root_cause 為 null，但我們的 submission 從未給 normal 填此 key(已確認)。
  若 TEXT scorer 做 schema 驗證，normal 缺 key 可能讓文字整批視為無效(定位正常、文字歸零)，
  正好解釋「乾淨的 0」。工具：make_text_probe_null_normal.py(以已上榜 JSON 為基底，只給所有
  normal 補 root_cause:null，異常與 geometry 全不動，含 invariance 檢查)。
  Probe 順序：A(補 null) → 若仍 0 → C(text/dual-key)。B(root_cause→reason)已被單變因測過無效，略過。
  原本的 ：改用 per-instance retrieval（非固定一句）。
  工具：`build_reason_bank.py`、`reason_vlm.py`（retrieval/vlm/hybrid），或 reviewer 的
  reason_bank_v2 / router。先 retrieval 打底，再 A/B hybrid VLM（Qwen3-VL 已可用）。
  → kit 一旦說明文字 scoring 條件，立即套用。
- **crack**：若主辦給出正確類別字串 → 改 `predict_submit` 的類別對應即可（一行），crack
  從 0 直接帶起 ~+0.07。
- **hotspot 微調**：`calibrate_val.py --simulate-colormap INFERNO --ir-detector-grayscale
  --ir-classifier-grayscale` 做 prob×local_contrast 校準；或 soft fusion（prob + thermal
  feature 的 logistic），把 0.367 往 0.45 推。

---

## 6. 已驗證的核心事實（給未來的自己/隊友）

1. **定位是分數主體**（all-normal=0.199）；異常與文字是剩下的大空間。
2. **訓練 IR 灰階、test IR 彩色(inferno)** → IR 低分主因；D pipeline(都灰階 + color→gray
   域重訓)是正解，synthetic 驗證 A 高/B 崩/C 恢復(1.0)。
3. **OBB > seg**（此任務板子是規則四邊形，val IoU 0.957 vs 0.947）。
4. **分類器體質好**（P0 修正後，val 近乎滿分）；test 落差來自域差與評分端。
5. **提交格式**：leaderboard 格式(路徑 key、小寫類別、points、異常 root_cause)；評測端
   只收小寫（parser），但 crack 疑似 scorer 要別的字串。

---

## 7. 環境備忘

- 環境：conda `torch290`（torch cu128、timm、huggingface_hub<1.0）。
- GPU：RTX 5070 Laptop 8GB → EO imgsz 1536 batch 2–4、IR 640；推論逐張、`expandable_segments`。
- 常踩的坑：推論 imgsz 必須=訓練 imgsz；磁碟常滿(清 runs/舊備份)；跑前 `conda activate torch290`。
- regression tests：`python tests/test_core.py`（7/7 應全過）。
