# CHANGELOG

版本規則：主功能里程碑升次版號(v0.1 → v0.2)，小修正升第三碼(v0.1.1)。

---

## v0.10.4 — 2026-10-09
新增 BERTScore reason optimizer(衝 F1_TEXT，往 #17/#15)。

背景(Public 進展，外部 pipeline)：Submission 13 Golden = 0.7073943(Rank 18/63)。
F1_TEXT 0.81272、F1_TIoU 0.66225、TIoU_crack 0.71866、TIoU_hotspot 0.36735、TIoU_solar 0.90074。
三次突破:EO crack localization → reason schema(root_cause→reason) → hotspot class-medoid TEXT。
已知死路(勿再試):Probe A(normal:null)無效、crack medoid 負向、hotspot count/EO-crack routing 負向、
IR384/512 整批替換負向。
策略數學:#17 需 F1_TEXT≈0.839、#15 需≈0.858(靠 TEXT 可達);Top 10 即使 TEXT=1.0 也需
提升 localization(瓶頸 TIoU_hotspot 0.367)。

新增：
- optimize_reason_bertscore.py：從 training reason bank 用 BERTScore 找「真 medoid 句」
  (對所有 reference reasons 依頻率加權的期望 BERTScore 最高者 = 最大化期望 F1_TEXT 的單句)。
  後端 bert_score(lang=zh，近官方) 或 char-ngram TF-IDF(退回)。--current-hotspot 可評估目前
  Golden 句是否已是 medoid、該不該換;--topk 輸出候選供 Public 驗 Top-1;輸出 reason_bank_optimized.json。
- requirements 加 bert-score(選用)。

已驗證:medoid 期望相似度排序邏輯、--current 比較、tfidf 後端在 30-sample 上正確。

下一步(review 優先序)：P1 送 Submission 18(EO K5 swap);P2 用本工具(bert_score)找 hotspot
真 medoid、Public 驗 Top-1(TEXT 0.813→~0.85 → 近 #17);P3 IR hotspot OOF stacking + scorer-aware
threshold(攻 TIoU_hotspot 0.367，Top 10 唯一路);每日最後一筆鎖 Golden。

---

## v0.10.3 — 2026-10-04
新增 F1_TEXT Probe A 工具;記錄 crack 修復(0→0.69)帶來的 0.2957→0.4572 躍升。

外部進展(另一 pipeline 產生、已上榜)：
- SUBMISSION_03(TEXTV2_MEDOID)Public **0.4572**(rank 17/43)。分項:F1_TIoU 0.65319、
  TIoU_crack **0.69154**(原 0)、TIoU_hotspot 0.36735(與 D 版一字不差)、TIoU_solar 0.90068、F1_TEXT 0。
- 經拆解:躍升 100% 來自 crack 幾何變正確(hotspot/solar 未動、text 不影響 TIoU)。
  predict_submit 與本專案完全相同 → crack 修復來自「執行設定」(推定 EO imgsz/權重),非程式改動。
  ⚠️ 待釐清:需確認 SUBMISSION_03 的 crack(EO)實際產生設定,以確保可重現(規則要求)與 Private 穩健。
  「crack 類別名對不上」假設已被推翻(同送小寫 crack 可得 0.69)。

新增：
- make_text_probe_null_normal.py：F1_TEXT Probe A。以已上榜 JSON 為基底，只給所有 normal
  補 root_cause:null(官方規格要求)，異常文字與所有 geometry/label/順序完全不變，含 invariance 檢查。
  依據:若 TEXT scorer 做 schema 完整性驗證，normal 缺 root_cause key 可能使文字整批失效(F1_TEXT=0)。

F1_TEXT probe 順序(省額度)：A(補 null) → 若仍 0 → C(text/dual-key)。
B(root_cause→reason)已被單變因測過無效，略過。

---

## v0.10.2 — 2026-10-03 (收尾存檔點)
乾淨的里程碑存檔。無程式邏輯變更，整理狀態與交接文件。

目前最佳 Public：0.295676(D pipeline)。分項 F1_TIoU 0.42239 / TIoU_solar 0.89982 /
TIoU_hotspot 0.36735 / TIoU_crack 0 / F1_TEXT 0。

新增：
- STATUS.md：一頁收尾存檔(最佳成績、黃金設定重現指令、三個評分端疑點、kit 出來後的待辦、核心事實、環境備忘)。
- DEVELOPMENT_LOG header 標記為收尾存檔點。

結論(本階段):兩個最大加分空間(crack ~+0.07、F1_TEXT 30%)經多輪嚴格單變量實驗，
均指向官方 parser/scorer 不一致與 evaluation kit 未公布，非本專案模型問題。
在 kit/主辦回覆前，Public 盲送邊際效益低；工具(retrieval reason、crack 類別對應、
hotspot fusion)已備好，待 kit 一出即可接。

已驗證：7/7 regression tests 通過;全檔語法通過。

---

## v0.10.1 — 2026-10-03 (hotfix)
修 evaluate 缺 no_grad 的 OOM + calibrate_val 加 detector 灰階開關。

修正：
- train_classifier.evaluate 缺 @torch.no_grad()(v0.9.2.1 加 PR-AUC 時引入)→ eval 累積梯度 OOM。已補。
- calibrate_val 新增 --ir-detector-grayscale：可在 val 上比較「只 classifier 灰階(B)」vs
  「detector+classifier 都灰階(D)」的 hotspot Recall，定位漏檢瓶頸在 classifier 還是 detector。

診斷進展(v0.10 重訓 IR 於 color→gray 域)：
- 新 clf_IR_sim 在乾淨 GT 裁切上 hotspot R=1.0、PR-AUC 0.994。
- 但在模擬 test B pipeline(detector 彩色/classifier 灰階)上 Recall 僅 0.348→0.391(小升)。
- 推論:漏檢主因在 detector(IR detector 為灰階訓練，在 color→gray/彩色上漏 panel)，非 classifier。
  → 用 --ir-detector-grayscale(D pipeline) 驗證 detector 灰階能否拉起 Recall。

---

## v0.10 — 2026-10-03
IR hotspot 重訓於 color→gray 域，解「漏檢(Recall 0.35)」瓶頸。

Public 大躍升(v0.9.2.1 B 版)：0.2098 → **0.2796**(+33%)。分項：
- TIoU_hotspot 0.043 → **0.34466**(×8)；TIoU_solar_panel 0.836→0.854(detector 未動，驗證因果乾淨)；
  TIoU_crack≈0；F1_TEXT 0；F1_TIoU 0.293→0.399。證實「IR 色彩域不一致」是主因、灰階是正解。

同域校準發現(calibrate_val --simulate-colormap INFERNO --ir-classifier-grayscale)：
- hotspot 瓶頸是 **Recall=0.348(漏 65%)**，不是 FP(Precision 0.94~1.0)。
- 調門檻(prob/local_contrast)幾乎無效(F1 全 ~0.51)→ 需重訓，不是調參。
- 根因：clf_IR_v08 訓練於「原生灰階」，套到「color→gray」有殘差域差 → 漏檢。

變更：
- build_crops 新增 --sim-colormap：IR 裁切走「灰階→colormap→灰階」，與 test 的 color→gray 同域。
  用它重訓 IR 分類器，使訓練域=推論域(--ir-classifier-grayscale)，預期大幅提升 hotspot Recall。

crack 診斷：高信心 crack 裁切多像正常板、僅預測 59 個 → 同為 Recall 問題但數量少、優先度低。

v0.10 重訓流程(IR)：
  build_crops --modality IR --sim-colormap INFERNO --png --out crops_IR_sim
  train_classifier --data crops_IR_sim --out clf_IR_sim.pt --erasing 0 --select pr_auc
  predict_submit ... --ir-classifier clf_IR_sim.pt --ir-classifier-grayscale ...
  (EO 維持 clf_EO_v08 不變)

---

## v0.9.2.2 — 2026-10-02 (calibration hotfix)
採納 v0.9.2.1 reviewer 意見：修 local_contrast_norm 爆值 + deployment-matched 校準
+ calibration JSON 自動輸出/讀取(不動模型架構)。

修正：
- local_contrast_norm 在 IQR=0(均勻 panel + 小亮點)時會爆到 1.5 億 → 改用 MAD 下限(5.0)
  正規化並 clamp 在 0~20。(thermal_z 已於 v0.9.2.1 修;此為同類問題的第二處)
- 加 regression test 鎖住此爆值(現 7/7 tests)。

方法論改進(reviewer 核心):
- predict_submit.infer_audit 新增 sim_colormap：把 val 灰階套 colormap(INFERNO 等)再處理，
  模擬 test 的「彩色→BGR2GRAY」色彩域；det/clf 灰階以 _base_image+_apply_gray 乾淨分離。
  相對熱度特徵也改用 base(與 test 同域)計算。
- calibrate_val 新增 --simulate-colormap / --ir-classifier-grayscale：做 deployment-matched
  校準(val 走和 test B 相同的 pipeline 再掃 prob×local_contrast)，解決「原始 gray val 門檻
  不等於 color→gray 門檻」的 domain 不一致。sweep 改回傳 {prob_threshold,min_local_contrast,f1}。
- calibrate_val 新增 --out：輸出校準 JSON({"IR":{...},"EO":{...}})。
- audit_to_submission 新增 --calibration：直接讀校準 JSON 自動套門檻(免人工抄)。
- synthetic_colormap_val 另印各 variant 的 hotspot local_contrast 中位數(證明分類器可對齊、
  但 thermal 門檻需在 color→gray 域校準)。

已驗證：7/7 regression tests 通過;local_contrast_norm 爆值案例回傳 20.0(不再 1.5 億)。

Public 送件順序(reviewer，不變)：第1次純 B(--ir-classifier-grayscale、gate OFF)驗證因果;
第2次才用 synthetic-matched 校準的 prob×local_contrast;第3次再考慮 soft fusion(logistic)。

---

## v0.9.2.1 — 2026-10-02 (hotfix)
採納 v0.9.2 reviewer 的全部修正(修 bug + calibration hooks + tests，不動模型架構)。

P0 bug 修正：
- audit_to_submission：thermal gate 原本會對 crack 也生效 → 誤殺 EO crack。
  改為「只作用於 IR hotspot」。
- predict_submit.thermal_features：thermal_z 在 MAD=0 時會爆成百萬 → 改 MAD 下限夾 1.0、
  z 值 clamp 在 ±10；z-score 改用 P99(對小 hotspot 較敏感)。

強化：
- thermal_features 新增 panel_p99 / top1pct_mean / hot_pixel_frac / local_contrast_norm
  (小 hotspot 只佔 2% 時 P95 抓不到，用 P99/top-k/hot-fraction 補上；contrast 正規化跨場景)。
- calibrate_val：新增 --lc-list，對 IR 做 prob × local_contrast 的 2D 門檻掃描(用 val GT 選，不猜)。
- train_classifier：evaluate 另算 PR-AUC；新增 --select {anomaly_f1,pr_auc}(不平衡建議 pr_auc)。
- 新增 synthetic_colormap_val.py：在 val GT 上模擬 灰階→inferno→轉回灰階，比較 A/B/C/D 的
  hotspot F1，零額度驗證色彩域假設(預期 A 高、B 崩、C 恢復)。
- 新增 tests/test_core.py：6 個 regression tests(leaderboard 格式、thermal gate 只作 IR hotspot、
  thermal_z 不爆、clip、小 hotspot 可偵、all-normal)。全過。
- README 補 v0.9.2.1 建議流程;DEVELOPMENT_LOG header 同步。

方法論(reviewer)：第一個 Public 實驗應為 B(detector 彩色/classifier 灰階/gate OFF)，
單獨驗證 Stage-2 色彩域假設；thermal gate 用 soft fusion、別用 hard gate 砍 subtle hotspot。

---

## v0.9.2 — 2026-10-02
採納 reviewer 四項修正：相對熱度特徵 + 灰階兩開關 + RandomErasing 可關 + PNG + 文件同步。

reviewer 關鍵提醒(已採納)：
- BGR2GRAY 只在單調色盤(inferno/hot，corr~0.99)才保留熱度順序；JET/TURBO 會亂序。
  實測你的 test IR RGB 軌跡為 inferno 類(暗紫→紅→橙→黃、亮度單調)→ BGR2GRAY 順序安全。
- 不能以「hotspot 數量」當成功標準，要看 separability(false↓ 而 true 維持)。
- IR 灰階同時改了 detector 與 classifier，實驗不乾淨 → 應拆開。

變更：
- predict_submit：
  * thermal_features()：每片 panel 算 local_contrast(P99-median) / panel_p95 / thermal_z(同場)。
    真 hotspot=局部亮點(contrast 大)；整片暖 FP=contrast≈0。audit 每框附這些特徵。
  * 灰階拆成 --ir-detector-grayscale / --ir-classifier-grayscale(--ir-grayscale 為兩者捷徑)。
    支援 reviewer 最想試的 B：detector 彩色、classifier 灰階。
- audit_to_submission：新增 --min-local-contrast，把 local_contrast 過低(整片暖)的異常判回正常。
- train_classifier：新增 --erasing(可設 0 關 RandomErasing，避免擦掉局部異常；IR 建議 0)。
- build_crops：新增 --png(無損存檔，保留細裂紋/小亮點)。
- DEVELOPMENT_LOG header 由 v0.5 同步到 v0.9.2，補 v0.6~v0.9.2 摘要與核心事實。

已驗證：thermal_features 正確區分「整片暖(contrast=0)」vs「局部亮點(contrast=150)」；全語法通過。

用法重點(2×2 實驗)：
- B(detector 彩色 / classifier 灰階)：--ir-classifier-grayscale
- D(都灰階)：--ir-grayscale
- 相對熱度壓 FP：audit_to_submission --min-local-contrast 30(示例，依分佈調)
- IR 重訓(若要)：train_classifier --erasing 0；裁切 build_crops --png

---

## v0.9.1 — 2026-10-02
★重大發現：訓練 IR 為灰階、test IR 為彩色 colormap → 這是 IR 低分的根本 domain shift。

診斷(離線，不花額度)：
- seg vs OBB 同批 val 比對：OBB solar_panel IoU 0.9569 > seg 0.9447 → seg 否決，OBB 仍最佳。
- 異常框 val IoU：crack 0.92(94.9% 達 IoU≥0.5)、hotspot 0.94(100%)→ 模型定位近乎完美。
- 但競賽端 TIoU_crack/hotspot≈0.04 → 巨大落差。
- peek test hotspot 裁切 + 通道分析：**訓練 IR 三通道差異=0.0(灰階)，test IR=104~133(彩色 colormap)**。
  高信心 hotspot 裁切多為「整片偏暖的彩色板」，正是灰階分類器在彩色域誤判的特徵。
  → IR 低分根因是「灰階訓練 vs 彩色測試」的色彩域不一致。

變更：
- predict_submit 新增 load_image_bgr(grayscale) 與 --ir-grayscale / --eo-grayscale：
  推論時把影像轉灰階(3 通道)對齊訓練域；infer_dir / infer_audit 皆支援。
- IR 推論改以影像陣列(非路徑)餵入 YOLO，以套用灰階轉換。

用法：IR 推論/audit 加 --ir-grayscale。預期：彩色誤判(整片暖panel)在灰階下不再「亮」，
hotspot FP 大幅下降、真 hotspot(局部亮點)仍突出。EO 通常不需(RGB 對 RGB)。

驗證(offline)：重跑 test audit 加 --ir-grayscale，比較 IR hotspot 框數與 peek 裁切樣貌。

---

## v0.9 — 2026-10-02
YOLO11-seg：Stage 1 改實例分割，攻定位 TIoU geometry 天花板。

背景(v0.8 送分結果)：all-normal=0.1992、th05(354異常)=0.2098、th09(218)=0.2059。
- v0.8 FP 修正有效(0.2059→0.2098，第一次靠改模型推高)；門檻最佳在 0.5(寬鬆端)。
- 但 all-normal=0.199 揭露：定位佔分數主體，異常目前僅貢獻約 0.01。
- 天花板根源：OBB 旋轉矩形不貼合 GT 透視四邊形、TIoU 嚴懲過覆蓋
  (TIoU_solar_panel 僅 0.836、異常≈0.04)。leaderboard 前段班 0.80 不可能用 OBB 達成 → seg。

變更：
- 新增 convert_labelme_to_yolo_seg.py：保留完整多邊形(非壓矩形)轉 YOLO-seg 格式。
- predict_submit.obb_result_to_polygons 自動辨識 OBB / seg(seg 用 mask 輪廓多邊形，
  approxPolyDP 簡化至 ≤80 點符合官方 2~100 限制)；下游 clip/warp/格式全沿用。
- train.py VAL metrics 加印 mAP50-95(mask)；度量標籤改通用。
- 分類器沿用 v0.8(clf_*_v08)，只重訓 Stage 1 偵測器。

已驗證：seg 轉檔保留完整多邊形；seg result 解析→clip→組物件貫通(50點簡化為14點)；
全語法通過。

預期：solar_panel TIoU 0.836→0.9+(定位佔 70%，影響最大)；異常配對率上升。

後續(P1)：IR 相對熱度分支解 domain shift；異常合成資料(data generation)；VLM 根因(待異常配對上來)。

---

## v0.8 — 2026-10-01
Anomaly Calibration Release：修正 reviewer 指出的數個 P0 真 bug(需重訓分類器)。

背景：reviewer 審 v0.7 指出 classifier 機率校準有系統性問題，正是 test 大量 FP、
val 樂觀但 test 崩的根源。這些與 submission 格式無關，是獨立的訓練/評估 bug。

P0 修正：
1. 解雙重平衡：train_classifier 原同時用 WeightedRandomSampler + 異常 loss×2(把稀有類
   放大兩次、機率失真)→ 改普通 shuffle + 普通 CrossEntropyLoss。
2. 以異常 F1 選 best(原用 val accuracy，不平衡任務選錯)。evaluate 回傳 anomaly_f1。
3. build_crops：只下採樣 train 正常板，val 保留全部(自然分佈)→ 選門檻/評估才可信。
4. audit 補 p_normal(每框 detector_conf/anomaly_prob/p_normal/polygon)。
5. 新增 calibrate_val.py：一次 audit、離線掃異常門檻、用自然分佈 val GT 算逐類 F1、選最佳。
6. predict_submit 新增 --format leaderboard(預設)＝ T1/T2 驗證可過 parser 的正式格式
   (路徑 key、solar_panel/crack/hotspot、points、異常用 root_cause)；old/new 降為 debug。

已驗證：語法全通過；雙重平衡移除(無 active sampler/loss weight)；leaderboard 格式用
root_cause 且 key 為路徑；calibrate 門檻轉換邏輯正確(th 越高異常越少)。

使用：需以修正後 build_crops + train_classifier 重訓 clf_EO/clf_IR，再用 calibrate_val
在自然分佈 val 選門檻，最後 --format leaderboard 產正式提交。

未納入(留待 v0.9+，P1)：IR 相對熱度分支、detector-crop 重訓、EO crack 高解析/PNG/關 RandomErasing、
Stage-1 改 YOLO11-seg。

---

## v0.7.1 — 2026-10-01
audit 模式 + 離線門檻/診斷工具，為明天 3 次額度做精準 A/B(省額度、不重跑 YOLO)。

提交探針結論(今日，失敗不扣額度、僅成功評分扣額度)：
- 舊格式(solar_panel/crack/hotspot + points + reason/root_cause，路徑 key 裸陣列)→ 可評分 0.2052。
- 新類別名(Crack/Hot Spot)或新結構(image_id/modality/predictions、list、dict)→ 全部「不合規則」。
- T1(solar_panel + root_cause)→ 可評分 0.2052，證明 parser 接受 root_cause 欄位，
  但 F1_TEXT 仍 0 → 文字未進評分(因異常未 match)。
- T2(+clipping)→ 0.2059(+0.0007)，clip 僅次要。
- 分項：F1_TIoU=0.293、TIoU_solar_panel=0.836、TIoU_crack=TIoU_hotspot=0.043、F1_TEXT=0。
- 強烈跡象：異常 TIoU≈0.04 而正常 0.836，疑似「評分端異常類別標籤與 parser 不一致」，
  或 IR hotspot 大量 FP(1511 個，佔 IR panel 5.82%，train 僅約 1.3%)。

新增：
- predict_submit.py：Classifier.predict_batch_audit(回傳異常機率)；infer_audit；
  --dump-audit(存每框 detector_conf/anomaly_prob/clip後polygon，並印門檻框數速覽，只產 audit)。
- audit_to_submission.py：從 audit 離線生成 submission(舊格式/可過 parser)：
  --all-normal 診斷版、--eo-threshold/--ir-threshold、--sweep-ir 多門檻、--reason-field。

已驗證：all-normal 全 solar_panel(異常 0)；門檻邏輯精準；異常帶 root_cause；key 為路徑格式。

明日計畫：先送 all-normal 判定異常是否在計分(分水嶺)，再據此決定逼問主辦(類別名)或調門檻。

---

## v0.7 — 2026-10-01
polygon clipping：修正負座標/超界(另一 reviewer 掃描發現)。

背景：reviewer 掃描首版 submission 全部 63005 個 polygon，發現 7010 個負座標
(4121 個 polygon、713 張影像)。來源為 YOLO-OBB 旋轉框在板子貼邊時角點超界。
官方新說明明訂「座標越界可判 submission failed」，越界框亦可能壓低 TIoU。

變更：
- predict_submit.py 新增 clip_filter_polygon；image_predictions/infer_dir 支援
  clip(預設開)、min_area、統計。座標夾進 [0,W]×[0,H]、丟棄退化框。
- CLI 新增 --no-clip、--min-area；推論印 clip 統計。對 old/new 格式皆生效。

已驗證：合成案例負座標夾到 0、超界夾到邊界、退化框丟棄、統計正確，保留框全在範圍內。

採納自 reviewer：新格式判斷與 v0.6 一致(互相驗證)；負座標為 reviewer 獨立發現並修正。

---

## v0.6 — 2026-10-01
提交格式對齊：第一次提交(舊格式)Public 僅 0.2052，分項確認評測端用「新格式」。

背景(首次提交診斷)：
- 總分 0.2052(18/27)。F1_TEXT=0、TIoU_crack=0.043、TIoU_hotspot=0.043、TIoU_solar_panel=0.836。
- 研判：評測端採「上傳格式說明」新格式(image_id/modality/predictions/polygon/
  root_cause/Normal·Crack·Hot Spot)，舊格式(label/points/reason/solar_panel…)的
  根因欄位與異常類別名對不上 → F1_TEXT 與異常 TIoU 歸零。
- solar_panel TIoU 0.836 證明座標/定位本身正確(且反映 TIoU 對 OBB 矩形的扣分)。
- 官方下載區只有 9/4 舊 sample/kit，test zip 無新 sample，討論區空 → 新格式只能推斷+探針。

變更：
- `predict_submit.py` image_predictions 改回傳中立物件(label/points/reason 全保留)；
  新增 build_old / build_new 兩套輸出層與參數：
  --format old|new、--outer list|dict、--id-with-ext、--modality-style rgb|eo、--hotspot-nospace。
  new 格式：每筆 {image_id, modality(RGB/IR), predictions:[{label(Normal/Crack/Hot Spot),
  polygon, root_cause(Normal=null)}]}，未偵測影像 predictions:[]。
- 輸出新格式時印第一筆記錄供肉眼核對。

已驗證：舊/新格式輸出正確；四個切換參數(id-with-ext/modality-style/hotspot-nospace/outer)
皆正確改變輸出；evaluate_val 相容中立物件。

待辦：以討論區官方回覆或 Public 探針鎖定新格式的確切細節(最外層、image_id 副檔名、
modality 字樣、類別空格)，確定後移除不需要的參數。

---

## v0.5.1 — 2026-09-30
test set(9/30 開放)實測發現 IR domain shift 誤報，新增異常機率門檻壓誤報。

背景(test set 前 30 張實測，conf 0.55、retrieval)：
- EO crack 5 個/30 張(密度正常，與 val 一致)。
- IR hotspot 84 個/30 張(每張 ~2.8，遠高於 val ~0.67)→ IR 分類器在全新場域大量誤報。
- 研判為熱影像整體亮度/對比 domain shift，正常板被誤判 hotspot；EO(結構特徵)不受影響。

變更：
- `predict_submit.py` 的 Classifier 新增 anomaly_threshold：異常類機率需 ≥ 門檻才判異常，
  否則回退 solar_panel(argmax 等同 threshold=0.5)。新增 CLI --eo-anomaly-threshold /
  --ir-anomaly-threshold(EO/IR 分開設)。
- `evaluate_val.py` 同步支援兩門檻，可在 val 量測「提高門檻犧牲多少 in-distribution recall」。

已驗證：門檻邏輯正確(門檻越高判為異常越少)。

用法建議：先在 val 掃 IR 門檻看 recall 代價(如 0.5/0.7/0.9)，再在 test 上看異常密度
是否回落到合理範圍(IR 目標約每張 0.6~0.7)，取兩者平衡；EO 門檻先維持 0.5。

備註：test 無標註，門檻無法在 test 上直接驗 precision；策略是「val 確認 recall 不掉太多
+ test 密度回到合理」雙重把關。

---

## v0.5 — 2026-09-22
接上本地 Qwen3-VL(llama-server)做根因生成；評分辦法 review;定案 EO 1536 / conf 0.55。

新增：
- `reason_vlm.py`：連接本地 llama-server(OpenAI 相容 /v1/chat/completions)為異常裁切
  生成根因。三模式 retrieval/vlm/hybrid;hybrid 以 few-shot 引導生成在分佈內文字;
  任何 VLM 失敗自動退回 retrieval(不留白)。純 urllib，無需 openai 套件。

變更：
- `predict_submit.py`：新增 --reason-mode / --vlm-url / --vlm-model / --vlm-timeout;
  image_predictions 改用統一 reason 引擎(ReasonBank 亦具 .reason 介面);
  **EO 預設 imgsz 改 1536、conf 預設改 0.55**(定案值)。
- `evaluate_val.py`：EO 預設 imgsz 改 1536(修正先前 1280/1536 不一致踩坑)。

已驗證(mock llama-server + 30-sample)：
- OpenAI 相容請求組裝(base64 圖片 data URI)、few-shot 注入、回應解析皆正確。
- VLM 連不上/逾時自動退回 retrieval。
- 完整鏈「偵測→分類→VLM(hybrid)根因→官方格式」通過官方 make_submission.py check()。

評分辦法 review 重點(官方頁面):
- 最終 = 0.7×F1_TIoU + 0.3×F1_TEXT;Baseline 0.6523。
- 定位用 TIoU(懲罰框過大/過小)→ OBB 旋轉矩形對透視四邊形會過覆蓋;
  未來可評估改 YOLO-seg 產生更貼合多邊形(官方 TIoU 實作未公開，先量再換)。
- 規則允許外部預訓練/合成資料(需說明);程式須可在主辦環境/Colab 重現 → VLM 留 retrieval 後備。

重要 val 基準(imgsz 對齊 1536、conf 0.55):
- EO solar_panel F1 0.995 / crack F1 0.929(P0.867 R1.000)
- IR solar_panel F1 0.999 / hotspot F1 0.948(P0.902 R1.000)
- macro-F1 ≈ 0.968(多邊形 IoU 近似，非官方 TIoU)。

備註：VLM 不保證優於 retrieval(參考答案模板化)。待官方 eval kit 公布 BERTScore 設定後，
retrieval/vlm/hybrid A/B 再定案。

---

## v0.4 — 2026-09-22
穩健性強化：以資料驅動選 conf，並提供 padding / TTA 旋鈕。

新增：
- `evaluate_val.py`：在 val 跑完整兩階段 pipeline，用原始 Labelme GT 算逐類
  P/R/F1(多邊形 IoU 貪婪比對)，掃描多個 conf 並建議 macro-F1 最高者。
  這是第一個接近官方指標的離線估分工具(相對比較用)。

變更：
- 裁切 padding 端到端：`build_crops.py` 新增 --pad 並寫 meta.json；
  `train_classifier.py` 讀 meta.json 的 pad 存入 checkpoint；
  `predict_submit.py` 的 Classifier 讀 ckpt 的 pad、推論自動對齊(無需再指定)。
- `predict_submit.py` 新增 --tta(分類器測試時翻轉平均)。

已驗證：
- poly_iou 與 match_and_score 逐類計分經合成案例單元測試(TP/FP/FN、macro-F1 皆正確)。
- pad 端到端(build_crops 寫 meta → ckpt 帶 pad → 推論讀 pad)與 TTA 推論路徑跑通。

設計說明(Copy-Paste 取捨)：
- 本架構(class-agnostic 偵測 + tight-crop 分類)下字面 copy-paste 效益有限，
  故不預先實作；改採「先用 evaluate_val 量測，發現某類真的弱再做針對性資料生成」的順序。

建議工作流：
- 先跑 evaluate_val 選 conf → 比較 pad 0/0.1/0.15 → 決定是否開 --tta。
- 若能取得場景/批次標識，改「按場景切 val」重估，得到最接近 test set 的分數。

下一版(v0.5)候選：按場景切 val 的估分、根因 medoid 選句(待官方 BERTScore 模型)、
若某類確有弱點再做針對性合成(裂痕紋理 / IR 亮斑)。

---

## v0.3 — 2026-09-22
兩階段的 Stage 2：timm 模組分類器 + 檢索式根因。把近乎完美的定位轉成實際異常分數。

新增：
- `crop_utils.py`：透視校正裁切(4 點四邊形 warp 成正立矩形)，訓練與推論共用同一裁法。
- `build_crops.py`：從 1046 組標註裁模組建 ImageFolder 分類資料集；正常板依
  --normal-per-anomaly 下採樣、異常全留；依來源影像切 train/val。
- `train_classifier.py`：timm 分類器(預設 efficientnet_b0)，WeightedRandomSampler
  類別平衡採樣 + 強增強 + 少數類加權損失 + AMP；checkpoint 內含 classes/imgsz/model_name。

變更：
- `predict_submit.py` 升級為兩階段：偵測框 → 透視裁切 → 分類器判類 →
  異常(crack/hotspot)回填 reason bank 代表句 → 官方格式。新增 --eo-classifier/
  --ir-classifier/--reason-bank；未提供分類器時行為同 v0.2(全 solar_panel)。
  核心 image_predictions() 可獨立單元測試。
- `requirements.txt`：加 timm、torchvision。

實測數據(完整 1046 組)：EO crack 352 / IR hotspot 444 個實例(全部有 reason)；
無 string_offline。異常佔比約 1.3%(極端不平衡 → 平衡採樣必須)。

已驗證(30-sample + CPU)：
- 裁切透視校正正確(crack 模組裁成正立)。
- 分類器訓練迴圈(平衡採樣抓到兩類、forward/backward/eval/存檔)可跑通。
- 整合鏈「裁切→分類→回填根因→官方格式」通過官方 make_submission.py check()。

設計備註：
- EO/IR 各一個二元分類器(crack 只在 EO、hotspot 只在 IR)，比三類更好練。
- Copy-Paste 偵測級合成資料留待 v0.4(若異常 recall 不足再上)。
- 根因庫代表句目前用眾數(most frequent)；官方 BERTScore 模型公布後可改 medoid 選句。

下一版(v0.4)候選：conf 閾值在 val 上依 F1 掃描、偵測級 Copy-Paste 合成、
分類器換更強 backbone、根因 medoid/生成式 A/B。

---

## v0.2 — 2026-09-22
對齊官方提交格式(依主辦方 make_submission.py / sample_submission.json)。

變更：
- `predict_submit.py` 重寫：輸出「官方格式」單一 JSON(EO+IR 合併)。
  * key = 影像路徑字串，可用 --test-csv 對齊官方 test_images.csv、或 --eo-prefix/--ir-prefix 指定前綴。
  * 物件僅含 label/points，異常(crack/hotspot)才加 reason；無 confidence 欄位。
  * 未偵測到的影像自動補空陣列，涵蓋全部測試影像。
  * 保留逐張推論(8GB VRAM 不 OOM)。
  * label_for()/reason_for() 兩個函式預留給 v0.3 分類器與檢索式根因。
  * --conf 預設由 0.25 提高為 0.4(官方無 confidence，濫送框扣 Precision)。
- 新增 `make_test_csv.py`：9/30 前用 val 影像生成假 test_images.csv，供本地驗格式。
- README：更新為官方格式流程(正式提交 + 9/30 前本地驗證兩種)。

已驗證：
- 用官方 make_submission.py 的 check() 實測，normal-only 與帶 reason 的異常物件
  兩種輸出皆回傳「格式正確 ✓」。

重要提醒(來自官方文件)：
- 類別只有 solar_panel / hotspot / crack，**沒有 string_offline**。
- 沒有 confidence 欄位 → 推論 conf 要保守(建議 0.4~0.5)。
- reason 只有異常類別要填、上限 500 字。

下一版(v0.3)：Stage 2 裁切分類器(solar_panel/crack/hotspot)+ Copy-Paste 合成資料
+ 檢索式根因(接上 build_reason_bank.py)，改 label_for()/reason_for() 即可產生異常預測。

---

## v0.1.2 — 2026-09-22
本機實戰(RTX 5070 Laptop 8GB + 64GB RAM)驗證與修正固化；端到端管線確認打通。

變更：
- `predict_submit.py`：推論改為「逐張 + 每張 torch.cuda.empty_cache()」，
  解決 EO(imgsz 1280)整資料夾丟入時 Ultralytics 自動組批造成的 CUDA OOM。
- `requirements.txt`：釘 `numpy<2`(避免與 matplotlib 的 NumPy ABI 衝突)、
  補 matplotlib、加註 RTX 50 系列需用 cu128 index 安裝 torch。
- `README.md`：新增「疑難排解」章節(cu130→cu128、aria2c 續傳下載、
  numpy<2、推論 OOM、runs/obb 疊層路徑)。

實測結果(1046 筆、val 104 張)：
- EO 定位 mAP50=0.995、mAP50-95=0.991、P≈1.000、R=0.995。
- IR 定位 mAP50=0.995、mAP50-95=0.983、P≈1.000、R≈1.000。
- 提交檔格式驗證通過：EO 104 檔 1920x1080、IR 104 檔 640x512，
  皆 polygon、label=solar_panel、reason=''。

備註：此為單一 class panel 定位版，異常類別與根因文字分數仍為 0，
上榜分數預期尚在 baseline 0.6523 附近；衝分留待 v0.2。

---

## v0.1.1 — 2026-09-21
針對本機訓練環境(RTX 5070 Laptop 8GB VRAM + 64GB RAM)調校。

新增 / 變更：
- `train.py` 新增 `--cache`(預設 ram)、`--nbs`(預設 64，梯度累積等效 batch)、
  `--workers` 參數；預設 `--batch` 由 8 下修為 4；明確開啟 `amp=True`。
- README 新增「RTX 50 系列(Blackwell)PyTorch cu128 安裝說明」與
  「8GB VRAM 專屬設定範例」(EO imgsz 1280 batch 4、IR imgsz 640 batch 16、cache=ram)。
- 加入 OOM 退場順序與 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 提示。

無演算法/格式變更，與 v0.1 完全相容。

---

## v0.1 — 2026-09-21
第一個可跑通的 baseline：**YOLO11-OBB 單一 class(panel) 偵測 + 全 normal + 空 reason**。

新增：
- `convert_labelme_to_yolo_obb.py`：Labelme polygon → YOLO-OBB 格式 + train/val 切分(單一 class)。
- `train.py`：YOLO11-OBB 訓練(EO/IR 各一模型，含旋轉/mosaic 增強、max_det=300)。
- `predict_submit.py`：推論 → 每張圖一個 Labelme schema JSON，全部標 `solar_panel`、`reason` 空。
- `build_reason_bank.py`：從訓練標註建各類別根因參考庫(供下一版檢索式根因)。
- `README.md`、`requirements.txt`。

已驗證(在 30 張 sample 上)：
- 轉檔物件數與原始標註一致(EO 1051、IR 994)。
- YOLO-OBB 標籤反投影回影像幾何完全對齊。
- 提交 JSON 格式組裝、寫檔、讀回皆通過。

已知限制 / 待辦：
- [ ] 尚未區分 crack / hotspot / string_offline(定位與文字分數為 0，Public 分數預期未過 baseline 0.6523)。
- [ ] 提交格式為暫定 Labelme schema，**待官方 evaluation kit 確認後對齊 `to_submission()`**。
- [ ] 尚未產生異常根因文字。

下一版(v0.2)規劃：
- Stage 2 裁切分類器(normal/crack/hotspot/string_offline)。
- Copy-Paste 合成資料衝 rare class 召回。
- 檢索式根因回填(用 reason_bank.json)。
