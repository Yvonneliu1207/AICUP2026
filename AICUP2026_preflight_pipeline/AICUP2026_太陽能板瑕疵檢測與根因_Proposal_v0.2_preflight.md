# 結合少樣本學習、資料生成與多模態視覺語言模型之
# 太陽能板瑕疵檢測與根因競賽 — 技術方案 Proposal

**競賽：** AI CUP 2026 秋季賽 — 太陽能板瑕疵檢測與根因競賽
**核心資產：** 地端已部署 Qwen3-VL-30B-A3B-Instruct（稀疏 MoE，約 30B 總參數 / 3B 活躍參數；原生 256K context、可延伸至約 1M；原生 2D/3D grounding、強 OCR 與空間推理）
**版本：** Draft v0.2-preflight（加入可執行 Pipeline、Multi-Agent Orchestration 與資料生成引擎）

> **重要前提說明**
> 截至撰寫時，官方僅公布競賽主題預告，**尚未釋出**正式規則、資料集、影像模態、任務輸出格式、評分指標與時程。本方案以「主題敘述 + 產業常識 + 手上模型能力」為基礎設計，凡涉及官方待定項目，均以〔TBD〕標記並在第 11 節列出，待正式簡章公布後 24 小時內完成對應調校。

---

## 1. 競賽理解與定位

主題三大關鍵字直接對應三項評分支柱，缺一不可：

1. **Few-shot Learning（少樣本）** — 每類瑕疵標註樣本極少，須在低資料量下維持準確率。
2. **生成式 AI 資料生成** — 以合成資料補足稀有類別與資料失衡。
3. **Vision-Language Model（VLM）** — 不只做「檢測」，更要做**根因分析（root cause）**與**可解釋性（explainability）**。

主題敘述特別點名「兼具**準確性**與**可解釋性**」。這代表評分不會只看 detection mAP／分類 F1，**根因與解釋品質**極可能是決勝點，也是多數純 CV 隊伍的弱項。本方案的策略核心即：**用專用偵測器保證定位準度，用 VLM + 知識檢索保證根因與解釋的可信度**，兩者互補。

---

## 2. 問題定義與技術挑戰

### 2.1 任務拆解（推定）
- **T1 瑕疵偵測／定位：** 影像中找出瑕疵位置（bbox 或區域）。
- **T2 瑕疵分類：** 判定瑕疵類型。
- **T3 根因分析：** 由視覺徵象推論最可能成因（本題差異化重點）。
- **T4 可解釋輸出：** 產生「證據 → 結論」可追溯的自然語言說明。

### 2.2 影像模態假設
太陽能板瑕疵檢測最常見且瑕疵資訊最豐富者為 **EL（電致發光）影像**，其次為 **IR/熱影像** 與 **RGB 可見光**。因根因分析需要細緻的瑕疵分類法（taxonomy），本方案**主推 EL 為主模態**，並設計為模態可插拔（modality-agnostic），待官方確認後切換。〔TBD：影像模態〕

常見瑕疵類型與其典型根因對照（作為知識庫種子）：

| 瑕疵類型 | 主要成因（root cause 候選） |
|---|---|
| 微裂紋 / 隱裂 | 製程、運輸、安裝之機械應力；熱循環；冰雹撞擊 |
| 裂片 / 破碎 | 嚴重機械外力；框架應力集中 |
| 斷柵 / 指狀失效 (finger failure) | 網印/焊接製程缺陷；電極老化 |
| 黑片 / 失效區 (dead cell) | 內部短路；嚴重裂紋導致電流路徑中斷 |
| PID（電位誘發衰減） | 高系統電壓 + 高溫高濕 + 接地/封裝不良 |
| 焊接不良 / 虛焊 | 串焊製程參數異常 |
| 蝸牛紋 (snail trail) | 微裂 + 濕氣入侵 + 銀漿反應（RGB 較明顯） |
| 分層 / 脫層 | EVA 老化；濕氣入侵；熱應力 |
| 變色 / 黃化 | EVA/背板 UV 老化 |
| 熱斑 (hotspot) | 遮蔽；電池不匹配；旁路二極體失效；髒污（IR） |

### 2.3 核心挑戰
- **極低資料量：** few-shot 場景下易過擬合、罕見類別幾乎無樣本。
- **合成資料的 domain gap：** 生成影像若不真實，反而傷害模型。
- **VLM 幻覺：** 根因推論可能「看圖說故事」，缺乏依據。
- **定位精度：** 純 VLM 的 bbox 精度通常不如專用偵測器。
- **評分未知：** 根因/解釋的評分方式未定，須設計成可適應多種指標。

---

## 3. 整體策略、架構與 Pipeline Orchestration

**設計原則：混合式（hybrid）架構 — 專用偵測器負責「準」，VLM + RAG 負責「解釋得對」；所有步驟以 artifact contract 串接，由 DAG orchestrator 管理快取、重試、版本與失敗門檻。**

### 3.1 可先行驗證的架構流程圖

![AI CUP 2026 Preflight Pipeline + Multi-Agent Orchestration](docs/architecture_pipeline.svg)

> PNG 備援：`docs/architecture_pipeline.png`；Graphviz 原始檔：`docs/architecture_pipeline.dot`。

整體拆成三層：

1. **Control Plane：** Pipeline Orchestrator、Run Context、Observability 與 Policy/Gate。它不直接做模型推論，而是決定 Agent 的執行順序、依賴、重試、快取、artifact lineage 與 pass/fail。
2. **離線資料與訓練鏈：** 少量真實資料／Mock EL → EDA → 合成資料 → 品質閘門 → Accepted Dataset，之後平行產生偵測器模型、VLM instruction data 與 RAG index。
3. **逐圖推論與根因鏈：** Detection proposals → Retrieval → Qwen3-VL 根因分析 → 信心校準／abstain → 結構化輸出 → 評估與提交格式轉換。

VLM 仍可利用 Qwen3-VL 原生 grounding 輸出 bbox，作為專用偵測器的互補信號；正式版由 Calibration Agent 做雙路投票、IoU 合併與信心校準。

### 3.2 Agent 分工與穩定輸入／輸出契約

| Stage | AI Agent / Worker | 輸入 | 核心動作 | 輸出 artifact |
|---|---|---|---|---|
| `00_bootstrap_data` | Bootstrap/Data Agent | 官方或自有 clean images；若無則為空 | 引用外部資料，或建立可重現 Mock EL 面板 | `clean_manifest.jsonl` |
| `01_data_profile` | **A1 Data Steward Agent** | clean manifest | schema、解析度、亮度、清晰度與資料量檢查 | `profile.json` |
| `02_generate_synthetic` | **A2 Generator Agent** | clean images、taxonomy、seed | 區域級瑕疵生成；同步建立 mask、bbox、severity、RCA target | image / mask / COCO / raw VLM JSONL |
| `03_quality_gate` | **A3 Quality Agent** | 合成樣本與預期類別 | 幾何、面積、對比、重複檢查；Qwen3-VL 獨立反向判讀 | accepted / rejected manifest |
| `04_vlm_instruction_data` | Annotation Agent / **A5 VLM Tuning Agent 前處理** | accepted manifest | 轉成 ICL／QLoRA 所需 image-instruction-response contract | `vlm_train.jsonl`, `vlm_eval.jsonl` |
| `05_build_rag` | **A6 RAG Builder Agent** | PV 失效知識條目 | 建立 embedding／vector index；smoke 版用 TF-IDF adapter | RAG index + knowledge snapshot |
| `06_train_smoke_detector` | **A4 Detector Trainer Agent** | accepted train split、clean bank | smoke 版為 reference subtraction + RF；正式版換 YOLO／RT-DETR | detector model + train diagnostics |
| `07_detector_inference` | **A7 Detection Agent** | detector artifact、test images | 產生 proposals、bbox、類別、信心與 overlay | detector prediction JSONL |
| `08_root_cause_reasoning` | **A8 Retrieval + A9 RCA/VLM Agent** | proposals、RAG Top-K、全圖／crop | 以檢索知識接地，輸出證據、主因、替代假設與引用 | RCA prediction JSONL |
| Calibration（正式 adapter） | **A10 Calibration Agent** | detector grounding、VLM grounding | 雙路合併、信心校準、低信心 abstain | calibrated defects |
| `09_evaluate` | Evaluator Agent | predictions、ground truth | IoU、分類、召回、abstain、解釋與消融 gate | `evaluation_report.json` |
| `10_package_submission` | Submission Agent | calibrated output | 僅負責轉換官方提交格式〔TBD〕 | submission preview / final |

所有 Agent 只透過明確 artifact 交換資料，不依賴隱含 notebook state。正式模型替換時，只要維持輸出 schema，便不必重寫下游流程。

### 3.3 離線 Pipeline：資料生成、過濾與訓練

**Step 0 — 建立 run context**

- 由 YAML 固定 `run_id`、random seed、資料版本、模型版本、threshold 與 VLM endpoint。
- 每個 stage 建立獨立目錄與 `.stage_status.json`，並將事件寫入 `events.jsonl`。
- 正式資料未公布時，啟用 Mock EL Factory；資料公布後以 `dataset.input_dir` 切換，不改下游介面。

**Step 1 — Data Steward Agent**

- 驗證影像可讀、色彩通道、解析度與 annotation schema。
- 產出資料統計與 split；正式 few-shot 場景應以 module／批次為分組單位，避免同源影像外洩到不同 fold。
- 任一必要欄位缺失即 fail-fast，不讓錯誤流入生成或訓練。

**Step 2 — Generator Agent**

- 先採可控、domain gap 較低的區域級方法：程序化瑕疵、Cut-Paste、Poisson blending。
- 目前可執行 smoke 類別：`micro_crack`、`dead_cell`、`finger_failure`、`pid`、`hotspot`。
- 每張樣本以同一筆 record 同步產生：
  - 影像；
  - 像素 mask；
  - `bbox_xyxy` 與 COCO bbox；
  - severity；
  - synthesis parameters；
  - `(defect_type, visual_evidence, root_cause)` 的結構化目標。
- `external_generator` 介面保留給 SDXL inpainting、LoRA、DreamBooth 與 ControlNet；接入後仍輸出相同 record contract。

**Step 3 — Quality Agent**

品質閘門採「規則檢查 + AI Agent 判讀」雙層制：

1. **硬性檢查：** bbox 合法、mask 非空、區域面積合理、影像可讀。
2. **統計／視覺代理指標：** defect 區域與周邊對比、清晰度、重複影像 hash、類別別面積範圍。
3. **VLM self-consistency：** Qwen3-VL 不接收預期答案，只取得允許類別並獨立判讀；僅在 `predicted_type == target`、`quality_ok == true` 且信心達標時保留。
4. **Domain metric：** 正式真實資料到位後再建立 FID/KID reference distribution；smoke mode 不計 FID/KID，避免對 Mock 分佈產生無意義的漂亮分數。

被拒樣本不刪除，而是進入 `rejected_manifest.jsonl` 供 Generator Agent 調整 curriculum、prompt、位置限制或合成強度。

**Step 4 — 平行訓練與索引建置**

- **Detector branch：** accepted train split → YOLO／RT-DETR／Grounding DINO few-shot training；preflight 版以可執行的 reference-subtraction + Random Forest adapter 驗證整條介面。
- **VLM branch：** accepted records → `vlm_train.jsonl` → ICL baseline 或 QLoRA。輸出目標固定為 JSON，避免下游解析依賴自由文字。
- **RAG branch：** 知識條目整理成「視覺徵象 → 成因 → 替代原因 → 鑑別點 → source id」，再建立向量索引。
- 三條 branch 互不阻塞；具備 GPU queue 時可並行，只有推論鏈會等待必要 artifacts 完成。

### 3.4 線上 Pipeline：逐圖檢測、檢索、根因與校準

對每張測試影像執行：

1. **A7 Detection Agent** 產生一至多個 proposals，包含 bbox、候選類別與 confidence。
2. **A8 Retrieval Agent** 以候選類別、視覺特徵與近鄰樣本查詢：
   - PV 失效知識 Top-K；
   - 最相似的 few-shot 標註範例；
   - 可選的 hard-negative 對照。
3. **A9 RCA/VLM Agent** 同時取得全圖、crop、proposal 與檢索內容，輸出：
   - `type`、`bbox`、`severity`、`confidence`；
   - 可直接在影像上檢查的 `visual_evidence`；
   - `root_cause.primary`、`alternatives`、`reasoning`；
   - `knowledge_refs`；
   - `abstain`。
4. **A10 Calibration Agent** 合併 detector bbox 與 VLM grounding；若分類衝突、IoU 過低或校準後信心不足，標記待人工複核而非強制猜測。
5. **Submission Agent** 僅做格式轉換，確保官方 schema 改變時不影響模型與根因鏈。

### 3.5 Orchestration 執行規則

```text
resolve dependencies
  → compute stage fingerprint
  → cache hit ? load artifact : execute Agent
  → validate output contract
  → quality/performance gate
  → atomic commit stage status
  → append event + metrics
  → dispatch downstream stages
```

- **拓樸排序：** 指定任一 stage 時，自動補齊其所有上游 dependencies。
- **可重入與快取：** config、依賴 artifact stat 與 pipeline version 共同形成 fingerprint；未變更則直接 cache hit。
- **重試：** 每個 stage 依 `max_retries` 重跑；超過上限即停止下游並保存 traceback。
- **Artifact lineage：** `run_summary.json` 集中列出所有 stage metrics、輸出路徑與狀態。
- **觀測性：** `events.jsonl` 記錄 run/stage started、cache_hit、succeeded、failed、finished。
- **顯式 gate：** Quality Agent 的 acceptance、Calibration 的 abstain、Evaluator 的 pass conditions 均寫入設定檔，不能以人工默默略過。
- **回饋迴路：** Evaluator 的 per-class error、低 IoU 與拒答樣本回送 Generator Agent 與 Trainer Agent，用來調整類別配額、難例 curriculum、threshold 與超參數。

### 3.6 Preflight 驗收條件與首次執行結果

在正式資料與規則未公布前，preflight 的目的不是估計排行榜分數，而是驗證：

- 從零資料啟動仍能建立 mock dataset；
- image/mask/COCO/VLM JSONL 的數量與 lineage 一致；
- quality gate 可以接受與拒絕樣本，且 rejected record 可追溯；
- detector、RAG、RCA、evaluation、submission stages 能使用前一階段 artifacts；
- cache、retry、event log 與 run summary 可用；
- local Qwen3-VL endpoint 可在不改其他 Agent 的情況下接入。

目前 `configs/pipeline.demo.yaml` 的首次 smoke run：

| 項目 | 結果 |
|---|---:|
| 合成樣本 | 60 |
| Accepted / Rejected | 60 / 0 |
| Train / 留出測試 | 48 / 12 |
| 留出分類準確率 | 0.916667 |
| 平均 bbox IoU | 0.931118 |
| Detection recall @ IoU 0.3 | 1.0 |
| Pipeline gate | Passed |

> 上述結果來自 Mock EL 與程序化瑕疵，只能證明程式、資料契約與 orchestration 已跑通；不可解讀為正式競賽性能。

### 3.7 實作入口

- 完整 orchestrator：`aicup_pipeline/orchestrator.py`
- Agent 實作：`aicup_pipeline/agents.py`
- 資料生成引擎：`aicup_pipeline/generation.py`
- 單獨生成腳本：`scripts/generate_data.py`
- 一鍵流程測試：`scripts/run_smoke_test.sh`
- Mock 設定：`configs/pipeline.demo.yaml`
- 地端 Qwen3-VL 設定：`configs/pipeline.local-qwen.yaml`

```bash
# 一鍵跑完整閉環
bash scripts/run_smoke_test.sh

# 只測資料生成引擎
export PYTHONPATH="$PWD"
python scripts/generate_data.py --output-dir runs/manual_generation --count 100

# 接上地端 OpenAI-compatible Qwen3-VL endpoint
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.yaml
```

---

## 4. 技術方法

### 4.1 資料生成引擎（生成式 AI 支柱）

目標：補足**罕見類別**與**類別失衡**，並同步產生 VLM 訓練所需的「影像–標籤–根因」配對資料。採由簡到繁、可控性優先：

**(a) 區域級合成（最穩、domain gap 最小）**
- Cut-Paste + 泊松融合（Poisson blending）：將真實瑕疵區塊貼到乾淨電池片，保留真實紋理。
- Inpainting：在合法位置（電池格點內）以擴散修補生成瑕疵。

**(b) 擴散模型生成（多樣性）**
- SDXL + **LoRA / DreamBooth**：以每類數張真實樣本微調，學習該瑕疵之外觀概念。
- **ControlNet**：以電池格線/邊緣圖為條件，控制瑕疵出現在合理位置與結構。
- **Textual Inversion**：為罕見瑕疵概念（如特定 PID 樣態）建立可召喚的 token。
- 類別條件生成（class-conditioned），針對性補平長尾分佈。

**(c) 品質控管（防止 domain gap 反噬）**
- FID / KID 過濾離群合成影像。
- **VLM 自洽檢核（self-consistency filtering）：** 用 Qwen3-VL 反向判讀合成影像，只有「模型也認得出目標瑕疵」的樣本才留下。
- 真實：合成比例採漸進調參（如 1:1 → 1:3），以驗證集回饋決定最佳比例。

**(d) 配對文字自動生成**
- 為每張合成/真實樣本，依第 2.2 節對照表 + 知識庫模板，自動生成 `(defect_type, root_cause_rationale, visual_evidence)`，形成 VLM 的 **instruction-tuning 資料**。

### 4.2 少樣本學習（Few-shot 支柱）

多路並用，以集成穩健性：

**(a) VLM In-Context Learning（善用 256K 長 context）**
- 將 K 個標註示範（影像 + 標籤 + 根因推理）放入 prompt 作為 demonstrations，直接對新影像判讀。Qwen3-VL 的長 context 讓 many-shot ICL 可行，零訓練成本、快速迭代。

**(b) 參數高效微調 QLoRA**
- 對 Qwen3-VL 以 QLoRA（低秩、4-bit）在「少量真實 + 過濾後合成」資料上微調，訓練其輸出**結構化 JSON**（見 4.3 schema）。低秩 + early stopping + 交叉驗證抑制過擬合。

**(c) 度量學習備援（純分類子任務）**
- DINOv2 / CLIP 視覺編碼器 + **Prototypical Network**：在極低 shot 下對瑕疵分類特別穩健，作為集成中的獨立信號與信心校準參考。

**(d) 檢索增強的動態示範（RAG-based few-shot）**
- 建立標註樣本之向量庫；推論時撈**最相似的已標註鄰居**當作動態 demonstrations 餵給 VLM，讓 few-shot 示範隨測試樣本自適應。

### 4.3 VLM 瑕疵檢測 + 根因分析 + 可解釋性（VLM 支柱｜差異化核心）

**(a) 兩階段推論**
1. 偵測器（RT-DETR / YOLOv8 / Grounding DINO，few-shot 微調）產生候選瑕疵區域。
2. Qwen3-VL 對每個 crop + 全圖脈絡進行：分類 → 根因推理 → 產生證據描述與信心值。
   （亦可用 Qwen3-VL 原生 grounding 直接出 bbox，與偵測器雙路集成。）

**(b) 根因推理以知識庫接地（RAG grounding，抗幻覺關鍵）**
- 建置 **PV 失效模式知識庫**：來源以 IEC 61215 / IEC 61730、IEA PVPS Task 13 失效報告、學術文獻為主，整理成「徵象 → 成因 → 鑑別要點」條目。
- 推論時依候選瑕疵類型檢索相關知識，注入 context，要求模型**引用依據**而非自由發揮。

**(c) 結構化 Chain-of-Thought**
- 觀察視覺證據 → 對應瑕疵分類法 → 依機率排序候選成因 → 標註可鑑別的關鍵證據 → 給出主因與替代假設。

**(d) 建議輸出 schema**
```json
{
  "defects": [
    {
      "type": "micro_crack",
      "bbox": [x1, y1, x2, y2],
      "severity": "moderate",
      "confidence": 0.87,
      "visual_evidence": "電池片右上呈線狀暗紋，跨越兩條匯流帶",
      "root_cause": {
        "primary": "運輸/安裝機械應力",
        "alternatives": ["熱循環疲勞", "冰雹撞擊"],
        "reasoning": "裂紋走向與邊框應力方向一致；無點狀撞擊中心，故機械應力優先於冰雹",
        "knowledge_refs": ["IEA PVPS Task13 §crack", "IEC61215 機械負載"]
      }
    }
  ]
}
```

**(e) 可解釋性輸出**
- 視覺 grounding 疊圖（highlight 瑕疵區）；
- 「證據 → 結論」可追溯 trace；
- 信心值 + 替代假設（提供不確定性）；
- **低信心時 abstain（拒答/標記待人工複核）**，避免強行猜測拉低解釋分數。

---

## 5. 實驗與驗證規劃

- **切分：** 因資料極少，採 Stratified K-Fold 交叉驗證，避免單次切分的高變異。
- **偵測：** mAP@0.5、per-class Precision/Recall/F1。
- **分類：** Accuracy、Macro-F1（罕見類別權重高）。
- **根因〔依官方格式調整〕：**
  - 若為分類：Accuracy / Macro-F1；
  - 若為自由文字：LLM-as-judge + BERTScore / ROUGE 對照參考答案。
- **可解釋性：** faithfulness（highlight 區域是否對應真實瑕疵）、plausibility（人工抽樣評分）。
- **消融實驗（用以支撐報告與差異化）：**
  1. 有/無合成資料；2. 有/無 RAG grounding；3. K-shot 數量敏感度；4. ICL vs QLoRA vs 兩者併用；5. 純 VLM grounding vs 混合偵測器。

---

## 6. 資源與環境

- **推論主力：** 地端 Qwen3-VL-30B-A3B-Instruct（MoE 僅 3B 活躍 → 推論成本遠低於同級 dense 模型，利於大量推論與 self-consistency 投票）。可用 FP8/AWQ 量化 + vLLM 提升吞吐。
- **生成引擎：** SDXL + LoRA/ControlNet 微調需一張中高階 GPU（訓練期）。
- **偵測器：** RT-DETR / YOLO 輕量微調，資源需求低。
- **知識庫：** 向量資料庫（如 FAISS / Qdrant）+ embedding 模型。
- 全流程可地端封閉執行，符合競賽資料保密與可重現要求。

---

## 7. 時程規劃（相對週次，官方時程公布後對齊）

| 週次 | 里程碑 |
|---|---|
| W1 | 官方簡章解析、資料 EDA、任務/評分對齊、baseline 跑通 |
| W2 | 偵測器 few-shot 微調 baseline；VLM ICL baseline |
| W3–4 | 資料生成引擎（inpaint → diffusion+ControlNet）+ 品質過濾 |
| W4–5 | Qwen3-VL QLoRA 指令微調（結構化輸出） |
| W5–6 | PV 失效知識庫 + RAG grounding，根因鏈路整合 |
| W6–7 | 混合 pipeline 整合、信心校準、abstention 策略 |
| W7–8 | 消融實驗、超參掃描、集成/投票調優 |
| W8+ | 最終提交、程式碼整理、技術報告撰寫 |

> AI CUP 規定：獲獎須繳交報告與程式碼，且報告/程式碼與系統排名同為評審核定名次之重要依據。**建議自 W1 起同步撰寫報告與維護可重現 pipeline。**

---

## 8. 風險與對策

| 風險 | 對策 |
|---|---|
| 合成資料 domain gap | 區域級合成優先、FID/KID + VLM 自洽過濾、真實:合成比例漸進調參 |
| VLM 根因幻覺 | RAG 接地、要求引用依據、低信心 abstain |
| VLM 定位精度不足 | 混合專用偵測器，雙路集成 |
| 極少資料過擬合 | 交叉驗證、QLoRA 低秩、重增強、early stopping |
| 類別失衡（長尾） | 針對性合成、Focal Loss、重採樣 |
| 評分方式與預期不符 | 輸出設計為多指標可適應；W1 立即對齊 |
| 30B 模型推論延遲 | MoE 3B 活躍 + FP8/AWQ + vLLM 批次推論 |

---

## 9. 創新點與差異化（對應評審加分）

1. **雙路混合架構**：偵測器保準度 + VLM 保解釋，直擊「準確性 × 可解釋性」雙目標。
2. **知識接地的根因推理**：以 IEC/IEA PVPS 失效知識庫 RAG，將根因從「猜測」變「有據可循」。
3. **生成–判讀閉環**：用同一顆 VLM 反向檢核合成資料品質，資料生成與模型互相強化。
4. **不確定性感知**：abstention + 替代假設，提升解釋可信度與實務落地性。

---

## 10. 團隊分工（模板，依實際成員填入）

| 角色 | 職責 |
|---|---|
| 資料/生成 | EDA、資料生成引擎、品質過濾 |
| 偵測/CV | 偵測器微調、定位評估 |
| VLM/LLM | Qwen3-VL 微調、prompt/ICL、根因鏈路 |
| 知識庫/RAG | 失效知識庫、向量檢索、接地 |
| 整合/報告 | pipeline 整合、消融、報告與程式碼 |

---

## 11. 待官方確認事項〔TBD〕

- [ ] 影像模態（EL / IR / RGB / 多模態）
- [ ] 瑕疵類別定義與數量、標註格式（bbox / mask / 類別）
- [ ] 根因任務的輸出格式（分類 vs 自由文字）與**評分指標**
- [ ] 是否限制外部資料/預訓練模型/合成資料使用
- [ ] 訓練/測試資料量、few-shot 的「shot 數」定義
- [ ] 提交格式、排行榜次數限制、時程
- [ ] 是否要求可解釋性之特定格式（如指定 rationale 欄位）

> 上述任一項確認後，第 2–5 節之模態假設、輸出 schema、few-shot 策略與評估指標將同步更新為 v0.2。
