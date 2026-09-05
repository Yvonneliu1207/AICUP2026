# v1.1 Adaptive Model Selection + Failure-Specific Curriculum

v1.1 keeps the v1.0 group-aware train/val/unseen protocol, but replaces the single generic Phase-3 fine-line fine-tune with two independent specialist branches: a `finger_failure` localization branch and a `snail_trail` classification branch. An adaptive VAL-only selector compares both specialists against the Phase-2 curriculum checkpoint and promotes only the best eligible candidate to `yolo_v11_runs/champion/weights/best.pt`.

Recommended run:

```bash
python scripts/run_v11_yolo.py \
  runs/local_qwen_v11_adaptive_failure_specific \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

See `BASELINE_V1.1_ADAPTIVE_FAILURE_SPECIFIC.md` and `RETEST_V1.1_YOLO.md` for the full protocol.

---

# v1.0 Domain Generalization + Fine-Line Discrimination

v1.0 extends the validated v0.9 pretrained curriculum baseline with source-group-aware train/val/unseen splitting, a third fine-line confusion phase, val-only confidence calibration, an unseen-background holdout, a systematic mixed-defect matrix, and an optional real-EL evaluation manifest.

See `BASELINE_V1.0_DOMAIN_GENERALIZATION.md` and `RETEST_V1.0_YOLO.md` for the v1.0 protocol.

---

# v0.9 Pretrained + Hard-Class Curriculum Baseline

v0.9 is the next detector baseline after the successful v0.8 scratch-50 YOLO11n run. The main changes are:

- pretrained YOLO11n is preferred by default (`pretrained_policy: preferred`); local `.pt` is searched first, then download is attempted, and only then does the workflow fall back to an offline architecture-only model.
- two-stage training: **Phase 1 base morphology learning** followed by **Phase 2 hard-class/weak-defect curriculum fine-tuning**.
- targeted oversampling for `finger_failure`, `snail_trail`, `hotspot`, `micro_crack`, and `broken_cell`.
- very weak examples are withheld from Phase 1 and introduced/oversampled in Phase 2.
- compound hard-negative backgrounds are oversampled during Phase 2 while `normal` remains an empty-label/background image, not an object class.
- 800 hard negatives by default with a 37.5%/62.5% train/validation split, giving approximately **300 normal train + 500 normal validation** images.
- thin line-like defects receive explicit annotation context padding rather than changing the synthetic image itself.
- evaluator metrics are decomposed into **localization recall**, **end-to-end recall**, and **classification accuracy given localization**.
- confidence sweep predicts once at the minimum threshold and selects balanced (`FPR<=5%`) and strict (`FPR<=2%`) operating points automatically.

Recommended full run:

```bash
pip install -r requirements-yolo.txt
python scripts/run_v09_yolo.py \
  runs/local_qwen_v09_pretrained_curriculum \
  --device 0 \
  --pretrained-policy required
```

`required` is recommended for the formal v0.9 A/B comparison because it guarantees that a missing pretrained checkpoint stops the run instead of silently changing the experiment to scratch initialization. If you want resilient execution when the network can disappear, omit the flag; the default `preferred` policy records any fallback in `yolo_v09_training.json`.

Quick 30-epoch pipeline test:

```bash
python scripts/run_v09_yolo.py \
  runs/local_qwen_v09_pretrained_curriculum \
  --device 0 \
  --epochs 30
```

The total epoch override is split across the two curriculum phases according to the configured 70:50 phase ratio.

Important v0.9 outputs:

```text
runs/local_qwen_v09_pretrained_curriculum/
├── yolo_v09_dataset/
│   ├── dataset_base.yaml
│   ├── dataset_curriculum.yaml
│   ├── dataset_summary.json
│   └── evaluation_metadata.jsonl
├── yolo_v09_runs/
│   ├── phase1_base/weights/best.pt
│   └── phase2_curriculum/weights/best.pt
├── yolo_v09_training.json
├── yolo_v09_evaluation.json
├── yolo_v09_confidence_sweep.json
└── yolo_v09_dataset_audit.json
```

The v0.8 scripts/configs remain in the package for reproducibility and comparison.


## v0.8.5 hotfix

YOLO training is now robust to older mixed worktrees where `configs/yolo.v08.yaml` is missing. `scripts/train_yolo_v08.py` will regenerate the default training config and continue. It also keeps the v0.8.4 offline architecture recovery for missing `configs/yolo11n.yaml`.

# AI CUP 2026 太陽能板瑕疵檢測：Preflight Pipeline

這個套件把 Proposal 中的「資料生成 → 品質過濾 → few-shot 偵測 → RAG → Qwen3-VL 根因分析 → 結構化提交」落成為一個可先行驗證的 DAG pipeline。正式資料與規則尚未公布時，預設使用可重現的 mock EL 影像與輕量 smoke adapters；待官方資料到位後，只替換各 Agent 的 backend，不改變 stage contract 與 artifact schema。

![Pipeline architecture](docs/architecture_pipeline.svg)

## 1. 一鍵跑完整閉環

```bash
cd AICUP2026_preflight_pipeline
python -m venv .venv
source .venv/bin/activate
pip install -e .
bash scripts/run_smoke_test.sh
```

不安裝 editable package 時，也可直接：

```bash
cd AICUP2026_preflight_pipeline
export PYTHONPATH="$PWD"
python -m aicup_pipeline.cli run --config configs/pipeline.demo.yaml
```

預設 run 會建立：

```text
runs/preflight_demo/
├── 00_bootstrap_data/          # mock/外部 clean image manifest
├── 01_data_profile/            # EDA 與 schema 檢查
├── 02_generate_synthetic/      # image、mask、COCO、raw VLM JSONL
├── 03_quality_gate/            # accepted / rejected manifest
├── 04_vlm_instruction_data/    # 品質過濾後的 instruction-tuning JSONL
├── 05_build_rag/               # TF-IDF smoke index；正式版替換 embedding/vector DB
├── 06_train_smoke_detector/    # reference subtraction + random forest adapter
├── 07_detector_inference/      # proposals 與 grounding overlays
├── 08_root_cause_reasoning/    # RAG-grounded RCA JSONL
├── 09_evaluate/                # smoke metrics 與 pass/fail gate
├── 10_package_submission/      # 官方格式公布前的 preview schema
├── events.jsonl                # orchestration event stream
└── run_summary.json            # artifact lineage 與各 stage metrics
```

v0.6 的 deterministic robustness demo 使用 200 張 10 類合成瑕疵 + 40 張 normal hard negatives，160 張訓練／40 張留出測試。因刻意加入弱瑕疵、模糊、雜訊、曝光/照明場、banding、解析度下降、JPEG、affine misregistration 與 mixed-defect confounders，輕量 smoke detector 的分類準確率降至 `0.35`、平均 bbox IoU `0.201841`、IoU ≥ 0.3 recall `0.225`，整體 gate 為 `passed=False`。這個失敗是 robustness baseline 的預期功能：用來暴露 v0.5 golden synthetic baseline 看不到的脆弱點，而不是正式競賽效能。

## 2. 單獨執行資料生成引擎

```bash
export PYTHONPATH="$PWD"
python scripts/generate_data.py \
  --output-dir runs/manual_generation \
  --count 100 \
  --classes micro_crack dead_cell finger_failure pid hotspot \
  --seed 42
```

若 `--clean-dir` 未提供或目錄沒有影像，腳本會先建立 mock EL clean panels。若已有乾淨真實影像：

```bash
python scripts/generate_data.py \
  --clean-dir /path/to/clean_panels \
  --output-dir runs/real_background_generation \
  --count 500
```

主要輸出：

- `images/*.png`：合成影像。
- `masks/*_mask.png`：像素級瑕疵 mask。
- `annotations.coco.json`：偵測器用 COCO bbox。
- `manifest.jsonl`：整條 lineage 的 single source of truth。
- `vlm_instructions.raw.jsonl`：影像、指令與結構化 RCA 目標。
- `dataset_card.json`：類別、split、版本與限制。

目前可執行的 10 類生成方法：

| defect type | smoke synthesis |
|---|---|
| `micro_crack` | 分叉細裂紋與暗線 halo |
| `dead_cell` | 對齊電池格的整片衰暗 |
| `finger_failure` | 既有電極方向的局部中斷 |
| `pid` | 多 cell、模組邊緣向內的衰減場 |
| `hotspot` | 橢圓高對比局部異常 |
| `broken_cell` | corner/edge/internal 三種不規則破片 morphology |
| `solder_failure` | 匯流帶/焊點局部接觸失效 |
| `snail_trail` | 蛇行、帶暈染的細長路徑 |
| `delamination` | 大尺度柔邊不規則片狀/氣泡區 |
| `discoloration` | RGB 黃褐色低頻色偏 |

v0.6 另外在上述 morphology 上疊加 controlled robustness stress：weak defect、scale jitter、blur、noise、gamma、illumination gradient、vignetting、banding、downsample、JPEG、affine registration jitter 與 mixed secondary defect；並產生 normal-but-degraded hard negatives。

`DataGenerationEngine` 保留 `external_generator` 介面，可將 SDXL inpainting、LoRA、DreamBooth 或 ControlNet backend 接入，而不改下游格式。

## 3. Multi-Agent Pipeline

| Stage | Agent | 核心責任 | 主要 artifact |
|---|---|---|---|
| `00_bootstrap_data` | Bootstrap/Data Agent | 引用真實 clean data；缺資料時生成 mock EL | `clean_manifest.jsonl` |
| `01_data_profile` | Data Steward Agent | schema、解析度、亮度與清晰度檢查 | `profile.json` |
| `02_generate_synthetic` | Generator Agent | 同步產生 image/mask/COCO/VLM target | `manifest.jsonl` |
| `03_quality_gate` | Quality Agent | 幾何、面積、對比、重複與 VLM 自洽 gate | accepted/rejected manifest |
| `04_vlm_instruction_data` | Annotation Agent | 將 accepted records 轉成 QLoRA/ICL 資料契約 | `vlm_train.jsonl` |
| `05_build_rag` | RAG Builder Agent | 建置失效知識檢索索引 | `rag_index.joblib` |
| `06_train_smoke_detector` | Detector Trainer Agent | 可執行 smoke detector；正式版換 YOLO/RT-DETR | model artifact |
| `07_detector_inference` | Detection Agent | proposals、bbox、class、confidence、overlay | prediction JSONL |
| `08_root_cause_reasoning` | RCA/VLM Agent | Top-K RAG + VLM/template RCA + abstain | RCA JSONL |
| `09_evaluate` | Evaluator Agent | IoU、分類、召回、abstention 與 pass/fail | evaluation report |
| `10_package_submission` | Submission Agent | 轉成暫定提交 schema | submission preview |

Orchestrator 的行為：

- 依 dependencies 拓樸排序；指定某個 stage 時，自動補齊上游。
- 每個 stage 寫入 `.stage_status.json`，fingerprint 未變且 artifacts 仍存在時直接 cache hit。
- 失敗依 `run.max_retries` 重試；最後錯誤與 traceback 會留在 stage status。
- `events.jsonl` 記錄 started / cache_hit / succeeded / failed / finished。
- `run_summary.json` 集中保存 metrics、artifact paths 與 lineage。
- 品質、信心與 smoke performance 都是顯式 gate，不以隱含人工步驟掩蓋失敗。

查看 DAG：

```bash
python -m aicup_pipeline.cli plan --config configs/pipeline.demo.yaml
```

只跑到資料品質過濾：

```bash
python -m aicup_pipeline.cli run \
  --config configs/pipeline.demo.yaml \
  --stages 03_quality_gate
```

## 4. 接上地端 Qwen3-VL

本修訂版的預設 `configs/pipeline.local-qwen.yaml` 已對齊 llama.cpp：

- OpenAI-compatible base URL：`http://127.0.0.1:8080/v1`
- 模型 ID：`Qwen3-VL-30B-A3B-Instruct`
- 啟動前自動呼叫 `GET /v1/models` 驗證連線與模型 ID
- 讀取 timeout：900 秒；請求失敗最多重試 2 次
- 預設停用 thinking，以降低結構化 JSON 解析失敗

先確認地端服務可接受 multimodal payload：

```bash
python scripts/probe_qwen_openai_endpoint.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model auto \
  --image /path/to/a/test.png \
  --disable-thinking
```

Probe 成功後執行：

```bash
python -m aicup_pipeline.cli run \
  --config configs/pipeline.local-qwen.yaml
```

預設設定如下：

```yaml
quality:
  vlm:
    mode: openai_compatible
    base_url: http://127.0.0.1:8080/v1
    model: Qwen3-VL-30B-A3B-Instruct
    auto_detect_model: true
    timeout_seconds: 900
    request_retries: 2
    disable_thinking: true

root_cause:
  vlm:
    mode: openai_compatible
    base_url: http://127.0.0.1:8080/v1
    model: Qwen3-VL-30B-A3B-Instruct
    auto_detect_model: true
    timeout_seconds: 900
    request_retries: 2
    disable_thinking: true
```

若改用 vLLM，請改用 `configs/pipeline.local-qwen.vllm.yaml`；該設定保留 vLLM 常用的 `8000` port 與 Hugging Face model ID。

`aicup_pipeline/vlm.py` 是 serving adapter。Quality Agent 要求 VLM 獨立判讀合成影像，只有預測類別一致、信心與品質判定均通過才保留；RCA Agent 則把 bbox、候選類別與 RAG Top-K 條目一起送入模型，要求輸出 JSON 並在證據不足時 abstain。

## 5. 正式資料公布後的替換順序

1. 在 `dataset.input_dir` 指向官方資料；新增官方 annotation parser，但維持內部 `bbox_xyxy / defect_type / severity` contract。
2. 依官方模態調整生成器的合法區域與瑕疵 primitives；再接 diffusion/ControlNet backend。
3. 以真實 train split 建立 FID/KID reference features。demo 版刻意不計 FID/KID，因 mock reference distribution 會讓分數失去意義。
4. 將 stage 06 換成 YOLO/RT-DETR/Grounding DINO trainer，輸出仍保持 model artifact + metrics。
5. 將 RAG seed 條目換成已核實且可引用的 IEC、IEA PVPS 與文獻資料；目前 seed 僅沿用 Proposal taxonomy，不是正式標準引用。
6. 依官方 submission schema 只修改 `SubmissionAgent`，其他 stage 不動。
7. 依 leaderboard 指標更新 `evaluation.pass_conditions`，再把 evaluator 的失敗樣本回饋給 generator curriculum 與 detector/VLM tuning。

## 6. 測試

```bash
export PYTHONPATH="$PWD"
pytest -q
```

架構圖原始檔位於 `docs/architecture_pipeline.dot`，可重建：

```bash
dot -Tsvg docs/architecture_pipeline.dot -o docs/architecture_pipeline.svg
dot -Tpng -Gdpi=150 docs/architecture_pipeline.dot -o docs/architecture_pipeline.png
```

## v0.3.0 quality-gate repair

The local-Qwen preflight configuration now includes a full-image + enlarged-ROI VLM quality check, repaired `finger_failure` and `pid` procedural generators, explicit rejection reason codes, per-class quality diagnostics, and a class-aware regeneration loop to prevent class collapse. See `RETEST_GUIDE.md` for the recommended retest workflow and `scripts/report_quality_by_class.py` for a one-command per-class report.

## v0.4: 10-class baseline

The preflight baseline now supports 10 defect generators. In addition to
`micro_crack`, `dead_cell`, `finger_failure`, `pid`, and `hotspot`, it adds:
`broken_cell`, `solder_failure`, `snail_trail`, `delamination`, and `discoloration`.
See `BASELINE_V0.4_10CLASS.md` and `TEST_RESULTS_V0.4.md`.

Run the deterministic full-pipeline smoke test:

```bash
python -m aicup_pipeline.cli run --config configs/pipeline.demo.yaml
python scripts/report_quality_by_class.py runs/preflight_demo
```

Run against the local llama.cpp Qwen3-VL server:

```bash
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.yaml
python scripts/report_quality_by_class.py runs/local_qwen_preflight
```

## v0.5 synthetic baseline
This build includes a focused `broken_cell` generator redesign based on the real Qwen3-VL v0.4 confusion analysis. See `BASELINE_V0.5_SYNTHETIC.md`, `TEST_RESULTS_V0.5_SYNTHETIC.md`, and `RETEST_V0.5_QWEN.md`.

## v0.6 robustness baseline

v0.6 以 v0.5 synthetic golden baseline 為起點，刻意把資料變難以測試真實世界泛化風險。請使用：

```bash
python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.v06-robustness.yaml
python scripts/report_quality_by_class.py runs/local_qwen_v06_robustness
python scripts/report_detector_robustness.py runs/local_qwen_v06_robustness
python scripts/evaluate_hard_negatives.py runs/local_qwen_v06_robustness --confidence-threshold 0.65
```

詳見 `BASELINE_V0.6_ROBUSTNESS.md`、`TEST_RESULTS_V0.6_ROBUSTNESS.md` 與 `RETEST_V0.6_QWEN.md`。

## v0.7 Robust Detector Baseline

v0.7 keeps the v0.6 robustness generator, adds an explicit `normal` detector class, hard-negative mining, P(any defect) threshold calibration/reporting, and threshold sweeps. See `BASELINE_V0.7_ROBUST_DETECTOR.md` and `RETEST_V0.7_QWEN.md`.

For a stronger detector, export the accepted robust dataset plus empty-label normal hard negatives to Ultralytics format using `scripts/export_yolo_dataset.py`, then run `scripts/train_yolo_baseline.py` after installing `ultralytics`.

## v0.8 YOLO Robust Detector Baseline
v0.8 keeps the Qwen3-VL Quality Gate but promotes YOLO11 to the primary experimental detector. Normal/hard-negative images are background samples with empty YOLO labels, not an artificial 11th detection class.

Quick path (v0.8.3: prerequisites are auto-prepared; missing YOLO .pt weights fall back to offline architecture initialization):
```bash
pip install -r requirements-yolo.txt
python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust --device 0
```
See `BASELINE_V0.8_YOLO_ROBUST_DETECTOR.md` and `RETEST_V0.8_YOLO.md`.

### v0.8.3 offline YOLO model handling
The default configuration still requests `yolo11n.pt`, but training no longer silently requires GitHub. If the checkpoint is absent locally, `train_yolo_v08.py` uses the vendored `configs/yolo11n.yaml` and trains from scratch. For the recommended pretrained path, pass `--weights /absolute/path/to/yolo11n.pt`. Use `--allow-download` only when internet access is intentionally available.



### v0.8.4 mixed-version/offline architecture recovery
If `configs/yolo11n.yaml` is missing (for example, newer scripts were copied into an older v0.8.2 checkout), the trainer now recovers the YOLO11 architecture from the installed Ultralytics package and copies it into the run directory as `yolo_v08_offline/yolo11n.yaml`. This recovery is offline-safe and does not download pretrained weights.


## v0.8.6 Ray/NumPy hotfix

YOLO training now disables the optional Ultralytics Ray Tune callback by default. This avoids failures from older Ray releases that reference `np.bool8` under NumPy 2.x. No NumPy downgrade is required. Use `--enable-raytune` only if hyperparameter tuning through Ray is intentionally needed. See `HOTFIX_V0.8.6.md`.

## v0.9 Pretrained + Hard-Class Curriculum

v0.9 introduced pretrained YOLO11n, two-stage robust/hard-class curriculum, decomposed localization/classification evaluation, and larger normal validation. See `BASELINE_V0.9_PRETRAINED_CURRICULUM.md`.

## v1.0 Domain Generalization

v1.0 added source-group-aware train/val/unseen splits, report-only unseen groups, Phase-3 fine-line replay/confusion mining, a systematic mixed-defect matrix, and optional real-EL evaluation manifests. See `BASELINE_V1.0_DOMAIN_GENERALIZATION.md`.

## v1.1 Adaptive Model Selection + Failure-Specific Curriculum

v1.1 addresses the v1.0 observation that `finger_failure` is mainly a localization problem while `snail_trail` is mainly a localized classification problem. It trains two independent specialist branches from the Phase-2 checkpoint and then selects the final champion on VAL only. A later branch is never promoted automatically just because it trained last.

```bash
python scripts/run_v11_yolo.py \
  runs/local_qwen_v11_adaptive_failure_specific \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

Key artifacts:

```text
yolo_v11_failure_mining.json
yolo_v11_model_selection.json
yolo_v11_runs/champion/weights/best.pt
yolo_v11_confidence_sweep.json
yolo_v11_evaluation.json
```

See `BASELINE_V1.1_ADAPTIVE_FAILURE_SPECIFIC.md` and `RETEST_V1.1_YOLO.md`.

## v1.2 Multi-Split Stable Selection + Resolution-Aware Inference + Confusion-Pair Learning

v1.2 is a conservative continuation of v1.1. It does **not** assume either specialist is better. It fixes the evaluation-resolution mismatch first, adds source-group fold stability to champion selection, and introduces an optional crop-level pairwise reclassifier for `finger_failure`, `micro_crack`, and `snail_trail`. Pairwise variants compete against the untouched detector candidates and are rejected automatically if they do not improve VAL-only stable selection.

Recommended full run:

```bash
python scripts/run_v12_yolo.py \
  runs/local_qwen_v12_stable_pairwise \
  --device 0 \
  --weights /absolute/path/to/yolo11n.pt
```

Fastest scientifically clean A/B using the already trained v1.1 detector candidates:

```bash
python scripts/run_v12_yolo.py \
  runs/local_qwen_v12_reuse_v11 \
  --device 0 \
  --reuse-v11-detectors /absolute/path/to/runs/local_qwen_v11_reuse_v10
```

The v1.2 run still needs compatible Stage 02/03 artifacts in its own run directory. Symlinking the v1.1/v1.0 Stage 02 and Stage 03 directories is supported. The `--reuse-v11-detectors` option then avoids repeating the 160-epoch detector training and isolates the contribution of the v1.2 evaluation/selection/reclassifier logic.

New artifacts include `yolo_v12_pairwise/`, `yolo_v12_model_selection.json` with per-source-group fold stability and native `imgsz`, plus a champion resolution/reclassifier contract reused by confidence calibration, final evaluation, and mixed-matrix evaluation.

See `BASELINE_V1.2_STABLE_SELECTION_PAIRWISE.md` and `RETEST_V1.2_YOLO.md`.

## v1.3 Context-Aware Fine-Line Expert + Weak-Signal Curriculum

v1.3 follows the v1.2 result instead of extending the failed classical pairwise path. It adds a learned two-view 224px context CNN for `finger_failure` / `micro_crack` / `snail_trail`, a new Phase-3 weak-signal detector branch that creates genuinely attenuated/blurred/downsampled low-SNR train variants, and a conservative VAL-only gate that allows the context expert to relabel only existing fine-line detections.

The stable selector compares Phase2 and Phase3WeakSignal with and without the context expert. Source-group folds, the FPR constraint, overall-E2E regression guard, explicit inference resolution, UNSEEN report-only policy, mixed matrix, and real-EL report-only manifest are retained.

A fast A/B can reuse the v1.2 Phase-2 checkpoint via `--reuse-v12-detectors`. Stage 02/03 can now be linked explicitly with `--reuse-prerequisites-from`. `--resume` skips completed v1.3 artifacts after an interrupted run. Dataset repetitions use hardlinks/symlinks; only truly generated weak-signal variants occupy new image bytes.

See `BASELINE_V1.3_CONTEXT_WEAK.md` and `RETEST_V1.3_YOLO.md`.
