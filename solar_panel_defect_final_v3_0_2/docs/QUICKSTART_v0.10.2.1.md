# v0.10.2.1 Quick Start

## A. 覆蓋安裝

```bash
cd ~/work
unzip -o /home/user/Downloads/aicup_solar_defect_v0.10.2.1.zip -d ~/work
cd ~/work/aicup_solar_defect
cat VERSION
```

應顯示：

```text
v0.10.2.1
```

## B. 基本驗證

```bash
python -m py_compile *.py tests/test_core.py
python -m pytest tests/ -q
```

預期：

```text
9 passed
```

只想確認先前 0-byte 問題：

```bash
ls -lh predict_submit.py train_classifier.py text_reason_router_v2.py
for f in predict_submit.py train_classifier.py text_reason_router_v2.py; do test -s "$f" || exit 1; done
echo OK
```

## C. 確認 no-grad hotfix 已進檔

```bash
grep -n -B1 -A2 '^def evaluate' train_classifier.py
```

應看到：

```text
@torch.no_grad()
def evaluate(...):
```

## D. Golden D pipeline

沿用已得到 Public 0.295676 的設定：IR detector + classifier 都 grayscale；EO 不改。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python predict_submit.py \
  --eo-weights "runs/obb/runs/obb/EO_yolo11s-obb-3/weights/best.pt" \
  --eo-images <TEST>/EO/image --eo-classifier clf_EO_v08.pt --eo-imgsz 1536 \
  --ir-weights "runs/obb/runs/obb/IR_yolo11s-obb/weights/best.pt" \
  --ir-images <TEST>/IR/image --ir-classifier clf_IR_sim.pt --ir-imgsz 640 \
  --ir-grayscale \
  --reason-bank reason_bank.json --reason-mode retrieval \
  --eo-anomaly-threshold 0.5 --ir-anomaly-threshold 0.5 --conf 0.55 \
  --format leaderboard --out submission_D.json
```

## E. TEXT-v2 candidate（只改文字）

```bash
python text_reason_router_v2.py submission_D.json \
  --bank reason_bank_v2.json \
  --out submission_D_TEXT_v2.json
```

預設輸出欄位為 `root_cause`，保持 golden leaderboard schema。工具會自動生成：

```text
submission_D_TEXT_v2_audit.txt
```

請先確認 audit 中：

```text
label_or_points_changed=0
```

再考慮 submission A/B。

## F. 若要由原始 training label 重建 TEXT-v2 bank

先解壓 official label JSON 到兩個目錄後：

```bash
python build_reason_bank_v2.py \
  --eo-label-dir /path/to/EO/label \
  --ir-label-dir /path/to/IR/label \
  --out reason_bank_v2_rebuilt.json
```

此腳本需要 `scikit-learn`，已加入 requirements.txt。
