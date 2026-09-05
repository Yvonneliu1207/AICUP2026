# v0.9 retest guide

## 1. Verify local Qwen

```bash
curl -sS http://127.0.0.1:8080/v1/models | python -m json.tool
```

## 2. Install detector dependencies

```bash
pip install -r requirements-yolo.txt
```

## 3. Recommended formal run

```bash
rm -rf runs/local_qwen_v09_pretrained_curriculum
python scripts/run_v09_yolo.py \
  runs/local_qwen_v09_pretrained_curriculum \
  --device 0 \
  --pretrained-policy required
```

If `yolo11n.pt` already exists locally:

```bash
python scripts/run_v09_yolo.py \
  runs/local_qwen_v09_pretrained_curriculum \
  --device 0 \
  --weights /path/to/yolo11n.pt
```

## 4. Quick functional test

```bash
python scripts/run_v09_yolo.py \
  runs/local_qwen_v09_pretrained_curriculum \
  --device 0 \
  --epochs 30
```

## 5. Reports to send back for review

```bash
python scripts/report_quality_by_class.py runs/local_qwen_v09_pretrained_curriculum
python scripts/audit_yolo_v09_dataset.py runs/local_qwen_v09_pretrained_curriculum
python scripts/evaluate_yolo_v09.py runs/local_qwen_v09_pretrained_curriculum
python scripts/sweep_yolo_v09_confidence.py runs/local_qwen_v09_pretrained_curriculum
```

Also keep:

- `runs/.../yolo_v09_training.json`
- `runs/.../yolo_v09_runs/phase1_base/results.csv`
- `runs/.../yolo_v09_runs/phase2_curriculum/results.csv`

## 6. Compare with v0.8

If the v0.8 run still exists:

```bash
python scripts/compare_v08_v09.py \
  runs/local_qwen_v08_yolo_robust \
  runs/local_qwen_v09_pretrained_curriculum
```
