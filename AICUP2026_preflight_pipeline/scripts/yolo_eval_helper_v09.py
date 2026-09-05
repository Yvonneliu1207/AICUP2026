from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

CLASSES = [
    'broken_cell', 'dead_cell', 'delamination', 'discoloration', 'finger_failure',
    'hotspot', 'micro_crack', 'pid', 'snail_trail', 'solder_failure',
]
HARD_CLASSES = {'finger_failure', 'snail_trail', 'hotspot', 'micro_crack', 'broken_cell'}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def condition_labels(row: dict[str, Any]) -> list[str]:
    out: list[str] = []
    profile = str(row.get('robustness_profile') or 'nominal')
    out.append(profile)
    out.extend(str(x) for x in (row.get('robustness_degradations', []) or []))
    secondary = row.get('secondary_type')
    if secondary:
        out.extend(['mixed_defect', 'mixed:' + str(secondary)])
    scale = row.get('robustness_scale')
    if scale is not None:
        s = float(scale)
        out.append('scale:small' if s < 0.8 else 'scale:large' if s > 1.15 else 'scale:nominal')
    if profile == 'weak_defect':
        keep = row.get('weak_keep')
        if keep is not None:
            k = float(keep)
            out.append('weak:very' if k <= 0.45 else 'weak:medium' if k < 0.60 else 'weak:mild')
    return sorted(set(out))


def load_eval_rows(run: Path) -> list[dict[str, Any]]:
    path = run / 'yolo_v09_dataset' / 'evaluation_metadata.jsonl'
    if not path.exists():
        raise SystemExit(f'Missing {path}. Run export_yolo_v09_dataset.py first.')
    return read_jsonl(path)


def predict_raw(rows: list[dict[str, Any]], weights: Path, min_conf: float, nms_iou: float) -> list[list[dict[str, Any]]]:
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')
    model = YOLO(str(weights))
    cache: list[list[dict[str, Any]]] = []
    for row in rows:
        source = row.get('phase2_image_path') or row['image_path']
        result = model.predict(source=source, conf=min_conf, iou=nms_iou, verbose=False)[0]
        preds: list[dict[str, Any]] = []
        if result.boxes is not None:
            for xy, cf, cl in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
            ):
                cid = int(cl)
                preds.append({
                    'bbox': [float(x) for x in xy],
                    'confidence': float(cf),
                    'class_id': cid,
                    'type': CLASSES[cid],
                })
        cache.append(preds)
    return cache


def detail_from_predictions(row: dict[str, Any], predictions: list[dict[str, Any]], threshold: float, match_iou: float = 0.3) -> dict[str, Any]:
    preds = [p for p in predictions if float(p['confidence']) >= threshold]
    if row['kind'] == 'normal':
        return {
            **row,
            'predictions': preds,
            'false_positive': bool(preds),
            'localization_recall_iou_0_3': False,
            'end2end_recall_iou_0_3': False,
            'class_correct_any': not preds,
            'class_correct_given_localized': None,
            'best_iou_any_class': None,
            'best_iou_correct_class': None,
            'localized_predicted_type': None,
        }

    gt = [float(x) for x in row['bbox_xyxy']]
    scored = [(iou(p['bbox'], gt), p) for p in preds]
    best_any_iou, best_any_pred = max(scored, default=(0.0, None), key=lambda x: x[0])
    correct_scored = [(score, p) for score, p in scored if p['type'] == row['defect_type']]
    best_correct_iou, _ = max(correct_scored, default=(0.0, None), key=lambda x: x[0])
    localized = best_any_iou >= match_iou
    end2end = best_correct_iou >= match_iou
    localized_type = best_any_pred['type'] if localized and best_any_pred else None
    return {
        **row,
        'predictions': preds,
        'false_positive': False,
        'localization_recall_iou_0_3': localized,
        'end2end_recall_iou_0_3': end2end,
        'class_correct_any': any(p['type'] == row['defect_type'] for p in preds),
        'class_correct_given_localized': (localized_type == row['defect_type']) if localized else None,
        'best_iou_any_class': float(best_any_iou),
        'best_iou_correct_class': float(best_correct_iou),
        'localized_predicted_type': localized_type,
    }


def summarize_details(details: list[dict[str, Any]]) -> dict[str, Any]:
    defect = [d for d in details if d['kind'] == 'defect']
    normal = [d for d in details if d['kind'] == 'normal']
    localized = [d for d in defect if d['localization_recall_iou_0_3']]
    return {
        'defect_n': len(defect),
        'normal_n': len(normal),
        'localization_recall_iou_0_3': sum(bool(d['localization_recall_iou_0_3']) for d in defect) / max(1, len(defect)),
        'end2end_recall_iou_0_3': sum(bool(d['end2end_recall_iou_0_3']) for d in defect) / max(1, len(defect)),
        'class_accuracy_any': sum(bool(d['class_correct_any']) for d in defect) / max(1, len(defect)),
        'class_accuracy_given_localized': sum(bool(d['class_correct_given_localized']) for d in localized) / max(1, len(localized)),
        'mean_best_iou_any_class': sum(float(d['best_iou_any_class'] or 0.0) for d in defect) / max(1, len(defect)),
        'mean_best_iou_correct_class': sum(float(d['best_iou_correct_class'] or 0.0) for d in defect) / max(1, len(defect)),
        'normal_fpr': sum(bool(d['false_positive']) for d in normal) / max(1, len(normal)),
    }


def breakdown(details: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    defect = [d for d in details if d['kind'] == 'defect']
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in defect:
        buckets['overall'].append(d)
        buckets['class:' + str(d['defect_type'])].append(d)
        if str(d['defect_type']) in HARD_CLASSES:
            buckets['hard_classes'].append(d)
        for label in condition_labels(d):
            buckets[label].append(d)

    output: dict[str, dict[str, Any]] = {}
    for key, rows in sorted(buckets.items()):
        localized = [r for r in rows if r['localization_recall_iou_0_3']]
        output[key] = {
            'n': len(rows),
            'localization_recall_iou_0_3': sum(bool(r['localization_recall_iou_0_3']) for r in rows) / len(rows),
            'end2end_recall_iou_0_3': sum(bool(r['end2end_recall_iou_0_3']) for r in rows) / len(rows),
            'class_accuracy_any': sum(bool(r['class_correct_any']) for r in rows) / len(rows),
            'class_accuracy_given_localized': sum(bool(r['class_correct_given_localized']) for r in localized) / max(1, len(localized)),
            'mean_best_iou_any_class': sum(float(r['best_iou_any_class'] or 0.0) for r in rows) / len(rows),
            'mean_best_iou_correct_class': sum(float(r['best_iou_correct_class'] or 0.0) for r in rows) / len(rows),
        }
    return output


def localized_confusion(details: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    columns = CLASSES + ['miss']
    matrix = {expected: {pred: 0 for pred in columns} for expected in CLASSES}
    for d in details:
        if d['kind'] != 'defect':
            continue
        expected = str(d['defect_type'])
        pred = d.get('localized_predicted_type') or 'miss'
        matrix[expected][pred] += 1
    return matrix


def evaluate_cached(rows: list[dict[str, Any]], cache: list[list[dict[str, Any]]], threshold: float, match_iou: float = 0.3) -> list[dict[str, Any]]:
    return [detail_from_predictions(row, preds, threshold, match_iou) for row, preds in zip(rows, cache)]


def select_threshold(rows: list[dict[str, Any]], target_fpr: float) -> dict[str, Any] | None:
    candidates = [r for r in rows if float(r['normal_fpr']) <= target_fpr]
    if not candidates:
        return None
    # Maximize end-to-end recall, then localization recall, then prefer lower FPR, then higher threshold.
    return max(
        candidates,
        key=lambda r: (
            float(r['end2end_recall_iou_0_3']),
            float(r['localization_recall_iou_0_3']),
            -float(r['normal_fpr']),
            float(r['threshold']),
        ),
    )
