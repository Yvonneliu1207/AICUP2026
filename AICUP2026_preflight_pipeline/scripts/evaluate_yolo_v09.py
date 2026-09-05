#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from yolo_eval_helper_v09 import (
    breakdown,
    evaluate_cached,
    load_eval_rows,
    localized_confusion,
    predict_raw,
    summarize_details,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v09.yaml'


def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate v0.9 YOLO with decomposed localization/classification metrics.')
    ap.add_argument('run_dir')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--conf', type=float, default=None)
    ap.add_argument('--iou', type=float, default=None)
    ap.add_argument('--match-iou', type=float, default=0.3)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (ROOT / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}
    conf = float(args.conf if args.conf is not None else cfg.get('confidence_threshold', 0.15))
    nms_iou = float(args.iou if args.iou is not None else cfg.get('iou_threshold', 0.5))
    weights = Path(args.weights).expanduser().resolve() if args.weights else run / 'yolo_v09_runs' / 'phase2_curriculum' / 'weights' / 'best.pt'
    if not weights.exists():
        raise SystemExit(f'Missing weights: {weights}. Run train_yolo_v09.py first.')

    rows = load_eval_rows(run)
    cache = predict_raw(rows, weights, min_conf=conf, nms_iou=nms_iou)
    details = evaluate_cached(rows, cache, threshold=conf, match_iou=args.match_iou)
    summary = summarize_details(details)
    by_condition = breakdown(details)
    confusion = localized_confusion(details)

    report = {
        'weights': str(weights),
        'confidence_threshold': conf,
        'nms_iou': nms_iou,
        'match_iou': args.match_iou,
        'summary': summary,
        'breakdown': by_condition,
        'localized_confusion_matrix': confusion,
        'details': details,
    }
    out = run / 'yolo_v09_evaluation.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(
        f"defects={summary['defect_n']} normals={summary['normal_n']} "
        f"loc_recall@.3={summary['localization_recall_iou_0_3']:.1%} "
        f"e2e_recall@.3={summary['end2end_recall_iou_0_3']:.1%} "
        f"cls|loc={summary['class_accuracy_given_localized']:.1%} "
        f"normal_fpr={summary['normal_fpr']:.1%}"
    )
    print('Condition                         N   LocR@.3   E2E@.3  Cls|Loc  IoU(any)')
    print('-' * 82)
    for key, m in by_condition.items():
        print(
            f"{key:30s} {m['n']:4d} "
            f"{m['localization_recall_iou_0_3']:9.1%} "
            f"{m['end2end_recall_iou_0_3']:8.1%} "
            f"{m['class_accuracy_given_localized']:8.1%} "
            f"{m['mean_best_iou_any_class']:9.3f}"
        )
    print('report=' + str(out))


if __name__ == '__main__':
    main()
