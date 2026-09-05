#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from yolo_eval_helper_v09 import evaluate_cached, load_eval_rows, predict_raw, select_threshold, summarize_details

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v09.yaml'


def main() -> None:
    ap = argparse.ArgumentParser(description='Sweep v0.9 confidence once, then select balanced/strict operating points.')
    ap.add_argument('run_dir')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--thresholds', nargs='*', type=float, default=None)
    ap.add_argument('--match-iou', type=float, default=0.3)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (ROOT / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}
    thresholds = args.thresholds or [float(x) for x in cfg.get('sweep_thresholds', [.05, .10, .15, .20, .25, .30, .40, .50])]
    thresholds = sorted(set(thresholds))
    weights = Path(args.weights).expanduser().resolve() if args.weights else run / 'yolo_v09_runs' / 'phase2_curriculum' / 'weights' / 'best.pt'
    if not weights.exists():
        raise SystemExit(f'Missing weights: {weights}')

    rows = load_eval_rows(run)
    min_conf = max(0.001, min(thresholds))
    cache = predict_raw(rows, weights, min_conf=min_conf, nms_iou=float(cfg.get('iou_threshold', .5)))

    results = []
    print('Threshold  LocRecall@.3  E2ERecall@.3  Cls|Localized  NormalFPR')
    print('-' * 70)
    for threshold in thresholds:
        details = evaluate_cached(rows, cache, threshold=threshold, match_iou=args.match_iou)
        summary = summarize_details(details)
        row = {'threshold': threshold, **summary}
        results.append(row)
        print(
            f"{threshold:9.2f} {summary['localization_recall_iou_0_3']:12.1%} "
            f"{summary['end2end_recall_iou_0_3']:13.1%} "
            f"{summary['class_accuracy_given_localized']:14.1%} {summary['normal_fpr']:10.1%}"
        )

    target = float(cfg.get('normal_fpr_target', .05))
    strict_target = float(cfg.get('normal_fpr_strict_target', .02))
    balanced = select_threshold(results, target)
    strict = select_threshold(results, strict_target)
    payload = {
        'weights': str(weights),
        'normal_fpr_target': target,
        'normal_fpr_strict_target': strict_target,
        'balanced_recommendation': balanced,
        'strict_recommendation': strict,
        'sweep': results,
    }
    out = run / 'yolo_v09_confidence_sweep.json'
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    if balanced:
        print(
            f"[recommended balanced] conf={balanced['threshold']:.2f} "
            f"e2e={balanced['end2end_recall_iou_0_3']:.1%} fpr={balanced['normal_fpr']:.1%}"
        )
    else:
        print(f'[warning] No tested threshold met normal FPR <= {target:.1%}')
    if strict:
        print(
            f"[recommended strict]   conf={strict['threshold']:.2f} "
            f"e2e={strict['end2end_recall_iou_0_3']:.1%} fpr={strict['normal_fpr']:.1%}"
        )
    print('report=' + str(out))


if __name__ == '__main__':
    main()
