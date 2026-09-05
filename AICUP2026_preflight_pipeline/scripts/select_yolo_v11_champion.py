#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from yolo_eval_helper_v11 import breakdown, evaluate_cached, load_eval_rows, predict_raw, select_threshold, summarize_details

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v11.yaml'


def _metric(breakdown_map: dict[str, dict[str, Any]], key: str, field: str) -> float | None:
    row = breakdown_map.get(key)
    if not row or field not in row:
        return None
    return float(row[field])


def _score(metrics: dict[str, Any], weights: dict[str, float]) -> float:
    # Renormalize over metrics that actually exist in VAL. This matters for tiny smoke tests
    # and prevents a missing class from being interpreted as zero performance.
    numerator = 0.0
    denominator = 0.0
    for key, weight in weights.items():
        value = metrics.get(key)
        if value is None:
            continue
        w = float(weight)
        numerator += w * float(value)
        denominator += w
    return numerator / denominator if denominator > 0 else 0.0




def _ultralytics_map(weights_path: Path, data_yaml: Path, selection_cfg: dict[str, Any], cfg: dict[str, Any], device: str | None) -> tuple[float | None, float | None]:
    if not bool(selection_cfg.get('include_map50_95', True)):
        return None, None
    from ultralytics import YOLO
    model = YOLO(str(weights_path))
    kwargs: dict[str, Any] = {
        'data': str(data_yaml),
        'split': 'val',
        'imgsz': int(selection_cfg.get('map_imgsz', cfg.get('imgsz', 768))),
        'batch': int(selection_cfg.get('map_batch', cfg.get('batch', 8))),
        'plots': False,
        'verbose': False,
        'workers': int(cfg.get('workers', 4)),
        'project': str(data_yaml.parent.parent / 'yolo_v11_selection_validation'),
        'name': weights_path.parents[1].name,
        'exist_ok': True,
    }
    if device is not None:
        kwargs['device'] = device
    result = model.val(**kwargs)
    box = getattr(result, 'box', None)
    if box is None:
        return None, None
    return float(getattr(box, 'map50', 0.0)), float(getattr(box, 'map', 0.0))


def _calibrate_candidate(
    name: str,
    weights_path: Path,
    val_rows: list[dict[str, Any]],
    thresholds: list[float],
    nms_iou: float,
    match_iou: float,
    fpr_target: float,
    data_yaml: Path,
    selection_cfg: dict[str, Any],
    cfg: dict[str, Any],
    device: str | None,
) -> dict[str, Any]:
    if not weights_path.is_file():
        raise SystemExit(f'Candidate weights missing for {name}: {weights_path}')
    cache = predict_raw(val_rows, weights_path, min_conf=max(0.001, min(thresholds)), nms_iou=nms_iou)
    sweep: list[dict[str, Any]] = []
    details_by_threshold: dict[str, list[dict[str, Any]]] = {}
    for threshold in thresholds:
        details = evaluate_cached(val_rows, cache, threshold, match_iou)
        summary = summarize_details(details)
        sweep.append({'threshold': threshold, **summary})
        details_by_threshold[f'{threshold:.6f}'] = details
    selected = select_threshold(sweep, fpr_target)
    constraint_met = selected is not None
    if selected is None:
        selected = min(
            sweep,
            key=lambda r: (float(r['normal_fpr']), -float(r['end2end_recall_iou_0_3']), -float(r['localization_recall_iou_0_3'])),
        )
    threshold = float(selected['threshold'])
    details = details_by_threshold[f'{threshold:.6f}']
    by = breakdown(details)
    summary = summarize_details(details)
    map50, map50_95 = _ultralytics_map(weights_path, data_yaml, selection_cfg, cfg, device)
    metrics = {
        'overall_e2e': float(summary['end2end_recall_iou_0_3']),
        'overall_localization': float(summary['localization_recall_iou_0_3']),
        'fine_line_e2e': _metric(by, 'fine_line_classes', 'end2end_recall_iou_0_3'),
        'finger_localization': _metric(by, 'class:finger_failure', 'localization_recall_iou_0_3'),
        'finger_e2e': _metric(by, 'class:finger_failure', 'end2end_recall_iou_0_3'),
        'snail_e2e': _metric(by, 'class:snail_trail', 'end2end_recall_iou_0_3'),
        'snail_cls_localized': _metric(by, 'class:snail_trail', 'class_accuracy_given_localized'),
        'map50': map50,
        'map50_95': map50_95,
        'mean_iou': float(summary['mean_best_iou_any_class']),
        'normal_fpr': float(summary['normal_fpr']),
        'normal_specificity': 1.0 - float(summary['normal_fpr']),
    }
    return {
        'candidate': name,
        'weights': str(weights_path.resolve()),
        'selected_threshold': threshold,
        'fpr_constraint_met': constraint_met,
        'metrics': metrics,
        'threshold_sweep': sweep,
        'breakdown_at_selected_threshold': by,
    }


def choose_champion(candidate_records: list[dict[str, Any]], selection_cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    score_weights = {str(k): float(v) for k, v in (selection_cfg.get('score_weights', {}) or {}).items()}
    max_regression = float(selection_cfg.get('max_overall_e2e_regression_pp', 1.5)) / 100.0
    compliant = [c for c in candidate_records if c['fpr_constraint_met']]
    pool = compliant or list(candidate_records)
    best_overall = max(float(c['metrics']['overall_e2e']) for c in pool)
    eligible: list[dict[str, Any]] = []
    for c in candidate_records:
        c['selection_score'] = _score(c['metrics'], score_weights)
        c['overall_e2e_gap_from_best'] = float(c['metrics']['overall_e2e']) - best_overall
        c['overall_regression_constraint_met'] = float(c['metrics']['overall_e2e']) >= best_overall - max_regression
        c['eligible'] = (c['fpr_constraint_met'] if compliant else True) and c['overall_regression_constraint_met']
        if c['eligible']:
            eligible.append(c)
    if not eligible:
        eligible = pool
        for c in eligible:
            c['eligible'] = True
    tie_order = [str(x) for x in (selection_cfg.get('tie_break_order', ['overall_e2e', 'normal_specificity', 'mean_iou']) or [])]
    def rank_key(c: dict[str, Any]) -> tuple[float, ...]:
        values = [float(c['selection_score'])]
        for key in tie_order:
            value = c['metrics'].get(key)
            values.append(float(value) if value is not None else -1.0)
        return tuple(values)
    champion = max(eligible, key=rank_key)
    return champion, candidate_records


def main() -> None:
    ap = argparse.ArgumentParser(description='Select the v1.1 champion among Phase-2 and failure-specific specialists using VAL only.')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--thresholds', nargs='*', type=float, default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    cfg_path = Path(args.config).expanduser()
    cfg_path = cfg_path if cfg_path.is_absolute() else (ROOT / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}
    selection_cfg = cfg.get('model_selection', {}) or {}
    thresholds = sorted(set(args.thresholds or [float(x) for x in cfg.get('sweep_thresholds', [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])]))
    fpr_target = float(selection_cfg.get('normal_fpr_target', cfg.get('normal_fpr_target', 0.05)))
    match_iou = float(selection_cfg.get('match_iou', 0.30))
    nms_iou = float(cfg.get('iou_threshold', 0.50))

    try:
        from ultralytics.utils import SETTINGS
        SETTINGS['raytune'] = False
    except Exception:
        pass

    training_path = run / 'yolo_v11_training.json'
    if not training_path.exists():
        raise SystemExit(f'Missing {training_path}. Run train_yolo_v11.py first.')
    training = json.loads(training_path.read_text(encoding='utf-8'))
    candidates = {k: Path(v).expanduser().resolve() for k, v in (training.get('candidate_weights', {}) or {}).items()}
    required = {'phase2_curriculum', 'phase3_finger_localization', 'phase3_snail_classification'}
    if not required.issubset(candidates):
        raise SystemExit(f'Training report must contain candidates: {sorted(required)}')

    all_rows = load_eval_rows(run)
    val_rows = [r for r in all_rows if r.get('evaluation_split') == 'val']
    data_yaml = run / 'yolo_v11_dataset' / 'dataset_base.yaml'
    if not val_rows:
        raise SystemExit('No VAL rows available. Adaptive selection never uses UNSEEN rows.')

    records: list[dict[str, Any]] = []
    print('v1.1 adaptive candidate calibration (VAL only; UNSEEN is not used for selection)')
    for name in ('phase2_curriculum', 'phase3_finger_localization', 'phase3_snail_classification'):
        rec = _calibrate_candidate(name, candidates[name], val_rows, thresholds, nms_iou, match_iou, fpr_target, data_yaml, selection_cfg, cfg, args.device)
        records.append(rec)
        m = rec['metrics']
        def fpct(value: float | None) -> str:
            return 'n/a' if value is None else f'{value:.1%}'
        print(
            f"{name:30s} conf={rec['selected_threshold']:.2f} "
            f"E2E={m['overall_e2e']:.1%} FPR={m['normal_fpr']:.1%} "
            f"fingerLoc={fpct(m['finger_localization'])} snailCls|Loc={fpct(m['snail_cls_localized'])} "
            f"mAP50-95={fpct(m['map50_95'])} IoU={m['mean_iou']:.3f}"
        )

    champion, records = choose_champion(records, selection_cfg)
    champion_dir = run / 'yolo_v11_runs' / 'champion' / 'weights'
    champion_dir.mkdir(parents=True, exist_ok=True)
    champion_path = champion_dir / 'best.pt'
    shutil.copy2(champion['weights'], champion_path)

    payload = {
        'selection_scope': 'val_only',
        'unseen_used_for_selection': False,
        'normal_fpr_target': fpr_target,
        'selection_config': selection_cfg,
        'candidates': records,
        'champion': {
            'candidate': champion['candidate'],
            'source_weights': champion['weights'],
            'champion_weights': str(champion_path.resolve()),
            'selection_threshold': champion['selected_threshold'],
            'selection_score': champion['selection_score'],
            'metrics': champion['metrics'],
        },
    }
    report_path = run / 'yolo_v11_model_selection.json'
    report_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')

    training['final_best_weights'] = str(champion_path.resolve())
    training['final_selection_pending'] = False
    training['champion_candidate'] = champion['candidate']
    training['model_selection_report'] = str(report_path.resolve())
    training_path.write_text(json.dumps(training, indent=2), encoding='utf-8')

    print(
        f"[champion] {champion['candidate']} score={champion['selection_score']:.4f} "
        f"conf={champion['selected_threshold']:.2f} E2E={champion['metrics']['overall_e2e']:.1%} "
        f"FPR={champion['metrics']['normal_fpr']:.1%}"
    )
    print('champion_weights=' + str(champion_path))
    print('selection_report=' + str(report_path))


if __name__ == '__main__':
    main()
