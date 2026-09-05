#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v12.yaml'
DEFAULT_OFFLINE_ARCH = ROOT / 'configs' / 'yolo11n.yaml'

from yolo_v12_common import CLASSES, iou, read_jsonl


def _candidate_weight_paths(model_name: str, run: Path) -> list[Path]:
    p = Path(model_name).expanduser()
    if p.is_absolute():
        return [p]
    env_dir = os.environ.get('YOLO_WEIGHTS_DIR')
    candidates = [Path.cwd() / p, ROOT / p, ROOT / 'weights' / p.name, run / 'weights' / p.name]
    if env_dir:
        candidates.insert(0, Path(env_dir).expanduser() / p.name)
    out: list[Path] = []
    seen: set[str] = set()
    for c in candidates:
        key = str(c.resolve(strict=False))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _ultralytics_yolo11_architecture() -> Optional[Path]:
    try:
        import ultralytics
    except Exception:
        return None
    base = Path(ultralytics.__file__).resolve().parent
    for c in (base / 'cfg' / 'models' / '11' / 'yolo11.yaml', base / 'cfg' / 'models' / '11' / 'yolo11n.yaml'):
        if c.is_file():
            return c
    return None


def _ensure_offline_architecture(run: Path) -> Path:
    if DEFAULT_OFFLINE_ARCH.is_file():
        return DEFAULT_OFFLINE_ARCH
    arch = _ultralytics_yolo11_architecture()
    if arch is None:
        raise SystemExit('No offline YOLO11 architecture is available. Provide --weights or restore configs/yolo11n.yaml.')
    dst = run / 'yolo_v12_offline' / 'yolo11n.yaml'
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(arch, dst)
    print(f'[offline] recovered YOLO11 architecture from {arch} -> {dst}', flush=True)
    return dst


def _set_raytune_enabled(settings: Any, enabled: bool) -> bool | None:
    try:
        previous = settings.get('raytune')
    except Exception:
        previous = None
    settings['raytune'] = bool(enabled)
    return previous


def _install_numpy_bool8_compat() -> bool:
    import numpy as np
    if hasattr(np, 'bool8'):
        return False
    setattr(np, 'bool8', np.bool_)
    return True


def _configure_integrations(enable_raytune: bool) -> dict[str, Any]:
    from ultralytics.utils import SETTINGS
    previous = _set_raytune_enabled(SETTINGS, enable_raytune)
    shim = False
    if enable_raytune:
        shim = _install_numpy_bool8_compat()
        print('[compat] Ray Tune enabled; NumPy bool8 compatibility checked.', flush=True)
    else:
        print(f'[compat] Ray Tune disabled (previous={previous!r}).', flush=True)
    return {'raytune_enabled': enable_raytune, 'raytune_previous_setting': previous, 'numpy_bool8_shim': shim}


def resolve_initial_model(model_name: str, run: Path, *, explicit_weights: Optional[str], policy: str) -> tuple[str, str]:
    if explicit_weights:
        p = Path(explicit_weights).expanduser()
        p = p if p.is_absolute() else (ROOT / p).resolve()
        if not p.is_file():
            raise SystemExit(f'Explicit --weights file does not exist: {p}')
        return str(p), 'pretrained-local'
    for c in _candidate_weight_paths(model_name, run):
        if c.is_file():
            print(f'[model] using local pretrained checkpoint: {c.resolve()}', flush=True)
            return str(c.resolve()), 'pretrained-local'
    if policy == 'offline':
        return str(_ensure_offline_architecture(run)), 'architecture-scratch-offline'
    if policy not in {'preferred', 'required'}:
        raise SystemExit(f'Unknown pretrained policy: {policy}')
    print(f'[model] local {Path(model_name).name} not found; pretrained policy={policy}, allowing Ultralytics download attempt.', flush=True)
    return model_name, 'pretrained-download'


def _make_model(YOLO: Any, source: str, mode: str, policy: str, run: Path) -> tuple[Any, str, str]:
    try:
        return YOLO(source), source, mode
    except Exception as exc:
        if mode != 'pretrained-download' or policy == 'required':
            raise
        arch = _ensure_offline_architecture(run)
        print(f'[warning] pretrained download/load failed: {type(exc).__name__}: {exc}\n[fallback] scratch with {arch}', flush=True)
        return YOLO(str(arch)), str(arch), 'architecture-scratch-after-download-failure'


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f'Missing v1.2 training config: {path}')
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def _phase_kwargs(cfg: dict[str, Any], phase_name: str, epochs: int, data: Path, run: Path, device: str | None, scratch: bool) -> dict[str, Any]:
    common = ['imgsz', 'batch', 'workers', 'patience', 'weight_decay', 'seed']
    out = {k: cfg[k] for k in common if k in cfg}
    out.update(cfg.get(phase_name, {}) or {})
    out.update({'epochs': int(epochs), 'data': str(data), 'project': str(run / 'yolo_v12_runs'), 'exist_ok': True, 'val': True})
    out['name'] = {
        'phase1': 'phase1_base',
        'phase2': 'phase2_curriculum',
        'phase3_finger': 'phase3_finger_localization',
        'phase3_snail': 'phase3_snail_classification',
    }[phase_name]
    if device is not None:
        out['device'] = device
    if scratch:
        out['amp'] = False
        out['plots'] = False
    return out


def _prediction_rows(result: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if result.boxes is None:
        return out
    for xy, cf, cl in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
        cid = int(cl)
        if 0 <= cid < len(CLASSES):
            out.append({'bbox': [float(x) for x in xy], 'confidence': float(cf), 'type': CLASSES[cid]})
    return out


def _clear_mined(images: Path, labels: Path, prefix: str) -> None:
    for p in images.glob(prefix + '*'):
        p.unlink()
    for p in labels.glob(prefix + '*'):
        p.unlink()


def _copy_mined(row: dict[str, Any], images: Path, labels: Path, prefix: str, idx: int, extra: int) -> int:
    src_img = Path(row['image_path'])
    src_lab = Path(row['label_path'])
    count = 0
    for rix in range(extra):
        stem = f'{prefix}{idx:05d}_r{rix}_{src_img.stem}'
        shutil.copy2(src_img, images / (stem + src_img.suffix))
        shutil.copy2(src_lab, labels / (stem + '.txt'))
        count += 1
    return count


def mine_failure_specific(YOLO: Any, weights: Path, run: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    mining = cfg.get('failure_mining', {}) or {}
    if not bool(mining.get('enabled', True)):
        return {'enabled': False, 'finger': {'mined': 0, 'extra_images': 0}, 'snail': {'mined': 0, 'extra_images': 0}}

    root = run / 'yolo_v12_dataset'
    min_conf = float(mining.get('min_prediction_conf', 0.03))
    match_iou = float(mining.get('match_iou', 0.30))
    nms_iou = float(cfg.get('iou_threshold', 0.50))
    model = YOLO(str(weights))

    # Finger branch: only localization quality drives replay.
    finger_cfg = mining.get('finger', {}) or {}
    finger_candidates = read_jsonl(root / 'finger_localization_candidates.jsonl')
    f_images = root / 'finger_localization' / 'images' / 'train'
    f_labels = root / 'finger_localization' / 'labels' / 'train'
    _clear_mined(f_images, f_labels, 'mined_finger_')
    hard_iou = float(finger_cfg.get('hard_iou', 0.50))
    finger_extra = max(1, int(finger_cfg.get('hard_extra_repeat', 4)))
    finger_details: list[dict[str, Any]] = []
    finger_extra_images = 0
    for idx, row in enumerate(finger_candidates):
        result = model.predict(source=row['image_path'], conf=min_conf, iou=nms_iou, imgsz=int(cfg.get('imgsz', 768)), verbose=False)[0]
        preds = _prediction_rows(result)
        gt = [float(x) for x in row['bbox_xyxy']]
        scored = [(iou(p['bbox'], gt), p) for p in preds]
        best_iou, best_pred = max(scored, default=(0.0, None), key=lambda x: x[0])
        hard = best_iou < hard_iou
        detail = {**row, 'best_iou_any_class': best_iou, 'localized_predicted_type': best_pred['type'] if best_iou >= match_iou and best_pred else None, 'hard': hard, 'reason': 'low_localization_iou' if hard else 'ok'}
        if hard:
            finger_extra_images += _copy_mined(row, f_images, f_labels, 'mined_finger_', idx, finger_extra)
        finger_details.append(detail)

    # Snail branch: mine localized class confusions and low-confidence snail decisions, not generic misses.
    snail_cfg = mining.get('snail', {}) or {}
    snail_candidates = read_jsonl(root / 'snail_classification_candidates.jsonl')
    s_images = root / 'snail_classification' / 'images' / 'train'
    s_labels = root / 'snail_classification' / 'labels' / 'train'
    _clear_mined(s_images, s_labels, 'mined_snail_')
    min_correct = float(snail_cfg.get('min_correct_conf', 0.60))
    snail_extra = max(1, int(snail_cfg.get('hard_extra_repeat', 4)))
    include_misses = bool(snail_cfg.get('include_localization_misses', False))
    snail_details: list[dict[str, Any]] = []
    snail_extra_images = 0
    for idx, row in enumerate(snail_candidates):
        result = model.predict(source=row['image_path'], conf=min_conf, iou=nms_iou, imgsz=int(cfg.get('imgsz', 768)), verbose=False)[0]
        preds = _prediction_rows(result)
        gt = [float(x) for x in row['bbox_xyxy']]
        scored = [(iou(p['bbox'], gt), p) for p in preds]
        best_iou, best_pred = max(scored, default=(0.0, None), key=lambda x: x[0])
        localized = best_iou >= match_iou
        predicted = best_pred['type'] if localized and best_pred else None
        correct_conf = max([p['confidence'] for s, p in scored if s >= match_iou and p['type'] == row['defect_type']], default=0.0)
        dtype = str(row['defect_type'])
        confusion = localized and predicted != dtype and ('snail_trail' in {dtype, str(predicted)})
        low_snail_conf = dtype == 'snail_trail' and localized and correct_conf < min_correct
        miss = not localized
        hard = confusion or low_snail_conf or (include_misses and dtype == 'snail_trail' and miss)
        if confusion:
            reason = 'snail_class_confusion'
        elif low_snail_conf:
            reason = 'low_snail_confidence'
        elif hard and miss:
            reason = 'snail_localization_miss'
        else:
            reason = 'ok'
        detail = {**row, 'best_iou_any_class': best_iou, 'localized_predicted_type': predicted, 'correct_confidence': correct_conf, 'hard': hard, 'reason': reason}
        if hard:
            snail_extra_images += _copy_mined(row, s_images, s_labels, 'mined_snail_', idx, snail_extra)
        snail_details.append(detail)

    report = {
        'enabled': True,
        'phase2_weights': str(weights.resolve()),
        'settings': mining,
        'finger': {
            'candidate_count': len(finger_candidates),
            'mined': sum(bool(x['hard']) for x in finger_details),
            'extra_repeat': finger_extra,
            'extra_images': finger_extra_images,
            'details': finger_details,
        },
        'snail': {
            'candidate_count': len(snail_candidates),
            'mined': sum(bool(x['hard']) for x in snail_details),
            'extra_repeat': snail_extra,
            'extra_images': snail_extra_images,
            'details': snail_details,
        },
    }
    out = run / 'yolo_v12_failure_mining.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(
        f"[mining:finger] candidates={len(finger_candidates)} mined={report['finger']['mined']} extra_images={finger_extra_images}\n"
        f"[mining:snail]  candidates={len(snail_candidates)} mined={report['snail']['mined']} extra_images={snail_extra_images}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description='Train v1.2 YOLO: base -> robust curriculum -> independent finger/snail specialist branches.')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--model', default=None)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--pretrained-policy', choices=['preferred', 'required', 'offline'], default=None)
    ap.add_argument('--epochs', type=int, default=None, help='Scale all four phases proportionally to this total epoch budget.')
    ap.add_argument('--phase1-epochs', type=int, default=None)
    ap.add_argument('--phase2-epochs', type=int, default=None)
    ap.add_argument('--phase3-finger-epochs', type=int, default=None)
    ap.add_argument('--phase3-snail-epochs', type=int, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--enable-raytune', action='store_true')
    ap.add_argument('--skip-failure-mining', action='store_true')
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser()
    config_path = config_path if config_path.is_absolute() else (ROOT / config_path).resolve()
    cfg = _load_config(config_path)
    data_root = run / 'yolo_v12_dataset'
    data_paths = {
        'base': data_root / 'dataset_base.yaml',
        'curriculum': data_root / 'dataset_curriculum.yaml',
        'finger_localization': data_root / 'dataset_finger_localization.yaml',
        'snail_classification': data_root / 'dataset_snail_classification.yaml',
    }
    for p in data_paths.values():
        if not p.exists():
            raise SystemExit(f'Missing {p}. Run export_yolo_v12_dataset.py first.')

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')

    integrations = _configure_integrations(args.enable_raytune)
    model_name = str(args.model or cfg.get('model', 'yolo11n.pt'))
    policy = str(args.pretrained_policy or cfg.get('pretrained_policy', 'preferred'))
    source, init_mode = resolve_initial_model(model_name, run, explicit_weights=args.weights, policy=policy)
    model, actual_source, init_mode = _make_model(YOLO, source, init_mode, policy, run)

    defaults = [
        int(cfg.get('phase1_epochs', 70)),
        int(cfg.get('phase2_epochs', 50)),
        int(cfg.get('phase3_finger_epochs', 20)),
        int(cfg.get('phase3_snail_epochs', 20)),
    ]
    if args.epochs is not None:
        total = max(4, int(args.epochs))
        denom = sum(defaults)
        p1 = max(1, round(total * defaults[0] / denom))
        p2 = max(1, round(total * defaults[1] / denom))
        pf = max(1, round(total * defaults[2] / denom))
        ps = max(1, total - p1 - p2 - pf)
    else:
        p1, p2, pf, ps = defaults
    if args.phase1_epochs is not None:
        p1 = max(1, args.phase1_epochs)
    if args.phase2_epochs is not None:
        p2 = max(1, args.phase2_epochs)
    if args.phase3_finger_epochs is not None:
        pf = max(1, args.phase3_finger_epochs)
    if args.phase3_snail_epochs is not None:
        ps = max(1, args.phase3_snail_epochs)

    scratch = init_mode.startswith('architecture-scratch')
    c1 = _phase_kwargs(cfg, 'phase1', p1, data_paths['base'], run, args.device, scratch)
    print(f'[phase1] epochs={p1} init={init_mode}', flush=True)
    model.train(**c1)
    b1 = run / 'yolo_v12_runs' / 'phase1_base' / 'weights' / 'best.pt'
    if not b1.exists():
        raise SystemExit(f'Phase-1 best weights missing: {b1}')

    m2 = YOLO(str(b1))
    c2 = _phase_kwargs(cfg, 'phase2', p2, data_paths['curriculum'], run, args.device, False)
    print(f'[phase2] epochs={p2} loading={b1}', flush=True)
    m2.train(**c2)
    b2 = run / 'yolo_v12_runs' / 'phase2_curriculum' / 'weights' / 'best.pt'
    if not b2.exists():
        raise SystemExit(f'Phase-2 best weights missing: {b2}')

    if args.skip_failure_mining:
        for phase, prefix in (('finger_localization', 'mined_finger_'), ('snail_classification', 'mined_snail_')):
            _clear_mined(data_root / phase / 'images' / 'train', data_root / phase / 'labels' / 'train', prefix)
        mining_report = {'enabled': False, 'skipped_by_cli': True, 'finger': {'mined': 0, 'extra_images': 0}, 'snail': {'mined': 0, 'extra_images': 0}}
    else:
        mining_report = mine_failure_specific(YOLO, b2, run, cfg)

    # Independent branch A from the exact same Phase-2 checkpoint.
    mf = YOLO(str(b2))
    cf = _phase_kwargs(cfg, 'phase3_finger', pf, data_paths['finger_localization'], run, args.device, False)
    print(f"[phase3:finger] epochs={pf} loading={b2} mined_extra={mining_report.get('finger', {}).get('extra_images', 0)}", flush=True)
    mf.train(**cf)
    bf = run / 'yolo_v12_runs' / 'phase3_finger_localization' / 'weights' / 'best.pt'
    if not bf.exists():
        raise SystemExit(f'Finger-specialist best weights missing: {bf}')

    # Independent branch B from Phase-2; it is not initialized from the finger branch.
    ms = YOLO(str(b2))
    cs = _phase_kwargs(cfg, 'phase3_snail', ps, data_paths['snail_classification'], run, args.device, False)
    print(f"[phase3:snail] epochs={ps} loading={b2} mined_extra={mining_report.get('snail', {}).get('extra_images', 0)}", flush=True)
    ms.train(**cs)
    bs = run / 'yolo_v12_runs' / 'phase3_snail_classification' / 'weights' / 'best.pt'
    if not bs.exists():
        raise SystemExit(f'Snail-specialist best weights missing: {bs}')

    info = {
        'requested_model': model_name,
        'model_source': actual_source,
        'initialization_mode': init_mode,
        'pretrained_policy': policy,
        'integrations': integrations,
        'phase1': {'epochs': p1, 'data': str(data_paths['base']), 'best_weights': str(b1.resolve()), 'config': c1},
        'phase2': {'epochs': p2, 'data': str(data_paths['curriculum']), 'best_weights': str(b2.resolve()), 'config': c2},
        'failure_mining': mining_report,
        'phase3_finger': {'epochs': pf, 'data': str(data_paths['finger_localization']), 'best_weights': str(bf.resolve()), 'config': cf},
        'phase3_snail': {'epochs': ps, 'data': str(data_paths['snail_classification']), 'best_weights': str(bs.resolve()), 'config': cs},
        'candidate_weights': {
            'phase2_curriculum': str(b2.resolve()),
            'phase3_finger_localization': str(bf.resolve()),
            'phase3_snail_classification': str(bs.resolve()),
        },
        'final_best_weights': None,
        'final_selection_pending': True,
    }
    out = run / 'yolo_v12_training.json'
    out.write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))
    print('training_report=' + str(out))
    print('[next] run select_yolo_v12_champion.py to choose the final model using VAL only.', flush=True)


if __name__ == '__main__':
    main()
