#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v09.yaml'
DEFAULT_OFFLINE_ARCH = ROOT / 'configs' / 'yolo11n.yaml'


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
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key not in seen:
            seen.add(key)
            out.append(candidate)
    return out


def _ultralytics_yolo11_architecture() -> Optional[Path]:
    try:
        import ultralytics
    except Exception:
        return None
    base = Path(ultralytics.__file__).resolve().parent
    for candidate in (base / 'cfg' / 'models' / '11' / 'yolo11.yaml', base / 'cfg' / 'models' / '11' / 'yolo11n.yaml'):
        if candidate.is_file():
            return candidate
    return None


def _ensure_offline_architecture(run: Path) -> Path:
    if DEFAULT_OFFLINE_ARCH.is_file():
        return DEFAULT_OFFLINE_ARCH
    package_arch = _ultralytics_yolo11_architecture()
    if package_arch is None:
        raise SystemExit(
            'No offline YOLO11 architecture is available. Provide --weights /path/to/yolo11n.pt '
            'or restore configs/yolo11n.yaml.'
        )
    dst = run / 'yolo_v09_offline' / 'yolo11n.yaml'
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(package_arch, dst)
    print(f'[offline] recovered YOLO11 architecture from {package_arch} -> {dst}', flush=True)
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


def resolve_initial_model(
    model_name: str,
    run: Path,
    *,
    explicit_weights: Optional[str],
    policy: str,
) -> tuple[str, str]:
    if explicit_weights:
        p = Path(explicit_weights).expanduser()
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        if not p.is_file():
            raise SystemExit(f'Explicit --weights file does not exist: {p}')
        return str(p), 'pretrained-local'

    for candidate in _candidate_weight_paths(model_name, run):
        if candidate.is_file():
            print(f'[model] using local pretrained checkpoint: {candidate.resolve()}', flush=True)
            return str(candidate.resolve()), 'pretrained-local'

    if policy == 'offline':
        arch = _ensure_offline_architecture(run)
        return str(arch), 'architecture-scratch-offline'
    if policy not in {'preferred', 'required'}:
        raise SystemExit(f'Unknown pretrained policy: {policy}. Use preferred, required, or offline.')
    print(f'[model] local {Path(model_name).name} not found; pretrained policy={policy}, allowing Ultralytics download attempt.', flush=True)
    return model_name, 'pretrained-download'


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f'Missing v0.9 training config: {path}. Use the complete v0.9 package.')
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def _make_model(YOLO: Any, source: str, mode: str, policy: str, run: Path) -> tuple[Any, str, str]:
    try:
        return YOLO(source), source, mode
    except Exception as exc:
        if mode != 'pretrained-download' or policy == 'required':
            raise
        arch = _ensure_offline_architecture(run)
        print(
            f'[warning] pretrained checkpoint download/load failed: {type(exc).__name__}: {exc}\n'
            f'[fallback] continuing from scratch with {arch}',
            flush=True,
        )
        return YOLO(str(arch)), str(arch), 'architecture-scratch-after-download-failure'


def _phase_kwargs(cfg: dict[str, Any], phase_name: str, epochs: int, data: Path, run: Path, device: str | None, scratch: bool) -> dict[str, Any]:
    common_keys = ['imgsz', 'batch', 'workers', 'patience', 'weight_decay', 'seed']
    out = {key: cfg[key] for key in common_keys if key in cfg}
    out.update(cfg.get(phase_name, {}) or {})
    out['epochs'] = int(epochs)
    out['data'] = str(data)
    out['project'] = str(run / 'yolo_v09_runs')
    out['name'] = 'phase1_base' if phase_name == 'phase1' else 'phase2_curriculum'
    out['exist_ok'] = True
    out['val'] = True
    if device is not None:
        out['device'] = device
    if scratch:
        # Avoid Ultralytics AMP self-check model downloads and font/plot downloads in true offline mode.
        out['amp'] = False
        out['plots'] = False
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Train v0.9 pretrained + hard-class curriculum YOLO baseline.')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--model', default=None)
    ap.add_argument('--weights', default=None, help='Explicit local pretrained .pt checkpoint.')
    ap.add_argument('--pretrained-policy', choices=['preferred', 'required', 'offline'], default=None)
    ap.add_argument('--epochs', type=int, default=None, help='Override total epochs; split using configured phase ratio.')
    ap.add_argument('--phase1-epochs', type=int, default=None)
    ap.add_argument('--phase2-epochs', type=int, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--enable-raytune', action='store_true')
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    cfg = _load_config(config_path)

    base_data = run / 'yolo_v09_dataset' / 'dataset_base.yaml'
    curriculum_data = run / 'yolo_v09_dataset' / 'dataset_curriculum.yaml'
    for path in (base_data, curriculum_data):
        if not path.exists():
            raise SystemExit(f'Missing {path}. Run export_yolo_v09_dataset.py first.')

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')

    integrations = _configure_integrations(args.enable_raytune)
    model_name = str(args.model or cfg.get('model', 'yolo11n.pt'))
    policy = str(args.pretrained_policy or cfg.get('pretrained_policy', 'preferred'))
    source, init_mode = resolve_initial_model(model_name, run, explicit_weights=args.weights, policy=policy)
    model, actual_source, init_mode = _make_model(YOLO, source, init_mode, policy, run)

    default_p1 = int(cfg.get('phase1_epochs', 70))
    default_p2 = int(cfg.get('phase2_epochs', 50))
    if args.epochs is not None:
        total = max(2, int(args.epochs))
        ratio = default_p1 / max(1, default_p1 + default_p2)
        p1_epochs = max(1, int(round(total * ratio)))
        p2_epochs = max(1, total - p1_epochs)
    else:
        p1_epochs, p2_epochs = default_p1, default_p2
    if args.phase1_epochs is not None:
        p1_epochs = max(1, args.phase1_epochs)
    if args.phase2_epochs is not None:
        p2_epochs = max(1, args.phase2_epochs)

    scratch = init_mode.startswith('architecture-scratch')
    phase1_cfg = _phase_kwargs(cfg, 'phase1', p1_epochs, base_data, run, args.device, scratch)
    print(f'[phase1] epochs={p1_epochs} data={base_data} init={init_mode}', flush=True)
    model.train(**phase1_cfg)
    phase1_dir = run / 'yolo_v09_runs' / 'phase1_base'
    phase1_best = phase1_dir / 'weights' / 'best.pt'
    if not phase1_best.exists():
        raise SystemExit(f'Phase-1 best weights missing: {phase1_best}')

    print(f'[phase2] loading phase-1 best weights: {phase1_best}', flush=True)
    phase2_model = YOLO(str(phase1_best))
    phase2_cfg = _phase_kwargs(cfg, 'phase2', p2_epochs, curriculum_data, run, args.device, False)
    phase2_model.train(**phase2_cfg)
    phase2_dir = run / 'yolo_v09_runs' / 'phase2_curriculum'
    phase2_best = phase2_dir / 'weights' / 'best.pt'
    if not phase2_best.exists():
        raise SystemExit(f'Phase-2 best weights missing: {phase2_best}')

    info = {
        'requested_model': model_name,
        'model_source': actual_source,
        'initialization_mode': init_mode,
        'pretrained_policy': policy,
        'integrations': integrations,
        'phase1': {'epochs': p1_epochs, 'data': str(base_data), 'best_weights': str(phase1_best.resolve()), 'config': phase1_cfg},
        'phase2': {'epochs': p2_epochs, 'data': str(curriculum_data), 'best_weights': str(phase2_best.resolve()), 'config': phase2_cfg},
        'final_best_weights': str(phase2_best.resolve()),
    }
    out = run / 'yolo_v09_training.json'
    out.write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))
    print('training_report=' + str(out))


if __name__ == '__main__':
    main()
