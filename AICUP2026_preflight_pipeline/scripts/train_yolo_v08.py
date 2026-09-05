#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v08.yaml'
DEFAULT_OFFLINE_ARCH = ROOT / 'configs' / 'yolo11n.yaml'


def _candidate_weight_paths(model_name: str, run: Path) -> list[Path]:
    """Return deterministic local locations to search before Ultralytics can download."""
    p = Path(model_name).expanduser()
    if p.is_absolute():
        return [p]
    env_dir = os.environ.get('YOLO_WEIGHTS_DIR')
    candidates = [
        Path.cwd() / p,
        ROOT / p,
        ROOT / 'weights' / p.name,
        run / 'weights' / p.name,
    ]
    if env_dir:
        candidates.insert(0, Path(env_dir).expanduser() / p.name)
    # Preserve order while removing duplicates.
    out: list[Path] = []
    seen: set[str] = set()
    for c in candidates:
        key = str(c.resolve(strict=False))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _ultralytics_yolo11_architecture() -> Optional[Path]:
    """Locate the YOLO11 architecture bundled with the installed Ultralytics package.

    This is intentionally filesystem-only after import and never downloads model weights.
    """
    try:
        import ultralytics
    except Exception:
        return None
    base = Path(ultralytics.__file__).resolve().parent
    candidates = [
        base / 'cfg' / 'models' / '11' / 'yolo11.yaml',
        base / 'cfg' / 'models' / '11' / 'yolo11n.yaml',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _ensure_offline_yolo11n_architecture(run: Path) -> Path:
    """Return an offline-safe YOLO11n architecture path.

    Preference order:
      1) project-vendored configs/yolo11n.yaml
      2) architecture YAML bundled in the installed ultralytics package, copied
         to the run directory with an ``n`` filename so model scaling is explicit.
    """
    if DEFAULT_OFFLINE_ARCH.is_file():
        return DEFAULT_OFFLINE_ARCH

    package_arch = _ultralytics_yolo11_architecture()
    if package_arch is None:
        raise SystemExit(
            'Offline YOLO11 architecture could not be found.\n'
            f'Checked project file: {DEFAULT_OFFLINE_ARCH}\n'
            'The installed ultralytics package also did not expose cfg/models/11/yolo11.yaml.\n'
            'Fix options:\n'
            '  1) use the complete v0.8.4 package, or\n'
            '  2) pass --weights /path/to/yolo11n.pt, or\n'
            '  3) restore configs/yolo11n.yaml.'
        )

    fallback_dir = run / 'yolo_v08_offline'
    fallback_dir.mkdir(parents=True, exist_ok=True)
    fallback = fallback_dir / 'yolo11n.yaml'
    shutil.copy2(package_arch, fallback)
    print(
        f'[offline] Project architecture file is missing: {DEFAULT_OFFLINE_ARCH}\n'
        f'[offline] Recovered architecture from installed Ultralytics: {package_arch}\n'
        f'[offline] Local copy created: {fallback}',
        flush=True,
    )
    return fallback


def _offline_architecture_for(model_name: str, run: Path) -> Path:
    """Map a missing pretrained checkpoint to an offline architecture."""
    name = Path(model_name).name.lower()
    if name in {'yolo11n.pt', 'yolo11n.yaml'}:
        return _ensure_offline_yolo11n_architecture(run)
    # For other YOLO11 scales, prefer the architecture alias shipped by
    # Ultralytics. No .pt asset is requested, so no weight download is needed.
    if name.startswith('yolo11') and name.endswith('.pt'):
        return Path(Path(model_name).stem + '.yaml')
    if name.endswith('.pt'):
        return Path(Path(model_name).stem + '.yaml')
    return Path(model_name)


def resolve_model_source(
    model_name: str,
    run: Path,
    *,
    explicit_weights: Optional[str] = None,
    allow_download: bool = False,
) -> Tuple[str, str]:
    """Resolve model initialization without accidentally requiring the internet.

    Returns (model_source, initialization_mode).
    """
    if explicit_weights:
        p = Path(explicit_weights).expanduser()
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        if not p.is_file():
            raise SystemExit(
                f'Explicit --weights file does not exist: {p}\n'
                'Copy the checkpoint to the machine first, or omit --weights to use the offline YOLO11n architecture.'
            )
        return str(p), 'pretrained-local'

    requested = str(model_name)
    suffix = Path(requested).suffix.lower()
    if suffix == '.pt':
        for candidate in _candidate_weight_paths(requested, run):
            if candidate.is_file():
                resolved = str(candidate.resolve())
                print(f'[model] Using local pretrained checkpoint: {resolved}', flush=True)
                return resolved, 'pretrained-local'
        if allow_download:
            print(
                f'[model] Local checkpoint {Path(requested).name} not found; --allow-download enabled, '
                'so Ultralytics may download it.',
                flush=True,
            )
            return requested, 'pretrained-download'

        arch = _offline_architecture_for(requested, run)
        if arch.is_absolute() and not arch.exists():
            raise SystemExit(f'Offline YOLO architecture file is missing: {arch}')
        print(
            f'[offline] Local pretrained checkpoint {Path(requested).name} was not found.\n'
            f'[offline] Falling back to architecture-only initialization: {arch}\n'
            '[offline] Training will start from scratch. For pretrained training, copy yolo11n.pt locally and '
            'pass --weights /path/to/yolo11n.pt (recommended), or use --allow-download when internet access is available.',
            flush=True,
        )
        return str(arch), 'architecture-scratch'

    # YAML or another explicit local model specification. Prefer project-relative files.
    p = Path(requested).expanduser()
    if not p.is_absolute() and (ROOT / p).exists():
        p = (ROOT / p).resolve()
    return str(p), 'architecture-scratch' if str(p).lower().endswith(('.yaml', '.yml')) else 'explicit-model'



def _default_yolo_config() -> dict:
    """Built-in v0.8 YOLO training defaults used when configs/yolo.v08.yaml is missing.

    This makes the trainer robust when users copy only the updated scripts into an
    older v0.8.2 tree. Values mirror the packaged configs/yolo.v08.yaml.
    """
    return {
        'model': 'yolo11n.pt',
        'allow_model_download': False,
        'model_fallback': 'configs/yolo11n.yaml',
        'epochs': 120,
        'imgsz': 768,
        'batch': 8,
        'workers': 4,
        'patience': 25,
        'optimizer': 'auto',
        'lr0': 0.01,
        'weight_decay': 0.0005,
        'close_mosaic': 10,
        'seed': 42,
        'hsv_h': 0.01,
        'hsv_s': 0.15,
        'hsv_v': 0.20,
        'degrees': 2.0,
        'translate': 0.05,
        'scale': 0.20,
        'shear': 0.0,
        'perspective': 0.0002,
        'fliplr': 0.5,
        'flipud': 0.0,
        'mosaic': 0.5,
        'mixup': 0.05,
        'copy_paste': 0.0,
        'confidence_threshold': 0.25,
        'iou_threshold': 0.50,
        'normal_fpr_target': 0.05,
    }


def _load_train_config(config_path: Path) -> dict:
    """Load training config, or fall back to built-in defaults if the file is absent."""
    if config_path.is_file():
        return yaml.safe_load(config_path.read_text(encoding='utf-8')) or {}
    defaults = _default_yolo_config()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        config_path.write_text(yaml.safe_dump(defaults, sort_keys=False, allow_unicode=True), encoding='utf-8')
        print(f'[config] Training config was missing; wrote default config to: {config_path}', flush=True)
    except Exception as exc:
        print(
            f'[config] Training config was missing and could not be written to {config_path}: {exc}\n'
            '[config] Continuing with built-in defaults.',
            flush=True,
        )
    return defaults



def _set_raytune_enabled(settings: Any, enabled: bool) -> bool | None:
    """Set Ultralytics Ray Tune integration state and return the previous value.

    Ultralytics imports its Ray Tune callback when a Trainer is constructed.  Ray
    Tune is not required for this baseline, so the safe default is disabled.
    """
    previous = None
    try:
        previous = settings.get('raytune')
    except Exception:
        try:
            previous = settings['raytune']
        except Exception:
            previous = None
    settings['raytune'] = bool(enabled)
    return previous


def _install_numpy_bool8_compat() -> bool:
    """Restore the legacy ``np.bool8`` alias only when Ray Tune is explicitly enabled.

    NumPy 2.x removed ``np.bool8`` while older Ray releases still reference it.
    ``np.bool_`` is the equivalent scalar type.  Returns True when a shim was added.
    """
    import numpy as np

    if hasattr(np, 'bool8'):
        return False
    setattr(np, 'bool8', np.bool_)
    return True


def _configure_ultralytics_integrations(enable_raytune: bool) -> dict:
    """Configure optional Ultralytics integrations before Trainer construction."""
    from ultralytics.utils import SETTINGS

    previous = _set_raytune_enabled(SETTINGS, enable_raytune)
    numpy_bool8_shim = False
    if enable_raytune:
        numpy_bool8_shim = _install_numpy_bool8_compat()
        print(
            '[compat] Ray Tune explicitly enabled. '
            + ('Installed NumPy np.bool8 compatibility alias.' if numpy_bool8_shim else 'NumPy np.bool8 is already available.'),
            flush=True,
        )
    else:
        print(
            f'[compat] Ultralytics Ray Tune integration disabled for this training process '
            f'(previous setting={previous!r}).',
            flush=True,
        )
    return {
        'raytune_enabled': bool(enable_raytune),
        'raytune_previous_setting': previous,
        'numpy_bool8_shim': numpy_bool8_shim,
    }

def main() -> None:
    ap = argparse.ArgumentParser(description='Train v0.8 YOLO11 robustness baseline (offline-safe).')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--model', default=None, help='Model alias/checkpoint from config, e.g. yolo11n.pt.')
    ap.add_argument('--weights', default=None, help='Explicit LOCAL .pt checkpoint. Overrides --model and never downloads.')
    ap.add_argument('--allow-download', action='store_true', help='Allow Ultralytics to download a missing .pt checkpoint.')
    ap.add_argument('--enable-raytune', action='store_true', help='Enable optional Ray Tune callbacks. Disabled by default to avoid unnecessary Ray/NumPy compatibility issues.')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    cfg = _load_train_config(config_path)

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')

    integration_info = _configure_ultralytics_integrations(args.enable_raytune)

    data = run / 'yolo_v08_dataset' / 'dataset.yaml'
    if not data.exists():
        raise SystemExit(f'Missing {data}. Run export_yolo_v08_dataset.py first.')

    model_name = args.model or cfg.pop('model', 'yolo11n.pt')
    allow_download = bool(args.allow_download or cfg.pop('allow_model_download', False))
    model_source, init_mode = resolve_model_source(
        str(model_name), run, explicit_weights=args.weights, allow_download=allow_download
    )

    cfg['epochs'] = args.epochs or int(cfg.get('epochs', 120))
    cfg.pop('model_fallback', None)
    cfg.pop('confidence_threshold', None)
    cfg.pop('iou_threshold', None)
    cfg.pop('normal_fpr_target', None)
    cfg['data'] = str(data)
    cfg['project'] = str(run / 'yolo_v08_runs')
    cfg['name'] = 'robust_detector'
    cfg['exist_ok'] = True
    if args.device is not None:
        cfg['device'] = args.device

    model = YOLO(model_source)
    model.train(**cfg)

    save_dir = run / 'yolo_v08_runs' / 'robust_detector'
    best = save_dir / 'weights' / 'best.pt'
    info = {
        'requested_model': str(model_name),
        'model_source': model_source,
        'initialization_mode': init_mode,
        'allow_download': allow_download,
        'integrations': integration_info,
        'best_weights': str(best.resolve()),
        'training_dir': str(save_dir.resolve()),
        'config': cfg,
    }
    (run / 'yolo_v08_training.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
