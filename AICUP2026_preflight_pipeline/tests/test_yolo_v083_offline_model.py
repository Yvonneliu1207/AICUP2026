from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'train_yolo_v08.py'


def load_module():
    spec = importlib.util.spec_from_file_location('train_yolo_v08', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_missing_default_checkpoint_falls_back_to_local_yaml(tmp_path):
    m = load_module()
    source, mode = m.resolve_model_source('yolo11n.pt', tmp_path, allow_download=False)
    assert mode == 'architecture-scratch'
    p = Path(source)
    assert p.name == 'yolo11n.yaml'
    assert p.is_file()


def test_explicit_local_checkpoint_is_preferred(tmp_path):
    m = load_module()
    weight = tmp_path / 'local.pt'
    weight.write_bytes(b'fixture')
    source, mode = m.resolve_model_source('yolo11n.pt', tmp_path, explicit_weights=str(weight))
    assert mode == 'pretrained-local'
    assert Path(source) == weight.resolve()


def test_allow_download_preserves_ultralytics_alias(tmp_path):
    m = load_module()
    source, mode = m.resolve_model_source('yolo11n.pt', tmp_path, allow_download=True)
    assert source == 'yolo11n.pt'
    assert mode == 'pretrained-download'
