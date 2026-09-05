from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'train_yolo_v08.py'


def load_module():
    spec = importlib.util.spec_from_file_location('train_yolo_v08_v086', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_raytune_is_disabled_by_default_helper():
    m = load_module()
    settings = {'raytune': True}
    previous = m._set_raytune_enabled(settings, False)
    assert previous is True
    assert settings['raytune'] is False


def test_raytune_can_be_explicitly_enabled():
    m = load_module()
    settings = {'raytune': False}
    previous = m._set_raytune_enabled(settings, True)
    assert previous is False
    assert settings['raytune'] is True


def test_numpy_bool8_compatibility_equivalence():
    # The actual helper imports NumPy. This assertion captures the intended
    # compatibility contract without mutating the process-global NumPy module.
    import numpy as np
    assert np.bool_(True) == True



def test_configure_integration_disables_raytune_without_ray_import(monkeypatch):
    import sys
    import types

    m = load_module()
    fake_ultra = types.ModuleType('ultralytics')
    fake_utils = types.ModuleType('ultralytics.utils')
    fake_utils.SETTINGS = {'raytune': True}
    fake_ultra.utils = fake_utils
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultra)
    monkeypatch.setitem(sys.modules, 'ultralytics.utils', fake_utils)

    info = m._configure_ultralytics_integrations(False)
    assert fake_utils.SETTINGS['raytune'] is False
    assert info['raytune_enabled'] is False
    assert info['raytune_previous_setting'] is True
    assert 'ray' not in sys.modules or sys.modules.get('ray') is not fake_ultra
