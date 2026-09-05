from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / 'scripts' / 'export_yolo_v09_dataset.py'
HELPER = ROOT / 'scripts' / 'yolo_eval_helper_v09.py'
TRAIN = ROOT / 'scripts' / 'train_yolo_v09.py'


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_v09_assets_present():
    required = [
        ROOT / 'scripts' / 'run_v09_yolo.py',
        EXPORT,
        TRAIN,
        ROOT / 'scripts' / 'evaluate_yolo_v09.py',
        ROOT / 'scripts' / 'sweep_yolo_v09_confidence.py',
        HELPER,
        ROOT / 'configs' / 'pipeline.local-qwen.v09-pretrained-curriculum.yaml',
        ROOT / 'configs' / 'yolo.v09.yaml',
    ]
    assert all(p.is_file() for p in required)


def test_hard_class_and_weak_curriculum_repeats():
    m = load(EXPORT, 'export_v09')
    cfg = {
        'hard_class_repeats': {'finger_failure': 4, 'snail_trail': 3},
        'weak_repeat': 2,
        'very_weak_keep': .45,
        'very_weak_repeat': 3,
    }
    normal = {'defect_type': 'dead_cell', 'parameters': {'robustness_profile': 'nominal'}}
    finger = {'defect_type': 'finger_failure', 'parameters': {'robustness_profile': 'nominal'}}
    weak = {'defect_type': 'dead_cell', 'parameters': {'robustness_profile': 'weak_defect', 'robustness_defect_keep': .40}}
    assert m.curriculum_repeat(normal, cfg) == 1
    assert m.curriculum_repeat(finger, cfg) == 4
    assert m.curriculum_repeat(weak, cfg) == 3


def test_thin_class_annotation_gets_context():
    m = load(EXPORT, 'export_v09_pad')
    cfg = {'annotation_context_px': {'finger_failure': [6, 8]}}
    padded = m.add_context([100, 100, 200, 106], 'finger_failure', 768, 512, cfg)
    assert padded == [94.0, 92.0, 206.0, 114.0]


def test_metric_decomposition_separates_localization_and_classification():
    m = load(HELPER, 'eval_v09')
    row = {'kind': 'defect', 'defect_type': 'finger_failure', 'bbox_xyxy': [0, 0, 10, 10]}
    preds = [
        {'bbox': [0, 0, 10, 10], 'confidence': .9, 'type': 'micro_crack', 'class_id': 6},
        {'bbox': [20, 20, 30, 30], 'confidence': .8, 'type': 'finger_failure', 'class_id': 4},
    ]
    d = m.detail_from_predictions(row, preds, threshold=.1)
    assert d['localization_recall_iou_0_3'] is True
    assert d['end2end_recall_iou_0_3'] is False
    assert d['class_correct_any'] is True
    assert d['class_correct_given_localized'] is False


def test_threshold_selector_obeys_fpr_target():
    m = load(HELPER, 'eval_v09_select')
    rows = [
        {'threshold': .10, 'normal_fpr': .08, 'end2end_recall_iou_0_3': .80, 'localization_recall_iou_0_3': .90},
        {'threshold': .15, 'normal_fpr': .04, 'end2end_recall_iou_0_3': .72, 'localization_recall_iou_0_3': .82},
        {'threshold': .20, 'normal_fpr': .04, 'end2end_recall_iou_0_3': .65, 'localization_recall_iou_0_3': .76},
    ]
    best = m.select_threshold(rows, .05)
    assert best is not None and best['threshold'] == .15


def test_offline_initialization_is_available():
    m = load(TRAIN, 'train_v09')
    source, mode = m.resolve_initial_model('yolo11n.pt', ROOT, explicit_weights=None, policy='offline')
    assert mode == 'architecture-scratch-offline'
    assert Path(source).is_file()


def test_two_phase_training_flow_with_fake_ultralytics(tmp_path, monkeypatch):
    import sys
    import types
    import yaml

    m = load(TRAIN, 'train_v09_fake')
    run = tmp_path / 'run'
    data_root = run / 'yolo_v09_dataset'
    data_root.mkdir(parents=True)
    for name in ('dataset_base.yaml', 'dataset_curriculum.yaml'):
        (data_root / name).write_text('path: .\ntrain: images/train\nval: images/val\nnames: {0: x}\n')

    cfg = {
        'model': 'yolo11n.pt',
        'pretrained_policy': 'offline',
        'phase1_epochs': 2,
        'phase2_epochs': 1,
        'imgsz': 64,
        'batch': 1,
        'workers': 0,
        'patience': 1,
        'weight_decay': 0.0,
        'seed': 1,
        'phase1': {'optimizer': 'auto'},
        'phase2': {'optimizer': 'AdamW', 'lr0': 0.001},
    }
    cfg_path = tmp_path / 'v09.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))

    calls = []
    class FakeYOLO:
        def __init__(self, source):
            self.source = str(source)
            calls.append(('init', self.source))
        def train(self, **kwargs):
            calls.append(('train', kwargs['name'], kwargs['epochs'], kwargs['data']))
            save_dir = Path(kwargs['project']) / kwargs['name'] / 'weights'
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / 'best.pt').write_bytes(b'fake')
            return None

    fake_ultra = types.ModuleType('ultralytics')
    fake_ultra.YOLO = FakeYOLO
    fake_utils = types.ModuleType('ultralytics.utils')
    fake_utils.SETTINGS = {'raytune': True}
    fake_ultra.utils = fake_utils
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultra)
    monkeypatch.setitem(sys.modules, 'ultralytics.utils', fake_utils)
    monkeypatch.setattr(sys, 'argv', ['train_yolo_v09.py', str(run), '--config', str(cfg_path), '--pretrained-policy', 'offline'])

    m.main()
    report = run / 'yolo_v09_training.json'
    assert report.is_file()
    payload = __import__('json').loads(report.read_text())
    assert payload['phase1']['epochs'] == 2
    assert payload['phase2']['epochs'] == 1
    assert payload['initialization_mode'].startswith('architecture-scratch')
    assert any(c[0] == 'train' and c[1] == 'phase1_base' for c in calls)
    assert any(c[0] == 'train' and c[1] == 'phase2_curriculum' for c in calls)
