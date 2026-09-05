from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_v11_assets_present():
    required = [
        ROOT / 'scripts' / 'run_v11_yolo.py',
        ROOT / 'scripts' / 'export_yolo_v11_dataset.py',
        ROOT / 'scripts' / 'train_yolo_v11.py',
        ROOT / 'scripts' / 'select_yolo_v11_champion.py',
        ROOT / 'scripts' / 'evaluate_yolo_v11.py',
        ROOT / 'scripts' / 'sweep_yolo_v11_confidence.py',
        ROOT / 'scripts' / 'build_v11_mixed_matrix.py',
        ROOT / 'scripts' / 'evaluate_v11_mixed_matrix.py',
        ROOT / 'configs' / 'yolo.v11.yaml',
        ROOT / 'configs' / 'pipeline.local-qwen.v11-adaptive-failure-specific.yaml',
    ]
    assert all(p.is_file() for p in required)


def test_v11_group_split_remains_disjoint_and_deterministic():
    m = load(SCRIPTS / 'yolo_v11_common.py', 'v11_common')
    groups = [f'g{i}' for i in range(18)]
    cfg = {'train_fraction': 0.67, 'val_fraction': 0.17, 'unseen_fraction': 0.16, 'min_groups_per_eval_split': 1}
    a = m.assign_group_splits(groups, cfg, 42)
    b = m.assign_group_splits(groups, cfg, 42)
    assert a == b
    sets = {s: {g for g, x in a.items() if x == s} for s in ('train', 'val', 'unseen')}
    assert [len(sets[s]) for s in ('train', 'val', 'unseen')] == [12, 3, 3]
    assert not (sets['train'] & sets['val'] or sets['train'] & sets['unseen'] or sets['val'] & sets['unseen'])


def test_failure_specific_static_repeat_policies_are_distinct():
    m = load(SCRIPTS / 'export_yolo_v11_dataset.py', 'v11_export')
    cfg = {
        'finger_localization_curriculum': {
            'target_class': 'finger_failure', 'base_repeat': 4, 'weak_repeat': 6,
            'small_scale_threshold': 0.8, 'small_scale_repeat': 6,
            'small_bbox_max_dim_px': 48, 'small_bbox_repeat': 7,
            'hard_degradations': ['blur', 'downsample'], 'hard_degradation_bonus': 2,
            'other_class_repeat': 1,
        },
        'snail_classification_curriculum': {
            'target_class': 'snail_trail',
            'class_repeats': {'snail_trail': 6, 'micro_crack': 3, 'finger_failure': 3},
            'weak_snail_repeat': 7, 'mixed_snail_repeat': 7, 'other_class_repeat': 1,
        },
    }
    finger = {
        'defect_type': 'finger_failure', 'bbox_xyxy': [0, 0, 30, 35], 'width': 768, 'height': 512,
        'parameters': {'robustness_profile': 'weak_defect', 'robustness_scale': 0.6, 'robustness_degradations': ['blur']},
    }
    dead = {'defect_type': 'dead_cell', 'bbox_xyxy': [0, 0, 80, 80], 'width': 768, 'height': 512, 'parameters': {}}
    assert m.finger_localization_repeat(finger, cfg) >= 9
    assert m.finger_localization_repeat(dead, cfg) == 1
    assert m.snail_classification_repeat({'defect_type': 'snail_trail', 'parameters': {}, 'bbox_xyxy': [0,0,10,10]}, cfg) == 6
    assert m.snail_classification_repeat({'defect_type': 'micro_crack', 'parameters': {}, 'bbox_xyxy': [0,0,10,10]}, cfg) == 3
    assert m.snail_classification_repeat(dead, cfg) == 1


def test_adaptive_selector_enforces_overall_regression_guard():
    m = load(SCRIPTS / 'select_yolo_v11_champion.py', 'v11_selector')
    def rec(name, overall, finger, snail, fpr=0.03, iou=0.9):
        return {
            'candidate': name, 'fpr_constraint_met': True,
            'metrics': {
                'overall_e2e': overall, 'fine_line_e2e': (finger + snail) / 2,
                'finger_localization': finger, 'snail_cls_localized': snail,
                'mean_iou': iou, 'normal_fpr': fpr, 'normal_specificity': 1 - fpr,
            },
        }
    rows = [
        rec('phase2_curriculum', 0.95, 0.88, 0.88),
        rec('phase3_finger_localization', 0.945, 0.98, 0.86),
        rec('phase3_snail_classification', 0.92, 0.90, 0.99),
    ]
    cfg = {
        'max_overall_e2e_regression_pp': 1.5,
        'score_weights': {
            'overall_e2e': 0.30, 'fine_line_e2e': 0.15, 'finger_localization': 0.20,
            'snail_cls_localized': 0.20, 'mean_iou': 0.10, 'normal_specificity': 0.05,
        },
    }
    champion, scored = m.choose_champion(rows, cfg)
    snail = next(x for x in scored if x['candidate'] == 'phase3_snail_classification')
    assert snail['overall_regression_constraint_met'] is False
    assert champion['candidate'] in {'phase2_curriculum', 'phase3_finger_localization'}


def test_v11_four_phase_training_with_fake_ultralytics(tmp_path, monkeypatch):
    import types
    import yaml

    m = load(SCRIPTS / 'train_yolo_v11.py', 'v11_train')
    run = tmp_path / 'run'
    data = run / 'yolo_v11_dataset'
    data.mkdir(parents=True)
    for n in ('base', 'curriculum', 'finger_localization', 'snail_classification'):
        (data / f'dataset_{n}.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames: {0: x}\n')
    (data / 'finger_localization_candidates.jsonl').write_text('')
    (data / 'snail_classification_candidates.jsonl').write_text('')
    cfg = {
        'model': 'yolo11n.pt', 'pretrained_policy': 'offline',
        'phase1_epochs': 1, 'phase2_epochs': 1, 'phase3_finger_epochs': 1, 'phase3_snail_epochs': 1,
        'imgsz': 64, 'batch': 1, 'workers': 0, 'patience': 1, 'weight_decay': 0.0, 'seed': 1,
        'phase1': {'optimizer': 'auto'}, 'phase2': {'optimizer': 'AdamW'},
        'phase3_finger': {'optimizer': 'AdamW'}, 'phase3_snail': {'optimizer': 'AdamW'},
        'failure_mining': {'enabled': False},
    }
    cp = tmp_path / 'v11.yaml'
    cp.write_text(yaml.safe_dump(cfg))
    calls = []

    class FakeYOLO:
        def __init__(self, source):
            self.source = str(source)
            calls.append(('init', self.source))
        def train(self, **kwargs):
            calls.append(('train', kwargs['name'], kwargs['epochs']))
            w = Path(kwargs['project']) / kwargs['name'] / 'weights'
            w.mkdir(parents=True, exist_ok=True)
            (w / 'best.pt').write_bytes(b'x')

    fu = types.ModuleType('ultralytics')
    fu.YOLO = FakeYOLO
    fuu = types.ModuleType('ultralytics.utils')
    fuu.SETTINGS = {'raytune': False}
    fu.utils = fuu
    monkeypatch.setitem(sys.modules, 'ultralytics', fu)
    monkeypatch.setitem(sys.modules, 'ultralytics.utils', fuu)
    monkeypatch.setattr(sys, 'argv', ['train_yolo_v11.py', str(run), '--config', str(cp), '--pretrained-policy', 'offline', '--skip-failure-mining'])
    m.main()
    payload = json.loads((run / 'yolo_v11_training.json').read_text())
    assert payload['final_selection_pending'] is True
    assert [x[1] for x in calls if x[0] == 'train'] == [
        'phase1_base', 'phase2_curriculum', 'phase3_finger_localization', 'phase3_snail_classification'
    ]


def test_failure_specific_dynamic_mining_separates_localization_and_classification(tmp_path):
    m = load(SCRIPTS / 'train_yolo_v11.py', 'v11_train_mining')
    run = tmp_path / 'run'
    root = run / 'yolo_v11_dataset'
    for phase in ('finger_localization', 'snail_classification'):
        (root / phase / 'images' / 'train').mkdir(parents=True, exist_ok=True)
        (root / phase / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    # Candidate files need only exist for shutil.copy2.
    fimg = root / 'finger_localization' / 'images' / 'train' / 'finger.png'
    flab = root / 'finger_localization' / 'labels' / 'train' / 'finger.txt'
    simg = root / 'snail_classification' / 'images' / 'train' / 'snail.png'
    slab = root / 'snail_classification' / 'labels' / 'train' / 'snail.txt'
    fimg.write_bytes(b'x'); flab.write_text('0 0.5 0.5 0.1 0.1\n')
    simg.write_bytes(b'x'); slab.write_text('0 0.5 0.5 0.1 0.1\n')
    (root / 'finger_localization_candidates.jsonl').write_text(json.dumps({
        'image_path': str(fimg), 'label_path': str(flab), 'defect_type': 'finger_failure',
        'bbox_xyxy': [0, 0, 10, 10], 'width': 100, 'height': 100,
    }) + '\n')
    (root / 'snail_classification_candidates.jsonl').write_text(json.dumps({
        'image_path': str(simg), 'label_path': str(slab), 'defect_type': 'snail_trail',
        'bbox_xyxy': [0, 0, 10, 10], 'width': 100, 'height': 100,
    }) + '\n')
    weights = tmp_path / 'best.pt'; weights.write_bytes(b'x')

    class Arr:
        def __init__(self, x): self.x = x
        def cpu(self): return self
        def tolist(self): return self.x
    class Boxes:
        def __init__(self, xyxy, conf, cls): self.xyxy=Arr(xyxy); self.conf=Arr(conf); self.cls=Arr(cls)
    class Result:
        def __init__(self, boxes): self.boxes=boxes
    class FakeYOLO:
        def __init__(self, _source): pass
        def predict(self, source, **_kwargs):
            if Path(source).name == 'finger.png':
                # Same class, but spatially missed => finger-localization hard case.
                return [Result(Boxes([[30,30,40,40]], [.9], [4]))]
            # Perfectly localized but predicted as micro_crack => snail classification hard case.
            return [Result(Boxes([[0,0,10,10]], [.9], [6]))]

    cfg = {
        'iou_threshold': 0.5,
        'failure_mining': {
            'enabled': True, 'min_prediction_conf': 0.03, 'match_iou': 0.3,
            'finger': {'hard_iou': 0.5, 'hard_extra_repeat': 2},
            'snail': {'min_correct_conf': 0.6, 'hard_extra_repeat': 3, 'include_localization_misses': False},
        },
    }
    report = m.mine_failure_specific(FakeYOLO, weights, run, cfg)
    assert report['finger']['mined'] == 1 and report['finger']['extra_images'] == 2
    assert report['snail']['mined'] == 1 and report['snail']['extra_images'] == 3
    assert report['finger']['details'][0]['reason'] == 'low_localization_iou'
    assert report['snail']['details'][0]['reason'] == 'snail_class_confusion'
