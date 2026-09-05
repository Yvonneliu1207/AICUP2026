from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'scripts'
if str(SCRIPTS) not in sys.path: sys.path.insert(0,str(SCRIPTS))


def load(path:Path,name:str):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec); assert spec and spec.loader; spec.loader.exec_module(module); return module


def test_v10_assets_present():
    required=[
        ROOT/'scripts'/'run_v10_yolo.py',ROOT/'scripts'/'export_yolo_v10_dataset.py',ROOT/'scripts'/'train_yolo_v10.py',
        ROOT/'scripts'/'evaluate_yolo_v10.py',ROOT/'scripts'/'sweep_yolo_v10_confidence.py',ROOT/'scripts'/'build_v10_mixed_matrix.py',
        ROOT/'scripts'/'evaluate_v10_mixed_matrix.py',ROOT/'configs'/'yolo.v10.yaml',ROOT/'configs'/'pipeline.local-qwen.v10-domain-generalization.yaml'
    ]
    assert all(p.is_file() for p in required)


def test_group_split_is_disjoint_and_deterministic():
    m=load(SCRIPTS/'yolo_v10_common.py','v10_common')
    groups=[f'g{i}' for i in range(18)]; cfg={'train_fraction':.67,'val_fraction':.17,'unseen_fraction':.16,'min_groups_per_eval_split':1}
    a=m.assign_group_splits(groups,cfg,42); b=m.assign_group_splits(groups,cfg,42)
    assert a==b
    sets={s:{g for g,x in a.items() if x==s} for s in ('train','val','unseen')}
    assert [len(sets[s]) for s in ('train','val','unseen')]==[12,3,3]
    assert not (sets['train']&sets['val'] or sets['train']&sets['unseen'] or sets['val']&sets['unseen'])


def test_fine_line_repeat_targets_confusion_classes():
    m=load(SCRIPTS/'export_yolo_v10_dataset.py','v10_export')
    cfg={'fine_line_classes':['finger_failure','micro_crack','snail_trail'],'fine_line_repeats':{'finger_failure':4,'micro_crack':4,'snail_trail':5},'fine_line_other_class_repeat':1}
    assert m.fine_line_repeat({'defect_type':'snail_trail'},cfg)==5
    assert m.fine_line_repeat({'defect_type':'micro_crack'},cfg)==4
    assert m.fine_line_repeat({'defect_type':'dead_cell'},cfg)==1


def test_v10_metric_decomposition_keeps_split():
    m=load(SCRIPTS/'yolo_eval_helper_v10.py','v10_eval')
    row={'kind':'defect','defect_type':'snail_trail','bbox_xyxy':[0,0,10,10],'evaluation_split':'unseen'}
    preds=[{'bbox':[0,0,10,10],'confidence':.9,'type':'micro_crack','class_id':6}]
    d=m.detail_from_predictions(row,preds,.1)
    assert d['localization_recall_iou_0_3'] is True and d['end2end_recall_iou_0_3'] is False
    s=m.split_summaries([d]); assert 'unseen' in s and s['unseen']['defect_n']==1


def test_v10_three_phase_training_with_fake_ultralytics(tmp_path,monkeypatch):
    import types,yaml
    m=load(SCRIPTS/'train_yolo_v10.py','v10_train')
    run=tmp_path/'run'; data=run/'yolo_v10_dataset'; data.mkdir(parents=True)
    for n in ('base','curriculum','fine_line'):
        (data/f'dataset_{n}.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames: {0: x}\n')
    (data/'fine_line_candidates.jsonl').write_text('')
    cfg={'model':'yolo11n.pt','pretrained_policy':'offline','phase1_epochs':1,'phase2_epochs':1,'phase3_epochs':1,'imgsz':64,'batch':1,'workers':0,'patience':1,'weight_decay':0.0,'seed':1,'phase1':{'optimizer':'auto'},'phase2':{'optimizer':'AdamW'},'phase3':{'optimizer':'AdamW'},'confusion_mining':{'enabled':False}}
    cp=tmp_path/'v10.yaml'; cp.write_text(yaml.safe_dump(cfg))
    calls=[]
    class FakeYOLO:
        def __init__(self,source): self.source=str(source); calls.append(('init',self.source))
        def train(self,**kwargs):
            calls.append(('train',kwargs['name'],kwargs['epochs'])); w=Path(kwargs['project'])/kwargs['name']/'weights'; w.mkdir(parents=True,exist_ok=True); (w/'best.pt').write_bytes(b'x')
    fu=types.ModuleType('ultralytics'); fu.YOLO=FakeYOLO; fuu=types.ModuleType('ultralytics.utils'); fuu.SETTINGS={'raytune':False}; fu.utils=fuu
    monkeypatch.setitem(sys.modules,'ultralytics',fu); monkeypatch.setitem(sys.modules,'ultralytics.utils',fuu)
    monkeypatch.setattr(sys,'argv',['train_yolo_v10.py',str(run),'--config',str(cp),'--pretrained-policy','offline'])
    m.main(); payload=json.loads((run/'yolo_v10_training.json').read_text())
    assert payload['phase3']['epochs']==1
    assert [x[1] for x in calls if x[0]=='train']==['phase1_base','phase2_curriculum','phase3_fine_line']
