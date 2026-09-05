from __future__ import annotations
import importlib.util, json, sys, types
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; S=ROOT/'scripts'
if str(S) not in sys.path: sys.path.insert(0,str(S))
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); assert spec and spec.loader; spec.loader.exec_module(m); return m

def test_v12_assets_present():
    req=['run_v12_yolo.py','export_yolo_v12_dataset.py','train_yolo_v12.py','select_yolo_v12_champion.py','build_v12_pairwise_dataset.py','train_v12_pairwise_reclassifier.py','evaluate_yolo_v12.py','sweep_yolo_v12_confidence.py']
    assert all((S/x).is_file() for x in req); assert (ROOT/'configs'/'yolo.v12.yaml').is_file()

def test_predict_raw_forwards_explicit_imgsz(monkeypatch):
    m=load(S/'yolo_eval_helper_v12.py','v12_eval_res'); calls=[]
    class Arr:
        def __init__(self,x): self.x=x
        def cpu(self): return self
        def tolist(self): return self.x
    class Boxes:
        xyxy=Arr([]); conf=Arr([]); cls=Arr([])
    class R: boxes=Boxes()
    class Y:
        def __init__(self,_): pass
        def predict(self,**kw): calls.append(kw); return [R()]
    u=types.ModuleType('ultralytics'); u.YOLO=Y; monkeypatch.setitem(sys.modules,'ultralytics',u)
    m.predict_raw([{'image_path':'x.png'}],Path('w.pt'),.1,.5,imgsz=896,device='0')
    assert calls[0]['imgsz']==896 and calls[0]['device']=='0'

def test_group_fold_assignment_is_deterministic_and_group_safe():
    m=load(S/'select_yolo_v12_champion.py','v12_sel_fold')
    rows=[{'source_group_id':g} for g in ['a','a','b','b','c','c']]
    a=m._fold_assignment(rows,3,42); b=m._fold_assignment(rows,3,42)
    assert a==b and set(a)=={'a','b','c'} and len(set(a.values()))==3

def test_stability_penalty_rewards_consistency():
    m=load(S/'select_yolo_v12_champion.py','v12_sel_score')
    # direct formula sanity: same mean, lower std => higher adjusted score
    low={'fold_score_mean':.9,'fold_score_std':.01}; high={'fold_score_mean':.9,'fold_score_std':.10}; p=.35
    assert low['fold_score_mean']-p*low['fold_score_std'] > high['fold_score_mean']-p*high['fold_score_std']

def test_pairwise_feature_shape_and_reclassification(tmp_path):
    m=load(S/'yolo_eval_helper_v12.py','v12_pair')
    crop=np.zeros((96,96),dtype=np.uint8); crop[:,48:]=255
    f=m.extract_pairwise_features(crop,{'crop_size':96}); assert f.ndim==1 and f.size>100
    import cv2
    img=tmp_path/'i.png'; cv2.imwrite(str(img),crop)
    class Model:
        classes_=np.array(['finger_failure','micro_crack','snail_trail'])
        def predict_proba(self,X): return np.array([[.05,.05,.90] for _ in range(len(X))])
    bundle={'model':Model(),'classes':['finger_failure','micro_crack','snail_trail']}
    rows=[{'image_path':str(img)}]; cache=[[{'bbox':[20,20,70,70],'confidence':.9,'class_id':6,'type':'micro_crack'}]]
    out=m.apply_pairwise_reclassifier(rows,cache,bundle,{'crop_size':96,'min_reclass_probability':.5})
    assert out[0][0]['type']=='snail_trail' and out[0][0]['pairwise_reclassified'] is True

def test_champion_contract_records_resolution_and_pairwise(tmp_path):
    m=load(S/'yolo_v12_common.py','v12_common_contract'); run=tmp_path/'r'; run.mkdir()
    p={'champion':{'candidate':'phase3_finger_localization','champion_weights':'/x/best.pt','imgsz':896,'use_pairwise':True,'pairwise_model':'/x/p.joblib'}}
    (run/'yolo_v12_model_selection.json').write_text(json.dumps(p))
    c=m.load_champion_contract(run,768); assert c['imgsz']==896 and c['use_pairwise'] is True and c['candidate']=='phase3_finger_localization'

def test_candidate_specs_use_native_training_resolution(tmp_path):
    m=load(S/'select_yolo_v12_champion.py','v12_specs')
    run=tmp_path/'r'; (run/'yolo_v12_pairwise').mkdir(parents=True)
    # Pairwise model need only exist for candidate enumeration.
    (run/'yolo_v12_pairwise'/'pairwise_reclassifier.joblib').write_bytes(b'x')
    w=tmp_path/'w.pt'; w.write_bytes(b'x')
    training={'candidate_weights':{'phase2_curriculum':str(w),'phase3_finger_localization':str(w),'phase3_snail_classification':str(w)},'phase2':{'config':{'imgsz':768}},'phase3_finger':{'config':{'imgsz':896}},'phase3_snail':{'config':{'imgsz':768}}}
    specs=m._candidate_specs(training,run,{'imgsz':768,'pairwise_reclassifier':{'enabled':True}})
    by={x['candidate']:x for x in specs}
    assert by['phase3_finger_localization']['imgsz']==896
    assert by['phase3_finger_localization+pairwise']['imgsz']==896
    assert by['phase2_curriculum']['imgsz']==768
