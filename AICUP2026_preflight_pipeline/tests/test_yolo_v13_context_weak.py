from pathlib import Path
import json
import numpy as np
import cv2


def test_two_view_context_shape(tmp_path):
    from scripts.context_expert_v13 import make_two_view_array
    img=np.tile(np.linspace(20,220,128,dtype=np.uint8),(128,1)); p=tmp_path/'x.png'; cv2.imwrite(str(p),img)
    arr=make_two_view_array(p,[42,45,72,67],{'input_size':224,'context_scale':3.2,'tight_scale':1.4,'min_crop_px':40,'clahe_clip':1.5})
    assert arr is not None and arr.shape==(2,224,224) and arr.dtype==np.float32


def test_context_gate_only_changes_confident_disagreement():
    from scripts.context_expert_v13 import apply_context_gate
    cache=[[{'type':'snail_trail','confidence':0.6,'expert_label':'micro_crack','expert_probability':.92,'expert_margin':.45},
            {'type':'finger_failure','confidence':.95,'expert_label':'snail_trail','expert_probability':.99,'expert_margin':.8}]]
    out=apply_context_gate(cache,{'min_probability':.8,'min_margin':.2,'detector_confidence_ceiling':.8},['finger_failure','micro_crack','snail_trail'])
    assert out[0][0]['type']=='micro_crack' and out[0][0]['context_expert_reclassified']
    assert out[0][1]['type']=='finger_failure' and not out[0][1]['context_expert_reclassified']


def test_context_model_forward():
    import torch
    from scripts.context_expert_v13 import build_model
    m=build_model(3,.2); y=m(torch.zeros(2,2,224,224)); assert tuple(y.shape)==(2,3)


def test_weak_variant_count_targets_real_failure_modes():
    from scripts.export_yolo_v13_dataset import weak_variant_count
    cfg={'weak_signal_curriculum':{'target_classes':['finger_failure'],'target_class_variants':3,'very_weak_keep_threshold':.45,'very_weak_variants':3,'weak_keep_threshold':.60,'weak_variants':2,'small_scale_threshold':.8,'small_scale_variants':2,'hard_degradations':['blur'],'hard_degradation_bonus':1,'max_variants_per_sample':4}}
    finger={'defect_type':'finger_failure','parameters':{'robustness_profile':'nominal','robustness_scale':1.0,'robustness_degradations':[]}}
    very={'defect_type':'dead_cell','parameters':{'robustness_profile':'weak_defect','robustness_defect_keep':.4,'robustness_scale':1.0,'robustness_degradations':['blur']}}
    easy={'defect_type':'dead_cell','parameters':{'robustness_profile':'nominal','robustness_scale':1.0,'robustness_degradations':[]}}
    assert weak_variant_count(finger,cfg)==3
    assert weak_variant_count(very,cfg)==4
    assert weak_variant_count(easy,cfg)==0


def test_v13_contract_roundtrip(tmp_path):
    from scripts.yolo_v13_common import load_champion_contract
    run=tmp_path; (run/'yolo_v13_model_selection.json').write_text(json.dumps({'champion':{'champion_weights':'/tmp/a.pt','imgsz':768,'candidate':'phase2_curriculum+context','use_context_expert':True,'context_expert_model':'/tmp/e.pt','context_gate':{'min_probability':.8}}}))
    c=load_champion_contract(run); assert c['candidate'].endswith('+context') and c['use_context_expert'] and c['context_gate']['min_probability']==.8

def test_context_device_normalization():
    from scripts.context_expert_v13 import resolve_torch_device
    assert resolve_torch_device('cpu')=='cpu'
    assert resolve_torch_device('0')=='cuda:0'
