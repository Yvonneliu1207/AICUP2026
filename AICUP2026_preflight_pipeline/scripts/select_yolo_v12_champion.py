#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v12 import (
    apply_pairwise_reclassifier, breakdown, evaluate_cached, load_eval_rows,
    load_pairwise_bundle, predict_raw, select_threshold, summarize_details,
)

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CONFIG=ROOT/'configs'/'yolo.v12.yaml'


def _metric(by:dict[str,dict[str,Any]],key:str,field:str)->float|None:
    row=by.get(key); return float(row[field]) if row and field in row else None


def _score(metrics:dict[str,Any],weights:dict[str,float])->float:
    num=den=0.0
    for key,w in weights.items():
        v=metrics.get(key)
        if v is None: continue
        num+=float(w)*float(v); den+=float(w)
    return num/den if den else 0.0


def _core_metrics(details:list[dict[str,Any]],map50:float|None=None,map50_95:float|None=None)->dict[str,Any]:
    by=breakdown(details); s=summarize_details(details)
    return {
        'overall_e2e':float(s['end2end_recall_iou_0_3']),
        'overall_localization':float(s['localization_recall_iou_0_3']),
        'fine_line_e2e':_metric(by,'fine_line_classes','end2end_recall_iou_0_3'),
        'finger_localization':_metric(by,'class:finger_failure','localization_recall_iou_0_3'),
        'finger_e2e':_metric(by,'class:finger_failure','end2end_recall_iou_0_3'),
        'snail_e2e':_metric(by,'class:snail_trail','end2end_recall_iou_0_3'),
        'snail_cls_localized':_metric(by,'class:snail_trail','class_accuracy_given_localized'),
        'map50':map50,'map50_95':map50_95,
        'mean_iou':float(s['mean_best_iou_any_class']),
        'normal_fpr':float(s['normal_fpr']),
        'normal_specificity':1.0-float(s['normal_fpr']),
    }


def _ultralytics_map(weights:Path,data_yaml:Path,imgsz:int,batch:int,cfg:dict[str,Any],device:str|None,name:str)->tuple[float|None,float|None]:
    if not bool((cfg.get('model_selection',{}) or {}).get('include_map50_95',True)): return None,None
    from ultralytics import YOLO
    model=YOLO(str(weights)); kwargs={'data':str(data_yaml),'split':'val','imgsz':int(imgsz),'batch':int(batch),'plots':False,'verbose':False,'workers':int(cfg.get('workers',4)),'project':str(data_yaml.parent.parent/'yolo_v12_selection_validation'),'name':name,'exist_ok':True}
    if device is not None: kwargs['device']=device
    result=model.val(**kwargs); box=getattr(result,'box',None)
    return (float(getattr(box,'map50',0.0)),float(getattr(box,'map',0.0))) if box is not None else (None,None)


def _fold_assignment(rows:list[dict[str,Any]],fold_count:int,seed:int)->dict[str,int]:
    groups=sorted({str(r.get('source_group_id')) for r in rows})
    k=max(1,min(int(fold_count),len(groups)))
    ranked=sorted(groups,key=lambda g:hashlib.sha1(f'{seed}:{g}'.encode()).hexdigest())
    return {g:i%k for i,g in enumerate(ranked)}


def _fold_stability(details:list[dict[str,Any]],weights:dict[str,float],selection_cfg:dict[str,Any],seed:int)->dict[str,Any]:
    assignment=_fold_assignment(details,int(selection_cfg.get('fold_count',3)),seed)
    buckets:dict[int,list[dict[str,Any]]]=defaultdict(list)
    for d in details: buckets[assignment[str(d.get('source_group_id'))]].append(d)
    recs=[]
    # Exclude mAP from per-fold score because Ultralytics mAP is evaluated pooled.
    fold_weights={k:v for k,v in weights.items() if k not in {'map50','map50_95'}}
    for fold,items in sorted(buckets.items()):
        m=_core_metrics(items); sc=_score(m,fold_weights)
        recs.append({'fold':fold,'source_groups':sorted({str(x.get('source_group_id')) for x in items}),'n':len(items),'metrics':m,'score':sc})
    values=[float(r['score']) for r in recs]
    mean=sum(values)/max(1,len(values)); std=math.sqrt(sum((x-mean)**2 for x in values)/max(1,len(values)))
    penalty=float(selection_cfg.get('stability_penalty',0.35)); stable=mean-penalty*std
    return {'folds':recs,'fold_score_mean':mean,'fold_score_std':std,'stability_penalty':penalty,'stability_adjusted_score':stable}


def _candidate_specs(training:dict[str,Any],run:Path,cfg:dict[str,Any])->list[dict[str,Any]]:
    cw=training.get('candidate_weights',{}) or {}
    default=int(cfg.get('imgsz',768)); specs=[]
    resolution_by={
        'phase2_curriculum':int(((training.get('phase2') or {}).get('config') or {}).get('imgsz',default)),
        'phase3_finger_localization':int(((training.get('phase3_finger') or {}).get('config') or {}).get('imgsz',default)),
        'phase3_snail_classification':int(((training.get('phase3_snail') or {}).get('config') or {}).get('imgsz',default)),
    }
    pair=run/'yolo_v12_pairwise'/'pairwise_reclassifier.joblib'; pair_enabled=bool((cfg.get('pairwise_reclassifier',{}) or {}).get('enabled',True)) and pair.is_file()
    for name in ('phase2_curriculum','phase3_finger_localization','phase3_snail_classification'):
        if name not in cw: continue
        base={'candidate':name,'weights':str(Path(cw[name]).resolve()),'imgsz':resolution_by[name],'use_pairwise':False}
        specs.append(base)
        if pair_enabled:
            specs.append({**base,'candidate':name+'+pairwise','use_pairwise':True,'pairwise_model':str(pair.resolve())})
    return specs


def _calibrate(spec:dict[str,Any],val_rows:list[dict[str,Any]],thresholds:list[float],cfg:dict[str,Any],device:str|None,data_yaml:Path)->dict[str,Any]:
    sel=cfg.get('model_selection',{}) or {}; fpr=float(sel.get('normal_fpr_target',cfg.get('normal_fpr_target',.05))); match=float(sel.get('match_iou',.3)); nms=float(cfg.get('iou_threshold',.5)); imgsz=int(spec['imgsz'])
    weights=Path(spec['weights']); raw_cache=predict_raw(val_rows,weights,max(.001,min(thresholds)),nms,imgsz=imgsz,device=device)
    map50,map95=_ultralytics_map(weights,data_yaml,imgsz,int(sel.get('map_batch',cfg.get('batch',8))),cfg,device,str(spec['candidate']).replace('+','_'))
    score_weights={str(k):float(v) for k,v in (sel.get('score_weights',{}) or {}).items()}; sw=float(sel.get('stability_weight',0.35))
    pair_cfg=cfg.get('pairwise_reclassifier',{}) or {}; pair_thresholds=[None]
    bundle=None
    if spec.get('use_pairwise'):
        bundle=load_pairwise_bundle(Path(spec['pairwise_model']))
        pair_thresholds=[float(x) for x in pair_cfg.get('probability_thresholds',[pair_cfg.get('min_reclass_probability',0.58)])]
    trials=[]
    for pair_thr in pair_thresholds:
        cache=raw_cache
        local_pair=dict(pair_cfg)
        if pair_thr is not None:
            local_pair['min_reclass_probability']=float(pair_thr)
            cache=apply_pairwise_reclassifier(val_rows,raw_cache,bundle,local_pair)
        sweep=[]; by_thr={}
        for t in thresholds:
            det=evaluate_cached(val_rows,cache,float(t),match); sm=summarize_details(det); sweep.append({'threshold':float(t),**sm}); by_thr[f'{float(t):.6f}']=det
        selected=select_threshold(sweep,fpr); met=selected is not None
        if selected is None: selected=min(sweep,key=lambda r:(float(r['normal_fpr']),-float(r['end2end_recall_iou_0_3'])))
        t=float(selected['threshold']); details=by_thr[f'{t:.6f}']; metrics=_core_metrics(details,map50,map95); pooled=_score(metrics,score_weights); stable=_fold_stability(details,score_weights,sel,int(cfg.get('seed',42))); final=(1.0-sw)*pooled+sw*float(stable['stability_adjusted_score'])
        trials.append({'pairwise_probability_threshold':pair_thr,'selected_threshold':t,'fpr_constraint_met':met,'metrics':metrics,'pooled_score':pooled,'stability':stable,'selection_score':final,'threshold_sweep':sweep,'breakdown_at_selected_threshold':breakdown(details)})
    best=max(trials,key=lambda r:(bool(r['fpr_constraint_met']),float(r['selection_score']),float(r['metrics']['overall_e2e'])))
    return {**spec,**best,'pairwise_trials':trials if spec.get('use_pairwise') else [],'resolution_contract':{'predict_imgsz':imgsz,'map_imgsz':imgsz,'calibration_imgsz':imgsz}}

def choose_champion(records:list[dict[str,Any]],sel:dict[str,Any])->tuple[dict[str,Any],list[dict[str,Any]]]:
    max_reg=float(sel.get('max_overall_e2e_regression_pp',1.5))/100.0
    compliant=[r for r in records if r['fpr_constraint_met']]; pool=compliant or records; best=max(float(r['metrics']['overall_e2e']) for r in pool)
    eligible=[]
    for r in records:
        r['overall_e2e_gap_from_best']=float(r['metrics']['overall_e2e'])-best
        r['overall_regression_constraint_met']=float(r['metrics']['overall_e2e'])>=best-max_reg
        r['eligible']=(r['fpr_constraint_met'] if compliant else True) and r['overall_regression_constraint_met']
        if r['eligible']: eligible.append(r)
    if not eligible: eligible=pool
    tie=[str(x) for x in sel.get('tie_break_order',['overall_e2e','normal_specificity','mean_iou'])]
    def key(r): return tuple([float(r['selection_score'])]+[float(r['metrics'].get(x) if r['metrics'].get(x) is not None else -1) for x in tie])
    return max(eligible,key=key),records


def main()->None:
    ap=argparse.ArgumentParser(description='v1.2 stable VAL-only champion selection with explicit native inference resolution and pairwise variants.')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--thresholds',nargs='*',type=float); ap.add_argument('--device',default=None)
    args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; sel=cfg.get('model_selection',{}) or {}
    thresholds=sorted(set(args.thresholds or [float(x) for x in cfg.get('sweep_thresholds',[.05,.1,.15,.2,.25,.3,.4,.5])]))
    try:
        from ultralytics.utils import SETTINGS; SETTINGS['raytune']=False
    except Exception: pass
    training_path=run/'yolo_v12_training.json'; training=json.loads(training_path.read_text(encoding='utf-8'))
    rows=load_eval_rows(run); val=[r for r in rows if r.get('evaluation_split')=='val']
    if not val: raise SystemExit('No VAL rows. UNSEEN is never used for model selection.')
    data_yaml=run/'yolo_v12_dataset'/'dataset_base.yaml'; records=[]
    print('v1.2 stable candidate calibration (VAL only; group folds; UNSEEN report-only)')
    for spec in _candidate_specs(training,run,cfg):
        rec=_calibrate(spec,val,thresholds,cfg,args.device,data_yaml); records.append(rec); m=rec['metrics']; st=rec['stability']
        def p(v): return 'n/a' if v is None else f'{float(v):.1%}'
        print(f"{rec['candidate']:38s} imgsz={rec['imgsz']:4d} conf={rec['selected_threshold']:.2f} E2E={m['overall_e2e']:.1%} FPR={m['normal_fpr']:.1%} fingerLoc={p(m['finger_localization'])} snailCls={p(m['snail_cls_localized'])} mAP95={p(m['map50_95'])} fold={st['fold_score_mean']:.3f}+-{st['fold_score_std']:.3f} score={rec['selection_score']:.4f}")
    champion,records=choose_champion(records,sel)
    cdir=run/'yolo_v12_runs'/'champion'/'weights'; cdir.mkdir(parents=True,exist_ok=True); cpath=cdir/'best.pt'; shutil.copy2(champion['weights'],cpath)
    pair_src=Path(champion.get('pairwise_model','')) if champion.get('use_pairwise') else None; pair_dst=None
    if pair_src and pair_src.is_file():
        pair_dst=run/'yolo_v12_runs'/'champion'/'pairwise_reclassifier.joblib'; shutil.copy2(pair_src,pair_dst)
    payload={'selection_scope':'val_only_group_stable','unseen_used_for_selection':False,'selection_config':sel,'candidates':records,'champion':{'candidate':champion['candidate'],'source_weights':champion['weights'],'champion_weights':str(cpath.resolve()),'selection_threshold':champion['selected_threshold'],'selection_score':champion['selection_score'],'imgsz':champion['imgsz'],'use_pairwise':bool(champion.get('use_pairwise')),'pairwise_model':str(pair_dst.resolve()) if pair_dst else None,'pairwise_probability_threshold':champion.get('pairwise_probability_threshold'),'metrics':champion['metrics'],'stability':champion['stability'],'resolution_contract':champion['resolution_contract']}}
    out=run/'yolo_v12_model_selection.json'; out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    training['final_best_weights']=str(cpath.resolve()); training['final_selection_pending']=False; training['champion_candidate']=champion['candidate']; training['champion_imgsz']=champion['imgsz']; training['champion_use_pairwise']=bool(champion.get('use_pairwise')); training['champion_pairwise_model']=str(pair_dst.resolve()) if pair_dst else None; training['champion_pairwise_probability_threshold']=champion.get('pairwise_probability_threshold'); training['model_selection_report']=str(out.resolve()); training_path.write_text(json.dumps(training,indent=2),encoding='utf-8')
    print(f"[champion] {champion['candidate']} score={champion['selection_score']:.4f} imgsz={champion['imgsz']} conf={champion['selected_threshold']:.2f} E2E={champion['metrics']['overall_e2e']:.1%} FPR={champion['metrics']['normal_fpr']:.1%}")
    print('champion_weights='+str(cpath)); print('selection_report='+str(out))

if __name__=='__main__': main()
