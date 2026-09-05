#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,math,shutil,sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v13.yaml'
from context_expert_v13 import apply_context_gate, load_expert_bundle, score_detector_predictions
from yolo_eval_helper_v13 import breakdown,evaluate_cached,load_eval_rows,predict_raw,select_threshold,summarize_details

def metric(by,key,field):
    r=by.get(key); return float(r[field]) if r and field in r else None

def score(metrics,weights):
    num=den=0.0
    for k,w in weights.items():
        v=metrics.get(k)
        if v is None: continue
        num+=float(w)*float(v); den+=float(w)
    return num/den if den else 0.0

def core(details,map50=None,map95=None):
    by=breakdown(details); s=summarize_details(details)
    return {'overall_e2e':float(s['end2end_recall_iou_0_3']),'overall_localization':float(s['localization_recall_iou_0_3']),'fine_line_e2e':metric(by,'fine_line_classes','end2end_recall_iou_0_3'),'finger_localization':metric(by,'class:finger_failure','localization_recall_iou_0_3'),'finger_e2e':metric(by,'class:finger_failure','end2end_recall_iou_0_3'),'snail_e2e':metric(by,'class:snail_trail','end2end_recall_iou_0_3'),'snail_cls_localized':metric(by,'class:snail_trail','class_accuracy_given_localized'),'very_weak_e2e':metric(by,'weak:very','end2end_recall_iou_0_3'),'map50':map50,'map50_95':map95,'mean_iou':float(s['mean_best_iou_any_class']),'normal_fpr':float(s['normal_fpr']),'normal_specificity':1-float(s['normal_fpr'])}

def ultralytics_map(weights:Path,data:Path,imgsz:int,batch:int,cfg:dict[str,Any],device:str|None,name:str):
    if not bool((cfg.get('model_selection',{}) or {}).get('include_map50_95',True)): return None,None
    from ultralytics import YOLO
    kw={'data':str(data),'split':'val','imgsz':imgsz,'batch':batch,'plots':False,'verbose':False,'workers':int(cfg.get('workers',4)),'project':str(data.parent.parent/'yolo_v13_selection_validation'),'name':name,'exist_ok':True}
    if device is not None: kw['device']=device
    res=YOLO(str(weights)).val(**kw); box=getattr(res,'box',None); return (float(getattr(box,'map50',0)),float(getattr(box,'map',0))) if box is not None else (None,None)

def fold_assignment(details,k,seed):
    groups=sorted({str(r.get('source_group_id')) for r in details}); k=max(1,min(int(k),len(groups))); ranked=sorted(groups,key=lambda g:hashlib.sha1(f'{seed}:{g}'.encode()).hexdigest()); return {g:i%k for i,g in enumerate(ranked)}

def stability(details,weights,sel,seed):
    ass=fold_assignment(details,int(sel.get('fold_count',3)),seed); buckets=defaultdict(list)
    for d in details:buckets[ass[str(d.get('source_group_id'))]].append(d)
    fw={k:v for k,v in weights.items() if k not in {'map50','map50_95'}}; rec=[]
    for f,items in sorted(buckets.items()):
        m=core(items); rec.append({'fold':f,'source_groups':sorted({str(x.get('source_group_id')) for x in items}),'n':len(items),'metrics':m,'score':score(m,fw)})
    vals=[r['score'] for r in rec]; mean=sum(vals)/max(1,len(vals)); std=math.sqrt(sum((x-mean)**2 for x in vals)/max(1,len(vals))); pen=float(sel.get('stability_penalty',.35)); return {'folds':rec,'fold_score_mean':mean,'fold_score_std':std,'stability_penalty':pen,'stability_adjusted_score':mean-pen*std}

def candidate_specs(training,run,cfg):
    cw=training.get('candidate_weights',{}) or {}; default=int(cfg.get('imgsz',768)); exp=run/'yolo_v13_context_expert'/'context_expert.pt'; exp_enabled=bool((cfg.get('context_expert',{}) or {}).get('enabled',True)) and exp.is_file(); specs=[]
    for name in ('phase2_curriculum','phase3_weak_signal'):
        if name not in cw: continue
        section='phase2' if name=='phase2_curriculum' else 'phase3_weak'; imgsz=int(((training.get(section) or {}).get('config') or {}).get('imgsz',default)); base={'candidate':name,'weights':str(Path(cw[name]).resolve()),'imgsz':imgsz,'use_context_expert':False}; specs.append(base)
        if exp_enabled: specs.append({**base,'candidate':name+'+context','use_context_expert':True,'context_expert_model':str(exp.resolve())})
    return specs

def calibrate(spec,val_rows,thresholds,cfg,device,data_yaml):
    sel=cfg.get('model_selection',{}) or {}; target=float(sel.get('normal_fpr_target',cfg.get('normal_fpr_target',.05))); match=float(sel.get('match_iou',.3)); nms=float(cfg.get('iou_threshold',.5)); imgsz=int(spec['imgsz']); weights=Path(spec['weights']); raw=predict_raw(val_rows,weights,max(.001,min(thresholds)),nms,imgsz=imgsz,device=device); map50,map95=ultralytics_map(weights,data_yaml,imgsz,int(sel.get('map_batch',cfg.get('batch',8))),cfg,device,spec['candidate'].replace('+','_')); sw={str(k):float(v) for k,v in (sel.get('score_weights',{}) or {}).items()}; stable_w=float(sel.get('stability_weight',.4)); ecfg=dict(cfg.get('context_expert',{}) or {}); expert=None; scored=raw; gates=[None]
    if spec.get('use_context_expert'):
        expert=load_expert_bundle(Path(spec['context_expert_model']),device=device); scored=score_detector_predictions(val_rows,raw,expert,ecfg); gates=[{'min_probability':p,'min_margin':m,'detector_confidence_ceiling':c} for p,m,c in product(ecfg.get('min_probability_candidates',[.8]),ecfg.get('min_margin_candidates',[.2]),ecfg.get('detector_confidence_ceiling_candidates',[1.0]))]
    trials=[]
    for gate in gates:
        cache=scored if gate is None else apply_context_gate(scored,gate,expert.classes if expert else [])
        sweep=[]; bythr={}
        for t in thresholds:
            det=evaluate_cached(val_rows,cache,float(t),match); sm=summarize_details(det); sweep.append({'threshold':float(t),**sm}); bythr[f'{float(t):.6f}']=det
        selected=select_threshold(sweep,target); met=selected is not None
        if selected is None:selected=min(sweep,key=lambda r:(float(r['normal_fpr']),-float(r['end2end_recall_iou_0_3'])))
        t=float(selected['threshold']); details=bythr[f'{t:.6f}']; metrics=core(details,map50,map95); pooled=score(metrics,sw); st=stability(details,sw,sel,int(cfg.get('seed',42))); final=(1-stable_w)*pooled+stable_w*float(st['stability_adjusted_score']); trials.append({'context_gate':gate,'selected_threshold':t,'fpr_constraint_met':met,'metrics':metrics,'pooled_score':pooled,'stability':st,'selection_score':final,'threshold_sweep':sweep,'breakdown_at_selected_threshold':breakdown(details)})
    best=max(trials,key=lambda r:(bool(r['fpr_constraint_met']),float(r['selection_score']),float(r['metrics']['overall_e2e']))); return {**spec,**best,'context_gate_trials':trials if spec.get('use_context_expert') else [],'resolution_contract':{'predict_imgsz':imgsz,'map_imgsz':imgsz,'calibration_imgsz':imgsz}}

def choose(records,sel):
    maxreg=float(sel.get('max_overall_e2e_regression_pp',1.5))/100; compliant=[r for r in records if r['fpr_constraint_met']]; pool=compliant or records; best=max(r['metrics']['overall_e2e'] for r in pool); eligible=[]
    for r in records:
        r['overall_e2e_gap_from_best']=r['metrics']['overall_e2e']-best; r['overall_regression_constraint_met']=r['metrics']['overall_e2e']>=best-maxreg; r['eligible']=(r['fpr_constraint_met'] if compliant else True) and r['overall_regression_constraint_met'];
        if r['eligible']:eligible.append(r)
    if not eligible:eligible=pool
    tie=[str(x) for x in sel.get('tie_break_order',['overall_e2e'])]
    return max(eligible,key=lambda r:tuple([r['selection_score']]+[float(r['metrics'].get(x) if r['metrics'].get(x) is not None else -1) for x in tie])),records

def main()->None:
    ap=argparse.ArgumentParser(description='v1.3 stable VAL-only champion selection: Phase2/weak detector x optional learned context expert.'); ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--thresholds',nargs='*',type=float); ap.add_argument('--device',default=None); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; sel=cfg.get('model_selection',{}) or {}; thresholds=sorted(set(args.thresholds or [float(x) for x in cfg.get('sweep_thresholds',[])]))
    try:
        from ultralytics.utils import SETTINGS; SETTINGS['raytune']=False
    except Exception:pass
    tp=run/'yolo_v13_training.json'; training=json.loads(tp.read_text()); rows=load_eval_rows(run); val=[r for r in rows if r.get('evaluation_split')=='val']; data=run/'yolo_v13_dataset'/'dataset_base.yaml'; records=[]; print('v1.3 stable candidate calibration (VAL only; source-group folds; UNSEEN report-only)')
    for spec in candidate_specs(training,run,cfg):
        rec=calibrate(spec,val,thresholds,cfg,args.device,data); records.append(rec); m=rec['metrics']; st=rec['stability']; p=lambda v:'n/a' if v is None else f'{float(v):.1%}'; print(f"{rec['candidate']:32s} imgsz={rec['imgsz']:4d} conf={rec['selected_threshold']:.2f} E2E={m['overall_e2e']:.1%} FPR={m['normal_fpr']:.1%} fingerLoc={p(m['finger_localization'])} snailCls={p(m['snail_cls_localized'])} veryWeak={p(m['very_weak_e2e'])} mAP95={p(m['map50_95'])} fold={st['fold_score_mean']:.3f}+-{st['fold_score_std']:.3f} score={rec['selection_score']:.4f}")
    champion,records=choose(records,sel); cdir=run/'yolo_v13_runs'/'champion'/'weights'; cdir.mkdir(parents=True,exist_ok=True); cpath=cdir/'best.pt'; shutil.copy2(champion['weights'],cpath); expert_dst=None
    if champion.get('use_context_expert'):
        expert_dst=run/'yolo_v13_runs'/'champion'/'context_expert.pt'; shutil.copy2(champion['context_expert_model'],expert_dst)
    champ={'candidate':champion['candidate'],'source_weights':champion['weights'],'champion_weights':str(cpath.resolve()),'selection_threshold':champion['selected_threshold'],'selection_score':champion['selection_score'],'imgsz':champion['imgsz'],'use_context_expert':bool(champion.get('use_context_expert')),'context_expert_model':str(expert_dst.resolve()) if expert_dst else None,'context_gate':champion.get('context_gate') or {},'metrics':champion['metrics'],'stability':champion['stability'],'resolution_contract':champion['resolution_contract']}; payload={'selection_scope':'val_only_group_stable','unseen_used_for_selection':False,'selection_config':sel,'candidates':records,'champion':champ}; out=run/'yolo_v13_model_selection.json'; out.write_text(json.dumps(payload,indent=2),encoding='utf-8'); training.update({'final_best_weights':str(cpath.resolve()),'final_selection_pending':False,'champion_candidate':champion['candidate'],'champion_imgsz':champion['imgsz'],'champion_use_context_expert':bool(champion.get('use_context_expert')),'champion_context_expert_model':str(expert_dst.resolve()) if expert_dst else None,'champion_context_gate':champion.get('context_gate') or {},'model_selection_report':str(out.resolve())}); tp.write_text(json.dumps(training,indent=2),encoding='utf-8'); print(f"[champion] {champion['candidate']} score={champion['selection_score']:.4f} imgsz={champion['imgsz']} conf={champion['selected_threshold']:.2f} E2E={champion['metrics']['overall_e2e']:.1%} FPR={champion['metrics']['normal_fpr']:.1%} context={bool(champion.get('use_context_expert'))}"); print('champion_weights='+str(cpath)); print('selection_report='+str(out))
if __name__=='__main__':main()
