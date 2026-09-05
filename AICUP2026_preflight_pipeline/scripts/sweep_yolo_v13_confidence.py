#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v13 import apply_context_contract,evaluate_cached,load_eval_rows,predict_raw,select_threshold,summarize_details
from yolo_v13_common import load_champion_contract
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v13.yaml'
def main()->None:
    ap=argparse.ArgumentParser(description='v1.3 VAL-only calibration using the exact detector/context-expert champion contract.'); ap.add_argument('run_dir'); ap.add_argument('--weights'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--thresholds',nargs='*',type=float); ap.add_argument('--match-iou',type=float,default=.3); ap.add_argument('--device',default=None); ap.add_argument('--imgsz',type=int); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text()) or {}; contract=load_champion_contract(run,int(cfg.get('imgsz',768))); thresholds=sorted(set(args.thresholds or [float(x) for x in cfg.get('sweep_thresholds',[])])); weights=Path(args.weights).expanduser().resolve() if args.weights else Path(contract['weights']).resolve(); imgsz=int(args.imgsz or contract['imgsz']); rows=load_eval_rows(run); cal=[r for r in rows if r.get('evaluation_split')==str(cfg.get('calibration_split','val'))]; unseen=[r for r in rows if r.get('evaluation_split')=='unseen']; minc=max(.001,min(thresholds)); nms=float(cfg.get('iou_threshold',.5)); cc=apply_context_contract(cal,predict_raw(cal,weights,minc,nms,imgsz=imgsz,device=args.device),contract,cfg,args.device); uc=apply_context_contract(unseen,predict_raw(unseen,weights,minc,nms,imgsz=imgsz,device=args.device),contract,cfg,args.device) if unseen else []
    res=[]; ub={}; print(f"Calibration split: val; champion={contract['candidate']} imgsz={imgsz} context={contract.get('use_context_expert',False)} (unseen report-only)"); print('Threshold  ValE2E  ValFPR  UnseenE2E  UnseenFPR'); print('-'*58)
    for t in thresholds:
        cs=summarize_details(evaluate_cached(cal,cc,t,args.match_iou)); us=summarize_details(evaluate_cached(unseen,uc,t,args.match_iou)) if unseen else None; res.append({'threshold':t,**cs}); ub[f'{t:.6f}']=us; print(f"{t:9.2f} {cs['end2end_recall_iou_0_3']:7.1%} {cs['normal_fpr']:7.1%} {(us['end2end_recall_iou_0_3'] if us else 0):10.1%} {(us['normal_fpr'] if us else 0):10.1%}")
    bal=select_threshold(res,float(cfg.get('normal_fpr_target',.05))); strict=select_threshold(res,float(cfg.get('normal_fpr_strict_target',.02))); attach=lambda r:None if not r else {**r,'unseen_at_selected_threshold':ub.get(f"{float(r['threshold']):.6f}")}; payload={'weights':str(weights),'champion_candidate':contract['candidate'],'imgsz':imgsz,'context_expert_enabled':bool(contract.get('use_context_expert')),'context_gate':contract.get('context_gate') or {},'calibration_split':'val','balanced_recommendation':attach(bal),'strict_recommendation':attach(strict),'calibration_sweep':res,'unseen_by_threshold':ub}; out=run/'yolo_v13_confidence_sweep.json'; out.write_text(json.dumps(payload,indent=2))
    if bal:
        u=payload['balanced_recommendation']['unseen_at_selected_threshold']; print(f"[balanced] conf={bal['threshold']:.2f} val_e2e={bal['end2end_recall_iou_0_3']:.1%} val_fpr={bal['normal_fpr']:.1%} unseen_e2e={u['end2end_recall_iou_0_3']:.1%} unseen_fpr={u['normal_fpr']:.1%}")
    if strict:
        u=payload['strict_recommendation']['unseen_at_selected_threshold']; print(f"[strict] conf={strict['threshold']:.2f} val_e2e={strict['end2end_recall_iou_0_3']:.1%} val_fpr={strict['normal_fpr']:.1%} unseen_e2e={u['end2end_recall_iou_0_3']:.1%} unseen_fpr={u['normal_fpr']:.1%}")
    print('report='+str(out))
if __name__=='__main__':main()
