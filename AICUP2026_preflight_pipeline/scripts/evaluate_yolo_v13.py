#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from typing import Any
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v13 import apply_context_contract,breakdown,evaluate_cached,load_eval_rows,localized_confusion,predict_raw,split_summaries,summarize_details
from yolo_v13_common import CLASSES,load_champion_contract,read_jsonl
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v13.yaml'
def real_rows(path:Path)->list[dict[str,Any]]:
    out=[]
    for i,r in enumerate(read_jsonl(path)):
        p=Path(r['image_path']).expanduser(); p=p if p.is_absolute() else (path.parent/p).resolve(); kind=str(r.get('kind','defect' if r.get('bbox_xyxy') is not None else 'normal')); dtype=str(r.get('defect_type','normal'))
        if not p.is_file(): raise SystemExit(f'Real image missing row {i+1}: {p}')
        if kind=='defect' and dtype not in CLASSES: raise SystemExit(f'Invalid defect_type row {i+1}: {dtype}')
        out.append({**r,'image_path':str(p),'kind':kind,'defect_type':dtype,'evaluation_split':'real','source_group_id':str(r.get('source_group_id','real'))})
    return out
def main()->None:
    ap=argparse.ArgumentParser(description='Evaluate v1.3 champion with exact detector/context-expert contract.'); ap.add_argument('run_dir'); ap.add_argument('--weights'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--conf',type=float); ap.add_argument('--use-balanced',action='store_true'); ap.add_argument('--iou',type=float); ap.add_argument('--match-iou',type=float,default=.3); ap.add_argument('--real-manifest'); ap.add_argument('--device',default=None); ap.add_argument('--imgsz',type=int); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text()) or {}; contract=load_champion_contract(run,int(cfg.get('imgsz',768)))
    if args.conf is not None:conf=float(args.conf)
    elif args.use_balanced: conf=float(json.loads((run/'yolo_v13_confidence_sweep.json').read_text())['balanced_recommendation']['threshold'])
    else:conf=float(cfg.get('confidence_threshold',.3))
    weights=Path(args.weights).expanduser().resolve() if args.weights else Path(contract['weights']).resolve(); imgsz=int(args.imgsz or contract['imgsz']); nms=float(args.iou if args.iou is not None else cfg.get('iou_threshold',.5)); rows=load_eval_rows(run); rows+=real_rows(Path(args.real_manifest).expanduser().resolve()) if args.real_manifest else []; cache=apply_context_contract(rows,predict_raw(rows,weights,conf,nms,imgsz=imgsz,device=args.device),contract,cfg,args.device); details=evaluate_cached(rows,cache,conf,args.match_iou); s=summarize_details(details); splits=split_summaries(details); by=breakdown(details); cm=localized_confusion(details); report={'weights':str(weights),'champion_candidate':contract['candidate'],'imgsz':imgsz,'context_expert_enabled':bool(contract.get('use_context_expert')),'context_gate':contract.get('context_gate') or {},'confidence_threshold':conf,'summary':s,'split_summaries':splits,'breakdown':by,'localized_confusion_matrix':cm,'details':details}; out=run/'yolo_v13_evaluation.json'; out.write_text(json.dumps(report,indent=2)); print(f"all defects={s['defect_n']} normals={s['normal_n']} loc={s['localization_recall_iou_0_3']:.1%} e2e={s['end2end_recall_iou_0_3']:.1%} cls|loc={s['class_accuracy_given_localized']:.1%} fpr={s['normal_fpr']:.1%} imgsz={imgsz} context={bool(contract.get('use_context_expert'))}")
    for n,m in splits.items():print(f"split={n:7s} defects={m['defect_n']:4d} normals={m['normal_n']:4d} loc={m['localization_recall_iou_0_3']:.1%} e2e={m['end2end_recall_iou_0_3']:.1%} cls|loc={m['class_accuracy_given_localized']:.1%} fpr={m['normal_fpr']:.1%}")
    print('Condition                         N   LocR@.3   E2E@.3  Cls|Loc  IoU(any)'); print('-'*82)
    for k,m in by.items(): print(f"{k:30s} {m['n']:4d} {m['localization_recall_iou_0_3']:9.1%} {m['end2end_recall_iou_0_3']:8.1%} {m['class_accuracy_given_localized']:8.1%} {m['mean_best_iou_any_class']:9.3f}")
    print('report='+str(out))
if __name__=='__main__':main()
