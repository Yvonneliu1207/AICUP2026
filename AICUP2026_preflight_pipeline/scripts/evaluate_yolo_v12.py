#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from typing import Any
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v12 import apply_pairwise_reclassifier,breakdown,evaluate_cached,load_eval_rows,load_pairwise_bundle,localized_confusion,predict_raw,split_summaries,summarize_details
from yolo_v12_common import CLASSES,load_champion_contract,read_jsonl
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v12.yaml'

def load_real_manifest(path:Path)->list[dict[str,Any]]:
    out=[]
    for i,row in enumerate(read_jsonl(path)):
        p=Path(row['image_path']).expanduser(); p=p if p.is_absolute() else (path.parent/p).resolve(); kind=str(row.get('kind','defect' if row.get('bbox_xyxy') is not None else 'normal')); dtype=str(row.get('defect_type','normal')); bbox=row.get('bbox_xyxy')
        if not p.is_file(): raise SystemExit(f'Real benchmark image missing at row {i+1}: {p}')
        if kind=='defect' and dtype not in CLASSES: raise SystemExit(f'Invalid defect_type row {i+1}: {dtype}')
        out.append({**row,'image_path':str(p),'kind':kind,'defect_type':dtype,'bbox_xyxy':bbox,'evaluation_split':'real','source_group_id':str(row.get('source_group_id','real'))})
    return out

def main()->None:
    ap=argparse.ArgumentParser(description='Evaluate v1.2 champion with exact resolution/reclassifier contract.')
    ap.add_argument('run_dir'); ap.add_argument('--weights',default=None); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--conf',type=float); ap.add_argument('--use-balanced',action='store_true'); ap.add_argument('--iou',type=float); ap.add_argument('--match-iou',type=float,default=.3); ap.add_argument('--real-manifest',default=None); ap.add_argument('--device',default=None); ap.add_argument('--imgsz',type=int,default=None)
    args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; contract=load_champion_contract(run,int(cfg.get('imgsz',768)))
    if args.conf is not None: conf=float(args.conf)
    elif args.use_balanced:
        rec=json.loads((run/'yolo_v12_confidence_sweep.json').read_text(encoding='utf-8')).get('balanced_recommendation'); conf=float(rec['threshold'])
    else: conf=float(cfg.get('confidence_threshold',.30))
    weights=Path(args.weights).expanduser().resolve() if args.weights else Path(contract['weights']).resolve(); imgsz=int(args.imgsz or contract['imgsz']); nms=float(args.iou if args.iou is not None else cfg.get('iou_threshold',.5)); rows=load_eval_rows(run); rows += load_real_manifest(Path(args.real_manifest).expanduser().resolve()) if args.real_manifest else []
    cache=predict_raw(rows,weights,conf,nms,imgsz=imgsz,device=args.device); bundle=load_pairwise_bundle(Path(contract['pairwise_model'])) if contract.get('use_pairwise') and contract.get('pairwise_model') else None; pcfg=dict(cfg.get('pairwise_reclassifier',{}) or {});
    if contract.get('pairwise_probability_threshold') is not None: pcfg['min_reclass_probability']=float(contract['pairwise_probability_threshold'])
    cache=apply_pairwise_reclassifier(rows,cache,bundle,pcfg); details=evaluate_cached(rows,cache,conf,args.match_iou); s=summarize_details(details); splits=split_summaries(details); by=breakdown(details); cm=localized_confusion(details)
    report={'weights':str(weights),'champion_candidate':contract['candidate'],'imgsz':imgsz,'pairwise_enabled':bool(bundle),'confidence_threshold':conf,'nms_iou':nms,'match_iou':args.match_iou,'summary':s,'split_summaries':splits,'breakdown':by,'localized_confusion_matrix':cm,'details':details,'resolution_contract':{'predict_imgsz':imgsz,'evaluation_imgsz':imgsz,'deployment_imgsz':imgsz}}
    out=run/'yolo_v12_evaluation.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(f"all defects={s['defect_n']} normals={s['normal_n']} loc={s['localization_recall_iou_0_3']:.1%} e2e={s['end2end_recall_iou_0_3']:.1%} cls|loc={s['class_accuracy_given_localized']:.1%} fpr={s['normal_fpr']:.1%} imgsz={imgsz} pairwise={bool(bundle)}")
    for n,m in splits.items(): print(f"split={n:7s} defects={m['defect_n']:4d} normals={m['normal_n']:4d} loc={m['localization_recall_iou_0_3']:.1%} e2e={m['end2end_recall_iou_0_3']:.1%} cls|loc={m['class_accuracy_given_localized']:.1%} fpr={m['normal_fpr']:.1%}")
    print('Condition                         N   LocR@.3   E2E@.3  Cls|Loc  IoU(any)'); print('-'*82)
    for k,m in by.items(): print(f"{k:30s} {m['n']:4d} {m['localization_recall_iou_0_3']:9.1%} {m['end2end_recall_iou_0_3']:8.1%} {m['class_accuracy_given_localized']:8.1%} {m['mean_best_iou_any_class']:9.3f}")
    print('report='+str(out))
if __name__=='__main__': main()
