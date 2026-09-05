#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v12 import apply_pairwise_reclassifier,evaluate_cached,load_pairwise_bundle,predict_raw,summarize_details
from yolo_v12_common import load_champion_contract,read_jsonl
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v12.yaml'
def selected_conf(run:Path,cfg:dict)->float:
    p=run/'yolo_v12_confidence_sweep.json'
    if p.exists():
        rec=json.loads(p.read_text(encoding='utf-8')).get('balanced_recommendation')
        if rec:return float(rec['threshold'])
    return float(cfg.get('confidence_threshold',.30))
def main()->None:
    ap=argparse.ArgumentParser(description='Evaluate v1.2 systematic mixed matrix with exact champion contract.'); ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--weights',default=None); ap.add_argument('--conf',type=float); ap.add_argument('--device',default=None); ap.add_argument('--imgsz',type=int,default=None); args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; contract=load_champion_contract(run,int(cfg.get('imgsz',768))); rows=read_jsonl(run/'yolo_v12_mixed_matrix'/'metadata.jsonl'); weights=Path(args.weights).expanduser().resolve() if args.weights else Path(contract['weights']).resolve(); conf=float(args.conf if args.conf is not None else selected_conf(run,cfg)); imgsz=int(args.imgsz or contract['imgsz'])
    cache=predict_raw(rows,weights,max(.001,conf),float(cfg.get('iou_threshold',.5)),imgsz=imgsz,device=args.device); bundle=load_pairwise_bundle(Path(contract['pairwise_model'])) if contract.get('use_pairwise') and contract.get('pairwise_model') else None; pcfg=dict(cfg.get('pairwise_reclassifier',{}) or {});
    if contract.get('pairwise_probability_threshold') is not None: pcfg['min_reclass_probability']=float(contract['pairwise_probability_threshold'])
    cache=apply_pairwise_reclassifier(rows,cache,bundle,pcfg); details=evaluate_cached(rows,cache,conf,.3); overall=summarize_details(details); buckets=defaultdict(list)
    for d in details: buckets[d['pair']].append(d); buckets['primary:'+d['defect_type']].append(d)
    by={k:summarize_details(v) for k,v in sorted(buckets.items())}; report={'weights':str(weights),'champion_candidate':contract['candidate'],'imgsz':imgsz,'pairwise_enabled':bool(bundle),'confidence_threshold':conf,'summary':overall,'breakdown':by,'details':details}; out=run/'yolo_v12_mixed_matrix_evaluation.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(f"mixed_matrix n={overall['defect_n']} loc={overall['localization_recall_iou_0_3']:.1%} e2e={overall['end2end_recall_iou_0_3']:.1%} cls|loc={overall['class_accuracy_given_localized']:.1%} iou={overall['mean_best_iou_any_class']:.3f} imgsz={imgsz} pairwise={bool(bundle)}"); print('Primary class              N      E2E   Cls|Loc')
    for k,m in by.items():
        if k.startswith('primary:'): print(f"{k[8:]:22s} {m['defect_n']:4d} {m['end2end_recall_iou_0_3']:8.1%} {m['class_accuracy_given_localized']:9.1%}")
    print('report='+str(out))
if __name__=='__main__':main()
