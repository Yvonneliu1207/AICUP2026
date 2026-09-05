#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v13 import apply_context_contract,evaluate_cached,predict_raw,summarize_details
from yolo_v13_common import load_champion_contract,read_jsonl
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v13.yaml'
def selected_conf(run,cfg):
    p=run/'yolo_v13_confidence_sweep.json'
    if p.exists():
        r=json.loads(p.read_text()).get('balanced_recommendation')
        if r:return float(r['threshold'])
    return float(cfg.get('confidence_threshold',.3))
def main()->None:
    ap=argparse.ArgumentParser(description='Evaluate v1.3 systematic mixed matrix with exact champion context contract.'); ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--weights'); ap.add_argument('--conf',type=float); ap.add_argument('--device',default=None); ap.add_argument('--imgsz',type=int); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text()) or {}; contract=load_champion_contract(run,int(cfg.get('imgsz',768))); rows=read_jsonl(run/'yolo_v13_mixed_matrix'/'metadata.jsonl'); weights=Path(args.weights).expanduser().resolve() if args.weights else Path(contract['weights']).resolve(); conf=float(args.conf if args.conf is not None else selected_conf(run,cfg)); imgsz=int(args.imgsz or contract['imgsz']); cache=apply_context_contract(rows,predict_raw(rows,weights,max(.001,conf),float(cfg.get('iou_threshold',.5)),imgsz=imgsz,device=args.device),contract,cfg,args.device); details=evaluate_cached(rows,cache,conf,.3); overall=summarize_details(details); buckets=defaultdict(list)
    for d in details:buckets[d['pair']].append(d);buckets['primary:'+d['defect_type']].append(d)
    by={k:summarize_details(v) for k,v in sorted(buckets.items())}; report={'weights':str(weights),'champion_candidate':contract['candidate'],'imgsz':imgsz,'context_expert_enabled':bool(contract.get('use_context_expert')),'confidence_threshold':conf,'summary':overall,'breakdown':by,'details':details}; out=run/'yolo_v13_mixed_matrix_evaluation.json'; out.write_text(json.dumps(report,indent=2)); print(f"mixed_matrix n={overall['defect_n']} loc={overall['localization_recall_iou_0_3']:.1%} e2e={overall['end2end_recall_iou_0_3']:.1%} cls|loc={overall['class_accuracy_given_localized']:.1%} iou={overall['mean_best_iou_any_class']:.3f} imgsz={imgsz} context={bool(contract.get('use_context_expert'))}"); print('Primary class              N      E2E   Cls|Loc')
    for k,m in by.items():
        if k.startswith('primary:'):print(f"{k[8:]:22s} {m['defect_n']:4d} {m['end2end_recall_iou_0_3']:8.1%} {m['class_accuracy_given_localized']:9.1%}")
    print('report='+str(out))
if __name__=='__main__':main()
