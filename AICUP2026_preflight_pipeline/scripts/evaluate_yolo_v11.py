#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from typing import Any

import yaml

from yolo_eval_helper_v11 import breakdown, evaluate_cached, load_eval_rows, localized_confusion, predict_raw, split_summaries, summarize_details
from yolo_v11_common import CLASSES, read_jsonl

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CONFIG=ROOT/'configs'/'yolo.v11.yaml'


def load_real_manifest(path: Path) -> list[dict[str,Any]]:
    rows=read_jsonl(path); out=[]
    for i,row in enumerate(rows):
        p=Path(row['image_path']).expanduser()
        if not p.is_absolute(): p=(path.parent/p).resolve()
        if not p.is_file(): raise SystemExit(f'Real benchmark image missing at row {i+1}: {p}')
        kind=str(row.get('kind','defect' if row.get('bbox_xyxy') is not None else 'normal'))
        if kind not in {'defect','normal'}: raise SystemExit(f'Invalid kind at row {i+1}: {kind}')
        dtype=str(row.get('defect_type','normal'))
        if kind=='defect' and dtype not in CLASSES: raise SystemExit(f'Invalid defect_type at row {i+1}: {dtype}')
        bbox=row.get('bbox_xyxy')
        if kind=='defect' and (not isinstance(bbox,list) or len(bbox)!=4): raise SystemExit(f'Defect row {i+1} requires bbox_xyxy [x1,y1,x2,y2].')
        out.append({**row,'image_path':str(p),'kind':kind,'defect_type':dtype,'bbox_xyxy':bbox,'evaluation_split':'real'})
    return out


def main() -> None:
    ap=argparse.ArgumentParser(description='Evaluate v1.1 on group-val, unseen-background holdout, and optional real EL benchmark.')
    ap.add_argument('run_dir'); ap.add_argument('--weights',default=None); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--conf',type=float,default=None); ap.add_argument('--use-balanced',action='store_true',help='Use balanced threshold from yolo_v11_confidence_sweep.json.'); ap.add_argument('--iou',type=float,default=None); ap.add_argument('--match-iou',type=float,default=.3); ap.add_argument('--real-manifest',default=None)
    args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve(); cfg_path=Path(args.config).expanduser(); cfg_path=cfg_path if cfg_path.is_absolute() else (ROOT/cfg_path).resolve(); cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}
    
    if args.conf is not None:
        conf=float(args.conf)
    elif args.use_balanced:
        sweep_path=run/'yolo_v11_confidence_sweep.json'
        if not sweep_path.exists(): raise SystemExit(f'Missing {sweep_path}; run sweep_yolo_v11_confidence.py first.')
        rec=json.loads(sweep_path.read_text(encoding='utf-8')).get('balanced_recommendation')
        if not rec: raise SystemExit('No balanced recommendation is available.')
        conf=float(rec['threshold'])
    else:
        conf=float(cfg.get('confidence_threshold',.15))
    nms=float(args.iou if args.iou is not None else cfg.get('iou_threshold',.5))
    weights=Path(args.weights).expanduser().resolve() if args.weights else run/'yolo_v11_runs'/'champion'/'weights'/'best.pt'
    if not weights.exists(): raise SystemExit(f'Missing champion weights: {weights}. Run select_yolo_v11_champion.py after training.')
    rows=load_eval_rows(run)
    if args.real_manifest: rows += load_real_manifest(Path(args.real_manifest).expanduser().resolve())
    cache=predict_raw(rows,weights,min_conf=conf,nms_iou=nms); details=evaluate_cached(rows,cache,threshold=conf,match_iou=args.match_iou)
    summary=summarize_details(details); splits=split_summaries(details); by=breakdown(details); confusion=localized_confusion(details)
    report={'weights':str(weights),'confidence_threshold':conf,'nms_iou':nms,'match_iou':args.match_iou,'summary':summary,'split_summaries':splits,'breakdown':by,'localized_confusion_matrix':confusion,'details':details}
    out=run/'yolo_v11_evaluation.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"all defects={summary['defect_n']} normals={summary['normal_n']} loc={summary['localization_recall_iou_0_3']:.1%} e2e={summary['end2end_recall_iou_0_3']:.1%} cls|loc={summary['class_accuracy_given_localized']:.1%} fpr={summary['normal_fpr']:.1%}")
    for s,m in splits.items(): print(f"split={s:7s} defects={m['defect_n']:4d} normals={m['normal_n']:4d} loc={m['localization_recall_iou_0_3']:.1%} e2e={m['end2end_recall_iou_0_3']:.1%} cls|loc={m['class_accuracy_given_localized']:.1%} fpr={m['normal_fpr']:.1%}")
    print('Condition                         N   LocR@.3   E2E@.3  Cls|Loc  IoU(any)')
    print('-'*82)
    for key,m in by.items(): print(f"{key:30s} {m['n']:4d} {m['localization_recall_iou_0_3']:9.1%} {m['end2end_recall_iou_0_3']:8.1%} {m['class_accuracy_given_localized']:8.1%} {m['mean_best_iou_any_class']:9.3f}")
    print('report='+str(out))


if __name__=='__main__': main()
