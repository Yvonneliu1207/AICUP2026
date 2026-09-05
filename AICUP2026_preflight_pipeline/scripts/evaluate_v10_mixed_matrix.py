#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import yaml

from yolo_eval_helper_v10 import evaluate_cached,predict_raw,summarize_details
from yolo_v10_common import read_jsonl

ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v10.yaml'


def selected_conf(run: Path,cfg: dict) -> float:
    sweep=run/'yolo_v10_confidence_sweep.json'
    if sweep.exists():
        p=json.loads(sweep.read_text(encoding='utf-8')); rec=p.get('balanced_recommendation')
        if rec: return float(rec['threshold'])
    return float(cfg.get('confidence_threshold',.15))


def main() -> None:
    ap=argparse.ArgumentParser(description='Evaluate systematic v1.0 mixed-defect matrix.')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--weights',default=None); ap.add_argument('--conf',type=float,default=None); args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve(); cfgp=Path(args.config).expanduser(); cfgp=cfgp if cfgp.is_absolute() else (ROOT/cfgp).resolve(); cfg=yaml.safe_load(cfgp.read_text(encoding='utf-8')) or {}
    rows=read_jsonl(run/'yolo_v10_mixed_matrix'/'metadata.jsonl'); weights=Path(args.weights).expanduser().resolve() if args.weights else run/'yolo_v10_runs'/'phase3_fine_line'/'weights'/'best.pt'; conf=float(args.conf if args.conf is not None else selected_conf(run,cfg))
    cache=predict_raw(rows,weights,min_conf=max(.001,conf),nms_iou=float(cfg.get('iou_threshold',.5))); details=evaluate_cached(rows,cache,conf,.3); overall=summarize_details(details)
    buckets=defaultdict(list)
    for d in details: buckets[d['pair']].append(d); buckets['primary:'+d['defect_type']].append(d)
    by={k:summarize_details(v) for k,v in sorted(buckets.items())}; report={'weights':str(weights),'confidence_threshold':conf,'summary':overall,'breakdown':by,'details':details}; out=run/'yolo_v10_mixed_matrix_evaluation.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"mixed_matrix n={overall['defect_n']} loc={overall['localization_recall_iou_0_3']:.1%} e2e={overall['end2end_recall_iou_0_3']:.1%} cls|loc={overall['class_accuracy_given_localized']:.1%} iou={overall['mean_best_iou_any_class']:.3f}")
    print('Primary class              N      E2E   Cls|Loc')
    for k,m in by.items():
        if k.startswith('primary:'): print(f"{k[8:]:22s} {m['defect_n']:4d} {m['end2end_recall_iou_0_3']:8.1%} {m['class_accuracy_given_localized']:9.1%}")
    print('report='+str(out))


if __name__=='__main__': main()
