#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import yaml

from yolo_eval_helper_v10 import evaluate_cached, load_eval_rows, predict_raw, select_threshold, summarize_details

ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v10.yaml'


def main() -> None:
    ap=argparse.ArgumentParser(description='Calibrate v1.0 confidence on val groups only; report unseen without tuning on it.')
    ap.add_argument('run_dir'); ap.add_argument('--weights',default=None); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--thresholds',nargs='*',type=float,default=None); ap.add_argument('--match-iou',type=float,default=.3)
    args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cfgp=Path(args.config).expanduser(); cfgp=cfgp if cfgp.is_absolute() else (ROOT/cfgp).resolve(); cfg=yaml.safe_load(cfgp.read_text(encoding='utf-8')) or {}
    thresholds=sorted(set(args.thresholds or [float(x) for x in cfg.get('sweep_thresholds',[.05,.1,.15,.2,.25,.3,.4,.5])]))
    weights=Path(args.weights).expanduser().resolve() if args.weights else run/'yolo_v10_runs'/'phase3_fine_line'/'weights'/'best.pt'
    rows=load_eval_rows(run); calibration_split=str(cfg.get('calibration_split','val')); cal_rows=[r for r in rows if r.get('evaluation_split')==calibration_split]; unseen_rows=[r for r in rows if r.get('evaluation_split')=='unseen']
    if not cal_rows: raise SystemExit(f'No calibration rows for split={calibration_split}')
    min_conf=max(.001,min(thresholds)); cal_cache=predict_raw(cal_rows,weights,min_conf,float(cfg.get('iou_threshold',.5))); unseen_cache=predict_raw(unseen_rows,weights,min_conf,float(cfg.get('iou_threshold',.5))) if unseen_rows else []
    results=[]; unseen_by_threshold={}
    print(f'Calibration split: {calibration_split} (unseen is report-only)')
    print('Threshold  ValE2E  ValFPR  UnseenE2E  UnseenFPR')
    print('-'*58)
    for t in thresholds:
        cs=summarize_details(evaluate_cached(cal_rows,cal_cache,t,args.match_iou)); us=summarize_details(evaluate_cached(unseen_rows,unseen_cache,t,args.match_iou)) if unseen_rows else None
        row={'threshold':t,**cs}; results.append(row); unseen_by_threshold[f'{t:.6f}']=us
        print(f"{t:9.2f} {cs['end2end_recall_iou_0_3']:7.1%} {cs['normal_fpr']:7.1%} {(us['end2end_recall_iou_0_3'] if us else 0):10.1%} {(us['normal_fpr'] if us else 0):10.1%}")
    balanced=select_threshold(results,float(cfg.get('normal_fpr_target',.05))); strict=select_threshold(results,float(cfg.get('normal_fpr_strict_target',.02)))
    def attach_unseen(rec):
        if not rec: return None
        return {**rec,'unseen_at_selected_threshold':unseen_by_threshold.get(f"{float(rec['threshold']):.6f}")}
    payload={'weights':str(weights),'calibration_split':calibration_split,'normal_fpr_target':float(cfg.get('normal_fpr_target',.05)),'normal_fpr_strict_target':float(cfg.get('normal_fpr_strict_target',.02)),'balanced_recommendation':attach_unseen(balanced),'strict_recommendation':attach_unseen(strict),'calibration_sweep':results,'unseen_by_threshold':unseen_by_threshold}
    out=run/'yolo_v10_confidence_sweep.json'; out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    if balanced:
        u=payload['balanced_recommendation']['unseen_at_selected_threshold']; print(f"[balanced] conf={balanced['threshold']:.2f} val_e2e={balanced['end2end_recall_iou_0_3']:.1%} val_fpr={balanced['normal_fpr']:.1%} unseen_e2e={u['end2end_recall_iou_0_3']:.1%} unseen_fpr={u['normal_fpr']:.1%}")
    if strict:
        u=payload['strict_recommendation']['unseen_at_selected_threshold']; print(f"[strict]   conf={strict['threshold']:.2f} val_e2e={strict['end2end_recall_iou_0_3']:.1%} val_fpr={strict['normal_fpr']:.1%} unseen_e2e={u['end2end_recall_iou_0_3']:.1%} unseen_fpr={u['normal_fpr']:.1%}")
    print('report='+str(out))


if __name__=='__main__': main()
