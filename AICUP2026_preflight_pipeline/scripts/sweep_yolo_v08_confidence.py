#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
from scripts_eval_helper_v08 import load_eval_rows, predict_rows, summarize

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--weights',default=None); ap.add_argument('--thresholds',nargs='*',type=float,default=[.05,.10,.15,.20,.25,.30,.40,.50,.60]); args=ap.parse_args(); run=Path(args.run_dir); weights=Path(args.weights) if args.weights else run/'yolo_v08_runs'/'robust_detector'/'weights'/'best.pt'
    rows=load_eval_rows(run); print('Threshold  DefectClsAcc  Recall@.3  NormalFPR') ; print('-'*52); result=[]
    for t in args.thresholds:
        d=predict_rows(rows,weights,t); s=summarize(d); result.append({'threshold':t,**s}); print(f"{t:9.2f} {s['defect_class_accuracy']:12.1%} {s['defect_recall_iou_0_3']:10.1%} {s['normal_fpr']:10.1%}")
    out=run/'yolo_v08_confidence_sweep.json'; out.write_text(json.dumps(result,indent=2)); print('report='+str(out))
if __name__=='__main__': main()
