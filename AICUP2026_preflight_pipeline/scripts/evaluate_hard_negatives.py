#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0,str(PROJECT_ROOT))
import cv2, joblib, numpy as np
from aicup_pipeline.agents import _anomaly_features, _predict_with_rejection

def read_jsonl(path:Path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def main():
    ap=argparse.ArgumentParser(description='v0.7 normal hard-negative evaluation using the calibrated detector decision.')
    ap.add_argument('run_dir',nargs='?',default='runs/local_qwen_v07_robust_detector')
    ap.add_argument('--confidence-threshold',type=float,default=None,help='Override calibrated P(any defect) threshold.')
    args=ap.parse_args(); run=Path(args.run_dir)
    manifest=run/'02_generate_synthetic'/'hard_negatives'/'hard_negative_manifest.jsonl'
    candidates=[run/'06_train_smoke_detector'/'robust_detector.joblib',run/'06_train_smoke_detector'/'smoke_detector.joblib']
    model=next((p for p in candidates if p.is_file()),None)
    if not manifest.is_file(): raise SystemExit(f'hard-negative manifest not found: {manifest}')
    if model is None: raise SystemExit('detector model not found under 06_train_smoke_detector')
    bundle=joblib.load(model); clf=bundle['classifier']; bank=bundle['clean_bank']; anomaly=float(bundle['anomaly_threshold'])
    threshold=float(args.confidence_threshold if args.confidence_threshold is not None else bundle.get('defect_probability_threshold',0.65))
    rows=[]
    for item in read_jsonl(manifest):
        image=cv2.imread(item['image_path'],cv2.IMREAD_UNCHANGED)
        vec,bbox,_,features,_=_anomaly_features(image,bank,anomaly)
        pred,conf,defect_score,prob_map=_predict_with_rejection(clf,vec,threshold)
        fp=pred!='normal'
        rows.append({'image_path':item['image_path'],'predicted_type':pred,'confidence':conf,'defect_score':defect_score,'false_positive':fp,'bbox':bbox,'degradations':item.get('robustness_degradations',[]),'class_probabilities':prob_map})
    fp=sum(int(r['false_positive']) for r in rows)
    print(f'hard_negatives={len(rows)} threshold={threshold:.3f} false_positives={fp} false_positive_rate={fp/max(1,len(rows)):.1%}')
    by=defaultdict(lambda:[0,0])
    for r in rows:
        key='+'.join(r['degradations']) or 'none'; by[key][0]+=1; by[key][1]+=int(r['false_positive'])
    for k,(n,f) in sorted(by.items()): print(f'  {k:<48} n={n:>3} fp={f:>3} rate={f/max(1,n):>6.1%}')
    out=run/'09_evaluate'/'hard_negative_report.json'; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'count':len(rows),'defect_probability_threshold':threshold,'false_positives':fp,'false_positive_rate':fp/max(1,len(rows)),'by_condition':{k:{'count':n,'false_positives':f,'false_positive_rate':f/max(1,n)} for k,(n,f) in by.items()},'rows':rows},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'report={out}')
if __name__=='__main__': main()
