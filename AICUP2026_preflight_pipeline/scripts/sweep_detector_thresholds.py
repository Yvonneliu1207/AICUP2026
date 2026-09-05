#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0,str(PROJECT_ROOT))
import cv2,joblib,numpy as np
from aicup_pipeline.agents import _anomaly_features,_predict_with_rejection
from aicup_pipeline.utils import read_jsonl

def main():
    ap=argparse.ArgumentParser(description='Sweep v0.7 P(any defect) threshold on defect eval + hard negatives.')
    ap.add_argument('run_dir',nargs='?',default='runs/local_qwen_v07_robust_detector')
    ap.add_argument('--thresholds',default='0.40,0.50,0.60,0.65,0.70,0.75,0.80,0.85,0.90')
    args=ap.parse_args(); run=Path(args.run_dir)
    model=run/'06_train_smoke_detector'/'robust_detector.joblib'; bundle=joblib.load(model)
    clf=bundle['classifier']; bank=bundle['clean_bank']; anomaly=float(bundle['anomaly_threshold'])
    defect=[r for r in read_jsonl(run/'03_quality_gate'/'accepted_manifest.jsonl') if r.get('split')=='test']
    normal=read_jsonl(run/'02_generate_synthetic'/'hard_negatives'/'hard_negative_manifest.jsonl')
    def score_row(r):
        im=cv2.imread(r['image_path'],cv2.IMREAD_UNCHANGED); vec,*_=_anomaly_features(im,bank,anomaly)
        probs=clf.predict_proba(vec.reshape(1,-1))[0]; pm={str(c):float(p) for c,p in zip(clf.classes_,probs)}
        return 1.0-pm.get('normal',0.0), max((pm.get(str(c),0.0),str(c)) for c in clf.classes_ if str(c)!='normal')[1]
    defect_scored=[(r,*score_row(r)) for r in defect]; normal_scores=[score_row(r)[0] for r in normal]
    print(f"{'Threshold':>9} {'DefectRecall':>13} {'ClassAcc':>10} {'NormalFPR':>10}")
    print('-'*46); rows=[]
    for t in [float(x) for x in args.thresholds.split(',') if x.strip()]:
        detected=[x for x in defect_scored if x[1]>=t]; recall=len(detected)/max(1,len(defect_scored)); acc=sum(x[2]==x[0]['defect_type'] and x[1]>=t for x in defect_scored)/max(1,len(defect_scored)); fpr=sum(s>=t for s in normal_scores)/max(1,len(normal_scores))
        print(f'{t:9.2f} {recall:12.1%} {acc:9.1%} {fpr:9.1%}'); rows.append({'threshold':t,'defect_recall':recall,'class_accuracy_with_rejection':acc,'normal_fpr':fpr})
    out=run/'09_evaluate'/'threshold_sweep.json'; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(rows,indent=2),encoding='utf-8'); print(f'report={out}')
if __name__=='__main__': main()
