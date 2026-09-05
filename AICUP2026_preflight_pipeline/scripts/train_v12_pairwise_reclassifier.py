#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_eval_helper_v12 import extract_pairwise_features
from yolo_v12_common import read_jsonl

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CONFIG=ROOT/'configs'/'yolo.v12.yaml'


def _matrix(y_true:list[str],y_pred:list[str],classes:list[str])->dict[str,dict[str,int]]:
    cm=confusion_matrix(y_true,y_pred,labels=classes)
    return {a:{b:int(cm[i,j]) for j,b in enumerate(classes)} for i,a in enumerate(classes)}


def main()->None:
    ap=argparse.ArgumentParser(description='Train v1.2 crop-level fine-line reclassifier (HOG + morphology + RBF SVM).')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG))
    args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve()
    cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve()
    cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; pcfg=cfg.get('pairwise_reclassifier',{}) or {}
    root=run/'yolo_v12_pairwise'; rows=read_jsonl(root/'metadata.jsonl')
    classes=[str(x) for x in pcfg.get('classes',['finger_failure','micro_crack','snail_trail'])]
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='val']; unseen=[r for r in rows if r['split']=='unseen']
    if len({r['defect_type'] for r in train})<2: raise SystemExit('Pairwise training requires at least two fine-line classes.')

    def variants(img: np.ndarray, repeats: int) -> list[np.ndarray]:
        out=[img]
        if repeats >= 2: out.append(cv2.flip(img,1))
        if repeats >= 3: out.append(cv2.flip(img,0))
        if repeats >= 4:
            g=np.clip((img.astype(np.float32)/255.0)**0.92*255.0,0,255).astype(np.uint8); out.append(g)
        if repeats >= 5:
            g=np.clip((img.astype(np.float32)/255.0)**1.08*255.0,0,255).astype(np.uint8); out.append(g)
        return out[:max(1,repeats)]
    def xy(items:list[dict[str,Any]], augment: bool=False)->tuple[np.ndarray,list[str]]:
        feats=[]; labels=[]; reps=max(1,int(pcfg.get('augment_repeats',4))) if augment else 1
        for r in items:
            img=cv2.imread(str(r['crop_path']),cv2.IMREAD_GRAYSCALE)
            if img is None: raise RuntimeError(f"Cannot read {r['crop_path']}")
            for v in variants(img,reps):
                feats.append(extract_pairwise_features(v,pcfg)); labels.append(str(r['defect_type']))
        return np.stack(feats),labels
    Xtr,ytr=xy(train,augment=True); Xv,yv=xy(val); Xu,yu=xy(unseen)
    model=Pipeline([('scale',StandardScaler()),('svc',SVC(C=float(pcfg.get('svm_c',3.0)),kernel=str(pcfg.get('svm_kernel','rbf')),gamma=str(pcfg.get('svm_gamma','scale')),probability=True,class_weight='balanced',random_state=int(cfg.get('seed',42))))])
    model.fit(Xtr,ytr)
    pv=model.predict(Xv).tolist() if len(val) else []; pu=model.predict(Xu).tolist() if len(unseen) else []
    report={'train_unique_n':len(train),'train_feature_n':len(ytr),'augment_repeats':int(pcfg.get('augment_repeats',4)),'val_n':len(val),'unseen_n':len(unseen),'classes':classes,'feature_dim':int(Xtr.shape[1]),'val_accuracy':accuracy_score(yv,pv) if yv else None,'unseen_accuracy':accuracy_score(yu,pu) if yu else None,'val_confusion':_matrix(yv,pv,classes) if yv else {},'unseen_confusion':_matrix(yu,pu,classes) if yu else {}}
    bundle={'model':model,'classes':classes,'feature_config':pcfg,'training_report':report}
    model_path=root/'pairwise_reclassifier.joblib'; joblib.dump(bundle,model_path)
    (root/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('pairwise_model='+str(model_path))

if __name__=='__main__': main()
