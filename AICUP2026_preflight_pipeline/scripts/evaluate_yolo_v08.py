#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
import yaml

CLASSES=['broken_cell','dead_cell','delamination','discoloration','finger_failure','hotspot','micro_crack','pid','snail_trail','solder_failure']

def read_jsonl(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3]); inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]); u=aa+bb-inter; return inter/u if u else 0.0

def labels(row):
    p=[]
    prof=str(row.get('robustness_profile') or 'nominal'); p.append(prof)
    p.extend(str(x) for x in row.get('robustness_degradations',[]) or [])
    if row.get('secondary_type'): p.append('mixed_defect'); p.append('mixed:'+str(row['secondary_type']))
    s=row.get('robustness_scale')
    if s is not None: s=float(s); p.append('scale:small' if s<.8 else 'scale:large' if s>1.15 else 'scale:nominal')
    return sorted(set(p))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--weights',default=None); ap.add_argument('--conf',type=float,default=None); ap.add_argument('--iou',type=float,default=None); args=ap.parse_args(); run=Path(args.run_dir)
    cfg=yaml.safe_load(Path('configs/yolo.v08.yaml').read_text()); conf=args.conf if args.conf is not None else float(cfg.get('confidence_threshold',.25)); nms_iou=args.iou if args.iou is not None else float(cfg.get('iou_threshold',.5)); weights=Path(args.weights) if args.weights else run/'yolo_v08_runs'/'robust_detector'/'weights'/'best.pt'
    try: from ultralytics import YOLO
    except ImportError: raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')
    model=YOLO(str(weights)); rows=[r for r in read_jsonl(run/'yolo_v08_dataset'/'metadata.jsonl') if r['split']=='val']; details=[]
    for r in rows:
        res=model.predict(source=r['image_path'],conf=conf,iou=nms_iou,verbose=False)[0]; preds=[]
        if res.boxes is not None:
            for xy,cf,cl in zip(res.boxes.xyxy.cpu().tolist(),res.boxes.conf.cpu().tolist(),res.boxes.cls.cpu().tolist()): preds.append({'bbox':[float(x) for x in xy],'confidence':float(cf),'class_id':int(cl),'type':CLASSES[int(cl)]})
        if r['kind']=='normal':
            details.append({**r,'predictions':preds,'false_positive':len(preds)>0,'class_correct':len(preds)==0,'detected_iou_0_3':len(preds)==0,'best_iou':None})
        else:
            gt=r['bbox_xyxy']; best=max((iou(p['bbox'],gt) for p in preds if p['type']==r['defect_type']),default=0.0); class_ok=any(p['type']==r['defect_type'] for p in preds); details.append({**r,'predictions':preds,'false_positive':False,'class_correct':class_ok,'detected_iou_0_3':best>=.3,'best_iou':best})
    defect=[d for d in details if d['kind']=='defect']; normal=[d for d in details if d['kind']=='normal']
    buckets=defaultdict(list)
    for d in defect:
        buckets['overall'].append(d); buckets['class:'+d['defect_type']].append(d)
        for lab in labels(d): buckets[lab].append(d)
    breakdown={}
    for k,v in sorted(buckets.items()): breakdown[k]={'n':len(v),'class_accuracy':sum(x['class_correct'] for x in v)/len(v),'mean_iou':sum(x['best_iou'] or 0 for x in v)/len(v),'recall_iou_0_3':sum(x['detected_iou_0_3'] for x in v)/len(v)}
    report={'weights':str(weights.resolve()),'conf':conf,'nms_iou':nms_iou,'defect_eval_n':len(defect),'normal_eval_n':len(normal),'normal_fpr':sum(x['false_positive'] for x in normal)/max(1,len(normal)),'breakdown':breakdown,'details':details}
    out=run/'yolo_v08_evaluation.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"defects={len(defect)} normals={len(normal)} normal_fpr={report['normal_fpr']:.1%}")
    print('Condition                         N   ClassAcc   MeanIoU  Recall@.3')
    print('-'*70)
    for k,m in breakdown.items(): print(f"{k:30s} {m['n']:4d} {m['class_accuracy']:9.1%} {m['mean_iou']:9.3f} {m['recall_iou_0_3']:9.1%}")
    print('report='+str(out))
if __name__=='__main__': main()
