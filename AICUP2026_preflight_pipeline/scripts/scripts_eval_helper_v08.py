from __future__ import annotations
import json
from pathlib import Path
CLASSES=['broken_cell','dead_cell','delamination','discoloration','finger_failure','hotspot','micro_crack','pid','snail_trail','solder_failure']
def read_jsonl(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def load_eval_rows(run): return [r for r in read_jsonl(Path(run)/'yolo_v08_dataset'/'metadata.jsonl') if r['split']=='val']
def iou(a,b):
 x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3]); inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]); u=aa+bb-inter; return inter/u if u else 0.0
def predict_rows(rows,weights,conf):
 try: from ultralytics import YOLO
 except ImportError: raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')
 m=YOLO(str(weights)); out=[]
 for r in rows:
  res=m.predict(source=r['image_path'],conf=conf,iou=.5,verbose=False)[0]; ps=[]
  if res.boxes is not None:
   for xy,cf,cl in zip(res.boxes.xyxy.cpu().tolist(),res.boxes.conf.cpu().tolist(),res.boxes.cls.cpu().tolist()): ps.append({'bbox':xy,'confidence':cf,'type':CLASSES[int(cl)]})
  if r['kind']=='normal': out.append({**r,'fp':bool(ps),'class_ok':not ps,'recall':not ps})
  else:
   best=max((iou(p['bbox'],r['bbox_xyxy']) for p in ps if p['type']==r['defect_type']),default=0.0); out.append({**r,'fp':False,'class_ok':any(p['type']==r['defect_type'] for p in ps),'recall':best>=.3})
 return out
def summarize(rows):
 d=[r for r in rows if r['kind']=='defect']; n=[r for r in rows if r['kind']=='normal']; return {'defect_class_accuracy':sum(r['class_ok'] for r in d)/max(1,len(d)),'defect_recall_iou_0_3':sum(r['recall'] for r in d)/max(1,len(d)),'normal_fpr':sum(r['fp'] for r in n)/max(1,len(n)),'defect_n':len(d),'normal_n':len(n)}
