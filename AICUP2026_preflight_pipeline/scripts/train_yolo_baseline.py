#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(description='Optional v0.7 Ultralytics YOLO detector baseline.')
    ap.add_argument('run_dir',nargs='?',default='runs/local_qwen_v07_robust_detector')
    ap.add_argument('--model',default='yolo11n.pt'); ap.add_argument('--epochs',type=int,default=80)
    ap.add_argument('--imgsz',type=int,default=768); ap.add_argument('--batch',type=int,default=8)
    args=ap.parse_args(); run=Path(args.run_dir)
    subprocess.run([sys.executable,str(PROJECT_ROOT/'scripts'/'export_yolo_dataset.py'),str(run)],check=True)
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run: pip install ultralytics')
    data=run/'yolo_dataset'/'dataset.yaml'; model=YOLO(args.model)
    result=model.train(data=str(data),epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,project=str(run/'yolo_runs'),name='v07_robust_detector')
    print(result)
if __name__=='__main__': main()
