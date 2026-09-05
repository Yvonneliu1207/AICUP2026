#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path

def read_jsonl(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def main():
 ap=argparse.ArgumentParser(description='Export accepted v0.7 defects plus normal hard negatives to an Ultralytics YOLO dataset.')
 ap.add_argument('run_dir'); ap.add_argument('--output',default=None); args=ap.parse_args(); run=Path(args.run_dir)
 out=Path(args.output) if args.output else run/'yolo_dataset'; classes=['broken_cell','dead_cell','delamination','discoloration','finger_failure','hotspot','micro_crack','pid','snail_trail','solder_failure']
 for split in ['train','val']:
  (out/'images'/split).mkdir(parents=True,exist_ok=True); (out/'labels'/split).mkdir(parents=True,exist_ok=True)
 rows=read_jsonl(run/'03_quality_gate'/'accepted_manifest.jsonl')
 for r in rows:
  split='train' if r.get('split')=='train' else 'val'; src=Path(r['image_path']); dst=out/'images'/split/src.name; shutil.copy2(src,dst)
  x1,y1,x2,y2=r['bbox_xyxy']; w=float(r['width']); h=float(r['height']); xc=(x1+x2)/2/w; yc=(y1+y2)/2/h; bw=(x2-x1)/w; bh=(y2-y1)/h; cid=classes.index(r['defect_type'])
  (out/'labels'/split/(src.stem+'.txt')).write_text(f'{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n')
 # Hard negatives: empty label files, deterministic 75/25 split.
 hn=read_jsonl(run/'02_generate_synthetic'/'hard_negatives'/'hard_negative_manifest.jsonl')
 cut=int(round(len(hn)*.75))
 for i,r in enumerate(hn):
  split='train' if i<cut else 'val'; src=Path(r['image_path']); shutil.copy2(src,out/'images'/split/src.name); (out/'labels'/split/(src.stem+'.txt')).write_text('')
 data={'path':str(out.resolve()),'train':'images/train','val':'images/val','names':{i:n for i,n in enumerate(classes)}}
 import yaml; (out/'dataset.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
 print(out/'dataset.yaml')
if __name__=='__main__': main()
