#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from yolo_v10_common import CLASSES


def main():
    ap=argparse.ArgumentParser(description='Validate optional real-EL benchmark JSONL for v1.0.'); ap.add_argument('manifest'); args=ap.parse_args(); path=Path(args.manifest).expanduser().resolve(); rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]; defects=normals=0
    for i,r in enumerate(rows,1):
        p=Path(r['image_path']).expanduser(); p=p if p.is_absolute() else (path.parent/p).resolve()
        if not p.is_file(): raise SystemExit(f'row {i}: image missing: {p}')
        kind=str(r.get('kind','defect' if r.get('bbox_xyxy') is not None else 'normal'))
        if kind=='normal': normals+=1; continue
        if kind!='defect': raise SystemExit(f'row {i}: kind must be defect or normal')
        if r.get('defect_type') not in CLASSES: raise SystemExit(f"row {i}: invalid defect_type={r.get('defect_type')}")
        b=r.get('bbox_xyxy');
        if not isinstance(b,list) or len(b)!=4: raise SystemExit(f'row {i}: defect requires bbox_xyxy')
        defects+=1
    print(json.dumps({'rows':len(rows),'defects':defects,'normals':normals,'status':'ok'},indent=2))

if __name__=='__main__': main()
