#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import yaml

from aicup_pipeline.generation import DataGenerationEngine
from yolo_v12_common import CLASSES, add_context, write_jsonl

DEFAULT_CONFIG=ROOT/'configs'/'yolo.v12.yaml'


def bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img,cv2.COLOR_GRAY2BGR) if img.ndim==2 else img


def main() -> None:
    ap=argparse.ArgumentParser(description='Build v1.2 systematic primary x secondary mixed-defect benchmark on unseen clean-source groups.')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve(); cfgp=Path(args.config).expanduser(); cfgp=cfgp if cfgp.is_absolute() else (ROOT/cfgp).resolve(); cfg=yaml.safe_load(cfgp.read_text(encoding='utf-8')) or {}; mcfg=cfg.get('mixed_matrix',{}) or {}
    if not bool(mcfg.get('enabled',True)): print('[mixed-matrix] disabled'); return
    split=json.loads((run/'yolo_v12_dataset'/'source_group_split.json').read_text(encoding='utf-8')); unseen=split['groups'].get('unseen',[]); paths=split['source_group_paths']
    clean_paths=[Path(paths[g]) for g in unseen if g in paths]
    if not clean_paths: raise SystemExit('No unseen source-group clean images available for mixed matrix.')
    out=run/'yolo_v12_mixed_matrix'
    if out.exists(): shutil.rmtree(out)
    (out/'images').mkdir(parents=True); repeats=max(1,int(mcfg.get('repeats_per_pair',2))); strength=float(mcfg.get('secondary_strength',.35)); engine=DataGenerationEngine(seed=int(mcfg.get('seed',1042)))
    rows=[]; idx=0
    for pi,primary in enumerate(CLASSES):
        for si,secondary in enumerate(CLASSES):
            if secondary==primary: continue
            for rix in range(repeats):
                clean_path=clean_paths[(idx+rix)%len(clean_paths)]; clean=cv2.imread(str(clean_path),cv2.IMREAD_GRAYSCALE)
                if clean is None: raise SystemExit(f'Unreadable clean source: {clean_path}')
                ps=engine.synthesize(clean,primary); ss=engine.synthesize(clean,secondary)
                if ps.image.ndim==3 or ss.image.ndim==3:
                    base=bgr(clean).astype(np.float32); pimg=bgr(ps.image).astype(np.float32); simg=bgr(ss.image).astype(np.float32)
                else:
                    base=clean.astype(np.float32); pimg=ps.image.astype(np.float32); simg=ss.image.astype(np.float32)
                mixed=np.clip(pimg + strength*(simg-base),0,255).astype(np.uint8)
                name=f'mix_{idx:05d}_{primary}__{secondary}_r{rix}.png'; dest=out/'images'/name; cv2.imwrite(str(dest),mixed)
                bbox=add_context([float(x) for x in ps.bbox_xyxy],primary,mixed.shape[1],mixed.shape[0],cfg)
                rows.append({'image_path':str(dest.resolve()),'kind':'defect','defect_type':primary,'bbox_xyxy':bbox,'width':mixed.shape[1],'height':mixed.shape[0],'evaluation_split':'mixed_matrix','source_group_id':unseen[(idx+rix)%len(unseen)],'secondary_type':secondary,'robustness_profile':'mixed_matrix','robustness_degradations':[],'weak_keep':None,'pair':f'{primary}->{secondary}','secondary_strength':strength})
                idx+=1
    write_jsonl(out/'metadata.jsonl',rows); summary={'rows':len(rows),'pairs':len(CLASSES)*(len(CLASSES)-1),'repeats_per_pair':repeats,'unseen_source_groups':len(unseen),'secondary_strength':strength}; (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2)); print('metadata='+str(out/'metadata.jsonl'))


if __name__=='__main__': main()
