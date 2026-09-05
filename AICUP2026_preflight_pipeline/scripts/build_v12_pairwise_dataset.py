#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from yolo_v12_common import FINE_LINE_CLASSES, add_context, file_content_group, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v12.yaml'


def _crop(image_path: str, bbox: list[float], out_path: Path, cfg: dict[str, Any]) -> None:
    img=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f'Cannot read image: {image_path}')
    h,w=img.shape[:2]
    x1,y1,x2,y2=[float(v) for v in bbox]
    cx,cy=(x1+x2)/2,(y1+y2)/2
    bw,bh=max(2,x2-x1),max(2,y2-y1)
    scale=float(cfg.get('crop_context_scale',1.8))
    side=max(float(cfg.get('min_crop_px',48)),max(bw,bh)*scale)
    xa=max(0,int(round(cx-side/2))); ya=max(0,int(round(cy-side/2)))
    xb=min(w,int(round(cx+side/2))); yb=min(h,int(round(cy+side/2)))
    crop=img[ya:yb,xa:xb]
    size=int(cfg.get('crop_size',96))
    crop=cv2.resize(crop,(size,size),interpolation=cv2.INTER_AREA if max(crop.shape)>size else cv2.INTER_CUBIC)
    out_path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(out_path),crop):
        raise RuntimeError(f'Cannot write crop: {out_path}')


def main() -> None:
    ap=argparse.ArgumentParser(description='Build v1.2 crop-level fine-line pairwise dataset from train/val/unseen source groups.')
    ap.add_argument('run_dir')
    ap.add_argument('--config',default=str(DEFAULT_CONFIG))
    args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve()
    cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve()
    cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}
    pcfg=cfg.get('pairwise_reclassifier',{}) or {}
    classes=[str(x) for x in pcfg.get('classes',['finger_failure','micro_crack','snail_trail'])]
    allowed=set(classes)

    out=run/'yolo_v12_pairwise'
    if out.exists():
        import shutil; shutil.rmtree(out)
    out.mkdir(parents=True,exist_ok=True)

    split_info=json.loads((run/'yolo_v12_dataset'/'source_group_split.json').read_text(encoding='utf-8'))
    group_to_split={gid:split_name for split_name,gids in (split_info.get('groups') or {}).items() for gid in gids}
    accepted=read_jsonl(run/'03_quality_gate'/'accepted_manifest.jsonl')
    rows=[]
    train_idx=0
    for row in accepted:
        dtype=str(row.get('defect_type'))
        if dtype not in allowed:
            continue
        src=str(Path(row.get('source_image') or row['image_path']).expanduser().resolve())
        gid=file_content_group(src)
        if group_to_split.get(gid)!='train':
            continue
        bbox=add_context([float(x) for x in row['bbox_xyxy']],dtype,int(row['width']),int(row['height']),cfg)
        dst=out/'crops'/'train'/dtype/f'{train_idx:05d}_{Path(row["image_path"]).stem}.png'
        _crop(str(row['image_path']),bbox,dst,pcfg)
        rows.append({'split':'train','crop_path':str(dst.resolve()),'image_path':str(Path(row['image_path']).resolve()),'defect_type':dtype,'bbox_xyxy':bbox,'source_group_id':gid})
        train_idx+=1

    eval_rows=read_jsonl(run/'yolo_v12_dataset'/'evaluation_metadata.jsonl')
    counters={'val':0,'unseen':0}
    for row in eval_rows:
        if row.get('kind')!='defect' or str(row.get('defect_type')) not in allowed:
            continue
        split=str(row.get('evaluation_split'))
        if split not in counters:
            continue
        dtype=str(row['defect_type']); bbox=[float(x) for x in row['bbox_xyxy']]
        dst=out/'crops'/split/dtype/f'{counters[split]:05d}_{Path(row["image_path"]).stem}.png'
        _crop(str(row['image_path']),bbox,dst,pcfg)
        rows.append({'split':split,'crop_path':str(dst.resolve()),'image_path':str(Path(row['image_path']).resolve()),'defect_type':dtype,'bbox_xyxy':bbox,'source_group_id':str(row.get('source_group_id'))})
        counters[split]+=1

    write_jsonl(out/'metadata.jsonl',rows)
    counts={}
    for split in ('train','val','unseen'):
        counts[split]={c:sum(1 for r in rows if r['split']==split and r['defect_type']==c) for c in classes}
    summary={'classes':classes,'counts':counts,'crop_size':int(pcfg.get('crop_size',96)),'crop_context_scale':float(pcfg.get('crop_context_scale',1.8)),'source_split_contract':'train only for fitting; val for selection; unseen report-only'}
    (out/'dataset_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('pairwise_metadata='+str(out/'metadata.jsonl'))

if __name__=='__main__':
    main()
