#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import yaml

CLASSES=['broken_cell','dead_cell','delamination','discoloration','finger_failure','hotspot','micro_crack','pid','snail_trail','solder_failure']

def read_jsonl(path: Path):
    if not path.exists():
        raise SystemExit(
            f'Missing required manifest: {path}\n'
            'The YOLO exporter requires the generation + Qwen Quality Gate stages first.\n'
            'Recommended one-command workflow:\n'
            '  python scripts/run_v08_yolo.py runs/local_qwen_v08_yolo_robust --device 0\n'
            'Or prepare manually with:\n'
            '  PYTHONPATH=. python -m aicup_pipeline.cli run --config configs/pipeline.local-qwen.v08-yolo-robust.yaml --stages 05_build_rag'
        )
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def write_jsonl(path: Path, rows):
    path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n',encoding='utf-8')

def safe_name(prefix: str, src: Path, idx: int) -> str:
    return f'{prefix}_{idx:05d}_{src.name}'

def main():
    ap=argparse.ArgumentParser(description='Export v0.8 robustness data to Ultralytics YOLO. Normal hard negatives are background images with empty label files.')
    ap.add_argument('run_dir')
    ap.add_argument('--output',default=None)
    ap.add_argument('--normal-train-fraction',type=float,default=0.75)
    args=ap.parse_args()
    run=Path(args.run_dir)
    out=Path(args.output) if args.output else run/'yolo_v08_dataset'
    if out.exists(): shutil.rmtree(out)
    for split in ('train','val'):
        (out/'images'/split).mkdir(parents=True,exist_ok=True)
        (out/'labels'/split).mkdir(parents=True,exist_ok=True)
    meta=[]
    defects=read_jsonl(run/'03_quality_gate'/'accepted_manifest.jsonl')
    for i,r in enumerate(defects):
        split='train' if r.get('split')=='train' else 'val'
        src=Path(r['image_path']); name=safe_name('defect',src,i); dst=out/'images'/split/name
        shutil.copy2(src,dst)
        x1,y1,x2,y2=[float(v) for v in r['bbox_xyxy']]; w=float(r['width']); h=float(r['height'])
        cid=CLASSES.index(str(r['defect_type']))
        xc=max(0,min(1,((x1+x2)/2)/w)); yc=max(0,min(1,((y1+y2)/2)/h)); bw=max(1e-6,min(1,(x2-x1)/w)); bh=max(1e-6,min(1,(y2-y1)/h))
        (out/'labels'/split/(Path(name).stem+'.txt')).write_text(f'{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n',encoding='utf-8')
        p=r.get('parameters',{}) or {}
        meta.append({'image_path':str(dst.resolve()),'split':split,'kind':'defect','defect_type':r['defect_type'],'bbox_xyxy':r['bbox_xyxy'],'width':r['width'],'height':r['height'],'robustness_profile':p.get('robustness_profile','nominal'),'robustness_degradations':p.get('robustness_degradations',[]) or [],'robustness_scale':p.get('robustness_scale'),'secondary_type':p.get('robustness_secondary_type')})
    hard_path=run/'02_generate_synthetic'/'hard_negatives'/'hard_negative_manifest.jsonl'
    normals=read_jsonl(hard_path) if hard_path.exists() else []
    cut=int(round(len(normals)*max(0,min(1,args.normal_train_fraction))))
    for i,r in enumerate(normals):
        split='train' if i<cut else 'val'; src=Path(r['image_path']); name=safe_name('normal',src,i); dst=out/'images'/split/name
        shutil.copy2(src,dst); (out/'labels'/split/(Path(name).stem+'.txt')).write_text('',encoding='utf-8')
        p=r.get('parameters',{}) or {}
        meta.append({'image_path':str(dst.resolve()),'split':split,'kind':'normal','defect_type':'normal','bbox_xyxy':None,'width':r.get('width'),'height':r.get('height'),'robustness_profile':p.get('robustness_profile','normal'),'robustness_degradations':p.get('robustness_degradations',[]) or [],'robustness_scale':None,'secondary_type':None})
    data={'path':str(out.resolve()),'train':'images/train','val':'images/val','names':{i:n for i,n in enumerate(CLASSES)}}
    (out/'dataset.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    write_jsonl(out/'metadata.jsonl',meta)
    summary={'defect_images':len(defects),'normal_background_images':len(normals),'train_images':sum(r['split']=='train' for r in meta),'val_images':sum(r['split']=='val' for r in meta),'classes':CLASSES,'normal_representation':'empty YOLO label/background'}
    (out/'dataset_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print(out/'dataset.yaml')
if __name__=='__main__': main()
