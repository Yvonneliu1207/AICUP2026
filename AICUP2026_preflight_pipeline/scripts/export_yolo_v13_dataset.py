#!/usr/bin/env python3
from __future__ import annotations

import argparse
import errno
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v13.yaml'

from yolo_v13_common import CLASSES, FINE_LINE_CLASSES, add_context, assign_group_splits, file_content_group, read_jsonl, write_jsonl, yolo_line


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def weak_keep(row: dict[str, Any]) -> float | None:
    v = (row.get('parameters', {}) or {}).get('robustness_defect_keep')
    return float(v) if v is not None else None


def robustness_scale(row: dict[str, Any]) -> float | None:
    v = (row.get('parameters', {}) or {}).get('robustness_scale')
    return float(v) if v is not None else None


def profile(row: dict[str, Any]) -> str:
    return str((row.get('parameters', {}) or {}).get('robustness_profile', 'nominal'))


def degradations(row: dict[str, Any]) -> set[str]:
    return {str(x) for x in ((row.get('parameters', {}) or {}).get('robustness_degradations', []) or [])}


def curriculum_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    r = int((cfg.get('hard_class_repeats', {}) or {}).get(str(row['defect_type']), 1))
    if profile(row) == 'weak_defect':
        r = max(r, int(cfg.get('weak_repeat', 2)))
        wk = weak_keep(row)
        if wk is not None and wk <= float(cfg.get('very_weak_keep', .45)):
            r = max(r, int(cfg.get('very_weak_repeat', 3)))
    return max(1, r)


def normal_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    applied = {str(x) for x in (row.get('robustness_degradations', []) or [])}
    focus = {str(x) for x in (cfg.get('hard_negative_focus', []) or [])}
    return int(cfg.get('hard_negative_repeat', 2)) if len(applied & focus) >= 2 else 1


def group_id_for(row: dict[str, Any], cache: dict[str, str]) -> str:
    src = str(Path(row.get('source_image') or row['image_path']).expanduser().resolve())
    if src not in cache:
        cache[src] = file_content_group(src)
    return cache[src]


def build_split_map(defects: list[dict[str, Any]], normals: list[dict[str, Any]], cfg: dict[str, Any]):
    cache: dict[str, str] = {}
    dg = {str(i): group_id_for(r, cache) for i, r in enumerate(defects)}
    ng = {str(i): group_id_for(r, cache) for i, r in enumerate(normals)}
    split = assign_group_splits(list(dg.values()) + list(ng.values()), cfg.get('group_split', {}) or {}, int(cfg.get('seed', 42)))
    return split, dg, ng


def link_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
            dst.symlink_to(src.resolve())
        else:
            raise


def write_defect(row: dict[str, Any], dst_root: Path, split: str, name: str, bbox: list[float], *, src_override: Path | None = None) -> tuple[str, str]:
    src = src_override or Path(row['image_path'])
    dst = dst_root / 'images' / split / name
    if src_override is None:
        link_image(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    lab = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    lab.parent.mkdir(parents=True, exist_ok=True)
    lab.write_text(yolo_line(str(row['defect_type']), bbox, int(row['width']), int(row['height'])), encoding='utf-8')
    return str(dst.resolve()), str(lab.resolve())


def write_normal(row: dict[str, Any], dst_root: Path, split: str, name: str) -> tuple[str, str]:
    src = Path(row['image_path']); dst = dst_root / 'images' / split / name
    link_image(src, dst)
    lab = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    lab.parent.mkdir(parents=True, exist_ok=True); lab.write_text('', encoding='utf-8')
    return str(dst.resolve()), str(lab.resolve())


def prepare_dirs(root: Path) -> None:
    for phase in ('base', 'curriculum', 'weak_signal'):
        for split in ('train', 'val'):
            (root / phase / 'images' / split).mkdir(parents=True, exist_ok=True)
            (root / phase / 'labels' / split).mkdir(parents=True, exist_ok=True)
    (root / 'unseen' / 'images').mkdir(parents=True, exist_ok=True)
    (root / 'unseen' / 'labels').mkdir(parents=True, exist_ok=True)
    (root / '_tmp').mkdir(parents=True, exist_ok=True)


def eval_row(row: dict[str, Any], image_path: str, split: str, bbox: list[float] | None, gid: str) -> dict[str, Any]:
    p = row.get('parameters', {}) or {}
    return {
        'image_path': image_path, 'evaluation_split': split, 'source_group_id': gid,
        'kind': 'defect' if bbox is not None else 'normal',
        'defect_type': str(row['defect_type']) if bbox is not None else 'normal',
        'bbox_xyxy': bbox, 'original_bbox_xyxy': row.get('bbox_xyxy'),
        'width': row.get('width'), 'height': row.get('height'),
        'robustness_profile': p.get('robustness_profile', 'nominal') if bbox is not None else 'normal',
        'robustness_degradations': p.get('robustness_degradations', []) if bbox is not None else row.get('robustness_degradations', []) or [],
        'robustness_scale': p.get('robustness_scale') if bbox is not None else None,
        'secondary_type': p.get('robustness_secondary_type') if bbox is not None else None,
        'weak_keep': p.get('robustness_defect_keep') if bbox is not None else None,
    }


def weak_variant_count(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    wc = cfg.get('weak_signal_curriculum', {}) or {}
    n = 0; dtype = str(row['defect_type']); wk = weak_keep(row); sc = robustness_scale(row)
    if dtype in {str(x) for x in wc.get('target_classes', ['finger_failure'])}:
        n = max(n, int(wc.get('target_class_variants', 3)))
    if wk is not None and wk <= float(wc.get('very_weak_keep_threshold', .45)):
        n = max(n, int(wc.get('very_weak_variants', 3)))
    elif wk is not None and wk < float(wc.get('weak_keep_threshold', .60)):
        n = max(n, int(wc.get('weak_variants', 2)))
    if sc is not None and sc < float(wc.get('small_scale_threshold', .8)):
        n = max(n, int(wc.get('small_scale_variants', 2)))
    hard = {str(x) for x in wc.get('hard_degradations', [])}
    if degradations(row) & hard:
        n += int(wc.get('hard_degradation_bonus', 1))
    return min(max(0, n), int(wc.get('max_variants_per_sample', 4)))


def _range(cfg: dict[str, Any], key: str, default: tuple[float, float]) -> tuple[float, float]:
    v = cfg.get(key, list(default)); return float(v[0]), float(v[1])


def create_weak_variant(row: dict[str, Any], bbox: list[float], out_path: Path, cfg: dict[str, Any], rng: random.Random) -> dict[str, float]:
    wc = cfg.get('weak_signal_curriculum', {}) or {}
    image = cv2.imread(str(row['image_path']), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {row['image_path']}")
    h, w = image.shape[:2]; x1,y1,x2,y2=[int(round(x)) for x in bbox]
    x1=max(0,min(w-1,x1)); y1=max(0,min(h-1,y1)); x2=max(x1+1,min(w,x2)); y2=max(y1+1,min(h,y2))
    roi=image[y1:y2,x1:x2].astype(np.float32)
    a0,a1=_range(wc,'attenuation_alpha_range',(.48,.78)); alpha=rng.uniform(a0,a1)
    s0,s1=_range(wc,'blur_sigma_range',(.25,1.05)); sigma=rng.uniform(s0,s1)
    background=cv2.GaussianBlur(roi,(0,0),max(.1,2.5+sigma*2.0))
    roi=alpha*roi+(1.0-alpha)*background
    ds=1.0
    if rng.random() < float(wc.get('downsample_probability',.45)):
        d0,d1=_range(wc,'downsample_scale_range',(.65,.90)); ds=rng.uniform(d0,d1)
        nh=max(2,int(round(roi.shape[0]*ds))); nw=max(2,int(round(roi.shape[1]*ds)))
        roi=cv2.resize(cv2.resize(roi,(nw,nh),interpolation=cv2.INTER_AREA),(x2-x1,y2-y1),interpolation=cv2.INTER_LINEAR)
    if sigma > .3:
        roi=cv2.GaussianBlur(roi,(0,0),sigma)
    g0,g1=_range(wc,'gamma_range',(.92,1.08)); gamma=rng.uniform(g0,g1)
    roi=255.0*np.power(np.clip(roi/255.0,0,1),gamma)
    n0,n1=_range(wc,'roi_noise_std_range',(0,2)); noise_std=rng.uniform(n0,n1)
    if noise_std > 0:
        noise=np.random.default_rng(rng.randrange(2**32)).normal(0,noise_std,roi.shape).astype(np.float32); roi += noise
    image[y1:y2,x1:x2]=np.clip(roi,0,255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), image):
        raise RuntimeError(f'Failed writing weak variant: {out_path}')
    return {'attenuation_alpha':alpha,'blur_sigma':sigma,'downsample_scale':ds,'gamma':gamma,'noise_std':noise_std}


def main() -> None:
    ap=argparse.ArgumentParser(description='Export v1.3 group-aware base/curriculum plus genuinely perturbed weak-signal training data.')
    ap.add_argument('run_dir'); ap.add_argument('--config', default=str(DEFAULT_CONFIG)); ap.add_argument('--output', default=None)
    args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=load_config(cp)
    out=Path(args.output).expanduser().resolve() if args.output else run/'yolo_v13_dataset'
    if out.exists(): shutil.rmtree(out)
    prepare_dirs(out)
    defects=read_jsonl(run/'03_quality_gate'/'accepted_manifest.jsonl'); normals=read_jsonl(run/'02_generate_synthetic'/'hard_negatives'/'hard_negative_manifest.jsonl')
    split_map,dg,ng=build_split_map(defects,normals,cfg); rng=random.Random(int(cfg.get('seed',42)))
    db=defaultdict(list); nb=defaultdict(list); group_paths={}
    for i,row in enumerate(defects):
        gid=dg[str(i)]; db[split_map[gid]].append((row,gid)); group_paths.setdefault(gid,str(Path(row.get('source_image') or row['image_path']).resolve()))
    for i,row in enumerate(normals):
        gid=ng[str(i)]; nb[split_map[gid]].append((row,gid)); group_paths.setdefault(gid,str(Path(row.get('source_image') or row['image_path']).resolve()))
    max_norm=int(cfg.get('max_normal_train_unique',400)); ntrain=list(nb['train']); rng.shuffle(ntrain); ntrain=ntrain[:max_norm]
    counts={k:Counter() for k in ('base','curriculum','weak_signal')}; eval_meta=[]; context_meta=[]; weak_variants=[]

    # Shared VAL and separate UNSEEN.
    for split in ('val','unseen'):
        for i,(row,gid) in enumerate(db[split]):
            dtype=str(row['defect_type']); bbox=add_context([float(x) for x in row['bbox_xyxy']],dtype,int(row['width']),int(row['height']),cfg); name=f'defect_{split}_{i:05d}_{Path(row["image_path"]).name}'
            if split=='val':
                p,_=write_defect(row,out/'base','val',name,bbox); write_defect(row,out/'curriculum','val',name,bbox); write_defect(row,out/'weak_signal','val',name,bbox)
            else:
                p,_=write_defect(row,out/'unseen','',name,bbox) if False else (None,None)
                src=Path(row['image_path']); dst=out/'unseen'/'images'/name; link_image(src,dst); lab=out/'unseen'/'labels'/(Path(name).stem+'.txt'); lab.write_text(yolo_line(dtype,bbox,int(row['width']),int(row['height'])),encoding='utf-8'); p=str(dst.resolve())
            eval_meta.append(eval_row(row,p,split,bbox,gid))
            if dtype in FINE_LINE_CLASSES:
                context_meta.append({'image_path':p,'split':split,'source_group_id':gid,'defect_type':dtype,'bbox_xyxy':bbox,'width':row['width'],'height':row['height']})
        for i,(row,gid) in enumerate(nb[split]):
            name=f'normal_{split}_{i:05d}_{Path(row["image_path"]).name}'
            if split=='val':
                p,_=write_normal(row,out/'base','val',name); write_normal(row,out/'curriculum','val',name); write_normal(row,out/'weak_signal','val',name)
            else:
                src=Path(row['image_path']); dst=out/'unseen'/'images'/name; link_image(src,dst); lab=out/'unseen'/'labels'/(Path(name).stem+'.txt'); lab.write_text('',encoding='utf-8'); p=str(dst.resolve())
            eval_meta.append(eval_row(row,p,split,None,gid))

    # Phase 1 and context TRAIN metadata.
    idx=0
    for row,gid in db['train']:
        dtype=str(row['defect_type']); bbox=add_context([float(x) for x in row['bbox_xyxy']],dtype,int(row['width']),int(row['height']),cfg)
        if not (profile(row)=='weak_defect' and weak_keep(row) is not None and weak_keep(row)<float(cfg.get('phase1_min_weak_keep',.55))):
            write_defect(row,out/'base','train',f'defect_base_{idx:05d}_{Path(row["image_path"]).name}',bbox); counts['base'][dtype]+=1; idx+=1
        if dtype in FINE_LINE_CLASSES:
            context_meta.append({'image_path':str(Path(row['image_path']).resolve()),'split':'train','source_group_id':gid,'defect_type':dtype,'bbox_xyxy':bbox,'width':row['width'],'height':row['height']})
    for i,(row,_gid) in enumerate(ntrain): write_normal(row,out/'base','train',f'normal_base_{i:05d}_{Path(row["image_path"]).name}'); counts['base']['normal']+=1

    # Phase 2 curriculum (hardlinks for repeats).
    idx=0
    for row,_gid in db['train']:
        dtype=str(row['defect_type']); bbox=add_context([float(x) for x in row['bbox_xyxy']],dtype,int(row['width']),int(row['height']),cfg)
        for rix in range(curriculum_repeat(row,cfg)):
            write_defect(row,out/'curriculum','train',f'defect_cur_{idx:05d}_r{rix}_{Path(row["image_path"]).name}',bbox); counts['curriculum'][dtype]+=1; idx+=1
    idx=0
    for row,_gid in ntrain:
        for rix in range(normal_repeat(row,cfg)):
            write_normal(row,out/'curriculum','train',f'normal_cur_{idx:05d}_r{rix}_{Path(row["image_path"]).name}'); counts['curriculum']['normal']+=1; idx+=1

    # Phase 3 weak-signal: each original once plus novel attenuated variants.
    idx=0; tmp=out/'_tmp'
    for row,gid in db['train']:
        dtype=str(row['defect_type']); bbox=add_context([float(x) for x in row['bbox_xyxy']],dtype,int(row['width']),int(row['height']),cfg)
        write_defect(row,out/'weak_signal','train',f'defect_weak_base_{idx:05d}_{Path(row["image_path"]).name}',bbox); counts['weak_signal'][dtype]+=1; idx+=1
        for vix in range(weak_variant_count(row,cfg)):
            temp=tmp/f'weak_{idx:05d}_{vix}.png'; params=create_weak_variant(row,[float(x) for x in row['bbox_xyxy']],temp,cfg,rng); name=f'defect_weak_aug_{idx:05d}_v{vix}_{Path(row["image_path"]).name}'
            p,_=write_defect(row,out/'weak_signal','train',name,bbox,src_override=temp); counts['weak_signal'][dtype]+=1
            weak_variants.append({'image_path':p,'defect_type':dtype,'source_group_id':gid,'bbox_xyxy':bbox,'variant_index':vix,**params}); idx+=1
    wf=max(0,min(1,float((cfg.get('weak_signal_curriculum',{}) or {}).get('normal_fraction',.5)))); wn=list(ntrain); rng.shuffle(wn); wn=wn[:int(round(len(wn)*wf))]
    for i,(row,_gid) in enumerate(wn): write_normal(row,out/'weak_signal','train',f'normal_weak_{i:05d}_{Path(row["image_path"]).name}'); counts['weak_signal']['normal']+=1
    shutil.rmtree(tmp,ignore_errors=True)

    names={i:n for i,n in enumerate(CLASSES)}
    for phase in ('base','curriculum','weak_signal'):
        data={'path':str((out/phase).resolve()),'train':'images/train','val':'images/val','names':names}; (out/f'dataset_{phase}.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    write_jsonl(out/'evaluation_metadata.jsonl',eval_meta); write_jsonl(out/'context_expert_metadata.jsonl',context_meta); write_jsonl(out/'weak_signal_variants.jsonl',weak_variants)
    bys=defaultdict(list)
    for gid,sp in split_map.items(): bys[sp].append(gid)
    split_payload={'seed':int(cfg.get('seed',42)),'groups':{k:sorted(v) for k,v in bys.items()},'source_group_paths':group_paths,'group_count':len(split_map),'leakage_count':0}
    (out/'source_group_split.json').write_text(json.dumps(split_payload,indent=2),encoding='utf-8')
    summary={
        'accepted_defects':len(defects),'normal_total':len(normals),'source_group_count':len(split_map),'source_group_counts':{k:len(v) for k,v in bys.items()},
        'defect_unique_counts':{s:len(db[s]) for s in ('train','val','unseen')},'normal_unique_counts':{'train':len(ntrain),'val':len(nb['val']),'unseen':len(nb['unseen'])},
        'phase1_train_images':sum(counts['base'].values()),'phase2_train_images':sum(counts['curriculum'].values()),'phase3_weak_train_images':sum(counts['weak_signal'].values()),
        'base_train_counts':dict(sorted(counts['base'].items())),'curriculum_train_counts':dict(sorted(counts['curriculum'].items())),'weak_signal_train_counts':dict(sorted(counts['weak_signal'].items())),
        'weak_signal_generated_variants':len(weak_variants),'context_expert_counts':dict(Counter(r['split']+':'+r['defect_type'] for r in context_meta)),
        'normal_representation':'empty YOLO label/background','image_storage':'hardlink/symlink except newly generated weak-signal variants','classes':CLASSES,
    }
    (out/'dataset_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2)); print('base='+str(out/'dataset_base.yaml')); print('curriculum='+str(out/'dataset_curriculum.yaml')); print('weak_signal='+str(out/'dataset_weak_signal.yaml')); print('context_metadata='+str(out/'context_expert_metadata.jsonl')); print('group_split='+str(out/'source_group_split.json'))

if __name__=='__main__': main()
