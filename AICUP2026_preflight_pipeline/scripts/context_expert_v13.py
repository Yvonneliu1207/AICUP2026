from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FINE_CLASSES = ['finger_failure', 'micro_crack', 'snail_trail']


def _torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError as exc:
        raise SystemExit('PyTorch is required for the v1.3 context expert. Install requirements-yolo.txt.') from exc


def resolve_torch_device(value: str | None) -> str:
    torch,_=_torch()
    if value is None or str(value).strip()=='' :
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    v=str(value).strip()
    if v.isdigit():
        return 'cuda:'+v
    return v


def group_rank(group: str, seed: int) -> str:
    return hashlib.sha1(f'{seed}:{group}'.encode()).hexdigest()


def split_train_dev_groups(rows: list[dict[str, Any]], dev_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    """Deterministic group holdout that never removes a class from expert TRAIN.

    We prefer class-diverse dev groups, but a group is ineligible for dev if
    removing it (together with already selected dev groups) would leave zero
    TRAIN examples of any fine-line class present in the full TRAIN pool.
    """
    groups=sorted({str(r['source_group_id']) for r in rows})
    if len(groups) < 2:
        return set(groups), set()
    ranked=sorted(groups,key=lambda g:group_rank(g,seed)); rank={g:i for i,g in enumerate(ranked)}
    ndev=max(1,min(len(groups)-1,int(round(len(groups)*dev_fraction))))
    class_by_group={g:{str(r['defect_type']) for r in rows if str(r['source_group_id'])==g} for g in groups}
    counts_by_group={g:{} for g in groups}
    total={}
    for r in rows:
        g=str(r['source_group_id']); c=str(r['defect_type']); counts_by_group[g][c]=counts_by_group[g].get(c,0)+1; total[c]=total.get(c,0)+1
    dev=set(); covered=set(); removed={c:0 for c in total}
    while len(dev)<ndev:
        candidates=[]
        for g in groups:
            if g in dev: continue
            if all(total[c]-(removed.get(c,0)+counts_by_group[g].get(c,0))>0 for c in total): candidates.append(g)
        if not candidates: break
        best=max(candidates,key=lambda g:(len(class_by_group[g]-covered),len(class_by_group[g]),rank[g]))
        dev.add(best); covered|=class_by_group[best]
        for c,n in counts_by_group[best].items(): removed[c]=removed.get(c,0)+n
    if not dev:
        # Last-resort deterministic one-group holdout only when it preserves all classes.
        for g in reversed(ranked):
            if all(total[c]-counts_by_group[g].get(c,0)>0 for c in total): dev={g}; break
    return set(groups)-dev,dev


def _square_crop(gray: np.ndarray, bbox: list[float], scale: float, min_crop_px: int) -> np.ndarray:
    h,w=gray.shape[:2]; x1,y1,x2,y2=[float(v) for v in bbox]; cx=(x1+x2)/2; cy=(y1+y2)/2; side=max(float(min_crop_px),max(x2-x1,y2-y1)*float(scale)); side=max(2,int(round(side)))
    xa=int(round(cx-side/2)); ya=int(round(cy-side/2)); xb=xa+side; yb=ya+side
    pl=max(0,-xa); pt=max(0,-ya); pr=max(0,xb-w); pb=max(0,yb-h)
    if pl or pt or pr or pb:
        gray=cv2.copyMakeBorder(gray,pt,pb,pl,pr,cv2.BORDER_REFLECT_101); xa+=pl; xb+=pl; ya+=pt; yb+=pt
    return gray[ya:yb,xa:xb]


def make_two_view_array(image_path: str | Path, bbox: list[float], cfg: dict[str, Any]) -> np.ndarray | None:
    gray=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)
    if gray is None: return None
    size=int(cfg.get('input_size',224)); minpx=int(cfg.get('min_crop_px',56))
    context=_square_crop(gray,bbox,float(cfg.get('context_scale',3.2)),minpx)
    tight=_square_crop(gray,bbox,float(cfg.get('tight_scale',1.4)),max(24,minpx//2))
    if context.size==0 or tight.size==0: return None
    context=cv2.resize(context,(size,size),interpolation=cv2.INTER_AREA if max(context.shape)>size else cv2.INTER_CUBIC)
    tight=cv2.resize(tight,(size,size),interpolation=cv2.INTER_AREA if max(tight.shape)>size else cv2.INTER_CUBIC)
    clip=float(cfg.get('clahe_clip',1.5))
    if clip > 0:
        clahe=cv2.createCLAHE(clipLimit=clip,tileGridSize=(8,8)); context=clahe.apply(context); tight=clahe.apply(tight)
    return np.stack([context,tight],axis=0).astype(np.float32)/255.0


def augment_two_view(arr: np.ndarray, cfg: dict[str, Any], rng: random.Random) -> np.ndarray:
    a=arr.copy(); acfg=cfg.get('augment',{}) or {}
    if rng.random()<float(acfg.get('horizontal_flip_probability',.5)): a=a[:,:,::-1]
    if rng.random()<float(acfg.get('vertical_flip_probability',.15)): a=a[:,::-1,:]
    c0,c1=[float(x) for x in acfg.get('contrast_range',[.85,1.15])]; contrast=rng.uniform(c0,c1); b=float(acfg.get('brightness_delta',.08)); bright=rng.uniform(-b,b); a=(a-.5)*contrast+.5+bright
    g0,g1=[float(x) for x in acfg.get('gamma_range',[.85,1.15])]; gamma=rng.uniform(g0,g1); a=np.power(np.clip(a,0,1),gamma)
    if rng.random()<float(acfg.get('blur_probability',.2)):
        sigma=rng.uniform(.2,.8); a=np.stack([cv2.GaussianBlur(ch,(0,0),sigma) for ch in a],axis=0)
    ns=float(acfg.get('gaussian_noise_std',.025))
    if ns>0:
        noise=np.random.default_rng(rng.randrange(2**32)).normal(0,rng.uniform(0,ns),a.shape).astype(np.float32); a+=noise
    return np.clip(a,0,1).astype(np.float32)


def normalize_two_view(arr: np.ndarray) -> np.ndarray:
    out=arr.astype(np.float32).copy()
    for c in range(out.shape[0]):
        m=float(out[c].mean()); s=max(.08,float(out[c].std())); out[c]=(out[c]-m)/s
    return out


def build_model(num_classes: int=3, dropout: float=.2):
    torch,nn=_torch()
    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            def block(i,o,stride=1): return nn.Sequential(nn.Conv2d(i,o,3,stride,1,bias=False),nn.GroupNorm(max(1,min(8,o//4)),o),nn.SiLU(inplace=True))
            self.features=nn.Sequential(block(2,24,2),block(24,32,1),nn.MaxPool2d(2),block(32,64,2),block(64,96,2),block(96,128,2),nn.AdaptiveAvgPool2d((4,4)))
            self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*4*4,128),nn.SiLU(inplace=True),nn.Dropout(float(dropout)),nn.Linear(128,num_classes))
        def forward(self,x): return self.head(self.features(x))
    return Expert()


@dataclass
class LoadedExpert:
    model: Any
    classes: list[str]
    config: dict[str, Any]
    device: str


def save_expert_bundle(path: Path, model: Any, classes: list[str], cfg: dict[str, Any], extra: dict[str, Any]) -> None:
    torch,_=_torch(); path.parent.mkdir(parents=True,exist_ok=True); state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save({'format':'aicup-v13-context-expert','classes':classes,'config':cfg,'state_dict':state,'extra':extra},path)


def load_expert_bundle(path: Path, device: str | None=None) -> LoadedExpert:
    torch,_=_torch(); dev=resolve_torch_device(device); 
    try:
        bundle=torch.load(path,map_location='cpu',weights_only=False)
    except TypeError:
        bundle=torch.load(path,map_location='cpu')
    if not isinstance(bundle,dict) or bundle.get('format')!='aicup-v13-context-expert': raise ValueError(f'Invalid v1.3 context expert bundle: {path}')
    classes=[str(x) for x in bundle['classes']]; cfg=dict(bundle.get('config') or {}); model=build_model(len(classes),float(cfg.get('dropout',.2))); model.load_state_dict(bundle['state_dict']); model.to(dev).eval(); return LoadedExpert(model,classes,cfg,dev)


def predict_arrays(expert: LoadedExpert, arrays: list[np.ndarray], batch_size: int=64) -> list[dict[str, Any]]:
    torch,_=_torch(); out=[]
    with torch.no_grad():
        for i in range(0,len(arrays),batch_size):
            x=np.stack([normalize_two_view(a) for a in arrays[i:i+batch_size]],axis=0); t=torch.from_numpy(x).float().to(expert.device); prob=torch.softmax(expert.model(t),dim=1).cpu().numpy()
            for p in prob:
                order=np.argsort(p)[::-1]; idx=int(order[0]); second=float(p[order[1]]) if len(order)>1 else 0.0; out.append({'expert_label':expert.classes[idx],'expert_probability':float(p[idx]),'expert_margin':float(p[idx]-second),'expert_probabilities':{c:float(p[j]) for j,c in enumerate(expert.classes)}})
    return out


def score_detector_predictions(rows: list[dict[str, Any]], cache: list[list[dict[str, Any]]], expert: LoadedExpert, cfg: dict[str, Any]) -> list[list[dict[str, Any]]]:
    allowed=set(expert.classes); refs=[]; arrays=[]; result=[[dict(p) for p in preds] for preds in cache]
    for ri,(row,preds) in enumerate(zip(rows,result)):
        for pi,p in enumerate(preds):
            if str(p.get('type')) not in allowed: continue
            arr=make_two_view_array(row['image_path'],[float(x) for x in p['bbox']],cfg)
            if arr is None: continue
            refs.append((ri,pi)); arrays.append(arr)
    scores=predict_arrays(expert,arrays,int(cfg.get('inference_batch',64))) if arrays else []
    for (ri,pi),sc in zip(refs,scores): result[ri][pi].update(sc)
    return result


def apply_context_gate(cache: list[list[dict[str, Any]]], gate: dict[str, float], classes: list[str]) -> list[list[dict[str, Any]]]:
    allowed=set(classes); minp=float(gate.get('min_probability',.8)); minm=float(gate.get('min_margin',.2)); ceiling=float(gate.get('detector_confidence_ceiling',1.0)); out=[]
    for preds in cache:
        row=[]
        for p in preds:
            q=dict(p); label=q.get('expert_label'); prob=float(q.get('expert_probability',-1)); margin=float(q.get('expert_margin',-1)); detector_type=str(q.get('type')); dconf=float(q.get('confidence',0))
            if detector_type in allowed and label in allowed and label!=detector_type and prob>=minp and margin>=minm and dconf<=ceiling:
                q['detector_type']=detector_type; q['type']=str(label); q['context_expert_reclassified']=True; q['context_gate']={'min_probability':minp,'min_margin':minm,'detector_confidence_ceiling':ceiling}
            else: q['context_expert_reclassified']=False
            row.append(q)
        out.append(row)
    return out


def evaluate_gt_rows(rows: list[dict[str, Any]], expert: LoadedExpert, cfg: dict[str, Any]) -> dict[str, Any]:
    arrays=[]; valid=[]
    for r in rows:
        arr=make_two_view_array(r['image_path'],[float(x) for x in r['bbox_xyxy']],cfg)
        if arr is not None: arrays.append(arr); valid.append(r)
    preds=predict_arrays(expert,arrays,int(cfg.get('inference_batch',64))) if arrays else []
    confusion={c:{d:0 for d in expert.classes} for c in expert.classes}; correct=0
    for r,p in zip(valid,preds):
        gt=str(r['defect_type']); pr=str(p['expert_label']); confusion[gt][pr]+=1; correct+=int(gt==pr)
    return {'n':len(valid),'accuracy':correct/max(1,len(valid)),'confusion':confusion}
