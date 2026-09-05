#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CONFIG=ROOT/'configs'/'yolo.v13.yaml'

from context_expert_v13 import FINE_CLASSES, augment_two_view, build_model, evaluate_gt_rows, make_two_view_array, normalize_two_view, save_expert_bundle, split_train_dev_groups, resolve_torch_device
from yolo_v13_common import read_jsonl


def main()->None:
    ap=argparse.ArgumentParser(description='Train v1.3 two-view context-aware CNN for finger/micro/snail discrimination using TRAIN groups only.')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--device',default=None); ap.add_argument('--epochs',type=int,default=None)
    args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; ecfg=dict(cfg.get('context_expert',{}) or {})
    if not ecfg.get('enabled',True): raise SystemExit('context_expert.enabled=false')
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
    except ImportError: raise SystemExit('PyTorch required. Install requirements-yolo.txt.')
    seed=int(ecfg.get('seed',3142)); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device=resolve_torch_device(args.device)
    rows=read_jsonl(run/'yolo_v13_dataset'/'context_expert_metadata.jsonl'); train_all=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='val']; unseen=[r for r in rows if r['split']=='unseen']
    train_groups,dev_groups=split_train_dev_groups(train_all,float(ecfg.get('internal_dev_group_fraction',.2)),seed); train=[r for r in train_all if r['source_group_id'] in train_groups]; dev=[r for r in train_all if r['source_group_id'] in dev_groups]
    if not train or not dev: raise SystemExit(f'Need at least two TRAIN source groups for context expert; train={len(train)} dev={len(dev)}')
    classes=[str(x) for x in ecfg.get('classes',FINE_CLASSES)]; cidx={c:i for i,c in enumerate(classes)}

    class CropDS(Dataset):
        def __init__(self,data,augment=False): self.data=data; self.augment=augment
        def __len__(self): return len(self.data)
        def __getitem__(self,i):
            r=self.data[i]; arr=make_two_view_array(r['image_path'],r['bbox_xyxy'],ecfg)
            if arr is None: raise RuntimeError('Failed crop '+str(r['image_path']))
            if self.augment: arr=augment_two_view(arr,ecfg,random.Random(seed*1000003+i+random.randrange(10**8)))
            arr=normalize_two_view(arr); return torch.from_numpy(arr).float(),cidx[str(r['defect_type'])]
    train_ds=CropDS(train,True); dev_ds=CropDS(dev,False)
    counts=Counter(str(r['defect_type']) for r in train); weights=torch.tensor([len(train)/(len(classes)*max(1,counts[c])) for c in classes],dtype=torch.float32,device=device)
    gen=torch.Generator(); gen.manual_seed(seed)
    train_loader=DataLoader(train_ds,batch_size=int(ecfg.get('batch',32)),shuffle=True,num_workers=0,generator=gen); dev_loader=DataLoader(dev_ds,batch_size=int(ecfg.get('batch',32)),shuffle=False,num_workers=0)
    model=build_model(len(classes),float(ecfg.get('dropout',.2))).to(device); opt=torch.optim.AdamW(model.parameters(),lr=float(ecfg.get('lr',.001)),weight_decay=float(ecfg.get('weight_decay',.0002)))
    loss_fn=torch.nn.CrossEntropyLoss(weight=weights,label_smoothing=float(ecfg.get('label_smoothing',.05))); epochs=int(args.epochs or ecfg.get('epochs',35)); patience=int(ecfg.get('early_stop_patience',7)); best=-1.0; best_loss=1e9; best_state=None; bad=0; hist=[]
    for epoch in range(1,epochs+1):
        model.train(); tl=0.0; tn=0
        for x,y in train_loader:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True); logits=model(x); loss=loss_fn(logits,y); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); tl+=float(loss.detach().cpu().item())*len(y); tn+=len(y)
        model.eval(); dc=0; dn=0; dl=0.0
        with torch.no_grad():
            for x,y in dev_loader:
                x=x.to(device); y=y.to(device); logits=model(x); loss=loss_fn(logits,y); dl+=float(loss.detach().cpu().item())*len(y); pred=logits.argmax(1); dc+=int((pred==y).sum()); dn+=len(y)
        acc=dc/max(1,dn); dloss=dl/max(1,dn); hist.append({'epoch':epoch,'train_loss':tl/max(1,tn),'dev_loss':dloss,'dev_accuracy':acc}); print(f'epoch={epoch:02d} train_loss={tl/max(1,tn):.4f} dev_loss={dloss:.4f} dev_acc={acc:.1%}',flush=True)
        improved=acc>best+1e-9 or (abs(acc-best)<1e-9 and dloss<best_loss)
        if improved:
            best=acc; best_loss=dloss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=patience: print(f'[early-stop] no internal-dev improvement for {patience} epochs',flush=True); break
    if best_state is None: raise SystemExit('Context expert training produced no checkpoint.')
    model.load_state_dict(best_state); model.to(device).eval(); outdir=run/'yolo_v13_context_expert'; outdir.mkdir(parents=True,exist_ok=True); model_path=outdir/'context_expert.pt'
    extra={'train_source_groups':sorted(train_groups),'internal_dev_source_groups':sorted(dev_groups),'best_internal_dev_accuracy':best,'best_internal_dev_loss':best_loss,'history':hist}
    save_expert_bundle(model_path,model,classes,ecfg,extra)
    # Standalone GT-crop diagnostics; VAL/UNSEEN are not used to fit weights.
    from context_expert_v13 import LoadedExpert
    expert=LoadedExpert(model,classes,ecfg,device); dev_rep=evaluate_gt_rows(dev,expert,ecfg); val_rep=evaluate_gt_rows(val,expert,ecfg); unseen_rep=evaluate_gt_rows(unseen,expert,ecfg)
    report={'model':str(model_path.resolve()),'device':device,'classes':classes,'train_unique_n':len(train),'internal_dev_n':len(dev),'val_n':len(val),'unseen_n':len(unseen),'train_class_counts':dict(counts),'internal_dev':dev_rep,'val_report_only_for_training':val_rep,'unseen_report_only':unseen_rep,'fit_scope':'TRAIN source groups only; internal dev is a held-out subset of TRAIN groups; VAL is reserved for champion/gate selection; UNSEEN report-only','config':ecfg,'history':hist}
    rp=outdir/'training_report.json'; rp.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in report.items() if k not in {'history','config'}},indent=2)); print('context_expert_model='+str(model_path)); print('report='+str(rp))
if __name__=='__main__': main()
