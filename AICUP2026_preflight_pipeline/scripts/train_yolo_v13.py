#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from typing import Any
import yaml
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
ROOT=Path(__file__).resolve().parents[1]; DEFAULT_CONFIG=ROOT/'configs'/'yolo.v13.yaml'
from train_yolo_v12 import _configure_integrations, _make_model, resolve_initial_model

def phase_kwargs(cfg:dict[str,Any],phase:str,epochs:int,data:Path,run:Path,device:str|None,scratch:bool)->dict[str,Any]:
    out={k:cfg[k] for k in ('imgsz','batch','workers','patience','weight_decay','seed') if k in cfg}; out.update(cfg.get(phase,{}) or {}); out.update({'epochs':epochs,'data':str(data),'project':str(run/'yolo_v13_runs'),'exist_ok':True,'val':True}); out['name']={'phase1':'phase1_base','phase2':'phase2_curriculum','phase3_weak':'phase3_weak_signal'}[phase]
    if device is not None: out['device']=device
    if scratch: out['amp']=False; out['plots']=False
    return out

def main()->None:
    ap=argparse.ArgumentParser(description='Train v1.3 detector: base -> robust curriculum -> independent weak-signal branch.')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--model',default=None); ap.add_argument('--weights',default=None); ap.add_argument('--pretrained-policy',choices=['preferred','required','offline'],default=None); ap.add_argument('--epochs',type=int); ap.add_argument('--phase1-epochs',type=int); ap.add_argument('--phase2-epochs',type=int); ap.add_argument('--phase3-weak-epochs',type=int); ap.add_argument('--device',default=None); ap.add_argument('--enable-raytune',action='store_true'); args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve(); cp=Path(args.config).expanduser(); cp=cp if cp.is_absolute() else (ROOT/cp).resolve(); cfg=yaml.safe_load(cp.read_text(encoding='utf-8')) or {}; root=run/'yolo_v13_dataset'; paths={'base':root/'dataset_base.yaml','curriculum':root/'dataset_curriculum.yaml','weak_signal':root/'dataset_weak_signal.yaml'}
    for p in paths.values():
        if not p.exists(): raise SystemExit(f'Missing {p}. Run export_yolo_v13_dataset.py first.')
    try: from ultralytics import YOLO
    except ImportError: raise SystemExit('ultralytics missing; install requirements-yolo.txt')
    integrations=_configure_integrations(args.enable_raytune); model_name=str(args.model or cfg.get('model','yolo11n.pt')); policy=str(args.pretrained_policy or cfg.get('pretrained_policy','preferred')); source,mode=resolve_initial_model(model_name,run,explicit_weights=args.weights,policy=policy); model,actual_source,mode=_make_model(YOLO,source,mode,policy,run)
    defaults=[int(cfg.get('phase1_epochs',70)),int(cfg.get('phase2_epochs',50)),int(cfg.get('phase3_weak_epochs',25))]
    if args.epochs is not None:
        total=max(3,int(args.epochs)); den=sum(defaults); p1=max(1,round(total*defaults[0]/den)); p2=max(1,round(total*defaults[1]/den)); pw=max(1,total-p1-p2)
    else: p1,p2,pw=defaults
    if args.phase1_epochs is not None:p1=max(1,args.phase1_epochs)
    if args.phase2_epochs is not None:p2=max(1,args.phase2_epochs)
    if args.phase3_weak_epochs is not None:pw=max(1,args.phase3_weak_epochs)
    scratch=mode.startswith('architecture-scratch'); c1=phase_kwargs(cfg,'phase1',p1,paths['base'],run,args.device,scratch); print(f'[phase1] epochs={p1} init={mode}',flush=True); model.train(**c1); b1=run/'yolo_v13_runs'/'phase1_base'/'weights'/'best.pt'
    if not b1.exists(): raise SystemExit(f'Missing Phase1 best: {b1}')
    m2=YOLO(str(b1)); c2=phase_kwargs(cfg,'phase2',p2,paths['curriculum'],run,args.device,False); print(f'[phase2] epochs={p2} loading={b1}',flush=True); m2.train(**c2); b2=run/'yolo_v13_runs'/'phase2_curriculum'/'weights'/'best.pt'
    if not b2.exists(): raise SystemExit(f'Missing Phase2 best: {b2}')
    mw=YOLO(str(b2)); cw=phase_kwargs(cfg,'phase3_weak',pw,paths['weak_signal'],run,args.device,False); print(f'[phase3:weak] epochs={pw} loading={b2}',flush=True); mw.train(**cw); bw=run/'yolo_v13_runs'/'phase3_weak_signal'/'weights'/'best.pt'
    if not bw.exists(): raise SystemExit(f'Missing weak-signal best: {bw}')
    info={'requested_model':model_name,'model_source':actual_source,'initialization_mode':mode,'pretrained_policy':policy,'integrations':integrations,'phase1':{'epochs':p1,'data':str(paths['base']),'best_weights':str(b1.resolve()),'config':c1},'phase2':{'epochs':p2,'data':str(paths['curriculum']),'best_weights':str(b2.resolve()),'config':c2},'phase3_weak':{'epochs':pw,'data':str(paths['weak_signal']),'best_weights':str(bw.resolve()),'config':cw},'candidate_weights':{'phase2_curriculum':str(b2.resolve()),'phase3_weak_signal':str(bw.resolve())},'final_best_weights':None,'final_selection_pending':True}
    out=run/'yolo_v13_training.json'; out.write_text(json.dumps(info,indent=2),encoding='utf-8'); print(json.dumps(info,indent=2)); print('training_report='+str(out)); print('[next] train context expert, then run select_yolo_v13_champion.py',flush=True)
if __name__=='__main__':main()
