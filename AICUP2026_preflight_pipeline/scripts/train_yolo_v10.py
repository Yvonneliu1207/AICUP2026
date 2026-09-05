#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v10.yaml'
DEFAULT_OFFLINE_ARCH = ROOT / 'configs' / 'yolo11n.yaml'

from yolo_v10_common import CLASSES, iou, read_jsonl


def _candidate_weight_paths(model_name: str, run: Path) -> list[Path]:
    p=Path(model_name).expanduser()
    if p.is_absolute(): return [p]
    env_dir=os.environ.get('YOLO_WEIGHTS_DIR')
    candidates=[Path.cwd()/p,ROOT/p,ROOT/'weights'/p.name,run/'weights'/p.name]
    if env_dir: candidates.insert(0,Path(env_dir).expanduser()/p.name)
    out=[]; seen=set()
    for c in candidates:
        key=str(c.resolve(strict=False))
        if key not in seen: seen.add(key); out.append(c)
    return out


def _ultralytics_yolo11_architecture() -> Optional[Path]:
    try: import ultralytics
    except Exception: return None
    base=Path(ultralytics.__file__).resolve().parent
    for c in (base/'cfg'/'models'/'11'/'yolo11.yaml',base/'cfg'/'models'/'11'/'yolo11n.yaml'):
        if c.is_file(): return c
    return None


def _ensure_offline_architecture(run: Path) -> Path:
    if DEFAULT_OFFLINE_ARCH.is_file(): return DEFAULT_OFFLINE_ARCH
    arch=_ultralytics_yolo11_architecture()
    if arch is None: raise SystemExit('No offline YOLO11 architecture is available. Provide --weights or restore configs/yolo11n.yaml.')
    dst=run/'yolo_v10_offline'/'yolo11n.yaml'; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(arch,dst)
    print(f'[offline] recovered YOLO11 architecture from {arch} -> {dst}',flush=True); return dst


def _set_raytune_enabled(settings: Any, enabled: bool) -> bool | None:
    try: previous=settings.get('raytune')
    except Exception: previous=None
    settings['raytune']=bool(enabled); return previous


def _install_numpy_bool8_compat() -> bool:
    import numpy as np
    if hasattr(np,'bool8'): return False
    setattr(np,'bool8',np.bool_); return True


def _configure_integrations(enable_raytune: bool) -> dict[str,Any]:
    from ultralytics.utils import SETTINGS
    previous=_set_raytune_enabled(SETTINGS,enable_raytune); shim=False
    if enable_raytune:
        shim=_install_numpy_bool8_compat(); print('[compat] Ray Tune enabled; NumPy bool8 compatibility checked.',flush=True)
    else: print(f'[compat] Ray Tune disabled (previous={previous!r}).',flush=True)
    return {'raytune_enabled':enable_raytune,'raytune_previous_setting':previous,'numpy_bool8_shim':shim}


def resolve_initial_model(model_name: str, run: Path, *, explicit_weights: Optional[str], policy: str) -> tuple[str,str]:
    if explicit_weights:
        p=Path(explicit_weights).expanduser(); p=p if p.is_absolute() else (ROOT/p).resolve()
        if not p.is_file(): raise SystemExit(f'Explicit --weights file does not exist: {p}')
        return str(p),'pretrained-local'
    for c in _candidate_weight_paths(model_name,run):
        if c.is_file(): print(f'[model] using local pretrained checkpoint: {c.resolve()}',flush=True); return str(c.resolve()),'pretrained-local'
    if policy=='offline': return str(_ensure_offline_architecture(run)),'architecture-scratch-offline'
    if policy not in {'preferred','required'}: raise SystemExit(f'Unknown pretrained policy: {policy}')
    print(f'[model] local {Path(model_name).name} not found; pretrained policy={policy}, allowing Ultralytics download attempt.',flush=True)
    return model_name,'pretrained-download'


def _make_model(YOLO: Any, source: str, mode: str, policy: str, run: Path) -> tuple[Any,str,str]:
    try: return YOLO(source),source,mode
    except Exception as exc:
        if mode!='pretrained-download' or policy=='required': raise
        arch=_ensure_offline_architecture(run)
        print(f'[warning] pretrained download/load failed: {type(exc).__name__}: {exc}\n[fallback] scratch with {arch}',flush=True)
        return YOLO(str(arch)),str(arch),'architecture-scratch-after-download-failure'


def _load_config(path: Path) -> dict[str,Any]:
    if not path.is_file(): raise SystemExit(f'Missing v1.0 training config: {path}')
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def _phase_kwargs(cfg: dict[str,Any], phase_name: str, epochs: int, data: Path, run: Path, device: str|None, scratch: bool) -> dict[str,Any]:
    common=['imgsz','batch','workers','patience','weight_decay','seed']; out={k:cfg[k] for k in common if k in cfg}; out.update(cfg.get(phase_name,{}) or {})
    out.update({'epochs':int(epochs),'data':str(data),'project':str(run/'yolo_v10_runs'),'exist_ok':True,'val':True})
    out['name']={'phase1':'phase1_base','phase2':'phase2_curriculum','phase3':'phase3_fine_line'}[phase_name]
    if device is not None: out['device']=device
    if scratch: out['amp']=False; out['plots']=False
    return out


def _prediction_rows(result: Any) -> list[dict[str,Any]]:
    out=[]
    if result.boxes is None: return out
    for xy,cf,cl in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
        cid=int(cl)
        if 0<=cid<len(CLASSES): out.append({'bbox':[float(x) for x in xy],'confidence':float(cf),'type':CLASSES[cid]})
    return out


def mine_phase2_confusions(YOLO: Any, weights: Path, run: Path, cfg: dict[str,Any]) -> dict[str,Any]:
    mining=cfg.get('confusion_mining',{}) or {}
    if not bool(mining.get('enabled',True)):
        return {'enabled':False,'mined':0,'candidate_count':0,'extra_images':0}
    root=run/'yolo_v10_dataset'; candidate_path=root/'fine_line_candidates.jsonl'
    candidates=read_jsonl(candidate_path)
    phase3_images=root/'fine_line'/'images'/'train'; phase3_labels=root/'fine_line'/'labels'/'train'
    for p in phase3_images.glob('mined_*'): p.unlink()
    for p in phase3_labels.glob('mined_*'): p.unlink()
    min_conf=float(mining.get('min_prediction_conf',.03)); match_iou=float(mining.get('match_iou',.3)); min_correct=float(mining.get('min_correct_conf',.55)); extra=max(1,int(mining.get('hard_extra_repeat',3)))
    model=YOLO(str(weights)); mined=[]; counts={c:0 for c in set(c['defect_type'] for c in candidates)}; extra_images=0
    for idx,row in enumerate(candidates):
        res=model.predict(source=row['image_path'],conf=min_conf,iou=float(cfg.get('iou_threshold',.5)),verbose=False)[0]
        preds=_prediction_rows(res); gt=[float(x) for x in row['bbox_xyxy']]
        scored=[(iou(p['bbox'],gt),p) for p in preds]; best_i,best_p=max(scored,default=(0.0,None),key=lambda x:x[0])
        correct_conf=max([p['confidence'] for s,p in scored if s>=match_iou and p['type']==row['defect_type']],default=0.0)
        predicted=best_p['type'] if best_i>=match_iou and best_p else None
        hard=(best_i<match_iou) or (predicted!=row['defect_type']) or (correct_conf<min_correct)
        if not hard: continue
        counts[row['defect_type']]=counts.get(row['defect_type'],0)+1
        mined.append({**row,'best_iou':best_i,'localized_predicted_type':predicted,'correct_confidence':correct_conf,'reason':'miss' if best_i<match_iou else 'class_confusion' if predicted!=row['defect_type'] else 'low_correct_confidence'})
        src_img=Path(row['image_path']); src_lab=Path(row['label_path'])
        for rix in range(extra):
            stem=f'mined_{idx:05d}_r{rix}_{src_img.stem}'
            shutil.copy2(src_img,phase3_images/(stem+src_img.suffix)); shutil.copy2(src_lab,phase3_labels/(stem+'.txt')); extra_images+=1
    report={'enabled':True,'candidate_count':len(candidates),'mined':len(mined),'extra_repeat':extra,'extra_images':extra_images,'mined_by_class':dict(sorted(counts.items())),'settings':mining,'details':mined}
    out=run/'yolo_v10_confusion_mining.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"[mining] candidates={len(candidates)} mined={len(mined)} extra_images={extra_images} by_class={report['mined_by_class']}",flush=True)
    return report


def main() -> None:
    ap=argparse.ArgumentParser(description='Train v1.0 YOLO: pretrained base -> robust curriculum -> fine-line confusion fine-tune.')
    ap.add_argument('run_dir'); ap.add_argument('--config',default=str(DEFAULT_CONFIG)); ap.add_argument('--model',default=None); ap.add_argument('--weights',default=None)
    ap.add_argument('--pretrained-policy',choices=['preferred','required','offline'],default=None); ap.add_argument('--epochs',type=int,default=None)
    ap.add_argument('--phase1-epochs',type=int,default=None); ap.add_argument('--phase2-epochs',type=int,default=None); ap.add_argument('--phase3-epochs',type=int,default=None)
    ap.add_argument('--device',default=None); ap.add_argument('--enable-raytune',action='store_true'); ap.add_argument('--skip-confusion-mining',action='store_true')
    args=ap.parse_args()
    run=Path(args.run_dir).expanduser().resolve(); config_path=Path(args.config).expanduser(); config_path=config_path if config_path.is_absolute() else (ROOT/config_path).resolve(); cfg=_load_config(config_path)
    data_root=run/'yolo_v10_dataset'; data_paths={p:data_root/f'dataset_{p}.yaml' for p in ('base','curriculum','fine_line')}
    for p in data_paths.values():
        if not p.exists(): raise SystemExit(f'Missing {p}. Run export_yolo_v10_dataset.py first.')
    try: from ultralytics import YOLO
    except ImportError: raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')
    integrations=_configure_integrations(args.enable_raytune)
    model_name=str(args.model or cfg.get('model','yolo11n.pt')); policy=str(args.pretrained_policy or cfg.get('pretrained_policy','preferred'))
    source,init_mode=resolve_initial_model(model_name,run,explicit_weights=args.weights,policy=policy); model,actual_source,init_mode=_make_model(YOLO,source,init_mode,policy,run)

    defaults=[int(cfg.get('phase1_epochs',70)),int(cfg.get('phase2_epochs',50)),int(cfg.get('phase3_epochs',25))]
    if args.epochs is not None:
        total=max(3,int(args.epochs)); s=sum(defaults); p1=max(1,round(total*defaults[0]/s)); p2=max(1,round(total*defaults[1]/s)); p3=max(1,total-p1-p2)
    else: p1,p2,p3=defaults
    if args.phase1_epochs is not None: p1=max(1,args.phase1_epochs)
    if args.phase2_epochs is not None: p2=max(1,args.phase2_epochs)
    if args.phase3_epochs is not None: p3=max(1,args.phase3_epochs)

    scratch=init_mode.startswith('architecture-scratch')
    c1=_phase_kwargs(cfg,'phase1',p1,data_paths['base'],run,args.device,scratch); print(f'[phase1] epochs={p1} init={init_mode}',flush=True); model.train(**c1)
    b1=run/'yolo_v10_runs'/'phase1_base'/'weights'/'best.pt'
    if not b1.exists(): raise SystemExit(f'Phase-1 best weights missing: {b1}')
    m2=YOLO(str(b1)); c2=_phase_kwargs(cfg,'phase2',p2,data_paths['curriculum'],run,args.device,False); print(f'[phase2] epochs={p2} loading={b1}',flush=True); m2.train(**c2)
    b2=run/'yolo_v10_runs'/'phase2_curriculum'/'weights'/'best.pt'
    if not b2.exists(): raise SystemExit(f'Phase-2 best weights missing: {b2}')

    if args.skip_confusion_mining:
        for folder in (run/'yolo_v10_dataset'/'fine_line'/'images'/'train', run/'yolo_v10_dataset'/'fine_line'/'labels'/'train'):
            for p in folder.glob('mined_*'):
                p.unlink()
        mining_report={'enabled':False,'skipped_by_cli':True,'candidate_count':0,'mined':0,'extra_images':0}
    else:
        mining_report=mine_phase2_confusions(YOLO,b2,run,cfg)

    m3=YOLO(str(b2)); c3=_phase_kwargs(cfg,'phase3',p3,data_paths['fine_line'],run,args.device,False); print(f"[phase3] epochs={p3} loading={b2} mined_extra={mining_report.get('extra_images',0)}",flush=True); m3.train(**c3)
    b3=run/'yolo_v10_runs'/'phase3_fine_line'/'weights'/'best.pt'
    if not b3.exists(): raise SystemExit(f'Phase-3 best weights missing: {b3}')
    info={'requested_model':model_name,'model_source':actual_source,'initialization_mode':init_mode,'pretrained_policy':policy,'integrations':integrations,
          'phase1':{'epochs':p1,'data':str(data_paths['base']),'best_weights':str(b1.resolve()),'config':c1},
          'phase2':{'epochs':p2,'data':str(data_paths['curriculum']),'best_weights':str(b2.resolve()),'config':c2},
          'confusion_mining':mining_report,
          'phase3':{'epochs':p3,'data':str(data_paths['fine_line']),'best_weights':str(b3.resolve()),'config':c3},
          'final_best_weights':str(b3.resolve())}
    out=run/'yolo_v10_training.json'; out.write_text(json.dumps(info,indent=2),encoding='utf-8'); print(json.dumps(info,indent=2)); print('training_report='+str(out))


if __name__=='__main__': main()
