#!/usr/bin/env python3
from __future__ import annotations
import argparse,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
DEFAULT_PIPELINE_CONFIG=ROOT/'configs'/'pipeline.local-qwen.v13-context-weak.yaml'; DEFAULT_YOLO_CONFIG=ROOT/'configs'/'yolo.v13.yaml'; PREP=['00_bootstrap_data','01_data_profile','02_generate_synthetic','03_quality_gate','04_vlm_instruction_data','05_build_rag']
def call(args):
    cmd=[str(x) for x in args]; print('+',' '.join(cmd),flush=True); subprocess.run(cmd,check=True,cwd=ROOT)
def resolve(p):
    x=Path(p).expanduser(); return x.resolve() if x.is_absolute() else (ROOT/x).resolve()
def link_prereqs(run:Path,src:Path)->None:
    for name in ('02_generate_synthetic','03_quality_gate'):
        dst=run/name; origin=src/name
        if dst.exists() or dst.is_symlink():continue
        if not origin.is_dir():raise SystemExit(f'Cannot reuse prerequisite; missing {origin}')
        run.mkdir(parents=True,exist_ok=True); dst.symlink_to(origin.resolve(),target_is_directory=True); print(f'[reuse] {dst} -> {origin.resolve()}',flush=True)
def ensure(run,pcfg,auto,reuse_from=None):
    if reuse_from:link_prereqs(run,reuse_from)
    accepted=run/'03_quality_gate'/'accepted_manifest.jsonl'; neg=run/'02_generate_synthetic'/'hard_negatives'/'hard_negative_manifest.jsonl'
    if accepted.exists() and neg.exists():print(f'[ok] v1.3 prerequisites already exist: {accepted}',flush=True);return
    if not auto:raise SystemExit('Missing prerequisites. Use --reuse-prerequisites-from, or omit --no-auto-prepare.')
    from aicup_pipeline.orchestrator import PipelineOrchestrator
    from aicup_pipeline.utils import load_yaml
    cfg=load_yaml(pcfg);cfg.setdefault('run',{})['run_id']=run.name;cfg['run']['output_dir']=str(run.parent.resolve());print('[prepare] running stages 00 through 05.',flush=True);orch=PipelineOrchestrator(project_root=ROOT,config=cfg);orch.run(selected=PREP)
    if not accepted.exists() or not neg.exists():raise SystemExit('Preparation finished but required Stage02/03 manifests are missing.')
def valid_training(run):
    import json
    p=run/'yolo_v13_training.json'
    if not p.exists():return False
    try:d=json.loads(p.read_text());return bool(d.get('candidate_weights')) and all(Path(x).is_file() for x in d['candidate_weights'].values())
    except Exception:return False
def main():
    ap=argparse.ArgumentParser(description='One-command v1.3 context-aware fine-line expert + weak-signal curriculum workflow.')
    ap.add_argument('run_dir');ap.add_argument('--device',default=None);ap.add_argument('--model');ap.add_argument('--weights');ap.add_argument('--pretrained-policy',choices=['preferred','required','offline']);ap.add_argument('--epochs',type=int);ap.add_argument('--phase1-epochs',type=int);ap.add_argument('--phase2-epochs',type=int);ap.add_argument('--phase3-weak-epochs',type=int);ap.add_argument('--context-epochs',type=int);ap.add_argument('--enable-raytune',action='store_true');ap.add_argument('--reuse-v12-detectors',help='Import v1.2 Phase-2 best.pt and skip YOLO retraining; ideal first v1.3 A/B.');ap.add_argument('--reuse-prerequisites-from',help='Explicitly symlink compatible Stage02/03 from an older run.');ap.add_argument('--skip-train',action='store_true');ap.add_argument('--skip-context-expert',action='store_true');ap.add_argument('--skip-mixed-matrix',action='store_true');ap.add_argument('--real-manifest');ap.add_argument('--resume',action='store_true',help='Skip completed v1.3 artifacts when their expected outputs already exist.');ap.add_argument('--pipeline-config',default=str(DEFAULT_PIPELINE_CONFIG));ap.add_argument('--yolo-config',default=str(DEFAULT_YOLO_CONFIG));ap.add_argument('--no-auto-prepare',action='store_true');args=ap.parse_args();run=resolve(args.run_dir);pcfg=resolve(args.pipeline_config);ycfg=resolve(args.yolo_config);ensure(run,pcfg,not args.no_auto_prepare,resolve(args.reuse_prerequisites_from) if args.reuse_prerequisites_from else None)
    audit=run/'yolo_v13_dataset_audit.json'
    if not (args.resume and audit.exists()):call([sys.executable,'scripts/export_yolo_v13_dataset.py',run,'--config',ycfg]);call([sys.executable,'scripts/audit_yolo_v13_dataset.py',run])
    else:print('[resume] dataset export/audit already complete',flush=True)
    if not (args.resume and valid_training(run)):
        if args.reuse_v12_detectors:call([sys.executable,'scripts/import_v12_candidates_for_v13.py',run,resolve(args.reuse_v12_detectors)])
        elif not args.skip_train:
            cmd=[sys.executable,'scripts/train_yolo_v13.py',run,'--config',ycfg]
            if args.device is not None:cmd+=['--device',args.device]
            if args.model:cmd+=['--model',args.model]
            if args.weights:cmd+=['--weights',args.weights]
            if args.pretrained_policy:cmd+=['--pretrained-policy',args.pretrained_policy]
            if args.epochs is not None:cmd+=['--epochs',args.epochs]
            if args.phase1_epochs is not None:cmd+=['--phase1-epochs',args.phase1_epochs]
            if args.phase2_epochs is not None:cmd+=['--phase2-epochs',args.phase2_epochs]
            if args.phase3_weak_epochs is not None:cmd+=['--phase3-weak-epochs',args.phase3_weak_epochs]
            if args.enable_raytune:cmd+=['--enable-raytune']
            call(cmd)
    else:print('[resume] detector candidates already available',flush=True)
    expert=run/'yolo_v13_context_expert'/'context_expert.pt'
    if not args.skip_context_expert and not (args.resume and expert.exists()):
        cmd=[sys.executable,'scripts/train_v13_context_expert.py',run,'--config',ycfg]
        if args.device is not None:cmd+=['--device',args.device]
        if args.context_epochs is not None:cmd+=['--epochs',args.context_epochs]
        call(cmd)
    elif args.resume and expert.exists():print('[resume] context expert already trained',flush=True)
    sel=run/'yolo_v13_model_selection.json'
    if not (args.resume and sel.exists()):
        cmd=[sys.executable,'scripts/select_yolo_v13_champion.py',run,'--config',ycfg]
        if args.device is not None:cmd+=['--device',args.device]
        call(cmd)
    else:print('[resume] champion selection already complete',flush=True)
    sweep=run/'yolo_v13_confidence_sweep.json'
    if not (args.resume and sweep.exists()):
        cmd=[sys.executable,'scripts/sweep_yolo_v13_confidence.py',run,'--config',ycfg]
        if args.device is not None:cmd+=['--device',args.device]
        call(cmd)
    evalp=run/'yolo_v13_evaluation.json'
    if not (args.resume and evalp.exists()):
        cmd=[sys.executable,'scripts/evaluate_yolo_v13.py',run,'--config',ycfg,'--use-balanced']
        if args.device is not None:cmd+=['--device',args.device]
        if args.real_manifest:cmd+=['--real-manifest',resolve(args.real_manifest)]
        call(cmd)
    if not args.skip_mixed_matrix:
        mm=run/'yolo_v13_mixed_matrix_evaluation.json'
        if not (args.resume and mm.exists()):
            call([sys.executable,'scripts/build_v13_mixed_matrix.py',run,'--config',ycfg]);cmd=[sys.executable,'scripts/evaluate_v13_mixed_matrix.py',run,'--config',ycfg]
            if args.device is not None:cmd+=['--device',args.device]
            call(cmd)
    call([sys.executable,'scripts/report_v13_adaptive.py',run]);print('[done] v1.3 workflow completed.',flush=True)
if __name__=='__main__':main()
