#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PIPELINE_CONFIG = ROOT / 'configs' / 'pipeline.local-qwen.v12-stable-pairwise.yaml'
DEFAULT_YOLO_CONFIG = ROOT / 'configs' / 'yolo.v12.yaml'
PREP_STAGES = ['00_bootstrap_data', '01_data_profile', '02_generate_synthetic', '03_quality_gate', '04_vlm_instruction_data', '05_build_rag']


def call(args: list[object]) -> None:
    cmd = [str(x) for x in args]
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def resolve(p: str | Path) -> Path:
    x = Path(p).expanduser()
    return x.resolve() if x.is_absolute() else (ROOT / x).resolve()


def ensure_prerequisites(run: Path, pipeline_config: Path, auto_prepare: bool) -> None:
    accepted = run / '03_quality_gate' / 'accepted_manifest.jsonl'
    negatives = run / '02_generate_synthetic' / 'hard_negatives' / 'hard_negative_manifest.jsonl'
    if accepted.exists() and negatives.exists():
        print(f'[ok] v1.2 prerequisites already exist: {accepted}', flush=True)
        return
    if not auto_prepare:
        raise SystemExit('Missing v1.2 prerequisites. Re-run without --no-auto-prepare or link/copy compatible Stage 02/03 artifacts.')
    if not pipeline_config.exists():
        raise SystemExit(f'Pipeline config not found: {pipeline_config}')
    from aicup_pipeline.orchestrator import PipelineOrchestrator
    from aicup_pipeline.utils import load_yaml
    cfg = load_yaml(pipeline_config)
    cfg.setdefault('run', {})['run_id'] = run.name
    cfg['run']['output_dir'] = str(run.parent.resolve())
    print('[prepare] running stages 00 through 05 with run path synchronized to requested run_dir.', flush=True)
    orch = PipelineOrchestrator(project_root=ROOT, config=cfg)
    orch.run(selected=PREP_STAGES)
    print(f'[prepare] effective run directory: {orch.run_dir}', flush=True)
    missing = [p for p in (accepted, negatives) if not p.exists()]
    if missing:
        raise SystemExit('Preflight completed but required artifacts are missing:\n  - ' + '\n  - '.join(str(p) for p in missing))
    print('[ok] v1.2 prerequisites prepared successfully.', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='One-command v1.2 adaptive model-selection + failure-specific curriculum workflow.')
    ap.add_argument('run_dir')
    ap.add_argument('--device', default=None)
    ap.add_argument('--model', default=None)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--pretrained-policy', choices=['preferred', 'required', 'offline'], default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--phase1-epochs', type=int, default=None)
    ap.add_argument('--phase2-epochs', type=int, default=None)
    ap.add_argument('--phase3-finger-epochs', type=int, default=None)
    ap.add_argument('--phase3-snail-epochs', type=int, default=None)
    ap.add_argument('--enable-raytune', action='store_true')
    ap.add_argument('--skip-failure-mining', action='store_true')
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--reuse-v11-detectors', default=None, help='Import Phase-2/Finger/Snail best.pt from an existing v1.1 run and skip detector retraining.')
    ap.add_argument('--skip-mixed-matrix', action='store_true')
    ap.add_argument('--skip-pairwise', action='store_true', help='Skip crop-level fine-line pairwise reclassifier training/candidates.')
    ap.add_argument('--real-manifest', default=None, help='Optional real EL JSONL benchmark; never used for training, candidate selection, or threshold selection.')
    ap.add_argument('--pipeline-config', default=str(DEFAULT_PIPELINE_CONFIG))
    ap.add_argument('--yolo-config', default=str(DEFAULT_YOLO_CONFIG))
    ap.add_argument('--no-auto-prepare', action='store_true')
    args = ap.parse_args()

    run = resolve(args.run_dir)
    pcfg = resolve(args.pipeline_config)
    ycfg = resolve(args.yolo_config)
    ensure_prerequisites(run, pcfg, not args.no_auto_prepare)

    call([sys.executable, 'scripts/export_yolo_v12_dataset.py', run, '--config', ycfg])
    call([sys.executable, 'scripts/audit_yolo_v12_dataset.py', run])

    if args.reuse_v11_detectors:
        call([sys.executable, 'scripts/import_v11_candidates_for_v12.py', run, resolve(args.reuse_v11_detectors)])
    elif not args.skip_train:
        cmd: list[object] = [sys.executable, 'scripts/train_yolo_v12.py', run, '--config', ycfg]
        if args.device is not None:
            cmd += ['--device', args.device]
        if args.model:
            cmd += ['--model', args.model]
        if args.weights:
            cmd += ['--weights', args.weights]
        if args.pretrained_policy:
            cmd += ['--pretrained-policy', args.pretrained_policy]
        if args.epochs is not None:
            cmd += ['--epochs', args.epochs]
        if args.phase1_epochs is not None:
            cmd += ['--phase1-epochs', args.phase1_epochs]
        if args.phase2_epochs is not None:
            cmd += ['--phase2-epochs', args.phase2_epochs]
        if args.phase3_finger_epochs is not None:
            cmd += ['--phase3-finger-epochs', args.phase3_finger_epochs]
        if args.phase3_snail_epochs is not None:
            cmd += ['--phase3-snail-epochs', args.phase3_snail_epochs]
        if args.enable_raytune:
            cmd += ['--enable-raytune']
        if args.skip_failure_mining:
            cmd += ['--skip-failure-mining']
        call(cmd)

    if not args.skip_pairwise:
        call([sys.executable, 'scripts/build_v12_pairwise_dataset.py', run, '--config', ycfg])
        call([sys.executable, 'scripts/train_v12_pairwise_reclassifier.py', run, '--config', ycfg])

    # Selection always happens before final sweep/evaluation. It only reads VAL rows.
    select_cmd: list[object] = [sys.executable, 'scripts/select_yolo_v12_champion.py', run, '--config', ycfg]
    if args.device is not None:
        select_cmd += ['--device', args.device]
    call(select_cmd)
    sweep_cmd: list[object] = [sys.executable, 'scripts/sweep_yolo_v12_confidence.py', run, '--config', ycfg]
    if args.device is not None:
        sweep_cmd += ['--device', args.device]
    call(sweep_cmd)

    eval_cmd: list[object] = [sys.executable, 'scripts/evaluate_yolo_v12.py', run, '--config', ycfg, '--use-balanced']
    if args.device is not None:
        eval_cmd += ['--device', args.device]
    if args.real_manifest:
        eval_cmd += ['--real-manifest', resolve(args.real_manifest)]
    call(eval_cmd)

    if not args.skip_mixed_matrix:
        call([sys.executable, 'scripts/build_v12_mixed_matrix.py', run, '--config', ycfg])
        mixed_cmd: list[object] = [sys.executable, 'scripts/evaluate_v12_mixed_matrix.py', run, '--config', ycfg]
        if args.device is not None:
            mixed_cmd += ['--device', args.device]
        call(mixed_cmd)

    call([sys.executable, 'scripts/report_v12_adaptive.py', run])
    print('[done] v1.2 workflow completed.', flush=True)


if __name__ == '__main__':
    main()
