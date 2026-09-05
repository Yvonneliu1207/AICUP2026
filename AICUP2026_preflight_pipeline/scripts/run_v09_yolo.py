#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PIPELINE_CONFIG = ROOT / 'configs' / 'pipeline.local-qwen.v09-pretrained-curriculum.yaml'
DEFAULT_YOLO_CONFIG = ROOT / 'configs' / 'yolo.v09.yaml'
PREP_STAGES = [
    '00_bootstrap_data', '01_data_profile', '02_generate_synthetic',
    '03_quality_gate', '04_vlm_instruction_data', '05_build_rag',
]


def call(args: list[object]) -> None:
    cmd = [str(x) for x in args]
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def resolve(path_value: str | Path) -> Path:
    p = Path(path_value).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def ensure_prerequisites(run: Path, pipeline_config: Path, auto_prepare: bool) -> None:
    accepted = run / '03_quality_gate' / 'accepted_manifest.jsonl'
    negatives = run / '02_generate_synthetic' / 'hard_negatives' / 'hard_negative_manifest.jsonl'
    if accepted.exists() and negatives.exists():
        print(f'[ok] v0.9 prerequisites already exist: {accepted}', flush=True)
        return
    if not auto_prepare:
        raise SystemExit('Missing v0.9 prerequisites. Re-run without --no-auto-prepare.')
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
        raise SystemExit('Preflight completed but required artifact(s) are missing:\n  - ' + '\n  - '.join(str(p) for p in missing))
    print('[ok] v0.9 prerequisites prepared successfully.', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='One-command v0.9 pretrained + hard-class curriculum YOLO workflow.')
    ap.add_argument('run_dir')
    ap.add_argument('--device', default=None)
    ap.add_argument('--model', default=None)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--pretrained-policy', choices=['preferred', 'required', 'offline'], default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--phase1-epochs', type=int, default=None)
    ap.add_argument('--phase2-epochs', type=int, default=None)
    ap.add_argument('--enable-raytune', action='store_true')
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--pipeline-config', default=str(DEFAULT_PIPELINE_CONFIG))
    ap.add_argument('--yolo-config', default=str(DEFAULT_YOLO_CONFIG))
    ap.add_argument('--no-auto-prepare', action='store_true')
    args = ap.parse_args()

    run = resolve(args.run_dir)
    pipeline_config = resolve(args.pipeline_config)
    yolo_config = resolve(args.yolo_config)
    ensure_prerequisites(run, pipeline_config, auto_prepare=not args.no_auto_prepare)

    call([sys.executable, 'scripts/export_yolo_v09_dataset.py', run, '--config', yolo_config])
    call([sys.executable, 'scripts/audit_yolo_v09_dataset.py', run])

    if not args.skip_train:
        cmd: list[object] = [sys.executable, 'scripts/train_yolo_v09.py', run, '--config', yolo_config]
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
        if args.enable_raytune:
            cmd += ['--enable-raytune']
        call(cmd)

    call([sys.executable, 'scripts/evaluate_yolo_v09.py', run, '--config', yolo_config])
    call([sys.executable, 'scripts/sweep_yolo_v09_confidence.py', run, '--config', yolo_config])
    print('[done] v0.9 workflow completed.', flush=True)


if __name__ == '__main__':
    main()
