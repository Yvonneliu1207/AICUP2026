#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PIPELINE_CONFIG = ROOT / 'configs' / 'pipeline.local-qwen.v08-yolo-robust.yaml'
PREP_STAGES = [
    '00_bootstrap_data',
    '01_data_profile',
    '02_generate_synthetic',
    '03_quality_gate',
    '04_vlm_instruction_data',
    '05_build_rag',
]


def call(args):
    args = [str(x) for x in args]
    print('+', ' '.join(args), flush=True)
    subprocess.run(args, check=True, cwd=ROOT)


def resolve_from_root(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (ROOT / p).resolve()


def ensure_prerequisites(run: Path, pipeline_config: Path, auto_prepare: bool) -> None:
    accepted = run / '03_quality_gate' / 'accepted_manifest.jsonl'
    hard_negatives = run / '02_generate_synthetic' / 'hard_negatives' / 'hard_negative_manifest.jsonl'

    if accepted.exists() and hard_negatives.exists():
        print(f'[ok] v0.8 prerequisites already exist: {accepted}', flush=True)
        return

    missing = [str(p) for p in (accepted, hard_negatives) if not p.exists()]
    prep_cmd = [
        sys.executable, '-m', 'aicup_pipeline.cli', 'run',
        '--config', str(pipeline_config), '--stages', *PREP_STAGES,
    ]
    if not auto_prepare:
        raise SystemExit(
            'Missing v0.8 prerequisite artifact(s):\n  - '
            + '\n  - '.join(missing)
            + '\nRun the Qwen preflight stages first, e.g.:\n  '
            + ' '.join(prep_cmd)
        )

    if not pipeline_config.exists():
        raise SystemExit(f'Pipeline config not found: {pipeline_config}')

    print('[prepare] Missing Qwen/generation artifacts; running stages 00 through 05 explicitly.', flush=True)
    call(prep_cmd)

    still_missing = [str(p) for p in (accepted, hard_negatives) if not p.exists()]
    if still_missing:
        raise SystemExit(
            'Preflight completed but required artifact(s) are still missing:\n  - '
            + '\n  - '.join(still_missing)
            + f'\nExpected run directory: {run}\n'
            + f'Config: {pipeline_config}\n'
            + 'Note: --stages in this project means an explicit selected subset plus declared dependencies; '
              '05_build_rag has no dependency on 03_quality_gate, so v0.8.4 explicitly selects 00..05.'
        )

    print('[ok] v0.8 prerequisites prepared successfully.', flush=True)


def main():
    ap = argparse.ArgumentParser(
        description='Run v0.8 YOLO detector workflow. Missing Qwen/generation prerequisites are prepared automatically.'
    )
    ap.add_argument('run_dir')
    ap.add_argument('--device', default=None)
    ap.add_argument('--model', default=None)
    ap.add_argument('--weights', default=None, help='Explicit LOCAL YOLO .pt checkpoint; no download is attempted.')
    ap.add_argument('--allow-download', action='store_true', help='Allow Ultralytics to download a missing pretrained checkpoint.')
    ap.add_argument('--enable-raytune', action='store_true', help='Enable optional Ray Tune callbacks during YOLO training (off by default).')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--pipeline-config', default=str(DEFAULT_PIPELINE_CONFIG))
    ap.add_argument('--no-auto-prepare', action='store_true')
    args = ap.parse_args()

    run = resolve_from_root(args.run_dir)
    pipeline_config = resolve_from_root(args.pipeline_config)
    ensure_prerequisites(run, pipeline_config, auto_prepare=not args.no_auto_prepare)

    call([sys.executable, 'scripts/export_yolo_v08_dataset.py', run])
    if not args.skip_train:
        cmd = [sys.executable, 'scripts/train_yolo_v08.py', run]
        if args.device is not None:
            cmd += ['--device', args.device]
        if args.model:
            cmd += ['--model', args.model]
        if args.weights:
            cmd += ['--weights', args.weights]
        if args.allow_download:
            cmd += ['--allow-download']
        if args.enable_raytune:
            cmd += ['--enable-raytune']
        if args.epochs:
            cmd += ['--epochs', str(args.epochs)]
        call(cmd)
    call([sys.executable, 'scripts/evaluate_yolo_v08.py', run])
    call([sys.executable, 'scripts/sweep_yolo_v08_confidence.py', run])


if __name__ == '__main__':
    main()
