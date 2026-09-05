#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v09.yaml'
CLASSES = [
    'broken_cell', 'dead_cell', 'delamination', 'discoloration', 'finger_failure',
    'hotspot', 'micro_crack', 'pid', 'snail_trail', 'solder_failure',
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(
            f'Missing required manifest: {path}\n'
            'Prepare v0.9 prerequisites first, preferably with:\n'
            '  python scripts/run_v09_yolo.py runs/local_qwen_v09_pretrained_curriculum --device 0'
        )
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + ('\n' if rows else ''), encoding='utf-8')


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def clip_bbox(bbox: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(width - 1), float(x1)))
    y1 = max(0.0, min(float(height - 1), float(y1)))
    x2 = max(x1 + 1.0, min(float(width), float(x2)))
    y2 = max(y1 + 1.0, min(float(height), float(y2)))
    return [x1, y1, x2, y2]


def add_context(bbox: list[float], defect_type: str, width: int, height: int, cfg: dict[str, Any]) -> list[float]:
    pad = (cfg.get('annotation_context_px', {}) or {}).get(defect_type, [0, 0])
    if isinstance(pad, (int, float)):
        px = py = float(pad)
    else:
        px = float(pad[0]) if len(pad) >= 1 else 0.0
        py = float(pad[1]) if len(pad) >= 2 else px
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return clip_bbox([x1 - px, y1 - py, x2 + px, y2 + py], width, height)


def yolo_line(defect_type: str, bbox: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = bbox
    cid = CLASSES.index(defect_type)
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f'{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n'


def weak_keep(row: dict[str, Any]) -> float | None:
    p = row.get('parameters', {}) or {}
    value = p.get('robustness_defect_keep')
    return float(value) if value is not None else None


def is_weak(row: dict[str, Any]) -> bool:
    p = row.get('parameters', {}) or {}
    return str(p.get('robustness_profile', 'nominal')) == 'weak_defect'


def curriculum_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    repeats = (cfg.get('hard_class_repeats', {}) or {})
    repeat = int(repeats.get(str(row['defect_type']), 1))
    if is_weak(row):
        repeat = max(repeat, int(cfg.get('weak_repeat', 2)))
        keep = weak_keep(row)
        if keep is not None and keep <= float(cfg.get('very_weak_keep', 0.45)):
            repeat = max(repeat, int(cfg.get('very_weak_repeat', 3)))
    return max(1, repeat)


def normal_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    applied = set(str(x) for x in (row.get('robustness_degradations', []) or []))
    focus = set(str(x) for x in (cfg.get('hard_negative_focus', []) or []))
    hits = len(applied & focus)
    # Prior v0.7/v0.8 analysis showed compound sensor/geometric negatives are most dangerous.
    return int(cfg.get('hard_negative_repeat', 2)) if hits >= 2 else 1


def prepare_dirs(root: Path) -> None:
    for phase in ('base', 'curriculum'):
        for split in ('train', 'val'):
            (root / phase / 'images' / split).mkdir(parents=True, exist_ok=True)
            (root / phase / 'labels' / split).mkdir(parents=True, exist_ok=True)


def copy_defect(row: dict[str, Any], dst_root: Path, split: str, name: str, bbox: list[float]) -> str:
    src = Path(row['image_path'])
    dst = dst_root / 'images' / split / name
    shutil.copy2(src, dst)
    label = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    label.write_text(yolo_line(str(row['defect_type']), bbox, int(row['width']), int(row['height'])), encoding='utf-8')
    return str(dst.resolve())


def copy_normal(row: dict[str, Any], dst_root: Path, split: str, name: str) -> str:
    src = Path(row['image_path'])
    dst = dst_root / 'images' / split / name
    shutil.copy2(src, dst)
    (dst_root / 'labels' / split / (Path(name).stem + '.txt')).write_text('', encoding='utf-8')
    return str(dst.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description='Export v0.9 two-stage YOLO curriculum dataset.')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    cfg = load_config(config_path)

    out = Path(args.output).expanduser().resolve() if args.output else run / 'yolo_v09_dataset'
    if out.exists():
        shutil.rmtree(out)
    prepare_dirs(out)

    defects = read_jsonl(run / '03_quality_gate' / 'accepted_manifest.jsonl')
    normals = read_jsonl(run / '02_generate_synthetic' / 'hard_negatives' / 'hard_negative_manifest.jsonl')

    rng = random.Random(int(cfg.get('seed', 42)))
    normals = list(normals)
    rng.shuffle(normals)
    normal_train_fraction = max(0.0, min(1.0, float(cfg.get('normal_train_fraction', 0.375))))
    normal_cut = int(round(len(normals) * normal_train_fraction))
    normal_train = normals[:normal_cut]
    normal_val = normals[normal_cut:]

    phase1_min_weak_keep = float(cfg.get('phase1_min_weak_keep', 0.55))
    eval_meta: list[dict[str, Any]] = []
    curriculum_meta: list[dict[str, Any]] = []
    base_train_counts: Counter[str] = Counter()
    curriculum_train_counts: Counter[str] = Counter()

    # Validation: one canonical copy per sample in both dataset phases.
    val_defects = [r for r in defects if r.get('split') != 'train']
    for i, row in enumerate(val_defects):
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        src = Path(row['image_path'])
        name = f'defect_val_{i:05d}_{src.name}'
        base_path = copy_defect(row, out / 'base', 'val', name, bbox)
        copy_defect(row, out / 'curriculum', 'val', name, bbox)
        p = row.get('parameters', {}) or {}
        eval_meta.append({
            'image_path': base_path,
            'phase2_image_path': str((out / 'curriculum' / 'images' / 'val' / name).resolve()),
            'split': 'val', 'kind': 'defect', 'defect_type': dtype,
            'bbox_xyxy': bbox, 'original_bbox_xyxy': row['bbox_xyxy'],
            'width': row['width'], 'height': row['height'],
            'robustness_profile': p.get('robustness_profile', 'nominal'),
            'robustness_degradations': p.get('robustness_degradations', []) or [],
            'robustness_scale': p.get('robustness_scale'),
            'secondary_type': p.get('robustness_secondary_type'),
            'weak_keep': p.get('robustness_defect_keep'),
        })

    for i, row in enumerate(normal_val):
        src = Path(row['image_path'])
        name = f'normal_val_{i:05d}_{src.name}'
        base_path = copy_normal(row, out / 'base', 'val', name)
        copy_normal(row, out / 'curriculum', 'val', name)
        applied = row.get('robustness_degradations', []) or []
        eval_meta.append({
            'image_path': base_path,
            'phase2_image_path': str((out / 'curriculum' / 'images' / 'val' / name).resolve()),
            'split': 'val', 'kind': 'normal', 'defect_type': 'normal', 'bbox_xyxy': None,
            'original_bbox_xyxy': None, 'width': row.get('width'), 'height': row.get('height'),
            'robustness_profile': 'normal', 'robustness_degradations': applied,
            'robustness_scale': None, 'secondary_type': None, 'weak_keep': None,
        })

    # Phase 1: all normal/strong examples + only medium weak examples.
    train_defects = [r for r in defects if r.get('split') == 'train']
    base_index = 0
    for row in train_defects:
        keep = weak_keep(row)
        if is_weak(row) and keep is not None and keep < phase1_min_weak_keep:
            continue
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        src = Path(row['image_path'])
        name = f'defect_train_{base_index:05d}_{src.name}'
        copy_defect(row, out / 'base', 'train', name, bbox)
        base_train_counts[dtype] += 1
        base_index += 1

    for i, row in enumerate(normal_train):
        copy_normal(row, out / 'base', 'train', f'normal_train_{i:05d}_{Path(row["image_path"]).name}')
        base_train_counts['normal'] += 1

    # Phase 2: all defects, oversampling hard classes and weak examples.
    cidx = 0
    for row in train_defects:
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        rep = curriculum_repeat(row, cfg)
        for rix in range(rep):
            src = Path(row['image_path'])
            name = f'defect_cur_{cidx:05d}_r{rix}_{src.name}'
            dst = copy_defect(row, out / 'curriculum', 'train', name, bbox)
            curriculum_train_counts[dtype] += 1
            curriculum_meta.append({
                'image_path': dst, 'kind': 'defect', 'defect_type': dtype, 'repeat_index': rix,
                'repeat_count': rep, 'weak_keep': weak_keep(row), 'bbox_xyxy': bbox,
            })
            cidx += 1

    nidx = 0
    for row in normal_train:
        rep = normal_repeat(row, cfg)
        for rix in range(rep):
            src = Path(row['image_path'])
            name = f'normal_cur_{nidx:05d}_r{rix}_{src.name}'
            dst = copy_normal(row, out / 'curriculum', 'train', name)
            curriculum_train_counts['normal'] += 1
            curriculum_meta.append({
                'image_path': dst, 'kind': 'normal', 'defect_type': 'normal', 'repeat_index': rix,
                'repeat_count': rep, 'robustness_degradations': row.get('robustness_degradations', []) or [],
            })
            nidx += 1

    names = {i: n for i, n in enumerate(CLASSES)}
    for phase in ('base', 'curriculum'):
        data = {'path': str((out / phase).resolve()), 'train': 'images/train', 'val': 'images/val', 'names': names}
        (out / f'dataset_{phase}.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')

    write_jsonl(out / 'evaluation_metadata.jsonl', eval_meta)
    write_jsonl(out / 'curriculum_train_manifest.jsonl', curriculum_meta)

    summary = {
        'accepted_defects': len(defects),
        'defect_train_unique': len(train_defects),
        'defect_val': len(val_defects),
        'normal_total': len(normals),
        'normal_train_unique': len(normal_train),
        'normal_val': len(normal_val),
        'phase1_train_images': sum(base_train_counts.values()),
        'phase2_train_images': sum(curriculum_train_counts.values()),
        'base_train_counts': dict(sorted(base_train_counts.items())),
        'curriculum_train_counts': dict(sorted(curriculum_train_counts.items())),
        'phase1_min_weak_keep': phase1_min_weak_keep,
        'normal_representation': 'empty YOLO label/background',
        'annotation_context_px': cfg.get('annotation_context_px', {}),
        'classes': CLASSES,
    }
    (out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('base=' + str(out / 'dataset_base.yaml'))
    print('curriculum=' + str(out / 'dataset_curriculum.yaml'))


if __name__ == '__main__':
    main()
