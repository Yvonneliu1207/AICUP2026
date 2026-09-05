#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v10.yaml'

from yolo_v10_common import CLASSES, FINE_LINE_CLASSES, add_context, assign_group_splits, file_content_group, read_jsonl, write_jsonl, yolo_line


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def weak_keep(row: dict[str, Any]) -> float | None:
    p = row.get('parameters', {}) or {}
    value = p.get('robustness_defect_keep')
    return float(value) if value is not None else None


def is_weak(row: dict[str, Any]) -> bool:
    return str((row.get('parameters', {}) or {}).get('robustness_profile', 'nominal')) == 'weak_defect'


def curriculum_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    repeat = int((cfg.get('hard_class_repeats', {}) or {}).get(str(row['defect_type']), 1))
    if is_weak(row):
        repeat = max(repeat, int(cfg.get('weak_repeat', 2)))
        keep = weak_keep(row)
        if keep is not None and keep <= float(cfg.get('very_weak_keep', 0.45)):
            repeat = max(repeat, int(cfg.get('very_weak_repeat', 3)))
    return max(1, repeat)


def normal_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    applied = set(str(x) for x in (row.get('robustness_degradations', []) or []))
    focus = set(str(x) for x in (cfg.get('hard_negative_focus', []) or []))
    return int(cfg.get('hard_negative_repeat', 2)) if len(applied & focus) >= 2 else 1


def fine_line_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    dtype = str(row['defect_type'])
    if dtype in set(cfg.get('fine_line_classes', list(FINE_LINE_CLASSES))):
        return max(1, int((cfg.get('fine_line_repeats', {}) or {}).get(dtype, 3)))
    return max(1, int(cfg.get('fine_line_other_class_repeat', 1)))


def prepare_dirs(root: Path) -> None:
    for phase in ('base', 'curriculum', 'fine_line'):
        for split in ('train', 'val'):
            (root / phase / 'images' / split).mkdir(parents=True, exist_ok=True)
            (root / phase / 'labels' / split).mkdir(parents=True, exist_ok=True)
    (root / 'unseen' / 'images').mkdir(parents=True, exist_ok=True)
    (root / 'unseen' / 'labels').mkdir(parents=True, exist_ok=True)


def copy_defect(row: dict[str, Any], dst_root: Path, split: str, name: str, bbox: list[float]) -> tuple[str, str]:
    src = Path(row['image_path'])
    dst = dst_root / 'images' / split / name
    shutil.copy2(src, dst)
    label = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    label.write_text(yolo_line(str(row['defect_type']), bbox, int(row['width']), int(row['height'])), encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def copy_unseen_defect(row: dict[str, Any], out: Path, name: str, bbox: list[float]) -> tuple[str, str]:
    src = Path(row['image_path']); dst = out / 'unseen' / 'images' / name
    shutil.copy2(src, dst)
    label = out / 'unseen' / 'labels' / (Path(name).stem + '.txt')
    label.write_text(yolo_line(str(row['defect_type']), bbox, int(row['width']), int(row['height'])), encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def copy_normal(row: dict[str, Any], dst_root: Path, split: str, name: str) -> tuple[str, str]:
    src = Path(row['image_path']); dst = dst_root / 'images' / split / name
    shutil.copy2(src, dst)
    label = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    label.write_text('', encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def copy_unseen_normal(row: dict[str, Any], out: Path, name: str) -> tuple[str, str]:
    src = Path(row['image_path']); dst = out / 'unseen' / 'images' / name
    shutil.copy2(src, dst)
    label = out / 'unseen' / 'labels' / (Path(name).stem + '.txt')
    label.write_text('', encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def group_id_for(row: dict[str, Any], cache: dict[str, str]) -> str:
    src = str(Path(row.get('source_image') or row['image_path']).expanduser().resolve())
    if src not in cache:
        cache[src] = file_content_group(src)
    return cache[src]


def build_split_map(defects: list[dict[str, Any]], normals: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    cache: dict[str, str] = {}
    defect_group = {str(i): group_id_for(row, cache) for i, row in enumerate(defects)}
    normal_group = {str(i): group_id_for(row, cache) for i, row in enumerate(normals)}
    groups = list(defect_group.values()) + list(normal_group.values())
    split_map = assign_group_splits(groups, cfg.get('group_split', {}) or {}, int(cfg.get('seed', 42)))
    return split_map, defect_group, normal_group


def eval_row(row: dict[str, Any], image_path: str, eval_split: str, bbox: list[float] | None, group_id: str) -> dict[str, Any]:
    p = row.get('parameters', {}) or {}
    return {
        'image_path': image_path,
        'evaluation_split': eval_split,
        'source_group_id': group_id,
        'kind': 'defect' if bbox is not None else 'normal',
        'defect_type': str(row['defect_type']) if bbox is not None else 'normal',
        'bbox_xyxy': bbox,
        'original_bbox_xyxy': row.get('bbox_xyxy'),
        'width': row.get('width'), 'height': row.get('height'),
        'robustness_profile': p.get('robustness_profile', 'nominal') if bbox is not None else 'normal',
        'robustness_degradations': p.get('robustness_degradations', []) if bbox is not None else row.get('robustness_degradations', []) or [],
        'robustness_scale': p.get('robustness_scale') if bbox is not None else None,
        'secondary_type': p.get('robustness_secondary_type') if bbox is not None else None,
        'weak_keep': p.get('robustness_defect_keep') if bbox is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Export v1.0 group-aware three-stage YOLO dataset.')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser(); config_path = config_path if config_path.is_absolute() else (ROOT / config_path).resolve()
    cfg = load_config(config_path)
    out = Path(args.output).expanduser().resolve() if args.output else run / 'yolo_v10_dataset'
    if out.exists(): shutil.rmtree(out)
    prepare_dirs(out)

    defects = read_jsonl(run / '03_quality_gate' / 'accepted_manifest.jsonl')
    normals = read_jsonl(run / '02_generate_synthetic' / 'hard_negatives' / 'hard_negative_manifest.jsonl')
    split_map, defect_groups, normal_groups = build_split_map(defects, normals, cfg)
    group_paths: dict[str, str] = {}
    for row in defects + normals:
        src = str(Path(row.get('source_image') or row['image_path']).resolve())
        gid = file_content_group(src)
        group_paths.setdefault(gid, src)

    defect_by_split: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    normal_by_split: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for i, row in enumerate(defects):
        gid = defect_groups[str(i)]; defect_by_split[split_map[gid]].append((row, gid))
    for i, row in enumerate(normals):
        gid = normal_groups[str(i)]; normal_by_split[split_map[gid]].append((row, gid))

    # Limit normal training count deterministically to avoid overwhelming defect objects.
    rng = random.Random(int(cfg.get('seed', 42)))
    normal_train_pairs = list(normal_by_split['train']); rng.shuffle(normal_train_pairs)
    cap = int(cfg.get('max_normal_train_unique', 0) or 0)
    if cap > 0: normal_train_pairs = normal_train_pairs[:cap]

    phase1_min_weak_keep = float(cfg.get('phase1_min_weak_keep', 0.55))
    base_counts: Counter[str] = Counter(); cur_counts: Counter[str] = Counter(); fine_counts: Counter[str] = Counter()
    eval_meta: list[dict[str, Any]] = []; candidates: list[dict[str, Any]] = []

    # Validation is copied into each trainable phase. Unseen is copied only to a separate non-YOLO-selection directory.
    for split in ('val', 'unseen'):
        for i, (row, gid) in enumerate(defect_by_split[split]):
            dtype = str(row['defect_type']); bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
            name = f'defect_{split}_{i:05d}_{Path(row["image_path"]).name}'
            if split == 'val':
                base_path, _ = copy_defect(row, out / 'base', 'val', name, bbox)
                copy_defect(row, out / 'curriculum', 'val', name, bbox)
                copy_defect(row, out / 'fine_line', 'val', name, bbox)
                eval_meta.append(eval_row(row, base_path, split, bbox, gid))
            else:
                p, _ = copy_unseen_defect(row, out, name, bbox); eval_meta.append(eval_row(row, p, split, bbox, gid))
        for i, (row, gid) in enumerate(normal_by_split[split]):
            name = f'normal_{split}_{i:05d}_{Path(row["image_path"]).name}'
            if split == 'val':
                base_path, _ = copy_normal(row, out / 'base', 'val', name)
                copy_normal(row, out / 'curriculum', 'val', name)
                copy_normal(row, out / 'fine_line', 'val', name)
                eval_meta.append(eval_row(row, base_path, split, None, gid))
            else:
                p, _ = copy_unseen_normal(row, out, name); eval_meta.append(eval_row(row, p, split, None, gid))

    # Phase 1.
    idx = 0
    for row, gid in defect_by_split['train']:
        keep = weak_keep(row)
        if is_weak(row) and keep is not None and keep < phase1_min_weak_keep: continue
        dtype = str(row['defect_type']); bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        copy_defect(row, out / 'base', 'train', f'defect_train_{idx:05d}_{Path(row["image_path"]).name}', bbox)
        base_counts[dtype] += 1; idx += 1
    for i, (row, gid) in enumerate(normal_train_pairs):
        copy_normal(row, out / 'base', 'train', f'normal_train_{i:05d}_{Path(row["image_path"]).name}'); base_counts['normal'] += 1

    # Phase 2 robust curriculum.
    idx = 0
    for row, gid in defect_by_split['train']:
        dtype = str(row['defect_type']); bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        rep = curriculum_repeat(row, cfg)
        for rix in range(rep):
            copy_defect(row, out / 'curriculum', 'train', f'defect_cur_{idx:05d}_r{rix}_{Path(row["image_path"]).name}', bbox)
            cur_counts[dtype] += 1; idx += 1
    idx = 0
    for row, gid in normal_train_pairs:
        rep = normal_repeat(row, cfg)
        for rix in range(rep):
            copy_normal(row, out / 'curriculum', 'train', f'normal_cur_{idx:05d}_r{rix}_{Path(row["image_path"]).name}'); cur_counts['normal'] += 1; idx += 1

    # Phase 3 static fine-line replay. Every class remains represented once; fine-line classes get extra exposure.
    idx = 0
    fine_classes = set(cfg.get('fine_line_classes', list(FINE_LINE_CLASSES)))
    for row, gid in defect_by_split['train']:
        dtype = str(row['defect_type']); bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        rep = fine_line_repeat(row, cfg)
        unique_path = unique_label = None
        for rix in range(rep):
            p, lab = copy_defect(row, out / 'fine_line', 'train', f'defect_fine_{idx:05d}_r{rix}_{Path(row["image_path"]).name}', bbox)
            if rix == 0: unique_path, unique_label = p, lab
            fine_counts[dtype] += 1; idx += 1
        if dtype in fine_classes:
            candidates.append({
                'image_path': unique_path, 'label_path': unique_label, 'defect_type': dtype,
                'bbox_xyxy': bbox, 'width': row['width'], 'height': row['height'], 'source_group_id': gid,
                'weak_keep': weak_keep(row), 'robustness_profile': (row.get('parameters', {}) or {}).get('robustness_profile', 'nominal'),
            })

    fine_normal_fraction = max(0.0, min(1.0, float(cfg.get('fine_line_normal_fraction', 0.35))))
    fine_normals = list(normal_train_pairs); rng.shuffle(fine_normals); fine_normals = fine_normals[:int(round(len(fine_normals) * fine_normal_fraction))]
    for i, (row, gid) in enumerate(fine_normals):
        copy_normal(row, out / 'fine_line', 'train', f'normal_fine_{i:05d}_{Path(row["image_path"]).name}'); fine_counts['normal'] += 1

    names = {i: n for i, n in enumerate(CLASSES)}
    for phase in ('base', 'curriculum', 'fine_line'):
        data = {'path': str((out / phase).resolve()), 'train': 'images/train', 'val': 'images/val', 'names': names}
        (out / f'dataset_{phase}.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')

    write_jsonl(out / 'evaluation_metadata.jsonl', eval_meta)
    write_jsonl(out / 'fine_line_candidates.jsonl', candidates)

    groups_by_split: dict[str, list[str]] = defaultdict(list)
    for gid, split in split_map.items(): groups_by_split[split].append(gid)
    split_payload = {
        'seed': int(cfg.get('seed', 42)),
        'groups': {k: sorted(v) for k, v in groups_by_split.items()},
        'source_group_paths': group_paths,
        'group_count': len(split_map),
        'leakage_count': 0,
    }
    (out / 'source_group_split.json').write_text(json.dumps(split_payload, indent=2), encoding='utf-8')

    summary = {
        'accepted_defects': len(defects), 'normal_total': len(normals),
        'source_group_count': len(split_map),
        'source_group_counts': {k: len(v) for k, v in groups_by_split.items()},
        'defect_unique_counts': {s: len(defect_by_split[s]) for s in ('train','val','unseen')},
        'normal_unique_counts': {s: (len(normal_train_pairs) if s == 'train' else len(normal_by_split[s])) for s in ('train','val','unseen')},
        'phase1_train_images': sum(base_counts.values()), 'phase2_train_images': sum(cur_counts.values()), 'phase3_static_train_images': sum(fine_counts.values()),
        'base_train_counts': dict(sorted(base_counts.items())), 'curriculum_train_counts': dict(sorted(cur_counts.items())), 'fine_line_train_counts': dict(sorted(fine_counts.items())),
        'fine_line_candidate_count': len(candidates), 'phase1_min_weak_keep': phase1_min_weak_keep,
        'annotation_context_px': cfg.get('annotation_context_px', {}), 'normal_representation': 'empty YOLO label/background', 'classes': CLASSES,
    }
    (out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('base=' + str(out / 'dataset_base.yaml'))
    print('curriculum=' + str(out / 'dataset_curriculum.yaml'))
    print('fine_line=' + str(out / 'dataset_fine_line.yaml'))
    print('group_split=' + str(out / 'source_group_split.json'))


if __name__ == '__main__':
    main()
