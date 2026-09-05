#!/usr/bin/env python3
from __future__ import annotations

import argparse
import errno
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'yolo.v12.yaml'

from yolo_v12_common import CLASSES, add_context, assign_group_splits, file_content_group, read_jsonl, write_jsonl, yolo_line


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def weak_keep(row: dict[str, Any]) -> float | None:
    p = row.get('parameters', {}) or {}
    value = p.get('robustness_defect_keep')
    return float(value) if value is not None else None


def robustness_scale(row: dict[str, Any]) -> float | None:
    value = (row.get('parameters', {}) or {}).get('robustness_scale')
    return float(value) if value is not None else None


def is_weak(row: dict[str, Any]) -> bool:
    return str((row.get('parameters', {}) or {}).get('robustness_profile', 'nominal')) == 'weak_defect'


def is_mixed(row: dict[str, Any]) -> bool:
    p = row.get('parameters', {}) or {}
    return bool(p.get('robustness_secondary_type')) or str(p.get('robustness_profile', '')) == 'mixed_defect'


def degradations(row: dict[str, Any]) -> set[str]:
    p = row.get('parameters', {}) or {}
    return {str(x) for x in (p.get('robustness_degradations', []) or [])}


def bbox_max_dim(row: dict[str, Any]) -> float:
    x1, y1, x2, y2 = [float(x) for x in row['bbox_xyxy']]
    return max(x2 - x1, y2 - y1)


def curriculum_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    repeat = int((cfg.get('hard_class_repeats', {}) or {}).get(str(row['defect_type']), 1))
    if is_weak(row):
        repeat = max(repeat, int(cfg.get('weak_repeat', 2)))
        keep = weak_keep(row)
        if keep is not None and keep <= float(cfg.get('very_weak_keep', 0.45)):
            repeat = max(repeat, int(cfg.get('very_weak_repeat', 3)))
    return max(1, repeat)


def normal_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    applied = {str(x) for x in (row.get('robustness_degradations', []) or [])}
    focus = {str(x) for x in (cfg.get('hard_negative_focus', []) or [])}
    return int(cfg.get('hard_negative_repeat', 2)) if len(applied & focus) >= 2 else 1


def finger_localization_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    fc = cfg.get('finger_localization_curriculum', {}) or {}
    if str(row['defect_type']) != str(fc.get('target_class', 'finger_failure')):
        return max(1, int(fc.get('other_class_repeat', 1)))
    repeat = max(1, int(fc.get('base_repeat', 4)))
    if is_weak(row):
        repeat = max(repeat, int(fc.get('weak_repeat', 6)))
    scale = robustness_scale(row)
    if scale is not None and scale < float(fc.get('small_scale_threshold', 0.8)):
        repeat = max(repeat, int(fc.get('small_scale_repeat', 6)))
    if bbox_max_dim(row) <= float(fc.get('small_bbox_max_dim_px', 48)):
        repeat = max(repeat, int(fc.get('small_bbox_repeat', 7)))
    hard = {str(x) for x in (fc.get('hard_degradations', []) or [])}
    if degradations(row) & hard:
        repeat += max(0, int(fc.get('hard_degradation_bonus', 2)))
    return max(1, repeat)


def snail_classification_repeat(row: dict[str, Any], cfg: dict[str, Any]) -> int:
    sc = cfg.get('snail_classification_curriculum', {}) or {}
    dtype = str(row['defect_type'])
    repeat = int((sc.get('class_repeats', {}) or {}).get(dtype, sc.get('other_class_repeat', 1)))
    if dtype == str(sc.get('target_class', 'snail_trail')):
        if is_weak(row):
            repeat = max(repeat, int(sc.get('weak_snail_repeat', repeat)))
        if is_mixed(row):
            repeat = max(repeat, int(sc.get('mixed_snail_repeat', repeat)))
    return max(1, repeat)


def prepare_dirs(root: Path) -> None:
    for phase in ('base', 'curriculum', 'finger_localization', 'snail_classification'):
        for split in ('train', 'val'):
            (root / phase / 'images' / split).mkdir(parents=True, exist_ok=True)
            (root / phase / 'labels' / split).mkdir(parents=True, exist_ok=True)
    (root / 'unseen' / 'images').mkdir(parents=True, exist_ok=True)
    (root / 'unseen' / 'labels').mkdir(parents=True, exist_ok=True)


def link_image(src: Path, dst: Path) -> None:
    """Create a zero-copy dataset entry. Prefer hardlinks; fall back to symlinks across filesystems."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
            dst.symlink_to(src.resolve())
        else:
            raise


def copy_defect(row: dict[str, Any], dst_root: Path, split: str, name: str, bbox: list[float]) -> tuple[str, str]:
    src = Path(row['image_path'])
    dst = dst_root / 'images' / split / name
    link_image(src, dst)
    label = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    label.write_text(yolo_line(str(row['defect_type']), bbox, int(row['width']), int(row['height'])), encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def copy_unseen_defect(row: dict[str, Any], out: Path, name: str, bbox: list[float]) -> tuple[str, str]:
    src = Path(row['image_path'])
    dst = out / 'unseen' / 'images' / name
    link_image(src, dst)
    label = out / 'unseen' / 'labels' / (Path(name).stem + '.txt')
    label.write_text(yolo_line(str(row['defect_type']), bbox, int(row['width']), int(row['height'])), encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def copy_normal(row: dict[str, Any], dst_root: Path, split: str, name: str) -> tuple[str, str]:
    src = Path(row['image_path'])
    dst = dst_root / 'images' / split / name
    link_image(src, dst)
    label = dst_root / 'labels' / split / (Path(name).stem + '.txt')
    label.write_text('', encoding='utf-8')
    return str(dst.resolve()), str(label.resolve())


def copy_unseen_normal(row: dict[str, Any], out: Path, name: str) -> tuple[str, str]:
    src = Path(row['image_path'])
    dst = out / 'unseen' / 'images' / name
    link_image(src, dst)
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
        'width': row.get('width'),
        'height': row.get('height'),
        'robustness_profile': p.get('robustness_profile', 'nominal') if bbox is not None else 'normal',
        'robustness_degradations': p.get('robustness_degradations', []) if bbox is not None else row.get('robustness_degradations', []) or [],
        'robustness_scale': p.get('robustness_scale') if bbox is not None else None,
        'secondary_type': p.get('robustness_secondary_type') if bbox is not None else None,
        'weak_keep': p.get('robustness_defect_keep') if bbox is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Export v1.2 group-aware base, curriculum, finger-localization, and snail-classification datasets.')
    ap.add_argument('run_dir')
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser()
    config_path = config_path if config_path.is_absolute() else (ROOT / config_path).resolve()
    cfg = load_config(config_path)
    out = Path(args.output).expanduser().resolve() if args.output else run / 'yolo_v12_dataset'
    if out.exists():
        shutil.rmtree(out)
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
        gid = defect_groups[str(i)]
        defect_by_split[split_map[gid]].append((row, gid))
    for i, row in enumerate(normals):
        gid = normal_groups[str(i)]
        normal_by_split[split_map[gid]].append((row, gid))

    rng = random.Random(int(cfg.get('seed', 42)))
    normal_train_pairs = list(normal_by_split['train'])
    rng.shuffle(normal_train_pairs)
    cap = int(cfg.get('max_normal_train_unique', 0) or 0)
    if cap > 0:
        normal_train_pairs = normal_train_pairs[:cap]

    phase1_min_weak_keep = float(cfg.get('phase1_min_weak_keep', 0.55))
    counts: dict[str, Counter[str]] = {p: Counter() for p in ('base', 'curriculum', 'finger_localization', 'snail_classification')}
    eval_meta: list[dict[str, Any]] = []
    finger_candidates: list[dict[str, Any]] = []
    snail_candidates: list[dict[str, Any]] = []

    # VAL is shared by every candidate branch; UNSEEN remains report-only.
    for split in ('val', 'unseen'):
        for i, (row, gid) in enumerate(defect_by_split[split]):
            dtype = str(row['defect_type'])
            bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
            name = f'defect_{split}_{i:05d}_{Path(row["image_path"]).name}'
            if split == 'val':
                base_path, _ = copy_defect(row, out / 'base', 'val', name, bbox)
                for phase in ('curriculum', 'finger_localization', 'snail_classification'):
                    copy_defect(row, out / phase, 'val', name, bbox)
                eval_meta.append(eval_row(row, base_path, split, bbox, gid))
            else:
                p, _ = copy_unseen_defect(row, out, name, bbox)
                eval_meta.append(eval_row(row, p, split, bbox, gid))
        for i, (row, gid) in enumerate(normal_by_split[split]):
            name = f'normal_{split}_{i:05d}_{Path(row["image_path"]).name}'
            if split == 'val':
                base_path, _ = copy_normal(row, out / 'base', 'val', name)
                for phase in ('curriculum', 'finger_localization', 'snail_classification'):
                    copy_normal(row, out / phase, 'val', name)
                eval_meta.append(eval_row(row, base_path, split, None, gid))
            else:
                p, _ = copy_unseen_normal(row, out, name)
                eval_meta.append(eval_row(row, p, split, None, gid))

    # Phase 1 base dataset.
    idx = 0
    for row, _gid in defect_by_split['train']:
        keep = weak_keep(row)
        if is_weak(row) and keep is not None and keep < phase1_min_weak_keep:
            continue
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        copy_defect(row, out / 'base', 'train', f'defect_train_{idx:05d}_{Path(row["image_path"]).name}', bbox)
        counts['base'][dtype] += 1
        idx += 1
    for i, (row, _gid) in enumerate(normal_train_pairs):
        copy_normal(row, out / 'base', 'train', f'normal_train_{i:05d}_{Path(row["image_path"]).name}')
        counts['base']['normal'] += 1

    # Phase 2 robust curriculum.
    idx = 0
    for row, _gid in defect_by_split['train']:
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        for rix in range(curriculum_repeat(row, cfg)):
            copy_defect(row, out / 'curriculum', 'train', f'defect_cur_{idx:05d}_r{rix}_{Path(row["image_path"]).name}', bbox)
            counts['curriculum'][dtype] += 1
            idx += 1
    idx = 0
    for row, _gid in normal_train_pairs:
        for rix in range(normal_repeat(row, cfg)):
            copy_normal(row, out / 'curriculum', 'train', f'normal_cur_{idx:05d}_r{rix}_{Path(row["image_path"]).name}')
            counts['curriculum']['normal'] += 1
            idx += 1

    # Branch A: finger localization. Keep all classes represented, but replay difficult finger samples aggressively.
    idx = 0
    for row, gid in defect_by_split['train']:
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        unique_path = unique_label = None
        for rix in range(finger_localization_repeat(row, cfg)):
            p, lab = copy_defect(row, out / 'finger_localization', 'train', f'defect_finger_{idx:05d}_r{rix}_{Path(row["image_path"]).name}', bbox)
            if rix == 0:
                unique_path, unique_label = p, lab
            counts['finger_localization'][dtype] += 1
            idx += 1
        if dtype == str((cfg.get('finger_localization_curriculum', {}) or {}).get('target_class', 'finger_failure')):
            finger_candidates.append({
                'image_path': unique_path,
                'label_path': unique_label,
                'defect_type': dtype,
                'bbox_xyxy': bbox,
                'width': row['width'],
                'height': row['height'],
                'source_group_id': gid,
                'weak_keep': weak_keep(row),
                'robustness_scale': robustness_scale(row),
                'robustness_degradations': sorted(degradations(row)),
            })

    finger_fraction = max(0.0, min(1.0, float((cfg.get('finger_localization_curriculum', {}) or {}).get('normal_fraction', 0.30))))
    finger_normals = list(normal_train_pairs)
    rng.shuffle(finger_normals)
    finger_normals = finger_normals[:int(round(len(finger_normals) * finger_fraction))]
    for i, (row, _gid) in enumerate(finger_normals):
        copy_normal(row, out / 'finger_localization', 'train', f'normal_finger_{i:05d}_{Path(row["image_path"]).name}')
        counts['finger_localization']['normal'] += 1

    # Branch B: snail classification. Replay snail positives and morphologically confusing line classes.
    idx = 0
    scfg = cfg.get('snail_classification_curriculum', {}) or {}
    confusion_classes = {str(x) for x in (scfg.get('confusion_classes', ['snail_trail', 'micro_crack', 'finger_failure']) or [])}
    for row, gid in defect_by_split['train']:
        dtype = str(row['defect_type'])
        bbox = add_context([float(x) for x in row['bbox_xyxy']], dtype, int(row['width']), int(row['height']), cfg)
        unique_path = unique_label = None
        for rix in range(snail_classification_repeat(row, cfg)):
            p, lab = copy_defect(row, out / 'snail_classification', 'train', f'defect_snail_{idx:05d}_r{rix}_{Path(row["image_path"]).name}', bbox)
            if rix == 0:
                unique_path, unique_label = p, lab
            counts['snail_classification'][dtype] += 1
            idx += 1
        if dtype in confusion_classes:
            snail_candidates.append({
                'image_path': unique_path,
                'label_path': unique_label,
                'defect_type': dtype,
                'bbox_xyxy': bbox,
                'width': row['width'],
                'height': row['height'],
                'source_group_id': gid,
                'weak_keep': weak_keep(row),
                'robustness_profile': (row.get('parameters', {}) or {}).get('robustness_profile', 'nominal'),
            })

    snail_fraction = max(0.0, min(1.0, float(scfg.get('normal_fraction', 0.25))))
    snail_normals = list(normal_train_pairs)
    rng.shuffle(snail_normals)
    snail_normals = snail_normals[:int(round(len(snail_normals) * snail_fraction))]
    for i, (row, _gid) in enumerate(snail_normals):
        copy_normal(row, out / 'snail_classification', 'train', f'normal_snail_{i:05d}_{Path(row["image_path"]).name}')
        counts['snail_classification']['normal'] += 1

    names = {i: n for i, n in enumerate(CLASSES)}
    for phase in ('base', 'curriculum', 'finger_localization', 'snail_classification'):
        data = {'path': str((out / phase).resolve()), 'train': 'images/train', 'val': 'images/val', 'names': names}
        (out / f'dataset_{phase}.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')

    write_jsonl(out / 'evaluation_metadata.jsonl', eval_meta)
    write_jsonl(out / 'finger_localization_candidates.jsonl', finger_candidates)
    write_jsonl(out / 'snail_classification_candidates.jsonl', snail_candidates)

    groups_by_split: dict[str, list[str]] = defaultdict(list)
    for gid, split in split_map.items():
        groups_by_split[split].append(gid)
    split_payload = {
        'seed': int(cfg.get('seed', 42)),
        'groups': {k: sorted(v) for k, v in groups_by_split.items()},
        'source_group_paths': group_paths,
        'group_count': len(split_map),
        'leakage_count': 0,
    }
    (out / 'source_group_split.json').write_text(json.dumps(split_payload, indent=2), encoding='utf-8')

    summary = {
        'accepted_defects': len(defects),
        'normal_total': len(normals),
        'source_group_count': len(split_map),
        'source_group_counts': {k: len(v) for k, v in groups_by_split.items()},
        'defect_unique_counts': {s: len(defect_by_split[s]) for s in ('train', 'val', 'unseen')},
        'normal_unique_counts': {s: (len(normal_train_pairs) if s == 'train' else len(normal_by_split[s])) for s in ('train', 'val', 'unseen')},
        'phase1_train_images': sum(counts['base'].values()),
        'phase2_train_images': sum(counts['curriculum'].values()),
        'phase3_finger_static_train_images': sum(counts['finger_localization'].values()),
        'phase3_snail_static_train_images': sum(counts['snail_classification'].values()),
        'base_train_counts': dict(sorted(counts['base'].items())),
        'curriculum_train_counts': dict(sorted(counts['curriculum'].items())),
        'finger_localization_train_counts': dict(sorted(counts['finger_localization'].items())),
        'snail_classification_train_counts': dict(sorted(counts['snail_classification'].items())),
        'finger_candidate_count': len(finger_candidates),
        'snail_candidate_count': len(snail_candidates),
        'phase1_min_weak_keep': phase1_min_weak_keep,
        'annotation_context_px': cfg.get('annotation_context_px', {}),
        'normal_representation': 'empty YOLO label/background',
        'classes': CLASSES,
    }
    (out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('base=' + str(out / 'dataset_base.yaml'))
    print('curriculum=' + str(out / 'dataset_curriculum.yaml'))
    print('finger_localization=' + str(out / 'dataset_finger_localization.yaml'))
    print('snail_classification=' + str(out / 'dataset_snail_classification.yaml'))
    print('group_split=' + str(out / 'source_group_split.json'))


if __name__ == '__main__':
    main()
