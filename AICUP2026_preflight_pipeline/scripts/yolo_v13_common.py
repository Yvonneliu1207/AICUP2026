from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CLASSES = [
    'broken_cell', 'dead_cell', 'delamination', 'discoloration', 'finger_failure',
    'hotspot', 'micro_crack', 'pid', 'snail_trail', 'solder_failure',
]
FINE_LINE_CLASSES = {'finger_failure', 'micro_crack', 'snail_trail'}
HARD_CLASSES = {'finger_failure', 'snail_trail', 'hotspot', 'micro_crack', 'broken_cell'}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f'Missing required file: {path}')
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + ('\n' if rows else ''), encoding='utf-8')


def file_content_group(path_value: str | Path) -> str:
    path = Path(path_value).expanduser().resolve()
    h = hashlib.sha1()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def assign_group_splits(groups: list[str], cfg: dict[str, Any], seed: int) -> dict[str, str]:
    """Assign complete clean-source groups to train/val/unseen without leakage."""
    unique = sorted(set(groups))
    if len(unique) < 3:
        raise ValueError('v1.3 group-aware split requires at least 3 distinct clean-source groups.')
    ranked = sorted(unique, key=lambda g: hashlib.sha1(f'{seed}:{g}'.encode()).hexdigest())
    n = len(ranked)
    train_f = float(cfg.get('train_fraction', 0.67))
    val_f = float(cfg.get('val_fraction', 0.17))
    min_eval = max(1, int(cfg.get('min_groups_per_eval_split', 1)))
    n_val = max(min_eval, int(round(n * val_f)))
    n_unseen = max(min_eval, n - int(round(n * train_f)) - n_val)
    if n_val + n_unseen >= n:
        n_val = min_eval
        n_unseen = min_eval
    n_train = n - n_val - n_unseen
    if n_train < 1:
        raise ValueError(f'Invalid group split for {n} groups: train={n_train}, val={n_val}, unseen={n_unseen}')
    train_groups = set(ranked[:n_train])
    val_groups = set(ranked[n_train:n_train + n_val])
    unseen_groups = set(ranked[n_train + n_val:])
    return {
        **{g: 'train' for g in train_groups},
        **{g: 'val' for g in val_groups},
        **{g: 'unseen' for g in unseen_groups},
    }


def clip_bbox(bbox: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(x) for x in bbox]
    x1 = max(0.0, min(float(width - 1), x1)); y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(x1 + 1.0, min(float(width), x2)); y2 = max(y1 + 1.0, min(float(height), y2))
    return [x1, y1, x2, y2]


def add_context(bbox: list[float], defect_type: str, width: int, height: int, cfg: dict[str, Any]) -> list[float]:
    pad = (cfg.get('annotation_context_px', {}) or {}).get(defect_type, [0, 0])
    if isinstance(pad, (int, float)):
        px = py = float(pad)
    else:
        px = float(pad[0]) if len(pad) >= 1 else 0.0
        py = float(pad[1]) if len(pad) >= 2 else px
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return clip_bbox([x1-px, y1-py, x2+px, y2+py], width, height)


def yolo_line(defect_type: str, bbox: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = bbox
    cid = CLASSES.index(defect_type)
    xc = ((x1+x2)/2.0)/width; yc = ((y1+y2)/2.0)/height
    bw = (x2-x1)/width; bh = (y2-y1)/height
    return f'{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n'


def iou(a: list[float], b: list[float]) -> float:
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0.0,x2-x1)*max(0.0,y2-y1)
    aa=max(0.0,a[2]-a[0])*max(0.0,a[3]-a[1]); bb=max(0.0,b[2]-b[0])*max(0.0,b[3]-b[1])
    union=aa+bb-inter
    return inter/union if union > 0 else 0.0


def load_champion_contract(run: Path, default_imgsz: int = 768) -> dict[str, Any]:
    """Return v1.3 champion detector + resolution + optional learned context expert contract."""
    report = run / 'yolo_v13_model_selection.json'
    if report.exists():
        payload = json.loads(report.read_text(encoding='utf-8'))
        champ = payload.get('champion', {}) or {}
        return {
            'weights': str(champ.get('champion_weights') or (run / 'yolo_v13_runs' / 'champion' / 'weights' / 'best.pt')),
            'imgsz': int(champ.get('imgsz', default_imgsz)),
            'use_context_expert': bool(champ.get('use_context_expert', False)),
            'context_expert_model': champ.get('context_expert_model'),
            'context_gate': champ.get('context_gate') or {},
            'candidate': champ.get('candidate', 'unknown'),
        }
    return {
        'weights': str(run / 'yolo_v13_runs' / 'champion' / 'weights' / 'best.pt'),
        'imgsz': int(default_imgsz),
        'use_context_expert': False,
        'context_expert_model': None,
        'context_gate': {},
        'candidate': 'unknown',
    }
