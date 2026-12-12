#!/usr/bin/env python3
"""
IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1.py
==========================================

Purpose
-------
Build a leakage-aware, canonical IR panel dataset for the next hotspot-ranking stage.
This stage DOES NOT train a hotspot classifier and DOES NOT create a public submission.

Core representation
-------------------
1) Reuse class-independent panel geometry (preferred: existing v5/v6 artifacts).
2) Perspective-rectify every panel to a common canonical frame.
3) Build each scene reference from ALL detector panels in that scene.
4) Compute pixel-wise scene median + robust MAD.
5) Compute per-panel residual z-map and within-scene pixel percentile map.
6) Extract label-free thermal / morphology features.
7) Audit Train-vs-Test domain separability on the matched representation.
8) If Train labels are available, audit how much hotspot signal survives without fitting
   a hotspot model (univariate AUC + within-scene pairwise AUC only).

Important safety properties
---------------------------
* Fail-closed: no silent fallback to anomaly-GT crop geometry.
* Uses the same rectification / normalization code for Train and Test.
* Scene references are built before restricting to labelled Train rows.
* No Public leaderboard feedback is used.
* No submission JSON is written.

Expected source-table schema (aliases are accepted)
---------------------------------------------------
Required geometry fields:
  image_path or image/image_key
  points_json or points/polygon (4-point polygon)
Optional:
  id / pred_index / panel_id
  scene_id  (otherwise image stem is used)
  y / target / is_hotspot / label  (Train only)

Known default Test source:
  experiments/ir_train_test_domain_shift_attribution_v6/TEST_TRANSFER_SCORES.csv

Train geometry is auto-discovered under:
  experiments/ir_class_independent_panel_geometry_audit_v5*
  experiments/ir_train_test_domain_shift_attribution_v6*
If labels are not in the geometry table, the script attempts an ID-based join to known OOF
prediction tables. If this cannot be done safely, the run aborts with diagnostics.

Output
------
  TRAIN_PANEL_INDEX.csv
  TEST_PANEL_INDEX.csv
  CANONICAL_RESIDUAL_FEATURES.csv
  DOMAIN_AUC_AUDIT.csv
  TRAIN_SIGNAL_AUDIT.csv              (when Train labels are available)
  SCENE_SUMMARY.csv
  DATASET_MANIFEST.json
  READOUT.json
  shards/train/<scene>.npz            (optional; default on)
  shards/test/<scene>.npz             (optional; default on)

Each scene shard contains:
  panel_id, raw_u8, residual_z_f16, percentile_u8

This file intentionally avoids any dependency on project-private source modules.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    from scipy.stats import rankdata
except Exception:
    rankdata = None

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except Exception:
        StratifiedGroupKFold = None
    from sklearn.model_selection import GroupKFold
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "scikit-learn is required for the domain diagnostic probe. "
        f"Import failed: {type(e).__name__}: {e}"
    )

VERSION = "1.0.2"

IMAGE_ALIASES = ["image_path", "image", "image_key", "path", "gt_image_key", "file", "filename"]
POINTS_ALIASES = ["points_json", "pred_points_json", "points", "polygon", "pred_points", "pred_polygon", "owner_points", "panel_points"]
ID_ALIASES = ["id", "panel_id", "instance_id", "pred_index", "pred_idx", "owner_det_index", "object_index"]
SCENE_ALIASES = ["scene_id", "scene", "image_id", "image_name", "scene_name"]
LABEL_ALIASES = ["y", "target", "is_hotspot", "hotspot", "label", "gt_label", "class"]

KNOWN_TRAIN_LABEL_TABLES = [
    "experiments/sub20_ir_oof_stacker/oof_training_predictions.csv",
    "experiments/ir_tta_ensemble_v016/OOF_TTA_PREDICTIONS.csv",
    "experiments/ir_boundary_embed_v017/OOF_BOUNDARY_PREDICTIONS.csv",
]

KNOWN_TEST_TABLES = [
    "experiments/ir_train_test_domain_shift_attribution_v6/TEST_TRANSFER_SCORES.csv",
    "experiments/ir_domain_invariant_representation_search_v6_1/TEST_DOMAIN_INVARIANT_SCORES.csv",
    "experiments/ir_domain_invariant_model_selection_v6_2/TEST_SPLIT_CONSENSUS_SCORES.csv",
]


# -------------------------------------------------------------------------------------------------
# Generic helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def first_existing_col(cols: Iterable[str], aliases: Sequence[str]) -> Optional[str]:
    cset = {str(c) for c in cols}
    lower = {str(c).lower(): str(c) for c in cols}
    for a in aliases:
        if a in cset:
            return a
        if a.lower() in lower:
            return lower[a.lower()]
    return None


def safe_stem(x: Any) -> str:
    s = str(x)
    return Path(s).stem


def natural_id_key(x: Any) -> Tuple[Any, ...]:
    s = str(x)
    parts = re.split(r"(\d+)", s)
    return tuple(int(p) if p.isdigit() else p for p in parts)


def parse_label(v: Any) -> Optional[int]:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.integer, int, bool)):
        return int(v != 0)
    if isinstance(v, (np.floating, float)):
        return int(float(v) >= 0.5)
    s = str(v).strip().lower()
    if not s:
        return None
    if s in {"1", "true", "yes", "hotspot", "hot", "defect", "anomaly", "positive"}:
        return 1
    if s in {"0", "false", "no", "normal", "solar_panel", "panel", "negative"}:
        return 0
    try:
        return int(float(s) >= 0.5)
    except Exception:
        return None


def parse_points(v: Any) -> np.ndarray:
    if isinstance(v, str):
        s = v.strip()
        if not s:
            raise ValueError("empty points string")
        try:
            v = json.loads(s)
        except Exception:
            # tolerate Python-ish list serialization
            import ast
            v = ast.literal_eval(s)
    a = np.asarray(v, dtype=np.float32)
    if a.ndim == 1 and a.size == 8:
        a = a.reshape(4, 2)
    if a.ndim == 2 and a.shape == (4, 2):
        pass
    elif a.ndim == 2 and a.shape[1] == 2 and len(a) > 4:
        # General polygon -> minimum-area rectangle. This remains label-independent geometry.
        rect = cv2.minAreaRect(a.astype(np.float32))
        a = cv2.boxPoints(rect).astype(np.float32)
    else:
        raise ValueError(f"unsupported polygon shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("non-finite polygon")
    return a.astype(np.float32)


def order_quad_image_axes(pts: np.ndarray) -> np.ndarray:
    """Return four points ordered TL,TR,BR,BL, then rotate 90 deg if panel is vertically long.

    This preserves a deterministic image-coordinate orientation while mapping the panel's long axis to X.
    It avoids per-instance PCA sign flips that could destroy scene-wise pixel correspondence.
    """
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()  # y-x
    tl = p[np.argmin(s)]
    br = p[np.argmax(s)]
    tr = p[np.argmin(d)]
    bl = p[np.argmax(d)]
    q = np.stack([tl, tr, br, bl], axis=0)

    w = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    h = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    if h > w:
        # Rotate canonical frame 90 deg CCW: TL,BL,BR,TR
        q = np.stack([tl, bl, br, tr], axis=0)
    return q.astype(np.float32)


def contract_quad(quad: np.ndarray, border_frac: float) -> np.ndarray:
    if border_frac <= 0:
        return quad.astype(np.float32)
    if border_frac >= 0.45:
        raise ValueError("border_frac must be < 0.45")
    c = quad.mean(axis=0, keepdims=True)
    scale = 1.0 - 2.0 * border_frac
    return (c + (quad - c) * scale).astype(np.float32)


def rectify_gray(img: np.ndarray, points: np.ndarray, out_w: int, out_h: int, border_frac: float) -> np.ndarray:
    src = contract_quad(order_quad_image_axes(points), border_frac)
    dst = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    patch = cv2.warpPerspective(
        img,
        H,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return patch.astype(np.uint8)


def resolve_image_path(raw: Any, roots: Sequence[Path]) -> Optional[Path]:
    s = str(raw)
    p = Path(s)
    if p.is_file():
        return p.resolve()
    # common project-relative path
    for root in roots:
        if not root:
            continue
        cand = root / s
        if cand.is_file():
            return cand.resolve()
        cand2 = root / p.name
        if cand2.is_file():
            return cand2.resolve()
    return None


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            for k in ["rows", "predictions", "instances", "data"]:
                if isinstance(obj.get(k), list):
                    return pd.DataFrame(obj[k])
        raise ValueError("JSON is not a recognized row table")
    raise ValueError(f"unsupported table format: {path}")


def inspect_header(path: Path) -> List[str]:
    try:
        if path.suffix.lower() == ".csv":
            return list(pd.read_csv(path, nrows=2).columns)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        return list(json.loads(line).keys())
        if path.suffix.lower() == ".json":
            df = read_table(path)
            return list(df.columns)
    except Exception:
        return []
    return []


def geometry_schema_score(cols: Sequence[str], train: bool) -> int:
    image = first_existing_col(cols, IMAGE_ALIASES)
    points = first_existing_col(cols, POINTS_ALIASES)
    sid = first_existing_col(cols, ID_ALIASES)
    scene = first_existing_col(cols, SCENE_ALIASES)
    lab = first_existing_col(cols, LABEL_ALIASES)
    score = 0
    score += 12 if image else 0
    score += 15 if points else 0
    score += 4 if sid else 0
    score += 8 if scene else 0
    score += 5 if lab else 0
    if train and lab:
        score += 8
    # A scene id can safely resolve the source image when the image root is known.
    if not image and scene:
        score += 5
    return score


def candidate_geometry_tables(project: Path, train: bool) -> List[Tuple[int, Path, List[str]]]:
    bases: List[Path] = []
    if train:
        bases.extend(sorted((project / "experiments").glob("ir_class_independent_panel_geometry_audit_v5*")))
        bases.extend(sorted((project / "experiments").glob("ir_train_test_domain_shift_attribution_v6*")))
    else:
        for rel in KNOWN_TEST_TABLES:
            p = project / rel
            if p.exists():
                cols = inspect_header(p)
                bases.append(p)
        bases.extend(sorted((project / "experiments").glob("ir_train_test_domain_shift_attribution_v6*")))

    files: List[Path] = []
    for b in bases:
        if b.is_file():
            files.append(b)
        elif b.is_dir():
            for ext in ("*.csv", "*.jsonl", "*.ndjson", "*.json"):
                files.extend(b.rglob(ext))
    out = []
    seen = set()
    for p in files:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        cols = inspect_header(p)
        score = geometry_schema_score(cols, train)
        if score > 0:
            # filename hints
            name = p.name.lower()
            if train and "train" in name:
                score += 5
            if not train and "test" in name:
                score += 5
            if "score" in name and not train:
                score += 2
            # Never let an explicitly Test-named artifact win Train auto-discovery.
            if train and (name.startswith("test") or "test_" in name or "_test" in name):
                score -= 80
            # Canonical v5 Train detector-to-GT transfer table: class-independent geometry + embedded y.
            if train and name == "gt_to_pred_matches.csv":
                score += 60
            # Canonical v6 Test detector universe used by the previous domain audit.
            if (not train) and name == "test_transfer_scores.csv":
                score += 30
            if "feature" in name and first_existing_col(cols, POINTS_ALIASES) is None:
                score -= 8
            out.append((score, p, cols))
    out.sort(key=lambda x: (-x[0], str(x[1])))
    return out


def choose_geometry_table(project: Path, explicit: Optional[Path], train: bool) -> Tuple[Path, List[Tuple[int, Path, List[str]]]]:
    if explicit:
        if not explicit.exists():
            raise FileNotFoundError(explicit)
        return explicit.resolve(), []
    cands = candidate_geometry_tables(project, train)
    required = []
    for score, p, cols in cands:
        has_points = first_existing_col(cols, POINTS_ALIASES) is not None
        has_locator = (first_existing_col(cols, IMAGE_ALIASES) is not None or
                       first_existing_col(cols, SCENE_ALIASES) is not None)
        if has_points and has_locator:
            required.append((score, p, cols))
    if not required:
        kind = "TRAIN" if train else "TEST"
        print(f"\n{kind} GEOMETRY AUTO-DISCOVERY CANDIDATES:", file=sys.stderr)
        for score, p, cols in cands[:30]:
            print(f"  score={score:3d} {p}\n    cols={cols}", file=sys.stderr)
        raise FileNotFoundError(
            f"could not auto-discover a safe {kind.lower()} geometry table with image + polygon columns; "
            f"pass --{'train' if train else 'test'}-index explicitly"
        )
    return required[0][1].resolve(), cands


def normalize_geometry_table(
    df: pd.DataFrame,
    split: str,
    roots: Sequence[Path],
    label_source: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    image_col = first_existing_col(df.columns, IMAGE_ALIASES)
    points_col = first_existing_col(df.columns, POINTS_ALIASES)
    id_col = first_existing_col(df.columns, ID_ALIASES)
    scene_col = first_existing_col(df.columns, SCENE_ALIASES)
    label_col = first_existing_col(df.columns, LABEL_ALIASES)
    if not points_col or (not image_col and not scene_col):
        raise ValueError(
            f"{split}: need polygon plus either image path or scene_id; columns={list(df.columns)}"
        )

    def resolve_from_scene(scene_value: Any) -> Optional[Path]:
        if scene_value is None or pd.isna(scene_value):
            return None
        stem = Path(str(scene_value)).stem
        for token in (str(scene_value), stem, stem + ".jpg", stem + ".jpeg", stem + ".png"):
            p = resolve_image_path(token, roots)
            if p is not None:
                return p
        return None

    out_rows = []
    bad_points = 0
    missing_img = 0
    for i, r in df.iterrows():
        try:
            pts = parse_points(r[points_col])
        except Exception:
            bad_points += 1
            continue
        scene_raw = r[scene_col] if scene_col and pd.notna(r[scene_col]) else None
        if image_col:
            imgp = resolve_image_path(r[image_col], roots)
        else:
            imgp = resolve_from_scene(scene_raw)
        if imgp is None:
            missing_img += 1
            continue
        panel_id = r[id_col] if id_col else i
        scene_id = str(scene_raw) if scene_raw is not None else imgp.stem
        y = parse_label(r[label_col]) if label_col else None
        out_rows.append({
            "panel_id": str(panel_id),
            "scene_id": scene_id,
            "image_path": str(imgp),
            "points_json": json.dumps(pts.tolist(), separators=(",", ":")),
            "y": np.nan if y is None else int(y),
            "source_row": int(i),
        })
    out = pd.DataFrame(out_rows)
    if out.empty:
        meta = {
            "rows_input": int(len(df)), "rows_normalized": 0,
            "bad_points": int(bad_points), "missing_images": int(missing_img),
            "image_col": image_col, "points_col": points_col, "id_col": id_col,
            "scene_col": scene_col, "label_col": label_col, "label_join": {"used": False},
        }
        return out, meta

    raw_id_duplicated = bool(out["panel_id"].duplicated().any())
    join_info: Dict[str, Any] = {"used": False}
    if split == "train" and out["y"].isna().any() and label_source is not None:
        lid = first_existing_col(label_source.columns, ID_ALIASES)
        ly = first_existing_col(label_source.columns, LABEL_ALIASES)
        lscene = first_existing_col(label_source.columns, SCENE_ALIASES)
        if lid and ly:
            before = int(out["y"].notna().sum())
            if raw_id_duplicated:
                # Joining a scene-local detector index to a global OOF id is unsafe.  Require scene+id.
                if not lscene:
                    raise RuntimeError(
                        f"{split}: geometry panel id '{id_col}' is duplicated across scenes and label table "
                        f"has no scene column; refusing unsafe ID-only label join"
                    )
                lm: Dict[Tuple[str, str], int] = {}
                conflicts = 0
                for _, rr in label_source[[lscene, lid, ly]].iterrows():
                    yy = parse_label(rr[ly])
                    if yy is None:
                        continue
                    k = (str(rr[lscene]), str(rr[lid]))
                    if k in lm and lm[k] != yy:
                        conflicts += 1
                    lm[k] = yy
                fill = pd.Series(
                    [lm.get((str(sc), str(pid)), np.nan) for sc, pid in zip(out["scene_id"], out["panel_id"])],
                    index=out.index,
                )
                miss = out["y"].isna()
                out.loc[miss, "y"] = fill.loc[miss].to_numpy()
                join_info = {
                    "used": True, "mode": "scene+id", "scene_col": lscene, "id_col": lid,
                    "label_col": ly, "label_map_rows": len(lm),
                    "conflicting_duplicate_ids": conflicts, "labels_before": before,
                    "labels_after": int(out["y"].notna().sum()),
                }
            else:
                lm: Dict[str, int] = {}
                conflicts = 0
                for _, rr in label_source[[lid, ly]].iterrows():
                    yy = parse_label(rr[ly])
                    if yy is None:
                        continue
                    k = str(rr[lid])
                    if k in lm and lm[k] != yy:
                        conflicts += 1
                    lm[k] = yy
                fill = out["panel_id"].map(lm)
                miss = out["y"].isna()
                out.loc[miss, "y"] = fill.loc[miss].to_numpy()
                join_info = {
                    "used": True, "mode": "id", "id_col": lid, "label_col": ly,
                    "label_map_rows": len(lm), "conflicting_duplicate_ids": conflicts,
                    "labels_before": before, "labels_after": int(out["y"].notna().sum()),
                }

    # Detector prediction indices are commonly scene-local.  Promote duplicates to a stable composite id.
    composite_ids = False
    if out["panel_id"].duplicated().any():
        out["panel_id"] = out["scene_id"].astype(str) + ":" + out["panel_id"].astype(str)
        composite_ids = True
        if out["panel_id"].duplicated().any():
            out["panel_id"] = out["panel_id"].astype(str) + ":row" + out["source_row"].astype(str)

    meta = {
        "rows_input": int(len(df)),
        "rows_normalized": int(len(out)),
        "bad_points": int(bad_points),
        "missing_images": int(missing_img),
        "image_col": image_col,
        "image_resolved_from_scene": bool(image_col is None),
        "points_col": points_col,
        "id_col": id_col,
        "scene_col": scene_col,
        "label_col": label_col,
        "raw_id_duplicated": raw_id_duplicated,
        "composite_panel_ids": composite_ids,
        "label_join": join_info,
    }
    return out, meta

def auto_label_source(project: Path) -> Tuple[Optional[Path], Optional[pd.DataFrame]]:
    for rel in KNOWN_TRAIN_LABEL_TABLES:
        p = project / rel
        if not p.exists():
            continue
        try:
            df = read_table(p)
            if first_existing_col(df.columns, ID_ALIASES) and first_existing_col(df.columns, LABEL_ALIASES):
                return p, df
        except Exception:
            pass
    return None, None


# -------------------------------------------------------------------------------------------------
# Canonical scene representation

@dataclass
class SceneOutput:
    feature_rows: List[Dict[str, Any]]
    index_rows: List[Dict[str, Any]]
    scene_row: Dict[str, Any]


def percentile_maps(stack: np.ndarray) -> np.ndarray:
    """Within-scene empirical percentile per pixel, returned in [0,1]."""
    n = stack.shape[0]
    if n <= 1:
        return np.full_like(stack, 0.5, dtype=np.float32)
    if rankdata is not None:
        r = rankdata(stack, method="average", axis=0).astype(np.float32)
        return (r - 1.0) / float(n - 1)
    # deterministic ordinal fallback; only used if scipy is unavailable
    order = np.argsort(stack, axis=0, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    base = np.arange(n, dtype=np.float32).reshape(n, 1, 1)
    np.put_along_axis(ranks, order, np.broadcast_to(base, order.shape), axis=0)
    return ranks / float(n - 1)


def q(a: np.ndarray, p: float) -> float:
    return float(np.quantile(a, p))


def morphology_features(z: np.ndarray, thr: float = 2.5) -> Dict[str, float]:
    m = (z > thr).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.asarray([], dtype=np.int32)
    h, w = z.shape
    total = float(h * w)
    if len(areas) == 0:
        return {
            "blob_count_z25": 0.0,
            "largest_blob_frac_z25": 0.0,
            "second_blob_frac_z25": 0.0,
            "largest_blob_elong_z25": 1.0,
            "largest_blob_border_z25": 0.0,
        }
    order = np.argsort(-areas)
    b = int(order[0] + 1)
    area1 = float(areas[order[0]])
    area2 = float(areas[order[1]]) if len(order) > 1 else 0.0
    x, y, bw, bh, _ = stats[b]
    touches = float(x <= 0 or y <= 0 or x + bw >= w or y + bh >= h)
    mask = (lab == b).astype(np.uint8)
    mo = cv2.moments(mask, binaryImage=True)
    elong = 1.0
    if mo["m00"] > 1:
        cov = np.array([[mo["mu20"], mo["mu11"]], [mo["mu11"], mo["mu02"]]], dtype=float) / mo["m00"]
        ev = np.sort(np.linalg.eigvalsh(cov))
        elong = float(np.sqrt(max(ev[1], 1e-8) / max(ev[0], 1e-8)))
    return {
        "blob_count_z25": float(len(areas)),
        "largest_blob_frac_z25": area1 / total,
        "second_blob_frac_z25": area2 / total,
        "largest_blob_elong_z25": elong,
        "largest_blob_border_z25": touches,
    }


def extract_features(raw: np.ndarray, z: np.ndarray, pct: np.ndarray) -> Dict[str, float]:
    rf = raw.astype(np.float32)
    zf = z.astype(np.float32)
    pf = pct.astype(np.float32)
    h, w = z.shape
    y0, y1 = int(round(0.20 * h)), int(round(0.80 * h))
    x0, x1 = int(round(0.20 * w)), int(round(0.80 * w))
    center = zf[y0:y1, x0:x1]
    ring_mask = np.ones((h, w), dtype=bool)
    ring_mask[y0:y1, x0:x1] = False
    ring = zf[ring_mask]
    gy, gx = np.gradient(zf)
    grad = np.hypot(gx, gy)

    feat = {
        "raw_mean": float(rf.mean()),
        "raw_std": float(rf.std()),
        "raw_q10": q(rf, 0.10),
        "raw_q50": q(rf, 0.50),
        "raw_q90": q(rf, 0.90),
        "raw_q99": q(rf, 0.99),
        "z_mean": float(zf.mean()),
        "z_std": float(zf.std()),
        "z_q90": q(zf, 0.90),
        "z_q95": q(zf, 0.95),
        "z_q99": q(zf, 0.99),
        "z_max": float(zf.max()),
        "z_min": float(zf.min()),
        "z_pos_frac_1": float(np.mean(zf > 1.0)),
        "z_pos_frac_2": float(np.mean(zf > 2.0)),
        "z_pos_frac_3": float(np.mean(zf > 3.0)),
        "z_pos_energy": float(np.maximum(zf, 0).mean()),
        "z_neg_energy": float(np.maximum(-zf, 0).mean()),
        "z_center_mean": float(center.mean()) if center.size else float(zf.mean()),
        "z_ring_mean": float(ring.mean()) if ring.size else float(zf.mean()),
        "z_center_ring_delta": float(center.mean() - ring.mean()) if center.size and ring.size else 0.0,
        "grad_mean": float(grad.mean()),
        "grad_q95": q(grad, 0.95),
        "pct_mean": float(pf.mean()),
        "pct_q90": q(pf, 0.90),
        "pct_q95": q(pf, 0.95),
        "pct_q99": q(pf, 0.99),
        "pct_hi_frac_90": float(np.mean(pf >= 0.90)),
        "pct_hi_frac_95": float(np.mean(pf >= 0.95)),
    }
    feat.update(morphology_features(zf, 2.5))
    return feat


def process_scene(
    split: str,
    scene_id: str,
    sdf: pd.DataFrame,
    out_dir: Path,
    out_w: int,
    out_h: int,
    border_frac: float,
    mad_floor: float,
    z_clip: float,
    save_maps: bool,
) -> SceneOutput:
    images: Dict[str, np.ndarray] = {}
    patches: List[np.ndarray] = []
    kept_rows: List[pd.Series] = []
    failures: List[str] = []

    # deterministic panel order
    sdf = sdf.copy()
    sdf["_sort"] = sdf["panel_id"].map(natural_id_key)
    sdf = sdf.sort_values("_sort", kind="stable")

    for _, r in sdf.iterrows():
        ip = str(r["image_path"])
        if ip not in images:
            im = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
            if im is None:
                failures.append(f"read:{ip}")
                continue
            images[ip] = im
        try:
            pts = parse_points(r["points_json"])
            patch = rectify_gray(images[ip], pts, out_w, out_h, border_frac)
        except Exception as e:
            failures.append(f"rectify:{r['panel_id']}:{type(e).__name__}")
            continue
        patches.append(patch)
        kept_rows.append(r)

    if not patches:
        raise RuntimeError(f"scene {scene_id}: zero valid patches")

    stack_u8 = np.stack(patches, axis=0).astype(np.uint8)
    stack = stack_u8.astype(np.float32)
    med = np.median(stack, axis=0)
    mad = np.median(np.abs(stack - med[None, ...]), axis=0)
    scale = np.maximum(1.4826 * mad, float(mad_floor))
    z = (stack - med[None, ...]) / scale[None, ...]
    z = np.clip(z, -float(z_clip), float(z_clip)).astype(np.float32)
    pct = percentile_maps(stack)

    shard_rel = ""
    if save_maps:
        shard = out_dir / "shards" / split / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(scene_id))}.npz"
        shard.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            shard,
            panel_id=np.asarray([str(r["panel_id"]) for r in kept_rows]),
            raw_u8=stack_u8,
            residual_z_f16=z.astype(np.float16),
            percentile_u8=np.rint(np.clip(pct, 0, 1) * 255.0).astype(np.uint8),
            scene_median_f16=med.astype(np.float16),
            scene_mad_f16=mad.astype(np.float16),
        )
        shard_rel = str(shard.relative_to(out_dir))

    feature_rows: List[Dict[str, Any]] = []
    index_rows: List[Dict[str, Any]] = []
    for j, (r, raw, zz, pp) in enumerate(zip(kept_rows, stack_u8, z, pct)):
        feat = extract_features(raw, zz, pp)
        row = {
            "split": split,
            "domain": 0 if split == "train" else 1,
            "panel_id": str(r["panel_id"]),
            "scene_id": str(scene_id),
            "image_path": str(r["image_path"]),
            "points_json": str(r["points_json"]),
            "y": r.get("y", np.nan),
            "scene_n_panels": int(len(stack_u8)),
            **feat,
        }
        feature_rows.append(row)
        index_rows.append({
            "split": split,
            "panel_id": str(r["panel_id"]),
            "scene_id": str(scene_id),
            "image_path": str(r["image_path"]),
            "points_json": str(r["points_json"]),
            "y": r.get("y", np.nan),
            "shard": shard_rel,
            "shard_row": int(j),
        })

    scene_row = {
        "split": split,
        "scene_id": str(scene_id),
        "n_input": int(len(sdf)),
        "n_valid": int(len(stack_u8)),
        "n_fail": int(len(failures)),
        "fail_examples": " | ".join(failures[:5]),
        "scene_raw_median": float(np.median(stack)),
        "scene_raw_std": float(np.std(stack)),
        "scene_pixel_mad_median": float(np.median(mad)),
        "scene_pixel_mad_q90": float(np.quantile(mad, 0.90)),
    }
    return SceneOutput(feature_rows, index_rows, scene_row)


# -------------------------------------------------------------------------------------------------
# Audits

def numeric_feature_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    raw = [c for c in df.columns if c.startswith("raw_")]
    resid = [c for c in df.columns if c.startswith("z_") or c.startswith("grad_") or c.startswith("blob_") or c.startswith("largest_") or c.startswith("second_")]
    pct = [c for c in df.columns if c.startswith("pct_")]
    return {
        "raw_canonical": raw,
        "scene_residual": resid,
        "scene_percentile": pct,
        "residual_plus_percentile": resid + pct,
    }


def domain_probe(df: pd.DataFrame, seed: int, n_splits: int) -> pd.DataFrame:
    groups = df["scene_id"].astype(str) + "|" + df["split"].astype(str)
    y = df["domain"].astype(int).to_numpy()
    feature_groups = numeric_feature_columns(df)
    rows = []

    for name, cols in feature_groups.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        X = df[cols].replace([np.inf, -np.inf], np.nan).copy()
        X = X.fillna(X.median(numeric_only=True)).to_numpy(np.float32)
        oof = np.full(len(df), np.nan, dtype=np.float64)

        if StratifiedGroupKFold is not None:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = splitter.split(X, y, groups)
        else:
            # GroupKFold is not stratified; verify both classes per fold below.
            splitter = GroupKFold(n_splits=n_splits)
            splits = splitter.split(X, y, groups)

        fold_aucs = []
        valid_folds = 0
        for fold, (tr, va) in enumerate(splits):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            clf = RandomForestClassifier(
                n_estimators=250,
                max_depth=7,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed + fold,
            )
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[va])[:, 1]
            oof[va] = p
            auc = float(roc_auc_score(y[va], p))
            fold_aucs.append(auc)
            valid_folds += 1
        m = np.isfinite(oof)
        pooled = float(roc_auc_score(y[m], oof[m])) if m.any() and len(np.unique(y[m])) == 2 else float("nan")
        rows.append({
            "representation": name,
            "n_features": len(cols),
            "n_rows": int(len(df)),
            "n_train_domain": int(np.sum(y == 0)),
            "n_test_domain": int(np.sum(y == 1)),
            "valid_folds": int(valid_folds),
            "oof_domain_auc": pooled,
            "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
            "fold_auc_std": float(np.std(fold_aucs)) if fold_aucs else np.nan,
            "features": ",".join(cols),
        })
    return pd.DataFrame(rows)


def within_scene_pairwise_auc(values: np.ndarray, labels: np.ndarray, scenes: np.ndarray) -> float:
    wins = 0.0
    total = 0.0
    by = defaultdict(list)
    for i, s in enumerate(scenes):
        by[str(s)].append(i)
    for idx in by.values():
        ii = np.asarray(idx, dtype=int)
        pos = ii[labels[ii] == 1]
        neg = ii[labels[ii] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        vp = values[pos][:, None]
        vn = values[neg][None, :]
        wins += float(np.sum(vp > vn)) + 0.5 * float(np.sum(vp == vn))
        total += float(vp.size * vn.size)
    return wins / total if total > 0 else float("nan")


def train_signal_audit(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["split"] == "train"].copy()
    d = d[np.isfinite(pd.to_numeric(d["y"], errors="coerce"))].copy()
    if d.empty or d["y"].nunique() < 2:
        return pd.DataFrame()
    y = d["y"].astype(int).to_numpy()
    scenes = d["scene_id"].astype(str).to_numpy()
    cols = []
    for group in numeric_feature_columns(d).values():
        cols.extend(group)
    cols = sorted(set(c for c in cols if c in d.columns))
    rows = []
    for c in cols:
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)
        m = np.isfinite(v)
        if np.sum(m) < 20 or len(np.unique(y[m])) < 2:
            continue
        auc = float(roc_auc_score(y[m], v[m]))
        auc_dir = max(auc, 1.0 - auc)
        pair = within_scene_pairwise_auc(v[m], y[m], scenes[m])
        pair_dir = max(pair, 1.0 - pair) if np.isfinite(pair) else np.nan
        rows.append({
            "feature": c,
            "auc": auc,
            "auc_direction_free": auc_dir,
            "within_scene_pairwise_auc": pair,
            "within_scene_pairwise_direction_free": pair_dir,
            "n": int(np.sum(m)),
            "positives": int(np.sum(y[m] == 1)),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["within_scene_pairwise_direction_free", "auc_direction_free"], ascending=False)
    return out


# -------------------------------------------------------------------------------------------------
# Main

def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--project", type=Path, default=Path("/home/user/work/aicup_solar_defect"))
    ap.add_argument("--train-index", type=Path, default=None)
    ap.add_argument("--test-index", type=Path, default=None)
    ap.add_argument("--train-labels", type=Path, default=None)
    ap.add_argument("--train-image-root", type=Path, default=Path("/home/user/work/solar_2026/9_16_train_set/train/IR/image"))
    ap.add_argument("--test-image-root", type=Path, default=Path("/home/user/work/solar_2026/9_30_test_set/test/IR/image"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--border-frac", type=float, default=0.06)
    ap.add_argument("--mad-floor", type=float, default=1.5)
    ap.add_argument("--z-clip", type=float, default=8.0)
    ap.add_argument("--min-scene-panels", type=int, default=2)
    ap.add_argument("--save-maps", type=int, choices=[0, 1], default=1)
    ap.add_argument("--domain-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=9100)
    ap.add_argument("--precheck-only", action="store_true")
    ap.add_argument("--expect-train-min", type=int, default=26000, help="0 disables the row-count floor")
    ap.add_argument("--expect-test-min", type=int, default=28000, help="0 disables the row-count floor")
    ap.add_argument("--expect-train-positives", type=int, default=444, help="<0 disables the exact positive-count contract")
    ap.add_argument("--max-scenes", type=int, default=0, help="debug/smoke only; 0 = all")
    args = ap.parse_args()

    project = args.project.resolve()
    if not project.exists():
        raise FileNotFoundError(project)
    out_dir = (args.out_dir or (project / "experiments/ir_canonical_scene_residual_dataset_v1")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print(f"IR_CANONICAL_SCENE_RESIDUAL_DATASET_v{VERSION}")
    print(f"PROJECT      : {project}")
    print(f"OUT          : {out_dir}")
    print(f"CANONICAL    : {args.width}x{args.height}  border_frac={args.border_frac}")
    print(f"SCENE NORM   : pixel median + 1.4826*MAD, mad_floor={args.mad_floor}, z_clip={args.z_clip}")
    print(f"SAVE MAPS    : {bool(args.save_maps)}")
    print("TRAINING     : none (domain RF is diagnostic only; no hotspot classifier is trained)")
    print("PUBLIC       : locked; this script never writes a submission JSON")
    print("=" * 112)

    train_path, train_cands = choose_geometry_table(project, args.train_index, train=True)
    test_path, test_cands = choose_geometry_table(project, args.test_index, train=False)
    print(f"TRAIN geometry: {train_path}")
    print(f"TEST  geometry: {test_path}")
    if train_cands:
        print("TRAIN auto-discovery top candidates:")
        for sc, pp, cc in train_cands[:5]:
            print(f"  score={sc:3d} {pp}  cols={cc}")
    if test_cands:
        print("TEST auto-discovery top candidates:")
        for sc, pp, cc in test_cands[:5]:
            print(f"  score={sc:3d} {pp}  cols={cc}")

    train_raw = read_table(train_path)
    test_raw = read_table(test_path)

    label_path = args.train_labels
    label_df = None
    if label_path:
        label_df = read_table(label_path)
    elif first_existing_col(train_raw.columns, LABEL_ALIASES) is None:
        label_path, label_df = auto_label_source(project)
    # If Train geometry already embeds y, do not perform or even prepare an external ID join.
    print(f"TRAIN labels  : {label_path if label_path else 'embedded/none'}")

    train_roots = [
        args.train_image_root,
        Path("/home/user/work/solar_2026/9_16_train_set"),
        project,
    ]
    test_roots = [
        args.test_image_root,
        Path("/home/user/work/solar_2026/9_30_test_set"),
        project,
    ]
    train, train_meta = normalize_geometry_table(train_raw, "train", train_roots, label_df)
    test, test_meta = normalize_geometry_table(test_raw, "test", test_roots, None)

    # Hard split-contamination contract: a Test artifact must never masquerade as Train geometry.
    train_bad_prefix = int(sum(not Path(x).stem.startswith("train_") for x in train["image_path"])) if len(train) else 0
    test_bad_prefix = int(sum(not Path(x).stem.startswith("test_") for x in test["image_path"])) if len(test) else 0
    if train_bad_prefix:
        raise RuntimeError(
            f"TRAIN split-contamination contract failed: {train_bad_prefix}/{len(train)} image paths do not start with train_. "
            f"Selected source={train_path}"
        )
    if test_bad_prefix:
        raise RuntimeError(
            f"TEST split-contamination contract failed: {test_bad_prefix}/{len(test)} image paths do not start with test_. "
            f"Selected source={test_path}"
        )

    # Strict contracts
    if train.empty:
        raise RuntimeError("TRAIN normalized table is empty")
    if test.empty:
        raise RuntimeError("TEST normalized table is empty")
    n_train_labels = int(train["y"].notna().sum())
    if n_train_labels == 0:
        raise RuntimeError(
            "TRAIN labels could not be joined. Refusing to continue because signal-retention audit would be impossible. "
            "Pass --train-labels with an ID-aligned OOF table."
        )
    train_pos = int(np.nansum(train["y"].to_numpy(float)))
    if args.expect_train_min > 0 and len(train) < args.expect_train_min:
        raise RuntimeError(
            f"TRAIN geometry contract failed: rows={len(train)} < expect_train_min={args.expect_train_min}. "
            "Auto-discovery probably selected the wrong artifact; bind --train-index explicitly."
        )
    if args.expect_test_min > 0 and len(test) < args.expect_test_min:
        raise RuntimeError(
            f"TEST geometry contract failed: rows={len(test)} < expect_test_min={args.expect_test_min}. "
            "Auto-discovery probably selected the wrong artifact; bind --test-index explicitly."
        )
    if args.expect_train_positives >= 0 and train_pos != args.expect_train_positives:
        raise RuntimeError(
            f"TRAIN positive-count contract failed: positives={train_pos} expected={args.expect_train_positives}. "
            "This stage expects the canonical 444 Train hotspots; inspect geometry/label alignment before continuing."
        )
    if train["panel_id"].duplicated().any():
        dup = train.loc[train["panel_id"].duplicated(), "panel_id"].head().tolist()
        raise RuntimeError(f"TRAIN panel_id is not unique; examples={dup}")
    if test["panel_id"].duplicated().any():
        # pred_index should normally be unique; if not, create deterministic composite IDs only if scene+source row is unique.
        print("WARNING: TEST panel_id is not unique; promoting to scene_id:panel_id:source_row composite IDs")
        test["panel_id"] = [f"{s}:{p}:{r}" for s, p, r in zip(test.scene_id, test.panel_id, test.source_row)]

    print("\nNORMALIZATION SUMMARY")
    print("TRAIN:", train_meta)
    print("TEST :", test_meta)
    print(f"TRAIN labels available: {n_train_labels}/{len(train)}  positives={train_pos}")
    print(f"TRAIN scenes={train['scene_id'].nunique()} TEST scenes={test['scene_id'].nunique()}")

    # Scene-size audit before build
    scene_sizes = pd.concat([
        train.groupby("scene_id").size().rename("n").reset_index().assign(split="train"),
        test.groupby("scene_id").size().rename("n").reset_index().assign(split="test"),
    ], ignore_index=True)
    small = scene_sizes[scene_sizes["n"] < args.min_scene_panels]
    if len(small):
        print(f"WARNING: {len(small)} scenes have < {args.min_scene_panels} panels; they will be excluded")
        bad_train = set(small.loc[small.split == "train", "scene_id"].astype(str))
        bad_test = set(small.loc[small.split == "test", "scene_id"].astype(str))
        train = train[~train.scene_id.astype(str).isin(bad_train)].copy()
        test = test[~test.scene_id.astype(str).isin(bad_test)].copy()

    precheck = {
        "version": VERSION,
        "project": str(project),
        "train_geometry": str(train_path),
        "train_geometry_sha256": sha256_file(train_path),
        "test_geometry": str(test_path),
        "test_geometry_sha256": sha256_file(test_path),
        "train_label_source": str(label_path) if label_path else None,
        "train_label_source_sha256": sha256_file(label_path) if label_path and label_path.exists() else None,
        "train_meta": train_meta,
        "test_meta": test_meta,
        "train_rows_after_scene_gate": int(len(train)),
        "test_rows_after_scene_gate": int(len(test)),
        "train_scenes": int(train.scene_id.nunique()),
        "test_scenes": int(test.scene_id.nunique()),
        "train_labels": int(train.y.notna().sum()),
        "train_positives": int(train_pos),
        "train_bad_image_prefix": int(train_bad_prefix),
        "test_bad_image_prefix": int(test_bad_prefix),
        "canonical_size": [args.width, args.height],
        "border_frac": args.border_frac,
        "mad_floor": args.mad_floor,
        "z_clip": args.z_clip,
    }
    json_dump(out_dir / "PRECHECK.json", precheck)
    if args.precheck_only:
        print("\nPRECHECK ONLY: PASS")
        print(f"WROTE {out_dir / 'PRECHECK.json'}")
        return 0

    all_features: List[Dict[str, Any]] = []
    all_scene_rows: List[Dict[str, Any]] = []
    index_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "test": []}

    for split, df in [("train", train), ("test", test)]:
        scenes = sorted(df["scene_id"].astype(str).unique(), key=natural_id_key)
        if args.max_scenes > 0:
            scenes = scenes[: args.max_scenes]
        print(f"\nBUILD {split.upper()}: scenes={len(scenes)} rows={len(df)}")
        for si, scene_id in enumerate(scenes, 1):
            sdf = df[df["scene_id"].astype(str) == str(scene_id)]
            so = process_scene(
                split,
                scene_id,
                sdf,
                out_dir,
                args.width,
                args.height,
                args.border_frac,
                args.mad_floor,
                args.z_clip,
                bool(args.save_maps),
            )
            all_features.extend(so.feature_rows)
            index_rows[split].extend(so.index_rows)
            all_scene_rows.append(so.scene_row)
            if si == 1 or si % 100 == 0 or si == len(scenes):
                print(f"  {split}: {si}/{len(scenes)} scenes  panels={len(all_features)}")

    features = pd.DataFrame(all_features)
    scene_summary = pd.DataFrame(all_scene_rows)
    train_index_out = pd.DataFrame(index_rows["train"])
    test_index_out = pd.DataFrame(index_rows["test"])

    features.to_csv(out_dir / "CANONICAL_RESIDUAL_FEATURES.csv", index=False, float_format="%.8g")
    scene_summary.to_csv(out_dir / "SCENE_SUMMARY.csv", index=False, float_format="%.8g")
    train_index_out.to_csv(out_dir / "TRAIN_PANEL_INDEX.csv", index=False)
    test_index_out.to_csv(out_dir / "TEST_PANEL_INDEX.csv", index=False)

    # Domain probe
    print("\nDOMAIN-SEPARABILITY AUDIT (scene-grouped RF diagnostic)")
    domain = domain_probe(features, args.seed, args.domain_folds)
    domain.to_csv(out_dir / "DOMAIN_AUC_AUDIT.csv", index=False, float_format="%.9f")
    print(domain[["representation", "oof_domain_auc", "fold_auc_mean", "fold_auc_std", "n_features"]].to_string(index=False))

    signal = train_signal_audit(features)
    signal.to_csv(out_dir / "TRAIN_SIGNAL_AUDIT.csv", index=False, float_format="%.9f")
    if not signal.empty:
        print("\nTRAIN SIGNAL-PRESERVATION AUDIT (no fitted hotspot model; top univariate features)")
        print(signal.head(15).to_string(index=False))

    # Decision/readout
    def auc_of(name: str) -> float:
        rr = domain[domain.representation == name]
        return float(rr.iloc[0].oof_domain_auc) if len(rr) else float("nan")

    raw_auc = auc_of("raw_canonical")
    resid_auc = auc_of("scene_residual")
    pct_auc = auc_of("scene_percentile")
    combo_auc = auc_of("residual_plus_percentile")
    best_rel = np.nanmin([resid_auc, pct_auc, combo_auc])
    improvement = raw_auc - best_rel if np.isfinite(raw_auc) and np.isfinite(best_rel) else float("nan")

    if np.isfinite(best_rel) and best_rel <= 0.70 and improvement >= 0.10:
        status = "PASS_STRONG_DOMAIN_REDUCTION"
        next_stage = True
    elif np.isfinite(best_rel) and best_rel <= 0.75 and improvement >= 0.08:
        status = "PASS_MODERATE_DOMAIN_REDUCTION"
        next_stage = True
    else:
        status = "HOLD_DOMAIN_SHIFT_REMAINS"
        next_stage = False

    readout = {
        "version": VERSION,
        "status": status,
        "next_stage_authorized": bool(next_stage),
        "public_authorized": False,
        "public_authorized_reason": "Dataset/audit stage only; no submission generation or Public authorization.",
        "domain_auc": {
            "raw_canonical": raw_auc,
            "scene_residual": resid_auc,
            "scene_percentile": pct_auc,
            "residual_plus_percentile": combo_auc,
            "best_relative": best_rel,
            "raw_minus_best_relative": improvement,
        },
        "historical_context_not_a_hard_contract": {
            "v6_raw_intensity_domain_auc": 0.949508,
            "v6_center25_domain_auc": 0.860331,
            "v6_quantile36_domain_auc": 0.772865,
            "note": "Historical metrics used a different representation/universe; compare directionally, not as exact regression contracts.",
        },
        "train_signal_top": signal.head(10).to_dict(orient="records") if not signal.empty else [],
        "counts": {
            "train_panels": int(np.sum(features.split == "train")),
            "test_panels": int(np.sum(features.split == "test")),
            "train_scenes": int(scene_summary.loc[scene_summary.split == "train", "scene_id"].nunique()),
            "test_scenes": int(scene_summary.loc[scene_summary.split == "test", "scene_id"].nunique()),
        },
    }
    json_dump(out_dir / "READOUT.json", readout)

    manifest = {
        "stage": "IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1",
        "version": VERSION,
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "opencv": cv2.__version__,
        "inputs": precheck,
        "parameters": {
            "width": args.width,
            "height": args.height,
            "border_frac": args.border_frac,
            "mad_floor": args.mad_floor,
            "z_clip": args.z_clip,
            "min_scene_panels": args.min_scene_panels,
            "save_maps": bool(args.save_maps),
            "domain_folds": args.domain_folds,
            "seed": args.seed,
            "expect_train_min": args.expect_train_min,
            "expect_test_min": args.expect_test_min,
            "expect_train_positives": args.expect_train_positives,
        },
        "outputs": [
            "PRECHECK.json",
            "TRAIN_PANEL_INDEX.csv",
            "TEST_PANEL_INDEX.csv",
            "CANONICAL_RESIDUAL_FEATURES.csv",
            "DOMAIN_AUC_AUDIT.csv",
            "TRAIN_SIGNAL_AUDIT.csv",
            "SCENE_SUMMARY.csv",
            "READOUT.json",
            "shards/train/*.npz" if args.save_maps else None,
            "shards/test/*.npz" if args.save_maps else None,
        ],
        "safety": {
            "uses_public_feedback": False,
            "trains_hotspot_classifier": False,
            "writes_submission": False,
            "silent_gt_geometry_fallback": False,
        },
    }
    json_dump(out_dir / "DATASET_MANIFEST.json", manifest)

    print("\n" + "=" * 112)
    print("IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1 READOUT")
    print("=" * 112)
    print(f"raw canonical domain AUC          : {raw_auc:.6f}")
    print(f"scene residual domain AUC         : {resid_auc:.6f}")
    print(f"scene percentile domain AUC       : {pct_auc:.6f}")
    print(f"residual+percentile domain AUC    : {combo_auc:.6f}")
    print(f"best relative domain AUC          : {best_rel:.6f}")
    print(f"raw - best relative               : {improvement:+.6f}")
    print(f"STATUS                            : {status}")
    print(f"NEXT STAGE AUTHORIZED             : {str(next_stage).lower()}")
    print("PUBLIC AUTHORIZED                 : false")
    print(f"WROTE                             : {out_dir}")
    print("=" * 112)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
