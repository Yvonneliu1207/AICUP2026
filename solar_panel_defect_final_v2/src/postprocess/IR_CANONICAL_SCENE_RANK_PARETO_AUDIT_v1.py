#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IR_CANONICAL_SCENE_RANK_PARETO_AUDIT_v1

Purpose
-------
Offline, fail-closed representation-selection audit for the IR hotspot task.
Consumes CANONICAL_RESIDUAL_FEATURES.csv produced by
IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1 and asks whether feature-level
within-scene normalization can retain hotspot signal while removing
Train/Test acquisition/domain signatures.

This script:
  * DOES NOT train a deployable hotspot classifier.
  * DOES NOT use Public leaderboard feedback.
  * DOES NOT write a submission JSON.
  * DOES NOT modify the source canonical dataset.

For every scalar thermal feature it evaluates:
  raw                : original scalar value
  scene_rank         : within-scene mid-rank in [0,1]
  scene_robustz      : within-scene median/MAD (IQR fallback) robust z

Diagnostics:
  * pooled Train hotspot ROC-AUC (direction-free also reported)
  * within-scene hotspot-vs-normal pairwise AUC
  * scalar Train-vs-Test domain ROC-AUC (direction-free)
  * Pareto frontier: maximize pairwise signal, minimize domain separability
  * a few small scene-rank feature sets, using grouped-CV RF ONLY as a
    domain diagnostic and an oriented-mean score as a no-fit signal diagnostic

The output is intended to decide whether IR_RELATIVE_HOTSPOT_RANKER_v1 is
worth building. PUBLIC_AUTHORIZED is always false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except Exception:
        StratifiedGroupKFold = None
    from sklearn.model_selection import GroupKFold
except Exception as e:  # pragma: no cover
    raise SystemExit(f"scikit-learn is required: {e}")

VERSION = "1.0.0"
STAGE = "IR_CANONICAL_SCENE_RANK_PARETO_AUDIT_v1"
META_COLS = {
    "split", "domain", "panel_id", "scene_id", "image_path", "points_json", "y", "scene_n_panels",
}

PHYSICS_CORE = [
    "z_std",
    "grad_q95",
    "z_max",
    "z_center_ring_delta",
    "pct_hi_frac_95",
    "largest_blob_frac_z25",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not math.isfinite(v) else v
    if isinstance(x, np.ndarray):
        return [json_safe(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ffmt(x: float, nd: int = 6) -> str:
    return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"


def numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for c in df.columns:
        if c in META_COLS:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if int(s.notna().sum()) >= max(20, int(0.50 * len(df))):
            cols.append(c)
    return cols


def normalize_input(df: pd.DataFrame) -> pd.DataFrame:
    req = {"split", "domain", "panel_id", "scene_id", "y"}
    miss = req - set(df.columns)
    if miss:
        raise RuntimeError(f"input missing required columns: {sorted(miss)}")
    d = df.copy()
    d["split"] = d["split"].astype(str).str.lower().str.strip()
    if set(d["split"].dropna().unique()) - {"train", "test"}:
        raise RuntimeError(f"unexpected split values: {sorted(d['split'].dropna().unique().tolist())}")
    d["domain"] = pd.to_numeric(d["domain"], errors="raise").astype(int)
    if not ((d.loc[d.split == "train", "domain"] == 0).all() and (d.loc[d.split == "test", "domain"] == 1).all()):
        raise RuntimeError("split/domain contract failed (train must be 0, test must be 1)")
    d["panel_id"] = d["panel_id"].astype(str)
    d["scene_id"] = d["scene_id"].astype(str)
    if d.duplicated(["split", "panel_id"]).any():
        ex = d.loc[d.duplicated(["split", "panel_id"], keep=False), ["split", "panel_id"]].head(8)
        raise RuntimeError(f"duplicate panel_id within split; examples={ex.to_dict('records')}")
    # Fail closed on obvious split contamination.
    tr_scene = d.loc[d.split == "train", "scene_id"]
    te_scene = d.loc[d.split == "test", "scene_id"]
    if tr_scene.str.startswith("test_").mean() > 0.01:
        raise RuntimeError("TRAIN contains test_* scene ids")
    if te_scene.str.startswith("train_").mean() > 0.01:
        raise RuntimeError("TEST contains train_* scene ids")
    return d


def check_contracts(d: pd.DataFrame, expect_train: int, expect_test: int, expect_pos: int) -> Dict[str, Any]:
    tr = d[d.split == "train"]
    te = d[d.split == "test"]
    y = pd.to_numeric(tr["y"], errors="coerce")
    labeled = int(y.notna().sum())
    pos = int((y == 1).sum())
    stats = {
        "train_rows": int(len(tr)),
        "test_rows": int(len(te)),
        "train_scenes": int(tr.scene_id.nunique()),
        "test_scenes": int(te.scene_id.nunique()),
        "train_labeled": labeled,
        "train_positives": pos,
    }
    if expect_train >= 0 and len(tr) != expect_train:
        raise RuntimeError(f"TRAIN row-count contract failed: got={len(tr)} expected={expect_train}")
    if expect_test >= 0 and len(te) != expect_test:
        raise RuntimeError(f"TEST row-count contract failed: got={len(te)} expected={expect_test}")
    if labeled != len(tr):
        raise RuntimeError(f"TRAIN labels incomplete: labeled={labeled}/{len(tr)}")
    if expect_pos >= 0 and pos != expect_pos:
        raise RuntimeError(f"TRAIN positive-count contract failed: got={pos} expected={expect_pos}")
    if int((y == 0).sum()) + pos != len(tr):
        raise RuntimeError("TRAIN y must be binary 0/1")
    return stats


def scene_midrank(values: pd.Series, scene: pd.Series) -> pd.Series:
    # Mid-rank ECDF: (rank - 0.5)/N. Computed independently within every scene.
    tmp = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"), "s": scene.astype(str)}, index=values.index)
    out = pd.Series(np.nan, index=values.index, dtype=float)
    for _, idx in tmp.groupby("s", sort=False).groups.items():
        x = tmp.loc[idx, "v"]
        m = x.notna()
        if not m.any():
            continue
        xv = x[m]
        r = xv.rank(method="average", ascending=True)
        n = float(len(xv))
        out.loc[xv.index] = (r.to_numpy(float) - 0.5) / n
    return out


def scene_robustz(values: pd.Series, scene: pd.Series, clip: float) -> pd.Series:
    tmp = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"), "s": scene.astype(str)}, index=values.index)
    out = pd.Series(np.nan, index=values.index, dtype=float)
    for _, idx in tmp.groupby("s", sort=False).groups.items():
        x = tmp.loc[idx, "v"].astype(float)
        m = x.notna()
        if not m.any():
            continue
        xv = x[m].to_numpy(float)
        med = float(np.median(xv))
        mad = float(np.median(np.abs(xv - med)))
        q25, q75 = np.quantile(xv, [0.25, 0.75]) if len(xv) >= 2 else (med, med)
        s_mad = 1.4826 * mad
        s_iqr = float((q75 - q25) / 1.349) if q75 > q25 else 0.0
        s_std = float(np.std(xv))
        # Deterministic nonzero fallback. The scale is scene-local only; no Train/Test pooling.
        floor = max(1e-9, 1e-6 * max(1.0, abs(med)))
        scale = max(s_mad, s_iqr, 0.10 * s_std, floor)
        z = np.clip((xv - med) / scale, -clip, clip)
        out.loc[x[m].index] = z
    return out


def within_scene_pairwise_auc(values: np.ndarray, labels: np.ndarray, scenes: np.ndarray) -> float:
    wins = 0.0
    total = 0.0
    by: Dict[str, List[int]] = defaultdict(list)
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
        # NaNs are removed upstream.
        wins += float(np.sum(vp > vn)) + 0.5 * float(np.sum(vp == vn))
        total += float(vp.size * vn.size)
    return wins / total if total > 0 else float("nan")


def safe_auc(y: np.ndarray, x: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 20 or len(np.unique(y[m])) != 2:
        return float("nan")
    return float(roc_auc_score(y[m].astype(int), x[m]))


def scalar_metrics(d: pd.DataFrame, feature: str, variant: str, values: pd.Series) -> Dict[str, Any]:
    dom_y = d["domain"].to_numpy(int)
    v_all = pd.to_numeric(values, errors="coerce").to_numpy(float)
    dom_auc = safe_auc(dom_y, v_all)
    dom_df = max(dom_auc, 1.0 - dom_auc) if np.isfinite(dom_auc) else np.nan

    tr = d["split"].to_numpy(str) == "train"
    y = pd.to_numeric(d.loc[tr, "y"], errors="coerce").to_numpy(float)
    vt = v_all[tr]
    scenes = d.loc[tr, "scene_id"].astype(str).to_numpy()
    m = np.isfinite(vt) & np.isfinite(y)
    lab_auc = safe_auc(y[m], vt[m]) if int(m.sum()) >= 20 else np.nan
    lab_df = max(lab_auc, 1.0 - lab_auc) if np.isfinite(lab_auc) else np.nan
    pair = within_scene_pairwise_auc(vt[m], y[m].astype(int), scenes[m]) if int(m.sum()) >= 20 else np.nan
    pair_df = max(pair, 1.0 - pair) if np.isfinite(pair) else np.nan
    orientation = 1 if (np.isfinite(pair) and pair >= 0.5) else -1
    return {
        "feature": feature,
        "variant": variant,
        "domain_auc": dom_auc,
        "domain_auc_direction_free": dom_df,
        "train_label_auc": lab_auc,
        "train_label_auc_direction_free": lab_df,
        "within_scene_pairwise_auc": pair,
        "within_scene_pairwise_direction_free": pair_df,
        "signal_orientation": orientation,
        "n_domain": int(np.isfinite(v_all).sum()),
        "n_train_signal": int(m.sum()),
        "train_positives": int(np.sum(y[m] == 1)) if m.any() else 0,
    }


def add_pareto_flags(tab: pd.DataFrame, relative_only: bool = True) -> pd.DataFrame:
    out = tab.copy()
    out["pareto_frontier"] = False
    mask = np.ones(len(out), dtype=bool)
    if relative_only:
        mask &= out["variant"].ne("raw").to_numpy()
    valid = mask & np.isfinite(out["domain_auc_direction_free"].to_numpy(float)) & np.isfinite(out["within_scene_pairwise_direction_free"].to_numpy(float))
    idxs = np.flatnonzero(valid)
    dom = out["domain_auc_direction_free"].to_numpy(float)
    sig = out["within_scene_pairwise_direction_free"].to_numpy(float)
    for i in idxs:
        dominated = False
        for j in idxs:
            if i == j:
                continue
            if dom[j] <= dom[i] + 1e-15 and sig[j] >= sig[i] - 1e-15 and (dom[j] < dom[i] - 1e-12 or sig[j] > sig[i] + 1e-12):
                dominated = True
                break
        if not dominated:
            out.loc[out.index[i], "pareto_frontier"] = True
    return out


def make_scene_relative_table(d: pd.DataFrame, features: Sequence[str], robustz_clip: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rel = d[["split", "domain", "panel_id", "scene_id", "y"]].copy()
    rows: List[Dict[str, Any]] = []
    for k, f in enumerate(features, 1):
        raw = pd.to_numeric(d[f], errors="coerce")
        rank = pd.Series(np.nan, index=d.index, dtype=float)
        rz = pd.Series(np.nan, index=d.index, dtype=float)
        # IMPORTANT: transformations are split-local and scene-local. No Train/Test pooling.
        for split in ("train", "test"):
            sm = d["split"].eq(split)
            rank.loc[sm] = scene_midrank(raw.loc[sm], d.loc[sm, "scene_id"])
            rz.loc[sm] = scene_robustz(raw.loc[sm], d.loc[sm, "scene_id"], robustz_clip)
        rel[f"rank__{f}"] = rank
        rel[f"rz__{f}"] = rz
        rows.append(scalar_metrics(d, f, "raw", raw))
        rows.append(scalar_metrics(d, f, "scene_rank", rank))
        rows.append(scalar_metrics(d, f, "scene_robustz", rz))
        if k % 10 == 0 or k == len(features):
            print(f"  scalar audit: {k}/{len(features)} features", flush=True)
    return rel, pd.DataFrame(rows)


def grouped_domain_rf_auc(d: pd.DataFrame, X: pd.DataFrame, n_splits: int, seed: int, trees: int) -> Dict[str, Any]:
    y = d["domain"].to_numpy(int)
    groups = d["split"].astype(str) + "|" + d["scene_id"].astype(str)
    Xn = X.replace([np.inf, -np.inf], np.nan).copy()
    # Per-feature median is diagnostic preprocessing; does not use labels.
    for c in Xn.columns:
        med = pd.to_numeric(Xn[c], errors="coerce").median()
        Xn[c] = pd.to_numeric(Xn[c], errors="coerce").fillna(med if np.isfinite(med) else 0.0)
    xa = Xn.to_numpy(np.float32)
    oof = np.full(len(d), np.nan, dtype=float)
    fold_aucs: List[float] = []
    if StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(xa, y, groups)
    else:
        splitter = GroupKFold(n_splits=n_splits)
        splits = splitter.split(xa, y, groups)
    for fold, (tr, va) in enumerate(splits):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            continue
        clf = RandomForestClassifier(
            n_estimators=trees,
            max_depth=6,
            min_samples_leaf=30,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed + 101 * fold,
        )
        clf.fit(xa[tr], y[tr])
        p = clf.predict_proba(xa[va])[:, 1]
        oof[va] = p
        fold_aucs.append(float(roc_auc_score(y[va], p)))
    m = np.isfinite(oof)
    pooled = float(roc_auc_score(y[m], oof[m])) if m.any() and len(np.unique(y[m])) == 2 else np.nan
    # Model AUC should be >= .5 in practice, but report direction-free for consistency.
    pooled_df = max(pooled, 1.0 - pooled) if np.isfinite(pooled) else np.nan
    return {
        "oof_domain_auc": pooled,
        "oof_domain_auc_direction_free": pooled_df,
        "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else np.nan,
        "fold_auc_std": float(np.std(fold_aucs)) if fold_aucs else np.nan,
        "valid_folds": int(len(fold_aucs)),
    }


def consensus_signal_pairwise(d: pd.DataFrame, rel: pd.DataFrame, features: Sequence[str], orientations: Dict[str, int]) -> float:
    tr = d["split"].eq("train").to_numpy()
    parts = []
    for f in features:
        v = pd.to_numeric(rel[f"rank__{f}"], errors="coerce").to_numpy(float)
        # Scene rank is on [0,1]; reverse if hotspots tend to be lower.
        parts.append(v if orientations.get(f, 1) >= 0 else 1.0 - v)
    if not parts:
        return np.nan
    score = np.nanmean(np.vstack(parts), axis=0)
    y = pd.to_numeric(d.loc[tr, "y"], errors="coerce").to_numpy(float)
    s = score[tr]
    scenes = d.loc[tr, "scene_id"].astype(str).to_numpy()
    m = np.isfinite(s) & np.isfinite(y)
    if int(m.sum()) < 20:
        return np.nan
    pair = within_scene_pairwise_auc(s[m], y[m].astype(int), scenes[m])
    return max(pair, 1.0 - pair) if np.isfinite(pair) else np.nan


def choose_small_sets(scalar: pd.DataFrame, available: Sequence[str], max_set: int) -> List[Tuple[str, List[str]]]:
    sr = scalar[scalar.variant == "scene_rank"].copy()
    sr = sr[np.isfinite(sr.domain_auc_direction_free) & np.isfinite(sr.within_scene_pairwise_direction_free)].copy()
    # A transparent utility for ordering only; hard gates are applied separately.
    sr["utility"] = sr["within_scene_pairwise_direction_free"] - (sr["domain_auc_direction_free"] - 0.5)
    sets: List[Tuple[str, List[str]]] = []

    def add(name: str, fs: Iterable[str]) -> None:
        xs = []
        for f in fs:
            if f in available and f not in xs:
                xs.append(f)
        xs = xs[:max_set]
        if not xs:
            return
        sig = tuple(xs)
        if any(tuple(v) == sig for _, v in sets):
            return
        sets.append((name, xs))

    add("physics_core", PHYSICS_CORE)
    high = sr[(sr.within_scene_pairwise_direction_free >= 0.90) & (sr.domain_auc_direction_free <= 0.80)].sort_values(
        ["utility", "within_scene_pairwise_direction_free", "domain_auc_direction_free"], ascending=[False, False, True]
    )
    for n in [2, 3, 4, max_set]:
        add(f"pareto_utility_top{n}", high.feature.tolist()[:n])
    add("lowest_domain_highsignal", sr[sr.within_scene_pairwise_direction_free >= 0.90].sort_values(
        ["domain_auc_direction_free", "within_scene_pairwise_direction_free"], ascending=[True, False]
    ).feature.tolist())
    add("highest_signal_lowdomain", sr[sr.domain_auc_direction_free <= 0.80].sort_values(
        ["within_scene_pairwise_direction_free", "domain_auc_direction_free"], ascending=[False, True]
    ).feature.tolist())
    pareto = sr[sr.get("pareto_frontier", False) == True].sort_values(
        ["within_scene_pairwise_direction_free", "domain_auc_direction_free"], ascending=[False, True]
    )
    add("pareto_frontier_top", pareto.feature.tolist())
    return sets


def audit_small_sets(d: pd.DataFrame, rel: pd.DataFrame, scalar: pd.DataFrame, n_splits: int, seed: int, trees: int, max_set: int) -> pd.DataFrame:
    sr = scalar[scalar.variant == "scene_rank"].copy()
    orientations = {str(r.feature): int(r.signal_orientation) for r in sr.itertuples()}
    features = [c.replace("rank__", "", 1) for c in rel.columns if c.startswith("rank__")]
    sets = choose_small_sets(scalar, features, max_set)
    rows: List[Dict[str, Any]] = []
    for name, fs in sets:
        X = pd.DataFrame({f: rel[f"rank__{f}"] for f in fs}, index=d.index)
        dr = grouped_domain_rf_auc(d, X, n_splits=n_splits, seed=seed, trees=trees)
        pair = consensus_signal_pairwise(d, rel, fs, orientations)
        rows.append({
            "set_name": name,
            "n_features": int(len(fs)),
            "features": ",".join(fs),
            "consensus_pairwise_direction_free": pair,
            **dr,
        })
        print(f"  small set {name:<26s} n={len(fs)} domain={ffmt(dr['oof_domain_auc_direction_free'])} pair={ffmt(pair)}", flush=True)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="CANONICAL_RESIDUAL_FEATURES.csv")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expect-train", type=int, default=26664)
    ap.add_argument("--expect-test", type=int, default=28195)
    ap.add_argument("--expect-positives", type=int, default=444)
    ap.add_argument("--robustz-clip", type=float, default=8.0)
    ap.add_argument("--domain-folds", type=int, default=5)
    ap.add_argument("--rf-trees", type=int, default=200)
    ap.add_argument("--seed", type=int, default=9200)
    ap.add_argument("--strong-domain-max", type=float, default=0.70)
    ap.add_argument("--moderate-domain-max", type=float, default=0.75)
    ap.add_argument("--signal-pairwise-min", type=float, default=0.90)
    ap.add_argument("--elite-signal-min", type=float, default=0.95)
    ap.add_argument("--smallset-domain-max", type=float, default=0.80)
    ap.add_argument("--max-smallset-features", type=int, default=6)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.input = args.input.resolve()
    args.out_dir = args.out_dir.resolve()
    print("=" * 120)
    print(f"{STAGE} v{VERSION}")
    print(f"input          : {args.input}")
    print(f"out            : {args.out_dir}")
    print("mode           : scalar raw/scene-rank/scene-robustz Pareto + small-set domain diagnostic")
    print("training       : NO deployable hotspot model")
    print("public         : LOCKED; no submission is generated")
    print("=" * 120)

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not (args.precheck or args.overwrite):
        raise RuntimeError(f"out-dir is non-empty; pass --overwrite: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = normalize_input(pd.read_csv(args.input))
    counts = check_contracts(d, args.expect_train, args.expect_test, args.expect_positives)
    features = numeric_feature_columns(d)
    if len(features) < 10:
        raise RuntimeError(f"too few numeric features discovered: {features}")
    print("SOURCE CONTRACT: PASS")
    print("COUNTS         :", counts)
    print(f"FEATURES       : {len(features)}")
    print("FEATURE NAMES  :", features)

    pre = {
        "stage": STAGE,
        "version": VERSION,
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "counts": counts,
        "n_features": len(features),
        "features": features,
    }
    write_json(args.out_dir / "PRECHECK.json", pre)
    if args.precheck:
        print("PRECHECK ONLY: PASS")
        print(f"WROTE {args.out_dir / 'PRECHECK.json'}")
        return 0

    print("\nSCALAR TRANSFORM + PARETO AUDIT")
    rel, scalar = make_scene_relative_table(d, features, args.robustz_clip)

    # Attach raw baseline deltas feature-by-feature.
    raw_dom = scalar[scalar.variant == "raw"].set_index("feature")["domain_auc_direction_free"].to_dict()
    raw_pair = scalar[scalar.variant == "raw"].set_index("feature")["within_scene_pairwise_direction_free"].to_dict()
    scalar["domain_reduction_vs_raw"] = [raw_dom.get(f, np.nan) - v for f, v in zip(scalar.feature, scalar.domain_auc_direction_free)]
    scalar["pairwise_delta_vs_raw"] = [v - raw_pair.get(f, np.nan) for f, v in zip(scalar.feature, scalar.within_scene_pairwise_direction_free)]
    scalar = add_pareto_flags(scalar, relative_only=True)
    scalar["strong_gate"] = (
        scalar.variant.ne("raw") &
        (scalar.domain_auc_direction_free <= args.strong_domain_max) &
        (scalar.within_scene_pairwise_direction_free >= args.signal_pairwise_min)
    )
    scalar["moderate_gate"] = (
        scalar.variant.ne("raw") &
        (scalar.domain_auc_direction_free <= args.moderate_domain_max) &
        (scalar.within_scene_pairwise_direction_free >= args.signal_pairwise_min)
    )
    scalar["elite_gate"] = (
        scalar.variant.eq("scene_rank") &
        (scalar.domain_auc_direction_free <= args.strong_domain_max) &
        (scalar.within_scene_pairwise_direction_free >= args.elite_signal_min)
    )
    scalar["utility"] = scalar.within_scene_pairwise_direction_free - (scalar.domain_auc_direction_free - 0.5)
    scalar = scalar.sort_values(
        ["strong_gate", "moderate_gate", "pareto_frontier", "utility", "within_scene_pairwise_direction_free"],
        ascending=[False, False, False, False, False],
        kind="stable",
    ).reset_index(drop=True)

    scalar_path = args.out_dir / "SCALAR_PARETO_AUDIT.csv"
    scalar.to_csv(scalar_path, index=False, float_format="%.12g")
    frontier = scalar[scalar.pareto_frontier].copy()
    frontier.to_csv(args.out_dir / "PARETO_FRONTIER.csv", index=False, float_format="%.12g")

    rank_export = d[["split", "domain", "panel_id", "scene_id", "y"]].copy()
    for f in features:
        rank_export[f"rank__{f}"] = rel[f"rank__{f}"]
    rank_export.to_csv(args.out_dir / "SCENE_RANK_FEATURES.csv", index=False, float_format="%.12g")

    print("\nTOP RELATIVE SCALAR CANDIDATES")
    show = scalar[scalar.variant != "raw"].head(20)
    cols_show = ["feature", "variant", "domain_auc_direction_free", "domain_reduction_vs_raw", "within_scene_pairwise_direction_free", "train_label_auc_direction_free", "pareto_frontier", "strong_gate", "moderate_gate"]
    print(show[cols_show].to_string(index=False))

    print("\nSMALL SCENE-RANK SET AUDIT (RF is domain diagnostic only)")
    small = audit_small_sets(
        d=d, rel=rel, scalar=scalar, n_splits=args.domain_folds, seed=args.seed,
        trees=args.rf_trees, max_set=args.max_smallset_features,
    )
    if not small.empty:
        small["moderate_set_gate"] = (
            (small.oof_domain_auc_direction_free <= args.smallset_domain_max) &
            (small.consensus_pairwise_direction_free >= args.signal_pairwise_min)
        )
        small = small.sort_values(
            ["moderate_set_gate", "oof_domain_auc_direction_free", "consensus_pairwise_direction_free"],
            ascending=[False, True, False], kind="stable"
        ).reset_index(drop=True)
    small.to_csv(args.out_dir / "SMALL_SET_AUDIT.csv", index=False, float_format="%.12g")

    rank_scalar = scalar[scalar.variant == "scene_rank"].copy()
    n_strong = int(rank_scalar.strong_gate.sum())
    n_moderate = int(rank_scalar.moderate_gate.sum())
    n_elite = int(rank_scalar.elite_gate.sum())
    best_scalar = rank_scalar.sort_values(["strong_gate", "moderate_gate", "utility"], ascending=[False, False, False]).iloc[0]
    best_set = None if small.empty else small.iloc[0]
    set_pass = bool((small.get("moderate_set_gate", pd.Series(dtype=bool)) == True).any()) if not small.empty else False

    if n_elite > 0:
        status = "PASS_STRONG_SCENE_RANK_PARETO"
        next_auth = True
    elif n_strong > 0 and set_pass:
        status = "PASS_STRONG_SCALAR_AND_SMALLSET"
        next_auth = True
    elif n_moderate > 0 and set_pass:
        status = "PASS_MODERATE_SCENE_RANK_PARETO"
        next_auth = True
    else:
        status = "HOLD_NO_DOMAIN_INVARIANT_SIGNAL_PARETO"
        next_auth = False

    selected = rank_scalar[(rank_scalar.strong_gate) | (rank_scalar.moderate_gate) | (rank_scalar.pareto_frontier)].copy()
    selected = selected.sort_values(["strong_gate", "moderate_gate", "utility"], ascending=[False, False, False]).head(20)
    selected.to_csv(args.out_dir / "SELECTED_CANDIDATES.csv", index=False, float_format="%.12g")

    source_readout = {}
    prev = args.input.parent / "READOUT.json"
    if prev.is_file():
        try:
            source_readout = json.loads(prev.read_text(encoding="utf-8"))
        except Exception:
            source_readout = {"read_error": True}

    readout = {
        "stage": STAGE,
        "version": VERSION,
        "status": status,
        "next_stage_authorized": next_auth,
        "public_authorized": False,
        "public_authorized_reason": "Representation audit only; no leaderboard authorization.",
        "counts": counts,
        "gates": {
            "strong_domain_max": args.strong_domain_max,
            "moderate_domain_max": args.moderate_domain_max,
            "signal_pairwise_min": args.signal_pairwise_min,
            "elite_signal_min": args.elite_signal_min,
            "smallset_domain_max": args.smallset_domain_max,
        },
        "scene_rank": {
            "n_strong": n_strong,
            "n_moderate": n_moderate,
            "n_elite": n_elite,
            "best_feature": str(best_scalar.feature),
            "best_domain_auc_direction_free": float(best_scalar.domain_auc_direction_free),
            "best_pairwise_direction_free": float(best_scalar.within_scene_pairwise_direction_free),
            "best_train_label_auc_direction_free": float(best_scalar.train_label_auc_direction_free),
            "best_domain_reduction_vs_raw": float(best_scalar.domain_reduction_vs_raw),
        },
        "small_set": None if best_set is None else {
            "set_name": str(best_set.set_name),
            "features": str(best_set.features).split(",") if str(best_set.features) else [],
            "domain_auc_direction_free": float(best_set.oof_domain_auc_direction_free),
            "consensus_pairwise_direction_free": float(best_set.consensus_pairwise_direction_free),
            "passes_moderate_set_gate": bool(best_set.moderate_set_gate),
        },
        "source_dataset_readout": source_readout,
    }
    write_json(args.out_dir / "READOUT.json", readout)

    manifest = {
        "stage": STAGE,
        "version": VERSION,
        "python": sys.version,
        "platform": platform.platform(),
        "input": {"path": str(args.input), "sha256": sha256_file(args.input)},
        "parameters": vars(args),
        "outputs": [
            "PRECHECK.json",
            "SCALAR_PARETO_AUDIT.csv",
            "PARETO_FRONTIER.csv",
            "SCENE_RANK_FEATURES.csv",
            "SMALL_SET_AUDIT.csv",
            "SELECTED_CANDIDATES.csv",
            "READOUT.json",
            "MANIFEST.json",
        ],
    }
    write_json(args.out_dir / "MANIFEST.json", manifest)

    print("\n" + "=" * 120)
    print(f"{STAGE} READOUT")
    print("=" * 120)
    print(f"scene-rank strong candidates     : {n_strong}")
    print(f"scene-rank moderate candidates   : {n_moderate}")
    print(f"scene-rank elite candidates      : {n_elite}")
    print(f"best scene-rank feature          : {best_scalar.feature}")
    print(f"best feature domain AUC (df)     : {ffmt(float(best_scalar.domain_auc_direction_free))}")
    print(f"best feature pairwise (df)       : {ffmt(float(best_scalar.within_scene_pairwise_direction_free))}")
    print(f"best feature Train label AUC(df) : {ffmt(float(best_scalar.train_label_auc_direction_free))}")
    print(f"domain reduction vs raw          : {float(best_scalar.domain_reduction_vs_raw):+.6f}")
    if best_set is not None:
        print(f"best small set                   : {best_set.set_name} [{best_set.features}]")
        print(f"best small-set domain RF AUC(df) : {ffmt(float(best_set.oof_domain_auc_direction_free))}")
        print(f"best small-set consensus pairwise: {ffmt(float(best_set.consensus_pairwise_direction_free))}")
    print(f"STATUS                            : {status}")
    print(f"NEXT STAGE AUTHORIZED             : {str(next_auth).lower()}")
    print("PUBLIC AUTHORIZED                 : false")
    print(f"WROTE                             : {args.out_dir}")
    print("=" * 120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
