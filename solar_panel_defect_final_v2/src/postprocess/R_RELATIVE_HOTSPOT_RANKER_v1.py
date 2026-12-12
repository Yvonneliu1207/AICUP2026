#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R_RELATIVE_HOTSPOT_RANKER_v1

Offline, fail-closed development stage for AICUP 2026 IR hotspot membership ranking.

Design
------
* Input: CANONICAL_RESIDUAL_FEATURES.csv from IR_CANONICAL_SCENE_RESIDUAL_DATASET_v1.
* Core features (8-D): scene-rank + scene-robust-z for
    raw_std, z_std, grad_q95, z_center_ring_delta.
* Learner: linear hybrid pairwise/pointwise logistic ranker.
* Validation: nested scene-grouped CV. Hyperparameters are selected only inside each
  outer-train partition. Outer held-out scenes produce the only OOF panel scores.
* Scene gate: a second, cross-validated scene-level logistic model trained only on
  OOF panel-score summaries, used to diagnose/suppress normal-only scenes.
* Acquisition OOD: label-free train scene clusters; worst-cluster pairwise AUC is a hard gate.
* Test stability: every outer-fold model predicts the complete unlabeled Test set;
  median split-fit Spearman and Top-K Jaccard are reported.

Safety / competition guardrails
-------------------------------
* No Public leaderboard feedback is consumed.
* No submission JSON is produced.
* PUBLIC_AUTHORIZED is always false.
* Test labels are never used (there are none); Test is used only for label-free scene
  normalization and split-fit stability diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
except Exception as e:
    raise SystemExit(f"scikit-learn is required: {e}")

VERSION = "1.0.0"
STAGE = "R_RELATIVE_HOTSPOT_RANKER_v1"
CORE_FEATURES = ["raw_std", "z_std", "grad_q95", "z_center_ring_delta"]
NUISANCE_FEATURES = ["raw_mean", "raw_std", "raw_q10", "raw_q90", "raw_q99", "scene_n_panels"]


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
    path.write_text(json.dumps(json_safe(obj), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ffmt(v: float) -> str:
    return "nan" if not np.isfinite(v) else f"{v:.6f}"


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def check_source(d: pd.DataFrame, expect_train: int, expect_test: int, expect_pos: int) -> Dict[str, Any]:
    req = {"split", "panel_id", "scene_id", "y"} | set(CORE_FEATURES)
    missing = sorted(req - set(d.columns))
    if missing:
        raise RuntimeError(f"source missing required columns: {missing}")
    if d["panel_id"].astype(str).duplicated().any():
        ex = d.loc[d["panel_id"].astype(str).duplicated(), "panel_id"].astype(str).head(5).tolist()
        raise RuntimeError(f"panel_id must be globally unique; examples={ex}")
    split = d["split"].astype(str).str.lower()
    if not set(split.unique()).issubset({"train", "test"}):
        raise RuntimeError(f"unexpected split values: {sorted(split.unique())}")
    tr = d[split.eq("train")].copy()
    te = d[split.eq("test")].copy()
    y = pd.to_numeric(tr["y"], errors="coerce")
    if y.isna().any():
        raise RuntimeError(f"Train labels incomplete: {int(y.notna().sum())}/{len(tr)}")
    if not set(y.astype(int).unique()).issubset({0, 1}):
        raise RuntimeError("Train y must be binary 0/1")
    pos = int(y.sum())
    if expect_train >= 0 and len(tr) != expect_train:
        raise RuntimeError(f"TRAIN row-count contract failed: got={len(tr)} expected={expect_train}")
    if expect_test >= 0 and len(te) != expect_test:
        raise RuntimeError(f"TEST row-count contract failed: got={len(te)} expected={expect_test}")
    if expect_pos >= 0 and pos != expect_pos:
        raise RuntimeError(f"TRAIN positive-count contract failed: got={pos} expected={expect_pos}")
    for f in CORE_FEATURES:
        if pd.to_numeric(d[f], errors="coerce").notna().sum() < 0.99 * len(d):
            raise RuntimeError(f"feature {f} has too many non-finite/missing values")
    return {
        "train_rows": len(tr), "test_rows": len(te),
        "train_scenes": tr["scene_id"].astype(str).nunique(),
        "test_scenes": te["scene_id"].astype(str).nunique(),
        "train_positives": pos,
        "train_positive_scenes": int(tr.groupby(tr["scene_id"].astype(str))["y"].max().sum()),
        "core_features": CORE_FEATURES,
    }


def scene_midrank(v: pd.Series, scene: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=v.index, dtype=float)
    tmp = pd.DataFrame({"v": pd.to_numeric(v, errors="coerce"), "s": scene.astype(str)}, index=v.index)
    for _, idx in tmp.groupby("s", sort=False).groups.items():
        x = tmp.loc[idx, "v"]
        m = x.notna()
        if not m.any():
            continue
        r = x[m].rank(method="average", ascending=True)
        out.loc[r.index] = (r.to_numpy(float) - 0.5) / float(len(r))
    return out


def scene_robustz(v: pd.Series, scene: pd.Series, clip: float) -> pd.Series:
    out = pd.Series(np.nan, index=v.index, dtype=float)
    tmp = pd.DataFrame({"v": pd.to_numeric(v, errors="coerce"), "s": scene.astype(str)}, index=v.index)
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
        floor = max(1e-9, 1e-6 * max(1.0, abs(med)))
        scale = max(s_mad, s_iqr, 0.10 * s_std, floor)
        out.loc[x[m].index] = np.clip((xv - med) / scale, -clip, clip)
    return out


def build_relative_features(d: pd.DataFrame, clip: float) -> Tuple[pd.DataFrame, List[str]]:
    X = pd.DataFrame(index=d.index)
    cols: List[str] = []
    # Critical: rank/robust-z are computed independently inside every split and every scene.
    for split in ("train", "test"):
        sm = d["split"].astype(str).str.lower().eq(split)
        scenes = d.loc[sm, "scene_id"].astype(str)
        for f in CORE_FEATURES:
            raw = pd.to_numeric(d.loc[sm, f], errors="coerce")
            rc = f"rank__{f}"
            zc = f"rz__{f}"
            X.loc[sm, rc] = scene_midrank(raw, scenes)
            X.loc[sm, zc] = scene_robustz(raw, scenes, clip)
    for f in CORE_FEATURES:
        cols += [f"rank__{f}", f"rz__{f}"]
    X = X[cols]
    # Deterministic finite fill, split-local and feature-local. Missingness should be tiny.
    for split in ("train", "test"):
        sm = d["split"].astype(str).str.lower().eq(split)
        for c in cols:
            med = pd.to_numeric(X.loc[sm, c], errors="coerce").median()
            X.loc[sm, c] = pd.to_numeric(X.loc[sm, c], errors="coerce").fillna(med if np.isfinite(med) else 0.0)
    return X.astype(np.float32), cols


def fixed_k_metrics(y: np.ndarray, score: np.ndarray, k: int | None = None) -> Dict[str, Any]:
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    if k is None:
        k = int(y.sum())
    k = int(max(0, min(k, len(y))))
    order = np.lexsort((np.arange(len(s)), -np.nan_to_num(s, nan=-np.inf)))
    sel = order[:k]
    tp = int(y[sel].sum())
    fp = k - tp
    fn = int(y.sum()) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"k": k, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def within_scene_pairwise(y: np.ndarray, score: np.ndarray, scenes: Sequence[str], mask: np.ndarray | None = None) -> Dict[str, Any]:
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    sc = np.asarray(scenes, str)
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    else:
        mask = np.asarray(mask, bool)
    wins = ties = pairs = 0
    pos_scenes = 0
    for scene in pd.unique(sc[mask]):
        idx = np.where(mask & (sc == scene))[0]
        p = s[idx[y[idx] == 1]]
        n = s[idx[y[idx] == 0]]
        p = p[np.isfinite(p)]; n = n[np.isfinite(n)]
        if len(p) == 0 or len(n) == 0:
            continue
        pos_scenes += 1
        # positives are sparse; exact broadcasting is cheap here.
        diff = p[:, None] - n[None, :]
        wins += int((diff > 0).sum())
        ties += int((diff == 0).sum())
        pairs += int(diff.size)
    auc = (wins + 0.5 * ties) / pairs if pairs else float("nan")
    return {"auc": float(auc), "pairs": int(pairs), "positive_scenes": int(pos_scenes)}


def scene_nuisance_clusters(dtr: pd.DataFrame, n_clusters: int, seed: int) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, Any]]:
    feats = [f for f in NUISANCE_FEATURES if f in dtr.columns]
    rows = []
    for scene, g in dtr.groupby(dtr["scene_id"].astype(str), sort=False):
        rec = {"scene_id": str(scene), "n_panels": len(g)}
        for f in feats:
            rec[f] = float(pd.to_numeric(g[f], errors="coerce").median())
        rec["has_hotspot"] = int(pd.to_numeric(g["y"], errors="coerce").max())
        rows.append(rec)
    sdf = pd.DataFrame(rows)
    X = sdf[feats].replace([np.inf, -np.inf], np.nan).copy()
    for c in feats:
        med = X[c].median()
        X[c] = X[c].fillna(med if np.isfinite(med) else 0.0)
    scaler = StandardScaler().fit(X.to_numpy(float))
    Z = scaler.transform(X.to_numpy(float))
    k = max(2, min(int(n_clusters), len(sdf)))
    km = KMeans(n_clusters=k, random_state=seed, n_init=20)
    sdf["acquisition_cluster"] = km.fit_predict(Z).astype(int)
    mapping = dict(zip(sdf["scene_id"].astype(str), sdf["acquisition_cluster"].astype(int)))
    summary = []
    for c, g in sdf.groupby("acquisition_cluster"):
        summary.append({"cluster": int(c), "scenes": len(g), "positive_scenes": int(g["has_hotspot"].sum()), "panels": int(g["n_panels"].sum())})
    return sdf, mapping, {"features": feats, "clusters": summary}


@dataclass(frozen=True)
class Config:
    C: float
    point_weight: float
    pair_neg_per_pos: int
    point_neg_ratio: int

    @property
    def name(self) -> str:
        return f"C{self.C:g}_PW{self.point_weight:g}_PN{self.pair_neg_per_pos}_NR{self.point_neg_ratio}"


def fit_ranker(X: np.ndarray, y: np.ndarray, scenes: np.ndarray, idx: np.ndarray, cfg: Config, seed: int) -> Dict[str, Any]:
    idx = np.asarray(idx, int)
    ytr = y[idx]
    Xtr = X[idx]
    strn = scenes[idx]
    scaler = StandardScaler().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    pos_local = np.where(ytr == 1)[0]
    neg_local = np.where(ytr == 0)[0]
    if len(pos_local) == 0 or len(neg_local) == 0:
        raise RuntimeError("ranker training partition lacks a class")
    rng = np.random.default_rng(seed)
    design: List[np.ndarray] = []
    labels: List[int] = []
    weights: List[float] = []
    scene_to_local: Dict[str, np.ndarray] = {}
    for sc in pd.unique(strn):
        scene_to_local[str(sc)] = np.where(strn == sc)[0]
    # Pairwise constraints, symmetric to keep the pairwise intercept neutral.
    n_pairs = 0
    for p in pos_local:
        loc = scene_to_local[str(strn[p])]
        neg = loc[ytr[loc] == 0]
        if len(neg) == 0:
            continue
        take = min(cfg.pair_neg_per_pos, len(neg))
        chosen = rng.choice(neg, size=take, replace=False)
        for n in chosen:
            diff = Ztr[p] - Ztr[n]
            design.append(diff); labels.append(1); weights.append(1.0)
            design.append(-diff); labels.append(0); weights.append(1.0)
            n_pairs += 1
    if n_pairs == 0:
        raise RuntimeError("no within-scene positive/negative pairs available")
    # Pointwise anchor for absolute calibration / normal-only scene gating.
    take_n = min(len(neg_local), max(len(pos_local), cfg.point_neg_ratio * len(pos_local)))
    point_neg = rng.choice(neg_local, size=take_n, replace=False)
    point_idx = np.concatenate([pos_local, point_neg])
    for q in point_idx:
        design.append(Ztr[q])
        labels.append(int(ytr[q]))
        w = cfg.point_weight * (cfg.point_neg_ratio if ytr[q] == 1 else 1.0)
        weights.append(float(w))
    A = np.asarray(design, np.float32)
    b = np.asarray(labels, int)
    w = np.asarray(weights, float)
    clf = LogisticRegression(C=cfg.C, solver="lbfgs", max_iter=1000, random_state=seed)
    clf.fit(A, b, sample_weight=w)
    return {"scaler": scaler, "clf": clf, "config": cfg, "n_pairs": n_pairs, "n_design": len(A)}


def predict_ranker(model: Mapping[str, Any], X: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
    if idx is None:
        Z = model["scaler"].transform(X)
    else:
        Z = model["scaler"].transform(X[np.asarray(idx, int)])
    return sigmoid(model["clf"].decision_function(Z))


def split_indices(y: np.ndarray, scenes: np.ndarray, n_splits: int, seed: int, subset: np.ndarray | None = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    if subset is None:
        subset = np.arange(len(y), dtype=int)
    subset = np.asarray(subset, int)
    sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for tr_l, va_l in sg.split(np.zeros(len(subset)), y[subset], groups=scenes[subset]):
        out.append((subset[tr_l], subset[va_l]))
    return out


def acquisition_pairwise_table(y: np.ndarray, score: np.ndarray, scenes: np.ndarray, scene_to_cluster: Mapping[str, int], min_pos_scenes: int) -> pd.DataFrame:
    rows = []
    clusters = sorted(set(scene_to_cluster.values()))
    for c in clusters:
        mask = np.array([scene_to_cluster.get(str(s), -999) == c for s in scenes], bool)
        rec = within_scene_pairwise(y, score, scenes, mask)
        rec.update({"cluster": int(c), "panels": int(mask.sum()), "eligible_for_worst": bool(rec["positive_scenes"] >= min_pos_scenes and rec["pairs"] > 0)})
        rows.append(rec)
    return pd.DataFrame(rows)


def evaluate_scores(y: np.ndarray, score: np.ndarray, scenes: np.ndarray, scene_to_cluster: Mapping[str, int], min_pos_scenes: int) -> Dict[str, Any]:
    fk = fixed_k_metrics(y, score)
    pw = within_scene_pairwise(y, score, scenes)
    aq = acquisition_pairwise_table(y, score, scenes, scene_to_cluster, min_pos_scenes)
    elig = aq[aq["eligible_for_worst"]]
    worst = float(elig["auc"].min()) if len(elig) else float("nan")
    return {"fixed_k": fk, "pairwise": pw, "worst_acquisition_pairwise": worst, "acquisition": aq}


def config_grid() -> List[Config]:
    return [
        Config(0.10, 0.10, 8, 4),
        Config(0.30, 0.10, 8, 4),
        Config(1.00, 0.10, 8, 4),
        Config(0.10, 0.25, 8, 4),
        Config(0.30, 0.25, 8, 4),
        Config(1.00, 0.25, 8, 4),
    ]


def inner_select(X: np.ndarray, y: np.ndarray, scenes: np.ndarray, outer_train: np.ndarray,
                 configs: Sequence[Config], scene_to_cluster: Mapping[str, int],
                 inner_folds: int, min_pos_scenes: int, seed: int) -> Tuple[Config, List[Dict[str, Any]]]:
    records = []
    splits = split_indices(y, scenes, inner_folds, seed, outer_train)
    for ci, cfg in enumerate(configs):
        oof = np.full(len(y), np.nan, float)
        for fi, (tr, va) in enumerate(splits):
            m = fit_ranker(X, y, scenes, tr, cfg, seed + 1000 * ci + 37 * fi)
            oof[va] = predict_ranker(m, X, va)
        s = oof[outer_train]
        yy = y[outer_train]; ss = scenes[outer_train]
        ev = evaluate_scores(yy, s, ss, scene_to_cluster, min_pos_scenes)
        f1 = float(ev["fixed_k"]["f1"])
        pair = float(ev["pairwise"]["auc"])
        worst = float(ev["worst_acquisition_pairwise"])
        robust = worst if np.isfinite(worst) else pair
        objective = 0.50 * f1 + 0.30 * pair + 0.20 * robust
        records.append({
            "config": cfg.name, "C": cfg.C, "point_weight": cfg.point_weight,
            "pair_neg_per_pos": cfg.pair_neg_per_pos, "point_neg_ratio": cfg.point_neg_ratio,
            "inner_fixedk_f1": f1, "inner_pairwise": pair,
            "inner_worst_acquisition_pairwise": worst, "objective": objective,
        })
    best = max(records, key=lambda r: (r["objective"], r["inner_fixedk_f1"], r["inner_pairwise"], -r["C"]))
    cfg = next(c for c in configs if c.name == best["config"])
    return cfg, records


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rank(method="average").to_numpy(float)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata_avg(a); rb = rankdata_avg(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(int(k), len(a), len(b))
    ia = set(np.argsort(-np.asarray(a, float), kind="stable")[:k].tolist())
    ib = set(np.argsort(-np.asarray(b, float), kind="stable")[:k].tolist())
    return len(ia & ib) / len(ia | ib) if ia or ib else float("nan")


def stability(scores: Sequence[np.ndarray], topk: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows = []
    for i, j in combinations(range(len(scores)), 2):
        rows.append({"fit_i": i, "fit_j": j, "spearman": spearman(scores[i], scores[j]), "topk_jaccard": topk_jaccard(scores[i], scores[j], topk)})
    df = pd.DataFrame(rows)
    return df, {
        "n_pairs": len(df),
        "median_spearman": float(df["spearman"].median()) if len(df) else float("nan"),
        "min_spearman": float(df["spearman"].min()) if len(df) else float("nan"),
        "median_topk_jaccard": float(df["topk_jaccard"].median()) if len(df) else float("nan"),
        "min_topk_jaccard": float(df["topk_jaccard"].min()) if len(df) else float("nan"),
        "topk": int(topk),
    }


def scene_summary(d: pd.DataFrame, rel: pd.DataFrame, score: np.ndarray, split_mask: np.ndarray, with_target: bool) -> pd.DataFrame:
    dd = d.loc[split_mask, ["scene_id", "y"]].copy()
    rr = rel.loc[split_mask].copy()
    dd["panel_score"] = np.asarray(score, float)
    for c in ["rz__raw_std", "rz__z_std", "rz__grad_q95", "rz__z_center_ring_delta"]:
        dd[c] = rr[c].to_numpy(float)
    rows = []
    for sc, g in dd.groupby(dd["scene_id"].astype(str), sort=False):
        p = np.sort(g["panel_score"].to_numpy(float))[::-1]
        rec = {
            "scene_id": str(sc), "n_panels": len(g),
            "score_max": float(p[0]),
            "score_top2_mean": float(np.mean(p[:min(2, len(p))])),
            "score_top3_mean": float(np.mean(p[:min(3, len(p))])),
            "score_q90": float(np.quantile(p, 0.90)),
            "score_mean": float(np.mean(p)),
            "score_top1_gap": float(p[0] - p[1]) if len(p) > 1 else 0.0,
            "max_rz_raw_std": float(g["rz__raw_std"].max()),
            "max_rz_z_std": float(g["rz__z_std"].max()),
            "max_rz_grad_q95": float(g["rz__grad_q95"].max()),
            "min_rz_center_ring": float(g["rz__z_center_ring_delta"].min()),
        }
        if with_target:
            rec["has_hotspot"] = int(pd.to_numeric(g["y"], errors="coerce").max())
        rows.append(rec)
    return pd.DataFrame(rows)


GATE_FEATURES = [
    "n_panels", "score_max", "score_top2_mean", "score_top3_mean", "score_q90", "score_mean", "score_top1_gap",
    "max_rz_raw_std", "max_rz_z_std", "max_rz_grad_q95", "min_rz_center_ring",
]


def fit_gate_cv(scene_df: pd.DataFrame, folds: int, seed: int, target_recall: float) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]:
    X = scene_df[GATE_FEATURES].to_numpy(float)
    y = scene_df["has_hotspot"].to_numpy(int)
    oof = np.full(len(scene_df), np.nan, float)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fi, (tr, va) in enumerate(skf.split(X, y)):
        sc = StandardScaler().fit(X[tr])
        ztr = sc.transform(X[tr]); zva = sc.transform(X[va])
        clf = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=seed + fi)
        clf.fit(ztr, y[tr])
        oof[va] = clf.predict_proba(zva)[:, 1]
    auc = float(roc_auc_score(y, oof))
    pos = oof[y == 1]
    candidates = np.unique(pos)
    threshold = float(np.min(candidates)) if len(candidates) else 0.5
    best = None
    for t in sorted(candidates.tolist(), reverse=True):
        pred = oof >= t
        recall = float(pred[y == 1].mean()) if (y == 1).any() else 0.0
        fpr = float(pred[y == 0].mean()) if (y == 0).any() else 1.0
        if recall + 1e-12 >= target_recall:
            best = (t, recall, fpr)
            break
    if best is not None:
        threshold, recall, fpr = map(float, best)
    else:
        pred = oof >= threshold
        recall = float(pred[y == 1].mean()); fpr = float(pred[y == 0].mean())
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=seed)
    clf.fit(scaler.transform(X), y)
    out = scene_df.copy(); out["gate_oof_prob"] = oof
    metrics = {"auc": auc, "threshold_at_target_recall": threshold, "positive_scene_recall": recall, "normal_scene_fpr": fpr, "target_recall": target_recall}
    return {"scaler": scaler, "clf": clf, "threshold": threshold}, out, metrics


def predict_gate(model: Mapping[str, Any], scene_df: pd.DataFrame) -> np.ndarray:
    X = scene_df[GATE_FEATURES].to_numpy(float)
    return model["clf"].predict_proba(model["scaler"].transform(X))[:, 1]


def panel_gate_vector(scene_ids: Sequence[str], scene_df: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
    m = dict(zip(scene_df["scene_id"].astype(str), np.asarray(probs, float)))
    return np.array([m[str(s)] for s in scene_ids], float)


def scalar_domain_auc(train_score: np.ndarray, test_score: np.ndarray) -> float:
    y = np.concatenate([np.zeros(len(train_score), int), np.ones(len(test_score), int)])
    s = np.concatenate([np.asarray(train_score, float), np.asarray(test_score, float)])
    auc = float(roc_auc_score(y, s))
    return max(auc, 1.0 - auc)


def save_model(path: Path, obj: Any) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--pareto-readout", type=Path, default=None, help="optional prior READOUT.json for provenance")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expect-train", type=int, default=26664)
    ap.add_argument("--expect-test", type=int, default=28195)
    ap.add_argument("--expect-positives", type=int, default=444)
    ap.add_argument("--robustz-clip", type=float, default=8.0)
    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--acquisition-clusters", type=int, default=5)
    ap.add_argument("--min-acq-positive-scenes", type=int, default=3)
    ap.add_argument("--test-top-k", type=int, default=515)
    ap.add_argument("--gate-target-recall", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=9300)
    # Promotion gates
    ap.add_argument("--min-oof-f1", type=float, default=0.990991)
    ap.add_argument("--min-pairwise", type=float, default=0.98)
    ap.add_argument("--min-worst-acq-pairwise", type=float, default=0.75)
    ap.add_argument("--min-test-spearman", type=float, default=0.85)
    ap.add_argument("--min-test-topk-jaccard", type=float, default=0.85)
    ap.add_argument("--max-normal-scene-fpr", type=float, default=0.25)
    ap.add_argument("--max-score-domain-auc", type=float, default=0.75)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.input = args.input.resolve(); args.out_dir = args.out_dir.resolve()
    if args.pareto_readout is not None:
        args.pareto_readout = args.pareto_readout.resolve()
    print("=" * 124)
    print(f"{STAGE} v{VERSION}")
    print(f"input             : {args.input}")
    print(f"pareto provenance : {args.pareto_readout}")
    print(f"out               : {args.out_dir}")
    print(f"core features     : {CORE_FEATURES}")
    print("representation    : 8-D [scene-rank + scene-robust-z]")
    print("learner           : nested scene-grouped hybrid pairwise/pointwise logistic ranker")
    print("scene gate        : CV logistic gate on OOF scene summaries")
    print("public            : LOCKED; no submission JSON is generated")
    print("=" * 124)

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.pareto_readout is not None and not args.pareto_readout.is_file():
        raise FileNotFoundError(args.pareto_readout)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not (args.precheck or args.overwrite):
        raise RuntimeError(f"out-dir is non-empty; pass --overwrite: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.input)
    d["split"] = d["split"].astype(str).str.lower()
    counts = check_source(d, args.expect_train, args.expect_test, args.expect_positives)
    rel, feature_cols = build_relative_features(d, args.robustz_clip)
    if rel[feature_cols].isna().any().any():
        raise RuntimeError("relative feature table still contains NaN")
    pre = {
        "stage": STAGE, "version": VERSION, "input": str(args.input), "input_sha256": sha256_file(args.input),
        "pareto_readout": str(args.pareto_readout) if args.pareto_readout else None,
        "pareto_readout_sha256": sha256_file(args.pareto_readout) if args.pareto_readout else None,
        "counts": counts, "core_features": CORE_FEATURES, "model_features": feature_cols,
    }
    write_json(args.out_dir / "PRECHECK.json", pre)
    print("SOURCE CONTRACT: PASS")
    print("COUNTS         :", counts)
    print("MODEL FEATURES :", feature_cols)
    if args.precheck:
        print("PRECHECK ONLY: PASS")
        return 0

    trmask = d["split"].eq("train").to_numpy(); temask = d["split"].eq("test").to_numpy()
    tr_idx_global = np.where(trmask)[0]; te_idx_global = np.where(temask)[0]
    dtr = d.loc[trmask].reset_index(drop=True); dte = d.loc[temask].reset_index(drop=True)
    Xtr = rel.loc[trmask, feature_cols].to_numpy(np.float32)
    Xte = rel.loc[temask, feature_cols].to_numpy(np.float32)
    y = pd.to_numeric(dtr["y"], errors="raise").to_numpy(int)
    scenes = dtr["scene_id"].astype(str).to_numpy()
    test_scenes = dte["scene_id"].astype(str).to_numpy()
    reltr = rel.loc[trmask, feature_cols].reset_index(drop=True)
    relte = rel.loc[temask, feature_cols].reset_index(drop=True)

    # Label-free acquisition clusters on Train scenes.
    scene_cluster_df, scene_to_cluster, cluster_meta = scene_nuisance_clusters(dtr, args.acquisition_clusters, args.seed)
    scene_cluster_df.to_csv(args.out_dir / "ACQUISITION_SCENE_CLUSTERS.csv", index=False, float_format="%.12g")
    write_json(args.out_dir / "ACQUISITION_CLUSTER_META.json", cluster_meta)
    panel_cluster = np.array([scene_to_cluster[str(s)] for s in scenes], int)

    configs = config_grid()
    outer_splits = split_indices(y, scenes, args.outer_folds, args.seed)
    oof = np.full(len(y), np.nan, float)
    test_split_scores: List[np.ndarray] = []
    nested_rows = []
    selected_cfgs: List[Config] = []

    print("\nNESTED SCENE-GROUPED DEVELOPMENT")
    for ofold, (otr, ova) in enumerate(outer_splits):
        cfg, recs = inner_select(Xtr, y, scenes, otr, configs, scene_to_cluster,
                                 args.inner_folds, args.min_acq_positive_scenes, args.seed + 100 * ofold)
        selected_cfgs.append(cfg)
        for r in recs:
            rr = dict(r); rr["outer_fold"] = ofold; rr["selected"] = (r["config"] == cfg.name); nested_rows.append(rr)
        model = fit_ranker(Xtr, y, scenes, otr, cfg, args.seed + 10000 + ofold)
        oof[ova] = predict_ranker(model, Xtr, ova)
        test_split_scores.append(predict_ranker(model, Xte))
        fold_pair = within_scene_pairwise(y[ova], oof[ova], scenes[ova])["auc"]
        print(f"  outer {ofold}: selected={cfg.name:<24s} val_n={len(ova):5d} val_pair={ffmt(float(fold_pair))}", flush=True)

    if not np.isfinite(oof).all():
        raise RuntimeError(f"OOF incomplete: finite={int(np.isfinite(oof).sum())}/{len(oof)}")
    nested_df = pd.DataFrame(nested_rows)
    nested_df.to_csv(args.out_dir / "NESTED_CONFIG_AUDIT.csv", index=False, float_format="%.12g")

    # OOF ranker diagnostics before scene gating.
    base_eval = evaluate_scores(y, oof, scenes, scene_to_cluster, args.min_acq_positive_scenes)
    base_eval["acquisition"].to_csv(args.out_dir / "ACQUISITION_CLUSTER_AUDIT_UNGATED.csv", index=False, float_format="%.12g")

    # Scene gate using only OOF panel scores.
    tr_scene = scene_summary(dtr, reltr, oof, np.ones(len(dtr), bool), with_target=True)
    gate_model, gate_oof_df, gate_metrics = fit_gate_cv(tr_scene, args.outer_folds, args.seed + 50000, args.gate_target_recall)
    gate_oof_df.to_csv(args.out_dir / "SCENE_GATE_OOF.csv", index=False, float_format="%.12g")
    gate_panel_prob = panel_gate_vector(scenes, gate_oof_df, gate_oof_df["gate_oof_prob"].to_numpy(float))
    gated_oof = oof * gate_panel_prob
    gated_eval = evaluate_scores(y, gated_oof, scenes, scene_to_cluster, args.min_acq_positive_scenes)
    gated_eval["acquisition"].to_csv(args.out_dir / "ACQUISITION_CLUSTER_AUDIT_GATED.csv", index=False, float_format="%.12g")

    # Choose gate only by OOF fixed-K F1, with tie favoring ungated simplicity.
    use_gate = gated_eval["fixed_k"]["f1"] > base_eval["fixed_k"]["f1"] + 1e-12
    selected_oof = gated_oof if use_gate else oof
    selected_eval = gated_eval if use_gate else base_eval
    selected_variant = "gated" if use_gate else "ungated"

    # Final config = best average nested objective over outer folds; no outer validation outcome is used.
    cfg_summary = nested_df.groupby(["config", "C", "point_weight", "pair_neg_per_pos", "point_neg_ratio"], as_index=False).agg(
        mean_inner_objective=("objective", "mean"), mean_inner_f1=("inner_fixedk_f1", "mean"),
        mean_inner_pairwise=("inner_pairwise", "mean"), mean_inner_worst_acq=("inner_worst_acquisition_pairwise", "mean"),
        selected_count=("selected", "sum"),
    )
    cfg_summary = cfg_summary.sort_values(["mean_inner_objective", "selected_count"], ascending=[False, False], kind="stable")
    cfg_summary.to_csv(args.out_dir / "FINAL_CONFIG_SELECTION.csv", index=False, float_format="%.12g")
    best_name = str(cfg_summary.iloc[0]["config"])
    final_cfg = next(c for c in configs if c.name == best_name)
    final_model = fit_ranker(Xtr, y, scenes, np.arange(len(y)), final_cfg, args.seed + 70000)
    final_test_ungated = predict_ranker(final_model, Xte)

    # Final scene gate on Test, trained on OOF scene summaries.
    te_scene = scene_summary(dte.assign(y=np.nan), relte, final_test_ungated, np.ones(len(dte), bool), with_target=False)
    te_gate_prob = predict_gate(gate_model, te_scene)
    te_scene["gate_prob"] = te_gate_prob
    te_scene.to_csv(args.out_dir / "TEST_SCENE_GATE_SCORES.csv", index=False, float_format="%.12g")
    test_gate_panel = panel_gate_vector(test_scenes, te_scene, te_gate_prob)
    final_test_gated = final_test_ungated * test_gate_panel
    final_test_selected = final_test_gated if use_gate else final_test_ungated

    # Apply the SAME final OOF-trained gate to each split-fit Test prediction for stability.
    split_selected_scores = []
    split_rows = dte[["panel_id", "scene_id"]].copy()
    for fi, s in enumerate(test_split_scores):
        scene_f = scene_summary(dte.assign(y=np.nan), relte, s, np.ones(len(dte), bool), with_target=False)
        gp = predict_gate(gate_model, scene_f)
        pg = panel_gate_vector(test_scenes, scene_f, gp)
        sg = s * pg
        selected = sg if use_gate else s
        split_selected_scores.append(selected)
        split_rows[f"score_f{fi}"] = selected
    split_rows["score_split_mean"] = np.mean(np.vstack(split_selected_scores), axis=0)
    split_rows["score_split_std"] = np.std(np.vstack(split_selected_scores), axis=0)
    split_rows.to_csv(args.out_dir / "TEST_SPLIT_SCORES.csv", index=False, float_format="%.12g")
    stab_df, stab = stability(split_selected_scores, args.test_top_k)
    stab_df.to_csv(args.out_dir / "TEST_STABILITY_PAIRWISE.csv", index=False, float_format="%.12g")

    # Score-domain diagnostic (OOF Train vs final Test), direction-free.
    score_dom = scalar_domain_auc(selected_oof, final_test_selected)

    # Final output tables.
    oof_df = dtr[["panel_id", "scene_id", "y"]].copy()
    oof_df["acquisition_cluster"] = panel_cluster
    oof_df["score_ranker"] = oof
    oof_df["scene_gate_prob_oof"] = gate_panel_prob
    oof_df["score_gated"] = gated_oof
    oof_df["score_selected"] = selected_oof
    oof_df.to_csv(args.out_dir / "OOF_PANEL_PREDICTIONS.csv", index=False, float_format="%.12g")

    test_df = dte[["panel_id", "scene_id", "image_path", "points_json"]].copy() if {"image_path", "points_json"}.issubset(dte.columns) else dte[["panel_id", "scene_id"]].copy()
    test_df["score_ranker"] = final_test_ungated
    test_df["scene_gate_prob"] = test_gate_panel
    test_df["score_gated"] = final_test_gated
    test_df["score_selected"] = final_test_selected
    test_df.to_csv(args.out_dir / "FINAL_TEST_SCORES.csv", index=False, float_format="%.12g")

    # Normal-only scene false-top readout.
    normal_scene_max = tr_scene.loc[tr_scene["has_hotspot"].eq(0), "score_max"].to_numpy(float)
    pos_scene_max = tr_scene.loc[tr_scene["has_hotspot"].eq(1), "score_max"].to_numpy(float)
    false_top = {
        "normal_scene_count": int((tr_scene["has_hotspot"] == 0).sum()),
        "positive_scene_count": int((tr_scene["has_hotspot"] == 1).sum()),
        "normal_score_max_q95": float(np.quantile(normal_scene_max, 0.95)),
        "normal_score_max_q99": float(np.quantile(normal_scene_max, 0.99)),
        "positive_score_max_q05": float(np.quantile(pos_scene_max, 0.05)),
        **gate_metrics,
    }

    # Promotion gates.
    gates = {
        "oof_fixedk_f1": bool(float(selected_eval["fixed_k"]["f1"]) + 1e-12 >= args.min_oof_f1),
        "within_scene_pairwise": bool(float(selected_eval["pairwise"]["auc"]) + 1e-12 >= args.min_pairwise),
        "worst_acquisition_pairwise": bool(float(selected_eval["worst_acquisition_pairwise"]) + 1e-12 >= args.min_worst_acq_pairwise),
        "test_median_spearman": bool(float(stab["median_spearman"]) + 1e-12 >= args.min_test_spearman),
        "test_median_topk_jaccard": bool(float(stab["median_topk_jaccard"]) + 1e-12 >= args.min_test_topk_jaccard),
        "normal_scene_gate": bool(gate_metrics["positive_scene_recall"] + 1e-12 >= args.gate_target_recall and gate_metrics["normal_scene_fpr"] <= args.max_normal_scene_fpr + 1e-12),
        "score_domain_auc": bool(score_dom <= args.max_score_domain_auc + 1e-12),
    }
    next_auth = all(gates.values())
    status = "PASS_RELATIVE_RANKER_OFFLINE" if next_auth else "HOLD_RELATIVE_RANKER_GATES"

    readout = {
        "stage": STAGE, "version": VERSION,
        "selected_scoring_variant": selected_variant,
        "final_config": final_cfg.__dict__,
        "ungated": {
            "fixed_k": base_eval["fixed_k"], "pairwise": base_eval["pairwise"],
            "worst_acquisition_pairwise": base_eval["worst_acquisition_pairwise"],
        },
        "gated": {
            "fixed_k": gated_eval["fixed_k"], "pairwise": gated_eval["pairwise"],
            "worst_acquisition_pairwise": gated_eval["worst_acquisition_pairwise"],
        },
        "selected": {
            "fixed_k": selected_eval["fixed_k"], "pairwise": selected_eval["pairwise"],
            "worst_acquisition_pairwise": selected_eval["worst_acquisition_pairwise"],
            "score_domain_auc_direction_free": score_dom,
        },
        "scene_gate": false_top,
        "test_stability": stab,
        "gates": gates,
        "gate_thresholds": {
            "min_oof_f1": args.min_oof_f1, "min_pairwise": args.min_pairwise,
            "min_worst_acq_pairwise": args.min_worst_acq_pairwise,
            "min_test_spearman": args.min_test_spearman,
            "min_test_topk_jaccard": args.min_test_topk_jaccard,
            "gate_target_recall": args.gate_target_recall,
            "max_normal_scene_fpr": args.max_normal_scene_fpr,
            "max_score_domain_auc": args.max_score_domain_auc,
        },
        "status": status, "next_stage_authorized": next_auth,
        "public_authorized": False,
        "public_authorized_reason": "Offline ranker development only; no Public submission authorization in this stage.",
    }
    write_json(args.out_dir / "READOUT.json", readout)

    model_bundle = {
        "stage": STAGE, "version": VERSION, "feature_cols": feature_cols, "core_features": CORE_FEATURES,
        "final_ranker": final_model, "scene_gate": gate_model, "selected_variant": selected_variant,
        "final_config": final_cfg, "input_sha256": sha256_file(args.input),
    }
    save_model(args.out_dir / "FINAL_MODEL.pkl", model_bundle)

    manifest = {
        "stage": STAGE, "version": VERSION, "python": sys.version, "platform": platform.platform(),
        "input": {"path": str(args.input), "sha256": sha256_file(args.input)},
        "pareto_readout": {"path": str(args.pareto_readout), "sha256": sha256_file(args.pareto_readout)} if args.pareto_readout else None,
        "parameters": vars(args), "core_features": CORE_FEATURES, "model_features": feature_cols,
        "outputs": [
            "PRECHECK.json", "ACQUISITION_SCENE_CLUSTERS.csv", "ACQUISITION_CLUSTER_META.json",
            "NESTED_CONFIG_AUDIT.csv", "FINAL_CONFIG_SELECTION.csv",
            "OOF_PANEL_PREDICTIONS.csv", "SCENE_GATE_OOF.csv",
            "ACQUISITION_CLUSTER_AUDIT_UNGATED.csv", "ACQUISITION_CLUSTER_AUDIT_GATED.csv",
            "TEST_SCENE_GATE_SCORES.csv", "TEST_SPLIT_SCORES.csv", "TEST_STABILITY_PAIRWISE.csv",
            "FINAL_TEST_SCORES.csv", "FINAL_MODEL.pkl", "READOUT.json", "MANIFEST.json",
        ],
    }
    write_json(args.out_dir / "MANIFEST.json", manifest)

    print("\n" + "=" * 124)
    print(f"{STAGE} READOUT")
    print("=" * 124)
    print(f"selected scoring variant          : {selected_variant}")
    print(f"final config                      : {final_cfg.name}")
    print(f"OOF fixed-K F1                    : {selected_eval['fixed_k']['f1']:.12f}  TP/FP/FN={selected_eval['fixed_k']['tp']}/{selected_eval['fixed_k']['fp']}/{selected_eval['fixed_k']['fn']}")
    print(f"within-scene pairwise             : {ffmt(float(selected_eval['pairwise']['auc']))}")
    print(f"worst acquisition pairwise        : {ffmt(float(selected_eval['worst_acquisition_pairwise']))}")
    print(f"normal-scene gate AUC             : {ffmt(float(gate_metrics['auc']))}")
    print(f"gate positive-scene recall        : {ffmt(float(gate_metrics['positive_scene_recall']))}")
    print(f"gate normal-scene FPR             : {ffmt(float(gate_metrics['normal_scene_fpr']))}")
    print(f"Test median split-fit Spearman    : {ffmt(float(stab['median_spearman']))}")
    print(f"Test median Top{args.test_top_k} Jaccard      : {ffmt(float(stab['median_topk_jaccard']))}")
    print(f"score Train/Test domain AUC (df)  : {ffmt(float(score_dom))}")
    print("GATES:")
    for k, v in gates.items():
        print(f"  {k:<34s}: {'PASS' if v else 'FAIL'}")
    print(f"STATUS                             : {status}")
    print(f"NEXT STAGE AUTHORIZED              : {str(next_auth).lower()}")
    print("PUBLIC AUTHORIZED                  : false")
    print(f"WROTE                              : {args.out_dir}")
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
