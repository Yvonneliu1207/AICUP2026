#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_core.py — 核心不變量的 regression tests(不需 GPU/模型)。
執行：  cd <專案根>  &&  python -m pytest tests/ -q      (或 python tests/test_core.py)
覆蓋 reviewer 點名的關鍵路徑：leaderboard 格式、thermal gate 只作用 IR hotspot、
thermal_z 不爆值、polygon clip、audit→submission 轉換。
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import predict_submit as PS
import audit_to_submission as A


def test_clip_removes_oob_and_degenerate():
    rgb = np.zeros((100, 100, 3), np.uint8)
    polys = [
        (np.array([[10, 10], [50, 10], [50, 50], [10, 50]], float), 0.9),  # 正常
        (np.array([[-5, -3], [40, -2], [40, 40], [-5, 40]], float), 0.8),  # 負座標
        (np.array([[50, 50], [50.5, 50], [50.5, 50.5], [50, 50.5]], float), 0.6),  # 退化
    ]
    objs = PS.image_predictions(rgb, polys, None, None, clip=True, min_area=4.0)
    assert len(objs) == 2, "退化框應被丟棄"
    for o in objs:
        for x, y in o["points"]:
            assert 0 <= x <= 100 and 0 <= y <= 100, "座標應被夾進影像範圍"


def test_leaderboard_format():
    eo = {"test_001.jpg": [
        {"label": "crack", "points": [[1, 1], [2, 1], [2, 2], [1, 2]], "reason": "裂損。"},
        {"label": "solar_panel", "points": [[3, 3], [4, 3], [4, 4], [3, 4]], "reason": ""}]}
    sub = PS.build_old(eo, {}, "test/EO/image/", "test/IR/image/", None,
                       reason_field="root_cause")
    key = "test/EO/image/test_001.jpg"
    assert key in sub, "key 應為影像路徑"
    o = sub[key][0]
    assert o["label"] == "crack" and "root_cause" in o and "reason" not in o
    assert sub[key][1]["label"] == "solar_panel" and "root_cause" not in sub[key][1]


def test_thermal_gate_only_ir_hotspot():
    # crack 不該被 local_contrast gate 誤殺(即使 contrast 很低)
    audit = {"images": {"RGB": ["t1"], "IR": ["t1"]}, "boxes": [
        {"image_id": "t1", "modality": "RGB", "anomaly_label": "crack",
         "anomaly_prob": 0.9, "local_contrast": 1.0, "polygon": [[1, 1], [2, 1], [2, 2], [1, 2]]},
        {"image_id": "t1", "modality": "IR", "anomaly_label": "hotspot",
         "anomaly_prob": 0.9, "local_contrast": 1.0, "polygon": [[1, 1], [2, 1], [2, 2], [1, 2]]},
    ]}
    sub, _ = A.build(audit, 0.5, 0.5, False, {"crack": "x", "hotspot": "y"},
                     "root_cause", min_local_contrast=30.0)
    labs = [o["label"] for v in sub.values() for o in v]
    assert "crack" in labs, "EO crack 不應被 thermal gate 誤殺"
    assert "hotspot" not in labs, "低 local_contrast 的 IR hotspot 應被 gate 壓回 normal"


def test_thermal_z_no_blowup():
    # MAD=0 的情形不可爆成百萬
    gray = np.zeros((300, 100), np.uint8)
    gray[10:90, 10:90] = 100
    gray[110:190, 10:90] = 100
    gray[210:290, 10:90] = 101
    polys = [np.array([[10, 10], [90, 10], [90, 90], [10, 90]]),
             np.array([[10, 110], [90, 110], [90, 190], [10, 190]]),
             np.array([[10, 210], [90, 210], [90, 290], [10, 290]])]
    feats = PS.thermal_features(polys, gray)
    for f in feats:
        assert -10.0 <= f["thermal_z"] <= 10.0, "thermal_z 必須被 clamp 在 ±10"


def test_thermal_small_hotspot_detectable():
    # 2% 高溫像素:local_contrast 與 p99 應抓得到
    g = np.full((100, 100), 100, np.uint8)
    idx = np.random.RandomState(0).rand(100, 100) < 0.02
    g[idx] = 250
    f = PS.thermal_features([np.array([[5, 5], [95, 5], [95, 95], [5, 95]])], g)[0]
    assert f["local_contrast"] > 100 and f["panel_p99"] > 200 and f["hot_pixel_frac"] > 0


def test_local_contrast_norm_no_overflow():
    # 98% 均勻 + 2% 亮點 → IQR=0，local_contrast_norm 不可爆
    g = np.full((100, 100), 100, np.uint8)
    idx = np.random.RandomState(0).rand(100, 100) < 0.02
    g[idx] = 250
    f = PS.thermal_features([np.array([[5, 5], [95, 5], [95, 95], [5, 95]])], g)[0]
    assert 0.0 <= f["local_contrast_norm"] <= 20.0, "local_contrast_norm 必須被 clamp"


def test_audit_all_normal_zero_anomaly():
    audit = {"images": {"IR": ["t1"]}, "boxes": [
        {"image_id": "t1", "modality": "IR", "anomaly_label": "hotspot",
         "anomaly_prob": 0.99, "local_contrast": 200, "polygon": [[1, 1], [2, 1], [2, 2], [1, 2]]}]}
    sub, n = A.build(audit, 0.5, 0.5, True, {}, "root_cause")  # all_normal=True
    assert n == 0, "all-normal 應無異常"
    assert all(o["label"] == "solar_panel" for v in sub.values() for o in v)


def _run_all():
    fns = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn(); print(f"  PASS {fn.__name__}"); passed += 1
        except AssertionError as e:
            print(f"  FAIL {fn.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests passed")
    return passed == len(fns)


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
