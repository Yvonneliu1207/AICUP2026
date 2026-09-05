from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import yolo_eval_helper_v12 as h


def test_numpy_hog_default_dim_and_finiteness():
    g = np.tile(np.arange(96, dtype=np.uint8), (96, 1))
    feat = h._numpy_hog_descriptor(g)
    assert feat.shape == (4356,)
    assert np.isfinite(feat).all()


def test_hog_features_falls_back_when_descriptor_missing(monkeypatch):
    g = np.tile(np.arange(96, dtype=np.uint8), (96, 1))
    monkeypatch.setattr(h.cv2, 'HOGDescriptor', None, raising=False)
    feat = h._hog_features(g, 96)
    assert feat.shape == (4356,)
    assert np.isfinite(feat).all()


def test_pairwise_feature_default_dim():
    crop = np.tile(np.arange(96, dtype=np.uint8), (96, 1))
    feat = h.extract_pairwise_features(crop, {'crop_size': 96})
    # 4356 HOG + 6 gradient/intensity stats + 24 row + 24 column profile.
    assert feat.shape == (4410,)
    assert np.isfinite(feat).all()
