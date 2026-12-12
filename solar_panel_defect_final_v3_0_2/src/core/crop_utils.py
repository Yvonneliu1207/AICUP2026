#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
crop_utils.py — 從影像依 polygon 裁切出單一模組(供 Stage 2 分類器使用)。

裁切策略：對 4 點四邊形做透視校正(perspective warp)成正立矩形，
去除旋轉/透視變形，給分類器一個乾淨、canonical 的視角；
非 4 點者退回用最小外接矩形。build_crops.py(訓練資料)與
predict_submit.py(推論)共用此函式，確保訓練與推論裁法完全一致。
"""
import numpy as np
import cv2


def _order_quad(pts):
    """把 4 點排成 [左上, 右上, 右下, 左下]。"""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],   # 左上：x+y 最小
        pts[np.argmin(d)],   # 右上：x-y 最大 → -(x-y) 最小
        pts[np.argmax(s)],   # 右下：x+y 最大
        pts[np.argmax(d)],   # 左下：x-y 最小
    ], dtype=np.float32)


def warp_crop(image_rgb, points, pad_ratio=0.0, min_size=16, max_size=512):
    """回傳裁切後的正立 RGB 影像(numpy, HxWx3)。
    image_rgb: numpy RGB。points: polygon 座標(像素)。"""
    pts = np.asarray(points, dtype=np.float32)
    H, W = image_rgb.shape[:2]

    if len(pts) == 4:
        quad = _order_quad(pts)
    else:
        rect = cv2.minAreaRect(pts)
        quad = _order_quad(cv2.boxPoints(rect))

    # 可選外擴(沿四邊形中心放大)
    if pad_ratio > 0:
        c = quad.mean(0, keepdims=True)
        quad = c + (quad - c) * (1.0 + pad_ratio)

    # 目標尺寸 = 四邊形邊長估計
    wA = np.linalg.norm(quad[0] - quad[1])
    wB = np.linalg.norm(quad[3] - quad[2])
    hA = np.linalg.norm(quad[0] - quad[3])
    hB = np.linalg.norm(quad[1] - quad[2])
    out_w = int(np.clip(round((wA + wB) / 2), min_size, max_size))
    out_h = int(np.clip(round((hA + hB) / 2), min_size, max_size))

    dst = np.array([[0, 0], [out_w - 1, 0],
                    [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    crop = cv2.warpPerspective(image_rgb, M, (out_w, out_h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crop
