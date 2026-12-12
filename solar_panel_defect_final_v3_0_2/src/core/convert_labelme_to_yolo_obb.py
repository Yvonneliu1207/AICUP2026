#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_labelme_to_yolo_obb.py
--------------------------------
把 Labelme polygon 標註轉成 Ultralytics YOLO-OBB 訓練格式，並做 train/val 切分。

本 baseline 為「單一 class：panel」偵測 —— 所有標註（solar_panel / crack /
hotspot / string_offline）全部合併成 class 0 (panel)。之後要做多類別時，
把 CLASS_MAP 改成多類別即可。

YOLO-OBB label 格式（每行一個物件、座標以影像寬高正規化到 0~1）：
    class_index x1 y1 x2 y2 x3 y3 x4 y4

輸出結構（Ultralytics 慣例）：
    <out>/images/train/*.jpg
    <out>/images/val/*.jpg
    <out>/labels/train/*.txt
    <out>/labels/val/*.txt

用法：
    python convert_labelme_to_yolo_obb.py \
        --src "/path/to/train" \
        --out "./yolo_dataset" \
        --modality EO \
        --val-ratio 0.1 --seed 42

    # 若你的資料同時有 EO 與 IR，分別跑兩次（建議兩個 modality 各自訓練一個模型）
"""
import argparse, json, glob, os, random, shutil
import numpy as np
import cv2

# ---- 單一 class baseline：所有標籤都當成 panel(0) ----
# 之後要多類別時改成，例如：
# CLASS_MAP = {"solar_panel":0, "crack":1, "hotspot":2, "string_offline":3}
CLASS_MAP_SINGLE = {"__ALL__": 0}
CLASS_NAMES_SINGLE = ["panel"]


def poly_to_obb_corners(points):
    """任意 polygon -> 4 個角點 (順序化的旋轉矩形)。
    4 點者直接沿用（較貼合透視四邊形）；其餘用 minAreaRect 擬合。"""
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] == 4:
        return pts
    rect = cv2.minAreaRect(pts)          # ((cx,cy),(w,h),angle)
    return cv2.boxPoints(rect)           # 4x2


def convert_one(json_path, W, H, class_map):
    """回傳該影像所有物件的 YOLO-OBB 行字串 list。"""
    d = json.load(open(json_path, encoding="utf-8"))
    W = d.get("imageWidth", W) or W
    H = d.get("imageHeight", H) or H
    lines = []
    for s in d.get("shapes", []):
        if s.get("shape_type") != "polygon":
            continue
        label = s.get("label", "")
        if "__ALL__" in class_map:
            cls = 0
        else:
            if label not in class_map:
                continue
            cls = class_map[label]
        corners = poly_to_obb_corners(s["points"])
        # 正規化並夾在 [0,1]
        norm = []
        for x, y in corners:
            norm.append(min(max(x / W, 0.0), 1.0))
            norm.append(min(max(y / H, 0.0), 1.0))
        lines.append(str(cls) + " " + " ".join(f"{v:.6f}" for v in norm))
    return lines, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="train 資料夾（其下需有 <modality>/image 與 <modality>/label）")
    ap.add_argument("--out", required=True, help="輸出的 YOLO dataset 目錄")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true",
                    help="複製影像而非建立 symlink（跨磁碟或 Windows 建議加）")
    args = ap.parse_args()

    img_dir = os.path.join(args.src, args.modality, "image")
    lbl_dir = os.path.join(args.src, args.modality, "label")
    assert os.path.isdir(img_dir), f"找不到影像資料夾: {img_dir}"
    assert os.path.isdir(lbl_dir), f"找不到標註資料夾: {lbl_dir}"

    jsons = sorted(glob.glob(os.path.join(lbl_dir, "*.json")))
    assert jsons, f"{lbl_dir} 沒有任何 json"

    random.seed(args.seed)
    random.shuffle(jsons)
    n_val = max(1, int(len(jsons) * args.val_ratio))
    val_set = set(jsons[:n_val])

    for split in ["train", "val"]:
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)

    class_map = CLASS_MAP_SINGLE
    n_obj = 0
    n_img = 0
    for jp in jsons:
        stem = os.path.splitext(os.path.basename(jp))[0]
        # 找對應影像（優先 .jpg）
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG"):
            cand = os.path.join(img_dir, stem + ext)
            if os.path.exists(cand):
                img_path = cand
                break
        if img_path is None:
            print(f"[skip] 找不到影像: {stem}")
            continue

        split = "val" if jp in val_set else "train"
        lines, W, H = convert_one(jp, None, None, class_map)

        # 寫 label
        with open(os.path.join(args.out, "labels", split, stem + ".txt"),
                  "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        # 放影像
        dst_img = os.path.join(args.out, "images", split,
                               stem + os.path.splitext(img_path)[1])
        if os.path.exists(dst_img):
            os.remove(dst_img)
        if args.copy:
            shutil.copy(img_path, dst_img)
        else:
            os.symlink(os.path.abspath(img_path), dst_img)
        n_obj += len(lines)
        n_img += 1

    # 寫 data.yaml
    yaml_path = os.path.join(args.out, f"data_{args.modality}.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.out)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        for i, nm in enumerate(CLASS_NAMES_SINGLE):
            f.write(f"  {i}: {nm}\n")

    print(f"[{args.modality}] 完成：{n_img} 張影像、{n_obj} 個物件，"
          f"train={len(jsons)-n_val} / val={n_val}")
    print(f"data.yaml -> {yaml_path}")


if __name__ == "__main__":
    main()
