#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_labelme_to_yolo_seg.py — 把 Labelme polygon 轉成 YOLO-seg(實例分割)格式。

相對 OBB 版的關鍵差異：**保留完整多邊形座標**(不再壓成旋轉矩形)。
因為官方 GT 是透視四邊形、TIoU 嚴格懲罰過覆蓋，seg 輸出的貼合多邊形能顯著提高
solar_panel 與異常的 TIoU(OBB 矩形在透視板子上必然過覆蓋 → 這是 v0.8 的 geometry 天花板)。

YOLO-seg label 格式(每行一個物件、座標正規化 0~1)：
    class_index x1 y1 x2 y2 ... xn yn   (n 個多邊形頂點)

單一 class(panel) baseline：所有標籤合併成 class 0。
輸出結構與 OBB 版相同(images/labels、train/val)，但 data.yaml 用於 segment 任務。

用法：
    python convert_labelme_to_yolo_seg.py --src /path/to/train --out yolo_seg_EO --modality EO --val-ratio 0.1 --copy
    python convert_labelme_to_yolo_seg.py --src /path/to/train --out yolo_seg_IR --modality IR --val-ratio 0.1 --copy
"""
import argparse, glob, json, os, random, shutil
import numpy as np

CLASS_NAMES_SINGLE = ["panel"]
MIN_PTS = 3  # seg 至少要 3 點


def convert_one(json_path):
    d = json.load(open(json_path, encoding="utf-8"))
    W = d.get("imageWidth"); H = d.get("imageHeight")
    lines = []
    for s in d.get("shapes", []):
        if s.get("shape_type") != "polygon":
            continue
        pts = np.asarray(s["points"], dtype=np.float32)
        if len(pts) < MIN_PTS:
            continue
        norm = []
        for x, y in pts:
            norm.append(min(max(x / W, 0.0), 1.0))
            norm.append(min(max(y / H, 0.0), 1.0))
        lines.append("0 " + " ".join(f"{v:.6f}" for v in norm))
    return lines, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true")
    args = ap.parse_args()

    img_dir = os.path.join(args.src, args.modality, "image")
    lbl_dir = os.path.join(args.src, args.modality, "label")
    jsons = sorted(glob.glob(os.path.join(lbl_dir, "*.json")))
    assert jsons, f"{lbl_dir} 沒有 json"

    random.seed(args.seed); random.shuffle(jsons)
    n_val = max(1, int(len(jsons) * args.val_ratio))
    val_set = set(jsons[:n_val])

    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)

    n_img = n_obj = 0
    for jp in jsons:
        stem = os.path.splitext(os.path.basename(jp))[0]
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG"):
            c = os.path.join(img_dir, stem + ext)
            if os.path.exists(c): img_path = c; break
        if img_path is None:
            continue
        split = "val" if jp in val_set else "train"
        lines, W, H = convert_one(jp)
        with open(os.path.join(args.out, "labels", split, stem + ".txt"),
                  "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        dst = os.path.join(args.out, "images", split, stem + os.path.splitext(img_path)[1])
        if os.path.exists(dst): os.remove(dst)
        if args.copy: shutil.copy(img_path, dst)
        else: os.symlink(os.path.abspath(img_path), dst)
        n_img += 1; n_obj += len(lines)

    yaml_path = os.path.join(args.out, f"data_{args.modality}.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.out)}\n")
        f.write("train: images/train\nval: images/val\n")
        f.write("names:\n")
        for i, nm in enumerate(CLASS_NAMES_SINGLE):
            f.write(f"  {i}: {nm}\n")

    print(f"[{args.modality}] seg 轉檔完成：{n_img} 影像、{n_obj} 物件，"
          f"train={len(jsons)-n_val}/val={n_val}")
    print(f"data.yaml -> {yaml_path}")


if __name__ == "__main__":
    main()
