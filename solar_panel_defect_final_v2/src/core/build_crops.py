#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_crops.py — 從 1046 組 Labelme 標註，把每個模組裁切成分類器訓練資料。

依模態分開建資料集(因為 crack 只在 EO、hotspot 只在 IR)：
  * EO → 二元分類 {solar_panel, crack}
  * IR → 二元分類 {solar_panel, hotspot}

輸出為 timm/torchvision ImageFolder 結構：
  crops_EO/train/solar_panel/*.jpg   crops_EO/train/crack/*.jpg
  crops_EO/val/solar_panel/*.jpg     crops_EO/val/crack/*.jpg

正常板數量龐大(數萬)，會依 --normal-per-anomaly 倍率**下採樣**正常板，
避免資料集過度不平衡與過大(異常全留)。

用法：
    python build_crops.py --src ~/work/solar_2026/9_16_train_set/train \
        --modality EO --out crops_EO --val-ratio 0.15 --normal-per-anomaly 20
    python build_crops.py --src ~/work/solar_2026/9_16_train_set/train \
        --modality IR --out crops_IR --val-ratio 0.15 --normal-per-anomaly 20
"""
import argparse, glob, json, os, random
import numpy as np
import cv2
from crop_utils import warp_crop

_CMAPS = {"INFERNO": cv2.COLORMAP_INFERNO, "MAGMA": cv2.COLORMAP_MAGMA,
          "HOT": cv2.COLORMAP_HOT, "JET": cv2.COLORMAP_JET, "TURBO": cv2.COLORMAP_TURBO}

ANOMALY = {"EO": "crack", "IR": "hotspot"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="train 資料夾(含 <modality>/image、<modality>/label)")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--normal-per-anomaly", type=float, default=20.0,
                    help="保留的正常板數量 = 異常數 × 此倍率(下採樣正常板)")
    ap.add_argument("--pad", type=float, default=0.0,
                    help="裁切外擴比例(0.1=四邊各外擴10%%)，納入模組周邊上下文，"
                         "對細微裂痕可能有幫助。訓練與推論須用相同值(會寫入 meta.json)。")
    ap.add_argument("--sim-colormap", default=None,
                    choices=["INFERNO","MAGMA","HOT","JET","TURBO"],
                    help="IR 裁切走 灰階→colormap→灰階，對齊 test 的 color→gray 域(解漏檢)")
    ap.add_argument("--png", action="store_true",
                    help="裁切存 PNG 無損(保留細裂紋/小亮點)；預設 JPEG q92。建議 crack/hotspot 用")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    anom = ANOMALY[args.modality]
    img_dir = os.path.join(args.src, args.modality, "image")
    lbl_dir = os.path.join(args.src, args.modality, "label")
    jsons = sorted(glob.glob(os.path.join(lbl_dir, "*.json")))
    assert jsons, f"{lbl_dir} 沒有 json"

    # 依「來源影像」切 train/val（避免同張圖的模組同時出現在 train 與 val）
    random.shuffle(jsons)
    n_val = max(1, int(len(jsons) * args.val_ratio))
    val_files = set(jsons[:n_val])

    # 先收集所有裁切任務：(split, label, image_path, points)
    tasks = {"train": {"normal": [], anom: []}, "val": {"normal": [], anom: []}}
    for jp in jsons:
        split = "val" if jp in val_files else "train"
        stem = os.path.splitext(os.path.basename(jp))[0]
        ip = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG"):
            c = os.path.join(img_dir, stem + ext)
            if os.path.exists(c): ip = c; break
        if ip is None:
            continue
        d = json.load(open(jp, encoding="utf-8"))
        for s in d.get("shapes", []):
            lab = s.get("label", "")
            key = anom if lab == anom else ("normal" if lab == "solar_panel" else None)
            if key is None:
                continue
            tasks[split][key].append((ip, s["points"]))

    # P0 修正：只下採樣 train 的正常板；val 保留「全部」正常板，維持自然分佈，
    # 這樣 val 的類別先驗才真實，用它選門檻/評估才不會失真。
    n_anom = len(tasks["train"][anom])
    keep = int(n_anom * args.normal_per_anomaly)
    if len(tasks["train"]["normal"]) > keep and keep > 0:
        tasks["train"]["normal"] = random.sample(tasks["train"]["normal"], keep)
    # val 不下採樣(保留自然分佈)

    # 實際裁切並存檔
    counts = {}
    for split in ("train", "val"):
        for cls, items in tasks[split].items():
            outdir = os.path.join(args.out, split, "solar_panel" if cls == "normal" else cls)
            os.makedirs(outdir, exist_ok=True)
            n = 0
            # 依影像分組讀取，減少重複 imread
            by_img = {}
            for ip, pts in items:
                by_img.setdefault(ip, []).append(pts)
            for ip, pts_list in by_img.items():
                bgr = cv2.imread(ip)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                base = os.path.splitext(os.path.basename(ip))[0]
                for k, pts in enumerate(pts_list):
                    crop = warp_crop(rgb, pts, pad_ratio=args.pad)
                    bgr_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                    # sim-colormap：灰階→套 colormap→轉回灰階，對齊 test 的 color→gray 域
                    if args.sim_colormap:
                        g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
                        col = cv2.applyColorMap(g, _CMAPS[args.sim_colormap])
                        g2 = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
                        bgr_crop = cv2.cvtColor(g2, cv2.COLOR_GRAY2BGR)
                    if args.png:
                        outp = os.path.join(outdir, f"{base}_{cls}_{n:06d}.png")
                        cv2.imwrite(outp, bgr_crop)  # PNG 無損，保留細裂紋/小亮點
                    else:
                        outp = os.path.join(outdir, f"{base}_{cls}_{n:06d}.jpg")
                        cv2.imwrite(outp, bgr_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    n += 1
            counts[f"{split}/{'solar_panel' if cls=='normal' else cls}"] = n

    # 記錄裁切參數，供 train_classifier / predict_submit 對齊
    os.makedirs(args.out, exist_ok=True)
    json.dump({"pad": args.pad, "modality": args.modality},
              open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"[{args.modality}] 裁切完成 → {args.out}(pad={args.pad})")
    for k, v in counts.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
