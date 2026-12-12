#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_val.py — 在 val 上跑「完整兩階段 pipeline」，用原始 Labelme GT 算逐類
P/R/F1，並掃描多個 conf 閾值，幫你用資料選出最佳 conf(而非用猜的)。

這是第一個接近官方指標的離線估分工具：
  * 以多邊形 IoU(門檻 --iou-thr，預設 0.5)做「同類別」貪婪比對。
  * 逐類(solar_panel / crack / hotspot)計 TP/FP/FN → P/R/F1。
  * 回報 macro-F1(各類平均)當選 conf 依據；官方定位分同樣涵蓋各類別。
注意：官方用的是 TIoU 與其官方比對規則，這裡是「多邊形 IoU」近似，用於「相對比較」
不同 conf/設定，數值本身不等於官方分數，但排序與趨勢有參考價值。

用法：
    python evaluate_val.py \
      --eo-weights runs/obb/.../EO_.../weights/best.pt --eo-images yolo_dataset_EO/images/val --eo-classifier clf_EO.pt \
      --ir-weights runs/obb/.../IR_.../weights/best.pt --ir-images yolo_dataset_IR/images/val --ir-classifier clf_IR.pt \
      --gt-src ~/work/solar_2026/9_16_train_set/train \
      --conf-list 0.15 0.25 0.35 0.45 0.55 --iou-thr 0.5
"""
import argparse, glob, json, os, collections
import numpy as np
import cv2


def poly_iou(a, b):
    """兩個多邊形(像素座標 list)之 IoU，以柵格化計算(無需 shapely)。"""
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    x0 = int(np.floor(min(a[:, 0].min(), b[:, 0].min())))
    y0 = int(np.floor(min(a[:, 1].min(), b[:, 1].min())))
    x1 = int(np.ceil(max(a[:, 0].max(), b[:, 0].max())))
    y1 = int(np.ceil(max(a[:, 1].max(), b[:, 1].max())))
    W = max(1, x1 - x0); H = max(1, y1 - y0)
    if W * H > 4_000_000:  # union bbox 太大就降採樣，控制成本
        s = (4_000_000 / (W * H)) ** 0.5
    else:
        s = 1.0
    ma = np.zeros((int(H * s) + 1, int(W * s) + 1), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [((a - [x0, y0]) * s).astype(np.int32)], 1)
    cv2.fillPoly(mb, [((b - [x0, y0]) * s).astype(np.int32)], 1)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return inter / union if union else 0.0


def match_and_score(preds_by_img, gts_by_img, classes, iou_thr=0.5):
    """preds/gts: {img_key: [(label, points), ...]}。逐類同類別貪婪比對。
    回傳 {class: {'P':..,'R':..,'F1':..,'tp':..,'fp':..,'fn':..}} 與 macro_f1。"""
    tp = collections.Counter(); fp = collections.Counter(); fn = collections.Counter()
    for key in gts_by_img.keys() | preds_by_img.keys():
        gts = gts_by_img.get(key, [])
        prs = preds_by_img.get(key, [])
        for cls in classes:
            g = [pts for lab, pts in gts if lab == cls]
            p = [pts for lab, pts in prs if lab == cls]
            used = [False] * len(g)
            for pp in p:
                best, bi = iou_thr, -1
                for i, gg in enumerate(g):
                    if used[i]:
                        continue
                    v = poly_iou(pp, gg)
                    if v >= best:
                        best, bi = v, i
                if bi >= 0:
                    used[bi] = True; tp[cls] += 1
                else:
                    fp[cls] += 1
            fn[cls] += used.count(False)
    out = {}
    f1s = []
    for cls in classes:
        P = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) else 0.0
        R = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) else 0.0
        F1 = 2 * P * R / (P + R) if (P + R) else 0.0
        out[cls] = dict(P=P, R=R, F1=F1, tp=tp[cls], fp=fp[cls], fn=fn[cls])
        f1s.append(F1)
    return out, (sum(f1s) / len(f1s) if f1s else 0.0)


def load_gt(gt_src, modality, stems):
    """讀原始 Labelme GT，回傳 {stem: [(label, points), ...]}(只留該 modality 存在的類別)。"""
    lbl_dir = os.path.join(gt_src, modality, "label")
    out = {}
    for stem in stems:
        jp = os.path.join(lbl_dir, stem + ".json")
        if not os.path.exists(jp):
            out[stem] = []; continue
        d = json.load(open(jp, encoding="utf-8"))
        out[stem] = [(s.get("label", ""), s["points"]) for s in d.get("shapes", [])]
    return out


def run_pipeline(weights, images, imgsz, conf, iou, max_det, classifier):
    """回傳 {stem: [(label, points), ...]}(預測)。"""
    import predict_submit as PS
    from ultralytics import YOLO
    import torch
    model = YOLO(weights)
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        paths += glob.glob(os.path.join(images, ext))
    paths = sorted(set(paths))
    out = {}
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        with torch.no_grad():
            r = model.predict(source=p, imgsz=imgsz, conf=conf, iou=iou,
                              max_det=max_det, verbose=False)[0]
        polys = PS.obb_result_to_polygons(r)
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        objs = PS.image_predictions(rgb, polys, classifier, None)
        out[stem] = [(o["label"], o["points"]) for o in objs]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo-weights"); ap.add_argument("--eo-images"); ap.add_argument("--eo-classifier")
    ap.add_argument("--ir-weights"); ap.add_argument("--ir-images"); ap.add_argument("--ir-classifier")
    ap.add_argument("--eo-imgsz", type=int, default=1536)  # EO 訓練用 1536
    ap.add_argument("--ir-imgsz", type=int, default=640)
    ap.add_argument("--gt-src", required=True, help="原始 train 資料夾(取 val 影像對應的 GT)")
    ap.add_argument("--conf-list", type=float, nargs="+", default=[0.15, 0.25, 0.35, 0.45, 0.55])
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--eo-anomaly-threshold", type=float, default=0.5)
    ap.add_argument("--ir-anomaly-threshold", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.5, help="偵測 NMS IoU")
    ap.add_argument("--max-det", type=int, default=300)
    args = ap.parse_args()

    import predict_submit as PS
    eo_clf = PS.Classifier(args.eo_classifier, anomaly_threshold=args.eo_anomaly_threshold) if args.eo_classifier else None
    ir_clf = PS.Classifier(args.ir_classifier, anomaly_threshold=args.ir_anomaly_threshold) if args.ir_classifier else None

    def stems_of(d):
        s = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
            s += [os.path.splitext(os.path.basename(x))[0] for x in glob.glob(os.path.join(d, ext))]
        return sorted(set(s))

    eo_gt = ir_gt = None
    if args.eo_images:
        eo_gt = load_gt(args.gt_src, "EO", stems_of(args.eo_images))
    if args.ir_images:
        ir_gt = load_gt(args.gt_src, "IR", stems_of(args.ir_images))

    print(f"{'conf':>6} | {'类別':<12} {'P':>6} {'R':>6} {'F1':>6}   macroF1")
    print("-" * 60)
    best = (-1, None)
    for conf in args.conf_list:
        rows = []
        macro_all = []
        if args.eo_weights and args.eo_images:
            pr = run_pipeline(args.eo_weights, args.eo_images, args.eo_imgsz, conf,
                              args.iou, args.max_det, eo_clf)
            sc, mf = match_and_score(pr, eo_gt, ["solar_panel", "crack"], args.iou_thr)
            rows.append(("EO", sc)); macro_all.append(mf)
        if args.ir_weights and args.ir_images:
            pr = run_pipeline(args.ir_weights, args.ir_images, args.ir_imgsz, conf,
                              args.iou, args.max_det, ir_clf)
            sc, mf = match_and_score(pr, ir_gt, ["solar_panel", "hotspot"], args.iou_thr)
            rows.append(("IR", sc)); macro_all.append(mf)
        macro = sum(macro_all) / len(macro_all) if macro_all else 0.0
        for tag, sc in rows:
            for cls, m in sc.items():
                print(f"{conf:>6.2f} | {tag}:{cls:<9} {m['P']:>6.3f} {m['R']:>6.3f} {m['F1']:>6.3f}")
        print(f"{conf:>6.2f} | {'>>> macro-F1':<12} {'':>6} {'':>6} {'':>6}   {macro:.4f}")
        print("-" * 60)
        if macro > best[0]:
            best = (macro, conf)
    print(f"\n建議 conf = {best[1]}(macro-F1={best[0]:.4f})")


if __name__ == "__main__":
    main()
