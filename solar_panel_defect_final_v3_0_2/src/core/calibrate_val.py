#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibrate_val.py — 在「自然分佈 val」上掃描異常機率門檻，選最佳 EO/IR anomaly threshold。

v0.8 關鍵：build_crops.py 已修成「val 不下採樣正常板」，所以 val 現在是自然分佈，
在它上面選門檻才不會失真。本工具只跑一次 audit 推論，之後各門檻離線計算(不重跑 GPU)。

對每個門檻：把 anomaly_prob>=門檻 的框判為異常，其餘 solar_panel，再與 GT 多邊形
以 IoU 比對算逐類 P/R/F1。分別為 EO(crack)、IR(hotspot)掃描，回報各自最佳門檻。

用法：
  python calibrate_val.py \
    --eo-weights runs/obb/.../EO_.../weights/best.pt --eo-images yolo_dataset_EO/images/val --eo-classifier clf_EO.pt --eo-imgsz 1536 \
    --ir-weights runs/obb/.../IR_.../weights/best.pt --ir-images yolo_dataset_IR/images/val --ir-classifier clf_IR.pt --ir-imgsz 640 \
    --gt-src ~/work/solar_2026/9_16_train_set/train \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 --conf 0.55
"""
import argparse, os
import predict_submit as PS
import evaluate_val as EV


def boxes_to_preds(boxes, modality, threshold, min_lc=0.0):
    """把 audit boxes 依門檻轉成 {stem: [(label, polygon)]}。
    min_lc>0 時(僅 IR hotspot)：local_contrast 低於 min_lc 的異常判回正常。"""
    out = {}
    for b in boxes:
        if b["modality"] != modality:
            continue
        label = b["anomaly_label"] if b["anomaly_prob"] >= threshold else "solar_panel"
        if (label == "hotspot" and modality == "IR" and min_lc > 0
                and b.get("local_contrast", 999) < min_lc):
            label = "solar_panel"
        out.setdefault(b["image_id"], []).append((label, b["polygon"]))
    return out


def sweep(tag, modality, weights, images, imgsz, classifier, gt_src,
          thresholds, conf, iou, max_det, iou_thr, lc_list=None,
          sim_colormap=None, clf_grayscale=False, det_grayscale=False):
    anom = "crack" if modality == "RGB" else "hotspot"
    # deployment-matched 校準：val 灰階可模擬 test 色彩域(sim_colormap)+ det/clf 灰階
    stems, boxes = PS.infer_audit(weights, images, imgsz, conf, iou, max_det,
                                  modality, classifier, clip=True,
                                  det_grayscale=det_grayscale,
                                  clf_grayscale=clf_grayscale, sim_colormap=sim_colormap)
    gt_mod = "EO" if modality == "RGB" else "IR"
    gts = EV.load_gt(gt_src, gt_mod, stems)

    print(f"\n===== {tag}({anom}) 門檻掃描(自然分佈 val) =====")
    lcs = lc_list if (modality == "IR" and lc_list) else [0.0]
    if len(lcs) > 1:
        print(f"{'prob':>5} {'min_lc':>6} | {'P':>6} {'R':>6} {'F1':>6} | 異常框數")
    else:
        print(f"{'th':>5} | {'P':>6} {'R':>6} {'F1':>6} | 預測異常框數")
    best = (-1, None, None)
    for th in thresholds:
        for lc in lcs:
            preds = boxes_to_preds(boxes, modality, th, min_lc=lc)
            sc, _ = EV.match_and_score(preds, gts, ["solar_panel", anom], iou_thr)
            m = sc[anom]
            n_pred = sum(1 for objs in preds.values() for lab, _ in objs if lab == anom)
            if len(lcs) > 1:
                print(f"{th:>5.2f} {lc:>6.1f} | {m['P']:>6.3f} {m['R']:>6.3f} {m['F1']:>6.3f} | {n_pred}")
            else:
                print(f"{th:>5.2f} | {m['P']:>6.3f} {m['R']:>6.3f} {m['F1']:>6.3f} | {n_pred}")
            if m["F1"] > best[0]:
                best = (m["F1"], th, lc)
    print(f"  → {tag} 建議：prob={best[1]} min_local_contrast={best[2]}(F1={best[0]:.3f})")
    return {"prob_threshold": best[1],
            "min_local_contrast": best[2] if best[2] else 0.0,
            "f1": round(best[0], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo-weights"); ap.add_argument("--eo-images"); ap.add_argument("--eo-classifier")
    ap.add_argument("--ir-weights"); ap.add_argument("--ir-images"); ap.add_argument("--ir-classifier")
    ap.add_argument("--eo-imgsz", type=int, default=1536)
    ap.add_argument("--ir-imgsz", type=int, default=640)
    ap.add_argument("--gt-src", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument("--conf", type=float, default=0.55)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--lc-list", type=float, nargs="+", default=None,
                    help="IR hotspot 的 local_contrast 門檻掃描值(2D)，如 0 10 20 30 40")
    ap.add_argument("--simulate-colormap", default=None,
                    choices=["INFERNO", "MAGMA", "HOT", "JET", "TURBO"],
                    help="把 val 灰階套此 colormap 再處理，模擬 test 色彩域(deployment-matched 校準)")
    ap.add_argument("--ir-detector-grayscale", action="store_true",
                    help="IR 校準時 detector 也吃灰階(驗證 detector 漏檢是否為瓶頸)")
    ap.add_argument("--ir-classifier-grayscale", action="store_true",
                    help="IR 校準時 classifier 吃灰階(搭 --simulate-colormap 模擬 test B pipeline)")
    ap.add_argument("--out", default=None, help="把校準結果寫成 JSON(供 audit_to_submission 讀)")
    args = ap.parse_args()

    result = {}
    if args.eo_weights and args.eo_images and args.eo_classifier:
        clf = PS.Classifier(args.eo_classifier)
        result["EO"] = sweep("EO", "RGB", args.eo_weights, args.eo_images, args.eo_imgsz, clf,
                             args.gt_src, args.thresholds, args.conf, args.iou, args.max_det,
                             args.iou_thr)
    if args.ir_weights and args.ir_images and args.ir_classifier:
        clf = PS.Classifier(args.ir_classifier)
        result["IR"] = sweep("IR", "IR", args.ir_weights, args.ir_images, args.ir_imgsz, clf,
                             args.gt_src, args.thresholds, args.conf, args.iou, args.max_det,
                             args.iou_thr, lc_list=args.lc_list,
                             sim_colormap=args.simulate_colormap,
                             clf_grayscale=args.ir_classifier_grayscale,
                             det_grayscale=args.ir_detector_grayscale)
    if args.out:
        import json
        json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\n已寫出校準結果：{args.out}")


if __name__ == "__main__":
    main()
