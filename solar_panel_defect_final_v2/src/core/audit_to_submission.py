#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_to_submission.py — 從 predict_submit.py --dump-audit 產生的 audit JSON，
離線生成 submission（不需重跑 YOLO）。可調異常門檻、或輸出 all-normal 診斷版。

輸出為「能通過官方 parser 的舊格式」：
  { "test/EO/image/test_001.jpg": [{"label": "solar_panel", "points": [...]},
                                    {"label": "crack", "points": [...], "<reason_field>": "..."}],
    "test/IR/image/test_002.jpg": [] }
類別名用 solar_panel / crack / hotspot（T1 驗證：parser 只接受這組；大寫會被退件）。

用法：
  # all-normal 診斷版(所有框都 solar_panel、無 root_cause)
  python audit_to_submission.py --audit audit.json --all-normal --out sub_allnormal.json

  # 指定門檻(EO=crack 門檻、IR=hotspot 門檻)
  python audit_to_submission.py --audit audit.json \
      --eo-threshold 0.5 --ir-threshold 0.9 \
      --reason-bank reason_bank.json --reason-field root_cause \
      --out sub_th_eo0.5_ir0.9.json

  # 一次掃多個 IR 門檻(各出一檔)
  python audit_to_submission.py --audit audit.json --reason-bank reason_bank.json \
      --sweep-ir 0.5 0.7 0.9 0.95 --eo-threshold 0.5 --out-prefix sub_ir
"""
import argparse, json, os

MOD_PREFIX = {"RGB": "test/EO/image/", "IR": "test/IR/image/"}


def load_reason_bank(path):
    if not path or not os.path.exists(path):
        return {}
    bank = json.load(open(path, encoding="utf-8"))
    rep = {}
    for lab, entry in bank.items():
        if isinstance(entry, dict):
            rep[lab] = entry.get("representative", "") or ""
    return rep


def build(audit, eo_th, ir_th, all_normal, reason_rep, reason_field,
          min_local_contrast=0.0):
    images = audit["images"]
    boxes = audit["boxes"]

    # 先準備每張影像的 key、空陣列
    sub = {}
    for mod, stems in images.items():
        pref = MOD_PREFIX.get(mod, f"test/{mod}/image/")
        for stem in stems:
            sub[pref + stem + ".jpg"] = []

    n_anom = 0
    for b in boxes:
        pref = MOD_PREFIX.get(b["modality"], f"test/{b['modality']}/image/")
        key = pref + b["image_id"] + ".jpg"
        if key not in sub:
            sub[key] = []
        if all_normal:
            label = "solar_panel"
        else:
            th = eo_th if b["modality"] == "RGB" else ir_th
            label = b["anomaly_label"] if b["anomaly_prob"] >= th else "solar_panel"
            # 相對熱度過濾：★只作用於 IR hotspot★(crack 是結構/紋理，非高亮區，不可套熱度 gate)
            if (label == "hotspot" and b.get("modality") == "IR"
                    and min_local_contrast > 0
                    and b.get("local_contrast", 999) < min_local_contrast):
                label = "solar_panel"
        obj = {"label": label, "points": b["polygon"]}
        if label in ("crack", "hotspot"):
            n_anom += 1
            r = reason_rep.get(label, "")
            if r:
                obj[reason_field] = r
        sub[key].append(obj)
    return sub, n_anom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--all-normal", action="store_true",
                    help="診斷版：所有框都標 solar_panel、不放 root_cause")
    ap.add_argument("--eo-threshold", type=float, default=0.5)
    ap.add_argument("--ir-threshold", type=float, default=0.9)
    ap.add_argument("--reason-bank", default=None)
    ap.add_argument("--min-local-contrast", type=float, default=0.0,
                    help="異常框的 local_contrast(P99-median)低於此值→判回正常，壓「整片暖」FP")
    ap.add_argument("--reason-field", default="root_cause",
                    choices=["root_cause", "reason"],
                    help="異常根因欄位名(T1 驗證 root_cause 與 reason 皆可被 parser 接受)")
    ap.add_argument("--calibration", default=None,
                    help="讀 calibrate_val 輸出的 JSON，自動套 EO/IR 的 prob 門檻與 IR min_local_contrast"
                         "(覆蓋 --eo-threshold/--ir-threshold/--min-local-contrast)")
    ap.add_argument("--out", default="submission.json")
    ap.add_argument("--sweep-ir", type=float, nargs="+", default=None,
                    help="一次掃多個 IR 門檻，各出一檔(搭配 --out-prefix)")
    ap.add_argument("--out-prefix", default="sub_ir")
    args = ap.parse_args()

    audit = json.load(open(args.audit, encoding="utf-8"))
    reason_rep = load_reason_bank(args.reason_bank)

    # 讀 calibrate_val 輸出的校準 JSON(自動套門檻，免人工抄)
    if args.calibration:
        cal = json.load(open(args.calibration, encoding="utf-8"))
        if "EO" in cal:
            args.eo_threshold = cal["EO"].get("prob_threshold", args.eo_threshold)
        if "IR" in cal:
            args.ir_threshold = cal["IR"].get("prob_threshold", args.ir_threshold)
            args.min_local_contrast = cal["IR"].get("min_local_contrast", args.min_local_contrast)
        print(f"套用校準：EO_th={args.eo_threshold} IR_th={args.ir_threshold} "
              f"min_local_contrast={args.min_local_contrast}")

    def write(sub, n_anom, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sub, f, ensure_ascii=False)
        n_obj = sum(len(v) for v in sub.values())
        print(f"  已寫出 {path}：{len(sub)} 影像、{n_obj} 物件(異常 {n_anom})")

    if args.sweep_ir:
        for th in args.sweep_ir:
            sub, na = build(audit, args.eo_threshold, th, False, reason_rep, args.reason_field, args.min_local_contrast)
            write(sub, na, f"{args.out_prefix}{th}.json")
        return

    sub, na = build(audit, args.eo_threshold, args.ir_threshold,
                    args.all_normal, reason_rep, args.reason_field, args.min_local_contrast)
    write(sub, na, args.out)
    if args.all_normal:
        print("  (all-normal 診斷版：用來判斷異常類別目前是加分還是扣分)")


if __name__ == "__main__":
    main()
