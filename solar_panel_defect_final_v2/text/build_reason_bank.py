#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_reason_bank.py — 從訓練標註蒐集各異常類別的 reason 文字，建成檢索庫。

本 baseline(全 normal)還用不到；這是給「下一階段:多類別 + 檢索式根因」準備的。
用法：
    python build_reason_bank.py --src /path/to/train --out reason_bank.json

輸出 reason_bank.json：
    {
      "crack":   {"reasons": [...], "counts": {...}, "representative": "..."},
      "hotspot": {...}, ...
    }
representative = 目前用「出現最頻繁的句子」當語意代表。
之後可升級成：用官方 evaluation kit 指定的 BERTScore 模型算 embedding，
取每類別的 medoid(與同類其他句平均相似度最高者)當代表，BERTScore 會更高。
"""
import argparse, glob, json, os, collections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="train 資料夾")
    ap.add_argument("--out", default="reason_bank.json")
    args = ap.parse_args()

    per_class = collections.defaultdict(collections.Counter)
    for modality in ("EO", "IR"):
        for jp in glob.glob(os.path.join(args.src, modality, "label", "*.json")):
            d = json.load(open(jp, encoding="utf-8"))
            for s in d.get("shapes", []):
                lab = s.get("label", "")
                if lab == "solar_panel":
                    continue
                r = (s.get("reason", "") or "").strip()
                if r:
                    per_class[lab][r] += 1

    bank = {}
    for lab, counter in per_class.items():
        reasons = list(counter.keys())
        representative = counter.most_common(1)[0][0] if counter else ""
        bank[lab] = {
            "reasons": reasons,
            "counts": dict(counter),
            "representative": representative,
        }
        print(f"[{lab}] {len(reasons)} 種句子、共 {sum(counter.values())} 次；"
              f"代表句：{representative[:30]}...")

    json.dump(bank, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"已寫出 {args.out}")


if __name__ == "__main__":
    main()
