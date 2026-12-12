#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a training-grounded reason bank for AI CUP solar defect TEXT scoring.

The bank preserves original organizer training reasons and adds simple semantic
categories + char-ngram TF-IDF medoids. It requires label JSON only.
"""
from __future__ import annotations
import argparse, collections, glob, json, os
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

VISIBLE_KEYS = (
    "模組板破", "模組板龜裂", "模組板裂", "模組板碎裂", "破裂處",
    "板破損", "板裂損", "破裂已影響", "破裂造成",
)
BYPASS_KEYS = ("旁路二極體", "整串", "該串", "單一電池串")


def hotspot_category(reason: str) -> str:
    # Visible breakage first: some crack-driven sentences also mention 電池串.
    if any(k in reason for k in VISIBLE_KEYS):
        return "visible_breakage"
    if any(k in reason for k in BYPASS_KEYS):
        return "bypass_string"
    return "hidden_electrical"


def weighted_medoid(counter: collections.Counter[str]) -> tuple[str, float]:
    texts = list(counter)
    if not texts:
        return "", 0.0
    if len(texts) == 1:
        return texts[0], 1.0
    X = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(texts)
    S = cosine_similarity(X)
    w = np.asarray([counter[t] for t in texts], dtype=float)
    score = (S * w[None, :]).sum(axis=1) / max(w.sum(), 1.0)
    i = int(np.argmax(score))
    return texts[i], float(score[i])


def read_labels(label_dir: Path, anomaly_label: str):
    per_reason = collections.Counter()
    by_file = {}
    for jp in sorted(label_dir.glob("*.json")):
        d = json.load(open(jp, encoding="utf-8"))
        arr = []
        for s in d.get("shapes", []):
            if s.get("label") != anomaly_label:
                continue
            r = str(s.get("reason") or "").strip()
            if r:
                per_reason[r] += 1
                arr.append(r)
        by_file[jp.name] = arr
    return per_reason, by_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo-label-dir", required=True)
    ap.add_argument("--ir-label-dir", required=True)
    ap.add_argument("--out", default="reason_bank_v2.json")
    args = ap.parse_args()

    eo_dir = Path(args.eo_label_dir)
    ir_dir = Path(args.ir_label_dir)
    crack_counter, eo_by_file = read_labels(eo_dir, "crack")
    hotspot_counter, ir_by_file = read_labels(ir_dir, "hotspot")

    hotspot_groups = collections.defaultdict(collections.Counter)
    for r, n in hotspot_counter.items():
        hotspot_groups[hotspot_category(r)][r] += n

    crack_medoid, crack_score = weighted_medoid(crack_counter)
    hotspot_all_medoid, hotspot_all_score = weighted_medoid(hotspot_counter)

    categories = {}
    for cat in ("hidden_electrical", "visible_breakage", "bypass_string"):
        c = hotspot_groups[cat]
        med, sc = weighted_medoid(c)
        categories[cat] = {
            "instances": int(sum(c.values())),
            "unique_reasons": len(c),
            "medoid": med,
            "medoid_char_tfidf_score": sc,
            "top_reasons": [
                {"reason": r, "count": int(n)} for r, n in c.most_common(12)
            ],
            "counts": dict(c),
        }

    # Training-grounded routing evidence.
    route = collections.Counter()
    pair = collections.Counter()
    for fname, reasons in ir_by_file.items():
        n_hot = len(reasons)
        eo_has_crack = bool(eo_by_file.get(fname, []))
        for r in reasons:
            cat = hotspot_category(r)
            route[(n_hot, cat)] += 1
            pair[(cat, eo_has_crack)] += 1

    total_hot = sum(hotspot_counter.values())
    bank = {
        "schema": "solar-text-bank-v2",
        "source": {
            "eo_label_dir": str(eo_dir),
            "ir_label_dir": str(ir_dir),
            "eo_json_files": len(list(eo_dir.glob("*.json"))),
            "ir_json_files": len(list(ir_dir.glob("*.json"))),
        },
        "crack": {
            "instances": int(sum(crack_counter.values())),
            "unique_reasons": len(crack_counter),
            "medoid": crack_medoid,
            "medoid_char_tfidf_score": crack_score,
            "top_reasons": [
                {"reason": r, "count": int(n)} for r, n in crack_counter.most_common(15)
            ],
            "counts": dict(crack_counter),
        },
        "hotspot": {
            "instances": int(total_hot),
            "unique_reasons": len(hotspot_counter),
            "all_medoid": hotspot_all_medoid,
            "all_medoid_char_tfidf_score": hotspot_all_score,
            "categories": categories,
            "routing_evidence": {
                "by_hotspot_count_and_category": {
                    f"n{n}:{cat}": int(v) for (n, cat), v in sorted(route.items())
                },
                "by_category_and_paired_eo_crack": {
                    f"{cat}:eo_crack_{str(flag).lower()}": int(v)
                    for (cat, flag), v in sorted(pair.items())
                },
                "conservative_rules": [
                    "IR image with exactly 2 predicted hotspots -> bypass_string candidate",
                    "IR image with 1 hotspot -> hidden_electrical candidate unless reliable paired EO crack evidence exists",
                    "IR image with >=3 predicted hotspots is out-of-distribution vs training; default to hidden_electrical and flag it",
                    "paired EO crack routing is optional because current Public TIoU_crack=0 makes test crack predictions unreliable",
                ],
            },
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
    print(f"Wrote {args.out}")
    print(f"crack: {sum(crack_counter.values())} instances / {len(crack_counter)} reasons")
    print(f"hotspot: {total_hot} instances / {len(hotspot_counter)} reasons")
    for cat, entry in categories.items():
        print(f"  {cat}: {entry['instances']} -> {entry['medoid']}")

if __name__ == "__main__":
    main()
