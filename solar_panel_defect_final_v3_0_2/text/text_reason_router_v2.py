#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rewrite anomaly text only, preserving all labels/polygons/order.

Default routing is intentionally conservative and uses only patterns supported
by the supplied training labels:
  * exactly two hotspot predictions in an IR image -> bypass/string medoid
  * otherwise -> hidden/electrical medoid
  * crack -> crack medoid

Optional EO-crack routing exists for future use, but is OFF by default because
current Public TIoU_crack is 0 and therefore current test crack predictions are
not yet trustworthy evidence for text routing. TEXT-v2 itself has not yet been
Public-validated; treat it as an A/B candidate, not a confirmed scoring fix.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os
from collections import Counter


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stem_from_key(k: str) -> str:
    name = k.rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0]


def centroid_norm(points, modality):
    if not points:
        return None
    w, h = (1920.0, 1080.0) if modality == "EO" else (640.0, 512.0)
    x = sum(float(p[0]) for p in points) / len(points) / w
    y = sum(float(p[1]) for p in points) / len(points) / h
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", default="submission_TEXT_v2.json")
    ap.add_argument("--field", choices=["reason", "root_cause"], default="root_cause",
                    help="Output text field. Default keeps the current golden leaderboard schema.")
    ap.add_argument("--use-eo-crack-routing", action="store_true",
                    help="Use normalized-position EO crack proximity as visible-breakage evidence. OFF by default.")
    ap.add_argument("--eo-crack-distance", type=float, default=0.08)
    args = ap.parse_args()

    src = json.load(open(args.submission, encoding="utf-8"))
    bank = json.load(open(args.bank, encoding="utf-8"))
    med = {
        "crack": bank["crack"]["medoid"],
        "hidden_electrical": bank["hotspot"]["categories"]["hidden_electrical"]["medoid"],
        "visible_breakage": bank["hotspot"]["categories"]["visible_breakage"]["medoid"],
        "bypass_string": bank["hotspot"]["categories"]["bypass_string"]["medoid"],
    }

    # Index EO cracks by scene for optional paired routing.
    eo_cracks = {}
    for key, objs in src.items():
        if "/EO/" not in key:
            continue
        stem = stem_from_key(key)
        arr = []
        for o in objs:
            if o.get("label") == "crack":
                c = centroid_norm(o.get("points", []), "EO")
                if c:
                    arr.append(c)
        eo_cracks[stem] = arr

    out = {}
    routing = Counter()
    changed_text = 0
    geometry_mismatch = 0
    anomaly_count = 0

    for key, objs in src.items():
        mod = "IR" if "/IR/" in key else "EO"
        stem = stem_from_key(key)
        n_hot = sum(1 for o in objs if o.get("label") == "hotspot") if mod == "IR" else 0
        out_objs = []
        for o in objs:
            no = dict(o)
            label = no.get("label")
            # Remove either legacy text field before writing the chosen field.
            old_text = no.pop("reason", None)
            if old_text is None:
                old_text = no.pop("root_cause", None)
            else:
                no.pop("root_cause", None)

            if label == "crack":
                anomaly_count += 1
                new_text = med["crack"]
                routing["crack_medoid"] += 1
                no[args.field] = new_text
                changed_text += int(new_text != (old_text or ""))
            elif label == "hotspot":
                anomaly_count += 1
                cat = "hidden_electrical"
                # Training labels show 30/32 instances in exactly-two-hotspot images are bypass/string.
                if n_hot == 2:
                    cat = "bypass_string"
                # Optional paired EO crack evidence: training visible-breakage reasons co-occur with EO crack ~99%.
                if args.use_eo_crack_routing:
                    c = centroid_norm(no.get("points", []), "IR")
                    if c and eo_cracks.get(stem):
                        dist = min(math.hypot(c[0]-e[0], c[1]-e[1]) for e in eo_cracks[stem])
                        if dist <= args.eo_crack_distance:
                            cat = "visible_breakage"
                if n_hot >= 3 and cat == "hidden_electrical":
                    routing["hotspot_ood_ge3_default_hidden"] += 1
                routing[f"hotspot_{cat}"] += 1
                new_text = med[cat]
                no[args.field] = new_text
                changed_text += int(new_text != (old_text or ""))
            # Normal: no text field.
            out_objs.append(no)
        out[key] = out_objs

    # Invariance checks.
    assert list(src.keys()) == list(out.keys())
    for k in src:
        assert len(src[k]) == len(out[k])
        for a, b in zip(src[k], out[k]):
            if a.get("label") != b.get("label") or a.get("points") != b.get("points"):
                geometry_mismatch += 1
    if geometry_mismatch:
        raise RuntimeError(f"Invariance failure: {geometry_mismatch} objects changed label/points")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

    audit_path = args.out.rsplit(".json", 1)[0] + "_audit.txt"
    with open(audit_path, "w", encoding="utf-8") as f:
        f.write("TEXT v2 training-grounded routing audit\n\n")
        f.write(f"source={args.submission}\n")
        f.write(f"output={args.out}\n")
        f.write(f"field={args.field}\n")
        f.write(f"use_eo_crack_routing={args.use_eo_crack_routing}\n")
        f.write(f"images={len(src)}\n")
        f.write(f"objects={sum(map(len, src.values()))}\n")
        f.write(f"anomaly_objects={anomaly_count}\n")
        f.write(f"changed_text_objects={changed_text}\n")
        for k, v in sorted(routing.items()):
            f.write(f"{k}={v}\n")
        f.write("label_or_points_changed=0\n")
        f.write(f"source_sha256={sha256(args.submission)}\n")
        f.write(f"output_sha256={sha256(args.out)}\n")

    print(f"Wrote {args.out}")
    print(f"Wrote {audit_path}")
    print(f"Anomalies: {anomaly_count}; text changed: {changed_text}")
    print("Routing:")
    for k, v in sorted(routing.items()):
        print(f"  {k}: {v}")
    print("PASS: labels, polygons, object counts and ordering preserved")

if __name__ == "__main__":
    main()
