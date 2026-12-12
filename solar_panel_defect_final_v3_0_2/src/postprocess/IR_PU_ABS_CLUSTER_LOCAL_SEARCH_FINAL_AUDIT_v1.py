#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
TEXT_FIELDS=("reason","root_cause")
def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def diff(a,b):
    rows=[]
    if set(a)!=set(b): raise RuntimeError("key set differs")
    for k in a:
        if len(a[k])!=len(b[k]): raise RuntimeError(f"object count differs {k}")
        for j,(x,y) in enumerate(zip(a[k],b[k])):
            if x==y: continue
            ax={q:v for q,v in x.items() if q not in {"label",*TEXT_FIELDS}}; ay={q:v for q,v in y.items() if q not in {"label",*TEXT_FIELDS}}
            rows.append((k,j,x.get("label"),y.get("label"),x.get("points")!=y.get("points"),"/IR/" not in k.replace("\\","/"),x.get("label")=="crack" or y.get("label")=="crack",ax!=ay))
    return rows
p=argparse.ArgumentParser(); p.add_argument("--champion",required=True); p.add_argument("--candidate",required=True); p.add_argument("--expect-swaps",type=int,required=True); a=p.parse_args()
base=read(a.champion); cand=read(a.candidate); d=diff(base,cand); t=Counter(f"{x[2]}->{x[3]}" for x in d)
if len(d)!=2*a.expect_swaps: raise RuntimeError(f"changed={len(d)} expected={2*a.expect_swaps}")
if t!=Counter({"solar_panel->hotspot":a.expect_swaps,"hotspot->solar_panel":a.expect_swaps}): raise RuntimeError(f"transitions={dict(t)}")
if any(x[4] or x[5] or x[6] or x[7] for x in d): raise RuntimeError("structural drift")
print("changed objects:",len(d)); print("transitions:",dict(t)); print("polygon/non-IR/crack/nonlabel drift: 0 / 0 / 0 / 0"); print("PASS_INDEPENDENT_LOCAL_SEARCH_FINAL_AUDIT")
