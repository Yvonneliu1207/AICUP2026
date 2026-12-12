#!/usr/bin/env python3
import importlib.util, tempfile
from pathlib import Path
import pandas as pd
P=Path(__file__).with_name("IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1.py")
spec=importlib.util.spec_from_file_location("m",P); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
# Production-shaped ranking test: 701 ADD + 701 REMOVE with real crosswalk aliases.
rows=[]
for i in range(701):
    rows.append({"base_key":f"test/IR/image/test_{i:03d}.jpg","base_obj_index":0,"transition":"solar_panel->hotspot","polygon_drift":False,"non_ir":False,"crack_involved":False,"non_label_text_drift":False})
    rows.append({"base_key":f"test/IR/image/test_{i:03d}.jpg","base_obj_index":1,"transition":"hotspot->solar_panel","polygon_drift":False,"non_ir":False,"crack_involved":False,"non_label_text_drift":False})
d=pd.DataFrame(rows)
cw=pd.DataFrame({"image_key":[r["base_key"] for r in rows],"obj_index":[r["base_obj_index"] for r in rows],"score_ablation":[1-i/1000 if r["transition"]=="solar_panel->hotspot" else i/1000 for i,r in enumerate(rows)]})
q,res=m.attach_scores(d,cw,"auto")
assert res["key_col"]=="image_key" and res["idx_col"]=="obj_index" and res["score_col"]=="score_ablation"
# Dummy champion labels to exercise deterministic selection.
champ={}
for r in rows:
    champ.setdefault(r["base_key"],[{"label":"solar_panel"},{"label":"hotspot"}])
add,rem,meta=m.rank_pool(q,champ)
for n in [15,18,20,22,25,27]:
    s,x=m.select_n(add,rem,n); assert len(s)==2*n and x["add_cutoff_tied"] is False and x["remove_cutoff_tied"] is False
print("PASS_SYNTHETIC_IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1")
