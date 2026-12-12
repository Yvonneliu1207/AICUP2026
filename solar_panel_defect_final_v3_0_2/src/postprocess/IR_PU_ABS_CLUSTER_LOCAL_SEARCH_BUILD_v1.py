#!/usr/bin/env python3
from __future__ import annotations
import argparse, copy, hashlib, json, math, platform, subprocess, sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import numpy as np
import pandas as pd

VERSION = "1.0.0"
STAGE = "IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1"
EXPECTED_GOLDEN_SHA = "3c782dbf917d4fd444d8017676e40f3433baf8ce6ec1bf20681e1504afde11a5"
EXPECTED_FULL701_SHA = "cf758b7e12ce93524851387ad43c5db5edb8455c91a6e66b60ec98067619b926"
EXPECTED_CHAMPION_SHA = "45658c1a803bde4c5929cff9ae55134ac094115ef0a98fbe1fc8ca512ddd78c1"
EXPECTED_ABS20_SHA = "2cba276dff4e2e3ed6f81f2a8d3a43cd9145d7b3b55048aa43cec9b8d7eddc10"
TEXT_FIELDS = ("reason", "root_cause")
CANDIDATES = [
    ("A", 25, "SUBMISSION_A_CHAMPION_ABS25_K1004_READY.json"),
    ("B", 15, "SUBMISSION_B_CHAMPION_ABS15_K1004_READY.json"),
    ("C", 18, "SUBMISSION_C_CHAMPION_ABS18_K1004_READY.json"),
    ("D", 22, "SUBMISSION_D_CHAMPION_ABS22_K1004_READY.json"),
    ("E", 27, "SUBMISSION_E_CHAMPION_ABS27_K1004_READY.json"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsafe(x: Any) -> Any:
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating):
        v = float(x); return None if not math.isfinite(v) else v
    if isinstance(x, np.ndarray): return [jsafe(v) for v in x.tolist()]
    if isinstance(x, dict): return {str(k): jsafe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsafe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def write_json(path: Path, obj: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = jsafe(obj)
    if compact:
        path.write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    else:
        path.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def submission_counts(d: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, int]:
    c = Counter(); n = 0; ir_panels = 0; missing_reason = 0
    for key, objs in d.items():
        n += len(objs)
        for o in objs:
            lab = str(o.get("label", "")); c[lab] += 1
            if "/IR/" in str(key).replace("\\", "/") and lab in {"hotspot", "solar_panel"}: ir_panels += 1
            if lab in {"hotspot", "crack"}:
                r = o.get("reason")
                if not isinstance(r, str) or not r.strip(): missing_reason += 1
    return {"images":len(d),"objects":n,"hotspot":int(c["hotspot"]),"solar_panel":int(c["solar_panel"]),"crack":int(c["crack"]),"ir_panels":ir_panels,"missing_anomaly_reason":missing_reason}


def compare_objects(base: Mapping[str, Sequence[Mapping[str, Any]]], other: Mapping[str, Sequence[Mapping[str, Any]]]) -> pd.DataFrame:
    if set(base) != set(other): raise RuntimeError("image-key set differs")
    rows: List[Dict[str, Any]] = []
    for key in base:
        aobjs, bobjs = base[key], other[key]
        if len(aobjs) != len(bobjs): raise RuntimeError(f"object count differs for {key}")
        for j, (a, b) in enumerate(zip(aobjs, bobjs)):
            if a == b: continue
            aa = {k:v for k,v in a.items() if k not in {"label", *TEXT_FIELDS}}
            bb = {k:v for k,v in b.items() if k not in {"label", *TEXT_FIELDS}}
            rows.append({
                "base_key":str(key),"base_obj_index":int(j),
                "before_label":str(a.get("label")),"after_label":str(b.get("label")),
                "transition":f"{a.get('label')}->{b.get('label')}",
                "polygon_drift":bool(a.get("points") != b.get("points")),
                "non_ir":bool("/IR/" not in str(key).replace("\\", "/")),
                "crack_involved":bool(a.get("label") == "crack" or b.get("label") == "crack"),
                "non_label_text_drift":bool(aa != bb),
            })
    return pd.DataFrame(rows)


def resolve_col(df: pd.DataFrame, exact: Sequence[str], contains: Sequence[str], name: str) -> str:
    for c in exact:
        if c in df.columns: return c
    cand=[]
    for c in df.columns:
        lc=c.lower()
        if all(tok in lc for tok in contains): cand.append(c)
    if len(cand)==1: return cand[0]
    raise RuntimeError(f"cannot resolve {name}; candidates={cand}; columns={list(df.columns)}")


def resolve_score_col(df: pd.DataFrame, requested: str) -> str:
    if requested != "auto":
        if requested not in df.columns: raise RuntimeError(f"requested score column {requested!r} not found")
        return requested
    for c in ["score_ablation","score","model_score","score_model","pu_score","score_pu","hotspot_score","pred_score","prob","probability"]:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().mean() > .99: return c
    blocked=("iou","margin","rank","fold","source_row","obj_index","index")
    cand=[]
    for c in df.columns:
        lc=c.lower()
        if "score" in lc and not any(x in lc for x in blocked):
            if pd.to_numeric(df[c], errors="coerce").notna().mean() > .99: cand.append(c)
    if len(cand)==1: return cand[0]
    raise RuntimeError(f"cannot resolve unique model score; candidates={cand}; columns={list(df.columns)}")


def attach_scores(diff: pd.DataFrame, cw: pd.DataFrame, requested_score: str) -> Tuple[pd.DataFrame, Dict[str,str]]:
    key_col=resolve_col(cw,["base_key","image_key","key"],["image","key"],"crosswalk image key")
    idx_col=resolve_col(cw,["base_obj_index","obj_index"],["obj","index"],"crosswalk object index")
    score_col=resolve_score_col(cw,requested_score)
    z=cw.copy(); z[key_col]=z[key_col].astype(str); z[idx_col]=pd.to_numeric(z[idx_col],errors="raise").astype(int); z[score_col]=pd.to_numeric(z[score_col],errors="coerce")
    if z.duplicated([key_col,idx_col]).any(): raise RuntimeError("crosswalk target key not unique")
    q=diff.merge(z[[key_col,idx_col,score_col]],left_on=["base_key","base_obj_index"],right_on=[key_col,idx_col],how="left",validate="one_to_one")
    if q[score_col].isna().any():
        bad=q[q[score_col].isna()][["base_key","base_obj_index","transition"]].head(20)
        raise RuntimeError(f"Full701 changed targets missing model score; sample={bad.to_dict('records')}")
    q=q.drop(columns=[c for c in (key_col,idx_col) if c not in {"base_key","base_obj_index"}]).rename(columns={score_col:"model_score"})
    return q,{"key_col":key_col,"idx_col":idx_col,"score_col":score_col}


def check_full701_source(golden: Dict[str,Any], full: Dict[str,Any]) -> pd.DataFrame:
    if submission_counts(golden)!=submission_counts(full): raise RuntimeError("Full701 counts differ from Golden K1000")
    d=compare_objects(golden,full)
    if len(d)!=1402: raise RuntimeError(f"Full701 changed objects={len(d)} expected=1402")
    t=Counter(d["transition"].astype(str)); exp=Counter({"solar_panel->hotspot":701,"hotspot->solar_panel":701})
    if t!=exp: raise RuntimeError(f"Full701 transition contract failed: {dict(t)}")
    for c in ["polygon_drift","non_ir","crack_involved","non_label_text_drift"]:
        if d[c].any(): raise RuntimeError(f"Full701 structural drift in {c}")
    return d


def check_k1004(name: str, d: Dict[str,Any]) -> Dict[str,int]:
    c=submission_counts(d)
    exp={"images":1392,"objects":65183,"hotspot":1004,"solar_panel":64126,"crack":53,"ir_panels":28125,"missing_anomaly_reason":0}
    if c!=exp: raise RuntimeError(f"{name} count drift: {c} != {exp}")
    return c


def rank_pool(scored: pd.DataFrame, champion: Dict[str,Any]) -> Tuple[pd.DataFrame,pd.DataFrame,Dict[str,int]]:
    add=scored[scored["transition"].eq("solar_panel->hotspot")].copy(); rem=scored[scored["transition"].eq("hotspot->solar_panel")].copy()
    def cur(r): return str(champion[str(r.base_key)][int(r.base_obj_index)].get("label"))
    add["current_base_label"]=[cur(r) for r in add.itertuples(index=False)]; rem["current_base_label"]=[cur(r) for r in rem.itertuples(index=False)]
    add=add[add["current_base_label"].eq("solar_panel")].copy(); rem=rem[rem["current_base_label"].eq("hotspot")].copy()
    add=add.sort_values(["model_score","base_key","base_obj_index"],ascending=[False,True,True],kind="stable").reset_index(drop=True)
    rem=rem.sort_values(["model_score","base_key","base_obj_index"],ascending=[True,True,True],kind="stable").reset_index(drop=True)
    return add,rem,{"eligible_add":len(add),"eligible_remove":len(rem)}


def select_n(add: pd.DataFrame, rem: pd.DataFrame, n: int) -> Tuple[pd.DataFrame,Dict[str,Any]]:
    if n<=0 or n>=min(len(add),len(rem)): raise RuntimeError(f"invalid swaps={n}")
    ac=float(add.iloc[n-1]["model_score"]); an=float(add.iloc[n]["model_score"]); rc=float(rem.iloc[n-1]["model_score"]); rn=float(rem.iloc[n]["model_score"])
    if ac==an: raise RuntimeError(f"ADD cutoff tied at rank {n}: {ac}")
    if rc==rn: raise RuntimeError(f"REMOVE cutoff tied at rank {n}: {rc}")
    sa=add.head(n).copy(); sr=rem.head(n).copy(); sa["action"]="ADD"; sr["action"]="REMOVE"; sa["selection_rank"]=np.arange(1,n+1); sr["selection_rank"]=np.arange(1,n+1)
    sel=pd.concat([sa,sr],ignore_index=True).sort_values(["action","selection_rank"],kind="stable").reset_index(drop=True)
    meta={"swaps":n,"add_cutoff_score":ac,"add_next_score":an,"remove_cutoff_score":rc,"remove_next_score":rn,"selected_min_add_score":float(sa["model_score"].min()),"selected_max_remove_score":float(sr["model_score"].max()),"selected_score_separation":float(sa["model_score"].min()-sr["model_score"].max()),"add_cutoff_tied":False,"remove_cutoff_tied":False}
    return sel,meta


def apply_selected(champion: Dict[str,Any], full701: Dict[str,Any], sel: pd.DataFrame) -> Dict[str,Any]:
    cand=copy.deepcopy(champion)
    for r in sel.itertuples(index=False):
        key=str(r.base_key); j=int(r.base_obj_index); before=cand[key][j]
        exp="solar_panel" if str(r.action)=="ADD" else "hotspot"
        if str(before.get("label"))!=exp: raise RuntimeError(f"selected {r.action} incompatible with champion: {key}[{j}]")
        src=full701[key][j]
        aa={k:v for k,v in before.items() if k not in {"label",*TEXT_FIELDS}}; bb={k:v for k,v in src.items() if k not in {"label",*TEXT_FIELDS}}
        if aa!=bb: raise RuntimeError(f"structure differs from Full701 at {key}[{j}]")
        cand[key][j]=copy.deepcopy(src)
    return cand


def target_set(df: pd.DataFrame) -> set[Tuple[str,int]]:
    return set(zip(df["base_key"].astype(str),pd.to_numeric(df["base_obj_index"],errors="raise").astype(int)))


def structural_check(base: Dict[str,Any], cand: Dict[str,Any], expect_changed: int, label: str) -> pd.DataFrame:
    d=compare_objects(base,cand)
    if len(d)!=expect_changed: raise RuntimeError(f"{label}: changed={len(d)} expected={expect_changed}")
    for c in ["polygon_drift","non_ir","crack_involved","non_label_text_drift"]:
        if d[c].any(): raise RuntimeError(f"{label}: structural drift in {c}")
    return d


def run_checker(checker: Path|None,test_images: Path|None,candidate: Path) -> Dict[str,Any]:
    out={"requested":False,"exit_code":None,"stdout":"","stderr":""}
    if checker is None and test_images is None: return out
    if checker is None or test_images is None: raise RuntimeError("--checker and --test-images must be together")
    cmd=[sys.executable,str(checker),"--check",str(candidate),"--test-images",str(test_images)]
    proc=subprocess.run(cmd,text=True,capture_output=True); out.update({"requested":True,"exit_code":proc.returncode,"stdout":proc.stdout,"stderr":proc.stderr,"cmd":cmd})
    print(proc.stdout,end="");
    if proc.stderr: print(proc.stderr,end="",file=sys.stderr)
    if proc.returncode!=0:
        candidate.unlink(missing_ok=True); raise RuntimeError(f"official checker failed: {candidate}")
    return out


def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--golden-json",type=Path,required=True); ap.add_argument("--full701-json",type=Path,required=True); ap.add_argument("--champion-json",type=Path,required=True); ap.add_argument("--abs20-json",type=Path,required=True); ap.add_argument("--crosswalk-csv",type=Path,required=True); ap.add_argument("--out-dir",type=Path,required=True)
    ap.add_argument("--expect-golden-sha256",default=EXPECTED_GOLDEN_SHA); ap.add_argument("--expect-full701-sha256",default=EXPECTED_FULL701_SHA); ap.add_argument("--expect-champion-sha256",default=EXPECTED_CHAMPION_SHA); ap.add_argument("--expect-abs20-sha256",default=EXPECTED_ABS20_SHA); ap.add_argument("--score-col",default="auto"); ap.add_argument("--checker",type=Path); ap.add_argument("--test-images",type=Path); ap.add_argument("--precheck",action="store_true"); ap.add_argument("--overwrite",action="store_true")
    args=ap.parse_args()
    for n in ("golden_json","full701_json","champion_json","abs20_json","crosswalk_csv","out_dir"): setattr(args,n,getattr(args,n).resolve())
    if args.checker: args.checker=args.checker.resolve()
    if args.test_images: args.test_images=args.test_images.resolve()
    for p in (args.golden_json,args.full701_json,args.champion_json,args.abs20_json,args.crosswalk_csv):
        if not p.is_file(): raise FileNotFoundError(p)
    shas={"golden":sha256_file(args.golden_json),"full701":sha256_file(args.full701_json),"champion":sha256_file(args.champion_json),"abs20":sha256_file(args.abs20_json),"crosswalk":sha256_file(args.crosswalk_csv)}
    for k,exp in {"golden":args.expect_golden_sha256,"full701":args.expect_full701_sha256,"champion":args.expect_champion_sha256,"abs20":args.expect_abs20_sha256}.items():
        if shas[k]!=exp: raise RuntimeError(f"{k} SHA mismatch: {shas[k]} != {exp}")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    if any(args.out_dir.iterdir()) and not (args.precheck or args.overwrite): raise RuntimeError(f"out-dir non-empty: {args.out_dir}")

    golden=read_json(args.golden_json); full701=read_json(args.full701_json); champion=read_json(args.champion_json); abs20=read_json(args.abs20_json)
    expected_g={"images":1392,"objects":65183,"hotspot":1000,"solar_panel":64130,"crack":53,"ir_panels":28125,"missing_anomaly_reason":0}
    if submission_counts(golden)!=expected_g: raise RuntimeError("Golden count contract drift")
    champ_counts=check_k1004("champion",champion); abs20_counts=check_k1004("abs20",abs20)
    full_diff=check_full701_source(golden,full701)
    cw=pd.read_csv(args.crosswalk_csv); scored,resolved=attach_scores(full_diff,cw,args.score_col); add,rem,pool=rank_pool(scored,champion)

    top20,meta20=select_n(add,rem,20); rebuilt20=apply_selected(champion,full701,top20)
    if rebuilt20!=abs20:
        d=compare_objects(rebuilt20,abs20); raise RuntimeError(f"frozen ABS20 is not exact reconstructed Top20; diff={len(d)}")

    candidate_data=[]; selection_summary={}; top_sets={}
    for code,n,name in CANDIDATES:
        sel,meta=select_n(add,rem,n); cand=apply_selected(champion,full701,sel); counts=check_k1004(f"ABS{n}",cand)
        diff_champ=structural_check(champion,cand,2*n,f"champion->ABS{n}")
        if Counter(diff_champ["transition"].astype(str))!=Counter({"solar_panel->hotspot":n,"hotspot->solar_panel":n}): raise RuntimeError(f"ABS{n}: transition mismatch")
        if not target_set(diff_champ).issubset(target_set(full_diff)): raise RuntimeError(f"ABS{n}: not subset Full701")
        for r in diff_champ.itertuples(index=False):
            if cand[str(r.base_key)][int(r.base_obj_index)]!=full701[str(r.base_key)][int(r.base_obj_index)]: raise RuntimeError(f"ABS{n}: target state differs Full701")
        d20=compare_objects(abs20,cand); expected_delta=2*abs(n-20)
        if len(d20)!=expected_delta: raise RuntimeError(f"ABS20->ABS{n}: changed={len(d20)} expected={expected_delta}")
        for c in ["polygon_drift","non_ir","crack_involved","non_label_text_drift"]:
            if not d20.empty and d20[c].any(): raise RuntimeError(f"ABS20->ABS{n}: drift {c}")
        hot20={(k,j) for k,objs in abs20.items() for j,o in enumerate(objs) if o.get("label")=="hotspot"}; hotn={(k,j) for k,objs in cand.items() for j,o in enumerate(objs) if o.get("label")=="hotspot"}
        j20=len(hot20&hotn)/len(hot20|hotn)
        selection_summary[code]={"swaps":n,"filename":name,"selection":meta,"changed_vs_abs20":len(d20),"jaccard_vs_abs20":j20,"candidate_counts":counts}
        top_sets[n]=target_set(sel)
        candidate_data.append((code,n,name,sel,cand,d20))
        sel.to_csv(args.out_dir/f"ABS{n}_SELECTED.csv",index=False,float_format="%.12g")

    # nesting sanity around the local search ladder
    ns=sorted(top_sets)
    for a,b in zip(ns,ns[1:]):
        if not top_sets[a].issubset(top_sets[b]): raise RuntimeError(f"Top{a} is not nested in Top{b}")

    scored.sort_values(["transition","model_score"],ascending=[True,False],kind="stable").to_csv(args.out_dir/"FULL701_RANKED_CHANGESET.csv",index=False,float_format="%.12g")
    pre={"stage":STAGE,"version":VERSION,"purpose":"local bracketing around Public-best ABS20","automatic_upload":False,"inputs":{"sha256":shas,"crosswalk_rows":len(cw),"resolved_crosswalk_columns":resolved},"pool":pool,"abs20_exact_reconstruction":True,"abs20_selection":meta20,"candidates":selection_summary,"public_reference":{"ABS20_overall":0.7996040,"ABS20_TIoU_hotspot":0.44755,"ABS30_overall":0.7994650,"ABS30_TIoU_hotspot":0.44698}}
    write_json(args.out_dir/"PRECHECK.json",pre)
    print("="*128); print(f"{STAGE} v{VERSION}"); print("champion",champ_counts); print("ABS20",abs20_counts); print("crosswalk",{"rows":len(cw),**resolved}); print("pool",pool); print("ABS20 exact reconstruction",True)
    for code in selection_summary: print(code,selection_summary[code])
    print("PUBLIC: local-search diagnostic; manual upload only"); print("="*128)
    if args.precheck:
        print("PRECHECK ONLY: PASS"); print("PASS_PRECHECK_IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1"); return 0

    audits={}; outputs={}
    for code,n,name,sel,cand,d20 in candidate_data:
        p=args.out_dir/name; write_json(p,cand,compact=True); checker=run_checker(args.checker,args.test_images,p)
        dchamp=compare_objects(champion,cand)
        audit={"code":code,"swaps":n,"candidate":str(p),"sha256":sha256_file(p),"candidate_counts":submission_counts(cand),"changed_vs_abs20":len(d20),"changed_vs_original_champion":len(dchamp),"transitions_vs_original_champion":dict(Counter(dchamp["transition"].astype(str))),"polygon_drift":int(dchamp["polygon_drift"].sum()),"non_ir_drift":int(dchamp["non_ir"].sum()),"crack_drift":int(dchamp["crack_involved"].sum()),"selection":selection_summary[code]["selection"],"checker":checker,"public_authorized":False,"manual_upload_only":True}
        audits[code]=audit; outputs[name]={"path":str(p),"sha256":sha256_file(p)}
    write_json(args.out_dir/"AUDIT.json",{"stage":STAGE,"version":VERSION,"status":"PASS_LOCAL_SEARCH_BUILD","candidates":audits})
    plan={"public_best":{"name":"CHAMPION_ABS20_K1004","overall":0.7996040,"TIoU_hotspot":0.44755,"sha256":EXPECTED_ABS20_SHA},"upload_plan":{"first":"A_ABS25","if_A_gt_ABS20":["E_ABS27","D_ABS22"],"if_A_le_ABS20":{"second":"B_ABS15","if_B_gt_ABS20":"C_ABS18","if_B_le_ABS20":"D_ABS22"}},"note":"Upload at most three; all candidates are frozen outputs of one ranking policy."}
    write_json(args.out_dir/"NEXT_ROUND_DECISION.json",plan)
    manifest={"stage":STAGE,"version":VERSION,"python":sys.version,"platform":platform.platform(),"parameters":vars(args),"inputs":shas,"outputs":outputs}
    write_json(args.out_dir/"MANIFEST.json",manifest)
    print("\n"+"="*128); print("READOUT")
    for code,n,name,_,_,_ in candidate_data: print(f"{code} ABS{n}: {sha256_file(args.out_dir/name)}  {args.out_dir/name}")
    print("UPLOAD PLAN: #1 A_ABS25; then adaptive B/C/D/E per NEXT_ROUND_DECISION.json")
    print("MANUAL UPLOAD ONLY"); print("PASS_IR_PU_ABS_CLUSTER_LOCAL_SEARCH_BUILD_v1")
    return 0

if __name__=="__main__": raise SystemExit(main())
