#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, pickle, hashlib, math
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from IR_TRAIN_PU_ANNOTATION_AUDIT_v1 import derive

STAGE='IR_PU_ABSOLUTE_CLUSTER_RANKER_v1'; VERSION='1.0.0'
BASE_FEATURES=['panel_cold_offset','panel_hot_tail','panel_hot_peak','panel_internal_contrast','row_cold_offset','adjacent_hot_count','row_hot_run_length','scene_cold_rank_pct']
OPTIONAL=['raw_std_norm','z_std','grad_q95','z_center_ring_delta','z_pos_frac_2','z_pos_energy','z_q95','z_q99']

def sha256_file(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def write_json(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def prepare(raw:pd.DataFrame,scale_floor:float):
    d=derive(raw,scale_floor)
    if 'raw_std' in d.columns: d['raw_std_norm']=pd.to_numeric(d.raw_std,errors='coerce')/d.agc_scale.clip(lower=scale_floor)
    return d

def feature_cols(d): return [c for c in BASE_FEATURES+OPTIONAL if c in d.columns]

def sample_weight(train:pd.DataFrame,pu_w:float):
    pos_scene=set(train.loc[train.y==1,'scene_id'].astype(str))
    w=np.ones(len(train),float)
    unl=(train.y.to_numpy(int)==0)&train.scene_id.astype(str).isin(pos_scene).to_numpy()
    w[unl]=pu_w
    return w

def make_model(C:float):
    return Pipeline([('scale',StandardScaler()),('lr',LogisticRegression(C=C,max_iter=2000,solver='lbfgs',class_weight='balanced'))])

def eval_metrics(df:pd.DataFrame,score:np.ndarray):
    z=df[['scene_id','y']].copy(); z['score']=score
    pos_scenes=set(z.loc[z.y==1,'scene_id'].astype(str))
    trusted=((z.y==1)|((z.y==0)&(~z.scene_id.astype(str).isin(pos_scenes))))
    yy=z.loc[trusted,'y'].to_numpy(int); ss=z.loc[trusted,'score'].to_numpy(float)
    auc=float(roc_auc_score(yy,ss)) if len(np.unique(yy))==2 else float('nan')
    ranks=[]; top3=[]
    for sc,g in z[z.scene_id.astype(str).isin(pos_scenes)].groupby('scene_id'):
        gg=g.sort_values('score',ascending=False).reset_index(drop=True); npos=int(gg.y.sum())
        pos_idx=np.where(gg.y.to_numpy(int)==1)[0]
        if len(pos_idx):
            pct=1.0-(pos_idx/(max(1,len(gg)-1)))
            ranks.extend(pct.tolist())
            if npos==1: top3.append(bool(pos_idx[0]<3))
    return {'trusted_auc':auc,'labeled_scene_rank_median':float(np.median(ranks)) if ranks else np.nan,'singleton_top3_recall':float(np.mean(top3)) if top3 else np.nan}

def composite(m):
    vals=[m['trusted_auc'],m['labeled_scene_rank_median'],m['singleton_top3_recall']]
    if not np.isfinite(vals).all(): return -1e9
    return .55*vals[0]+.25*vals[1]+.20*vals[2]

def topk_jaccard(a,b,k=1000):
    ia=set(np.argpartition(-a,min(k,len(a))-1)[:min(k,len(a))]); ib=set(np.argpartition(-b,min(k,len(b))-1)[:min(k,len(b))])
    return len(ia&ib)/max(1,len(ia|ib))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--features',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--scale-floor',type=float,default=1.0)
    ap.add_argument('--folds',type=int,default=5)
    ap.add_argument('--seed',type=int,default=9401)
    ap.add_argument('--pu-weights',default='0,0.05,0.10,0.25')
    ap.add_argument('--Cs',default='0.03,0.1,0.3')
    ap.add_argument('--authorize-retrain',action='store_true')
    ap.add_argument('--precheck',action='store_true')
    args=ap.parse_args()
    if not args.features.is_file(): raise FileNotFoundError(args.features)
    raw=pd.read_csv(args.features)
    req=['split','panel_id','scene_id','image_path','points_json','y','raw_q10','raw_q50','raw_q90']
    miss=[c for c in req if c not in raw.columns]
    if miss: raise RuntimeError(f'missing columns {miss}')
    tr=raw[raw.split.astype(str).str.lower()=='train'].copy(); te=raw[raw.split.astype(str).str.lower()=='test'].copy()
    tr['y']=pd.to_numeric(tr.y,errors='coerce'); te['y']=np.nan
    if tr.y.isna().any() or len(tr)!=26664 or int(tr.y.sum())!=444: raise RuntimeError(f'Train contract failed rows={len(tr)} pos={tr.y.sum()} missing={tr.y.isna().sum()}')
    if len(te)!=28195: raise RuntimeError(f'Test contract failed rows={len(te)}')
    tr['y']=tr.y.astype(int)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    pre={'stage':STAGE,'version':VERSION,'features':str(args.features),'features_sha256':sha256_file(args.features),'counts':{'train':len(tr),'train_pos':int(tr.y.sum()),'test':len(te),'train_scenes':int(tr.scene_id.nunique()),'test_scenes':int(te.scene_id.nunique())},'preregistered_gates':{'converges':True,'trusted_auc_ge':0.75,'labeled_scene_rank_median_ge':0.70,'test_spearman_ge':0.95,'test_top1000_jaccard_ge':0.75,'score_domain_auc_directionfree_le':0.80,'train_fixed_k_f1_is_not_a_gate':True},'safety':{'no_test_labels_used':True,'no_public_feedback_used_in_fitting':True,'no_submission_json_generated':True,'manual_review_labels_used':False}}
    write_json(args.out_dir/'PRECHECK.json',pre)
    print('='*120); print(STAGE,VERSION); print(pre['counts']); print('IMPORTANT: Train fixed-K F1 is intentionally NOT a promotion gate.'); print('='*120)
    if args.precheck or not args.authorize_retrain:
        print('PRECHECK ONLY / RETRAIN NOT AUTHORIZED'); print('Set AUTHORIZE_RETRAIN=1 in runner only after S/N + PU audit review.'); print('PASS_PRECHECK_IR_PU_ABSOLUTE_CLUSTER_RANKER_v1'); return 0
    trd=prepare(tr,args.scale_floor); ted=prepare(te,args.scale_floor); feats=feature_cols(trd)
    if len(feats)<8: raise RuntimeError(f'insufficient derived features: {feats}')
    for d in [trd,ted]:
        for c in feats: d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.0)
    puws=[float(x) for x in args.pu_weights.split(',')]; Cs=[float(x) for x in args.Cs.split(',')]
    groups=trd.scene_id.astype(str).to_numpy(); y=trd.y.to_numpy(int); X=trd[feats].to_numpy(float)
    gkf=GroupKFold(n_splits=args.folds); config_rows=[]
    for puw in puws:
      w=sample_weight(trd,puw)
      for C in Cs:
        foldm=[]
        for fold,(a,b) in enumerate(gkf.split(X,y,groups)):
            m=make_model(C); m.fit(X[a],y[a],lr__sample_weight=w[a]); s=m.predict_proba(X[b])[:,1]
            mm=eval_metrics(trd.iloc[b],s); mm['fold']=fold; foldm.append(mm)
        row={'pu_weight':puw,'C':C}
        for k in ['trusted_auc','labeled_scene_rank_median','singleton_top3_recall']:
            row[k]=float(np.nanmean([m[k] for m in foldm]))
        row['composite']=composite(row); config_rows.append(row)
    cfg=pd.DataFrame(config_rows).sort_values(['composite','trusted_auc'],ascending=False).reset_index(drop=True)
    cfg.to_csv(args.out_dir/'CONFIG_SELECTION.csv',index=False,float_format='%.9g')
    best=cfg.iloc[0].to_dict(); puw=float(best['pu_weight']); C=float(best['C']); w=sample_weight(trd,puw)
    oof=np.full(len(trd),np.nan); test_folds=[]; fold_rows=[]
    for fold,(a,b) in enumerate(gkf.split(X,y,groups)):
        m=make_model(C); m.fit(X[a],y[a],lr__sample_weight=w[a]); oof[b]=m.predict_proba(X[b])[:,1]; ts=m.predict_proba(ted[feats].to_numpy(float))[:,1]; test_folds.append(ts)
        mm=eval_metrics(trd.iloc[b],oof[b]); mm['fold']=fold; fold_rows.append(mm)
    if not np.isfinite(oof).all(): raise RuntimeError('OOF incomplete')
    tm=np.vstack(test_folds); test_mean=tm.mean(0)
    spears=[]; jacs=[]
    for i,j in combinations(range(len(test_folds)),2):
        spears.append(float(spearmanr(tm[i],tm[j]).statistic)); jacs.append(topk_jaccard(tm[i],tm[j],1000))
    oofm=eval_metrics(trd,oof)
    domain_y=np.r_[np.zeros(len(oof),int),np.ones(len(test_mean),int)]; domain_score=np.r_[oof,test_mean]
    da=float(roc_auc_score(domain_y,domain_score)); da=max(da,1-da)
    stability={'median_pairwise_spearman':float(np.median(spears)),'median_top1000_jaccard':float(np.median(jacs)),'n_models':len(test_folds)}
    gates={'converges':True,'trusted_auc_ge_0_75':oofm['trusted_auc']>=.75,'labeled_scene_rank_median_ge_0_70':oofm['labeled_scene_rank_median']>=.70,'test_spearman_ge_0_95':stability['median_pairwise_spearman']>=.95,'test_top1000_jaccard_ge_0_75':stability['median_top1000_jaccard']>=.75,'score_domain_auc_directionfree_le_0_80':da<=.80,'no_test_labels_used':True,'no_public_feedback_used_in_fitting':True,'train_fixed_k_f1_is_not_a_gate':True}
    status='PASS_PU_ABSOLUTE_CLUSTER_RANKER' if all(gates.values()) else 'HOLD_PU_ABSOLUTE_CLUSTER_RANKER'
    outo=trd[['panel_id','scene_id','y']].copy(); outo['score_pu']=oof; outo.to_csv(args.out_dir/'OOF_PANEL_SCORES.csv',index=False,float_format='%.9g')
    outt=ted[['panel_id','scene_id','image_path','points_json']].copy()
    for i,s in enumerate(test_folds): outt[f'score_fold{i}']=s
    outt['score_pu']=test_mean; outt.to_csv(args.out_dir/'FINAL_TEST_SCORES.csv',index=False,float_format='%.9g')
    pd.DataFrame(fold_rows).to_csv(args.out_dir/'FOLD_METRICS.csv',index=False,float_format='%.9g')
    final=make_model(C); final.fit(X,y,lr__sample_weight=w)
    with (args.out_dir/'FINAL_MODEL.pkl').open('wb') as f: pickle.dump({'pipeline':final,'features':feats,'pu_weight':puw,'C':C,'scale_floor':args.scale_floor},f)
    readout={'stage':STAGE,'version':VERSION,'status':status,'selected_config':{'pu_weight':puw,'C':C,'features':feats},'oof_preregistered_metrics':oofm,'test_stability':stability,'score_domain_auc_directionfree':da,'gates':gates,'next_stage_authorized':status.startswith('PASS'),'recommended_next_stage':'build threshold/tie-breakpoint candidates from score_pu using general rule only' if status.startswith('PASS') else 'review feature family / PU weight; do not submit','public_authorized':False,'safety':pre['safety']}
    write_json(args.out_dir/'READOUT.json',readout); write_json(args.out_dir/'MODEL_CARD.json',readout); write_json(args.out_dir/'MANIFEST.json',{'stage':STAGE,'version':VERSION,'parameters':vars(args)|{'features':str(args.features),'out_dir':str(args.out_dir)},'outputs':[p.name for p in sorted(args.out_dir.iterdir())]})
    print('STATUS',status); print('SELECTED',readout['selected_config']); print('OOF',oofm); print('STABILITY',stability); print('DOMAIN AUC',da); print('GATES',gates); print('WROTE',args.out_dir); print('PASS_IR_PU_ABSOLUTE_CLUSTER_RANKER_v1' if status.startswith('PASS') else 'HOLD_IR_PU_ABSOLUTE_CLUSTER_RANKER_v1')
    return 0
if __name__=='__main__': raise SystemExit(main())
