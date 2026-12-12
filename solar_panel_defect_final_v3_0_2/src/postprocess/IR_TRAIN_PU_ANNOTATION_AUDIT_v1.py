#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd

STAGE='IR_TRAIN_PU_ANNOTATION_AUDIT_v1'; VERSION='1.0.0'

def sha256_file(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def write_json(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def parse_points(s):
    x=json.loads(s) if isinstance(s,str) else s
    a=np.asarray(x,float)
    if a.shape!=(4,2): raise ValueError(a.shape)
    return a

def q(x,v): return float(np.quantile(np.asarray(x,float),v))

def add_spatial(df:pd.DataFrame)->pd.DataFrame:
    out=[]
    for sc,g in df.groupby('scene_id',sort=False):
        z=g.copy(); cxs=[]; cys=[]; hs=[]
        for s in z.points_json:
            p=parse_points(s); c=p.mean(0); cxs.append(c[0]); cys.append(c[1]); hs.append(max(1.0,float(p[:,1].max()-p[:,1].min())))
        z['cx']=cxs; z['cy']=cys; z['panel_h']=hs
        gap=max(1.0,0.45*float(np.median(hs)))
        order=np.argsort(z.cy.to_numpy()); row_ids=np.zeros(len(z),int); rid=0; prev=None
        for idx in order:
            y=float(z.iloc[idx].cy)
            if prev is not None and y-prev>gap: rid+=1
            row_ids[idx]=rid; prev=y
        z['row_id']=row_ids
        out.append(z)
    return pd.concat(out,ignore_index=True)

def longest_run(bits):
    best=cur=0
    for b in bits:
        cur=cur+1 if b else 0; best=max(best,cur)
    return best

def derive(df:pd.DataFrame,scale_floor:float)->pd.DataFrame:
    d=add_spatial(df.copy())
    chunks=[]
    for sc,g in d.groupby('scene_id',sort=False):
        x=g.copy(); med=x.raw_q50.astype(float).to_numpy()
        sq10,sq25,sq50=np.quantile(med,[.10,.25,.50]); scale=max(float(sq50-sq10),float(scale_floor))
        x['scene_panel_q10']=sq10; x['scene_panel_q25']=sq25; x['scene_panel_q50']=sq50; x['agc_scale']=scale
        x['panel_cold_offset']=(x.raw_q50.astype(float)-sq25)/scale
        x['panel_hot_tail']=(x.raw_q90.astype(float)-sq25)/scale
        peak_col='raw_q99' if 'raw_q99' in x.columns else 'raw_q90'
        x['panel_hot_peak']=(x[peak_col].astype(float)-sq25)/scale
        x['panel_internal_contrast']=(x.raw_q90.astype(float)-x.raw_q10.astype(float))/scale
        x['scene_cold_rank_pct']=x.panel_cold_offset.rank(method='average',pct=True)
        scene_hot_thr=float(x.panel_cold_offset.quantile(.75))
        x['scene_top_quartile_hot']=x.panel_cold_offset>=scene_hot_thr
        row_med=x.groupby('row_id').raw_q50.transform('median').astype(float)
        x['row_median_raw']=row_med; x['row_cold_offset']=(row_med-sq25)/scale
        x['adjacent_hot_count']=0; x['row_hot_run_length']=0
        for rid,rg in x.groupby('row_id'):
            ids=list(rg.sort_values('cx').index); bits=[bool(x.loc[i,'scene_top_quartile_hot']) for i in ids]; run=longest_run(bits)
            for pos,i in enumerate(ids):
                cnt=0
                for pp in [pos-1,pos+1]:
                    if 0<=pp<len(ids) and bool(x.loc[ids[pp],'scene_top_quartile_hot']): cnt+=1
                x.loc[i,'adjacent_hot_count']=cnt; x.loc[i,'row_hot_run_length']=run
        chunks.append(x)
    return pd.concat(chunks,ignore_index=True)

def labeled_audit(d:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for sc,g in d.groupby('scene_id',sort=False):
        pos=g[g.y==1]
        if len(pos)==0: continue
        for _,r in pos.iterrows():
            neg=g[g.y==0]
            hotter=neg[neg.panel_cold_offset>r.panel_cold_offset]
            same=hotter[hotter.row_id==r.row_id]
            # immediate neighbor by x inside same row
            row=g[g.row_id==r.row_id].sort_values('cx').reset_index()
            where=row.index[row.panel_id.astype(str)==str(r.panel_id)].tolist(); adjhot=0
            if where:
                p=where[0]
                for pp in [p-1,p+1]:
                    if 0<=pp<len(row):
                        rr=row.iloc[pp]
                        if int(rr.y)==0 and float(rr.panel_cold_offset)>float(r.panel_cold_offset): adjhot+=1
            rows.append({
              'scene_id':sc,'panel_id':r.panel_id,'scene_label_count':int(len(pos)),'scene_n_panels':int(len(g)),
              'cold_offset':float(r.panel_cold_offset),'cold_rank_pct':float(r.scene_cold_rank_pct),
              'hot_tail':float(r.panel_hot_tail),'hot_peak':float(r.panel_hot_peak),'row_cold_offset':float(r.row_cold_offset),
              'unlabeled_hotter_count':int(len(hotter)),'same_row_unlabeled_hotter_count':int(len(same)),'adjacent_unlabeled_hotter_count':int(adjhot)
            })
    return pd.DataFrame(rows)

def scene_summaries(d:pd.DataFrame,lab:pd.DataFrame):
    lmap={sc:g for sc,g in lab.groupby('scene_id')} if len(lab) else {}
    posrows=[]; negrows=[]
    for sc,g in d.groupby('scene_id',sort=False):
        npos=int((g.y==1).sum()); vals=np.sort(g.panel_cold_offset.to_numpy(float))[::-1]
        common={'scene_id':sc,'scene_n_panels':int(len(g)),'label_count':npos,'top1_cold_offset':float(vals[0]),'top2_cold_offset':float(vals[1]) if len(vals)>1 else np.nan,'max_row_hot_run':int(g.row_hot_run_length.max()),'max_row_cold_offset':float(g.row_cold_offset.max()),'image_path':str(g.image_path.iloc[0])}
        if npos:
            a=lmap[sc]
            common.update({'any_unlabeled_hotter':bool((a.unlabeled_hotter_count>0).any()),'any_same_row_unlabeled_hotter':bool((a.same_row_unlabeled_hotter_count>0).any()),'any_adjacent_unlabeled_hotter':bool((a.adjacent_unlabeled_hotter_count>0).any()),'max_unlabeled_hotter_count':int(a.unlabeled_hotter_count.max()),'best_labeled_cold_rank_pct':float(a.cold_rank_pct.max()),'worst_labeled_cold_rank_pct':float(a.cold_rank_pct.min())})
            posrows.append(common)
        else: negrows.append(common)
    return pd.DataFrame(posrows),pd.DataFrame(negrows)

def blind_sample(pos:pd.DataFrame,neg:pd.DataFrame,seed:int):
    rng=np.random.default_rng(seed); picks=[]; key=[]; rid=1
    single=pos[pos.label_count==1].sort_values(['max_unlabeled_hotter_count','top1_cold_offset'],ascending=[False,False])
    # 15 suspicious + 10 middle + 15 quiet, unique
    ids=[]
    if len(single):
        ids += single.head(min(15,len(single))).scene_id.tolist()
        remain=single[~single.scene_id.isin(ids)]
        if len(remain):
            mid_idx=np.linspace(0,max(0,len(remain)-1),min(10,len(remain))).round().astype(int)
            ids += remain.iloc[mid_idx].scene_id.tolist()
        remain=single[~single.scene_id.isin(ids)]
        ids += remain.tail(min(15,len(remain))).scene_id.tolist()
    multi=pos[pos.label_count>1].sort_values('scene_id').head(20).scene_id.tolist()
    neg_sorted=neg.sort_values(['top1_cold_offset','max_row_hot_run'],ascending=[False,False])
    neg_ids=neg_sorted.head(min(10,len(neg_sorted))).scene_id.tolist()
    rem=neg_sorted[~neg_sorted.scene_id.isin(neg_ids)]
    neg_ids += rem.tail(min(10,len(rem))).scene_id.tolist()
    for group,scenes in [('POS_SINGLETON',ids),('POS_MULTI',multi),('NEGATIVE',neg_ids)]:
        for sc in scenes:
            src=pos[pos.scene_id==sc] if group!='NEGATIVE' else neg[neg.scene_id==sc]
            if src.empty: continue
            rr=src.iloc[0]; code=f'R{rid:03d}'; rid+=1
            picks.append({'review_id':code,'scene_id':sc,'image_path':rr.image_path,'scene_n_panels':int(rr.scene_n_panels)})
            key.append({'review_id':code,'true_group':group,'label_count':int(rr.label_count),'scene_id':sc})
    rng.shuffle(picks)
    return pd.DataFrame(picks),pd.DataFrame(key)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--features',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--scale-floor',type=float,default=1.0)
    ap.add_argument('--seed',type=int,default=9301)
    ap.add_argument('--precheck',action='store_true')
    args=ap.parse_args()
    if not args.features.is_file(): raise FileNotFoundError(args.features)
    raw=pd.read_csv(args.features)
    req=['split','panel_id','scene_id','image_path','points_json','y','raw_q10','raw_q50','raw_q90']
    miss=[c for c in req if c not in raw.columns]
    if miss: raise RuntimeError(f'missing columns {miss}')
    train=raw[raw.split.astype(str).str.lower()=='train'].copy(); train['y']=pd.to_numeric(train.y,errors='coerce')
    if train.y.isna().any(): raise RuntimeError(f'missing Train labels: {int(train.y.isna().sum())}')
    train['y']=train.y.astype(int)
    if len(train)!=26664 or int(train.y.sum())!=444: raise RuntimeError(f'canonical Train contract failed rows={len(train)} positives={int(train.y.sum())}')
    scene_counts=train.groupby('scene_id').y.sum(); pos_scenes=scene_counts[scene_counts>0]
    stats={'train_panels':len(train),'train_hotspots':int(train.y.sum()),'train_scenes':int(train.scene_id.nunique()),'positive_scenes':int(len(pos_scenes)),'singleton_positive_scenes':int((pos_scenes==1).sum()),'multi_positive_scenes':int((pos_scenes>1).sum())}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    write_json(args.out_dir/'PRECHECK.json',{'stage':STAGE,'version':VERSION,'features':str(args.features),'features_sha256':sha256_file(args.features),'counts':stats,'safety':{'no_test_labels_used':True,'no_public_feedback_used':True,'manual_review_not_used_as_training_labels':True}})
    print('='*120); print(STAGE,VERSION); print(stats); print('='*120)
    if args.precheck:
        print('PASS_PRECHECK_IR_TRAIN_PU_ANNOTATION_AUDIT_v1'); return 0
    d=derive(train,args.scale_floor); lab=labeled_audit(d); pos,neg=scene_summaries(d,lab)
    d.to_csv(args.out_dir/'TRAIN_PANEL_PU_FEATURES.csv',index=False,float_format='%.8g')
    lab.to_csv(args.out_dir/'LABELED_HOTSPOT_AUDIT.csv',index=False,float_format='%.8g')
    pos.to_csv(args.out_dir/'POSITIVE_SCENE_SUMMARY.csv',index=False,float_format='%.8g')
    neg.to_csv(args.out_dir/'NEGATIVE_SCENE_SUMMARY.csv',index=False,float_format='%.8g')
    blind,key=blind_sample(pos,neg,args.seed); blind.to_csv(args.out_dir/'BLIND_REVIEW_SAMPLE.csv',index=False); key.to_csv(args.out_dir/'BLIND_REVIEW_KEY.csv',index=False)
    single=pos[pos.label_count==1]
    metrics={
      'singleton_any_unlabeled_hotter_fraction':float(single.any_unlabeled_hotter.mean()),
      'singleton_same_row_unlabeled_hotter_fraction':float(single.any_same_row_unlabeled_hotter.mean()),
      'singleton_adjacent_unlabeled_hotter_fraction':float(single.any_adjacent_unlabeled_hotter.mean()),
      'singleton_median_max_unlabeled_hotter_count':float(single.max_unlabeled_hotter_count.median()),
      'labeled_hotspot_median_scene_rank_pct':float(lab.cold_rank_pct.median()),
      'labeled_hotspot_q25_scene_rank_pct':float(lab.cold_rank_pct.quantile(.25)),
      'positive_scene_median_max_row_run':float(pos.max_row_hot_run.median()),
      'negative_scene_median_max_row_run':float(neg.max_row_hot_run.median()),
      'positive_scene_median_top1_cold_offset':float(pos.top1_cold_offset.median()),
      'negative_scene_median_top1_cold_offset':float(neg.top1_cold_offset.median()),
    }
    if metrics['singleton_any_unlabeled_hotter_fraction']>=.20 and metrics['singleton_same_row_unlabeled_hotter_fraction']>=.10: status='PU_SIGNAL_STRONG'
    elif metrics['singleton_any_unlabeled_hotter_fraction']>=.10: status='PU_SIGNAL_MODERATE'
    else: status='PU_SIGNAL_WEAK_OR_INCONCLUSIVE'
    readout={'stage':STAGE,'version':VERSION,'status':status,'counts':stats,'metrics':metrics,'interpretation':{'strong':'Many singleton-positive scenes contain unlabeled panels with stronger cold-relative thermal signal; consistent with partial-positive labeling or broader hotspot phenotype.','caution':'This audit is diagnostic only. It does not relabel Train and does not prove any individual unlabeled panel is GT hotspot.'},'next_stage_authorized':status in ['PU_SIGNAL_STRONG','PU_SIGNAL_MODERATE'],'recommended_next_stage':'IR_PU_ABSOLUTE_CLUSTER_RANKER_v1' if status!='PU_SIGNAL_WEAK_OR_INCONCLUSIVE' else 'review blind sample + S/N Public probe before retrain','safety':{'manual_review_results_used_for_training':False,'no_test_labels_used':True,'no_public_feedback_used':True}}
    write_json(args.out_dir/'READOUT.json',readout)
    write_json(args.out_dir/'MANIFEST.json',{'stage':STAGE,'version':VERSION,'parameters':{'features':str(args.features),'out_dir':str(args.out_dir),'scale_floor':args.scale_floor,'seed':args.seed},'outputs':[p.name for p in sorted(args.out_dir.iterdir())]})
    print('STATUS',status); print('METRICS',metrics); print('BLIND REVIEW sample',len(blind),'key',len(key)); print('WROTE',args.out_dir); print('PASS_IR_TRAIN_PU_ANNOTATION_AUDIT_v1')
    return 0
if __name__=='__main__': raise SystemExit(main())
