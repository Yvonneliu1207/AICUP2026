#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def main():
    ap=argparse.ArgumentParser(description='Stratify detector evaluation by v0.6 robustness condition.')
    ap.add_argument('run_dir', nargs='?', default='runs/local_qwen_v06_robustness')
    args=ap.parse_args(); run=Path(args.run_dir)
    manifest=read_jsonl(run/'03_quality_gate'/'accepted_manifest.jsonl')
    details=read_jsonl(run/'09_evaluate'/'evaluation_details.jsonl')
    by_id={int(r['id']):r for r in manifest}
    buckets=defaultdict(lambda:{'n':0,'correct':0,'iou':0.0,'recall':0,'abstain':0})
    for d in details:
        r=by_id.get(int(d['record_id']))
        if not r: continue
        p=r.get('parameters',{})
        labels=[str(p.get('robustness_profile','nominal'))]
        labels += [str(x) for x in p.get('robustness_degradations',[]) or []]
        if p.get('robustness_secondary_type'): labels.append('mixed:'+str(p['robustness_secondary_type']))
        scale=p.get('robustness_scale')
        if scale is not None:
            scale=float(scale); labels.append('scale:small' if scale<.8 else 'scale:large' if scale>1.15 else 'scale:nominal')
        labels.append('class:'+str(r['defect_type']))
        for label in set(labels):
            b=buckets[label]; b['n']+=1; b['correct']+=int(d['class_correct']); b['iou']+=float(d['bbox_iou']); b['recall']+=int(d['detected_at_iou_0_3']); b['abstain']+=int(d.get('abstain',False))
    print(f"{'Condition':<30}{'N':>5}{'ClassAcc':>11}{'MeanIoU':>10}{'Recall@.3':>11}{'Abstain':>10}")
    print('-'*77)
    report={}
    for k,b in sorted(buckets.items()):
        n=max(1,b['n']); row={'n':b['n'],'class_accuracy':b['correct']/n,'mean_bbox_iou':b['iou']/n,'recall_iou_0_3':b['recall']/n,'abstain_rate':b['abstain']/n}; report[k]=row
        print(f"{k:<30}{b['n']:>5}{row['class_accuracy']:>10.1%}{row['mean_bbox_iou']:>10.3f}{row['recall_iou_0_3']:>10.1%}{row['abstain_rate']:>10.1%}")
    out=run/'09_evaluate'/'robustness_breakdown.json'; out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(f'\nreport={out}')

if __name__=='__main__': main()
