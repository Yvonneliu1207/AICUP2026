#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path


def pct(x): return f'{100*float(x):.1f}%'

def main():
    ap=argparse.ArgumentParser(description='Summarize v1.0 validation-to-unseen generalization gap and fine-line bottlenecks.'); ap.add_argument('run_dir'); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); report=json.loads((run/'yolo_v10_evaluation.json').read_text(encoding='utf-8')); splits=report['split_summaries']; by=report['breakdown']
    val=splits.get('val'); unseen=splits.get('unseen')
    if not val or not unseen: raise SystemExit('Evaluation report must include both val and unseen splits.')
    print('v1.0 generalization summary')
    print(f"val:    E2E={pct(val['end2end_recall_iou_0_3'])} FPR={pct(val['normal_fpr'])} IoU={val['mean_best_iou_any_class']:.3f}")
    print(f"unseen: E2E={pct(unseen['end2end_recall_iou_0_3'])} FPR={pct(unseen['normal_fpr'])} IoU={unseen['mean_best_iou_any_class']:.3f}")
    print(f"gap:    E2E={100*(unseen['end2end_recall_iou_0_3']-val['end2end_recall_iou_0_3']):+.1f} pp FPR={100*(unseen['normal_fpr']-val['normal_fpr']):+.1f} pp")
    print('\nPer-class unseen E2E and val->unseen gap')
    rows=[]
    for key,m in by.items():
        if not key.startswith('unseen:class:'): continue
        cls=key.split(':',2)[2]; vm=by.get('val:class:'+cls); gap=(m['end2end_recall_iou_0_3']-vm['end2end_recall_iou_0_3']) if vm else 0.0; rows.append((m['end2end_recall_iou_0_3'],gap,cls,m,vm))
    for e,g,cls,m,vm in sorted(rows): print(f"{cls:22s} unseen={pct(e):>6s} gap={100*g:+6.1f} pp cls|loc={pct(m['class_accuracy_given_localized']):>6s} iou={m['mean_best_iou_any_class']:.3f}")
    sweep=run/'yolo_v10_confidence_sweep.json'
    if sweep.exists():
        s=json.loads(sweep.read_text()); b=s.get('balanced_recommendation'); st=s.get('strict_recommendation')
        if b: print(f"\nbalanced threshold={b['threshold']:.2f}; val FPR={pct(b['normal_fpr'])}; unseen FPR={pct(b['unseen_at_selected_threshold']['normal_fpr'])}")
        if st: print(f"strict threshold={st['threshold']:.2f}; val FPR={pct(st['normal_fpr'])}; unseen FPR={pct(st['unseen_at_selected_threshold']['normal_fpr'])}")

if __name__=='__main__': main()
