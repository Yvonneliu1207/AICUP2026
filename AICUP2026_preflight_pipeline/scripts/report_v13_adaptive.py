#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
def pct(x):return f'{100*float(x):.1f}%'
def main()->None:
    ap=argparse.ArgumentParser(description='Summarize v1.3 stable selection, context expert, weak signal, and unseen performance.'); ap.add_argument('run_dir'); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); sel=json.loads((run/'yolo_v13_model_selection.json').read_text()); ev=json.loads((run/'yolo_v13_evaluation.json').read_text()); c=sel['champion']; val=ev['split_summaries']['val']; un=ev['split_summaries']['unseen']; by=ev['breakdown']; print('v1.3 context-aware + weak-signal summary'); print(f"champion={c['candidate']} score={c['selection_score']:.4f} conf={c['selection_threshold']:.2f} imgsz={c['imgsz']} context={c.get('use_context_expert',False)} gate={c.get('context_gate',{})}")
    print('\nCandidate comparison (VAL only)'); print('Candidate                        Img Score   E2E    FPR FingerLoc SnailCls VeryWeak mAP95 FoldStd Eligible'); print('-'*120)
    for r in sel['candidates']:
        m=r['metrics']; f=lambda x:'n/a' if x is None else pct(x); print(f"{r['candidate']:32s} {int(r['imgsz']):4d} {r['selection_score']:6.3f} {pct(m['overall_e2e']):>6s} {pct(m['normal_fpr']):>6s} {f(m['finger_localization']):>9s} {f(m['snail_cls_localized']):>8s} {f(m.get('very_weak_e2e')):>8s} {f(m.get('map50_95')):>6s} {r['stability']['fold_score_std']:7.3f} {str(r['eligible']):>8s}")
    print('\nGeneralization'); print(f"val:    E2E={pct(val['end2end_recall_iou_0_3'])} FPR={pct(val['normal_fpr'])} IoU={val['mean_best_iou_any_class']:.3f}"); print(f"unseen: E2E={pct(un['end2end_recall_iou_0_3'])} FPR={pct(un['normal_fpr'])} IoU={un['mean_best_iou_any_class']:.3f}"); print(f"gap:    E2E={100*(un['end2end_recall_iou_0_3']-val['end2end_recall_iou_0_3']):+.1f} pp FPR={100*(un['normal_fpr']-val['normal_fpr']):+.1f} pp")
    print('\nFailure-specific diagnostics')
    for cls in ('finger_failure','snail_trail','micro_crack'):
        vm=by.get('val:class:'+cls); um=by.get('unseen:class:'+cls)
        if vm and um:print(f"{cls:18s} val[Loc={pct(vm['localization_recall_iou_0_3'])} E2E={pct(vm['end2end_recall_iou_0_3'])} Cls|Loc={pct(vm['class_accuracy_given_localized'])}] unseen[Loc={pct(um['localization_recall_iou_0_3'])} E2E={pct(um['end2end_recall_iou_0_3'])} Cls|Loc={pct(um['class_accuracy_given_localized'])}]")
    for key in ('val:weak:very','unseen:weak:very'):
        m=by.get(key)
        if m:print(f"{key:18s} E2E={pct(m['end2end_recall_iou_0_3'])} Loc={pct(m['localization_recall_iou_0_3'])}")
    ce=run/'yolo_v13_context_expert'/'training_report.json'
    if ce.exists():
        r=json.loads(ce.read_text()); print('\nStandalone context expert (diagnostic only)'); print(f"internal-dev={pct(r['internal_dev']['accuracy'])} val={pct(r['val_report_only_for_training']['accuracy'])} unseen={pct(r['unseen_report_only']['accuracy'])}")
    sw=run/'yolo_v13_confidence_sweep.json'
    if sw.exists():
        s=json.loads(sw.read_text()); b=s.get('balanced_recommendation'); st=s.get('strict_recommendation')
        if b:print(f"\nbalanced={b['threshold']:.2f} valFPR={pct(b['normal_fpr'])} unseenFPR={pct(b['unseen_at_selected_threshold']['normal_fpr'])}")
        if st:print(f"strict={st['threshold']:.2f} valFPR={pct(st['normal_fpr'])} unseenFPR={pct(st['unseen_at_selected_threshold']['normal_fpr'])}")
    mm=run/'yolo_v13_mixed_matrix_evaluation.json'
    if mm.exists():
        m=json.loads(mm.read_text())['summary']; print(f"mixed matrix: E2E={pct(m['end2end_recall_iou_0_3'])} Cls|Loc={pct(m['class_accuracy_given_localized'])} IoU={m['mean_best_iou_any_class']:.3f}")
if __name__=='__main__':main()
