#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(x: float) -> str:
    return f'{100 * float(x):.1f}%'


def main() -> None:
    ap = argparse.ArgumentParser(description='Summarize v1.2 adaptive selection, validation-to-unseen gap, and failure-specific outcomes.')
    ap.add_argument('run_dir')
    args = ap.parse_args()
    run = Path(args.run_dir).expanduser().resolve()

    selection = json.loads((run / 'yolo_v12_model_selection.json').read_text(encoding='utf-8'))
    evaluation = json.loads((run / 'yolo_v12_evaluation.json').read_text(encoding='utf-8'))
    splits = evaluation['split_summaries']
    by = evaluation['breakdown']
    val = splits.get('val')
    unseen = splits.get('unseen')
    if not val or not unseen:
        raise SystemExit('Evaluation report must include both val and unseen splits.')

    champion = selection['champion']
    print('v1.2 adaptive model-selection summary')
    print(f"champion={champion['candidate']} score={champion['selection_score']:.4f} selection_conf={champion['selection_threshold']:.2f} imgsz={champion.get('imgsz')} pairwise={champion.get('use_pairwise')}")
    print('\nCandidate comparison (VAL only)')
    print('Candidate                               Img Score   E2E    FPR  FingerLoc SnailCls|Loc mAP50-95 FoldStd Eligible')
    print('-' * 124)
    for c in selection['candidates']:
        m = c['metrics']
        print(
            f"{c['candidate']:38s} {int(c.get('imgsz',0)):4d} {c['selection_score']:6.3f} {pct(m['overall_e2e']):>6s} {pct(m['normal_fpr']):>6s} "
            f"{pct(m['finger_localization']) if m['finger_localization'] is not None else 'n/a':>9s} "
            f"{pct(m['snail_cls_localized']) if m['snail_cls_localized'] is not None else 'n/a':>12s} "
            f"{pct(m['map50_95']) if m.get('map50_95') is not None else 'n/a':>9s} {c.get('stability',{}).get('fold_score_std',0):7.3f} {str(c['eligible']):>8s}"
        )

    print('\nFinal champion generalization')
    print(f"val:    E2E={pct(val['end2end_recall_iou_0_3'])} FPR={pct(val['normal_fpr'])} IoU={val['mean_best_iou_any_class']:.3f}")
    print(f"unseen: E2E={pct(unseen['end2end_recall_iou_0_3'])} FPR={pct(unseen['normal_fpr'])} IoU={unseen['mean_best_iou_any_class']:.3f}")
    print(f"gap:    E2E={100 * (unseen['end2end_recall_iou_0_3'] - val['end2end_recall_iou_0_3']):+.1f} pp FPR={100 * (unseen['normal_fpr'] - val['normal_fpr']):+.1f} pp")

    print('\nFailure-specific diagnostics')
    for cls in ('finger_failure', 'snail_trail', 'micro_crack'):
        vm = by.get('val:class:' + cls)
        um = by.get('unseen:class:' + cls)
        if not vm or not um:
            continue
        print(
            f"{cls:18s} val[Loc={pct(vm['localization_recall_iou_0_3'])} E2E={pct(vm['end2end_recall_iou_0_3'])} Cls|Loc={pct(vm['class_accuracy_given_localized'])}] "
            f"unseen[Loc={pct(um['localization_recall_iou_0_3'])} E2E={pct(um['end2end_recall_iou_0_3'])} Cls|Loc={pct(um['class_accuracy_given_localized'])}]"
        )

    sweep = run / 'yolo_v12_confidence_sweep.json'
    if sweep.exists():
        s = json.loads(sweep.read_text(encoding='utf-8'))
        b = s.get('balanced_recommendation')
        st = s.get('strict_recommendation')
        if b:
            print(f"\nbalanced threshold={b['threshold']:.2f}; val FPR={pct(b['normal_fpr'])}; unseen FPR={pct(b['unseen_at_selected_threshold']['normal_fpr'])}")
        if st:
            print(f"strict threshold={st['threshold']:.2f}; val FPR={pct(st['normal_fpr'])}; unseen FPR={pct(st['unseen_at_selected_threshold']['normal_fpr'])}")

    matrix = run / 'yolo_v12_mixed_matrix_evaluation.json'
    if matrix.exists():
        mm = json.loads(matrix.read_text(encoding='utf-8'))['summary']
        print(f"mixed matrix: E2E={pct(mm['end2end_recall_iou_0_3'])} Cls|Loc={pct(mm['class_accuracy_given_localized'])} IoU={mm['mean_best_iou_any_class']:.3f}")


if __name__ == '__main__':
    main()
