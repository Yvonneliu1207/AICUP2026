#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path

def pct(x):return f'{100*float(x):.1f}%'
def main():
    ap=argparse.ArgumentParser(description='Compare completed v1.2 and v1.3 runs at their selected balanced operating points.'); ap.add_argument('v12_run'); ap.add_argument('v13_run'); args=ap.parse_args(); a=Path(args.v12_run).expanduser().resolve(); b=Path(args.v13_run).expanduser().resolve(); e12=json.loads((a/'yolo_v12_evaluation.json').read_text()); e13=json.loads((b/'yolo_v13_evaluation.json').read_text()); s12=e12['split_summaries'];s13=e13['split_summaries']; by12=e12['breakdown'];by13=e13['breakdown']; sel13=json.loads((b/'yolo_v13_model_selection.json').read_text())['champion']; print('Metric                         v1.2      v1.3      delta(pp)'); print('-'*66)
    rows=[('VAL E2E',s12['val']['end2end_recall_iou_0_3'],s13['val']['end2end_recall_iou_0_3']),('UNSEEN E2E',s12['unseen']['end2end_recall_iou_0_3'],s13['unseen']['end2end_recall_iou_0_3']),('VAL FPR',s12['val']['normal_fpr'],s13['val']['normal_fpr']),('UNSEEN FPR',s12['unseen']['normal_fpr'],s13['unseen']['normal_fpr']),('UNSEEN finger Loc',by12['unseen:class:finger_failure']['localization_recall_iou_0_3'],by13['unseen:class:finger_failure']['localization_recall_iou_0_3']),('UNSEEN snail Cls|Loc',by12['unseen:class:snail_trail']['class_accuracy_given_localized'],by13['unseen:class:snail_trail']['class_accuracy_given_localized']),('VAL very-weak E2E',by12['val:weak:very']['end2end_recall_iou_0_3'],by13['val:weak:very']['end2end_recall_iou_0_3']),('UNSEEN very-weak E2E',by12['unseen:weak:very']['end2end_recall_iou_0_3'],by13['unseen:weak:very']['end2end_recall_iou_0_3'])]
    for n,x,y in rows:print(f'{n:28s} {pct(x):>8s} {pct(y):>8s} {100*(y-x):+9.1f}')
    print(f"\nv1.3 champion={sel13['candidate']} imgsz={sel13['imgsz']} context={sel13.get('use_context_expert',False)} gate={sel13.get('context_gate',{})}")
if __name__=='__main__':main()
