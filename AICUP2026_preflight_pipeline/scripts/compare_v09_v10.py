#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description='Compare v0.9 synthetic headline metrics with v1.0 group-aware val/unseen metrics.'); ap.add_argument('v09_run'); ap.add_argument('v10_run'); args=ap.parse_args(); r9=Path(args.v09_run).expanduser().resolve(); r10=Path(args.v10_run).expanduser().resolve()
    p9=json.loads((r9/'yolo_v09_evaluation.json').read_text()); p10=json.loads((r10/'yolo_v10_evaluation.json').read_text()); s9=p9['summary']; splits=p10['split_summaries']
    print('NOTE: v1.0 uses source-group-aware splits, so this is a directional comparison, not an identical-test-set A/B.')
    print(f"v0.9 overall  E2E={s9['end2end_recall_iou_0_3']:.1%} FPR={s9['normal_fpr']:.1%} IoU={s9['mean_best_iou_any_class']:.3f}")
    for name in ('val','unseen'):
        if name in splits:
            s=splits[name]; print(f"v1.0 {name:6s} E2E={s['end2end_recall_iou_0_3']:.1%} FPR={s['normal_fpr']:.1%} IoU={s['mean_best_iou_any_class']:.3f}")

if __name__=='__main__': main()
