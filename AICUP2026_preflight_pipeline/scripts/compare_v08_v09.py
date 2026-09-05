#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description='Compare v0.8 legacy evaluation with v0.9 decomposed end-to-end metrics.')
    ap.add_argument('v08_run')
    ap.add_argument('v09_run')
    args = ap.parse_args()
    v08 = Path(args.v08_run) / 'yolo_v08_evaluation.json'
    v09 = Path(args.v09_run) / 'yolo_v09_evaluation.json'
    a = json.loads(v08.read_text())
    b = json.loads(v09.read_text())
    old = a.get('breakdown', {})
    new = b.get('breakdown', {})
    keys = ['overall', 'nominal', 'weak_defect', 'blur', 'affine', 'downsample', 'mixed_defect', 'vignetting']
    print('Condition                    v0.8 E2E@.3   v0.9 E2E@.3    Delta')
    print('-' * 66)
    for key in keys:
        if key not in old or key not in new:
            continue
        av = float(old[key].get('recall_iou_0_3', 0.0))
        bv = float(new[key].get('end2end_recall_iou_0_3', 0.0))
        print(f'{key:28s} {av:12.1%} {bv:13.1%} {bv-av:+8.1%}')
    print(f"v0.8 normal FPR: {float(a.get('normal_fpr', 0.0)):.1%}")
    print(f"v0.9 normal FPR: {float(b.get('summary',{}).get('normal_fpr', 0.0)):.1%}")


if __name__ == '__main__':
    main()
