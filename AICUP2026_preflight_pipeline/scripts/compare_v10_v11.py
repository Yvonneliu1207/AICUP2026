#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(x):
    return f'{100*float(x):.1f}%'


def load_report(run: Path, version: str) -> dict:
    p = run / f'yolo_{version}_evaluation.json'
    if not p.exists():
        raise SystemExit(f'Missing {p}')
    return json.loads(p.read_text(encoding='utf-8'))


def main() -> None:
    ap = argparse.ArgumentParser(description='Compare v1.0 and v1.1 group-aware evaluation reports.')
    ap.add_argument('v10_run')
    ap.add_argument('v11_run')
    args = ap.parse_args()
    v10 = load_report(Path(args.v10_run).expanduser().resolve(), 'v10')
    v11 = load_report(Path(args.v11_run).expanduser().resolve(), 'v11')
    print('Metric                         v1.0      v1.1       Delta')
    print('-' * 62)
    for split in ('val', 'unseen'):
        a = v10['split_summaries'].get(split)
        b = v11['split_summaries'].get(split)
        if not a or not b:
            continue
        for key, label in (
            ('end2end_recall_iou_0_3', f'{split} E2E'),
            ('localization_recall_iou_0_3', f'{split} localization'),
            ('class_accuracy_given_localized', f'{split} Cls|Loc'),
            ('normal_fpr', f'{split} Normal FPR'),
        ):
            av = float(a[key]); bv = float(b[key])
            print(f'{label:30s} {pct(av):>8s} {pct(bv):>9s} {100*(bv-av):+8.1f} pp')
    print('\nFailure-specific classes (unseen)')
    for cls in ('finger_failure', 'snail_trail', 'micro_crack'):
        ka = v10['breakdown'].get('unseen:class:' + cls)
        kb = v11['breakdown'].get('unseen:class:' + cls)
        if not ka or not kb:
            continue
        print(
            f"{cls:18s} E2E {pct(ka['end2end_recall_iou_0_3'])} -> {pct(kb['end2end_recall_iou_0_3'])} "
            f"Loc {pct(ka['localization_recall_iou_0_3'])} -> {pct(kb['localization_recall_iou_0_3'])} "
            f"Cls|Loc {pct(ka['class_accuracy_given_localized'])} -> {pct(kb['class_accuracy_given_localized'])}"
        )


if __name__ == '__main__':
    main()
