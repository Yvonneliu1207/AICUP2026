#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def main() -> None:
    ap = argparse.ArgumentParser(description='Audit v1.2 source-group split, dataset balance, and target geometry.')
    ap.add_argument('run_dir')
    args = ap.parse_args()
    run = Path(args.run_dir).expanduser().resolve(); root = run / 'yolo_v12_dataset'
    summary = json.loads((root / 'dataset_summary.json').read_text(encoding='utf-8'))
    split = json.loads((root / 'source_group_split.json').read_text(encoding='utf-8'))
    rows = [json.loads(x) for x in (root / 'evaluation_metadata.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]

    sets = {k: set(v) for k, v in split['groups'].items()}
    overlaps = {
        'train_val': sorted(sets.get('train', set()) & sets.get('val', set())),
        'train_unseen': sorted(sets.get('train', set()) & sets.get('unseen', set())),
        'val_unseen': sorted(sets.get('val', set()) & sets.get('unseen', set())),
    }
    leakage_count = sum(len(v) for v in overlaps.values())
    if leakage_count:
        raise SystemExit(f'Source-group leakage detected: {overlaps}')

    split_counts = Counter(); class_by_split = defaultdict(Counter); bbox_sizes = defaultdict(list)
    for row in rows:
        s = row['evaluation_split']; split_counts[(s, row['kind'])] += 1
        if row['kind'] == 'defect':
            class_by_split[s][row['defect_type']] += 1
            x1,y1,x2,y2 = row['bbox_xyxy']; bbox_sizes[row['defect_type']].append((x2-x1,y2-y1))

    report = {
        'summary': summary, 'source_group_split': split, 'overlaps': overlaps, 'leakage_count': leakage_count,
        'evaluation_counts': {f'{k[0]}:{k[1]}': v for k,v in sorted(split_counts.items())},
        'class_counts_by_eval_split': {k: dict(sorted(v.items())) for k,v in class_by_split.items()},
    }
    out = run / 'yolo_v12_dataset_audit.json'; out.write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(json.dumps(summary, indent=2))
    print('\nSource groups:', {k: len(v) for k,v in split['groups'].items()}, 'leakage=0')
    print('Evaluation counts:', report['evaluation_counts'])
    print('\nEvaluation bbox median size (px)')
    print('Class                    N    median_w    median_h')
    print('-'*56)
    for cls, vals in sorted(bbox_sizes.items()):
        ws=sorted(v[0] for v in vals); hs=sorted(v[1] for v in vals); n=len(vals)
        print(f'{cls:22s} {n:4d} {ws[n//2]:11.1f} {hs[n//2]:11.1f}')
    print('report=' + str(out))


if __name__ == '__main__': main()
