#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description='Audit v0.9 exported dataset distribution and thin-box targets.')
    ap.add_argument('run_dir')
    args = ap.parse_args()
    run = Path(args.run_dir).expanduser().resolve()
    root = run / 'yolo_v09_dataset'
    summary = json.loads((root / 'dataset_summary.json').read_text(encoding='utf-8'))
    rows = [json.loads(x) for x in (root / 'evaluation_metadata.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    sizes = defaultdict(list)
    profiles = Counter()
    for row in rows:
        if row['kind'] != 'defect':
            continue
        x1, y1, x2, y2 = row['bbox_xyxy']
        sizes[row['defect_type']].append((x2-x1, y2-y1))
        profiles[row.get('robustness_profile', 'nominal')] += 1
    print(json.dumps(summary, indent=2))
    print('\nValidation bbox median size (px)')
    print('Class                    N    median_w    median_h')
    print('-' * 56)
    for cls, vals in sorted(sizes.items()):
        ws = sorted(v[0] for v in vals); hs = sorted(v[1] for v in vals); n = len(vals)
        print(f'{cls:22s} {n:4d} {ws[n//2]:11.1f} {hs[n//2]:11.1f}')
    print('\nValidation profiles:', dict(profiles))
    out = run / 'yolo_v09_dataset_audit.json'
    out.write_text(json.dumps({'summary': summary, 'validation_profiles': dict(profiles)}, indent=2), encoding='utf-8')
    print('report=' + str(out))


if __name__ == '__main__':
    main()
