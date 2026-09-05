#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from collections import Counter
from pathlib import Path
SCRIPT_DIR=Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path: sys.path.insert(0,str(SCRIPT_DIR))
from yolo_v13_common import read_jsonl

def main()->None:
    ap=argparse.ArgumentParser(description='Audit v1.3 source-group leakage, context-expert split, and weak-signal dataset contract.'); ap.add_argument('run_dir'); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); root=run/'yolo_v13_dataset'
    summary=json.loads((root/'dataset_summary.json').read_text()); split=json.loads((root/'source_group_split.json').read_text()); rows=read_jsonl(root/'evaluation_metadata.jsonl'); ctx=read_jsonl(root/'context_expert_metadata.jsonl'); variants=read_jsonl(root/'weak_signal_variants.jsonl')
    groups={k:set(v) for k,v in split['groups'].items()}; overlap=(groups.get('train',set())&groups.get('val',set()))|(groups.get('train',set())&groups.get('unseen',set()))|(groups.get('val',set())&groups.get('unseen',set()))
    if overlap: raise SystemExit(f'Source leakage detected: {sorted(overlap)}')
    for phase in ('base','curriculum','weak_signal'):
        for part in ('train','val'):
            if not (root/phase/'images'/part).is_dir() or not (root/phase/'labels'/part).is_dir(): raise SystemExit(f'Missing dataset phase/split: {phase}/{part}')
    ctx_groups={sp:{r['source_group_id'] for r in ctx if r['split']==sp} for sp in ('train','val','unseen')}
    if (ctx_groups['train']&ctx_groups['val']) or (ctx_groups['train']&ctx_groups['unseen']) or (ctx_groups['val']&ctx_groups['unseen']): raise SystemExit('Context expert source-group leakage detected.')
    eval_counts=Counter(r['evaluation_split']+':'+r['kind'] for r in rows); variant_classes=Counter(r['defect_type'] for r in variants)
    report={**summary,'leakage_count':0,'context_leakage_count':0,'evaluation_counts':dict(eval_counts),'weak_variant_classes':dict(sorted(variant_classes.items()))}
    out=run/'yolo_v13_dataset_audit.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); print(f"Source groups: {summary['source_group_counts']} leakage=0 context_leakage=0"); print('Evaluation counts:',dict(eval_counts)); print('report='+str(out))
if __name__=='__main__': main()
