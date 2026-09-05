#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path

def main()->None:
    ap=argparse.ArgumentParser(description='Import already-trained v1.1 detector candidates into a v1.2 run for zero-retrain A/B of resolution/stability/pairwise logic.')
    ap.add_argument('v12_run'); ap.add_argument('v11_run'); args=ap.parse_args()
    dst=Path(args.v12_run).expanduser().resolve(); src=Path(args.v11_run).expanduser().resolve(); sp=src/'yolo_v11_training.json'
    if not sp.exists(): raise SystemExit(f'Missing v1.1 training report: {sp}')
    old=json.loads(sp.read_text(encoding='utf-8')); mapping={
        'phase2_curriculum':'phase2_curriculum',
        'phase3_finger_localization':'phase3_finger_localization',
        'phase3_snail_classification':'phase3_snail_classification',
    }; new_weights={}
    for key,folder in mapping.items():
        source=Path((old.get('candidate_weights') or {}).get(key,'')).expanduser()
        if not source.is_file(): raise SystemExit(f'Missing v1.1 candidate {key}: {source}')
        target=dst/'yolo_v12_runs'/folder/'weights'/'best.pt'; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target); new_weights[key]=str(target.resolve())
    payload={
        'imported_from_v11_run':str(src), 'initialization_mode':old.get('initialization_mode'), 'pretrained_policy':old.get('pretrained_policy'),
        'phase1':old.get('phase1'), 'phase2':old.get('phase2'), 'phase3_finger':old.get('phase3_finger'), 'phase3_snail':old.get('phase3_snail'),
        'failure_mining':old.get('failure_mining'), 'candidate_weights':new_weights, 'final_best_weights':None, 'final_selection_pending':True,
        'note':'Detector weights are byte-for-byte imported from v1.1; v1.2 re-evaluates them with explicit native resolution, multi-fold stability, and optional pairwise reclassification.'
    }
    out=dst/'yolo_v12_training.json'; out.write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps({'imported':new_weights,'report':str(out)},indent=2))
if __name__=='__main__': main()
