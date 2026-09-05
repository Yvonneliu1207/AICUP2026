#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path

def main()->None:
    ap=argparse.ArgumentParser(description='Import the v1.2 Phase-2 detector into v1.3 for a zero-retrain context-expert A/B.'); ap.add_argument('run_dir'); ap.add_argument('v12_run'); args=ap.parse_args(); run=Path(args.run_dir).expanduser().resolve(); src=Path(args.v12_run).expanduser().resolve(); report=src/'yolo_v12_training.json'
    if not report.exists(): raise SystemExit(f'Missing v1.2 training report: {report}')
    data=json.loads(report.read_text()); cw=data.get('candidate_weights',{}); p=cw.get('phase2_curriculum') or data.get('phase2',{}).get('best_weights')
    if not p or not Path(p).is_file(): raise SystemExit('v1.2 Phase-2 best.pt not found in training report.')
    dst=run/'yolo_v13_runs'/'phase2_curriculum'/'weights'/'best.pt'; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dst)
    p2cfg=(data.get('phase2') or {}).get('config') or {}; info={'imported_from_v12_run':str(src),'note':'Detector is byte-for-byte imported from v1.2. v1.3 only adds context-expert selection unless full detector training is requested.','phase2':{'best_weights':str(dst.resolve()),'config':p2cfg},'candidate_weights':{'phase2_curriculum':str(dst.resolve())},'final_best_weights':None,'final_selection_pending':True}
    out=run/'yolo_v13_training.json'; out.write_text(json.dumps(info,indent=2),encoding='utf-8'); print(json.dumps(info,indent=2)); print('training_report='+str(out))
if __name__=='__main__':main()
