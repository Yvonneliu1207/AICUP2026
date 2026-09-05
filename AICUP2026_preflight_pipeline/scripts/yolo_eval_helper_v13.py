from __future__ import annotations
from pathlib import Path
from typing import Any
from yolo_eval_helper_v12 import condition_labels, predict_raw, detail_from_predictions, summarize_details, split_summaries, breakdown, localized_confusion, evaluate_cached, select_threshold
from yolo_v13_common import read_jsonl

def load_eval_rows(run:Path)->list[dict[str,Any]]:
    p=run/'yolo_v13_dataset'/'evaluation_metadata.jsonl'
    if not p.exists(): raise SystemExit(f'Missing {p}. Run export_yolo_v13_dataset.py first.')
    return read_jsonl(p)

def apply_context_contract(rows, cache, contract, cfg, device=None):
    if not contract.get('use_context_expert') or not contract.get('context_expert_model'):
        return cache
    from context_expert_v13 import apply_context_gate, load_expert_bundle, score_detector_predictions
    ecfg=dict(cfg.get('context_expert',{}) or {})
    expert=load_expert_bundle(Path(contract['context_expert_model']),device=device)
    scored=score_detector_predictions(rows,cache,expert,ecfg)
    return apply_context_gate(scored,dict(contract.get('context_gate') or {}),expert.classes)
