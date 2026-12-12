# WP4.1A — original source recovery

Post-competition engineering addition. The original `IR_TRAIN_PU_ANNOTATION_AUDIT_v1.py` and its historical shell launcher were copied byte-for-byte from the development workspace after matching the Phase 2 SHA256 pins. The historical launcher is archived under `provenance/original_launchers/` because it contains machine-specific defaults. The new portable wrapper takes explicit feature CSV and a new output directory. This is an annotation diagnostic stage, not final inference.

No training or model loading is performed by the recovery tool. Static source recovery does not establish runtime execution, original use of a particular model, or compliance. The historical GOLDEN, FULL701, CHAMPION, crosswalk, features, training/test indexes, scores and reasons remain unresolved. Frozen-anchor replay is distinct from full image-to-final reproduction. Root-cause and Public-feedback compliance remain unresolved.

If a verified feature dataset is recovered, the diagnostic invocation is:

```bash
bash src/postprocess/run_pu_annotation_portable.sh /path/to/CANONICAL_RESIDUAL_FEATURES.csv /path/to/new/audit-output
```

This wrapper has not been validated against the actual historical feature dataset. It does not recreate the missing input. Do not present this addition as evidence of an original competition-time execution.
