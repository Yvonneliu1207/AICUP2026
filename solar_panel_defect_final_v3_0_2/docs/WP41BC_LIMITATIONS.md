# Reproduction scope and unresolved evidence

Frozen replay reconstructs the last artifact from ABS18/19/20/21; it is not image inference or training. The official checker checks format, not causal correctness or competition eligibility.

Missing historical dependencies: GOLDEN K1000, FULL701, CHAMPION, ANCHOR_MODEL_CROSSWALK.csv, CANONICAL_RESIDUAL_FEATURES.csv, GT_TO_PRED_MATCHES.csv, TEST_TRANSFER_SCORES.csv, FINAL_TEST_SCORES.csv, REASONS_28125_INDEXED_CURRENT_FIXED.csv. No fabricated replacements are supplied. Full image-to-final and training reproduction remain HOLD.

Final artifact: 64126 solar panels, 53 cracks (8 distinct reasons), 1004 hotspots (one distinct reason). Final text generation lineage is not established; fixed-class sentence compliance remains HOLD. Public feedback informed candidate selection; compliance is unresolved. The base launcher does not pass a reason bank or test CSV and is not a demonstration of the final text method. Do not infer VLM use from retained source code.

Historical launchers are retained for provenance, not recommended for execution: several default to workstation paths, and the absolute ranker and local-search launchers contain recursive output deletion. The new precheck launcher requires explicit paths, refuses existing outputs and does not authorize retraining. Remaining historical paths and training dependencies are not repaired by this kit.

The portable YAML copies remove export warning text and the machine-specific prefix, preserving dependency entries. They are syntactically valid snapshots, not proven installable lockfiles. Detector environment is historically separate; the recovered Ultralytics pin is 8.4.157. Do not overwrite the working environment.
