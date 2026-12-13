# AI CUP 2026 Solar Defect Detection — TEAM_11320

## Reproduce the final submission

This package preserves the original source, weights and historical intermediate data. Prepare the two Python environments described below, and the official train/test directories containing `IR/image`. Download and extract the complete v3.1.0 ZIP. From the extracted TEAM_11320_Source_Code directory run:

```bash
bash reproduce_submission.sh --train-root /path/to/train --test-root /path/to/test --output ./output
```

The command regenerates IR canonical features, reproduces the five-fold ranking scores, runs the historical FULL701 and ABS/Cross decisions using saved geometry, GOLDEN and CHAMPION, checks the official JSON format and verifies the final SHA256. The result is `output/submission.json`. No submission is uploaded. Use a new output directory each time.

Expected: 1,392 images, 65,183 objects, 53 cracks, 1,004 hotspots. SHA256: `8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a` (local historical final artifact; server-side hash not independently verified).

## Environment

Linux, Python 3.11.17. The two validated environments are `aicup_a0` (NumPy 1.26.4, pandas 1.5.3, SciPy 1.17.1, scikit-learn 1.9.1, OpenCV 5.0.0) and `aicup_solar_bench` (OpenCV 4.11.0; see environment snapshots). Install equivalent environments using the archived specifications in `solar_panel_defect_final_v3_1_0/environment/`. Installation from scratch has not yet been validated. Allow at least 10 GiB free; no GPU needed for this historical replay. If environment auto-discovery fails, append `--python /path/to/aicup_a0/bin/python --bench-python /path/to/aicup_solar_bench/bin/python`. The launcher itself uses Python 3.9+ (`LAUNCHER_PYTHON` if needed).

## Method and limitations

YOLO11-OBB detects panels; EO crop classification detects cracks; IR scene-relative features and ranking detect hotspots. The historical final postprocessing uses preserved intermediates and recorded Public Leaderboard feedback, including object-membership decisions. All final hotspot reasons use a fixed representative sentence. This is historical reproduction, not independent raw EO/IR image-to-final inference. Some early text/EO/DRP builders and complete training reproduction remain missing or unverified. Crosswalk mapping and scores match, with geometry tolerance 1e-4; strict intermediate CSV byte identity has not been established. Historical image hashes are unavailable. The official checker tests format, not competition compliance. Public distribution has been approved by the team. Competition compliance remains subject to organizer review.

Original training/inference sources and configs: `solar_panel_defect_final_v3_1_0/src/`, `config/`, `weights/`, `environment/` (relative to that directory). Existing base inference entry: `run_inference_template.sh` within that package; it does not reproduce the historical final by itself. Detailed evidence and limitations are under `historical_evidence/` and `delivery_v3_1_0/`. The new wrapper delegates to the unchanged WP718B replay engine; it has no new model-selection algorithm.

Optional offline checks: `bash reproduce_submission.sh --mode historical --output ./historical_output` uses packaged intermediate data (no images or fits); `--mode frozen` only replays frozen final artifacts. Neither substitutes for the default integrated mode.


## Download

- [Final v3.1.0 ZIP](https://github.com/Yvonneliu1207/AICUP2026/releases/download/solar-v3.1.0-final/TEAM_11320_Source_Code.zip)
- [Training guide](TRAINING.md)

The commands require the complete extracted ZIP.

## Future Work

During later development, hotspot reason text was held
constant to reduce experimental variables affecting JSON
validation, text evaluation and visual model development.

Future work includes image-specific root-cause generation,
visual-semantic consistency verification, independent JSON
validation, cross-scene generalization and complete
image-to-final inference.

Current public documentation supersedes archived
development-stage distribution status descriptions.


## Backup Download / 備援下載

- [Git LFS ZIP](https://media.githubusercontent.com/media/Yvonneliu1207/AICUP2026/edfee174be128130eb98a49dd018301d12fbbbf9/releases/v3.1.0/TEAM_11320_Source_Code.zip)

The GitHub Release ZIP is the primary download.
Both files have the same SHA256.

GitHub Release 為主要下載管道，
Git LFS 為備援下載管道。
