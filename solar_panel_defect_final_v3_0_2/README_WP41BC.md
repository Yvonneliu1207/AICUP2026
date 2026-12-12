# FINAL v3.0.1 WP4.1BC review candidate

Use this page in preference to older README instructions. Historical files are retained unchanged for provenance.

## Frozen replay and official format check

From package root, with an activated Python environment:

    bash tools/verify_replay_portable.sh "$HOME/AICUP_REPLAY_NEW"

Use a new output directory outside the package. The wrapper checks the exact final hash and runs the official checker with its bundled test image CSV. This verifies frozen-stage reconstruction only.

## Base detector/classifier inference

With the appropriate detector environment and official test images, use the existing package-relative launcher (new external output path):

    bash run_inference_template.sh /path/to/official/test /path/to/new/base_output.json

The existing launcher uses EO 1536, IR 640 and IR grayscale. It does not reproduce the historical final ranking or final text stage. No new inference or training is performed during installation.

## Environment

See environment/aicup_a0_environment_portable.yml and environment/aicup_a0_from_history_portable.yml. Original exports are retained. YAML syntax is repaired; installation and GPU compatibility are unverified. See environment/ENVIRONMENT_NOTES.md for detector requirements.

## Ranking

Only if the authentic feature CSV is recovered, use tools/ranker_precheck_portable.sh with explicit feature file and new external output directory. Do not run historical launchers blindly. See docs/WP41BC_LIMITATIONS.md for all HOLD gates.
