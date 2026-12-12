# Portability Notes

Some historical source and shell scripts preserve original workstation default
paths such as:

    /home/user/work/aicup_solar_defect
    /home/owner/miniconda3/envs/aicup_a0
    ~/work/solar_2026

These paths are retained for provenance and are not required by the
self-contained final-stage replay.

For official review, use:

## Base inference

    ./run_inference_template.sh /path/to/official/test output.json

## Byte-exact final artifact replay

    python replay/reproduce_final_submission.py

The final-stage replay uses package-relative paths only.

Historical post-processing scripts also expose command-line/environment
overrides and may be pointed to another dataset/project location.
