# AICUP2026

Repository for AI CUP 2026 work and reproducibility packages.

## Projects

### Solar Panel Defect Detection & Root-Cause Analysis - TEAM_11320

Final reproducibility package:

[`solar_panel_defect_final_v2/`](solar_panel_defect_final_v2/)

Key result:

- Private Leaderboard: **0.8434020 / Rank 62**
- Last valid Public snapshot: **0.7996040**

Advisor / reviewer quick start:

```bash
git clone https://github.com/Yvonneliu1207/AICUP2026.git
cd AICUP2026/solar_panel_defect_final_v2

sha256sum -c SHA256SUMS.txt

python replay/reproduce_final_submission.py \
  --package-root "$PWD" \
  --out replay/REPRODUCED_FINAL_SUBMISSION.json

python tools/official_checker/make_submission.py \
  --check replay/REPRODUCED_FINAL_SUBMISSION.json \
  --test-images tools/official_checker/test_images.csv
```

The report reproduction guide and editable report are under:

```text
solar_panel_defect_final_v2/docs/report/
```

## Existing Material

The pre-existing repository material remains under:

[`AICUP2026_preflight_pipeline/`](AICUP2026_preflight_pipeline/)
