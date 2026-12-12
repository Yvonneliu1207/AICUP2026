# TEAM_11320 — v3.0.2 engineering candidate

Read this file first. Earlier README and manifests are historical. See docs/WP43_RELEASE_LIMITATIONS.md before running anything.

## Verify
From package root: `sha256sum -c SHA256SUMS_V3_0_2.txt`.

## Existing validated environments
Detector: aicup_solar_bench; ranking: aicup_a0. See environment/*_20261212_portable.yml and pip freeze snapshots. These are observed versions, not a tested clean-install lock. CUDA 12.8 PyTorch wheels may require their appropriate package index; no automatic installation is attempted.

## Frozen replay (verified on Ubuntu)
Activate aicup_a0, then from the package root:
`bash tools/verify_replay_portable.sh /absolute/path/to/new/replay-output`
Expected SHA256: 8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a.
This uses frozen historical candidate JSONs, not original images.

## Base inference (historical benchmark, fresh run pending)
Activate aicup_solar_bench. Obtain authorized original test data with EO/image and IR/image, 696 images each. From package root:
`bash run_inference_template.sh /absolute/path/to/test /absolute/path/to/new/base.json`
`python tools/official_checker/make_submission.py --check /absolute/path/to/new/base.json --test-images tools/official_checker/test_images.csv`
Base output is not the final submission and has no complete reason stage. Do not overwrite existing output.

## Historical training and ranking
Original sources and detector args/results are preserved in src/ and config/. Ranking entry points are historical and missing required input artifacts; see limitations. Do not run destructive historical launchers. No claim of complete training or image-to-final reproduction is made.

## Release
Engineering candidate only; manual privacy, licensing, report and organizer compliance review required before upload. Do not publish private audit logs or credentials.
