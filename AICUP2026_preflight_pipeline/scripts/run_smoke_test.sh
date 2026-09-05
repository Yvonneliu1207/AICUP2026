#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m aicup_pipeline.cli plan --config "$ROOT/configs/pipeline.demo.yaml"
python -m aicup_pipeline.cli run --config "$ROOT/configs/pipeline.demo.yaml"
