# v0.8.4 hotfix validation

- Python compile: PASS
- Existing tests with `PYTHONPATH=.`: 10 passed
- Missing project `configs/yolo11n.yaml` recovery: PASS
- Recovery source: installed Ultralytics `cfg/models/11/yolo11.yaml`
- Recovery destination: `<run>/yolo_v08_offline/yolo11n.yaml`
- No model-weight download is required for architecture-only fallback.
