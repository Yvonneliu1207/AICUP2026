from pathlib import Path

def test_v08_assets_present():
    root=Path(__file__).resolve().parents[1]
    required=[
        root/'scripts'/'export_yolo_v08_dataset.py',
        root/'scripts'/'train_yolo_v08.py',
        root/'scripts'/'evaluate_yolo_v08.py',
        root/'scripts'/'sweep_yolo_v08_confidence.py',
        root/'configs'/'pipeline.local-qwen.v08-yolo-robust.yaml',
        root/'configs'/'yolo.v08.yaml',
        root/'requirements-yolo.txt',
    ]
    assert all(p.exists() for p in required)
