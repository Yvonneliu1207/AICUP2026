# v0.4 10-class full-pipeline smoke test

Execution command:

```bash
PYTHONPATH=. python -m aicup_pipeline.cli run --config configs/pipeline.demo.yaml
```

Result:

```text
00_bootstrap_data          clean_image_count=12
01_data_profile            image_count=12
02_generate_synthetic      generated_count=100, 10 classes
03_quality_gate            accepted=100, rejected=0, acceptance_rate=1.0
04_vlm_instruction_data    train=80, eval=20
05_build_rag               knowledge_entries=10, vocabulary_size=2253
06_train_smoke_detector    train_samples=80, train_classes=10, mean_train_bbox_iou=0.81265
07_detector_inference      inference_images=20
08_root_cause_reasoning    reasoned_images=20, abstain_rate=0.0
09_evaluate                class_accuracy=1.0, mean_bbox_iou=0.849876,
                           detection_recall_iou_0_3=1.0, passed=True
10_package_submission      submission_records=20
```

This is a deterministic orchestration smoke test using the mock VLM. It verifies contracts,
10-class data generation, quality-gate flow, RAG, detector adapter, RCA adapter, evaluation,
and submission packaging. It is not a competition benchmark.

The user's local Qwen3-VL endpoint should be validated separately with
`configs/pipeline.local-qwen.yaml` (llama.cpp default: `127.0.0.1:8080/v1`).
