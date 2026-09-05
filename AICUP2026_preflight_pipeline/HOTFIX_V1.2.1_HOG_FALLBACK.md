# v1.2.1 HOG fallback + disk-saving export hotfix

## Fixes

1. `cv2.HOGDescriptor` is no longer a hard requirement. `scripts/yolo_eval_helper_v12.py` now uses OpenCV HOG when available and a NumPy/Sobel L2-Hys HOG fallback otherwise.
2. The v1.2 disk-saving dataset exporter is included. Repeated curriculum images use hard links on the same filesystem and symlinks across filesystems instead of full image copies.
3. Version/fingerprint bumped to 1.2.1.

## Resume after the reported failure

The reported run had already completed dataset export, audit, v1.1 detector import, and pairwise crop building. Replace only `scripts/yolo_eval_helper_v12.py` from this package, then continue with:

```bash
RUN=runs/local_qwen_v12_reuse_v11
CFG=configs/yolo.v12.yaml

python scripts/train_v12_pairwise_reclassifier.py "$RUN" --config "$CFG"
python scripts/select_yolo_v12_champion.py "$RUN" --config "$CFG" --device 0
python scripts/sweep_yolo_v12_confidence.py "$RUN" --config "$CFG" --device 0
python scripts/evaluate_yolo_v12.py "$RUN" --config "$CFG" --use-balanced --device 0
python scripts/build_v12_mixed_matrix.py "$RUN" --config "$CFG"
python scripts/evaluate_v12_mixed_matrix.py "$RUN" --config "$CFG" --device 0
python scripts/report_v12_adaptive.py "$RUN"
```

Do not re-run Stage 00-05, dataset export, audit, or detector import for this run unless those artifacts were deleted.
