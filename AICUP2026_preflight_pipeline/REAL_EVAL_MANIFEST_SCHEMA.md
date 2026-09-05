# Optional real EL benchmark manifest

Format: UTF-8 JSONL, one image per line.

## Normal

```json
{"image_path":"/absolute/or/relative/path.png","kind":"normal"}
```

## Defect

```json
{"image_path":"/absolute/or/relative/path.png","kind":"defect","defect_type":"snail_trail","bbox_xyxy":[100,80,230,150]}
```

Allowed `defect_type` values:

`broken_cell`, `dead_cell`, `delamination`, `discoloration`, `finger_failure`, `hotspot`, `micro_crack`, `pid`, `snail_trail`, `solder_failure`.

Relative image paths are resolved relative to the manifest file.

Real benchmark rows are evaluation-only. They are never added to YOLO training and are never used by the confidence sweep.
