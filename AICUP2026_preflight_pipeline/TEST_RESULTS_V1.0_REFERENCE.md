# v1.0 package verification reference

This package was not GPU-trained in the build environment. No v1.0 mAP is fabricated.

Verified locally with a mock mini pipeline:

- 6 clean source groups -> 4 train / 1 val / 1 unseen;
- source-group leakage: 0;
- 90 synthetic defects accepted by mock quality gate;
- 90 hard-negative normals;
- group-aware YOLO export succeeded;
- Phase-1 / Phase-2 / Phase-3 static datasets created;
- systematic mixed matrix created: 90 ordered pairs x 2 repeats = 180 images;
- Python compileall passed;
- unit tests passed.

Actual pretrained YOLO metrics must be produced on the user's CUDA environment.
