from pathlib import Path

import cv2

from aicup_pipeline.generation import DataGenerationEngine, MockPanelFactory
from aicup_pipeline.utils import read_jsonl


def test_generation_contract(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    MockPanelFactory(width=384, height=256, seed=7).write_dataset(clean_dir, 3)
    outputs = DataGenerationEngine(seed=7).generate_dataset(
        clean_dir=clean_dir,
        output_dir=tmp_path / "generated",
        count=10,
        defect_types=["micro_crack", "dead_cell", "finger_failure", "pid", "hotspot", "broken_cell", "solder_failure", "snail_trail", "delamination", "discoloration"],
        train_ratio=0.8,
    )
    rows = read_jsonl(outputs["manifest"])
    assert len(rows) == 10
    assert outputs["coco"].exists()
    for row in rows:
        assert Path(row["image_path"]).exists()
        assert Path(row["mask_path"]).exists()
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        assert mask is not None and int((mask > 0).sum()) > 0


def test_repaired_generator_morphologies(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean_v2"
    clean_path = MockPanelFactory(width=768, height=512, seed=19).write_dataset(clean_dir, 1)[0]
    clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
    assert clean is not None
    engine = DataGenerationEngine(seed=19)

    finger = engine.synthesize(clean, "finger_failure")
    assert finger.synthesis_method == "electrode_interruption_v2"
    assert 1 <= finger.parameters["line_count"] <= 4
    assert int((finger.mask > 0).sum()) > 0

    pid = engine.synthesize(clean, "pid")
    assert pid.synthesis_method == "multi_cell_edge_degradation_v2"
    x1, y1, x2, y2 = pid.bbox_xyxy
    assert (x2 - x1) > 80 or (y2 - y1) > 100
    assert pid.parameters["depth_cells"] >= 2

    crack = engine.synthesize(clean, "micro_crack")
    assert crack.synthesis_method == "procedural_branched_crack_v2"
    assert crack.parameters["length"] > 40


def test_additional_five_generators(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean2"
    clean_path = MockPanelFactory(seed=23).write_dataset(clean_dir, 1)[0]
    clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
    assert clean is not None
    engine = DataGenerationEngine(seed=29)
    expected_methods = {
        "broken_cell": "broken_cell_fragment_v2",
        "solder_failure": "busbar_solder_contact_dropout_v1",
        "snail_trail": "serpentine_stain_path_v1",
        "delamination": "soft_irregular_delamination_v1",
        "discoloration": "rgb_yellowing_oxidation_v1",
    }
    for name, method in expected_methods.items():
        sample = engine.synthesize(clean, name)
        assert sample.synthesis_method == method
        assert int((sample.mask > 0).sum()) > 0
        x1, y1, x2, y2 = sample.bbox_xyxy
        assert x2 > x1 and y2 > y1
    color = engine.synthesize(clean, "discoloration")
    assert color.image.ndim == 3 and color.image.shape[2] == 3


def test_v06_robustness_metadata_and_hard_negatives(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean_v06"
    MockPanelFactory(width=384, height=256, seed=31).write_dataset(clean_dir, 3)
    engine = DataGenerationEngine(seed=31)
    robust = {
        "enabled": True,
        "weak_defect_probability": 1.0,
        "weak_defect_keep_range": [0.45, 0.45],
        "local_scale_choices": [0.75],
        "noise_probability": 1.0,
        "noise_std_range": [2.0, 2.0],
        "illumination_gradient_probability": 1.0,
        "illumination_gradient_strength_range": [0.08, 0.08],
        "vignetting_probability": 1.0,
        "vignetting_strength_range": [0.08, 0.08],
        "banding_probability": 1.0,
        "banding_amplitude_range": [2.0, 2.0],
        "affine_probability": 1.0,
        "affine_rotation_deg_range": [0.5, 0.5],
        "affine_translate_fraction_range": [0.0, 0.0],
        "affine_scale_range": [1.0, 1.0],
        "mixed_defect_probability": 0.0,
    }
    outputs = engine.generate_dataset(
        clean_dir=clean_dir,
        output_dir=tmp_path / "robust_generated",
        count=10,
        defect_types=["micro_crack", "dead_cell", "finger_failure", "pid", "hotspot", "broken_cell", "solder_failure", "snail_trail", "delamination", "discoloration"],
        train_ratio=0.8,
        robustness=robust,
    )
    rows = read_jsonl(outputs["manifest"])
    assert all(r["parameters"].get("robustness_enabled") is True for r in rows)
    for row in rows:
        degradations = row["parameters"].get("robustness_degradations", [])
        assert "noise" in degradations
        assert "illumination_gradient" in degradations
        assert "vignetting" in degradations
        assert "banding" in degradations
        assert "affine" in degradations
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        assert mask is not None and int((mask > 0).sum()) > 0
    hn = engine.generate_hard_negatives(clean_dir, tmp_path / "hard_neg", 5, robust)
    hard = read_jsonl(hn)
    assert len(hard) == 5
    assert all(r["defect_type"] == "normal" for r in hard)
