from __future__ import annotations

import json
import math
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .contracts import Artifact, RunContext, StageResult
from .generation import DEFECT_KNOWLEDGE, DataGenerationEngine, MockPanelFactory
from .utils import (
    ensure_dir,
    iter_images,
    read_json,
    read_jsonl,
    safe_relpath,
    seed_everything,
    write_json,
    write_jsonl,
)
from .vlm import build_vlm_client


class Agent(ABC):
    name: str
    dependencies: tuple[str, ...] = ()

    @abstractmethod
    def run(self, context: RunContext) -> StageResult:
        raise NotImplementedError


def _artifact(name: str, path: Path, media_type: str, **metadata: Any) -> Artifact:
    return Artifact(name=name, path=str(path.resolve()), media_type=media_type, metadata=metadata)


def _dhash(image: np.ndarray) -> int:
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def _hamming(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def _bbox_iou(left: list[int], right: list[int]) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    intersection = iw * ih
    left_area = max(0, lx2 - lx1) * max(0, ly2 - ly1)
    right_area = max(0, rx2 - rx1) * max(0, ry2 - ry1)
    union = left_area + right_area - intersection
    return float(intersection / union) if union > 0 else 0.0


class BootstrapDataAgent(Agent):
    name = "00_bootstrap_data"

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        cfg = context.config.get("dataset", {})
        input_dir_value = cfg.get("input_dir")
        input_paths: list[Path] = []
        source_mode = "mock"

        if input_dir_value:
            input_dir = Path(str(input_dir_value)).expanduser()
            input_paths = list(iter_images(input_dir))
            if input_paths:
                source_mode = "external"

        if not input_paths:
            clean_dir = ensure_dir(stage_dir / "clean")
            width, height = cfg.get("image_size", [768, 512])
            rows, cols = cfg.get("grid", [6, 12])
            factory = MockPanelFactory(
                width=int(width),
                height=int(height),
                grid_rows=int(rows),
                grid_cols=int(cols),
                seed=int(context.config.get("run", {}).get("seed", 42)),
            )
            input_paths = factory.write_dataset(clean_dir, int(cfg.get("bootstrap_count", 10)))

        manifest_rows = [
            {
                "image_path": str(path.resolve()),
                "source_mode": source_mode,
                "file_name": path.name,
            }
            for path in input_paths
        ]
        manifest = write_jsonl(stage_dir / "clean_manifest.jsonl", manifest_rows)
        return StageResult(
            artifacts={
                "clean_manifest": _artifact("clean_manifest", manifest, "application/x-ndjson"),
                "clean_images_dir": _artifact(
                    "clean_images_dir", input_paths[0].parent, "inode/directory", source_mode=source_mode
                ),
            },
            metrics={"clean_image_count": len(input_paths), "source_mode": source_mode},
            notes=[
                "External images are referenced in place; mock EL panels are generated only when no input images exist."
            ],
        )


class DataProfileAgent(Agent):
    name = "01_data_profile"
    dependencies = ("00_bootstrap_data",)

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        rows = read_jsonl(context.require_artifact("00_bootstrap_data", "clean_manifest"))
        stats: list[dict[str, Any]] = []
        for row in rows:
            image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Unreadable image: {row['image_path']}")
            stats.append(
                {
                    "image_path": row["image_path"],
                    "width": int(image.shape[1]),
                    "height": int(image.shape[0]),
                    "mean": float(image.mean()),
                    "std": float(image.std()),
                    "p01": float(np.percentile(image, 1)),
                    "p99": float(np.percentile(image, 99)),
                    "laplacian_variance": float(cv2.Laplacian(image, cv2.CV_64F).var()),
                }
            )
        widths = [item["width"] for item in stats]
        heights = [item["height"] for item in stats]
        report = {
            "count": len(stats),
            "widths": sorted(set(widths)),
            "heights": sorted(set(heights)),
            "mean_intensity": float(np.mean([item["mean"] for item in stats])),
            "mean_contrast": float(np.mean([item["std"] for item in stats])),
            "images": stats,
            "schema_contract": {
                "image": "8-bit grayscale or RGB; downstream converts to grayscale for smoke baseline",
                "annotation": "bbox_xyxy + defect_type + severity + root-cause fields",
            },
        }
        report_path = write_json(stage_dir / "profile.json", report)
        return StageResult(
            artifacts={"profile": _artifact("profile", report_path, "application/json")},
            metrics={
                "image_count": len(stats),
                "unique_resolutions": len(set(zip(widths, heights))),
                "mean_intensity": round(report["mean_intensity"], 3),
            },
        )


class GenerationAgent(Agent):
    name = "02_generate_synthetic"
    dependencies = ("00_bootstrap_data", "01_data_profile")

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        cfg = context.config.get("generation", {})
        dataset_cfg = context.config.get("dataset", {})
        rows, cols = dataset_cfg.get("grid", [6, 12])
        engine = DataGenerationEngine(
            grid_rows=int(rows),
            grid_cols=int(cols),
            seed=int(context.config.get("run", {}).get("seed", 42)),
        )
        clean_dir = context.require_artifact("00_bootstrap_data", "clean_images_dir")
        classes = list(cfg.get("classes", list(DEFECT_KNOWLEDGE)))
        outputs = engine.generate_dataset(
            clean_dir=clean_dir,
            output_dir=stage_dir,
            count=int(cfg.get("count", 50)),
            defect_types=classes,
            train_ratio=float(cfg.get("train_ratio", 0.8)),
            robustness=cfg.get("robustness", {}),
        )
        hard_negative_manifest = None
        robustness_cfg = cfg.get("robustness", {})
        hard_negative_count = int(robustness_cfg.get("hard_negative_count", 0)) if robustness_cfg else 0
        if bool(robustness_cfg.get("enabled", False)) and hard_negative_count > 0:
            hard_negative_manifest = engine.generate_hard_negatives(
                clean_dir=clean_dir,
                output_dir=stage_dir / "hard_negatives",
                count=hard_negative_count,
                robustness=robustness_cfg,
            )
        records = read_jsonl(outputs["manifest"])
        counts = {name: 0 for name in classes}
        for record in records:
            counts[record["defect_type"]] = counts.get(record["defect_type"], 0) + 1
        return StageResult(
            artifacts={
                "raw_manifest": _artifact("raw_manifest", outputs["manifest"], "application/x-ndjson"),
                "coco": _artifact("coco", outputs["coco"], "application/json"),
                "raw_vlm_instructions": _artifact(
                    "raw_vlm_instructions", outputs["vlm_instructions"], "application/x-ndjson"
                ),
                "dataset_card": _artifact("dataset_card", outputs["dataset_card"], "application/json"),
                "synthetic_images_dir": _artifact("synthetic_images_dir", outputs["images_dir"], "inode/directory"),
                "synthetic_masks_dir": _artifact("synthetic_masks_dir", outputs["masks_dir"], "inode/directory"),
                **({"hard_negative_manifest": _artifact("hard_negative_manifest", hard_negative_manifest, "application/x-ndjson")} if hard_negative_manifest else {}),
            },
            metrics={"generated_count": len(records), "hard_negative_count": hard_negative_count, **{f"class_{key}": value for key, value in counts.items()}},
            notes=["Image, mask, COCO, and VLM instruction artifacts are emitted atomically from one source record."],
        )


class QualityGateAgent(Agent):
    name = "03_quality_gate"
    dependencies = ("02_generate_synthetic",)

    AREA_RANGES = {
        "micro_crack": (0.00003, 0.025),
        "dead_cell": (0.004, 0.055),
        "finger_failure": (0.00003, 0.018),
        "pid": (0.008, 0.22),
        "hotspot": (0.0002, 0.028),
        "broken_cell": (0.0012, 0.025),
        "solder_failure": (0.00005, 0.020),
        "snail_trail": (0.00005, 0.025),
        "delamination": (0.004, 0.120),
        "discoloration": (0.006, 0.080),
    }

    @staticmethod
    def _roi_crop(
        image: np.ndarray,
        bbox: list[int],
        output_path: Path,
        padding_ratio: float,
        min_context_px: int,
        output_size: int,
    ) -> Path:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = image.shape[:2]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = max(min_context_px, int(round(bw * padding_ratio)))
        pad_y = max(min_context_px, int(round(bh * padding_ratio)))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half = max(bw / 2 + pad_x, bh / 2 + pad_y)
        rx1 = max(0, int(round(cx - half)))
        ry1 = max(0, int(round(cy - half)))
        rx2 = min(w, int(round(cx + half)))
        ry2 = min(h, int(round(cy + half)))
        crop = image[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            crop = image
        interp = cv2.INTER_CUBIC if max(crop.shape[:2]) < output_size else cv2.INTER_AREA
        crop = cv2.resize(crop, (output_size, output_size), interpolation=interp)
        ensure_dir(output_path.parent)
        cv2.imwrite(str(output_path), crop)
        return output_path

    @staticmethod
    def _rejection_reasons(
        *,
        valid_bbox: bool,
        heuristic_score: float,
        min_score: float,
        expected_type: str,
        vlm_result: dict[str, Any],
    ) -> list[str]:
        reasons: list[str] = []
        if not valid_bbox:
            reasons.append("invalid_bbox")
        if heuristic_score < min_score:
            reasons.append("low_heuristic_score")
        predicted = str(vlm_result.get("predicted_type", "unknown"))
        if predicted == "unknown":
            reasons.append("vlm_unknown")
        elif predicted != expected_type:
            reasons.append("vlm_label_mismatch")
        if not bool(vlm_result.get("quality_ok", False)):
            reasons.append("vlm_quality_not_ok")
        return reasons

    @staticmethod
    def _record_from_sample(
        sample: Any,
        *,
        record_id: int,
        source_image: Path,
        image_path: Path,
        mask_path: Path,
        split: str = "train",
    ) -> dict[str, Any]:
        x1, y1, x2, y2 = sample.bbox_xyxy
        knowledge = DEFECT_KNOWLEDGE[sample.defect_type]
        response = {
            "defects": [
                {
                    "type": sample.defect_type,
                    "bbox": [x1, y1, x2, y2],
                    "severity": sample.severity,
                    "confidence": 1.0,
                    "visual_evidence": knowledge["visual_evidence"],
                    "root_cause": {
                        "primary": knowledge["primary"],
                        "alternatives": knowledge["alternatives"],
                        "reasoning": (
                            f"合成標籤為 {knowledge['label_zh']}；影像證據為："
                            f"{knowledge['visual_evidence']}"
                        ),
                        "knowledge_refs": [f"seed-taxonomy:{sample.defect_type}"],
                    },
                }
            ]
        }
        return {
            "id": record_id,
            "image_path": str(image_path.resolve()),
            "mask_path": str(mask_path.resolve()),
            "source_image": str(source_image.resolve()),
            "width": int(sample.image.shape[1]),
            "height": int(sample.image.shape[0]),
            "split": split,
            "defect_type": sample.defect_type,
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_coco": [x1, y1, x2 - x1, y2 - y1],
            "severity": sample.severity,
            "synthesis_method": sample.synthesis_method,
            "parameters": {**sample.parameters, "quality_regenerated": True},
            "expected_output": response,
        }

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        initial_records = read_jsonl(context.require_artifact("02_generate_synthetic", "raw_manifest"))
        cfg = context.config.get("quality", {})
        min_score = float(cfg.get("min_score", 0.52))
        duplicate_hamming = int(cfg.get("duplicate_hamming", 2))
        roi_padding_ratio = float(cfg.get("roi_padding_ratio", 1.5))
        roi_min_context_px = int(cfg.get("roi_min_context_px", 28))
        roi_output_size = int(cfg.get("roi_output_size", 384))
        min_per_class = int(cfg.get("min_accepted_per_class", 0))
        max_regen_rounds = int(cfg.get("max_regeneration_rounds", 0))
        regen_batch_size = int(cfg.get("regenerate_batch_size", 4))
        fail_on_quota_shortfall = bool(cfg.get("fail_on_quota_shortfall", False))

        classes = sorted(set(item["defect_type"] for item in initial_records))
        expected_lookup = {str(Path(row["image_path"]).resolve()): row["defect_type"] for row in initial_records}
        vlm = build_vlm_client(cfg.get("vlm", {"mode": "mock"}), expected_lookup=expected_lookup)

        seen_hashes: list[int] = []
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        evaluated_records: list[dict[str, Any]] = []
        roi_dir = ensure_dir(stage_dir / "roi_crops")

        def evaluate_record(record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
            image = cv2.imread(record["image_path"], cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(record["mask_path"], cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                raise ValueError(f"Unreadable synthetic pair: {record['image_path']}")
            binary = mask > 0
            bbox = record["bbox_xyxy"]
            x1, y1, x2, y2 = [int(value) for value in bbox]
            valid_bbox = 0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]

            area_ratio = float(binary.mean())
            low, high = self.AREA_RANGES.get(record["defect_type"], (0.00002, 0.10))
            if low <= area_ratio <= high:
                area_score = 1.0
            else:
                nearest = low if area_ratio < low else high
                area_score = float(math.exp(-abs(area_ratio - nearest) / max(nearest, 1e-6)))

            dilated = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1) > 0
            ring = dilated & (~binary)
            inside_mean = float(image[binary].mean()) if np.any(binary) else float(image.mean())
            outside_mean = float(image[ring].mean()) if np.any(ring) else float(image.mean())
            contrast = abs(outside_mean - inside_mean)
            contrast_score = min(1.0, contrast / 42.0)
            sharpness = float(cv2.Laplacian(image, cv2.CV_64F).var())
            sharpness_score = min(1.0, sharpness / 180.0)

            image_hash = _dhash(image)
            duplicate = any(_hamming(image_hash, prior) <= duplicate_hamming for prior in seen_hashes)
            seen_hashes.append(image_hash)
            uniqueness_score = 0.0 if duplicate else 1.0

            heuristic_score = (
                0.20 * float(valid_bbox)
                + 0.25 * area_score
                + 0.30 * contrast_score
                + 0.10 * sharpness_score
                + 0.15 * uniqueness_score
            )

            roi_path = self._roi_crop(
                image,
                bbox,
                roi_dir / f"{Path(record['image_path']).stem}_roi.png",
                roi_padding_ratio,
                roi_min_context_px,
                roi_output_size,
            )
            vlm_result = vlm.classify_for_quality(
                image_path=record["image_path"],
                roi_path=roi_path,
                expected_type=record["defect_type"],
                allowed_types=classes,
                heuristic_score=heuristic_score,
            )
            reasons = self._rejection_reasons(
                valid_bbox=valid_bbox,
                heuristic_score=heuristic_score,
                min_score=min_score,
                expected_type=record["defect_type"],
                vlm_result=vlm_result,
            )
            accepted_flag = not reasons
            enriched = dict(record)
            enriched["quality"] = {
                "accepted": accepted_flag,
                "rejection_reasons": reasons,
                "roi_path": str(roi_path.resolve()),
                "heuristic_score": round(heuristic_score, 5),
                "valid_bbox": valid_bbox,
                "area_ratio": round(area_ratio, 7),
                "area_score": round(area_score, 5),
                "contrast": round(contrast, 5),
                "contrast_score": round(contrast_score, 5),
                "sharpness": round(sharpness, 5),
                "duplicate": duplicate,
                "vlm": vlm_result,
            }
            return enriched, accepted_flag

        def evaluate_many(records: list[dict[str, Any]]) -> None:
            for record in records:
                enriched, ok = evaluate_record(record)
                evaluated_records.append(enriched)
                (accepted if ok else rejected).append(enriched)

        evaluate_many(initial_records)

        # Optional closed loop: regenerate only classes that do not meet a minimum
        # accepted quota. This prevents a global gate from silently collapsing classes.
        regenerated_records: list[dict[str, Any]] = []
        if min_per_class > 0 and max_regen_rounds > 0:
            clean_rows = read_jsonl(context.require_artifact("00_bootstrap_data", "clean_manifest"))
            clean_paths = [Path(row["image_path"]) for row in clean_rows]
            dataset_cfg = context.config.get("dataset", {})
            rows, cols = dataset_cfg.get("grid", [6, 12])
            seed = int(context.config.get("run", {}).get("seed", 42))
            engine = DataGenerationEngine(grid_rows=int(rows), grid_cols=int(cols), seed=seed + 10007)
            regen_images = ensure_dir(stage_dir / "regenerated" / "images")
            regen_masks = ensure_dir(stage_dir / "regenerated" / "masks")
            next_id = max([int(row.get("id", 0)) for row in initial_records] + [0]) + 1

            for round_index in range(1, max_regen_rounds + 1):
                accepted_counts = {
                    c: sum(
                        1 for row in accepted
                        if row["defect_type"] == c and row.get("split") == "train"
                    )
                    for c in classes
                }
                deficits = {c: max(0, min_per_class - accepted_counts[c]) for c in classes}
                if not any(deficits.values()):
                    break

                batch: list[dict[str, Any]] = []
                for class_index, defect_type in enumerate(classes):
                    deficit = deficits[defect_type]
                    if deficit <= 0:
                        continue
                    generate_n = max(deficit, regen_batch_size)
                    for j in range(generate_n):
                        source = clean_paths[(round_index * 97 + class_index * 13 + j) % len(clean_paths)]
                        clean = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                        if clean is None:
                            raise ValueError(f"Unreadable clean image for regeneration: {source}")
                        sample = engine.synthesize(clean, defect_type)
                        stem = f"regen_r{round_index}_{next_id:05d}_{defect_type}_train"
                        image_path = regen_images / f"{stem}.png"
                        mask_path = regen_masks / f"{stem}_mask.png"
                        cv2.imwrite(str(image_path), sample.image)
                        cv2.imwrite(str(mask_path), sample.mask)
                        row = self._record_from_sample(
                            sample,
                            record_id=next_id,
                            source_image=source,
                            image_path=image_path,
                            mask_path=mask_path,
                            split="train",
                        )
                        row["regeneration_round"] = round_index
                        batch.append(row)
                        regenerated_records.append(row)
                        next_id += 1
                evaluate_many(batch)

        per_class: dict[str, dict[str, Any]] = {}
        for defect_type in classes:
            rows = [row for row in evaluated_records if row["defect_type"] == defect_type]
            acc = [row for row in rows if row["quality"]["accepted"]]
            rej = [row for row in rows if not row["quality"]["accepted"]]
            acc_train = [row for row in acc if row.get("split") == "train"]
            acc_eval = [row for row in acc if row.get("split") == "test"]
            reason_counts: dict[str, int] = {}
            predicted_counts: dict[str, int] = {}
            for row in rej:
                for reason in row["quality"].get("rejection_reasons", []):
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                predicted = str(row["quality"]["vlm"].get("predicted_type", "unknown"))
                predicted_counts[predicted] = predicted_counts.get(predicted, 0) + 1
            per_class[defect_type] = {
                "evaluated": len(rows),
                "accepted": len(acc),
                "accepted_train": len(acc_train),
                "accepted_eval": len(acc_eval),
                "rejected": len(rej),
                "acceptance_rate": len(acc) / max(1, len(rows)),
                "train_quota": min_per_class,
                "quota": min_per_class,
                "quota_met": len(acc_train) >= min_per_class if min_per_class > 0 else True,
                "rejection_reasons": dict(sorted(reason_counts.items())),
                "rejected_vlm_predictions": dict(sorted(predicted_counts.items())),
            }

        # Full VLM confusion matrix, including accepted predictions and unknown.
        predicted_labels = sorted(set(classes) | {
            str(row["quality"]["vlm"].get("predicted_type", "unknown")) for row in evaluated_records
        } | {"unknown"})
        confusion_matrix = {
            expected: {predicted: 0 for predicted in predicted_labels}
            for expected in classes
        }
        for row in evaluated_records:
            expected = str(row["defect_type"])
            predicted = str(row["quality"]["vlm"].get("predicted_type", "unknown"))
            if predicted not in confusion_matrix[expected]:
                confusion_matrix[expected][predicted] = 0
            confusion_matrix[expected][predicted] += 1

        subtype_stats: dict[str, dict[str, dict[str, Any]]] = {}
        for row in evaluated_records:
            subtype = str(row.get("parameters", {}).get("subtype", "")).strip()
            if not subtype:
                continue
            defect_type = str(row["defect_type"])
            bucket = subtype_stats.setdefault(defect_type, {}).setdefault(
                subtype, {"evaluated": 0, "accepted": 0, "rejected": 0, "predictions": {}}
            )
            bucket["evaluated"] += 1
            if row["quality"]["accepted"]:
                bucket["accepted"] += 1
            else:
                bucket["rejected"] += 1
            pred = str(row["quality"]["vlm"].get("predicted_type", "unknown"))
            bucket["predictions"][pred] = bucket["predictions"].get(pred, 0) + 1
        for defect_type, subtypes in subtype_stats.items():
            for subtype, bucket in subtypes.items():
                bucket["acceptance_rate"] = bucket["accepted"] / max(1, bucket["evaluated"])
                bucket["predictions"] = dict(sorted(bucket["predictions"].items()))

        robustness_stats: dict[str, dict[str, Any]] = {}
        for row in evaluated_records:
            params = row.get("parameters", {})
            labels = [str(params.get("robustness_profile", "nominal"))]
            for degradation in params.get("robustness_degradations", []) or []:
                labels.append(str(degradation))
            if params.get("robustness_secondary_type"):
                labels.append("mixed:" + str(params.get("robustness_secondary_type")))
            scale = params.get("robustness_scale")
            if scale is not None:
                scale=float(scale)
                labels.append("scale:small" if scale < 0.8 else "scale:large" if scale > 1.15 else "scale:nominal")
            for label in sorted(set(labels)):
                bucket=robustness_stats.setdefault(label,{"evaluated":0,"accepted":0,"rejected":0,"predictions":{}})
                bucket["evaluated"] += 1
                if row["quality"]["accepted"]: bucket["accepted"] += 1
                else: bucket["rejected"] += 1
                pred=str(row["quality"]["vlm"].get("predicted_type","unknown"))
                bucket["predictions"][pred]=bucket["predictions"].get(pred,0)+1
        for bucket in robustness_stats.values():
            bucket["acceptance_rate"] = bucket["accepted"] / max(1,bucket["evaluated"])
            bucket["predictions"] = dict(sorted(bucket["predictions"].items()))

        quota_satisfied = all(item["quota_met"] for item in per_class.values())
        accepted_path = write_jsonl(stage_dir / "accepted_manifest.jsonl", accepted)
        rejected_path = write_jsonl(stage_dir / "rejected_manifest.jsonl", rejected)
        regenerated_path = write_jsonl(stage_dir / "regenerated_manifest.jsonl", regenerated_records)
        report = {
            "initial_total": len(initial_records),
            "regenerated_total": len(regenerated_records),
            "total_evaluated": len(evaluated_records),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "acceptance_rate": len(accepted) / max(1, len(evaluated_records)),
            "class_stats": per_class,
            "class_acceptance_rate": {
                key: item["acceptance_rate"] for key, item in sorted(per_class.items())
            },
            "quota_satisfied": quota_satisfied,
            "vlm_confusion_matrix": confusion_matrix,
            "generator_subtype_stats": subtype_stats,
            "robustness_condition_stats": dict(sorted(robustness_stats.items())),
            "gate": {
                "min_score": min_score,
                "requires_vlm_label_match": True,
                "requires_vlm_quality_ok": True,
                "uses_full_image_plus_roi": True,
                "roi_padding_ratio": roi_padding_ratio,
                "roi_output_size": roi_output_size,
                "min_accepted_per_class": min_per_class,
                "max_regeneration_rounds": max_regen_rounds,
                "regenerate_batch_size": regen_batch_size,
            },
        }
        report_path = write_json(stage_dir / "quality_report.json", report)
        if not accepted:
            raise RuntimeError("Quality gate rejected every sample; inspect the generator and VLM outputs.")
        if fail_on_quota_shortfall and not quota_satisfied:
            missing = [key for key, item in per_class.items() if not item["quota_met"]]
            raise RuntimeError(f"Quality quota not met after regeneration for classes: {missing}")

        notes = [
            "Quality VLM receives both the full image and an enlarged ROI crop.",
            "Rejected records include explicit rejection_reasons and per-class prediction diagnostics.",
        ]
        if regenerated_records:
            notes.append("Class-aware regeneration was triggered for classes below the accepted-sample quota.")
        if not quota_satisfied:
            notes.append("WARNING: one or more classes still failed the accepted-sample quota; inspect quality_report.json.")

        return StageResult(
            artifacts={
                "accepted_manifest": _artifact("accepted_manifest", accepted_path, "application/x-ndjson"),
                "rejected_manifest": _artifact("rejected_manifest", rejected_path, "application/x-ndjson"),
                "regenerated_manifest": _artifact("regenerated_manifest", regenerated_path, "application/x-ndjson"),
                "quality_report": _artifact("quality_report", report_path, "application/json"),
                "roi_crops_dir": _artifact("roi_crops_dir", roi_dir, "inode/directory"),
            },
            metrics={
                "accepted": len(accepted),
                "rejected": len(rejected),
                "acceptance_rate": round(report["acceptance_rate"], 5),
                "regenerated": len(regenerated_records),
                "quota_satisfied": quota_satisfied,
            },
            notes=notes,
        )


class VLMInstructionAgent(Agent):
    name = "04_vlm_instruction_data"
    dependencies = ("03_quality_gate",)

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        records = read_jsonl(context.require_artifact("03_quality_gate", "accepted_manifest"))
        rows = []
        for record in records:
            rows.append(
                {
                    "id": Path(record["image_path"]).stem,
                    "image": record["image_path"],
                    "instruction": (
                        "請依影像證據辨識太陽能板瑕疵，並以 JSON 輸出 type、bbox、severity、"
                        "confidence、visual_evidence、root_cause.primary、alternatives、reasoning、knowledge_refs。"
                    ),
                    "response": record["expected_output"],
                    "metadata": {
                        "split": record["split"],
                        "synthetic": True,
                        "quality_score": record["quality"]["heuristic_score"],
                    },
                }
            )
        train_rows = [row for row in rows if row["metadata"]["split"] == "train"]
        test_rows = [row for row in rows if row["metadata"]["split"] == "test"]
        all_path = write_jsonl(stage_dir / "vlm_instructions.accepted.jsonl", rows)
        train_path = write_jsonl(stage_dir / "vlm_train.jsonl", train_rows)
        test_path = write_jsonl(stage_dir / "vlm_eval.jsonl", test_rows)
        return StageResult(
            artifacts={
                "vlm_all": _artifact("vlm_all", all_path, "application/x-ndjson"),
                "vlm_train": _artifact("vlm_train", train_path, "application/x-ndjson"),
                "vlm_eval": _artifact("vlm_eval", test_path, "application/x-ndjson"),
            },
            metrics={"instruction_count": len(rows), "train_count": len(train_rows), "eval_count": len(test_rows)},
        )


class RAGBuilderAgent(Agent):
    name = "05_build_rag"

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        rag_cfg = context.config.get("rag", {})
        source = Path(
            str(rag_cfg.get("knowledge_path", context.project_root / "data" / "knowledge" / "pv_failure_seed.jsonl"))
        )
        entries = read_jsonl(source)
        texts = [
            " ".join(
                [
                    str(entry.get("defect_type", "")),
                    str(entry.get("label_zh", "")),
                    " ".join(entry.get("visual_signs", [])),
                    str(entry.get("primary_cause", "")),
                    " ".join(entry.get("alternative_causes", [])),
                    " ".join(entry.get("differentiators", [])),
                ]
            )
            for entry in entries
        ]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
        matrix = vectorizer.fit_transform(texts)
        bundle = {"entries": entries, "vectorizer": vectorizer, "matrix": matrix}
        index_path = stage_dir / "rag_index.joblib"
        joblib.dump(bundle, index_path)
        snapshot = write_json(stage_dir / "knowledge_snapshot.json", entries)
        return StageResult(
            artifacts={
                "rag_index": _artifact("rag_index", index_path, "application/octet-stream"),
                "knowledge_snapshot": _artifact("knowledge_snapshot", snapshot, "application/json"),
            },
            metrics={"knowledge_entries": len(entries), "vocabulary_size": len(vectorizer.vocabulary_)},
        )


def _load_clean_bank(manifest_path: Path) -> tuple[np.ndarray, list[str]]:
    rows = read_jsonl(manifest_path)
    images: list[np.ndarray] = []
    paths: list[str] = []
    target_shape: tuple[int, int] | None = None
    for row in rows:
        image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        if target_shape is None:
            target_shape = image.shape
        if image.shape != target_shape:
            image = cv2.resize(image, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)
        images.append(image)
        paths.append(row["image_path"])
    if not images:
        raise RuntimeError("No clean reference images available.")
    return np.stack(images), paths


def _nearest_reference(image: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, int]:
    if image.shape != bank.shape[1:]:
        image = cv2.resize(image, (bank.shape[2], bank.shape[1]), interpolation=cv2.INTER_AREA)
    small_image = cv2.resize(image, (96, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    # v0.6: compare standardized low-resolution structure so global exposure/gamma shifts
    # do not dominate clean-reference selection.
    si = (small_image - float(np.median(small_image))) / max(float(np.std(small_image)), 1.0)
    errors: list[float] = []
    for reference in bank:
        small_ref = cv2.resize(reference, (96, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        sr = (small_ref - float(np.median(small_ref))) / max(float(np.std(small_ref)), 1.0)
        # Trim the largest residuals so the synthetic defect itself does not dominate reference selection.
        diff = np.square(sr - si).ravel()
        cutoff = max(1, int(diff.size * 0.94))
        errors.append(float(np.partition(diff, cutoff - 1)[:cutoff].mean()))
    index = int(np.argmin(errors))
    return bank[index], index


def _remove_small_components(binary: np.ndarray, min_area: int = 5) -> tuple[np.ndarray, int]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    output = np.zeros_like(binary, dtype=np.uint8)
    kept = 0
    for component in range(1, count):
        if int(stats[component, cv2.CC_STAT_AREA]) >= min_area:
            output[labels == component] = 1
            kept += 1
    return output, kept


def _anomaly_features(
    image: np.ndarray,
    bank: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, list[int], np.ndarray, dict[str, float], int]:
    # Keep chroma when available (needed for RGB yellowing) but use a grayscale
    # reference bank for the common EL-like geometry.
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    else:
        gray = image
        saturation = np.zeros_like(gray, dtype=np.float32)
    reference, ref_index = _nearest_reference(gray, bank)
    # v0.6 photometric normalization: align robust intensity percentiles before
    # subtraction. This models exposure/gamma compensation used in real EL pipelines.
    g10, g90 = [float(x) for x in np.percentile(gray, [10, 90])]
    r10, r90 = [float(x) for x in np.percentile(reference, [10, 90])]
    scale = (r90 - r10) / max(g90 - g10, 1.0)
    gray_norm = np.clip((gray.astype(np.float32) - g10) * scale + r10, 0, 255)
    # Mild denoising suppresses sensor noise while preserving defect morphology.
    gray_work = cv2.GaussianBlur(gray_norm, (0, 0), sigmaX=0.55)
    ref_work = cv2.GaussianBlur(reference.astype(np.float32), (0, 0), sigmaX=0.55)
    diff = ref_work - gray_work
    # Bidirectional luminance residual + chroma residual allows the smoke adapter
    # to localize dark defects, bright delamination, and RGB discoloration.
    positive = np.maximum(np.abs(diff), saturation)
    binary = (positive >= threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    binary, component_count = _remove_small_components(binary, min_area=5)
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        max_pos = np.unravel_index(int(np.argmax(positive)), positive.shape)
        y0, x0 = int(max_pos[0]), int(max_pos[1])
        binary[max(0, y0 - 2) : y0 + 3, max(0, x0 - 2) : x0 + 3] = 1
        ys, xs = np.where(binary > 0)
        component_count = 1

    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
    bbox = [x1, y1, x2, y2]
    area = float(len(xs))
    image_area = float(gray.shape[0] * gray.shape[1])
    bbox_area = float(max(1, (x2 - x1) * (y2 - y1)))
    fill_ratio = area / bbox_area
    aspect = float((x2 - x1) / max(1, y2 - y1))

    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    if len(coords) >= 3:
        covariance = np.cov(coords, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        principal = eigenvectors[:, order[0]]
        linearity = float((eigenvalues[0] + 1e-6) / (eigenvalues[1] + 1e-6))
        axis_alignment = float(max(abs(principal[0]), abs(principal[1])))
    else:
        linearity = 1.0
        axis_alignment = 1.0

    crop = binary[y1:y2, x1:x2]
    border = np.zeros_like(crop, dtype=bool)
    border_width = max(1, int(min(crop.shape) * 0.18))
    border[:border_width, :] = True
    border[-border_width:, :] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True
    center = ~border
    border_density = float(crop[border].mean()) if np.any(border) else 0.0
    center_density = float(crop[center].mean()) if np.any(center) else 0.0

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
    compactness = float(4.0 * math.pi * area / max(perimeter * perimeter, 1.0))
    horizontal_peak = float(crop.sum(axis=1).max() / max(area, 1.0))
    vertical_peak = float(crop.sum(axis=0).max() / max(area, 1.0))
    anomaly_values = positive[binary > 0]

    feature_map = {
        "pixel_area_ratio": area / image_area,
        "bbox_area_ratio": bbox_area / image_area,
        "fill_ratio": fill_ratio,
        "log_aspect": float(math.log(max(aspect, 1e-4))),
        "component_count": float(component_count),
        "contrast_mean": float(anomaly_values.mean()) if len(anomaly_values) else 0.0,
        "contrast_max": float(anomaly_values.max()) if len(anomaly_values) else 0.0,
        "linearity_log": float(math.log1p(linearity)),
        "axis_alignment": axis_alignment,
        "border_density": border_density,
        "center_density": center_density,
        "border_center_delta": border_density - center_density,
        "compactness": compactness,
        "horizontal_peak": horizontal_peak,
        "vertical_peak": vertical_peak,
    }
    feature_vector = np.array(list(feature_map.values()), dtype=np.float32)
    return feature_vector, bbox, binary, feature_map, ref_index


def _predict_with_rejection(
    classifier: RandomForestClassifier,
    vector: np.ndarray,
    defect_threshold: float,
) -> tuple[str, float, float, dict[str, float]]:
    """Return label, selected confidence, defect score, and class probabilities.

    v0.7 explicitly models ``normal``.  The decision threshold is applied to
    P(any defect)=1-P(normal), which is easier to calibrate against normal hard
    negatives than the raw maximum class probability.
    """
    probs = classifier.predict_proba(vector.reshape(1, -1))[0]
    prob_map = {str(c): float(p) for c, p in zip(classifier.classes_, probs)}
    normal_prob = float(prob_map.get('normal', 0.0))
    defect_score = 1.0 - normal_prob
    defect_classes = [c for c in classifier.classes_ if str(c) != 'normal']
    if not defect_classes or defect_score < defect_threshold:
        return 'normal', normal_prob, defect_score, prob_map
    predicted = max(defect_classes, key=lambda c: prob_map[str(c)])
    return str(predicted), float(prob_map[str(predicted)]), defect_score, prob_map


class DetectorTrainerAgent(Agent):
    name = "06_train_smoke_detector"
    dependencies = ("00_bootstrap_data", "02_generate_synthetic", "03_quality_gate")

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        cfg = context.config.get("detector", {})
        threshold = float(cfg.get("anomaly_threshold", 18.0))
        seed = int(context.config.get("run", {}).get("seed", 42))
        bank, bank_paths = _load_clean_bank(context.require_artifact("00_bootstrap_data", "clean_manifest"))
        defect_records = [
            row for row in read_jsonl(context.require_artifact("03_quality_gate", "accepted_manifest"))
            if row["split"] == "train"
        ]
        hard_manifest = context.state.get("02_generate_synthetic", StageResult()).artifacts.get("hard_negative_manifest")
        hard_rows = read_jsonl(Path(hard_manifest.path)) if hard_manifest is not None else []

        normal_train_fraction = float(cfg.get("normal_train_fraction", 0.60))
        normal_mining_fraction = float(cfg.get("normal_mining_fraction", 0.20))
        n = len(hard_rows)
        n_train = min(n, int(round(n * normal_train_fraction)))
        n_mine = min(max(0, n - n_train), int(round(n * normal_mining_fraction)))
        normal_train = hard_rows[:n_train]
        normal_mine = hard_rows[n_train:n_train+n_mine]
        normal_calib = hard_rows[n_train+n_mine:]

        features: list[np.ndarray] = []
        labels: list[str] = []
        diagnostics: list[dict[str, Any]] = []

        def add_record(record: dict[str, Any], label: str, source: str) -> tuple[np.ndarray, list[int], dict[str, float]] | None:
            image = cv2.imread(record["image_path"], cv2.IMREAD_UNCHANGED)
            if image is None:
                return None
            vector, bbox, _, feature_map, ref_index = _anomaly_features(image, bank, threshold)
            features.append(vector); labels.append(label)
            gt_bbox = record.get("bbox_xyxy")
            diagnostics.append({
                "image_path": record["image_path"], "label": label, "source": source,
                "predicted_bbox_from_anomaly": bbox,
                "ground_truth_bbox": gt_bbox,
                "bbox_iou": _bbox_iou(bbox, gt_bbox) if gt_bbox else None,
                "reference_index": ref_index, "features": feature_map,
            })
            return vector, bbox, feature_map

        for record in defect_records:
            add_record(record, str(record["defect_type"]), "defect_train")
        for record in normal_train:
            add_record(record, "normal", "normal_train")

        if len(set(labels)) < 2:
            raise RuntimeError("Robust detector needs defect classes plus normal training samples.")

        def fit_classifier(X: list[np.ndarray], y: list[str]) -> RandomForestClassifier:
            clf = RandomForestClassifier(
                n_estimators=int(cfg.get("n_estimators", 320)),
                max_depth=int(cfg.get("max_depth", 12)),
                min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
                max_features=cfg.get("max_features", "sqrt"),
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            )
            clf.fit(np.vstack(X), y)
            return clf

        classifier = fit_classifier(features, labels)
        mining_rounds = int(cfg.get("hard_negative_mining_rounds", 2))
        mining_repeat = int(cfg.get("hard_negative_repeat", 3))
        mined_rows: list[dict[str, Any]] = []
        remaining_mine = list(normal_mine)
        for round_idx in range(mining_rounds):
            newly_mined = []
            for record in remaining_mine:
                image = cv2.imread(record["image_path"], cv2.IMREAD_UNCHANGED)
                if image is None: continue
                vector, bbox, _, feature_map, _ = _anomaly_features(image, bank, threshold)
                probs = classifier.predict_proba(vector.reshape(1, -1))[0]
                pred = str(classifier.classes_[int(np.argmax(probs))])
                if pred != "normal":
                    newly_mined.append(record)
                    for _ in range(max(1, mining_repeat)):
                        features.append(vector.copy()); labels.append("normal")
                    mined_rows.append({"round": round_idx+1, "image_path": record["image_path"], "initial_prediction": pred, "bbox": bbox, "features": feature_map})
            if not newly_mined:
                break
            classifier = fit_classifier(features, labels)
            remaining_mine = [r for r in remaining_mine if r not in newly_mined]

        # Calibrate P(any defect) using a held-out normal subset.  Set the threshold
        # to the target-FPR upper quantile, bounded to a practical range.
        normal_scores: list[float] = []
        for record in normal_calib:
            image = cv2.imread(record["image_path"], cv2.IMREAD_UNCHANGED)
            if image is None: continue
            vector, *_ = _anomaly_features(image, bank, threshold)
            probs = classifier.predict_proba(vector.reshape(1, -1))[0]
            prob_map = {str(c): float(p) for c,p in zip(classifier.classes_, probs)}
            normal_scores.append(1.0 - float(prob_map.get("normal", 0.0)))
        target_fpr = float(cfg.get("target_normal_fpr", 0.02))
        default_reject = float(cfg.get("defect_probability_threshold", 0.60))
        if normal_scores:
            q = min(1.0, max(0.0, 1.0-target_fpr))
            calibrated = float(np.quantile(normal_scores, q, method="higher"))
            recommended_threshold = float(np.clip(max(default_reject, calibrated), 0.05, 0.99))
        else:
            recommended_threshold = default_reject
        # Do not silently sacrifice defect recall merely to satisfy a tiny held-out
        # normal calibration pool.  The fixed operating threshold remains the
        # default; users can enable the calibrated recommendation explicitly after
        # reviewing the threshold sweep on a larger validation set.
        use_calibrated = bool(cfg.get("use_calibrated_threshold", False))
        defect_probability_threshold = recommended_threshold if use_calibrated else default_reject
        calib_fp = sum(score >= defect_probability_threshold for score in normal_scores)
        calibration = {
            "normal_train": len(normal_train), "normal_mining": len(normal_mine), "normal_calibration": len(normal_scores),
            "mined_false_positives": len(mined_rows), "target_normal_fpr": target_fpr,
            "configured_threshold": default_reject, "recommended_calibrated_threshold": recommended_threshold,
            "use_calibrated_threshold": use_calibrated, "defect_probability_threshold": defect_probability_threshold,
            "calibration_false_positive_rate": calib_fp/max(1,len(normal_scores)),
            "normal_defect_scores": normal_scores,
        }

        bundle = {
            "classifier": classifier, "clean_bank": bank, "clean_bank_paths": bank_paths,
            "anomaly_threshold": threshold, "defect_probability_threshold": defect_probability_threshold,
            "feature_names": list(diagnostics[0]["features"].keys()),
            "adapter": "v0.7 normal-aware robust reference-RF with hard-negative mining + calibration",
            "calibration": calibration,
        }
        model_path = stage_dir / "robust_detector.joblib"
        joblib.dump(bundle, model_path, compress=3)
        diagnostics_path = write_jsonl(stage_dir / "train_diagnostics.jsonl", diagnostics)
        mined_path = write_jsonl(stage_dir / "hard_negative_mining.jsonl", mined_rows)
        calibration_path = write_json(stage_dir / "detector_calibration.json", calibration)
        defect_ious = [row["bbox_iou"] for row in diagnostics if row["bbox_iou"] is not None]
        mean_train_iou = float(np.mean(defect_ious)) if defect_ious else 0.0
        return StageResult(
            artifacts={
                "detector_model": _artifact("detector_model", model_path, "application/octet-stream"),
                "train_diagnostics": _artifact("train_diagnostics", diagnostics_path, "application/x-ndjson"),
                "hard_negative_mining": _artifact("hard_negative_mining", mined_path, "application/x-ndjson"),
                "detector_calibration": _artifact("detector_calibration", calibration_path, "application/json"),
            },
            metrics={
                "train_samples": len(features), "train_classes": len(set(labels)),
                "normal_train_samples": len(normal_train), "mined_hard_negatives": len(mined_rows),
                "defect_probability_threshold": round(defect_probability_threshold,5),
                "calibration_fpr": round(calibration["calibration_false_positive_rate"],5),
                "mean_train_bbox_iou": round(mean_train_iou,5),
            },
            notes=["v0.7 explicitly trains a normal class, mines false-positive hard negatives, and calibrates a defect-probability rejection threshold."],
        )


class InferenceAgent(Agent):
    name = "07_detector_inference"
    dependencies = ("03_quality_gate", "06_train_smoke_detector")

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        overlay_dir = ensure_dir(stage_dir / "overlays")
        bundle = joblib.load(context.require_artifact("06_train_smoke_detector", "detector_model"))
        classifier: RandomForestClassifier = bundle["classifier"]
        bank: np.ndarray = bundle["clean_bank"]
        threshold = float(bundle["anomaly_threshold"])
        defect_threshold = float(bundle.get("defect_probability_threshold", 0.60))
        records = [row for row in read_jsonl(context.require_artifact("03_quality_gate", "accepted_manifest")) if row["split"] == "test"]
        if not records: raise RuntimeError("No accepted test samples remain after quality filtering.")
        predictions: list[dict[str, Any]] = []
        normal_rejections = 0
        for record in records:
            image = cv2.imread(record["image_path"], cv2.IMREAD_UNCHANGED)
            if image is None: continue
            vector, bbox, binary, feature_map, ref_index = _anomaly_features(image, bank, threshold)
            predicted_type, confidence, defect_score, prob_map = _predict_with_rejection(classifier, vector, defect_threshold)
            if predicted_type == "normal": normal_rejections += 1
            area_ratio = feature_map["pixel_area_ratio"]
            severity = "minor" if area_ratio < 0.0012 else "moderate" if area_ratio < 0.012 else "severe"
            defects=[] if predicted_type == "normal" else [{
                "type": predicted_type, "bbox": bbox, "severity": severity, "confidence": round(confidence,5),
                "defect_score": round(defect_score,5), "detector": "v07_robust_rf", "feature_map": feature_map,
                "reference_index": ref_index, "class_probabilities": {k:round(v,5) for k,v in prob_map.items()},
            }]
            predictions.append({"image_path":record["image_path"],"record_id":record["id"],"predicted_type":predicted_type,"defect_score":round(defect_score,5),"defects":defects})
            overlay=image.copy() if image.ndim==3 else cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
            if predicted_type != "normal":
                x1,y1,x2,y2=bbox; cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,0,255),2)
            cv2.putText(overlay,f"{predicted_type} D={defect_score:.2f}",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),1,cv2.LINE_AA)
            cv2.imwrite(str(overlay_dir/f"{Path(record['image_path']).stem}_overlay.png"),overlay)
        prediction_path=write_jsonl(stage_dir/"detector_predictions.jsonl",predictions)
        return StageResult(
            artifacts={"detector_predictions":_artifact("detector_predictions",prediction_path,"application/x-ndjson"),"overlays":_artifact("overlays",overlay_dir,"inode/directory")},
            metrics={"inference_images":len(predictions),"normal_rejections_on_defect_eval":normal_rejections,"defect_probability_threshold":round(defect_threshold,5)},
        )


class RootCauseAgent(Agent):
    name = "08_root_cause_reasoning"
    dependencies = ("05_build_rag", "07_detector_inference")

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        predictions = read_jsonl(context.require_artifact("07_detector_inference", "detector_predictions"))
        rag_bundle = joblib.load(context.require_artifact("05_build_rag", "rag_index"))
        entries = rag_bundle["entries"]
        vectorizer: TfidfVectorizer = rag_bundle["vectorizer"]
        matrix = rag_bundle["matrix"]
        cfg = context.config.get("root_cause", {})
        top_k = int(cfg.get("top_k", 3))
        abstain_threshold = float(cfg.get("abstain_threshold", 0.48))
        vlm_cfg = cfg.get("vlm", context.config.get("quality", {}).get("vlm", {"mode": "mock"}))
        vlm = build_vlm_client(vlm_cfg)

        enriched_rows: list[dict[str, Any]] = []
        for row in predictions:
            output_defects: list[dict[str, Any]] = []
            for defect in row["defects"]:
                defect_type = defect["type"]
                query = f"{defect_type} {DEFECT_KNOWLEDGE.get(defect_type, {}).get('visual_evidence', '')}"
                query_vector = vectorizer.transform([query])
                similarities = cosine_similarity(query_vector, matrix)[0]
                top_indices = np.argsort(similarities)[::-1][:top_k]
                retrieved = []
                for index in top_indices:
                    item = dict(entries[int(index)])
                    item["retrieval_score"] = round(float(similarities[int(index)]), 5)
                    retrieved.append(item)

                knowledge = DEFECT_KNOWLEDGE.get(
                    defect_type,
                    {
                        "primary": "證據不足，需人工複核",
                        "alternatives": [],
                        "visual_evidence": "未能可靠對應既有 taxonomy。",
                    },
                )
                confidence = float(defect.get("confidence", 0.0))
                fallback = {
                    "type": defect_type,
                    "bbox": defect["bbox"],
                    "severity": defect["severity"],
                    "confidence": confidence,
                    "visual_evidence": knowledge["visual_evidence"],
                    "root_cause": {
                        "primary": knowledge["primary"],
                        "alternatives": knowledge["alternatives"],
                        "reasoning": (
                            "先由偵測器定位與分類，再用同類失效條目檢索；此 smoke run 的原因文字為模板化輸出，"
                            "正式模式應由本地 Qwen3-VL 依影像與檢索證據重新生成。"
                        ),
                        "knowledge_refs": [item.get("id", "unknown") for item in retrieved],
                    },
                    "abstain": confidence < abstain_threshold,
                    "retrieved_knowledge": retrieved,
                }
                reasoned = vlm.explain_root_cause(
                    image_path=row["image_path"],
                    defect_type=defect_type,
                    bbox_xyxy=defect["bbox"],
                    knowledge=retrieved,
                    fallback=fallback,
                )
                reasoned.setdefault("retrieved_knowledge", retrieved)
                if float(reasoned.get("confidence", confidence)) < abstain_threshold:
                    reasoned["abstain"] = True
                output_defects.append(reasoned)
            enriched_rows.append({"image_path": row["image_path"], "record_id": row["record_id"], "defects": output_defects})

        output_path = write_jsonl(stage_dir / "root_cause_predictions.jsonl", enriched_rows)
        abstained = sum(
            1 for row in enriched_rows for defect in row["defects"] if bool(defect.get("abstain", False))
        )
        total_defects = sum(len(row["defects"]) for row in enriched_rows)
        return StageResult(
            artifacts={
                "root_cause_predictions": _artifact(
                    "root_cause_predictions", output_path, "application/x-ndjson"
                )
            },
            metrics={
                "reasoned_images": len(enriched_rows),
                "abstain_rate": round(abstained / max(1, total_defects), 5),
            },
        )


class EvaluationAgent(Agent):
    name = "09_evaluate"
    dependencies = ("03_quality_gate", "08_root_cause_reasoning")

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        ground_truth = {
            row["id"]: row
            for row in read_jsonl(context.require_artifact("03_quality_gate", "accepted_manifest"))
            if row["split"] == "test"
        }
        predictions = read_jsonl(context.require_artifact("08_root_cause_reasoning", "root_cause_predictions"))
        details: list[dict[str, Any]] = []
        for prediction in predictions:
            truth = ground_truth.get(prediction["record_id"])
            if truth is None:
                continue
            if not prediction.get("defects"):
                details.append({
                    "record_id": truth["id"], "image_path": truth["image_path"],
                    "truth_type": truth["defect_type"], "predicted_type": "normal",
                    "class_correct": False, "bbox_iou": 0.0, "detected_at_iou_0_3": False,
                    "confidence": 1.0 - float(prediction.get("defect_score", 0.0)),
                    "defect_score": float(prediction.get("defect_score", 0.0)),
                    "abstain": True, "normal_rejection": True,
                })
                continue
            defect = prediction["defects"][0]
            iou = _bbox_iou(defect["bbox"], truth["bbox_xyxy"])
            class_ok = defect["type"] == truth["defect_type"]
            details.append({
                "record_id": truth["id"], "image_path": truth["image_path"],
                "truth_type": truth["defect_type"], "predicted_type": defect["type"],
                "class_correct": class_ok, "bbox_iou": iou,
                "detected_at_iou_0_3": iou >= 0.3,
                "confidence": defect.get("confidence", 0.0),
                "defect_score": defect.get("defect_score", prediction.get("defect_score", 0.0)),
                "abstain": bool(defect.get("abstain", False)), "normal_rejection": False,
            })
        metrics = {
            "evaluated": len(details),
            "class_accuracy": float(np.mean([row["class_correct"] for row in details])) if details else 0.0,
            "mean_bbox_iou": float(np.mean([row["bbox_iou"] for row in details])) if details else 0.0,
            "detection_recall_iou_0_3": float(np.mean([row["detected_at_iou_0_3"] for row in details]))
            if details
            else 0.0,
            "abstain_rate": float(np.mean([row["abstain"] for row in details])) if details else 0.0,
        }
        report = {
            "metrics": {key: round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()},
            "interpretation": {
                "scope": "orchestration smoke test, not a competition benchmark",
                "pass_conditions": context.config.get("evaluation", {}).get(
                    "pass_conditions",
                    {
                        "min_evaluated": 5,
                        "min_class_accuracy": 0.60,
                        "min_detection_recall_iou_0_3": 0.60,
                    },
                ),
            },
            "details": details,
        }
        conditions = report["interpretation"]["pass_conditions"]
        passed = (
            metrics["evaluated"] >= int(conditions.get("min_evaluated", 1))
            and metrics["class_accuracy"] >= float(conditions.get("min_class_accuracy", 0.0))
            and metrics["detection_recall_iou_0_3"]
            >= float(conditions.get("min_detection_recall_iou_0_3", 0.0))
        )
        report["passed"] = passed
        report_path = write_json(stage_dir / "evaluation_report.json", report)
        detail_path = write_jsonl(stage_dir / "evaluation_details.jsonl", details)
        return StageResult(
            artifacts={
                "evaluation_report": _artifact("evaluation_report", report_path, "application/json"),
                "evaluation_details": _artifact(
                    "evaluation_details", detail_path, "application/x-ndjson"
                ),
            },
            metrics={**report["metrics"], "passed": passed},
            notes=["Failing smoke metrics does not block artifact export; the run summary records the gate result."],
        )


class SubmissionAgent(Agent):
    name = "10_package_submission"
    dependencies = ("08_root_cause_reasoning", "09_evaluate")

    def run(self, context: RunContext) -> StageResult:
        stage_dir = context.stage_dir(self.name)
        rows = read_jsonl(context.require_artifact("08_root_cause_reasoning", "root_cause_predictions"))
        submission_rows = []
        for row in rows:
            submission_rows.append(
                {
                    "image_id": Path(row["image_path"]).stem,
                    "defects": [
                        {
                            key: value
                            for key, value in defect.items()
                            if key not in {"retrieved_knowledge", "vlm_fallback_used"}
                        }
                        for defect in row["defects"]
                    ],
                }
            )
        submission_path = write_jsonl(stage_dir / "submission.preview.jsonl", submission_rows)
        schema_path = write_json(
            stage_dir / "submission_schema.preview.json",
            {
                "status": "TBD until official rules are released",
                "record": {
                    "image_id": "string",
                    "defects": [
                        {
                            "type": "string",
                            "bbox": ["x1", "y1", "x2", "y2"],
                            "severity": "minor|moderate|severe",
                            "confidence": "float",
                            "visual_evidence": "string",
                            "root_cause": {
                                "primary": "string",
                                "alternatives": ["string"],
                                "reasoning": "string",
                                "knowledge_refs": ["string"],
                            },
                            "abstain": "bool",
                        }
                    ],
                },
            },
        )
        return StageResult(
            artifacts={
                "submission_preview": _artifact(
                    "submission_preview", submission_path, "application/x-ndjson"
                ),
                "submission_schema": _artifact("submission_schema", schema_path, "application/json"),
            },
            metrics={"submission_records": len(submission_rows)},
        )


AGENT_REGISTRY: dict[str, type[Agent]] = {
    cls.name: cls
    for cls in [
        BootstrapDataAgent,
        DataProfileAgent,
        GenerationAgent,
        QualityGateAgent,
        VLMInstructionAgent,
        RAGBuilderAgent,
        DetectorTrainerAgent,
        InferenceAgent,
        RootCauseAgent,
        EvaluationAgent,
        SubmissionAgent,
    ]
}
