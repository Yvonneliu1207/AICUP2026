from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .utils import ensure_dir, iter_images, write_json, write_jsonl


DEFECT_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "micro_crack": {
        "label_zh": "微裂紋／隱裂",
        "primary": "製程、運輸或安裝造成的機械應力",
        "alternatives": ["熱循環疲勞", "冰雹或局部撞擊"],
        "visual_evidence": "電池片內出現細長、分叉或斜向暗線，可能跨越匯流帶。",
    },
    "dead_cell": {
        "label_zh": "黑片／失效區",
        "primary": "嚴重裂紋或內部短路造成電流路徑中斷",
        "alternatives": ["互連失效", "局部製程缺陷"],
        "visual_evidence": "單一電池片或局部區域整體亮度顯著降低。",
    },
    "finger_failure": {
        "label_zh": "斷柵／指狀電極失效",
        "primary": "網印、燒結或焊接製程異常",
        "alternatives": ["電極老化", "機械應力造成柵線中斷"],
        "visual_evidence": "沿電極方向出現狹長、近直線的暗帶或缺口。",
    },
    "pid": {
        "label_zh": "電位誘發衰減（PID）",
        "primary": "高系統電壓與高溫高濕共同造成漏電與封裝劣化",
        "alternatives": ["接地設計不良", "封裝材料阻隔能力不足"],
        "visual_evidence": "電池片邊緣或模組周邊呈現漸層式亮度衰減。",
    },
    "hotspot": {
        "label_zh": "熱斑／局部失效點",
        "primary": "遮蔽、電池不匹配或旁路二極體異常",
        "alternatives": ["髒污", "局部接觸電阻升高"],
        "visual_evidence": "局部呈現近圓形或橢圓形的高對比異常區。",
    },
    "broken_cell": {
        "label_zh": "裂片／破碎",
        "primary": "嚴重機械外力或框架應力集中",
        "alternatives": ["運輸撞擊", "安裝或層壓壓力異常"],
        "visual_evidence": "電池片內出現大面積不規則失效碎片、鋸齒狀或凹凸破碎邊界；碎片暗區應比單一細裂線更占主導。",
    },
    "solder_failure": {
        "label_zh": "焊接不良／虛焊",
        "primary": "串焊溫度、壓力、助焊劑或焊帶接觸參數異常",
        "alternatives": ["焊點老化", "互連帶局部脫離"],
        "visual_evidence": "沿匯流帶或互連位置出現離散暗點、短段中斷或局部接觸失效。",
    },
    "snail_trail": {
        "label_zh": "蝸牛紋",
        "primary": "微裂紋、濕氣入侵與銀漿反應共同造成的變色路徑",
        "alternatives": ["封裝含水率偏高", "銀離子遷移"],
        "visual_evidence": "沿既有或潛在裂紋形成蜿蜒、蛇行且帶暈染的細長暗紋。",
    },
    "delamination": {
        "label_zh": "分層／脫層",
        "primary": "EVA 老化、濕氣入侵或熱機械應力造成層間黏著失效",
        "alternatives": ["層壓製程不足", "封裝材料老化"],
        "visual_evidence": "出現大尺度、邊界柔和的不規則片狀或氣泡狀區域，亮度與周圍呈漸進差異。",
    },
    "discoloration": {
        "label_zh": "變色／黃化",
        "primary": "EVA 或背板長期紫外線與熱氧化老化",
        "alternatives": ["封裝材料配方老化", "高溫高濕加速變色"],
        "visual_evidence": "可見光下呈現局部或帶狀黃褐色調偏移，常為低頻、非銳利邊界的色彩變化。",
    },
}


@dataclass(slots=True)
class SyntheticSample:
    image: np.ndarray
    mask: np.ndarray
    defect_type: str
    bbox_xyxy: tuple[int, int, int, int]
    severity: str
    synthesis_method: str
    parameters: dict[str, Any]


class MockPanelFactory:
    """Create deterministic EL-like clean panels when official data is unavailable."""

    def __init__(
        self,
        width: int = 768,
        height: int = 512,
        grid_rows: int = 6,
        grid_cols: int = 12,
        seed: int = 42,
    ) -> None:
        self.width = width
        self.height = height
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.rng = np.random.default_rng(seed)

    def create(self, index: int) -> np.ndarray:
        h, w = self.height, self.width
        y, x = np.mgrid[0:h, 0:w]

        # EL-like smooth illumination, slight vignette, and sensor noise.
        base = 135.0 + 10.0 * np.sin((x / w) * math.pi)
        vignette = 1.0 - 0.22 * (((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2)
        panel = base * np.clip(vignette, 0.62, 1.0)
        panel += self.rng.normal(0, 2.4, size=(h, w))

        margin_x, margin_y = 22, 18
        left, right = margin_x, w - margin_x
        top, bottom = margin_y, h - margin_y
        cell_w = (right - left) / self.grid_cols
        cell_h = (bottom - top) / self.grid_rows

        # Cell-to-cell response variation.
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                x1 = int(round(left + col * cell_w))
                x2 = int(round(left + (col + 1) * cell_w))
                y1 = int(round(top + row * cell_h))
                y2 = int(round(top + (row + 1) * cell_h))
                gain = self.rng.uniform(0.94, 1.06)
                panel[y1:y2, x1:x2] *= gain

                # Subtle finger lines and two busbars per cell.
                for finger in range(1, 8):
                    fy = int(y1 + finger * (y2 - y1) / 8)
                    cv2.line(panel, (x1 + 2, fy), (x2 - 2, fy), 112, 1, cv2.LINE_AA)
                for frac in (0.34, 0.67):
                    bx = int(x1 + frac * (x2 - x1))
                    cv2.line(panel, (bx, y1 + 2), (bx, y2 - 2), 102, 2, cv2.LINE_AA)

        # Module frame and inter-cell gaps.
        cv2.rectangle(panel, (left, top), (right, bottom), 45, 4)
        for col in range(1, self.grid_cols):
            gx = int(round(left + col * cell_w))
            cv2.line(panel, (gx, top), (gx, bottom), 52, 2)
        for row in range(1, self.grid_rows):
            gy = int(round(top + row * cell_h))
            cv2.line(panel, (left, gy), (right, gy), 52, 2)

        # A small deterministic exposure offset makes clean references non-identical.
        panel += ((index % 5) - 2) * 0.8
        return np.clip(panel, 0, 255).astype(np.uint8)

    def write_dataset(self, output_dir: str | Path, count: int) -> list[Path]:
        target = ensure_dir(output_dir)
        paths: list[Path] = []
        for index in range(count):
            image = self.create(index)
            path = target / f"clean_{index:04d}.png"
            cv2.imwrite(str(path), image)
            paths.append(path)
        return paths


class DataGenerationEngine:
    """Runnable region-level synthetic-defect engine.

    The default implementation is intentionally dependency-light so that the
    whole pipeline can be tested before official data is released. It emits
    image, mask, COCO detection labels, and VLM instruction records together.
    A diffusion/inpainting backend can later be attached through
    ``external_generator`` without changing downstream contracts.
    """

    def __init__(
        self,
        grid_rows: int = 6,
        grid_cols: int = 12,
        margin_x: int = 22,
        margin_y: int = 18,
        seed: int = 42,
        external_generator: Callable[..., SyntheticSample] | None = None,
    ) -> None:
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.margin_x = margin_x
        self.margin_y = margin_y
        self.rng = np.random.default_rng(seed)
        self.external_generator = external_generator

    def _cell_box(self, shape: tuple[int, int], row: int, col: int) -> tuple[int, int, int, int]:
        h, w = shape
        left, right = self.margin_x, w - self.margin_x
        top, bottom = self.margin_y, h - self.margin_y
        cell_w = (right - left) / self.grid_cols
        cell_h = (bottom - top) / self.grid_rows
        x1 = int(round(left + col * cell_w)) + 4
        x2 = int(round(left + (col + 1) * cell_w)) - 4
        y1 = int(round(top + row * cell_h)) + 4
        y2 = int(round(top + (row + 1) * cell_h)) - 4
        return x1, y1, x2, y2

    def _choose_cell(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        row = int(self.rng.integers(0, self.grid_rows))
        col = int(self.rng.integers(0, self.grid_cols))
        return self._cell_box(shape, row, col)

    @staticmethod
    def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            raise ValueError("Synthetic mask is empty.")
        return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)

    @staticmethod
    def _severity(mask: np.ndarray, cell_box: tuple[int, int, int, int]) -> str:
        x1, y1, x2, y2 = cell_box
        cell_area = max(1, (x2 - x1) * (y2 - y1))
        ratio = float(np.count_nonzero(mask)) / cell_area
        if ratio < 0.035:
            return "minor"
        if ratio < 0.20:
            return "moderate"
        return "severe"

    def _micro_crack(self, clean: np.ndarray) -> SyntheticSample:
        image = clean.copy().astype(np.float32)
        mask = np.zeros_like(clean, dtype=np.uint8)
        cell = self._choose_cell(clean.shape)
        x1, y1, x2, y2 = cell

        # Make the crack long enough to remain visible after full-image resize, while
        # keeping it physically thin. The ROI quality check will preserve fine detail.
        start = np.array(
            [self.rng.integers(x1 + 5, x2 - 5), self.rng.integers(y1 + 5, y2 - 5)],
            dtype=np.float64,
        )
        angle = float(self.rng.uniform(-math.pi, math.pi))
        length = float(self.rng.uniform(0.85, 1.35) * min(x2 - x1, y2 - y1))
        points = [start.copy()]
        for _ in range(1, int(length / 3.2) + 2):
            angle += float(self.rng.normal(0, 0.12))
            point = points[-1] + np.array([math.cos(angle), math.sin(angle)]) * 3.2
            point[0] = np.clip(point[0], x1 + 2, x2 - 2)
            point[1] = np.clip(point[1], y1 + 2, y2 - 2)
            points.append(point)
            if np.allclose(point, points[-2]):
                break

        pts = np.round(np.array(points)).astype(np.int32).reshape(-1, 1, 2)
        thickness = int(self.rng.integers(1, 3))
        cv2.polylines(mask, [pts], False, 255, thickness + 2, cv2.LINE_AA)
        halo = cv2.GaussianBlur(mask, (0, 0), 1.6).astype(np.float32) / 255.0
        core = mask.astype(np.float32) / 255.0
        image -= 30.0 * halo + float(self.rng.uniform(85, 115)) * core

        # Add one or two short branches. This is closer to EL crack morphology than a
        # single straight annotation-like stroke and helps the VLM distinguish it.
        branch_count = int(self.rng.integers(1, 3)) if len(points) > 6 else 0
        for _ in range(branch_count):
            anchor = points[int(self.rng.integers(2, len(points) - 2))]
            branch_angle = angle + float(self.rng.choice([-1, 1])) * float(self.rng.uniform(0.45, 1.0))
            branch_len = float(self.rng.uniform(0.18, 0.35) * length)
            endpoint = anchor + np.array([math.cos(branch_angle), math.sin(branch_angle)]) * branch_len
            endpoint[0] = np.clip(endpoint[0], x1 + 2, x2 - 2)
            endpoint[1] = np.clip(endpoint[1], y1 + 2, y2 - 2)
            branch = np.round(np.stack([anchor, endpoint])).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [branch], False, 255, thickness + 1, cv2.LINE_AA)
            cv2.polylines(image, [branch], False, float(max(0, clean.mean() - 95)), thickness, cv2.LINE_AA)

        image = np.clip(image, 0, 255).astype(np.uint8)
        return SyntheticSample(
            image=image,
            mask=mask,
            defect_type="micro_crack",
            bbox_xyxy=self._bbox_from_mask(mask),
            severity=self._severity(mask, cell),
            synthesis_method="procedural_branched_crack_v2",
            parameters={
                "cell": cell,
                "thickness": thickness,
                "length": round(length, 2),
                "branches": branch_count,
            },
        )

    def _dead_cell(self, clean: np.ndarray) -> SyntheticSample:
        image = clean.copy().astype(np.float32)
        mask = np.zeros_like(clean, dtype=np.uint8)
        cell = self._choose_cell(clean.shape)
        x1, y1, x2, y2 = cell
        inset = int(self.rng.integers(1, 5))
        x1i, y1i, x2i, y2i = x1 + inset, y1 + inset, x2 - inset, y2 - inset
        cv2.rectangle(mask, (x1i, y1i), (x2i, y2i), 255, -1)
        blur = cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0
        attenuation = float(self.rng.uniform(0.36, 0.62))
        image *= 1.0 - blur * attenuation
        return SyntheticSample(
            image=np.clip(image, 0, 255).astype(np.uint8),
            mask=mask,
            defect_type="dead_cell",
            bbox_xyxy=self._bbox_from_mask(mask),
            severity="severe" if attenuation > 0.52 else "moderate",
            synthesis_method="cell_attenuation",
            parameters={"cell": cell, "attenuation": round(attenuation, 3)},
        )

    def _finger_failure(self, clean: np.ndarray) -> SyntheticSample:
        image = clean.copy().astype(np.float32)
        mask = np.zeros_like(clean, dtype=np.uint8)
        cell = self._choose_cell(clean.shape)
        x1, y1, x2, y2 = cell
        h = y2 - y1

        # The mock panel contains horizontal finger lines at 1/8-cell spacing. A
        # finger failure should look like a local interruption of those existing
        # electrodes, not like a new thick black stripe. We therefore erase a short
        # segment of 1-4 existing fingers and add a subtle dark discontinuity halo.
        finger_indices = list(range(1, 8))
        self.rng.shuffle(finger_indices)
        line_count = int(self.rng.integers(1, 5))
        gap_fraction = float(self.rng.uniform(0.16, 0.34))
        segment_centers = []
        for finger in finger_indices[:line_count]:
            y = int(round(y1 + finger * h / 8.0))
            seg_len = max(8, int((x2 - x1) * gap_fraction * self.rng.uniform(0.75, 1.2)))
            center_x = int(self.rng.integers(x1 + seg_len // 2 + 3, x2 - seg_len // 2 - 3))
            xa = center_x - seg_len // 2
            xb = center_x + seg_len // 2
            segment_centers.append([center_x, y])

            # Locally erase the dark electrode line toward the surrounding cell
            # intensity; then add narrow end shadows so the interruption is visible.
            local = clean[max(y - 4, y1):min(y + 5, y2), max(xa - 4, x1):min(xb + 5, x2)]
            target = float(np.median(local)) if local.size else float(clean.mean())
            cv2.line(image, (xa, y), (xb, y), target, 2, cv2.LINE_AA)
            cv2.line(mask, (xa, y - 2), (xb, y + 2), 255, 3, cv2.LINE_AA)
            for xend in (xa, xb):
                cv2.circle(image, (xend, y), 2, max(0.0, target - 35.0), -1, cv2.LINE_AA)

        return SyntheticSample(
            image=np.clip(image, 0, 255).astype(np.uint8),
            mask=mask,
            defect_type="finger_failure",
            bbox_xyxy=self._bbox_from_mask(mask),
            severity="moderate" if line_count >= 3 else "minor",
            synthesis_method="electrode_interruption_v2",
            parameters={
                "cell": cell,
                "orientation": "horizontal",
                "line_count": line_count,
                "gap_fraction": round(gap_fraction, 3),
                "segment_centers": segment_centers,
            },
        )

    def _pid(self, clean: np.ndarray) -> SyntheticSample:
        image = clean.copy().astype(np.float32)
        mask = np.zeros_like(clean, dtype=np.uint8)
        H, W = clean.shape

        # PID is modeled as a module-edge degradation field spanning multiple
        # neighbouring cells, rather than a single rectangular dead cell.
        side = str(self.rng.choice(["left", "right", "top", "bottom"]))
        depth_cells = int(self.rng.integers(2, 4))
        span_cells = int(self.rng.integers(2, 5))
        strength = float(self.rng.uniform(28, 55))

        left, right = self.margin_x + 4, W - self.margin_x - 4
        top, bottom = self.margin_y + 4, H - self.margin_y - 4
        cell_w = (W - 2 * self.margin_x) / self.grid_cols
        cell_h = (H - 2 * self.margin_y) / self.grid_rows

        yy, xx = np.mgrid[0:H, 0:W]
        field = np.zeros((H, W), dtype=np.float32)

        if side in {"left", "right"}:
            start_row = int(self.rng.integers(0, max(1, self.grid_rows - span_cells + 1)))
            y0 = int(round(self.margin_y + start_row * cell_h))
            y1 = int(round(self.margin_y + min(self.grid_rows, start_row + span_cells) * cell_h))
            depth = max(1.0, depth_cells * cell_w)
            dist = (xx - left) if side == "left" else (right - xx)
            along = ((yy >= y0) & (yy <= y1)).astype(np.float32)
        else:
            start_col = int(self.rng.integers(0, max(1, self.grid_cols - span_cells + 1)))
            x0 = int(round(self.margin_x + start_col * cell_w))
            x1 = int(round(self.margin_x + min(self.grid_cols, start_col + span_cells) * cell_w))
            depth = max(1.0, depth_cells * cell_h)
            dist = (yy - top) if side == "top" else (bottom - yy)
            along = ((xx >= x0) & (xx <= x1)).astype(np.float32)

        edge_decay = np.clip(1.0 - dist / depth, 0.0, 1.0)
        field = edge_decay * along
        field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(2.5, min(cell_w, cell_h) * 0.10))

        # Low-frequency variation avoids a perfectly rectangular synthetic pattern.
        noise_small = self.rng.normal(1.0, 0.08, size=(max(2, H // 64), max(2, W // 64))).astype(np.float32)
        noise = cv2.resize(noise_small, (W, H), interpolation=cv2.INTER_CUBIC)
        field *= np.clip(noise, 0.78, 1.18)
        image -= strength * field

        local_mask = (field > 0.18).astype(np.uint8) * 255
        mask[:] = local_mask
        return SyntheticSample(
            image=np.clip(image, 0, 255).astype(np.uint8),
            mask=mask,
            defect_type="pid",
            bbox_xyxy=self._bbox_from_mask(mask),
            severity="moderate",
            synthesis_method="multi_cell_edge_degradation_v2",
            parameters={
                "side": side,
                "depth_cells": depth_cells,
                "span_cells": span_cells,
                "strength": round(strength, 2),
            },
        )

    def _hotspot(self, clean: np.ndarray) -> SyntheticSample:
        image = clean.copy().astype(np.float32)
        mask = np.zeros_like(clean, dtype=np.uint8)
        cell = self._choose_cell(clean.shape)
        x1, y1, x2, y2 = cell
        cx = int(self.rng.integers(x1 + 8, x2 - 8))
        cy = int(self.rng.integers(y1 + 8, y2 - 8))
        rx = int(self.rng.integers(7, max(9, (x2 - x1) // 3)))
        ry = int(self.rng.integers(7, max(9, (y2 - y1) // 3)))
        cv2.ellipse(mask, (cx, cy), (rx, ry), float(self.rng.uniform(0, 180)), 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(mask, (0, 0), max(rx, ry) / 2.2).astype(np.float32) / 255.0
        delta = float(self.rng.uniform(55, 90))
        image -= alpha * delta
        return SyntheticSample(
            image=np.clip(image, 0, 255).astype(np.uint8),
            mask=mask,
            defect_type="hotspot",
            bbox_xyxy=self._bbox_from_mask(mask),
            severity="moderate" if max(rx, ry) > 10 else "minor",
            synthesis_method="gaussian_elliptic_anomaly",
            parameters={"cell": cell, "center": [cx, cy], "radii": [rx, ry], "delta": round(delta, 2)},
        )



    def _broken_cell(self, clean: np.ndarray) -> SyntheticSample:
        """Generate a macroscopic broken-cell fragment rather than a crack-dominant proxy.

        v0.5 introduces three morphologies chosen deterministically from the RNG:
        corner_break, edge_fragment, and internal_shatter.  The inactive fragment is
        intentionally the dominant visual cue; fracture lines are sparse, thin, and
        secondary so the VLM does not collapse the class into micro_crack.
        """
        image = clean.copy().astype(np.float32)
        mask = np.zeros(clean.shape[:2], dtype=np.uint8)
        cell = self._choose_cell(clean.shape[:2])
        x1, y1, x2, y2 = cell
        cw, ch = x2 - x1, y2 - y1
        subtype = str(self.rng.choice(["corner_break", "edge_fragment", "internal_shatter"]))

        # Separate masks: fragment drives the class morphology; cracks are only weak context.
        fragment = np.zeros_like(mask)
        crack_mask = np.zeros_like(mask)

        if subtype == "corner_break":
            corner = int(self.rng.integers(0, 4))
            fx = float(self.rng.uniform(0.34, 0.55))
            fy = float(self.rng.uniform(0.34, 0.58))
            dx, dy = int(cw * fx), int(ch * fy)
            jitter_x = int(self.rng.integers(-max(1, cw//16), max(2, cw//16 + 1)))
            jitter_y = int(self.rng.integers(-max(1, ch//16), max(2, ch//16 + 1)))
            if corner == 0:  # top-left
                pts = [(x1+1,y1+1),(x1+dx,y1+1),(x1+int(dx*.72)+jitter_x,y1+int(dy*.50)),(x1+1,y1+dy)]
            elif corner == 1:  # top-right
                pts = [(x2-1,y1+1),(x2-dx,y1+1),(x2-int(dx*.72)+jitter_x,y1+int(dy*.50)),(x2-1,y1+dy)]
            elif corner == 2:  # bottom-left
                pts = [(x1+1,y2-1),(x1+dx,y2-1),(x1+int(dx*.72)+jitter_x,y2-int(dy*.50)),(x1+1,y2-dy)]
            else:
                pts = [(x2-1,y2-1),(x2-dx,y2-1),(x2-int(dx*.72)+jitter_x,y2-int(dy*.50)),(x2-1,y2-dy)]
            cv2.fillPoly(fragment, [np.array(pts, np.int32).reshape(-1,1,2)], 255)

        elif subtype == "edge_fragment":
            side = str(self.rng.choice(["left", "right", "top", "bottom"]))
            if side in ("left", "right"):
                span = int(self.rng.uniform(0.45, 0.78) * ch)
                y0 = int(self.rng.integers(y1+2, max(y1+3, y2-span-1)))
                depth = int(self.rng.uniform(0.28, 0.48) * cw)
                ys = [y0, y0+int(span*.25), y0+int(span*.55), y0+span]
                jag = [int(depth*f) for f in self.rng.uniform(0.58,1.05,4)]
                if side == "left":
                    pts=[(x1+1,ys[0]),(x1+jag[0],ys[0]),(x1+jag[1],ys[1]),(x1+jag[2],ys[2]),(x1+jag[3],ys[3]),(x1+1,ys[3])]
                else:
                    pts=[(x2-1,ys[0]),(x2-jag[0],ys[0]),(x2-jag[1],ys[1]),(x2-jag[2],ys[2]),(x2-jag[3],ys[3]),(x2-1,ys[3])]
            else:
                span = int(self.rng.uniform(0.45, 0.78) * cw)
                x0 = int(self.rng.integers(x1+2, max(x1+3, x2-span-1)))
                depth = int(self.rng.uniform(0.28, 0.48) * ch)
                xs = [x0, x0+int(span*.25), x0+int(span*.58), x0+span]
                jag = [int(depth*f) for f in self.rng.uniform(0.58,1.05,4)]
                if side == "top":
                    pts=[(xs[0],y1+1),(xs[0],y1+jag[0]),(xs[1],y1+jag[1]),(xs[2],y1+jag[2]),(xs[3],y1+jag[3]),(xs[3],y1+1)]
                else:
                    pts=[(xs[0],y2-1),(xs[0],y2-jag[0]),(xs[1],y2-jag[1]),(xs[2],y2-jag[2]),(xs[3],y2-jag[3]),(xs[3],y2-1)]
            cv2.fillPoly(fragment, [np.array(pts, np.int32).reshape(-1,1,2)], 255)

        else:  # internal_shatter
            cx = int(self.rng.integers(x1 + max(8,cw//4), x2 - max(8,cw//4)))
            cy = int(self.rng.integers(y1 + max(8,ch//4), y2 - max(8,ch//4)))
            n = int(self.rng.integers(7, 11))
            angles = np.sort(self.rng.uniform(0, 2*math.pi, n))
            rx = float(self.rng.uniform(0.25, 0.42) * cw)
            ry = float(self.rng.uniform(0.25, 0.42) * ch)
            pts=[]
            for a in angles:
                radial=float(self.rng.uniform(0.60,1.08))
                pts.append([int(np.clip(cx+math.cos(a)*rx*radial,x1+2,x2-2)),int(np.clip(cy+math.sin(a)*ry*radial,y1+2,y2-2))])
            cv2.fillPoly(fragment,[np.array(pts,np.int32).reshape(-1,1,2)],255)
            # A small detached chip makes 'fragmentation' more explicit.
            chip_r = max(2, int(min(cw,ch)*self.rng.uniform(0.06,0.10)))
            chip_x = int(np.clip(cx + self.rng.choice([-1,1])*rx*.75, x1+chip_r+1, x2-chip_r-1))
            chip_y = int(np.clip(cy + self.rng.choice([-1,1])*ry*.65, y1+chip_r+1, y2-chip_r-1))
            cv2.ellipse(fragment,(chip_x,chip_y),(chip_r,max(2,int(chip_r*.7))),float(self.rng.uniform(0,180)),0,360,255,-1)

        # Inactive fragment: large, irregular, and clearly darker than the cell, but not the whole cell.
        feather = cv2.GaussianBlur(fragment, (0,0), 0.85).astype(np.float32) / 255.0
        attenuation = float(self.rng.uniform(0.58, 0.78))
        image *= 1.0 - feather * attenuation

        # One or two weak fracture boundaries only.  Keep them 1 px so they are secondary
        # to the filled fragment and less likely to be classified as micro_crack/finger_failure.
        boundary = cv2.Canny(fragment, 50, 120)
        image[boundary > 0] = np.minimum(image[boundary > 0], float(max(0, clean.mean()-55)))
        fracture_count = int(self.rng.integers(0, 3))
        ys, xs = np.where(fragment > 0)
        if len(xs):
            cx, cy = int(xs.mean()), int(ys.mean())
            for _ in range(fracture_count):
                a=float(self.rng.uniform(0,2*math.pi))
                length=float(self.rng.uniform(.18,.38)*min(cw,ch))
                ex=int(np.clip(cx+math.cos(a)*length,x1+2,x2-2)); ey=int(np.clip(cy+math.sin(a)*length,y1+2,y2-2))
                cv2.line(crack_mask,(cx,cy),(ex,ey),255,1,cv2.LINE_AA)
                cv2.line(image,(cx,cy),(ex,ey),float(max(0,clean.mean()-65)),1,cv2.LINE_AA)

        # Training mask includes the fragment and the sparse fracture context.
        mask = cv2.max(fragment, crack_mask)
        fragment_ratio = float(np.count_nonzero(fragment)) / max(1, cw*ch)
        return SyntheticSample(
            np.clip(image,0,255).astype(np.uint8),
            mask,
            "broken_cell",
            self._bbox_from_mask(mask),
            "severe" if fragment_ratio >= 0.22 else "moderate",
            "broken_cell_fragment_v2",
            {
                "cell": cell,
                "subtype": subtype,
                "fragment_cell_ratio": round(fragment_ratio,4),
                "attenuation": round(attenuation,3),
                "secondary_fractures": fracture_count,
            },
        )

    def _solder_failure(self, clean: np.ndarray) -> SyntheticSample:
        image=clean.copy().astype(np.float32)
        mask=np.zeros(clean.shape[:2],dtype=np.uint8)
        cell=self._choose_cell(clean.shape[:2]); x1,y1,x2,y2=cell
        busbar_x = int(x1 + (x2-x1)*float(self.rng.choice([0.34,0.67])))
        count=int(self.rng.integers(2,5)); ys=np.linspace(y1+8,y2-8,count).astype(int)
        jitter=int(self.rng.integers(-3,4)); busbar_x += jitter
        for yy in ys:
            ry=int(self.rng.integers(3,6)); rx=int(self.rng.integers(4,8))
            cv2.ellipse(mask,(busbar_x,int(yy)),(rx,ry),0,0,360,255,-1)
            cv2.ellipse(image,(busbar_x,int(yy)),(rx,ry),0,0,360,float(max(0,clean.mean()-85)),-1,cv2.LINE_AA)
        # short interconnect attenuation around the solder line
        cv2.line(mask,(busbar_x,y1+5),(busbar_x,y2-5),120,2,cv2.LINE_AA)
        return SyntheticSample(np.clip(image,0,255).astype(np.uint8),mask,"solder_failure",self._bbox_from_mask(mask),"moderate","busbar_solder_contact_dropout_v1",{"cell":cell,"busbar_x":busbar_x,"contact_count":count})

    def _snail_trail(self, clean: np.ndarray) -> SyntheticSample:
        image=clean.copy().astype(np.float32)
        mask=np.zeros(clean.shape[:2],dtype=np.uint8)
        cell=self._choose_cell(clean.shape[:2]); x1,y1,x2,y2=cell
        start=np.array([self.rng.integers(x1+4,x2-4),self.rng.integers(y1+4,y2-4)],dtype=float)
        angle=float(self.rng.uniform(-math.pi,math.pi)); pts=[start.copy()]
        steps=int(self.rng.integers(16,25))
        for k in range(steps):
            angle += 0.28*math.sin(k/2.4)+float(self.rng.normal(0,0.10))
            p=pts[-1]+np.array([math.cos(angle),math.sin(angle)])*3.0
            p[0]=np.clip(p[0],x1+2,x2-2); p[1]=np.clip(p[1],y1+2,y2-2)
            pts.append(p)
        arr=np.round(np.array(pts)).astype(np.int32).reshape(-1,1,2)
        cv2.polylines(mask,[arr],False,255,4,cv2.LINE_AA)
        halo=cv2.GaussianBlur(mask,(0,0),2.8).astype(np.float32)/255.0
        core=cv2.GaussianBlur(mask,(0,0),0.7).astype(np.float32)/255.0
        image -= 22*halo + 45*core
        return SyntheticSample(np.clip(image,0,255).astype(np.uint8),mask,"snail_trail",self._bbox_from_mask(mask),"moderate","serpentine_stain_path_v1",{"cell":cell,"steps":steps})

    def _delamination(self, clean: np.ndarray) -> SyntheticSample:
        image=clean.copy().astype(np.float32)
        mask=np.zeros(clean.shape[:2],dtype=np.uint8)
        h,w=clean.shape[:2]
        # span one to two neighbouring cells with soft irregular blob
        cell=self._choose_cell((h,w)); x1,y1,x2,y2=cell
        cx=int((x1+x2)/2 + self.rng.integers(-8,9)); cy=int((y1+y2)/2+self.rng.integers(-8,9))
        rx=int(self.rng.uniform(0.55,1.1)*(x2-x1)); ry=int(self.rng.uniform(0.45,0.9)*(y2-y1))
        cv2.ellipse(mask,(cx,cy),(rx,ry),float(self.rng.uniform(0,180)),0,360,255,-1)
        # bite away smaller ellipses for irregular boundary
        for _ in range(2):
            bx=int(cx+self.rng.uniform(-0.7,0.7)*rx); by=int(cy+self.rng.uniform(-0.7,0.7)*ry)
            brx=max(5,int(rx*self.rng.uniform(0.18,0.35))); bry=max(5,int(ry*self.rng.uniform(0.18,0.35)))
            cv2.ellipse(mask,(bx,by),(brx,bry),0,0,360,0,-1)
        alpha=cv2.GaussianBlur(mask,(0,0),8.0).astype(np.float32)/255.0
        delta=float(self.rng.uniform(18,34))
        direction=float(self.rng.choice([-1,1])); image += direction*delta*alpha
        # subtle bright boundary like a blister edge
        edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8)).astype(np.float32)/255.0
        image += 14*edge
        return SyntheticSample(np.clip(image,0,255).astype(np.uint8),mask,"delamination",self._bbox_from_mask(mask),"moderate","soft_irregular_delamination_v1",{"cell":cell,"radii":[rx,ry],"delta":round(delta,2)})

    def _discoloration(self, clean: np.ndarray) -> SyntheticSample:
        # Yellowing is fundamentally an RGB-visible-light phenomenon. Preserve the
        # baseline geometry while emitting a BGR image so a multimodal VLM can see
        # chromatic change; downstream smoke detection intentionally converts it to gray.
        gray = clean if clean.ndim == 2 else cv2.cvtColor(clean,cv2.COLOR_BGR2GRAY)
        image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR).astype(np.float32)
        mask=np.zeros(gray.shape,dtype=np.uint8)
        h,w=gray.shape; cell=self._choose_cell((h,w)); x1,y1,x2,y2=cell
        span=int(self.rng.integers(1,3)); xx2=min(w-self.margin_x-2,x2+int((x2-x1)*(span-1)))
        cv2.rectangle(mask,(x1,y1),(xx2,y2),255,-1)
        alpha=cv2.GaussianBlur(mask,(0,0),7.5).astype(np.float32)/255.0
        strength=float(self.rng.uniform(0.22,0.40))
        # BGR: raise red+green and slightly suppress blue -> yellow/brown tint.
        image[:,:,2] += 70*strength*alpha
        image[:,:,1] += 52*strength*alpha
        image[:,:,0] -= 42*strength*alpha
        # low-frequency mottling makes the discoloration non-uniform
        small=self.rng.normal(0,1,(max(2,h//64),max(2,w//64))).astype(np.float32)
        noise=cv2.resize(small,(w,h),interpolation=cv2.INTER_CUBIC)
        image[:,:,2] += noise*5*alpha; image[:,:,1] += noise*3*alpha
        return SyntheticSample(np.clip(image,0,255).astype(np.uint8),mask,"discoloration",self._bbox_from_mask(mask),"moderate","rgb_yellowing_oxidation_v1",{"cell":cell,"span_cells":span,"strength":round(strength,3),"modality":"rgb_proxy"})

    def synthesize(self, clean: np.ndarray, defect_type: str) -> SyntheticSample:
        if clean.ndim == 3:
            clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        methods: dict[str, Callable[[np.ndarray], SyntheticSample]] = {
            "micro_crack": self._micro_crack,
            "dead_cell": self._dead_cell,
            "finger_failure": self._finger_failure,
            "pid": self._pid,
            "hotspot": self._hotspot,
            "broken_cell": self._broken_cell,
            "solder_failure": self._solder_failure,
            "snail_trail": self._snail_trail,
            "delamination": self._delamination,
            "discoloration": self._discoloration,
        }
        if defect_type == "external" and self.external_generator is not None:
            return self.external_generator(clean=clean, rng=self.rng)
        if defect_type not in methods:
            raise ValueError(f"Unsupported defect_type: {defect_type}. Available: {sorted(methods)}")
        return methods[defect_type](clean)

    @staticmethod
    def _to_coco_bbox(bbox_xyxy: tuple[int, int, int, int]) -> list[int]:
        x1, y1, x2, y2 = bbox_xyxy
        return [x1, y1, x2 - x1, y2 - y1]

    def _rescale_local_anomaly(self, clean: np.ndarray, sample: SyntheticSample, scale: float) -> SyntheticSample:
        """Resize a local defect residual around its bbox while preserving the clean background."""
        if abs(scale - 1.0) < 1e-3 or sample.defect_type in {"pid", "delamination", "discoloration"}:
            return sample
        x1, y1, x2, y2 = sample.bbox_xyxy
        h, w = clean.shape[:2]
        pad = 6
        sx1, sy1 = max(0, x1-pad), max(0, y1-pad)
        sx2, sy2 = min(w, x2+pad), min(h, y2+pad)
        clean_base = clean if sample.image.ndim == 2 else cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        patch_clean = clean_base[sy1:sy2, sx1:sx2].astype(np.float32)
        patch_img = sample.image[sy1:sy2, sx1:sx2].astype(np.float32)
        residual = patch_img - patch_clean
        patch_mask = sample.mask[sy1:sy2, sx1:sx2]
        nw = max(3, int(round(residual.shape[1] * scale)))
        nh = max(3, int(round(residual.shape[0] * scale)))
        residual2 = cv2.resize(residual, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask2 = cv2.resize(patch_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        tx1, ty1 = max(0, cx-nw//2), max(0, cy-nh//2)
        tx2, ty2 = min(w, tx1+nw), min(h, ty1+nh)
        rw, rh = tx2-tx1, ty2-ty1
        if rw <= 1 or rh <= 1:
            return sample
        out = clean_base.astype(np.float32).copy()
        out[ty1:ty2, tx1:tx2] += residual2[:rh, :rw]
        mask = np.zeros((h,w), dtype=np.uint8)
        mask[ty1:ty2, tx1:tx2] = mask2[:rh,:rw]
        if not np.any(mask):
            return sample
        params = dict(sample.parameters)
        params["robustness_scale"] = round(float(scale), 3)
        return SyntheticSample(np.clip(out,0,255).astype(np.uint8), mask, sample.defect_type,
                               self._bbox_from_mask(mask), sample.severity,
                               sample.synthesis_method, params)

    def _apply_field_artifacts(
        self,
        image: np.ndarray,
        cfg: dict[str, Any],
        applied: list[str],
        params: dict[str, Any],
    ) -> np.ndarray:
        """Apply low-frequency illumination and fixed-pattern sensor artifacts.

        These effects are common in real EL/RGB acquisition and are intentionally global,
        so the detector cannot rely on a perfectly uniform synthetic background.
        """
        h, w = image.shape[:2]
        out = image.astype(np.float32, copy=True)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx / max(w - 1, 1)) * 2.0 - 1.0
        yn = (yy / max(h - 1, 1)) * 2.0 - 1.0

        if self.rng.random() < float(cfg.get("illumination_gradient_probability", 0.28)):
            strength = float(self.rng.uniform(*cfg.get("illumination_gradient_strength_range", [0.04, 0.16])))
            theta = float(self.rng.uniform(0.0, 2.0 * math.pi))
            field = 1.0 + strength * (math.cos(theta) * xn + math.sin(theta) * yn)
            if out.ndim == 3:
                field = field[..., None]
            out *= field
            applied.append("illumination_gradient")
            params["robustness_illumination_gradient_strength"] = round(strength, 4)
            params["robustness_illumination_gradient_angle_deg"] = round(math.degrees(theta), 2)

        if self.rng.random() < float(cfg.get("vignetting_probability", 0.18)):
            strength = float(self.rng.uniform(*cfg.get("vignetting_strength_range", [0.04, 0.15])))
            radius2 = np.clip((xn * xn + yn * yn) / 2.0, 0.0, 1.0)
            field = 1.0 - strength * radius2
            if out.ndim == 3:
                field = field[..., None]
            out *= field
            applied.append("vignetting")
            params["robustness_vignetting_strength"] = round(strength, 4)

        if self.rng.random() < float(cfg.get("banding_probability", 0.16)):
            amplitude = float(self.rng.uniform(*cfg.get("banding_amplitude_range", [1.0, 5.0])))
            orientation = str(self.rng.choice(["row", "column"]))
            if orientation == "row":
                coord = np.arange(h, dtype=np.float32)
                period = float(self.rng.uniform(max(8.0, h * 0.08), max(12.0, h * 0.35)))
                band = amplitude * np.sin(2.0 * math.pi * coord / period + float(self.rng.uniform(0, 2 * math.pi)))
                band += self.rng.normal(0.0, amplitude * 0.18, size=h).astype(np.float32)
                band = band[:, None]
            else:
                coord = np.arange(w, dtype=np.float32)
                period = float(self.rng.uniform(max(8.0, w * 0.08), max(12.0, w * 0.35)))
                band = amplitude * np.sin(2.0 * math.pi * coord / period + float(self.rng.uniform(0, 2 * math.pi)))
                band += self.rng.normal(0.0, amplitude * 0.18, size=w).astype(np.float32)
                band = band[None, :]
            if out.ndim == 3:
                band = band[..., None]
            out += band
            applied.append("banding")
            params["robustness_banding_amplitude"] = round(amplitude, 3)
            params["robustness_banding_orientation"] = orientation

        return out

    def _apply_affine_jitter(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        cfg: dict[str, Any],
        applied: list[str],
        params: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply mild camera/module registration error and keep labels geometrically valid."""
        if self.rng.random() >= float(cfg.get("affine_probability", 0.22)):
            return image, mask
        h, w = image.shape[:2]
        angle = float(self.rng.uniform(*cfg.get("affine_rotation_deg_range", [-1.5, 1.5])))
        scale = float(self.rng.uniform(*cfg.get("affine_scale_range", [0.985, 1.015])))
        tlo, thi = cfg.get("affine_translate_fraction_range", [0.0, 0.018])
        tx = float(self.rng.uniform(-float(thi), float(thi)) * w)
        ty = float(self.rng.uniform(-float(thi), float(thi)) * h)
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        warped = cv2.warpAffine(
            image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        warped_mask = cv2.warpAffine(
            mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        if not np.any(warped_mask):
            return image, mask
        applied.append("affine")
        params["robustness_affine_angle_deg"] = round(angle, 3)
        params["robustness_affine_scale"] = round(scale, 4)
        params["robustness_affine_tx_px"] = round(tx, 2)
        params["robustness_affine_ty_px"] = round(ty, 2)
        return warped, warped_mask

    def _apply_robustness(
        self,
        clean: np.ndarray,
        sample: SyntheticSample,
        robustness: dict[str, Any] | None,
        defect_types: list[str] | tuple[str, ...],
    ) -> SyntheticSample:
        """Apply realistic acquisition/domain perturbations and optional mixed defects.

        Perturbations are intentionally recorded in sample.parameters so quality reports can
        stratify performance by condition.  The goal is not photorealism; it is controlled
        stress testing of morphology, visibility, sensor quality, and label ambiguity.
        """
        cfg = robustness or {}
        if not bool(cfg.get("enabled", False)):
            return sample
        params = dict(sample.parameters)
        profile = "nominal"

        # Local-size variation for compact defects. Broad field defects are left spatially intact.
        scale_choices = cfg.get("local_scale_choices", [0.65, 0.85, 1.0, 1.2, 1.4])
        scale = float(self.rng.choice(scale_choices)) if scale_choices else 1.0
        sample = self._rescale_local_anomaly(clean, sample, scale)
        params = dict(sample.parameters)

        base = clean if sample.image.ndim == 2 else cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        image = sample.image.astype(np.float32)

        # Visibility/contrast stress: blend anomaly back toward clean background.
        if self.rng.random() < float(cfg.get("weak_defect_probability", 0.35)):
            keep = float(self.rng.uniform(*cfg.get("weak_defect_keep_range", [0.35, 0.72])))
            image = base.astype(np.float32) + keep * (image - base.astype(np.float32))
            profile = "weak_defect"
            params["robustness_defect_keep"] = round(keep, 3)

        applied: list[str] = []
        if self.rng.random() < float(cfg.get("blur_probability", 0.22)):
            sigma = float(self.rng.uniform(*cfg.get("blur_sigma_range", [0.6, 1.8])))
            image = cv2.GaussianBlur(image, (0,0), sigmaX=sigma)
            applied.append("blur")
            params["robustness_blur_sigma"] = round(sigma,3)

        if self.rng.random() < float(cfg.get("noise_probability", 0.28)):
            std = float(self.rng.uniform(*cfg.get("noise_std_range", [1.5, 6.0])))
            image += self.rng.normal(0.0, std, size=image.shape).astype(np.float32)
            applied.append("noise")
            params["robustness_noise_std"] = round(std,3)

        if self.rng.random() < float(cfg.get("gamma_probability", 0.22)):
            gamma = float(self.rng.uniform(*cfg.get("gamma_range", [0.72, 1.35])))
            norm = np.clip(image,0,255)/255.0
            image = 255.0 * np.power(norm, gamma)
            applied.append("gamma")
            params["robustness_gamma"] = round(gamma,3)

        if self.rng.random() < float(cfg.get("downsample_probability", 0.16)):
            factor = float(self.rng.uniform(*cfg.get("downsample_factor_range", [0.45,0.75])))
            hh, ww = image.shape[:2]
            small = cv2.resize(image, (max(8,int(ww*factor)), max(8,int(hh*factor))), interpolation=cv2.INTER_AREA)
            image = cv2.resize(small, (ww,hh), interpolation=cv2.INTER_LINEAR)
            applied.append("downsample")
            params["robustness_downsample_factor"] = round(factor,3)

        if self.rng.random() < float(cfg.get("jpeg_probability", 0.16)):
            quality = int(self.rng.integers(int(cfg.get("jpeg_quality_min",55)), int(cfg.get("jpeg_quality_max",88))+1))
            ok, encoded = cv2.imencode('.jpg', np.clip(image,0,255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
                if decoded is not None:
                    image = decoded.astype(np.float32)
                    applied.append("jpeg")
                    params["robustness_jpeg_quality"] = quality

        # Mixed-defect stress case. The secondary defect is weaker and is intentionally
        # not promoted to the primary class label; this tests whether the model can retain
        # the requested dominant morphology in the presence of a confounder.
        secondary_type = None
        if self.rng.random() < float(cfg.get("mixed_defect_probability", 0.15)) and len(defect_types) > 1:
            candidates = [x for x in defect_types if x != sample.defect_type]
            secondary_type = str(self.rng.choice(candidates))
            secondary = self.synthesize(clean, secondary_type)
            sec_base = clean if secondary.image.ndim == 2 else cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
            if image.ndim == 2 and secondary.image.ndim == 3:
                image = cv2.cvtColor(np.clip(image,0,255).astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
                base = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
            if image.ndim == 3 and secondary.image.ndim == 2:
                sec_img = cv2.cvtColor(secondary.image, cv2.COLOR_GRAY2BGR).astype(np.float32)
                sec_base = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
            else:
                sec_img = secondary.image.astype(np.float32)
            strength = float(self.rng.uniform(*cfg.get("secondary_strength_range", [0.25,0.55])))
            image += strength * (sec_img - sec_base.astype(np.float32))
            applied.append("mixed_defect")
            params["robustness_secondary_type"] = secondary_type
            params["robustness_secondary_strength"] = round(strength,3)

        # Global field/sensor artifacts are applied after all morphology blending so both
        # primary and secondary defects experience the same acquisition conditions.
        image = self._apply_field_artifacts(image, cfg, applied, params)

        # Mild geometric registration error is applied last and the primary mask/bbox are
        # transformed with the image, preserving ground-truth consistency.
        image_u8 = np.clip(image, 0, 255).astype(np.uint8)
        mask = sample.mask.copy()
        image_u8, mask = self._apply_affine_jitter(image_u8, mask, cfg, applied, params)
        bbox = self._bbox_from_mask(mask) if np.any(mask) else sample.bbox_xyxy

        params["robustness_profile"] = profile
        params["robustness_degradations"] = applied
        params["robustness_enabled"] = True
        return SyntheticSample(
            image=image_u8,
            mask=mask,
            defect_type=sample.defect_type,
            bbox_xyxy=bbox,
            severity=sample.severity,
            synthesis_method=sample.synthesis_method + "+robust_v06",
            parameters=params,
        )

    def generate_hard_negatives(
        self,
        clean_dir: str | Path,
        output_dir: str | Path,
        count: int,
        robustness: dict[str, Any] | None = None,
    ) -> Path:
        """Create normal-but-degraded images for false-positive robustness checks.

        Hard negatives contain acquisition artifacts and benign contamination-like structures
        but no synthetic PV defect label. They are evaluated separately from supervised
        defect training because the smoke detector has no explicit background class.
        """
        clean_paths = list(iter_images(clean_dir))
        out = ensure_dir(output_dir)
        rows: list[dict[str, Any]] = []
        cfg = robustness or {}
        for i in range(max(0, count)):
            src = clean_paths[i % len(clean_paths)]
            clean = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if clean is None:
                continue
            image = clean.astype(np.float32)
            applied: list[str] = []
            params: dict[str, Any] = {}

            # Common exposure/sensor variation. Probabilities are intentionally high for the
            # hard-negative set: these samples exist to expose false-positive risk.
            if self.rng.random() < 0.78:
                gamma = float(self.rng.uniform(*cfg.get("gamma_range", [0.72, 1.35])))
                image = 255.0 * np.power(np.clip(image, 0, 255) / 255.0, gamma)
                applied.append("gamma")
            if self.rng.random() < 0.78:
                std = float(self.rng.uniform(*cfg.get("noise_std_range", [1.5, 6.0])))
                image += self.rng.normal(0, std, size=image.shape)
                applied.append("noise")
            if self.rng.random() < 0.48:
                sigma = float(self.rng.uniform(*cfg.get("blur_sigma_range", [0.6, 1.8])))
                image = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
                applied.append("blur")

            image = self._apply_field_artifacts(image, cfg, applied, params)

            if self.rng.random() < float(cfg.get("downsample_probability", 0.18)):
                factor = float(self.rng.uniform(*cfg.get("downsample_factor_range", [0.45, 0.75])))
                h, w = image.shape[:2]
                small = cv2.resize(
                    image,
                    (max(8, int(w * factor)), max(8, int(h * factor))),
                    interpolation=cv2.INTER_AREA,
                )
                image = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                applied.append("downsample")

            # Benign smudges/dust-like acquisition artifacts: soft, low-contrast blobs that
            # should not be promoted to a PV failure mode.
            if self.rng.random() < float(cfg.get("hard_negative_smudge_probability", 0.35)):
                h, w = image.shape[:2]
                lo, hi = cfg.get("hard_negative_smudge_count_range", [1, 4])
                n_spots = int(self.rng.integers(int(lo), int(hi) + 1))
                smudge = np.zeros((h, w), dtype=np.float32)
                for _ in range(n_spots):
                    cx = int(self.rng.integers(0, w))
                    cy = int(self.rng.integers(0, h))
                    rx = int(self.rng.integers(max(3, w // 150), max(5, w // 45)))
                    ry = int(self.rng.integers(max(3, h // 150), max(5, h // 45)))
                    cv2.ellipse(smudge, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
                smudge = cv2.GaussianBlur(smudge, (0, 0), sigmaX=max(1.0, min(h, w) * 0.008))
                strength = float(self.rng.uniform(*cfg.get("hard_negative_smudge_strength_range", [6.0, 24.0])))
                image -= strength * smudge
                applied.append("smudge")

            if self.rng.random() < float(cfg.get("jpeg_probability", 0.18)):
                quality = int(
                    self.rng.integers(
                        int(cfg.get("jpeg_quality_min", 55)),
                        int(cfg.get("jpeg_quality_max", 88)) + 1,
                    )
                )
                ok, encoded = cv2.imencode(
                    '.jpg',
                    np.clip(image, 0, 255).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, quality],
                )
                if ok:
                    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
                    if decoded is not None:
                        image = decoded.astype(np.float32)
                        applied.append("jpeg")

            # Registration errors are also valid hard negatives. An all-zero mask is used only
            # so the same affine helper can transform the image; no defect annotation is created.
            dummy_mask = np.zeros_like(clean, dtype=np.uint8)
            if self.rng.random() < float(cfg.get("affine_probability", 0.22)):
                h, w = image.shape[:2]
                angle = float(self.rng.uniform(*cfg.get("affine_rotation_deg_range", [-1.5, 1.5])))
                scale = float(self.rng.uniform(*cfg.get("affine_scale_range", [0.985, 1.015])))
                _, thi = cfg.get("affine_translate_fraction_range", [0.0, 0.018])
                tx = float(self.rng.uniform(-float(thi), float(thi)) * w)
                ty = float(self.rng.uniform(-float(thi), float(thi)) * h)
                matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
                matrix[0, 2] += tx
                matrix[1, 2] += ty
                image = cv2.warpAffine(
                    np.clip(image, 0, 255).astype(np.uint8),
                    matrix,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                ).astype(np.float32)
                applied.append("affine")

            path = out / f"normal_hard_{i:04d}.png"
            cv2.imwrite(str(path), np.clip(image, 0, 255).astype(np.uint8))
            rows.append(
                {
                    "id": i + 1,
                    "image_path": str(path.resolve()),
                    "source_image": str(src.resolve()),
                    "defect_type": "normal",
                    "robustness_degradations": applied,
                    "robustness_parameters": params,
                }
            )
        return write_jsonl(out / "hard_negative_manifest.jsonl", rows)

    def generate_dataset(
        self,
        clean_dir: str | Path,
        output_dir: str | Path,
        count: int,
        defect_types: list[str] | tuple[str, ...],
        train_ratio: float = 0.8,
        robustness: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        clean_paths = list(iter_images(clean_dir))
        if not clean_paths:
            raise FileNotFoundError(f"No clean images found under {clean_dir}")
        if count <= 0:
            raise ValueError("count must be positive")
        if not defect_types:
            raise ValueError("defect_types cannot be empty")

        output = ensure_dir(output_dir)
        images_dir = ensure_dir(output / "images")
        masks_dir = ensure_dir(output / "masks")

        category_ids = {name: index + 1 for index, name in enumerate(defect_types)}
        coco: dict[str, Any] = {
            "info": {
                "description": "AI CUP 2026 preflight synthetic dataset",
                "version": "0.7",
            },
            "images": [],
            "annotations": [],
            "categories": [
                {"id": category_id, "name": name, "supercategory": "solar_panel_defect"}
                for name, category_id in category_ids.items()
            ],
        }
        records: list[dict[str, Any]] = []
        instruction_rows: list[dict[str, Any]] = []

        class_cycle = list(defect_types)
        self.rng.shuffle(class_cycle)
        train_cutoff = int(round(count * train_ratio))

        for index in range(count):
            clean_path = clean_paths[index % len(clean_paths)]
            clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
            if clean is None:
                raise ValueError(f"Failed to read image: {clean_path}")
            defect_type = class_cycle[index % len(class_cycle)]
            if index > 0 and index % len(class_cycle) == 0:
                self.rng.shuffle(class_cycle)
            sample = self.synthesize(clean, defect_type)
            sample = self._apply_robustness(clean, sample, robustness, defect_types)

            split = "train" if index < train_cutoff else "test"
            stem = f"syn_{index:05d}_{defect_type}_{split}"
            image_path = images_dir / f"{stem}.png"
            mask_path = masks_dir / f"{stem}_mask.png"
            cv2.imwrite(str(image_path), sample.image)
            cv2.imwrite(str(mask_path), sample.mask)

            x1, y1, x2, y2 = sample.bbox_xyxy
            knowledge = DEFECT_KNOWLEDGE[defect_type]
            response = {
                "defects": [
                    {
                        "type": defect_type,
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
                            "knowledge_refs": [f"seed-taxonomy:{defect_type}"],
                        },
                    }
                ]
            }
            record = {
                "id": index + 1,
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "source_image": str(clean_path.resolve()),
                "width": int(sample.image.shape[1]),
                "height": int(sample.image.shape[0]),
                "split": split,
                "defect_type": defect_type,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_coco": self._to_coco_bbox(sample.bbox_xyxy),
                "severity": sample.severity,
                "synthesis_method": sample.synthesis_method,
                "parameters": sample.parameters,
                "expected_output": response,
            }
            records.append(record)
            instruction_rows.append(
                {
                    "id": stem,
                    "image": str(image_path.resolve()),
                    "instruction": (
                        "請辨識太陽能板影像中的瑕疵，輸出 defect type、bbox、severity、"
                        "visual evidence、root cause、alternatives 與 knowledge_refs；僅輸出 JSON。"
                    ),
                    "response": response,
                    "metadata": {
                        "split": split,
                        "synthetic": True,
                        "synthesis_method": sample.synthesis_method,
                    },
                }
            )
            coco["images"].append(
                {
                    "id": index + 1,
                    "file_name": image_path.name,
                    "width": int(sample.image.shape[1]),
                    "height": int(sample.image.shape[0]),
                    "split": split,
                }
            )
            coco["annotations"].append(
                {
                    "id": index + 1,
                    "image_id": index + 1,
                    "category_id": category_ids[defect_type],
                    "bbox": self._to_coco_bbox(sample.bbox_xyxy),
                    "area": int(np.count_nonzero(sample.mask)),
                    "iscrowd": 0,
                    "severity": sample.severity,
                    "mask_file": mask_path.name,
                }
            )

        manifest_path = write_jsonl(output / "manifest.jsonl", records)
        coco_path = write_json(output / "annotations.coco.json", coco)
        instruction_path = write_jsonl(output / "vlm_instructions.raw.jsonl", instruction_rows)
        dataset_card_path = write_json(
            output / "dataset_card.json",
            {
                "count": count,
                "train_count": train_cutoff,
                "test_count": count - train_cutoff,
                "classes": list(defect_types),
                "class_ids": category_ids,
                "image_modality": "mock_el",
                "generator_version": "0.7.0-robust-detector-baseline",
                "notes": [
                    "v0.6 robustness baseline adds controlled weak-defect and acquisition/domain perturbations.",
                    "Robustness metadata is recorded per sample for stratified analysis.",
                    "Replace mock/procedural generation with official images and validated diffusion adapters later.",
                ],
            },
        )
        return {
            "manifest": manifest_path,
            "coco": coco_path,
            "vlm_instructions": instruction_path,
            "dataset_card": dataset_card_path,
            "images_dir": images_dir,
            "masks_dir": masks_dir,
        }
