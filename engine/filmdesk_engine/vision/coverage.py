"""Real-time film coverage mask, gap detection, and free-scan overlap checks."""
from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np


class CoverageMap:
    """Tracks covered regions on the target film frame at 0.25 mm/pixel resolution."""

    RES_PX_PER_MM = 4.0  # 0.25 mm per cell

    def __init__(self, film_w: float, film_h: float, pad_x: float, pad_y: float, fov_w: float, fov_h: float):
        self.film_w = float(film_w)
        self.film_h = float(film_h)
        self.pad_x = float(pad_x)
        self.pad_y = float(pad_y)
        self.fov_w = float(fov_w)
        self.fov_h = float(fov_h)

        # Outer visual board span (includes pad margins around effective film frame)
        self.target_x0 = 0.0
        self.target_y0 = 0.0
        self.target_x1 = self.film_w + 2.0 * self.pad_x
        self.target_y1 = self.film_h + 2.0 * self.pad_y

        # Effective film frame that MUST achieve 100% coverage without gaps
        self.eff_x0 = self.pad_x
        self.eff_y0 = self.pad_y
        self.eff_x1 = self.pad_x + self.film_w
        self.eff_y1 = self.pad_y + self.film_h

        self.grid_w = max(16, int(math.ceil(self.film_w * self.RES_PX_PER_MM)))
        self.grid_h = max(16, int(math.ceil(self.film_h * self.RES_PX_PER_MM)))

    def _rect_to_cells(self, x_mm: float, y_mm: float) -> tuple[int, int, int, int]:
        s = self.RES_PX_PER_MM
        x0 = max(0, min(self.grid_w, int(math.floor((x_mm - self.eff_x0) * s))))
        y0 = max(0, min(self.grid_h, int(math.floor((y_mm - self.eff_y0) * s))))
        x1 = max(0, min(self.grid_w, int(math.ceil((x_mm + self.fov_w - self.eff_x0) * s))))
        y1 = max(0, min(self.grid_h, int(math.ceil((y_mm + self.fov_h - self.eff_y0) * s))))
        return x0, y0, x1, y1

    def build_mask(self, positions: list[tuple[float, float]]) -> np.ndarray:
        mask = np.zeros((self.grid_h, self.grid_w), dtype=np.uint8)
        for x, y in positions:
            x0, y0, x1, y1 = self._rect_to_cells(x, y)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 255
        return mask

    def max_overlap_ratio(self, pos: tuple[float, float], existing: list[tuple[float, float]]) -> float:
        """Maximum area overlap fraction between candidate pos and any existing captured tile."""
        if not existing:
            return 1.0
        px, py = pos
        tile_area = max(1e-6, self.fov_w * self.fov_h)
        best = 0.0
        for ex, ey in existing:
            ow = max(0.0, min(px + self.fov_w, ex + self.fov_w) - max(px, ex))
            oh = max(0.0, min(py + self.fov_h, ey + self.fov_h) - max(py, ey))
            ratio = (ow * oh) / tile_area
            if ratio > best:
                best = ratio
        return best

    def novel_target_fraction(self, pos: tuple[float, float], mask: np.ndarray) -> float:
        """Fraction of the candidate FOV that covers previously uncovered target area."""
        x0, y0, x1, y1 = self._rect_to_cells(pos[0], pos[1])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        roi = mask[y0:y1, x0:x1]
        uncovered = int(np.count_nonzero(roi == 0))
        full_fov_cells = max(1.0, self.fov_w * self.fov_h * (self.RES_PX_PER_MM ** 2))
        return uncovered / full_fov_cells

    def covers_gap_patch(self, pos: tuple[float, float], mask: np.ndarray, gaps: list[dict[str, Any]]) -> bool:
        """Return True if candidate FOV meaningfully patches any reported red gap (>=1.2 mm^2 or >=35% of a gap)."""
        if not gaps:
            return False
        x0, y0, x1, y1 = self._rect_to_cells(pos[0], pos[1])
        if x1 <= x0 or y1 <= y0:
            return False
        uncovered_cells = int(np.count_nonzero(mask[y0:y1, x0:x1] == 0))
        uncovered_mm2 = uncovered_cells / (self.RES_PX_PER_MM ** 2)
        if uncovered_mm2 >= 1.2:
            return True
        px, py = pos
        for g in gaps:
            ow = max(0.0, min(px + self.fov_w, g["x"] + g["w"]) - max(px, g["x"]))
            oh = max(0.0, min(py + self.fov_h, g["y"] + g["h"]) - max(py, g["y"]))
            box_area = max(1e-6, g["w"] * g["h"])
            if (ow * oh) / box_area >= 0.35:
                return True
        return False

    def analyze(
        self,
        positions: list[tuple[float, float]],
        current_pos: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Compute coverage percentage, uncovered gaps, and nearest gap hint."""
        mask = self.build_mask(positions)
        total_cells = self.grid_w * self.grid_h
        covered_cells = int(np.count_nonzero(mask))
        coverage_pct = round(100.0 * covered_cells / max(1, total_cells), 1)

        uncovered = (mask == 0).astype(np.uint8) * 255
        num_labels, _labels, stats, centroids = cv.connectedComponentsWithStats(uncovered, connectivity=8)

        gaps: list[dict[str, Any]] = []
        s = self.RES_PX_PER_MM
        cell_area_mm2 = 1.0 / (s * s)
        for label_id in range(1, num_labels):
            area_px = int(stats[label_id, cv.CC_STAT_AREA])
            area_mm2 = area_px * cell_area_mm2
            # Ignore tiny sub-1.5 mm^2 border slivers
            if area_mm2 < 1.5:
                continue
            gx = float(stats[label_id, cv.CC_STAT_LEFT]) / s + self.eff_x0
            gy = float(stats[label_id, cv.CC_STAT_TOP]) / s + self.eff_y0
            gw = float(stats[label_id, cv.CC_STAT_WIDTH]) / s
            gh = float(stats[label_id, cv.CC_STAT_HEIGHT]) / s
            cx = float(centroids[label_id][0]) / s + self.eff_x0
            cy = float(centroids[label_id][1]) / s + self.eff_y0

            # Suggested tile top-left to cover this gap center while staying in bounds
            aim_x = max(self.target_x0, min(self.target_x1 - self.fov_w, cx - self.fov_w * 0.5))
            aim_y = max(self.target_y0, min(self.target_y1 - self.fov_h, cy - self.fov_h * 0.5))

            horiz = "左" if cx < self.eff_x0 + self.film_w * 0.35 else ("右" if cx > self.eff_x0 + self.film_w * 0.65 else "中")
            vert = "上" if cy < self.eff_y0 + self.film_h * 0.35 else ("下" if cy > self.eff_y0 + self.film_h * 0.65 else "中")
            region = "中央" if horiz == "中" and vert == "中" else f"{horiz}{vert}"

            gaps.append(
                {
                    "x": round(gx, 2),
                    "y": round(gy, 2),
                    "w": round(gw, 2),
                    "h": round(gh, 2),
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "aim": [round(aim_x, 2), round(aim_y, 2)],
                    "area_mm2": round(area_mm2, 1),
                    "region": region,
                }
            )

        if current_pos is not None and gaps:
            gaps.sort(key=lambda g: math.hypot(g["aim"][0] - current_pos[0], g["aim"][1] - current_pos[1]))
        else:
            gaps.sort(key=lambda g: -g["area_mm2"])

        complete = len(gaps) == 0 and len(positions) > 0
        return {
            "target_w": round(self.target_x1 - self.target_x0, 2),
            "target_h": round(self.target_y1 - self.target_y0, 2),
            "film_x": round(self.pad_x, 2),
            "film_y": round(self.pad_y, 2),
            "film_w": round(self.film_w, 2),
            "film_h": round(self.film_h, 2),
            "fov_w": round(self.fov_w, 2),
            "fov_h": round(self.fov_h, 2),
            "coverage_pct": 100.0 if complete else coverage_pct,
            "complete": complete,
            "gaps": gaps[:12],
            "next_aim": gaps[0]["aim"] if gaps else None,
            "next_region": gaps[0]["region"] if gaps else None,
        }
