"""Film frame grid & serpentine path planning."""
from __future__ import annotations

import math
from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "135": {"label": "135 · 常规", "film_w": 36.0, "film_h": 24.0, "pad_x": 1.0, "pad_y": 1.0, "y_step_ratio": 0.60},
    "135edge": {"label": "135 · 带齿孔", "film_w": 36.0, "film_h": 24.0, "pad_x": 1.0, "pad_y": 4.5, "y_step_ratio": 0.60},
    "66": {"label": "6×6 · 56 mm", "film_w": 56.0, "film_h": 56.0, "pad_x": 2.0, "pad_y": 2.0, "y_step_ratio": 2.0 / 3.0},
}


def build_plan(
    fmt: str,
    width_mm: float,
    *,
    aspect_ratio: float = 1.5,
    custom_film_w: float | None = None,
    custom_film_h: float | None = None,
    custom_pad_x: float = 1.5,
    custom_pad_y: float = 1.5,
) -> dict[str, Any]:
    """Compute serpentine grid coordinates in film-plane millimeters."""
    w = float(width_mm)
    if not math.isfinite(w) or not (5.0 <= w <= 60.0):
        raise ValueError("视野宽需在 5 到 60 mm 之间（常规 2× 推荐 13–25 mm）。")
    if not math.isfinite(aspect_ratio) or not (1.0 <= aspect_ratio <= 2.2):
        raise ValueError("传感器宽高比异常。")

    if fmt == "custom":
        if not custom_film_w or not custom_film_h:
            raise ValueError("自定义画幅需要提供底片宽和高（mm）。")
        film_w, film_h = float(custom_film_w), float(custom_film_h)
        pad_x, pad_y = float(custom_pad_x), float(custom_pad_y)
        y_step_ratio = 0.60
    elif fmt in PRESETS:
        preset = PRESETS[fmt]
        film_w, film_h = preset["film_w"], preset["film_h"]
        pad_x, pad_y = preset["pad_x"], preset["pad_y"]
        y_step_ratio = preset["y_step_ratio"]
    else:
        raise ValueError(f"不支持的画幅模式：{fmt}")

    h = w / aspect_ratio
    tx = max(0.0, film_w + 2.0 * pad_x - w)
    ty = max(0.0, film_h + 2.0 * pad_y - h)

    nx = 1 if tx <= 1e-6 else 1 + math.ceil(tx / (w * 0.60) - 1e-7)
    ny = 1 if ty <= 1e-6 else 1 + math.ceil(ty / (h * y_step_ratio) - 1e-7)

    step_x = tx / (nx - 1) if nx > 1 else 0.0
    step_y = ty / (ny - 1) if ny > 1 else 0.0

    points: list[list[float]] = []
    for row in range(ny):
        cols = range(nx) if row % 2 == 0 else reversed(range(nx))
        for col in cols:
            points.append([round(col * step_x, 5), round(row * step_y, 5)])

    return {
        "fmt": fmt,
        "mm": round(w, 4),
        "height_mm": round(h, 4),
        "aspect": round(aspect_ratio, 4),
        "film_w": film_w,
        "film_h": film_h,
        "pad": pad_x,
        "ym": pad_y,
        "nx": nx,
        "ny": ny,
        "step_x": round(step_x, 4),
        "step_y": round(step_y, 4),
        "travel_x": round(tx, 4),
        "travel_y": round(ty, 4),
        "points": points,
    }
