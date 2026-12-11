"""Post-shot JPEG quality assurance: 5-zone focus, perforations, and inter-shot displacement."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ..config import VisionThresholds
from .perfs import detect_perforations
from .tracker import extract_features, focus_scores, match_features


def _read_sensor_gray(path: str | Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("需要 JPEG 照片")
    gray = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
    if gray is None or min(gray.shape) < 64:
        raise ValueError("JPEG 读取失败或尺寸过小")
    return gray


def _features_capped(gray: np.ndarray, max_width: int = 1800):
    h, w = gray.shape
    if w > max_width:
        gray = cv.resize(gray, (max_width, round(max_width * h / w)), interpolation=cv.INTER_AREA)
    return extract_features(gray)


def analyze_jpeg(
    jpeg_path: str | Path,
    pitch: float = 4.75,
    previous: str | Path | None = None,
    width_mm: float = 18.0,
    sensor_width_mm: float = 36.0,
    thresholds: VisionThresholds | None = None,
) -> dict[str, Any]:
    """Measure a full uncropped JPEG in sensor orientation."""
    width_mm = float(width_mm)
    if not math.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("视野宽度必须为正数")

    gray = _read_sensor_gray(jpeg_path)
    h, w = gray.shape
    result: dict[str, Any] = {
        "size": [int(w), int(h)],
        "focus": focus_scores(gray),
        "perfs": detect_perforations(gray, pitch=pitch, sensor_width_mm=sensor_width_mm),
        "match": None,
        "view_delta_mm": None,
    }
    if previous is None:
        return result
    try:
        ref = _read_sensor_gray(previous)
    except (OSError, ValueError, cv.error):
        return result
    if ref.shape != gray.shape:
        return result

    m = match_features(_features_capped(ref), _features_capped(gray), thresholds=thresholds)
    if m:
        dx, dy = m["shift"]
        result["match"] = m
        result["view_delta_mm"] = [-dx * width_mm, -dy * width_mm * h / w]
    return result


def batch_analyze_jpegs(
    paths: list[Path],
    pitch: float = 4.75,
    width_mm: float = 18.0,
    previous: Path | None = None,
) -> list[dict[str, Any]]:
    """Offline batch QA over naturally sorted JPEG files or folders."""
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            photos = (
                f
                for f in p.iterdir()
                if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in (".jpg", ".jpeg")
            )
            files.extend(
                sorted(
                    photos,
                    key=lambda f: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", f.name.casefold())],
                )
            )
        else:
            files.append(p)

    rows: list[dict[str, Any]] = []
    prev = previous
    for path in files:
        try:
            row = analyze_jpeg(path, pitch=pitch, previous=prev, width_mm=width_mm)
            prev = path
        except (OSError, ValueError, cv.error) as exc:
            row = {"error": str(exc)}
            prev = None
        rows.append({"file": str(path), **row})
    return rows
