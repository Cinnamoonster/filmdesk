"""Real-time ORB+RANSAC similarity tracking, 5-point focus scoring, and dual-anchor stillness."""
from __future__ import annotations

import math
import time
from typing import Any

import cv2 as cv
import numpy as np

from ..config import VisionThresholds

cv.setNumThreads(3)


def focus_scores(gray: np.ndarray) -> list[float]:
    """Compute Laplacian sharpness in UL, UR, Center, LL, LR regions."""
    h, w = gray.shape[:2]

    def sample(fx: float, fy: float) -> float:
        r = max(8, int(0.07 * h))
        cx, cy = int(fx * w), int(fy * h)
        patch = gray[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
        if patch.size == 0:
            return 0.0
        return round(float(cv.Laplacian(cv.GaussianBlur(patch, (3, 3), 0), cv.CV_32F).std()), 1)

    return [sample(x, y) for x, y in ((0.16, 0.16), (0.84, 0.16), (0.5, 0.5), (0.16, 0.84), (0.84, 0.84))]


def to_tracking_gray(bgr: np.ndarray, max_width: int = 900) -> np.ndarray:
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if gray.shape[1] > max_width:
        target_h = round(max_width * gray.shape[0] / gray.shape[1])
        gray = cv.resize(gray, (max_width, target_h), interpolation=cv.INTER_AREA)
    return gray


def extract_features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int]]:
    enhanced = cv.createCLAHE(clipLimit=2.4, tileGridSize=(8, 6)).apply(gray)
    h, w = enhanced.shape
    mask = np.zeros_like(enhanced)
    mask[int(h * 0.075) : int(h * 0.925), int(w * 0.075) : int(w * 0.925)] = 255
    orb = cv.ORB_create(nfeatures=2200, fastThreshold=8, edgeThreshold=19, nlevels=5)
    pts, desc = orb.detectAndCompute(enhanced, mask)
    coords = np.array([p.pt for p in pts], dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32)
    return coords, desc, (h, w)


def match_features(
    ref: tuple[np.ndarray, np.ndarray | None, tuple[int, int]] | None,
    cur: tuple[np.ndarray, np.ndarray | None, tuple[int, int]] | None,
    thresholds: VisionThresholds | None = None,
) -> dict[str, Any] | None:
    """Fit a 2D similarity transform from reference to current frame coordinates."""
    if ref is None or cur is None:
        return None
    th = thresholds or VisionThresholds()
    p, desc_a, shape_a = ref
    q, desc_b, shape_b = cur
    if shape_a != shape_b or desc_a is None or desc_b is None:
        return None
    if min(len(desc_a), len(desc_b)) < max(18, th.min_inliers):
        return None

    raw_matches = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    good: dict[int, int] = {}
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.76 * n.distance and m.distance < 64:
            good[m.trainIdx] = m.queryIdx
    if len(good) < th.min_inliers:
        return None

    u = p[list(good.values())]
    v = q[list(good.keys())]
    mat, mask = cv.estimateAffinePartial2D(
        u,
        v,
        method=cv.RANSAC,
        ransacReprojThreshold=1.9,
        maxIters=1500,
        confidence=0.995,
        refineIters=10,
    )
    if mat is None or mask is None:
        return None

    inliers = mask.ravel() > 0
    count = int(inliers.sum())
    if count < th.min_inliers or count < len(good) * th.min_inlier_ratio:
        return None

    h, w = shape_b
    hull_area = cv.contourArea(cv.convexHull(u[inliers])) / float(w * h)
    if hull_area < th.min_hull_area_ratio:
        return None

    reproj_err = float(np.median(np.linalg.norm(u[inliers] @ mat[:, :2].T + mat[:, 2] - v[inliers], axis=1)))
    if reproj_err > th.max_reproj_err_px:
        return None

    delta = mat @ np.array([0.5 * w, 0.5 * h, 1.0]) - np.array([0.5 * w, 0.5 * h])
    return {
        "shift": [float(delta[0] / w), float(delta[1] / h)],
        "rot": math.degrees(math.atan2(mat[1, 0], mat[0, 0])),
        "scale": math.hypot(mat[1, 0], mat[0, 0]),
        "count": count,
        "err": round(reproj_err, 2),
    }


class StillnessDetector:
    """Dual-anchor phase-correlation stillness detector (vs previous frame AND vs hold start)."""

    def __init__(self, thresholds: VisionThresholds | None = None):
        self.thresholds = thresholds or VisionThresholds()
        self._win: np.ndarray | None = None
        self.clear()

    def clear(self) -> None:
        self._start: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._since: float = 0.0
        self._last_t: float = 0.0
        self._count: int = 0

    def add(self, gray: np.ndarray, t: float | None = None) -> float:
        now = time.monotonic() if t is None else t
        h, w = gray.shape[:2]
        # Sample central 64% (even optimal DFT sizes) so a local black patch in the exact center
        # never stalls stillness detection when surrounding texture is clearly visible.
        hh = min(h - (h % 2), 2 * cv.getOptimalDFTSize(int(h * 0.32)))
        ww = min(w - (w % 2), 2 * cv.getOptimalDFTSize(int(w * 0.32)))
        hh = max(16, hh)
        ww = max(16, ww)
        y0 = (h - hh) // 2
        x0 = (w - ww) // 2
        patch = gray[y0 : y0 + hh, x0 : x0 + ww].astype(np.float32)

        if self._win is None or self._win.shape != patch.shape:
            self._win = cv.createHanningWindow(patch.shape[::-1], cv.CV_32F)
            self.clear()

        # Suppress slow illumination gradients while preserving real film mid-frequency texture
        signal = (patch - cv.GaussianBlur(patch, (0, 0), 6)) * self._win
        std = float(signal.std())
        if float(patch.std()) < 0.8 or std < 0.08:
            self.clear()
            return 0.0

        th = self.thresholds

        def is_near(ref_sig: np.ndarray) -> bool:
            mad = float(np.mean(np.abs(ref_sig - signal)))
            if mad > max(2.4, std * 0.45):
                return False
            shift, response = cv.phaseCorrelate(ref_sig, signal)
            if math.hypot(*shift) >= th.still_max_shift_px:
                return False
            # Accept either strong phase peak or ultra-low pixel difference on smooth film frames
            return response > th.still_min_response or (response > 0.12 and mad < 0.85)

        if (
            self._start is None
            or self._last is None
            or now - self._last_t > 0.60
            or not is_near(self._last)
            or not is_near(self._start)
        ):
            self._start = signal
            self._since = now
            self._count = 0

        self._last = signal
        self._last_t = now
        self._count += 1
        return round(now - self._since, 3) if self._count >= th.still_min_frames else 0.0
