"""Synthetic negative camera simulator for zero-hardware demos and CI tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from .base import BracketShot, CameraBackend, CaptureResult


class DemoCamera(CameraBackend):
    """Deterministic synthetic negative with 18mm FOV and perforation calibration target."""

    def __init__(self, width_mm: float = 18.0):
        self.width_mm = width_mm
        self.x = 0.0
        self.y = 0.0
        self.holes = False
        self.frozen_mode = False
        self._cached_frame: bytes | None = None

        rng = np.random.default_rng(2026)
        canvas = rng.integers(20, 230, (4480, 4480), dtype="uint8")
        canvas = cv.GaussianBlur(canvas, (5, 5), 1.1)
        for _ in range(1800):
            cx, cy = rng.integers(4480, size=2).tolist()
            cv.circle(canvas, (cx, cy), int(rng.integers(6, 50)), int(rng.integers(30, 210)), int(rng.integers(1, 5)))
        for y in range(100, 4480, 215):
            for x in range(60, 4480, 230):
                cv.putText(canvas, f"{x // 230:02d} {y // 215:02d}", (x, y), cv.FONT_HERSHEY_DUPLEX, 0.83, 38, 2)
        self._canvas = canvas

    @property
    def is_demo(self) -> bool:
        return True

    def open(self, port: str | None = None) -> None:
        self.x = 0.0
        self.y = 0.0
        self.holes = False

    def close(self) -> None:
        pass

    def info(self) -> dict[str, Any]:
        return {
            "model": "FilmDesk Simulator (18 mm)",
            "certified": True,
            "sensor_width_mm": 36.0,
            "fields": {},
            "writable": [],
            "unavailable": [],
        }

    def set_value(self, name: str, value: str) -> str:
        raise ValueError("模拟相机不支持调节机身参数。")

    def frame_bgr(self) -> np.ndarray:
        if self.holes:
            a = np.full((680, 1024), 32, dtype=np.uint8)
            for cx in (107, 377, 647, 917):
                cv.rectangle(a, (cx - 56, 263), (cx + 56, 417), 250, -1)
            return cv.cvtColor(a, cv.COLOR_GRAY2BGR)
        px = round(360 + self.x * 1024 / 18.0)
        py = round(360 + self.y * 680 / 12.0)
        px = int(np.clip(px, 0, self._canvas.shape[1] - 1024))
        py = int(np.clip(py, 0, self._canvas.shape[0] - 680))
        z = self._canvas[py : py + 680, px : px + 1024]
        return cv.merge((cv.convertScaleAbs(z, alpha=0.75), z, cv.convertScaleAbs(z, alpha=1.06, beta=20)))

    def preview_jpeg(self) -> bytes:
        if self.frozen_mode and self._cached_frame is not None:
            return self._cached_frame
        ok, buf = cv.imencode(".jpg", self.frame_bgr(), [cv.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise RuntimeError("模拟帧编码失败")
        data = buf.tobytes()
        self._cached_frame = data
        return data

    def capture_bracketed(self, target_stem_path: Path, step_ev: float, count: int = 3) -> CaptureResult:
        base_frame = self.frame_bgr().astype(np.float32)
        ev_list = [0.0, -abs(step_ev), abs(step_ev)] if count == 3 else [0.0]
        shots: list[BracketShot] = []
        for ev in ev_list:
            gain = 2.0 ** ev
            img = np.clip(base_frame * gain, 0, 255).astype(np.uint8)
            stem = Path(target_stem_path)
            if ev == 0.0:
                out = stem.with_suffix(".jpg")
            else:
                tag = f"{ev:+.1f}".replace(".0", "").replace(".", "p")
                out = stem.with_name(f"{stem.name}_ev{tag}.jpg")
            out.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError("模拟包围照片编码失败")
            with out.open("xb") as fp:
                fp.write(buf.tobytes())
            shots.append(
                BracketShot(
                    ev=ev,
                    shutter=f"sim({ev:+.1f}EV)",
                    shutter_sec=0.125 * gain,
                    primary_path=out,
                    jpeg_path=None,
                )
            )
        return CaptureResult(primary_path=shots[0].primary_path, jpeg_path=None, is_raw=False, brackets=tuple(shots))

    def capture(self, target_stem_path: Path) -> CaptureResult:
        out = Path(target_stem_path).with_suffix(".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv.imencode(".jpg", self.frame_bgr(), [cv.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("模拟照片编码失败")
        with out.open("xb") as fp:
            fp.write(buf.tobytes())
        return CaptureResult(primary_path=out, jpeg_path=None, is_raw=False)

    def capture_bracket(
        self,
        target_stem_path: Path,
        bracket_count: int = 3,
        step_ev: float = 2.0,
        on_step=None,
    ) -> tuple[CaptureResult, list[dict[str, Any]]]:
        """Simulate multi-EV exposure bracketing in demo mode."""
        stem = Path(target_stem_path)
        stem.parent.mkdir(parents=True, exist_ok=True)
        base_bgr = self.frame_bgr().astype(np.float32)
        offsets = [0.0] if bracket_count == 1 else ([0.0, -step_ev, step_ev] if bracket_count == 3 else [0.0, -2 * step_ev, -step_ev, step_ev, 2 * step_ev])
        records: list[dict[str, Any]] = []
        primary_res: CaptureResult | None = None
        for idx, ev in enumerate(offsets, 1):
            suffix = "" if abs(ev) < 1e-4 else (f"_ev+{int(round(ev))}" if ev > 0 else f"_ev-{int(round(abs(ev)))}")
            out = stem.with_name(stem.name + suffix).with_suffix(".jpg")
            gain = 2.0 ** (ev * 0.45)
            adj = np.clip(base_bgr * gain, 0, 255).astype(np.uint8)
            ok, buf = cv.imencode(".jpg", adj, [cv.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError("模拟包围照片编码失败")
            with out.open("xb") as fp:
                fp.write(buf.tobytes())
            res = CaptureResult(primary_path=out, jpeg_path=None, is_raw=False)
            if idx == 1:
                primary_res = res
            records.append(
                {
                    "target_ev": ev,
                    "actual_ev": ev,
                    "shutter": f"sim({ev:+.1f}EV)",
                    "seconds": round(0.05 * (2.0 ** ev), 6),
                    "suffix": suffix,
                    "file": out.name,
                    "jpeg": None,
                }
            )
        assert primary_res is not None
        return primary_res, records
