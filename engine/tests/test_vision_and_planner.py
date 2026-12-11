"""Tests for film planning, perforation calibration, visual tracking, auto-shutter, undo, and freeze guard."""
from __future__ import annotations

import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.vision import build_plan, extract_features, match_features, to_tracking_gray


def test_plan_presets_and_custom():
    p135 = build_plan("135", 18.0)
    assert (p135["nx"], p135["ny"], len(p135["points"])) == (3, 3, 9)

    p_edge = build_plan("135edge", 18.0)
    assert (p_edge["nx"], p_edge["ny"], len(p_edge["points"])) == (3, 4, 12)

    p66 = build_plan("66", 18.0)
    assert (p66["nx"], p66["ny"], len(p66["points"])) == (5, 7, 35)

    p_custom = build_plan("custom", 18.0, custom_film_w=68.0, custom_film_h=56.0)
    assert p_custom["nx"] >= 5 and p_custom["ny"] >= 7


def test_full_demo_nine_tile_cycle_undo_and_freeze_guard(tmp_path: Path):
    eng = FilmDeskEngine(workspace=tmp_path)
    eng.heartbeat = time.monotonic()

    # 1. Perforation calibration in demo mode
    eng.handle_command({"cmd": "cal", "pitch": 4.75})
    eng.step()
    assert eng.calib is not None
    assert abs(eng.calib["width_mm"] - 18.0) < 0.05
    assert "preview" in eng.calib

    # 2. Rotation, blank rejection, and overshoot displacement check
    eng.handle_command({"cmd": "start", "fmt": "135", "width": 18.0, "hold": 0.8})
    b = eng.demo.frame_bgr()
    key = extract_features(to_tracking_gray(b))
    rot = cv.warpAffine(b, cv.getRotationMatrix2D((512, 340), 1.0, 1.0), (1024, 680))
    m_rot = match_features(key, extract_features(to_tracking_gray(rot)))
    assert m_rot is not None and abs(abs(m_rot["rot"]) - 1.0) < 0.1
    assert match_features(key, extract_features(to_tracking_gray(b * 0))) is None

    eng.demo.x = 11.0
    m_over = match_features(key, extract_features(to_tracking_gray(eng.demo.frame_bgr())))
    assert m_over is not None and abs(m_over["shift"][0] * 18.0 + 11.0) < 0.1

    # 3. Manual first shot + staying on spot must not auto-refire
    eng.demo.x = 0.0
    eng.handle_command({"cmd": "snap"})
    eng.step()
    assert len(eng.history) == 1

    eng.handle_command({"cmd": "arm"})

    def tick():
        eng.heartbeat = time.monotonic()
        eng.step()

    for _ in range(11):
        tick()
        time.sleep(0.08)
    assert len(eng.history) == 1

    # 4. Complete tiles 2..9 via automatic stillness trigger
    for j in range(2, 10):
        eng.handle_command({"cmd": "nudge", "goto": True})
        for _ in range(24):
            tick()
            if len(eng.history) == j:
                break
            time.sleep(0.095)
        assert len(eng.history) == j, eng.packet.get("reason")

    assert not eng.auto
    assert all(rec["method"] == "auto" for rec in eng.history[1:])

    # 5. Undo renames and retains old files
    eng.handle_command({"cmd": "undo"})
    tick()
    assert len(eng.history) == 8
    assert len(list(eng.out.glob("retake-*"))) == 2

    # 6. Frozen live-view stream protection in USB mode
    class StuckCam:
        is_demo = False

        def preview_jpeg(self):
            return cv.imencode(".jpg", eng.demo.frame_bgr())[1].tobytes()

        def close(self):
            pass

    eng.cam = StuckCam()
    eng.mode = "usb"
    eng.handle_command({"cmd": "arm"})
    tick()
    eng.last_change -= 1.0
    tick()
    assert not eng.auto
    assert "重复帧" in eng.packet.get("reason", "")
