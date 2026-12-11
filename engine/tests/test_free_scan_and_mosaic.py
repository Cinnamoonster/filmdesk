"""Tests for free-scan live mosaic mode, gap radar, multi-anchor relocalization, and irregular 16-bit stitching."""
from __future__ import annotations

import time
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile as tif

from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.stitch import stitch_tiff_folder


def test_free_scan_coverage_gaps_and_relocalization(tmp_path: Path):
    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="demo", default_scan_mode="free")
    eng.handle_command({"cmd": "start", "fmt": "135", "scan_mode": "free", "width": 18.0, "hold": 0.8})
    eng.heartbeat = time.monotonic()

    # Shot 1 at origin (0, 0)
    eng.handle_command({"cmd": "snap"})
    eng.step()
    assert len(eng.history) == 1
    assert eng.last_coverage is not None
    assert eng.last_coverage["coverage_pct"] < 50.0
    assert len(eng.last_coverage["gaps"]) >= 1
    assert len(eng.tile_thumbs[0]) > 100

    # Arm auto and wander freely across the 38x26mm target frame (irregular hand-pushed offsets)
    eng.handle_command({"cmd": "arm"})
    # Deliberately skip bottom-right corner first, then come back to patch it
    waypoints = [
        (9.5, 0.4),
        (19.2, 0.2),
        (18.8, 6.8),
        (9.2, 7.3),
        (0.3, 6.9),
        (0.2, 13.8),
        (9.8, 13.5),
    ]
    for wx, wy in waypoints:
        eng.demo.x, eng.demo.y = wx, wy
        eng.still.clear()
        prev_n = len(eng.history)
        for _ in range(25):
            eng.heartbeat = time.monotonic()
            eng.step()
            if len(eng.history) > prev_n:
                break
            time.sleep(0.09)
        assert len(eng.history) == prev_n + 1, eng.packet.get("reason")

    # Right now bottom-right should still be reported as a gap
    assert eng.last_coverage is not None
    assert eng.last_coverage["complete"] is False
    assert eng.last_coverage["next_aim"] is not None

    # Move to the suggested gap aim to patch the final missing corner
    aim_x, aim_y = eng.last_coverage["next_aim"]
    eng.demo.x, eng.demo.y = aim_x, aim_y
    eng.still.clear()
    prev_n = len(eng.history)
    for _ in range(25):
        eng.heartbeat = time.monotonic()
        eng.step()
        if len(eng.history) > prev_n:
            break
        time.sleep(0.09)

    assert len(eng.history) == prev_n + 1
    assert eng.last_coverage["complete"] is True
    assert eng.last_coverage["coverage_pct"] == 100.0
    # Auto should disarm automatically once 100% coverage is achieved
    assert eng.auto is False


def test_irregular_free_scan_16bit_mosaic_stitching(tmp_path: Path):
    """Verify 16-bit mosaic stitching succeeds on non-grid irregular overlap tiles (including a corner patch)."""
    rng = np.random.default_rng(19)
    base = rng.integers(8000, 56000, (1500, 1900, 3), dtype=np.uint16)
    base = cv.GaussianBlur(base, (5, 5), 1.2)
    for _ in range(450):
        x, y = int(rng.integers(50, 1850)), int(rng.integers(50, 1450))
        r = int(rng.integers(8, 36))
        col = tuple(int(v) for v in rng.integers(10000, 60000, size=3))
        cv.circle(base, (x, y), r, col, 2)

    tile_w, tile_h = 850, 650
    # 5 irregular hand-pushed positions (not a regular grid; tile 5 patches an offset corner)
    true_pos = [
        (0, 0),
        (430, 45),
        (820, 15),
        (60, 360),
        (490, 390),
    ]
    guesses = [
        (0.0, 0.0),
        (440.0, 35.0),
        (810.0, 25.0),
        (50.0, 350.0),
        (500.0, 380.0),
    ]

    ox, oy = 60, 60
    lines = ["# irregular free-scan 16-bit tiles", "dim = 2", ""]
    for idx, ((tx, ty), (gx, gy)) in enumerate(zip(true_pos, guesses), 1):
        crop = np.ascontiguousarray(base[oy + ty : oy + ty + tile_h, ox + tx : ox + tx + tile_w])
        tif.imwrite(
            tmp_path / f"tile_{idx:03d}.tif",
            crop,
            photometric="rgb",
            planarconfig="contig",
            metadata=None,
        )
        lines.append(f"tile_{idx:03d}.tif; ; ({gx:.2f}, {gy:.2f})")

    (tmp_path / "TileConfiguration.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = stitch_tiff_folder(tmp_path, notify=lambda _m: None)
    assert out.is_file()
    with tif.TiffFile(out) as f:
        page = f.pages[0]
        assert page.dtype == np.uint16
        assert page.shape[2] == 3
        assert page.shape[1] >= 1650 and page.shape[0] >= 1030
