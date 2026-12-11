"""Tests for 16-bit planar TIFF mosaic stitching and FastAPI/WebSocket loopback server."""
from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile as tif
from fastapi.testclient import TestClient

from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.server import create_app
from filmdesk_engine.stitch import stitch_tiff_folder


def test_16bit_tiff_mosaic_stitching_end_to_end(tmp_path: Path):
    # Create a rich deterministic 16-bit RGB synthetic negative canvas
    rng = np.random.default_rng(7)
    base = rng.integers(8000, 56000, (1400, 1800, 3), dtype=np.uint16)
    base = cv.GaussianBlur(base, (5, 5), 1.2)
    for _ in range(400):
        x, y = int(rng.integers(50, 1750)), int(rng.integers(50, 1350))
        r = int(rng.integers(8, 36))
        col = tuple(int(v) for v in rng.integers(10000, 60000, size=3))
        cv.circle(base, (x, y), r, col, 2)

    tile_w, tile_h = 900, 700
    # True positions with ~45% overlap and deliberate slight deviation from initial guesses
    true_pos = [
        (0, 0),
        (480, 12),
        (472, 375),
        (-8, 368),
    ]
    guesses = [
        (0.0, 0.0),
        (490.0, 0.0),
        (490.0, 360.0),
        (0.0, 360.0),
    ]

    # Shift origin so all true_pos are positive inside base
    ox, oy = 40, 40
    lines = ["# synthetic 2x2 16-bit tiles", "dim = 2", ""]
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

    out_path = stitch_tiff_folder(tmp_path, notify=lambda _m: None)
    assert out_path == tmp_path / "mosaic.tif"
    assert out_path.is_file()

    with tif.TiffFile(out_path) as f:
        page = f.pages[0]
        assert page.dtype == np.uint16
        assert page.shape[2] == 3
        # Expected span: x from -8 to 480+900 => ~1388; y from 0 to 375+700 => ~1075
        assert abs(page.shape[1] - 1388) <= 3
        assert abs(page.shape[0] - 1075) <= 3


def test_fastapi_server_auth_and_websocket(tmp_path: Path):
    engine = FilmDeskEngine(workspace=tmp_path)
    token = "test-secret-token"
    app = create_app(engine, token)

    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"] is True
        assert client.get("/api/state").status_code == 403

        r_state = client.get("/api/state", headers={"X-Desk": token})
        assert r_state.status_code == 200
        assert r_state.json()["mode"] == "demo"

        r_cmd = client.post("/api/cmd", headers={"X-Desk": token}, json={"cmd": "cal", "pitch": 4.75})
        assert r_cmd.status_code == 200

        with client.websocket_connect(f"/ws/stream?tok={token}") as ws:
            ws.send_json({"type": "heartbeat", "active": True})
            got_state = False
            got_frame = False
            for _ in range(10):
                msg = ws.receive()
                if "text" in msg and msg["text"]:
                    got_state = True
                if "bytes" in msg and msg["bytes"]:
                    assert msg["bytes"].startswith(b"\xff\xd8")
                    got_frame = True
                if got_state and got_frame:
                    break
            assert got_state and got_frame
