"""Tests for workspace roll-state persistence, anti-drift capture guard, spectral prior mode, and chart wizard API."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile as tif
from fastapi.testclient import TestClient

from filmdesk_engine.color import colorimetry as col
from filmdesk_engine.color import spectral_prior as sp
from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.server import create_app


def _make_chart_tif(path: Path, base: np.ndarray, ref_id: str, seed: int) -> tuple[Path, list[list[float]]]:
    rng = np.random.default_rng(seed)
    ref_lin = col.load_colorchecker_reference(ref_id)["ref_linear"]
    cell, pad = 60, 40
    h, w = 4 * cell + 2 * pad, 6 * cell + 2 * pad
    canvas = np.full((h, w, 3), 0.015, dtype=np.float64)
    gamma = np.array([0.58, 0.65, 0.74], dtype=np.float64)
    offset = np.array([1.28, 1.36, 1.48], dtype=np.float64)
    crosstalk = np.array([
        [0.88, 0.10, 0.02],
        [0.08, 0.84, 0.08],
        [0.03, 0.14, 0.83],
    ], dtype=np.float64)
    idx = 0
    for r in range(4):
        for c in range(6):
            y0, y1 = pad + r * cell + 4, pad + (r + 1) * cell - 4
            x0, x1 = pad + c * cell + 4, pad + (c + 1) * cell - 4
            log_h = np.log10(np.clip(ref_lin[idx], 1e-4, 1.0))
            d_anal = offset + gamma * log_h + 0.03 * (log_h ** 2)
            d_int = np.maximum(0.02, d_anal @ crosstalk.T)
            lin = base * np.power(10.0, -d_int)
            patch = np.clip(lin[None, None, :] + rng.normal(0.0, 0.0004, size=(y1 - y0, x1 - x0, 3)), 1e-5, 1.0)
            canvas[y0:y1, x0:x1] = patch
            idx += 1
    tif.imwrite(path, np.rint(np.clip(canvas, 0.0, 1.0) * 65535.0).astype(np.uint16), photometric="rgb")
    corners = [
        [float(pad), float(pad)],
        [float(pad + 6 * cell), float(pad)],
        [float(pad + 6 * cell), float(pad + 4 * cell)],
        [float(pad), float(pad + 4 * cell)],
    ]
    return path, corners


def test_roll_state_persistence_and_anti_drift_capture_guard(tmp_path):
    class FakeCam:
        def __init__(self) -> None:
            self.shutter = "1/30"
            self.iso = "100"
            self.aperture = "8"
            self.shots = 0

        def info(self) -> dict:
            return {
                "model": "Canon EOS 5D Mark II",
                "certified": True,
                "fields": {
                    "shutterspeed": {"value": self.shutter, "choices": ["1/30", "1/15"], "readonly": False},
                    "iso": {"value": self.iso, "choices": ["100", "200"], "readonly": False},
                    "aperture": {"value": self.aperture, "choices": ["8", "5.6"], "readonly": False},
                },
            }

        def set_value(self, name: str, val: str) -> str:
            setattr(self, "shutter" if name == "shutterspeed" else name, val)
            return val

        def capture(self, stem: Path, **_kw):
            self.shots += 1
            raise AssertionError("Should never fire capture when drift guard blocks!")

    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    cam = FakeCam()
    eng.cam = cam
    eng.mode = "usb"
    eng.meta = cam.info()

    blank_tif = tmp_path / "blank.tif"
    base = np.array([0.80, 0.52, 0.32], dtype=np.float32)
    tif.imwrite(blank_tif, np.rint(np.broadcast_to(base, (90, 90, 3)) * 65535.0).astype(np.uint16), photometric="rgb")

    eng.lock_roll_dmin(str(blank_tif), mode="dmin")
    eng.set_spectral_prior(enabled=True, backlight_id="LED-B3", strength=0.45)

    # Guard must block software mutation of shutter/ISO/aperture while roll is locked
    with pytest.raises(ValueError, match="防漂移锁"):
        eng.handle_command({"cmd": "set", "name": "shutterspeed", "value": "1/15"})
    with pytest.raises(ValueError, match="防漂移锁"):
        eng.handle_command({"cmd": "set", "name": "aperture", "value": "5.6"})

    # Simulate physical dial bump on the camera body -> _shoot MUST block before firing shutter!
    cam.aperture = "5.6"
    eng.auto = True
    dummy_bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    dummy_gray = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="防漂移拦截"):
        eng._shoot(dummy_bgr, dummy_gray, None, (0.0, 0.0), 0.0, 1.0, None, "manual")
    assert cam.shots == 0
    assert eng.auto is False

    # Restart engine on same workspace -> roll_state.json must restore all settings faithfully
    eng2 = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    assert eng2.roll_lock_mode == "dmin"
    assert eng2.roll_capture_guard is True
    assert eng2.spectral_prior_enabled is True
    assert eng2.spectral_prior_backlight == "LED-B3"
    assert abs(eng2.spectral_prior_strength - 0.45) < 1e-4
    np.testing.assert_allclose(eng2.locked_dmin_rgb, [0.80, 0.52, 0.32], atol=1e-3)
    assert eng2.roll_lock_exposure["aperture"] == "8"


def test_optical_diagnostics_spectral_prior_export_and_chart_wizard_http(tmp_path):
    # Warm LED-B1 must show higher red/blue and max-channel/blue disparity than daylight LED-B5 on 5D2,
    # while LED-B5 orange-mask bare-backlight blue transmission loss is ~2.175 EV.
    d_warm = sp.compute_optical_diagnostics("Canon EOS 5D Mark II", "LED-B1")
    d_day = sp.compute_optical_diagnostics("Canon EOS 5D Mark II", "LED-B5")
    assert d_warm["matched_camera_id"] == "Canon_EOS_5D_Mark_II"
    assert d_warm["blue_vs_red_ev"] > d_day["blue_vs_red_ev"] + 0.5
    assert d_warm["blue_vs_max_channel_ev"] > d_day["blue_vs_max_channel_ev"] + 0.5
    assert abs(d_day["base_blue_transmission_loss_ev"] - 2.175) < 0.02

    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    eng.meta = {"model": "Canon EOS 5D Mark II", "fields": {"shutterspeed": {"value": "1/30"}, "iso": {"value": "100"}, "aperture": {"value": "8"}}}

    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank_tif = tmp_path / "blank_base.tif"
    tif.imwrite(blank_tif, np.rint(np.broadcast_to(base, (100, 100, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    train_tif, corners = _make_chart_tif(tmp_path / "chart_0ev.tif", base, "cc24_after2014", seed=101)
    val_tif, val_corners = _make_chart_tif(tmp_path / "chart_val.tif", base, "cc24_after2014", seed=202)
    eng.last_mosaic_path = str(val_tif)

    with TestClient(create_app(eng, "tok")) as client:
        assert client.get("/api/color/priors").status_code == 403
        client.headers.update({"X-Desk": "tok"})

        priors = client.get("/api/color/priors").json()
        assert len(priors["cameras"]) == 52
        assert len(priors["illuminants"]) == 8
        assert priors["matched_camera_id"] == "Canon_EOS_5D_Mark_II"

        # Enable damped theoretical spectral prior and verify .recipe.json provenance
        sp_res = client.post("/api/color/spectral-prior", json={"enabled": True, "backlight_id": "LED-B5", "strength": 0.4})
        assert sp_res.status_code == 200
        mat = np.asarray(sp_res.json()["density_matrix"], dtype=np.float64)
        np.testing.assert_allclose(np.sum(mat, axis=1), 1.0, atol=1e-4)

        g_prior = client.post("/api/darktable/grade", json={"output_format": "tiff16"}).json()
        assert g_prior["matrix_source"] == "theoretical_prior"
        rec_prior = json.loads(Path(g_prior["recipe_path"]).read_text(encoding="utf-8"))
        assert rec_prior["matrix_source"] == "theoretical_prior"
        assert rec_prior["spectral_prior"]["camera_id"] == "Canon_EOS_5D_Mark_II"

        # Roll guard toggle endpoint
        assert client.post("/api/color/roll-guard", json={"enabled": False}).json()["roll_capture_guard"] is False
        assert client.post("/api/color/roll-guard", json={"enabled": True}).json()["roll_capture_guard"] is True

        # Chart wizard preview endpoint
        prev_res = client.post("/api/calibration/chart-preview", json={"chart_path": str(train_tif)})
        assert prev_res.status_code == 200
        pv = prev_res.json()
        assert pv["width"] == 440 and pv["height"] == 320
        assert client.get("/api/mosaic/preview", params={"path": pv["preview_path"]}).status_code == 200

        # Duplicate train/val chart must be rejected with 400
        dup_res = client.post(
            "/api/calibration/fit-chart",
            json={
                "base_path": str(blank_tif),
                "chart_path": str(train_tif),
                "corners": corners,
                "val_chart_path": str(train_tif),
                "reference_id": "cc24_after2014",
            },
        )
        assert dup_res.status_code == 400

        # Valid fit-chart with official cc24_after2014 + independent val frame -> auto-activates calibrated engine
        fit_res = client.post(
            "/api/calibration/fit-chart",
            json={
                "base_path": str(blank_tif),
                "chart_path": str(train_tif),
                "corners": corners,
                "val_chart_path": str(val_tif),
                "val_corners": val_corners,
                "reference_id": "cc24_after2014",
                "model": "poly2",
                "film_stock": "Fujifilm C400",
                "scene_illuminant": "Daylight D55",
                "scan_backlight": "LED-B5",
                "activate": True,
            },
        )
        assert fit_res.status_code == 200
        body = fit_res.json()
        assert body["ok"] is True and body["activated"] is True
        # Note: ColorChecker24 post-2014 Cyan patch lies slightly outside sRGB gamut;
        # in-gamut neutral & skin patches must achieve < 0.5 ΔE00 and overall mean < 2.0.
        assert body["validation_metrics"]["mean_de00"] < 2.0
        assert body["validation_metrics"]["neutral_mean_de00"] < 0.5
        assert body["validation_metrics"]["skin_mean_de00"] < 0.5
        assert Path(body["calibration_file"]).is_file()
        assert Path(body["report_file"]).is_file()

        state = client.get("/api/state").json()
        assert state["calibration_profile_path"] == body["calibration_file"]
