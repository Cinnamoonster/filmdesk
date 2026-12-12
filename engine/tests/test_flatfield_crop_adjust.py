import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import cv2 as cv
import numpy as np
import pytest
import tifffile as tif
from fastapi.testclient import TestClient

from filmdesk_engine.color import FILM_STOCK_PRESETS, density_engine as density, xdr
from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.server import create_app
from filmdesk_engine.stitch import linear


def test_flat_field_corrects_vignette_and_saturates(tmp_path, monkeypatch):
    y, x = np.mgrid[-1:1:240j, -1:1:320j]
    flat = ((1 - 0.21 * (x*x + y*y))[..., None] * [43000, 29000, 18000]).astype(np.uint16)
    src, dst = tmp_path / "light.tif", tmp_path / "flat_field.npy"
    dirty = flat.copy()
    dirty[60, 80] = 0
    tif.imwrite(src, dirty, photometric="rgb")
    linear.build_flat_field(src, dst)
    gain = linear.load_flat_field(dst)
    assert gain.dtype == np.float32 and 0.5 <= gain.min() < gain.max() <= 2
    assert gain[120, 160] == pytest.approx([1, 1, 1], abs=0.01)
    raw = MagicMock()
    raw.raw_pattern = np.zeros((2, 2))
    raw.postprocess.return_value = flat
    monkeypatch.setattr(linear.rawpy, "imread", lambda _: raw)
    raw.__enter__.return_value = raw
    corrected = linear.decode_linear_frame(src, flat_field=gain)
    assert corrected.dtype == np.uint16
    assert np.all(corrected.std(axis=(0, 1)) < flat.std(axis=(0, 1)) * 0.12)
    small = np.full((4, 5, 3), [2, 1, 0.5], dtype=np.float32)
    cropped = linear.decode_linear_frame(src, (300, 220), flat_field=small)
    assert cropped.shape == (220, 300, 3)
    assert cropped[110, 150] == pytest.approx([65535, 29000, 9000], abs=2)


def test_flat_field_api_persistence_latest_and_clear(tmp_path, monkeypatch):
    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    api = "/api/calibration/flat-field"
    dst = tmp_path / "flat_field.npy"
    dst.write_bytes(b"bad")
    assert linear.load_flat_field(dst) is None
    src = tmp_path / "light.tiff"
    tif.imwrite(src, np.ones((80, 100, 3), np.float32), photometric="rgb")
    with TestClient(create_app(eng, "token")) as client:
        assert client.post(api).status_code == 403
        client.headers.update({"X-Desk": "token"})
        assert client.post(api).status_code == 400
        assert client.post(api, json={"source_path": str(src)}).json()["flat_field_path"] == str(dst)
        assert FilmDeskEngine(workspace=tmp_path).snapshot()["flat_field_active"]
        eng.out = tmp_path
        old = tmp_path / "check_old.CR2"
        old.touch()
        os.utime(old, (1, 1))
        latest = tmp_path / "check_new.CR2"
        latest.touch()
        decode = MagicMock(return_value=tif.imread(src))
        monkeypatch.setattr(linear, "decode_linear_frame", decode)
        assert client.post(api).status_code == 200
        decode.assert_called_once_with(latest)
        assert client.get("/api/state").json()["flat_field_active"]
        assert client.post(api + "/clear").status_code == 200
        assert not dst.exists() and not eng.snapshot()["flat_field_active"]


def test_linear_cache_never_reuses_tiles_with_different_calibration(tmp_path, monkeypatch):
    shots = [{"file": f"tile_00{i}.CR2", "pos": [i, 0], "after": "OK"} for i in (1, 2)]
    (tmp_path / "shots.json").write_text(json.dumps(shots))
    (tmp_path / "plan.json").write_text(json.dumps({"mm": 18, "scan_mode": "free"}))
    (tmp_path / "TileConfiguration.txt").write_text("tile_001.tif; ; (0,0)\ntile_002.tif; ; (1,0)")
    for shot in shots:
        (tmp_path / shot["file"]).touch()
    raw = MagicMock()
    raw.__enter__.return_value = raw
    raw.raw_pattern = np.zeros((2, 2))
    raw.postprocess.return_value = np.full((40, 60, 3), 20000, np.uint16)
    monkeypatch.setattr(linear.rawpy, "imread", lambda _: raw)
    monkeypatch.setattr(linear, "stitch_tiff_folder", lambda folder, notify: folder)
    plain = linear.process_linear_stitch(tmp_path)
    path = tmp_path / "flat_field.npy"
    np.save(path, np.full((20, 30, 3), 1.5, np.float32))
    corrected = linear.process_linear_stitch(tmp_path, flat_field_path=path)
    for tile in ("tile_001.tif", "tile_002.tif"):
        assert np.all(tif.imread(plain / tile) == 20000)
        assert np.all(tif.imread(corrected / tile) == 30000)
    assert linear.process_linear_stitch(tmp_path) == plain


def negative_ramp():
    density_ramp = np.linspace(0.02, 1.25, 360, dtype=np.float32)[None, :, None]
    base = np.array([0.7, 0.35, 0.18], dtype=np.float32)
    return np.broadcast_to(base * 10 ** -density_ramp, (240, 360, 3)).copy()


def test_linear_adjustment_neutral_direction_luma_and_clamp():
    sub = negative_ramp()
    params = density.analyze_density_params(sub)
    mid = sub[100:101, 100:101]
    neutral = density.invert_linear_strip(mid, params)
    explicit = density.invert_linear_strip(mid, params, exposure_ev=0, warmth=0, tint=0)
    np.testing.assert_array_equal(neutral, explicit)
    bright = density.invert_linear_strip(mid, params, exposure_ev=1)
    np.testing.assert_allclose(bright, 2 * neutral)
    warm = density.invert_linear_strip(mid, params, warmth=1)
    pink = density.invert_linear_strip(mid, params, tint=1)
    assert warm[0, 0, 0] > neutral[0, 0, 0] and warm[0, 0, 2] < neutral[0, 0, 2]
    assert pink[0, 0, 1] < neutral[0, 0, 1] and np.all(pink[..., ::2] > neutral[..., ::2])
    for adjusted in (warm, pink):
        np.testing.assert_allclose(adjusted @ xdr._LUMA_709, neutral @ xdr._LUMA_709, rtol=1e-5)
    extreme = density.analyze_density_params(sub, exposure_ev=-8, warmth=-2, tint=4)
    np.testing.assert_array_equal(
        density.invert_linear_strip(mid, extreme),
        density.invert_linear_strip(mid, params, exposure_ev=-1.5, warmth=-1, tint=1),
    )


def test_auto_crop_valid_rectangle_and_safe_fallback():
    mask = np.ones((100, 200), np.float32)
    assert density.compute_auto_crop_box(mask, 2000, 1000) is None
    mask[:] = 0.64
    mask[10:88, 20:185] = 0.65
    assert density.compute_auto_crop_box(mask, 2000, 1000) == (208, 104, 1842, 876)
    mask[10:20, 60:65] = 0
    assert density.compute_auto_crop_box(mask, 2000, 1000) == (208, 204, 1842, 876)
    mask[40:] = 0
    assert density.compute_auto_crop_box(mask, 2000, 1000) is None


def test_preview_and_exports_crop_before_flip_and_preserve_master(tmp_path, monkeypatch):
    monkeypatch.setattr(xdr, "export_xdr_avif", lambda _: None)
    src = tmp_path / "mosaic.tif"
    image = np.pad(negative_ramp(), ((20, 40), (12, 68), (0, 0)))
    tif.imwrite(src, image, photometric="rgb")
    options = dict(auto_crop=True, exposure_ev=-0.25, warmth=0.35, tint=-0.3)
    graded = density.grade_with_density_engine(src, **options)
    master = Path(graded["output"])
    pixels = tif.imread(master)
    assert pixels.shape == (238, 356, 3) and pixels.min() > 0
    options["flip_horizontal"] = True
    preview = density.render_fast_adjusted_preview(src, **options)
    live = cv.imread(preview["preview_path"])
    assert Path(preview["preview_path"]).name == "graded_live_preview.jpg"
    assert live.shape == pixels.shape
    assert np.abs(live - pixels[:, ::-1, ::-1] / 257).mean() < 2
    np.testing.assert_array_equal(tif.imread(master), pixels)
    np.testing.assert_array_equal(tif.imread(src), image)
    jpg = density.grade_with_density_engine(src, output_format="jpeg", **options)
    assert np.abs(cv.imread(jpg["output"]).astype(float) - live).mean() < 2
    pq = xdr.export_xdr_pq_png(src, **options)
    encoded = cv.imread(pq["xdr_png"], cv.IMREAD_UNCHANGED)
    assert encoded.shape == pixels.shape
    assert encoded[:, 10].mean() > encoded[:, -10].mean()
    brighter = xdr.export_xdr_pq_png(src, **{**options, "exposure_ev": 0.75})
    assert cv.imread(brighter["xdr_png"], cv.IMREAD_UNCHANGED)[:, 160].mean() > encoded[:, 160].mean()


def test_preview_subsample_frontier_seams_and_cache_invalidation(tmp_path):
    src = tmp_path / "large.tif"
    image = np.random.default_rng(42).integers(2000, 40000, size=(1280, 3200, 3), dtype=np.uint16)
    tif.imwrite(src, image, photometric="rgb")
    profile = "frontier_sp3000"
    stamp = src.stat().st_mtime_ns
    base, _, _ = density._preview_base(src, stamp, "auto_color", profile, None)
    assert base.shape == (640, 1600, 3)
    small = image[::2, ::2].astype(np.float32) / 65535
    params = density.analyze_density_params(small[::2, ::2], scanner_profile=profile,
                                            preset_cfg=FILM_STOCK_PRESETS["auto_color"])
    np.testing.assert_allclose(base, density.invert_linear_strip(small, params), atol=1e-5)
    tif.imwrite(src, negative_ramp(), photometric="rgb")
    os.utime(src, ns=(stamp, stamp + 1_000_000_000))
    result = density.render_fast_adjusted_preview(src, scanner_profile=profile)
    assert cv.imread(result["preview_path"]).shape == (240, 360, 3)


def test_color_http_live_preview_reset_and_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(xdr, "export_xdr_avif", lambda _: None)
    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    src = tmp_path / "mosaic.tif"
    tif.imwrite(src, np.pad(negative_ramp(), ((15, 15), (10, 10), (0, 0))), photometric="rgb")
    preview, reset, crop = ("/api/color/" + action for action in ("preview-adjust", "reset-adjust", "auto-crop"))
    with TestClient(create_app(eng, "token")) as client:
        for api in (preview, reset, crop):
            assert client.post(api, json={"enabled": True}).status_code == 403
        client.headers.update({"X-Desk": "token"})
        assert client.post(preview, json={}).status_code == 400
        assert client.post(crop, json={"enabled": True}).json()["auto_crop"]
        eng.last_mosaic_path = str(src)
        changed = client.post(preview, json={"exposure_ev": -3, "warmth": 2, "tint": -2}).json()
        path = changed["preview_path"]
        live = cv.imread(path)
        assert live.shape[:2] == (238, 356)
        assert client.get("/api/mosaic/preview", params={"path": path}).status_code == 200
        state = client.get("/api/state").json()
        assert (state["exposure_ev"], state["warmth"], state["tint"]) == (-1.5, 1, -1)
        assert state["last_preview"] == path and not state["last_graded"]
        graded = client.post("/api/darktable/grade", json={"output_format": "jpeg"}).json()
        assert np.abs(cv.imread(graded["output"]).astype(float) - live).mean() < 2
        pq = client.post("/api/hdr/export-xdr", json={}).json()
        expected = xdr.export_xdr_pq_png(src, tmp_path / "expected.png", preset_id="auto_color",
                                         auto_crop=True, exposure_ev=-1.5, warmth=1, tint=-1)
        np.testing.assert_array_equal(cv.imread(pq["xdr_png"], -1), cv.imread(expected["xdr_png"], -1))
        neutral = client.post(reset).json()
        assert neutral["exposure_ev"] == neutral["warmth"] == neutral["tint"] == 0
        assert neutral["auto_crop"] and cv.imread(path).mean() > live.mean()
        assert not client.post(crop, json={"enabled": False}).json()["auto_crop"]
        assert cv.imread(path).shape[:2] == (270, 380)
