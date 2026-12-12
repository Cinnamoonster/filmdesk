"""Unit tests for Darktable 5.x automated negadoctor preset engine and API endpoints."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import tifffile as tif

from filmdesk_engine.color.darktable import (
    FILM_STOCK_PRESETS,
    build_negadoctor_xmp,
    estimate_negadoctor_params,
    list_film_stock_presets,
    pack_negadoctor_params,
)


def _write_synthetic_negative_tiff(path: Path, dtype=np.uint16) -> Path:
    """Create a synthetic linear color negative with orange mask (R>G>B base) and a grey ramp."""
    h, w = 240, 360
    # Orange film base Dmin ≈ (0.70, 0.35, 0.18)
    dmin = np.array([0.70, 0.35, 0.18], dtype=np.float32)
    # Optical density gradient across x (0.05 in shadows -> 1.4 in highlights)
    dens = np.linspace(0.05, 1.40, w, dtype=np.float32)[None, :, None]
    # Add slight per-channel cast to exercise auto wb_high/wb_low neutralization
    chan_mult = np.array([1.0, 1.08, 0.94], dtype=np.float32)[None, None, :]
    lin = dmin[None, None, :] * np.power(10.0, -dens * chan_mult)
    img = np.broadcast_to(lin, (h, w, 3)).copy()
    if dtype == np.uint16:
        arr = np.clip(np.rint(img * 65535.0), 0, 65535).astype(np.uint16)
    else:
        arr = img.astype(np.float32)
    tif.imwrite(path, arr, photometric="rgb")
    return path


def test_pack_negadoctor_params_exact_76_bytes():
    hex_str = pack_negadoctor_params(
        film_stock=1,
        dmin_rgb=(0.72, 0.36, 0.19),
        wb_high_rgb=(1.02, 0.98, 1.00),
        wb_low_rgb=(0.99, 1.01, 1.00),
        d_max=1.55,
        offset=0.0,
        black=-0.02,
        gamma=2.3,
        soft_clip=0.75,
        exposure=1.02,
    )
    raw = bytes.fromhex(hex_str)
    assert len(raw) == 76
    assert len(hex_str) == 152
    unpacked = struct.unpack("<I18f", raw)
    assert unpacked[0] == 1  # color film stock
    assert unpacked[1] == pytest.approx(0.72, abs=1e-5)
    assert unpacked[2] == pytest.approx(0.36, abs=1e-5)
    assert unpacked[3] == pytest.approx(0.19, abs=1e-5)
    assert unpacked[4] == pytest.approx(1.0, abs=1e-5)
    assert unpacked[13] == pytest.approx(1.55, abs=1e-5)
    assert unpacked[16] == pytest.approx(2.3, abs=1e-5)


def test_list_film_stock_presets_has_expected_entries():
    presets = list_film_stock_presets()
    ids = {p["id"] for p in presets}
    assert {"auto_color", "kodak_portra", "kodak_gold", "kodak_ektar", "fuji_c200", "cinestill_800t", "bw_negative"} <= ids
    bw = next(p for p in presets if p["id"] == "bw_negative")
    assert bw["is_bw"] is True
    color = next(p for p in presets if p["id"] == "auto_color")
    assert color["is_bw"] is False


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("preset_id", list(FILM_STOCK_PRESETS.keys()))
def test_estimate_negadoctor_params_u16_and_f32(tmp_path: Path, dtype, preset_id: str):
    src = _write_synthetic_negative_tiff(tmp_path / f"neg_{dtype.__name__}.tif", dtype=dtype)
    est = estimate_negadoctor_params(src, preset_id=preset_id)
    assert est["preset_id"] == preset_id
    assert len(est["params_hex"]) == 152
    # Orange mask R > G > B must be detected accurately
    r, g, b = est["dmin_rgb"]
    assert r > g > b > 0.05
    assert 0.35 <= est["d_max"] <= 4.5
    xmp = build_negadoctor_xmp(est["params_hex"])
    assert 'darktable:operation="negadoctor"' in xmp
    assert 'darktable:modversion="2"' in xmp
    assert est["params_hex"] in xmp


def test_estimate_negadoctor_invalid_preset_raises(tmp_path: Path):
    src = _write_synthetic_negative_tiff(tmp_path / "neg.tif")
    with pytest.raises(ValueError, match="不支持的胶卷预设"):
        estimate_negadoctor_params(src, preset_id="nonexistent_film")


def test_c41_chroma_restoration_boosts_color_and_preserves_neutrals():
    from filmdesk_engine.color.xdr import restore_c41_chroma_linear

    # 1. Pure neutral ramp must stay strictly neutral (zero color cast introduced)
    greys = np.linspace(0.0, 1.0, 32, dtype=np.float32)[:, None]
    neutral_patch = np.repeat(greys[None, :, :], 3, axis=2)
    out_neutral = restore_c41_chroma_linear(neutral_patch, sat_mult=1.50, ref_white=1.0)
    np.testing.assert_allclose(out_neutral[:, :, 0], out_neutral[:, :, 1], atol=1e-4)
    np.testing.assert_allclose(out_neutral[:, :, 1], out_neutral[:, :, 2], atol=1e-4)

    # 2. Desaturated raw-Bayer C-41 foliage green & sky blue must gain meaningful chroma
    muted = np.array(
        [
            [[0.16, 0.22, 0.14], [0.34, 0.42, 0.48]],
        ],
        dtype=np.float32,
    )
    restored = restore_c41_chroma_linear(muted, sat_mult=1.48, ref_white=1.0)
    assert np.all(np.isfinite(restored)) and np.all(restored >= 0.0)
    old_spread = muted.max(axis=-1) - muted.min(axis=-1)
    new_spread = restored.max(axis=-1) - restored.min(axis=-1)
    assert np.all(new_spread > old_spread * 1.35)


def test_estimate_negadoctor_uses_ra4_paper_gamma_and_positive_fog_offset(tmp_path: Path):
    src = _write_synthetic_negative_tiff(tmp_path / "neg_ra4.tif", dtype=np.float32)
    est = estimate_negadoctor_params(src, preset_id="fuji_c400")
    assert 3.1 <= est["gamma"] <= 4.3
    assert est["offset"] >= 0.0
    assert 0.45 <= est["d_max"] <= 1.85
    # Rec.2020 working-space Dmin_B must reflect green->blue matrix mixing (> raw TIFF Dmin_B)
    # so Darktable colorin + negadoctor never underestimates blue base and turns highlights yellow.
    assert est["dmin_work_rgb"][2] > est["dmin_rgb"][2]
