"""Render linear RGB as 16-bit Rec.2020 / ST 2084 PNG with PNG 3 HDR metadata.

Unprofiled film inversion is rendered in a linear-sRGB working space, then
converted to Rec.2020. This is a rendering assumption, not camera calibration.
PNG metadata cannot itself guarantee HDR presentation in a particular viewer.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import tifffile as tif

# Linear sRGB (D65) -> linear BT.2020 (D65), before the PQ transfer function.
_SRGB_TO_2020 = np.array([
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
], dtype=np.float32)
_2020_TO_SRGB = np.linalg.inv(_SRGB_TO_2020).astype(np.float32)
_LUMA_709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_LUMA_2020 = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)
_GAMMA_FILM = 1.55

# Row-normalized C-41 dye + unprofiled Bayer CFA cross-talk unmixing matrix in linear positive light.
# Each row sums strictly to 1.0 so neutral greys (R == G == B) remain 100% invariant.
C41_DYE_UNMIX = np.array([
    [1.30, -0.23, -0.07],
    [-0.13, 1.26, -0.13],
    [-0.06, -0.24, 1.30],
], dtype=np.float32)

# Oklab perceptual forward / inverse matrices (Björn Ottosson) for hue-linear chroma restoration.
_OKLAB_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)
_OKLAB_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float32)
_OKLAB_M1_INV = np.linalg.inv(_OKLAB_M1).astype(np.float32)
_OKLAB_M2_INV = np.linalg.inv(_OKLAB_M2).astype(np.float32)


def restore_c41_chroma_linear(
    lin_rgb: np.ndarray,
    sat_mult: float = 1.42,
    ref_white: float = 1.0,
) -> np.ndarray:
    """Restore authentic C-41 color saturation from unprofiled Bayer-RAW density inversion.

    Combines row-normalized dye/CFA spectral cross-talk unmixing with an Oklab perceptual
    vibrance envelope that protects deep shadow grain and rolls off smoothly near paper white
    so clouds and neutral greys stay crisp and color-cast-free.
    """
    scale = max(float(ref_white), 1e-6)
    norm = np.maximum(lin_rgb.astype(np.float32, copy=False) / scale, 0.0)

    # 1. Neutral-preserving spectral cross-talk unmixing across midtones
    luma = (norm @ _LUMA_709)[..., None]
    w_mid = np.clip((luma - 0.006) / 0.035, 0.25, 1.0) * np.clip((1.05 - luma) / 0.35, 0.20, 1.0)
    unmixed = norm @ C41_DYE_UNMIX.T
    # Prevent negative channel excursions while preserving unbounded >1.0 HDR highlights
    norm = np.maximum(norm * (1.0 - w_mid) + unmixed * w_mid, 0.0)

    if abs(float(sat_mult) - 1.0) <= 1e-3:
        return (norm * scale).astype(np.float32, copy=False)

    # 2. Hue-linear Oklab chroma & vibrance expansion
    lms = np.maximum(norm @ _OKLAB_M1.T, 0.0)
    lab = np.cbrt(lms) @ _OKLAB_M2.T
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    chroma = np.sqrt(a * a + b * b)

    shadow_env = np.clip((L - 0.08) / 0.16, 0.35, 1.0)
    white_env = np.clip((0.98 - L) / 0.22, 0.15, 1.0)
    vib_guard = 1.0 / (1.0 + np.power(chroma / 0.15, 2.0))
    gain = 1.0 + (float(sat_mult) - 1.0) * shadow_env * white_env * (0.55 + 0.45 * vib_guard)

    lab[..., 1] = a * gain
    lab[..., 2] = b * gain
    lms_out = np.power(np.maximum(lab @ _OKLAB_M2_INV.T, 0.0), 3.0)
    out = np.maximum(lms_out @ _OKLAB_M1_INV.T, 0.0)
    return (out * scale).astype(np.float32, copy=False)


def _validate_luminance(peak_nits: float, paper_white_nits: float = 203.0) -> None:
    if not (np.isfinite(peak_nits) and np.isfinite(paper_white_nits)
            and 0 < paper_white_nits < peak_nits <= 10000):
        raise ValueError("亮度必须满足 0 < paper_white_nits < peak_nits <= 10000。")


def _pq_encode(nits: np.ndarray) -> np.ndarray:
    """ST 2084 inverse EOTF, absolute cd/m² -> full-range PQ code values."""
    m1, m2 = 2610 / 16384, 2523 / 32
    c1, c2, c3 = 3424 / 4096, 2413 / 128, 2392 / 128
    p = np.power(np.clip(nits.astype(np.float64) / 10000, 0, 1), m1)
    return np.power((c1 + c2 * p) / (1 + c3 * p), m2)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)


def _hdr_chunks(peak: float, white: float) -> bytes:
    # W3C PNG 3 uses cLLI (capital I), not the nonstandard spelling cLLi.
    return b''.join((
        _chunk(b'cICP', b'\x09\x10\x00\x01'),
        _chunk(b'cLLI', struct.pack('>II', int(peak * 10000), int(white * 1.5 * 10000))),
        _chunk(b'mDCV', struct.pack('>8H2I', 35400, 14600, 8500, 39850,
                                   6550, 2300, 15635, 16450, int(peak * 10000), 1)),
    ))


def export_xdr_avif(xdr_png: str | Path, out_avif: str | Path | None = None) -> Path | None:
    """Optionally encode 10-bit, full-range, identity-matrix BT.2020 PQ AVIF."""
    encoder = shutil.which('avifenc')
    if encoder is None:
        return None
    source = Path(xdr_png).expanduser().resolve()
    target = Path(out_avif).expanduser().resolve() if out_avif else source.with_suffix('.avif')
    if source == target:
        raise ValueError("AVIF 输出不能覆盖 PNG 输入。")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.xdr-avif-', dir=target.parent) as work:
        temp = Path(work) / 'output.avif'
        subprocess.run([encoder, '--depth', '10', '--cicp', '9/16/0', '--range', 'full',
                        '-q', '85', str(source), str(temp)],
                       check=True, capture_output=True, text=True, timeout=600)
        if not temp.is_file() or temp.stat().st_size == 0:
            raise OSError("avifenc 未生成有效输出。")
        os.replace(temp, target)
    return target


def _detect_holder_border_mask(
    sample: np.ndarray,
    non_empty: np.ndarray,
    core_p005: np.ndarray,
) -> np.ndarray | None:
    """Detect an opaque physical film-holder frame connected to the outer mosaic boundary.

    On real negative scans, the black plastic holder outside the film frame has near-zero
    transmission (10-40x darker than the brightest highlight inside the actual photograph),
    or weak achromatic lens-flare scatter (where R/G lack the orange base and remain far below
    core R/G transmission). Without masking, negative inversion turns that plastic border into
    a blinding white glare around the positive image.
    """
    sh, sw = sample.shape[:2]
    if sh < 32 or sw < 32:
        return None
    thr_rgb = np.minimum(core_p005 * 0.55, 0.095)
    rg_thr = min(float(np.mean(core_p005[:2])) * 0.48, 0.075)
    if np.all(thr_rgb <= 1e-4) and rg_thr <= 1e-4:
        return None
    cand_rgb = np.all(sample < thr_rgb[None, None, :], axis=-1)
    # Catch lens-flared black plastic holder tabs (achromatic grey scatter where R & G are dark
    # even if B slightly exceeds the orange-masked blue highlight floor)
    cand_rg = (sample[..., :2].mean(axis=-1) < rg_thr) & (sample[..., 2] < 0.065)
    cand = non_empty & (cand_rgb | cand_rg)
    if not cand.any():
        return None

    # Only activate when the outer 5% perimeter has substantial opaque holder coverage (>6%)
    by = max(1, int(sh * 0.05))
    bx = max(1, int(sw * 0.05))
    perim = np.zeros((sh, sw), dtype=bool)
    perim[:by, :] = perim[-by:, :] = perim[:, :bx] = perim[:, -bx:] = True
    perim_non_empty = perim & non_empty
    if int(perim_non_empty.sum()) < 32:
        return None
    if float((cand & perim).sum()) / float(perim_non_empty.sum()) < 0.06:
        return None

    # Keep only components 8-connected to the outer perimeter (or empty-canvas boundary)
    empty_dilated = cv.dilate((~non_empty).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    seeds = cand & (perim | empty_dilated)
    if not seeds.any():
        return None
    num_labels, labels = cv.connectedComponents(cand.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return None
    seed_ids = np.unique(labels[seeds])
    seed_ids = seed_ids[seed_ids > 0]
    if seed_ids.size == 0:
        return None
    holder = np.isin(labels, seed_ids)
    # Absorb the beveled/soft-focus inner lip of the plastic film holder, never intruding into core
    lip_px = max(3, int(round(min(sh, sw) * 0.012)))
    holder_u8 = cv.morphologyEx(holder.astype(np.uint8) * 255, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    holder_u8 = cv.dilate(holder_u8, cv.getStructuringElement(cv.MORPH_ELLIPSE, (lip_px * 2 + 1, lip_px * 2 + 1)))
    holder_u8[int(sh * 0.12) : int(sh * 0.88), int(sw * 0.11) : int(sw * 0.89)] = 0
    blur_k = max(9, (lip_px | 1) * 2 + 1)
    keep_weight = 1.0 - (cv.GaussianBlur(holder_u8.astype(np.float32), (blur_k, blur_k), lip_px * 0.6) / 255.0)
    return np.clip(keep_weight, 0.0, 1.0)


def export_xdr_pq_png(
    mosaic_tif: str | Path,
    out_png: str | Path | None = None,
    peak_nits: float = 1000.0,
    paper_white_nits: float = 203.0,
    negative: bool = True,
    preset_id: str | None = None,
    scanner_profile: str = "noritsu_hs1800",
    flip_horizontal: bool = False,
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
    exposure_ev: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    auto_crop: bool = False,
    neutralize_highlights: bool = True,
    locked_recipe: dict | None = None,
    spectral_prior_matrix: list[list[float]] | np.ndarray | None = None,
    spectral_prior_meta: dict[str, Any] | None = None,
    capture_binding: dict[str, Any] | None = None,
) -> dict:
    """Render HDR using shared Beer-Lambert density-domain unmixing, core paper-white anchor, and smooth highlight shoulder.

    Float TIFF values are relative linear light (uint16 is divided by 65535).
    Negative film performs Integral->Analytical density unmixing inside the central photograph core
    (matching Noritsu HS-1800 / Frontier SP-3000 / Flextight X5 profiles) so film-holder borders
    never crush midtones or cause yellow/blue casts. Positive input uses 1.0 as paper white.
    """
    from .density_engine import (
        _adjust_positive, analyze_density_params, clamp_adjustments, compute_auto_crop_box, invert_linear_strip,
    )

    controls = clamp_adjustments(exposure_ev, warmth, tint)
    peak_nits, paper_white_nits = float(peak_nits), float(paper_white_nits)
    _validate_luminance(peak_nits, paper_white_nits)
    source = Path(mosaic_tif).expanduser().resolve()
    target = Path(out_png).expanduser().resolve() if out_png else source.with_name('mosaic_xdr_pq.png')
    if target == source:
        raise ValueError("PNG 输出不能覆盖 TIFF 输入。")
    with tif.TiffFile(source) as f:
        page = f.pages[0]
        if (len(f.pages) != 1 or page.dtype not in (np.dtype('uint16'), np.dtype('float32'))
                or len(page.shape) != 3 or page.shape[2] != 3 or page.photometric != 2):
            raise ValueError("XDR 输入必须为单页 RGB uint16 或 float32 线性 TIFF。")
        img = tif.memmap(source, mode='r') if page.is_memmappable else page.asarray()
    divisor = 65535.0 if img.dtype.kind == 'u' else 1.0
    stride = max(1, int(np.ceil(np.sqrt(img.shape[0] * img.shape[1] / 1_000_000))))
    if auto_crop and negative:
        # Use the same mask grid as SDR so both exports get identical frame bounds.
        stride = max(1, img.shape[1] // 1600)
    sample = img[::stride, ::stride].astype(np.float32) / divisor
    if not np.isfinite(sample).all() or np.any(sample < 0):
        raise ValueError("线性 TIFF 含负值、NaN 或无穷值。")
    # Exclude empty canvas and clipped light-table pixels from film-base estimation.
    sample_peak = float(sample.max()) if sample.size else 1.0
    hi_cap = 0.96 if sample_peak <= 1.05 else sample_peak * 0.96
    non_empty = sample.max(axis=-1) > 1e-5
    valid = non_empty & (sample.max(axis=-1) <= hi_cap)
    if negative and not valid.any() and non_empty.any() and sample_peak > 1.05:
        valid = non_empty

    dmin_tiff = np.ones(3, dtype=np.float32)
    anchor = 1.0
    dens_params: dict | None = None
    mask_sub: np.ndarray | None = None

    if negative:
        if not valid.any():
            raise ValueError("没有可用于估计片基的有效画幅（全黑或灯板触顶）。")
        from .darktable import FILM_STOCK_PRESETS

        preset_cfg = FILM_STOCK_PRESETS.get(preset_id) if preset_id else None
        dens_params = analyze_density_params(
            sample,
            scanner_profile=scanner_profile,
            preset_cfg=preset_cfg,
            locked_dmin=locked_dmin,
            neutralize_highlights=neutralize_highlights,
            locked_recipe=locked_recipe,
            spectral_prior_matrix=spectral_prior_matrix,
        )
        dmin_tiff = dens_params["dmin"]
        mask_sub = dens_params["mask_sub"]

        locked_anchor = None
        if isinstance(locked_recipe, dict) and locked_recipe.get("xdr_anchor") is not None:
            try:
                cand = float(locked_recipe["xdr_anchor"])
                if np.isfinite(cand) and cand > 1e-8:
                    locked_anchor = cand
            except (TypeError, ValueError):
                locked_anchor = None

        if locked_anchor is not None:
            anchor = locked_anchor
        else:
            sh, sw = sample.shape[:2]
            y0, y1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
            x0, x1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
            core_sample = sample[y0:y1, x0:x1]
            core_valid = valid[y0:y1, x0:x1]
            if int(core_valid.sum()) < 64:
                core_sample = sample
                core_valid = valid
            # Measure paper white before adjustments, otherwise anchoring cancels exposure.
            sample_lin_pos = invert_linear_strip(core_sample, dens_params, unbounded_hdr=True)
            sample_2020 = np.maximum(sample_lin_pos @ _SRGB_TO_2020.T, 0.0)
            core_luma = (sample_2020 @ _LUMA_2020)[core_valid]
            # Anchor 92nd-percentile core photo highlight to paper_white_nits (203 nits)
            anchor = max(float(np.percentile(core_luma, 92)), 1e-8)

    full_h, full_w = img.shape[:2]
    crop_mask = mask_sub if mask_sub is not None else non_empty
    box = compute_auto_crop_box(crop_mask, full_w, full_h) if auto_crop else None
    left, top, right, bottom = box or (0, 0, full_w, full_h)
    encoded = np.empty((bottom - top, right - left, 3), dtype=np.uint16)
    max_nits = 0.0
    for y in range(top, bottom, 128):
        y_end = min(y + 128, bottom)
        linear = img[y:y_end, left:right].astype(np.float32) / divisor
        if not np.isfinite(linear).all() or np.any(linear < 0):
            raise ValueError("线性 TIFF 含负值、NaN 或无穷值。")
        content = linear.max(axis=-1) > 1e-5
        if negative:
            assert dens_params is not None
            pos_lin = invert_linear_strip(linear, dens_params, unbounded_hdr=True, **controls)
            rgb_nits = np.maximum(0.0, (pos_lin @ _SRGB_TO_2020.T) * (paper_white_nits / anchor))
            if mask_sub is not None:
                sh_sub = mask_sub.shape[0]
                sy0 = max(0, int(np.floor(y * sh_sub / full_h)))
                sy1 = min(sh_sub, int(np.ceil(y_end * sh_sub / full_h)) + 1)
                strip_keep = cv.resize(mask_sub[sy0:sy1], (full_w, y_end - y), interpolation=cv.INTER_LINEAR)
                rgb_nits *= strip_keep[:, left:right, None]
        else:
            linear = _adjust_positive(linear, **controls)
            rgb_nits = np.maximum(0.0, (linear @ _SRGB_TO_2020.T) * (paper_white_nits / anchor))
        # Scale RGB together to preserve chromaticity and avoid per-channel clipping.
        level = rgb_nits.max(axis=-1)
        excess = np.maximum(level - paper_white_nits, 0)
        shoulder = paper_white_nits + (peak_nits - paper_white_nits) * (-np.expm1(-excess / (peak_nits - paper_white_nits)))
        mapped = np.where(level <= paper_white_nits, level, shoulder)
        rgb_nits *= (mapped / np.maximum(level, 1e-8))[..., None]
        rgb_nits[~content] = 0
        max_nits = max(max_nits, float(np.max(rgb_nits @ _LUMA_2020)))
        strip_pq = np.rint(_pq_encode(rgb_nits) * 65535).astype(np.uint16)
        if flip_horizontal:
            strip_pq = strip_pq[:, ::-1, :]
        encoded[y - top:y_end - top] = strip_pq

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.xdr-png-', dir=target.parent) as work:
        plain, tagged = Path(work) / 'plain.png', Path(work) / 'tagged.png'
        if not cv.imwrite(str(plain), cv.cvtColor(encoded, cv.COLOR_RGB2BGR)):
            raise OSError("16-bit PNG 编码失败。")
        with plain.open('rb') as src, tagged.open('wb') as dst:
            header = src.read(33)  # signature + complete IHDR (including CRC)
            if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
                raise OSError("PNG 头部无效。")
            dst.write(header)
            dst.write(_hdr_chunks(peak_nits, paper_white_nits))
            shutil.copyfileobj(src, dst)
        os.replace(tagged, target)

    from .. import __version__
    from .calibration import file_sha256

    matrix_source = (
        dens_params.get("matrix_source", "empirical_scanner")
        if dens_params is not None
        else "positive_passthrough"
    )
    recipe_path = target.with_name(f"{target.name}.recipe.json")
    recipe_payload = {
        "schema_version": 2,
        "engine_version": __version__,
        "engine": "xdr_pq",
        "supported_modes": ["density", "theoretical_prior"],
        "calibrated_profile_supported": False,
        "negative": bool(negative),
        "matrix_source": matrix_source,
        "spectral_prior": spectral_prior_meta if (negative and spectral_prior_matrix is not None) else None,
        "source": str(source),
        "input_sha256": file_sha256(source),
        "output": str(target),
        "scanner_profile": scanner_profile,
        "preset_id": preset_id,
        "roll_lock_mode": dens_params["roll_lock_mode"] if dens_params is not None else "off",
        "neutralize_highlights": bool(neutralize_highlights),
        "flip_horizontal": bool(flip_horizontal),
        "auto_crop": bool(auto_crop),
        "crop_box": list(box) if box is not None else None,
        "exposure_ev": float(controls["exposure_ev"]),
        "warmth": float(controls["warmth"]),
        "tint": float(controls["tint"]),
        "peak_nits": peak_nits,
        "paper_white_nits": paper_white_nits,
        "max_content_nits": round(float(max_nits), 4),
        "xdr_anchor": round(float(anchor), 8),
        "dmin": [round(float(x), 6) for x in dmin_tiff.tolist()] if negative else None,
        "density_matrix": (
            [[round(float(v), 6) for v in row] for row in dens_params["density_matrix"].tolist()]
            if dens_params is not None
            else None
        ),
        "capture_binding": capture_binding,
        "color_assumption": "unprofiled linear sRGB working render -> Rec.2020",
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=".xdr-recipe-", suffix=".json", dir=target.parent, delete=False,
    ) as rf:
        tmp_recipe = Path(rf.name)
        json.dump(recipe_payload, rf, ensure_ascii=False, indent=2)
    try:
        os.replace(tmp_recipe, recipe_path)
    finally:
        if tmp_recipe.exists():
            tmp_recipe.unlink(missing_ok=True)

    result = {'xdr_png': str(target), 'xdr_avif': '', 'recipe_path': str(recipe_path),
              'peak_nits': peak_nits, 'paper_white_nits': paper_white_nits,
              'max_content_nits': max_nits, 'xdr_anchor': round(float(anchor), 8),
              'matrix_source': matrix_source,
              'dmin_rgb': dmin_tiff.tolist() if negative else None,
              'color_assumption': 'unprofiled linear sRGB working render -> Rec.2020'}
    try:
        avif = export_xdr_avif(target)
        result['xdr_avif'] = str(avif) if avif else ''
    except (OSError, subprocess.SubprocessError) as exc:
        # Optional AVIF failure must not hide a successfully published HDR PNG.
        result['avif_error'] = str(exc)
    return result
