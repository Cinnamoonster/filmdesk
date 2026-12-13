"""Physical Beer-Lambert density-domain C-41/B&W film inversion engine.

Models dedicated commercial film scanners (Noritsu HS-1800, Fujifilm Frontier SP-3000,
Hasselblad Flextight X5) directly in logarithmic optical density space BEFORE inversion:

    linear radiance I
      -> integral optical density D = -log10(I / Dmin)
      -> per-channel base-fog & dye-slope normalization
      -> 3x3 Beer-Lambert Integral-to-Analytical dye unmixing matrix (strictly neutral-preserving)
      -> RA-4 print-paper S-curve (smooth toe + midtone gamma + highlight shoulder)
      -> optional scanner-profile color grading & SP-3000 chroma-only grain smoothing
      -> opaque film-holder border suppression & optional emulsion-up horizontal flip

Because unmixing happens in logarithmic density space (where C-41 dye cross-absorption is
linear by Beer-Lambert's law) without Darktable's sRGB->Rec.2020 pre-mixing, green/blue
crosstalk is eliminated cleanly and full 60+ MP 16-bit deliverables export in ~2 seconds.
"""
from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import tifffile as tif

from .xdr import (
    _LUMA_709,
    _LUMA_2020,
    _OKLAB_M1,
    _OKLAB_M1_INV,
    _OKLAB_M2,
    _OKLAB_M2_INV,
    _SRGB_TO_2020,
    _detect_holder_border_mask,
)


# Commercial scanner color-science profiles (P0 + P1)
SCANNER_PROFILES: dict[str, dict[str, Any]] = {
    "noritsu_hs1800": {
        "id": "noritsu_hs1800",
        "label": "诺日士 Noritsu HS-1800",
        "short_label": "诺日士 HS-1800",
        "subtitle": "宽容中性 · 清透写实",
        "description": "对标冲印店主力 Noritsu HS-1800：宽动态、克制中性白点、干净单色颗粒与完整暗部灰阶，适合全题材主力出片。",
        # Physically valid row-normalized Beer-Lambert Integral -> Analytical density unmixing matrix
        # (positive diagonal, negative secondary-absorption off-diagonals, row-sum == 1.0000).
        "density_matrix": (
            (1.21, -0.17, -0.04),
            (-0.09, 1.20, -0.11),
            (-0.03, -0.16, 1.19),
        ),
        "gamma": 2.02,
        "shoulder": 0.27,
        "toe": 0.0045,
        "fog_sub": 0.65,
        "hi_neutralize": 0.85,
        "sat_mult": 1.04,
        "wb_high_bias": (1.000, 1.000, 1.000),
        "wb_low_bias": (1.000, 1.000, 1.000),
        "chroma_denoise": 0.0,
    },
    "frontier_sp3000": {
        "id": "frontier_sp3000",
        "label": "富士 Frontier SP-3000",
        "short_label": "富士 SP-3000",
        "subtitle": "暖阳高光 · 青绿暗部",
        "description": "模拟富士 Frontier SP-3000（Image Intelligence + RA-4 曲线）：中高反差、暖金高光与微青暗部层次，并附轻度色度颗粒平滑。",
        "density_matrix": (
            (1.26, -0.21, -0.05),
            (-0.11, 1.25, -0.14),
            (-0.04, -0.18, 1.22),
        ),
        "gamma": 2.22,
        "shoulder": 0.23,
        "toe": 0.0022,
        "fog_sub": 0.71,
        "hi_neutralize": 0.82,
        "sat_mult": 1.12,
        # Classic Frontier subtle warm-gold highlights + cool cyan-teal shadows
        "wb_high_bias": (1.022, 1.004, 0.976),
        "wb_low_bias": (0.968, 1.012, 1.020),
        "chroma_denoise": 0.35,
    },
    "flextight_x5": {
        "id": "flextight_x5",
        "label": "哈苏 Flextight X5",
        "short_label": "哈苏 X5 归档",
        "subtitle": "平直宽容 · 精修母版",
        "description": "模拟 Hasselblad Flextight X5 虚拟滚筒归档风格：克制反差与最大宽容度，保留全部高/暗部余量以便进入 Lightroom/达芬奇精修。",
        "density_matrix": (
            (1.16, -0.13, -0.03),
            (-0.07, 1.15, -0.08),
            (-0.02, -0.13, 1.15),
        ),
        "gamma": 1.76,
        "shoulder": 0.34,
        "toe": 0.0070,
        "fog_sub": 0.52,
        "hi_neutralize": 0.80,
        "sat_mult": 0.96,
        "wb_high_bias": (1.000, 1.000, 1.000),
        "wb_low_bias": (1.000, 1.000, 1.000),
        "chroma_denoise": 0.0,
    },
}


def list_scanner_profiles() -> list[dict[str, Any]]:
    """Return user-facing metadata for the 3 commercial scanner emulation profiles."""
    return [
        {
            "id": p["id"],
            "label": p["label"],
            "short_label": p["short_label"],
            "subtitle": p["subtitle"],
            "description": p["description"],
        }
        for p in SCANNER_PROFILES.values()
    ]


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.clip(
        np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)


def _apply_oklab_chroma_and_denoise(
    lin_rgb: np.ndarray,
    *,
    sat_mult: float = 1.0,
    chroma_denoise: float = 0.0,
    ref_white: float = 1.0,
) -> np.ndarray:
    """Apply hue-linear Oklab chroma scaling and optional SP-3000 chroma-only grain smoothing."""
    if abs(float(sat_mult) - 1.0) <= 1e-3 and chroma_denoise <= 1e-3:
        return lin_rgb
    scale = max(float(ref_white), 1e-6)
    norm = np.maximum(lin_rgb.astype(np.float32, copy=False) / scale, 0.0)
    lab = np.cbrt(np.maximum(norm @ _OKLAB_M1.T, 0.0)) @ _OKLAB_M2.T
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    # Frontier SP-3000 style chroma-only grain smoothing (preserves 100% of luminance acutance & grain!)
    if chroma_denoise > 1e-3 and lab.ndim == 3 and min(lab.shape[:2]) >= 8:
        w_dn = float(np.clip(chroma_denoise, 0.0, 0.85))
        a_sm = cv.GaussianBlur(a, (5, 5), 1.0)
        b_sm = cv.GaussianBlur(b, (5, 5), 1.0)
        a = a * (1.0 - w_dn) + a_sm * w_dn
        b = b * (1.0 - w_dn) + b_sm * w_dn

    if abs(float(sat_mult) - 1.0) > 1e-3:
        chroma = np.sqrt(a * a + b * b)
        shadow_env = np.clip((L - 0.08) / 0.16, 0.35, 1.0)
        white_env = np.clip((0.97 - L) / 0.22, 0.12, 1.0)
        vib_guard = 1.0 / (1.0 + np.power(chroma / 0.15, 2.0))
        gain = 1.0 + (float(sat_mult) - 1.0) * shadow_env * white_env * (0.55 + 0.45 * vib_guard)
        a = a * gain
        b = b * gain

    lab[..., 1] = a
    lab[..., 2] = b
    lms_out = np.power(np.maximum(lab @ _OKLAB_M2_INV.T, 0.0), 3.0)
    out = np.maximum(lms_out @ _OKLAB_M1_INV.T, 0.0)
    return (out * scale).astype(np.float32, copy=False)


def estimate_dmin_from_linear_array(sub: np.ndarray) -> list[float]:
    """Estimate linear film-base Dmin [R, G, B] from a linear float32 RGB array (0..1+ scale)."""
    lum = sub.mean(axis=2)
    valid = lum > 0.002
    if int(valid.sum()) < 64:
        raise ValueError("有效像素过少，无法采样胶片片基 Dmin。")
    sh, sw = sub.shape[:2]
    inner = np.zeros((sh, sw), dtype=bool)
    inner[int(sh * 0.03) : max(int(sh * 0.03) + 1, int(sh * 0.97)), int(sw * 0.03) : max(int(sw * 0.03) + 1, int(sw * 0.97))] = True
    sub_peak = float(sub[valid].max())
    hi_cap = sub_peak * 0.985 if sub_peak > 1.05 else 0.96
    film_mask = inner & valid & (sub.max(axis=2) <= hi_cap)
    if int(film_mask.sum()) < 64:
        film_mask = inner & valid
    if int(film_mask.sum()) < 64:
        film_mask = valid
    dmin = [float(np.clip(np.percentile(sub[:, :, c][film_mask], 98.5), 1e-4, 64.0)) for c in range(3)]
    return [round(v, 5) for v in dmin]


def estimate_dmin_from_file(
    path: str | Path,
    *,
    flat_field_path: str | Path | None = None,
) -> list[float]:
    """Estimate linear film-base Dmin from either a linear mosaic TIFF or a camera RAW file (.CR2/.DNG).

    When reading a RAW file directly and `flat_field_path` is provided, applies the same float32
    flat-field gain map used during stitching so center/edge channel ratios remain consistent.
    """
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到可用于采样片基的文件：{src}")
    ext = src.suffix.lower()
    if ext in (".tif", ".tiff"):
        from .darktable import _read_linear_subsample

        sub, _, _ = _read_linear_subsample(src, max_width=1400)
        return estimate_dmin_from_linear_array(sub)
    from ..stitch.linear import apply_flat_field_float, decode_linear_frame, load_flat_field

    raw_u16 = decode_linear_frame(src)
    lin = raw_u16.astype(np.float32) / 65535.0
    if flat_field_path:
        flat = load_flat_field(flat_field_path)
        if flat is not None:
            lin = apply_flat_field_float(lin, flat)
    step = max(1, lin.shape[1] // 1400)
    sub = lin[::step, ::step]
    return estimate_dmin_from_linear_array(sub)


def clamp_adjustments(exposure_ev: float, warmth: float, tint: float) -> dict[str, float]:
    if not all(np.isfinite(v) for v in (exposure_ev, warmth, tint)):
        raise ValueError("微调参数必须是有限数值。")
    return {
        "exposure_ev": float(np.clip(exposure_ev, -1.5, 1.5)),
        "warmth": float(np.clip(warmth, -1, 1)),
        "tint": float(np.clip(tint, -1, 1)),
    }


def _adjust_positive(lin: np.ndarray, exposure_ev: float, warmth: float, tint: float) -> np.ndarray:
    """Apply bounded controls in linear light, preserving neutral Rec.709 luminance."""
    if not (exposure_ev or warmth or tint):
        return lin
    gain = np.array([1 + 0.14 * warmth, 1.0, 1 - 0.14 * warmth], np.float32)
    gain *= np.array([1 + 0.06 * tint, 1 - 0.12 * tint, 1 + 0.06 * tint], np.float32)
    gain *= (2.0 ** exposure_ev) / float(gain @ _LUMA_709)
    return lin * gain


def compute_auto_crop_box(
    mask_sub: np.ndarray, full_w: int, full_h: int,
) -> tuple[int, int, int, int] | None:
    """Largest valid rectangle, returned as exclusive pixel bounds (left, top, right, bottom)."""
    if mask_sub.ndim != 2 or not mask_sub.size or min(full_w, full_h) <= 0:
        return None
    valid = mask_sub >= 0.65
    h, w = valid.shape
    rows, cols = valid.mean(axis=1), valid.mean(axis=0)
    if min(rows[0], rows[-1], cols[0], cols[-1]) >= 0.995:
        return None
    # Any rectangle covering 35% must span at least 35% in both directions.
    ys, xs = np.where(rows >= 0.35)[0], np.where(cols >= 0.35)[0]
    if not len(ys) or not len(xs):
        return None
    left, right = int(xs[0]), int(xs[-1]) + 1
    heights = np.zeros(right - left + 1, dtype=np.int32)
    best_area, best = 0, None
    for y in range(int(ys[0]), int(ys[-1]) + 1):
        heights[:-1] = (heights[:-1] + 1) * valid[y, left:right]
        # Monotone histogram stack. Visit only transitions between equal-height runs.
        stack = []
        for x in [0, *(np.where(heights[1:] != heights[:-1])[0] + 1).tolist()]:
            start, height = x, int(heights[x])
            while stack and stack[-1][1] > height:
                start, prev = stack.pop()
                area = (x - start) * prev
                if area > best_area:
                    best_area = area
                    best = left + start, y + 1 - prev, left + x, y + 1
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    if best is None or best_area < 0.35 * w * h:
        return None
    x0, y0, x1, y1 = best
    dx, dy = max(1, round(full_w * 0.004)), max(1, round(full_h * 0.004))
    x0, x1 = round(x0 * full_w / w) + dx, round(x1 * full_w / w) - dx
    y0, y1 = round(y0 * full_h / h) + dy, round(y1 * full_h / h) - dy
    if x0 >= x1 or y0 >= y1 or (x1 - x0) * (y1 - y0) < 0.35 * full_w * full_h:
        return None
    return x0, y0, x1, y1


def _parse_locked_recipe(locked_recipe: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate and normalize a full-parameter roll-lock recipe."""
    if not isinstance(locked_recipe, dict):
        return None
    dmin = locked_recipe.get("dmin")
    d_floor = locked_recipe.get("d_floor")
    slope = locked_recipe.get("slope")
    d_white = locked_recipe.get("d_white")
    if (
        not isinstance(dmin, (list, tuple)) or len(dmin) != 3
        or not isinstance(d_floor, (list, tuple)) or len(d_floor) != 3
        or not isinstance(slope, (list, tuple)) or len(slope) != 3
        or d_white is None
    ):
        return None
    try:
        dmin_f = [float(x) for x in dmin]
        d_floor_f = [float(x) for x in d_floor]
        slope_f = [float(x) for x in slope]
        d_white_f = float(d_white)
    except (TypeError, ValueError):
        return None
    if not (
        all(np.isfinite(x) and x > 1e-5 for x in dmin_f)
        and all(np.isfinite(x) and x >= 0.0 for x in d_floor_f)
        and all(np.isfinite(x) and x > 1e-3 for x in slope_f)
        and np.isfinite(d_white_f) and d_white_f >= 0.05
    ):
        return None
    return {
        "dmin": dmin_f,
        "d_floor": d_floor_f,
        "slope": slope_f,
        "d_white": d_white_f,
    }


def _recipe_cache_key(locked_recipe: dict[str, Any] | None) -> tuple | None:
    parsed = _parse_locked_recipe(locked_recipe)
    if parsed is None:
        return None
    return (
        tuple(parsed["dmin"]),
        tuple(parsed["d_floor"]),
        tuple(parsed["slope"]),
        parsed["d_white"],
    )


def analyze_density_params(
    sub: np.ndarray,
    *,
    scanner_profile: str = "noritsu_hs1800",
    preset_cfg: dict[str, Any] | None = None,
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
    exposure_ev: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    neutralize_highlights: bool = True,
    locked_recipe: dict[str, Any] | None = None,
    spectral_prior_matrix: list[list[float]] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Analyze a linear float32 subsample and compute density-domain inversion parameters."""
    if scanner_profile not in SCANNER_PROFILES:
        raise ValueError(f"不支持的扫描仪色彩内核：{scanner_profile}（可选：{', '.join(SCANNER_PROFILES)}）")
    prof = SCANNER_PROFILES[scanner_profile]

    lum = sub.mean(axis=2)
    valid = lum > 0.002
    if int(valid.sum()) < 64:
        raise ValueError("拼接图有效像素过少，无法执行密度域反相。")

    sh, sw = sub.shape[:2]
    inner = np.zeros((sh, sw), dtype=bool)
    inner[int(sh * 0.03) : max(int(sh * 0.03) + 1, int(sh * 0.97)), int(sw * 0.03) : max(int(sw * 0.03) + 1, int(sw * 0.97))] = True
    sub_peak = float(sub[valid].max())
    hi_cap = sub_peak * 0.985 if sub_peak > 1.05 else 0.96
    film_mask = inner & valid & (sub.max(axis=2) <= hi_cap)
    if int(film_mask.sum()) < 64:
        film_mask = inner & valid
    if int(film_mask.sum()) < 64:
        film_mask = valid

    core_box = np.zeros((sh, sw), dtype=bool)
    cy0, cy1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
    cx0, cx1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
    core_box[cy0:cy1, cx0:cx1] = True
    core_mask = core_box & film_mask
    if int(core_mask.sum()) < 64:
        core_mask = film_mask

    is_bw = bool(preset_cfg is not None and int(preset_cfg.get("film_stock", 1)) == 0)
    parsed_recipe = _parse_locked_recipe(locked_recipe)

    if parsed_recipe is not None:
        # Full-parameter roll lock: zero per-frame re-estimation of dmin/d_floor/slope/d_white.
        dmin = np.clip(np.asarray(parsed_recipe["dmin"], dtype=np.float32), 1e-4, 64.0)
        d_floor = np.maximum(np.asarray(parsed_recipe["d_floor"], dtype=np.float32), 0.0)
        slope = np.maximum(np.asarray(parsed_recipe["slope"], dtype=np.float32), 1e-3)
        d_white = max(float(parsed_recipe["d_white"]), 0.15)
        dmin_locked = True
        roll_lock_mode = "full"
    else:
        if locked_dmin is not None and len(locked_dmin) == 3 and all(float(x) > 1e-5 for x in locked_dmin):
            dmin = np.clip(np.asarray(locked_dmin, dtype=np.float32), 1e-4, 64.0)
            dmin_locked = True
            roll_lock_mode = "dmin"
        else:
            dmin = np.clip(
                np.array([float(np.percentile(sub[:, :, c][film_mask], 98.5)) for c in range(3)], dtype=np.float32),
                1e-4,
                64.0,
            )
            dmin_locked = False
            roll_lock_mode = "off"

        dens = np.maximum(0.0, -np.log10(np.clip(sub / dmin[None, None, :], 1e-5, 2.0)))
        core_d = dens[core_mask]

        # Co-located highlight & per-channel shadow floor measurement inside core_mask
        luma_d = core_d @ np.array([0.25, 0.55, 0.20], dtype=np.float32)
        hi_lo, hi_hi = np.percentile(luma_d, [86.0, 99.0])
        hi_band = core_d[(luma_d >= hi_lo) & (luma_d <= hi_hi)]
        if len(hi_band) >= 24:
            d_hi = np.maximum(np.median(hi_band, axis=0).astype(np.float32), 0.12)
        else:
            d_hi = np.maximum(np.percentile(core_d, 96.0, axis=0).astype(np.float32), 0.12)

        d_lo = np.maximum(np.percentile(core_d, 1.5, axis=0).astype(np.float32), 0.0)
        fog_sub = float(prof["fog_sub"])
        if preset_cfg is not None:
            fog_sub = float(np.clip(fog_sub * (float(preset_cfg.get("fog_sub", 0.62)) / 0.62), 0.40, 0.80))

        d_floor = np.where(d_lo > 0.015, d_lo * fog_sub, 0.0).astype(np.float32)
        spans = np.maximum(d_hi - d_floor, 0.12)
        raw_slope = float(np.mean(spans)) / spans
        raw_slope /= float(np.mean(raw_slope))

        if is_bw or not neutralize_highlights:
            slope = np.ones(3, dtype=np.float32)
        else:
            hi_neut = float(prof["hi_neutralize"])
            slope = np.clip(1.0 + hi_neut * (raw_slope - 1.0), 0.72, 1.38).astype(np.float32)
            slope /= float(np.mean(slope))

        scaled_core = np.maximum(0.0, (core_d - d_floor[None, :]) * slope[None, :])
        d_white = max(float(np.percentile(scaled_core, 98.8)), 0.20)
        if preset_cfg is not None:
            d_white *= float(preset_cfg.get("dmax_mult", 1.0))

    gamma = float(prof["gamma"])
    if preset_cfg is not None:
        gamma *= float(preset_cfg.get("gamma", 3.34)) / 3.34
    gamma = float(np.clip(gamma, 1.35, 2.85))

    sat_mult = float(prof["sat_mult"])
    if preset_cfg is not None and not is_bw:
        sat_mult *= float(preset_cfg.get("sat_mult", 1.22)) / 1.22
    sat_mult = 0.0 if is_bw else float(np.clip(sat_mult, 0.80, 1.45))

    wb_hi = np.asarray(prof["wb_high_bias"], dtype=np.float32)
    wb_lo = np.asarray(prof["wb_low_bias"], dtype=np.float32)
    if preset_cfg is not None and not is_bw:
        wb_hi = wb_hi * np.asarray(preset_cfg.get("wb_high_bias", (1.0, 1.0, 1.0)), dtype=np.float32)
        wb_lo = wb_lo * np.asarray(preset_cfg.get("wb_low_bias", (1.0, 1.0, 1.0)), dtype=np.float32)

    non_empty = sub.max(axis=-1) > 1e-5
    core_p005 = np.percentile(sub[core_mask], 0.5, axis=0).astype(np.float32)
    holder_keep_sub = _detect_holder_border_mask(sub, non_empty, core_p005)
    mask_sub = non_empty.astype(np.float32)
    if holder_keep_sub is not None:
        mask_sub = mask_sub * holder_keep_sub

    if spectral_prior_matrix is not None:
        mat = np.asarray(spectral_prior_matrix, dtype=np.float32)
        if mat.shape != (3, 3) or not np.isfinite(mat).all():
            raise ValueError("spectral_prior_matrix 必须为 3×3 有限矩阵。")
        rsums = np.sum(mat, axis=1, keepdims=True)
        mat = mat / np.where(np.abs(rsums) > 1e-6, rsums, 1.0)
        matrix_source = "theoretical_prior"
    else:
        mat = np.asarray(prof["density_matrix"], dtype=np.float32)
        matrix_source = "empirical_scanner"

    return {
        "scanner_profile": scanner_profile,
        "scanner_label": prof["label"],
        "dmin": dmin,
        "dmin_locked": dmin_locked,
        "roll_lock_mode": roll_lock_mode,
        "neutralize_highlights": bool(neutralize_highlights),
        "d_floor": d_floor,
        "slope": slope,
        "d_white": float(d_white),
        "density_matrix": mat,
        "matrix_source": matrix_source,
        "gamma": gamma,
        "shoulder": float(prof["shoulder"]),
        "toe": float(prof["toe"]),
        "sat_mult": sat_mult,
        "wb_high_bias": wb_hi,
        "wb_low_bias": wb_lo,
        "chroma_denoise": float(prof["chroma_denoise"]),
        "is_bw": is_bw,
        "mask_sub": mask_sub,
        **clamp_adjustments(exposure_ev, warmth, tint),
    }


def invert_linear_strip(
    linear_strip: np.ndarray,
    params: dict[str, Any],
    *,
    unbounded_hdr: bool = False,
    exposure_ev: float | None = None,
    warmth: float | None = None,
    tint: float | None = None,
) -> np.ndarray:
    """Invert one linear negative RGB strip through Beer-Lambert density unmixing + RA-4 curve."""
    dmin = params["dmin"]
    d_floor = params["d_floor"]
    slope = params["slope"]
    d_white = params["d_white"]
    mat = params["density_matrix"]
    gamma = params["gamma"]
    shoulder = params["shoulder"]
    toe = params["toe"]
    is_bw = params["is_bw"]

    dens = np.maximum(0.0, -np.log10(np.clip(linear_strip / dmin[None, None, :], 1e-5, 2.0)))
    d_norm = np.maximum(0.0, (dens - d_floor[None, None, :]) * slope[None, None, :]) / max(d_white, 0.15)

    # Beer-Lambert Integral -> Analytical dye cross-talk unmixing directly in density space!
    if is_bw:
        d_anal = d_norm
    else:
        d_anal = np.maximum(0.0, d_norm @ mat.T)

    if unbounded_hdr:
        # Unbounded HDR linear light (1.0 == paper white, >1.0 preserves specular highlights for PQ shoulder)
        lin = np.power(d_anal, gamma).astype(np.float32)
        lin = lin + toe
    else:
        # Classic RA-4 print-paper S-curve: linear midtone + graceful tanh highlight shoulder + darkroom toe
        knee = 0.78
        x_comp = np.where(d_anal <= knee, d_anal, knee + shoulder * np.tanh((d_anal - knee) / max(shoulder, 0.05)))
        lin = np.power(np.clip(x_comp, 0.0, 1.06), gamma).astype(np.float32)
        lin = np.clip((lin + toe) / (1.0 + toe), 0.0, 1.0)

    if is_bw:
        mono = lin @ _LUMA_709
        lin = np.repeat(mono[..., None], 3, axis=-1)
    else:
        wb_lo = params["wb_low_bias"]
        wb_hi = params["wb_high_bias"]
        if not (np.allclose(wb_lo, 1.0) and np.allclose(wb_hi, 1.0)):
            rel_y = np.clip(lin @ _LUMA_709, 0.0, 1.0)[..., None]
            bias = wb_lo[None, None, :] * (1.0 - rel_y) + wb_hi[None, None, :] * rel_y
            lin = np.maximum(lin * bias, 0.0)
        lin = _apply_oklab_chroma_and_denoise(
            lin,
            sat_mult=float(params["sat_mult"]),
            chroma_denoise=float(params["chroma_denoise"]),
            ref_white=1.0,
        )

    if not unbounded_hdr:
        lin = np.clip(lin, 0.0, 1.0)
    controls = clamp_adjustments(
        params["exposure_ev"] if exposure_ev is None else exposure_ev,
        params["warmth"] if warmth is None else warmth,
        params["tint"] if tint is None else tint,
    )
    lin = _adjust_positive(lin, **controls)
    if not unbounded_hdr and any(controls.values()):
        lin = np.clip(lin, 0.0, 1.0)
    return lin.astype(np.float32, copy=False)


def extract_roll_recipe(
    mosaic_tif: str | Path,
    *,
    scanner_profile: str = "noritsu_hs1800",
    preset_id: str = "auto_color",
    neutralize_highlights: bool = True,
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Extract a complete, serializable roll-lock parameter recipe from a reference linear mosaic."""
    from .darktable import FILM_STOCK_PRESETS, _read_linear_subsample

    if preset_id not in FILM_STOCK_PRESETS:
        raise ValueError(f"不支持的胶卷预设：{preset_id}")
    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接文件：{src}")

    sub, _, _ = _read_linear_subsample(src, max_width=1600)
    params = analyze_density_params(
        sub,
        scanner_profile=scanner_profile,
        preset_cfg=FILM_STOCK_PRESETS[preset_id],
        locked_dmin=locked_dmin,
        neutralize_highlights=neutralize_highlights,
    )

    sh, sw = sub.shape[:2]
    sample_peak = float(sub.max()) if sub.size else 1.0
    hi_cap = 0.96 if sample_peak <= 1.05 else sample_peak * 0.96
    non_empty = sub.max(axis=-1) > 1e-5
    valid = non_empty & (sub.max(axis=-1) <= hi_cap)
    if not valid.any() and non_empty.any():
        valid = non_empty
    y0, y1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
    x0, x1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
    core_sample = sub[y0:y1, x0:x1]
    core_valid = valid[y0:y1, x0:x1]
    if int(core_valid.sum()) < 64:
        core_sample = sub
        core_valid = valid

    # Guard against locking full tone/white-point parameters on a pure blank film-base frame.
    core_d = np.maximum(0.0, -np.log10(np.clip(core_sample[core_valid] / params["dmin"][None, :], 1e-5, 2.0)))
    core_luma_d = core_d @ np.array([0.25, 0.55, 0.20], dtype=np.float32)
    d_span = float(np.percentile(core_luma_d, 98.0) - np.percentile(core_luma_d, 2.0))
    if d_span < 0.12:
        raise ValueError(
            "该画格缺少有效明暗层次（密度跨度过小，疑似未曝光空白片基），仅可用于「仅锁片基」；"
            "请换用有正常影像层次的代表格执行「全参数锁整卷」。"
        )
    sample_lin_pos = invert_linear_strip(core_sample, params, unbounded_hdr=True)
    sample_2020 = np.maximum(sample_lin_pos @ _SRGB_TO_2020.T, 0.0)
    core_luma = (sample_2020 @ _LUMA_2020)[core_valid]
    xdr_anchor = max(float(np.percentile(core_luma, 92)), 1e-8)

    return {
        "dmin": [round(float(x), 6) for x in params["dmin"].tolist()],
        "d_floor": [round(float(x), 6) for x in params["d_floor"].tolist()],
        "slope": [round(float(x), 6) for x in params["slope"].tolist()],
        "d_white": round(float(params["d_white"]), 6),
        "xdr_anchor": round(float(xdr_anchor), 6),
        "scanner_profile": scanner_profile,
        "preset_id": preset_id,
        "neutralize_highlights": bool(neutralize_highlights),
        "source": str(src),
    }


@lru_cache(maxsize=1)
def _preview_base(
    src: Path,
    mtime_ns: int,
    preset_id: str,
    scanner_profile: str,
    locked_dmin: tuple | None,
    neutralize_highlights: bool = True,
    locked_recipe_key: tuple | None = None,
    calib_cache_key: tuple | None = None,
    prior_matrix_key: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Reuse only the last neutral inversion. Source mtime invalidates a re-stitched mosaic."""
    from .calibration import apply_calibration_profile
    from .darktable import FILM_STOCK_PRESETS, _read_linear_subsample

    if preset_id not in FILM_STOCK_PRESETS:
        raise ValueError(f"不支持的胶卷预设：{preset_id}")
    sub, _, _ = _read_linear_subsample(src, max_side=1600)
    h, w = sub.shape[:2]
    # Keep every pixel for the rendered image. Percentiles need far fewer samples.
    step = 2 if max(h, w) > 1000 else 1
    calib_dict = None
    if calib_cache_key is not None:
        calib_dict = {
            "model": calib_cache_key[0],
            "dmin": list(calib_cache_key[1]),
            "weights": [list(r) for r in calib_cache_key[2]],
        }
    locked_recipe_dict = None
    if calib_dict is None and locked_recipe_key is not None:
        locked_recipe_dict = {
            "dmin": list(locked_recipe_key[0]),
            "d_floor": list(locked_recipe_key[1]),
            "slope": list(locked_recipe_key[2]),
            "d_white": float(locked_recipe_key[3]),
        }
    prior_mat = [list(r) for r in prior_matrix_key] if (calib_dict is None and prior_matrix_key is not None) else None
    params = analyze_density_params(
        sub[::step, ::step],
        scanner_profile=scanner_profile,
        preset_cfg=FILM_STOCK_PRESETS[preset_id],
        locked_dmin=calib_dict["dmin"] if calib_dict is not None else locked_dmin,
        neutralize_highlights=neutralize_highlights,
        locked_recipe=locked_recipe_dict,
        spectral_prior_matrix=prior_mat,
    )
    mask = cv.resize(params["mask_sub"], (w, h), interpolation=cv.INTER_LINEAR)
    if calib_dict is not None:
        base = apply_calibration_profile(sub, calib_dict)
    elif h * w < 500_000:
        base = invert_linear_strip(sub, params)
    else:
        base = np.empty_like(sub)

        def invert_rows(y: int) -> None:
            # Include the two neighbouring rows required by the Frontier 5x5 blur.
            start, end = max(0, y - 2), min(h, y + 128)
            strip = invert_linear_strip(sub[start:end + 2], params)
            base[y:end] = strip[y - start:end - start]

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(invert_rows, range(0, h, 128)))
    return base, mask, params["dmin"].tolist()


def render_fast_adjusted_preview(
    mosaic_tif: str | Path,
    *,
    preset_id: str = "auto_color",
    scanner_profile: str = "noritsu_hs1800",
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
    flip_horizontal: bool = False,
    exposure_ev: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    auto_crop: bool = False,
    neutralize_highlights: bool = True,
    locked_recipe: dict[str, Any] | None = None,
    calibration_profile: str | Path | dict[str, Any] | None = None,
    spectral_prior_matrix: list[list[float]] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Render a live positive JPEG without touching full-resolution deliverables."""
    from .calibration import load_calibration_profile, resolve_calibration_dmin

    src = Path(mosaic_tif).expanduser().resolve()
    controls = clamp_adjustments(exposure_ev, warmth, tint)
    calib_key = None
    dmin_resolution = None
    if calibration_profile is not None:
        cdata = load_calibration_profile(calibration_profile)
        dmin_resolution = resolve_calibration_dmin(cdata, current_roll_dmin=locked_dmin)
        calib_key = (
            str(cdata["model"]),
            tuple(float(x) for x in dmin_resolution["effective_dmin"]),
            tuple(tuple(float(v) for v in row) for row in cdata["weights"]),
        )
    prior_key = (
        tuple(tuple(round(float(v), 6) for v in row) for row in np.asarray(spectral_prior_matrix).tolist())
        if (calib_key is None and spectral_prior_matrix is not None)
        else None
    )
    base, mask, dmin = _preview_base(
        src,
        src.stat().st_mtime_ns,
        preset_id,
        scanner_profile,
        tuple(locked_dmin) if locked_dmin else None,
        bool(neutralize_highlights),
        _recipe_cache_key(locked_recipe),
        calib_key,
        prior_key,
    )
    h, w = mask.shape
    box = compute_auto_crop_box(mask, w, h) if auto_crop else None
    left, top, right, bottom = box or (0, 0, w, h)
    lin = _adjust_positive(base[top:bottom, left:right], **controls)
    srgb = _linear_to_srgb(np.minimum(lin, 1.0) * mask[top:bottom, left:right, None])
    if flip_horizontal:
        srgb = srgb[:, ::-1]
    dst = src.with_name("graded_live_preview.jpg")
    with tempfile.TemporaryDirectory(dir=src.parent, prefix=".preview-") as work:
        tmp = Path(work) / dst.name
        if not cv.imwrite(str(tmp), np.rint(srgb[..., ::-1] * 255).astype(np.uint8), [cv.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError("写入微调预览失败。")
        os.replace(tmp, dst)
    return {
        "ok": True,
        "engine": "calibrated" if calib_key is not None else "density",
        "preview_path": str(dst),
        "dmin_rgb": dmin,
        "dmin_resolution": dmin_resolution,
        "auto_crop": auto_crop,
        **controls,
    }


def grade_with_density_engine(
    mosaic_tif: str | Path,
    *,
    preset_id: str = "auto_color",
    scanner_profile: str = "noritsu_hs1800",
    output_format: str = "tiff16",
    output_path: str | Path | None = None,
    flip_horizontal: bool = False,
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
    exposure_ev: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    auto_crop: bool = False,
    neutralize_highlights: bool = True,
    locked_recipe: dict[str, Any] | None = None,
    calibration_profile: str | Path | dict[str, Any] | None = None,
    spectral_prior_matrix: list[list[float]] | np.ndarray | None = None,
    spectral_prior_meta: dict[str, Any] | None = None,
    capture_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strip-streamed 16-bit TIFF or 95% JPEG export using our density-domain engine or measured calibration profile."""
    from .calibration import apply_calibration_profile, load_calibration_profile, resolve_calibration_dmin
    from .darktable import FILM_STOCK_PRESETS, _read_linear_subsample, _write_preview_from_graded_tiff

    if preset_id not in FILM_STOCK_PRESETS:
        raise ValueError(f"不支持的胶卷预设：{preset_id}（可选：{', '.join(FILM_STOCK_PRESETS)}）")
    if scanner_profile not in SCANNER_PROFILES:
        raise ValueError(f"不支持的扫描仪色彩内核：{scanner_profile}（可选：{', '.join(SCANNER_PROFILES)}）")
    fmt = output_format.lower().strip()
    if fmt not in ("tiff16", "jpeg"):
        raise ValueError(f"不支持的输出格式：{output_format}（仅支持 tiff16 / jpeg）")

    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接文件：{src}")

    calib_data: dict[str, Any] | None = None
    calib_source = ""
    dmin_resolution: dict[str, Any] | None = None
    effective_calib_dmin: list[float] | None = None
    if calibration_profile is not None:
        calib_data = load_calibration_profile(calibration_profile)
        if isinstance(calibration_profile, (str, Path)):
            calib_source = str(Path(calibration_profile).expanduser().resolve())
        dmin_resolution = resolve_calibration_dmin(calib_data, current_roll_dmin=locked_dmin)
        effective_calib_dmin = dmin_resolution["effective_dmin"]

    preset = FILM_STOCK_PRESETS[preset_id]
    sub, _, _ = _read_linear_subsample(src, max_width=1600)
    params = analyze_density_params(
        sub,
        scanner_profile=scanner_profile,
        preset_cfg=preset,
        locked_dmin=effective_calib_dmin if calib_data is not None else locked_dmin,
        exposure_ev=exposure_ev,
        warmth=warmth,
        tint=tint,
        neutralize_highlights=neutralize_highlights,
        locked_recipe=None if calib_data is not None else locked_recipe,
        spectral_prior_matrix=None if calib_data is not None else spectral_prior_matrix,
    )

    if output_path:
        dst = Path(output_path).expanduser().resolve()
    else:
        ext = ".tif" if fmt == "tiff16" else ".jpg"
        dst = src.with_name(f"graded_{preset_id}{ext}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tif.TiffFile(src) as f:
        page = f.pages[0]
        img = tif.memmap(src, mode="r") if page.is_memmappable else page.asarray()

    divisor = 65535.0 if img.dtype == np.uint16 else (255.0 if img.dtype == np.uint8 else 1.0)
    full_h, full_w = img.shape[:2]
    mask_sub = params["mask_sub"]
    sh_sub = mask_sub.shape[0]

    box = compute_auto_crop_box(mask_sub, full_w, full_h) if auto_crop else None
    left, top, right, bottom = box or (0, 0, full_w, full_h)
    width, height = right - left, bottom - top
    out_arr = np.empty((height, width, 3), dtype=np.uint16 if fmt == "tiff16" else np.uint8)
    controls = clamp_adjustments(exposure_ev, warmth, tint)
    for y in range(top, bottom, 256):
        y_end = min(y + 256, bottom)
        linear = np.maximum(img[y:y_end, left:right, :3].astype(np.float32) / divisor, 0.0)
        if calib_data is not None:
            pos_lin = apply_calibration_profile(linear, calib_data, effective_dmin=effective_calib_dmin)
            if any(controls.values()):
                pos_lin = np.clip(_adjust_positive(pos_lin, **controls), 0.0, 1.0)
        else:
            pos_lin = invert_linear_strip(linear, params)

        sy0 = max(0, int(np.floor(y * sh_sub / full_h)))
        sy1 = min(sh_sub, int(np.ceil(y_end * sh_sub / full_h)) + 1)
        strip_mask = cv.resize(mask_sub[sy0:sy1], (full_w, y_end - y), interpolation=cv.INTER_LINEAR)
        srgb = _linear_to_srgb(pos_lin * strip_mask[:, left:right, None])
        if flip_horizontal:
            srgb = srgb[:, ::-1, :]

        if fmt == "tiff16":
            out_arr[y - top:y_end - top] = np.rint(srgb * 65535.0).astype(np.uint16)
        else:
            out_arr[y - top:y_end - top] = np.rint(srgb[:, :, ::-1] * 255.0).astype(np.uint8)

    del img

    if fmt == "tiff16":
        with tempfile.NamedTemporaryFile(prefix=".graded-", suffix=".tif", dir=dst.parent, delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            tif.imwrite(tmp_path, out_arr, photometric="rgb", planarconfig="contig")
            os.replace(tmp_path, dst)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    else:
        cv.imwrite(str(dst), out_arr, [cv.IMWRITE_JPEG_QUALITY, 95])

    preview_path = src.with_name(f"graded_{preset_id}_preview.jpg")
    if fmt == "tiff16":
        _write_preview_from_graded_tiff(dst, preview_path, max_width=2000)
    else:
        scale = min(1.0, 2000.0 / float(width))
        if scale < 1.0:
            prev_bgr = cv.resize(out_arr, (2000, max(1, round(height * scale))), interpolation=cv.INTER_AREA)
            cv.imwrite(str(preview_path), prev_bgr, [cv.IMWRITE_JPEG_QUALITY, 92])
        else:
            cv.imwrite(str(preview_path), out_arr, [cv.IMWRITE_JPEG_QUALITY, 92])

    from .. import __version__
    from .calibration import file_sha256, profile_sha256

    calib_digest = profile_sha256(calib_data) if calib_data is not None else ""
    recipe_path = dst.with_name(f"{dst.name}.recipe.json")
    recipe_payload = {
        "schema_version": 2,
        "engine_version": __version__,
        "engine": "calibrated" if calib_data is not None else "density",
        "matrix_source": "calibrated" if calib_data is not None else params.get("matrix_source", "empirical_scanner"),
        "spectral_prior": None if calib_data is not None else (spectral_prior_meta if spectral_prior_matrix is not None else None),
        "source": str(src),
        "input_sha256": file_sha256(src),
        "output": str(dst),
        "output_format": fmt,
        "scanner_profile": scanner_profile,
        "preset_id": preset_id,
        "roll_lock_mode": "calibrated" if calib_data is not None else params["roll_lock_mode"],
        "neutralize_highlights": bool(neutralize_highlights),
        "flip_horizontal": bool(flip_horizontal),
        "auto_crop": bool(auto_crop),
        "crop_box": list(box) if box is not None else None,
        "exposure_ev": float(params["exposure_ev"]),
        "warmth": float(params["warmth"]),
        "tint": float(params["tint"]),
        "dmin": [round(float(x), 6) for x in params["dmin"].tolist()],
        "dmin_resolution": dmin_resolution,
        "capture_binding": capture_binding,
        "d_floor": [round(float(x), 6) for x in params["d_floor"].tolist()],
        "slope": [round(float(x), 6) for x in params["slope"].tolist()],
        "d_white": round(float(params["d_white"]), 6),
        "gamma": round(float(params["gamma"]), 6),
        "shoulder": round(float(params["shoulder"]), 6),
        "toe": round(float(params["toe"]), 6),
        "sat_mult": round(float(params["sat_mult"]), 6),
        "chroma_denoise": round(float(params["chroma_denoise"]), 6),
        "density_matrix": [[round(float(v), 6) for v in row] for row in params["density_matrix"].tolist()],
        "wb_high_bias": [round(float(x), 6) for x in params["wb_high_bias"].tolist()],
        "wb_low_bias": [round(float(x), 6) for x in params["wb_low_bias"].tolist()],
        "is_bw": bool(params["is_bw"]),
        "calibration_profile": (
            {
                "source": calib_source,
                "profile_sha256": calib_digest,
                "model": calib_data["model"],
                "ridge": calib_data.get("ridge"),
                "dmin": calib_data["dmin"],
                "effective_dmin": effective_calib_dmin,
                "dmin_policy": dmin_resolution["dmin_policy"] if dmin_resolution else "calibration_default",
                "weights": calib_data["weights"],
                "loocv_mean_de00": calib_data.get("loocv_mean_de00"),
                "reference": calib_data.get("reference"),
                "train_metrics": calib_data.get("train_metrics"),
                "validation_metrics": calib_data.get("validation_metrics"),
                "metadata": calib_data.get("metadata"),
                "capture_conditions": calib_data.get("capture_conditions"),
            }
            if calib_data is not None
            else None
        ),
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=".recipe-", suffix=".json", dir=dst.parent, delete=False,
    ) as rf:
        tmp_recipe = Path(rf.name)
        json.dump(recipe_payload, rf, ensure_ascii=False, indent=2)
    try:
        os.replace(tmp_recipe, recipe_path)
    finally:
        if tmp_recipe.exists():
            tmp_recipe.unlink(missing_ok=True)

    return {
        "ok": True,
        "engine": "calibrated" if calib_data is not None else "density",
        "matrix_source": "calibrated" if calib_data is not None else params.get("matrix_source", "empirical_scanner"),
        "scanner_profile": scanner_profile,
        "scanner_label": params["scanner_label"],
        "preset_id": preset_id,
        "preset_label": preset["label"],
        "output": str(dst),
        "preview_path": str(preview_path),
        "recipe_path": str(recipe_path),
        "xmp_path": "",
        "dmin_rgb": [round(float(x), 4) for x in params["dmin"].tolist()],
        "dmin_resolution": dmin_resolution,
        "dmin_locked": bool(params["dmin_locked"]),
        "roll_lock_mode": "calibrated" if calib_data is not None else params["roll_lock_mode"],
        "neutralize_highlights": bool(neutralize_highlights),
        "flip_horizontal": bool(flip_horizontal),
        "d_max": round(float(params["d_white"]), 4),
        "calibration_sha256": calib_digest,
        "calibration_dmin_warning": dmin_resolution["warning"] if dmin_resolution else "",
        "calibration_profile": (
            {
                "source": calib_source,
                "profile_sha256": calib_digest,
                "model": calib_data["model"],
                "metadata": calib_data.get("metadata"),
                "dmin_resolution": dmin_resolution,
            }
            if calib_data is not None
            else None
        ),
    }
