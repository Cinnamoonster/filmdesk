"""Darktable integration (automated headless negadoctor film-stock presets,
GUI launch, CLI batch export) and fast linear negative inversion preview.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import tifffile as tif

from .xdr import _SRGB_TO_2020, _detect_holder_border_mask, restore_c41_chroma_linear


# Darktable 5.x negadoctor module (modversion=2, 76 bytes, little-endian <I18f):
#   uint32 film_stock (0 = B&W, 1 = Color)
#   float[4] Dmin     (linear film base RGB in Darktable's Rec.2020 working space + 1.0)
#   float[4] wb_high  (highlights white balance RGB + 1.0)
#   float[4] wb_low   (shadows white balance RGB + 1.0)
#   float D_max, offset, black, gamma, soft_clip, exposure
# Calibrated directly against Noritsu HS-1800 lab scans so whites/lakes stay crisp daylight-clean
# without yellow/amber bias or over-crushed pine shadows.
FILM_STOCK_PRESETS: dict[str, dict[str, Any]] = {
    "auto_color": {
        "id": "auto_color",
        "brand": "auto",
        "label": "彩色负片 · 诺日士中性（推荐默认）",
        "short_label": "诺日士标准中性",
        "subtitle": "HS-1800 冲印店基准",
        "description": "对齐诺日士 HS-1800 冲印扫描仪色彩曲线：高光白净通透不发黄，暗部保留柔润层次与真实胶片色度。",
        "film_stock": 1,
        "gamma": 3.34,
        "soft_clip": 0.82,
        "black": 0.000,
        "fog_sub": 0.62,
        "exposure": 1.06,
        "dmax_mult": 1.00,
        "sat_mult": 1.22,
        "wb_high_bias": (1.000, 1.000, 1.000),
        "wb_low_bias": (1.000, 1.000, 1.000),
    },
    "fuji_c400": {
        "id": "fuji_c400",
        "brand": "fuji",
        "label": "Fujifilm 400 / C400（诺日士 HS-1800 标定）",
        "short_label": "Fuji C400",
        "subtitle": "HS-1800 标定 · 通透日光",
        "description": "基于诺日士 HS-1800 实扫 Fujifilm C400 标定：云层清透干净、远山湖水冷冽自然、松林苍翠扎实。",
        "film_stock": 1,
        "gamma": 3.36,
        "soft_clip": 0.82,
        "black": 0.000,
        "fog_sub": 0.62,
        "exposure": 1.06,
        "dmax_mult": 1.00,
        "sat_mult": 1.24,
        "wb_high_bias": (1.003, 1.001, 0.996),
        "wb_low_bias": (0.992, 1.004, 1.006),
    },
    "fuji_superia_400": {
        "id": "fuji_superia_400",
        "brand": "fuji",
        "label": "Fujifilm Superia X-TRA 400（经典四层翡翠青）",
        "short_label": "Fuji Superia 400",
        "subtitle": "四层感光 · 经典青绿",
        "description": "日产经典 Superia 第四感光层风格：植被翠绿深邃、暗部带标志性冷青调、高光白净利落。",
        "film_stock": 1,
        "gamma": 3.38,
        "soft_clip": 0.82,
        "black": 0.000,
        "fog_sub": 0.62,
        "exposure": 1.06,
        "dmax_mult": 1.00,
        "sat_mult": 1.26,
        "wb_high_bias": (0.990, 1.006, 1.006),
        "wb_low_bias": (0.976, 1.012, 1.012),
    },
    "fuji_c200": {
        "id": "fuji_c200",
        "brand": "fuji",
        "label": "Fujifilm Fujicolor C200（日系清新日光）",
        "short_label": "Fuji C200",
        "subtitle": "日系清新 · 干净高光",
        "description": "轻盈通透的日系晴天负片感：高光干净不发黄，暗部柔和微青绿，肤色清爽自然。",
        "film_stock": 1,
        "gamma": 3.32,
        "soft_clip": 0.81,
        "black": 0.000,
        "fog_sub": 0.60,
        "exposure": 1.06,
        "dmax_mult": 1.01,
        "sat_mult": 1.22,
        "wb_high_bias": (0.994, 1.004, 1.004),
        "wb_low_bias": (0.985, 1.008, 1.008),
    },
    "fuji_pro_400h": {
        "id": "fuji_pro_400h",
        "brand": "fuji",
        "label": "Fujifilm Pro 400H（高宽容薄荷柔调）",
        "short_label": "Fuji Pro 400H",
        "subtitle": "超高宽容 · 薄荷柔调",
        "description": "传奇专业人像婚礼卷：极柔和的高光过渡、粉彩薄荷青底色与奶油般透亮肤色。",
        "film_stock": 1,
        "gamma": 3.20,
        "soft_clip": 0.79,
        "black": -0.004,
        "fog_sub": 0.54,
        "exposure": 1.07,
        "dmax_mult": 1.04,
        "sat_mult": 1.18,
        "wb_high_bias": (0.994, 1.006, 1.002),
        "wb_low_bias": (0.982, 1.010, 1.008),
    },
    "fuji_natura_1600": {
        "id": "fuji_natura_1600",
        "brand": "fuji",
        "label": "Fujifilm Natura 1600（微光自然空气感）",
        "short_label": "Fuji Natura 1600",
        "subtitle": "微光空气感 · 柔润暗部",
        "description": "月光机绝配高感负片：克制反差、提亮柔润的暗部层次与温和的室内现场光氛围。",
        "film_stock": 1,
        "gamma": 3.24,
        "soft_clip": 0.80,
        "black": -0.003,
        "fog_sub": 0.56,
        "exposure": 1.07,
        "dmax_mult": 1.03,
        "sat_mult": 1.20,
        "wb_high_bias": (1.004, 1.004, 0.994),
        "wb_low_bias": (0.986, 1.008, 1.006),
    },
    "kodak_portra": {
        "id": "kodak_portra",
        "brand": "kodak",
        "label": "Kodak Portra 160 / 400（柔和自然人像）",
        "short_label": "Kodak Portra 400",
        "subtitle": "柔和人像 · 细腻肤色",
        "description": "柔和反差、宽容度优先、微暖肤色与细腻的高光滚降。",
        "film_stock": 1,
        "gamma": 3.22,
        "soft_clip": 0.80,
        "black": -0.003,
        "fog_sub": 0.56,
        "exposure": 1.06,
        "dmax_mult": 1.03,
        "sat_mult": 1.20,
        "wb_high_bias": (1.010, 1.000, 0.990),
        "wb_low_bias": (1.008, 1.000, 0.992),
    },
    "kodak_portra_800": {
        "id": "kodak_portra_800",
        "brand": "kodak",
        "label": "Kodak Portra 800（浓郁琥珀高感）",
        "short_label": "Kodak Portra 800",
        "subtitle": "浓郁琥珀 · 扎实高感",
        "description": "比 Portra 400 更饱满的色彩密度与中调反差，温和琥珀高光搭配干净深邃的暗部。",
        "film_stock": 1,
        "gamma": 3.38,
        "soft_clip": 0.81,
        "black": 0.000,
        "fog_sub": 0.62,
        "exposure": 1.06,
        "dmax_mult": 1.00,
        "sat_mult": 1.26,
        "wb_high_bias": (1.014, 1.002, 0.984),
        "wb_low_bias": (1.000, 0.998, 1.004),
    },
    "kodak_gold": {
        "id": "kodak_gold",
        "brand": "kodak",
        "label": "Kodak Gold 200（经典金黄暖阳）",
        "short_label": "Kodak Gold 200",
        "subtitle": "金黄暖阳 · 怀旧日光",
        "description": "经典柯达微暖日光高光与家庭胶片怀旧质地，克制不死黄。",
        "film_stock": 1,
        "gamma": 3.44,
        "soft_clip": 0.82,
        "black": 0.002,
        "fog_sub": 0.63,
        "exposure": 1.05,
        "dmax_mult": 0.99,
        "sat_mult": 1.28,
        "wb_high_bias": (1.020, 1.004, 0.976),
        "wb_low_bias": (1.010, 1.000, 0.990),
    },
    "kodak_ultramax_400": {
        "id": "kodak_ultramax_400",
        "brand": "kodak",
        "label": "Kodak UltraMax 400（鲜活街拍反差）",
        "short_label": "Kodak UltraMax 400",
        "subtitle": "鲜活街拍 · 明快反差",
        "description": "明快干脆的街头全天候负片：原色鲜活、微暖高光配冷蓝暗部对比，立体感强。",
        "film_stock": 1,
        "gamma": 3.50,
        "soft_clip": 0.82,
        "black": 0.003,
        "fog_sub": 0.64,
        "exposure": 1.05,
        "dmax_mult": 0.99,
        "sat_mult": 1.32,
        "wb_high_bias": (1.012, 1.000, 0.988),
        "wb_low_bias": (0.990, 0.998, 1.014),
    },
    "kodak_colorplus_200": {
        "id": "kodak_colorplus_200",
        "brand": "kodak",
        "label": "Kodak ColorPlus 200（复古焦糖暖调）",
        "short_label": "Kodak ColorPlus",
        "subtitle": "复古焦糖 · 柔和怀旧",
        "description": "源自 80 年代 VR 乳剂配方：温润焦糖暖调、适中反差与复古胶片味。",
        "film_stock": 1,
        "gamma": 3.36,
        "soft_clip": 0.81,
        "black": 0.000,
        "fog_sub": 0.61,
        "exposure": 1.06,
        "dmax_mult": 1.00,
        "sat_mult": 1.25,
        "wb_high_bias": (1.022, 1.006, 0.972),
        "wb_low_bias": (1.012, 1.002, 0.986),
    },
    "kodak_ektar": {
        "id": "kodak_ektar",
        "brand": "kodak",
        "label": "Kodak Ektar 100（反转片级风光）",
        "short_label": "Kodak Ektar 100",
        "subtitle": "高反差风光 · 极高通透",
        "description": "高反差、通透鲜艳、扎实暗部，适合晴天山海风光与色彩强烈题材。",
        "film_stock": 1,
        "gamma": 3.62,
        "soft_clip": 0.83,
        "black": 0.005,
        "fog_sub": 0.66,
        "exposure": 1.05,
        "dmax_mult": 0.97,
        "sat_mult": 1.38,
        "wb_high_bias": (1.006, 1.000, 0.994),
        "wb_low_bias": (0.992, 1.000, 1.008),
    },
    "cinestill_400d": {
        "id": "cinestill_400d",
        "brand": "cine",
        "label": "CineStill 400D / Vision3 250D（电影日光）",
        "short_label": "CineStill 400D",
        "subtitle": "Vision3 日光 · 电影宽容",
        "description": "Kodak Vision3 5207 电影日光母片风格：宽广动态范围、柔顺高光与沉稳电影暗部。",
        "film_stock": 1,
        "gamma": 3.26,
        "soft_clip": 0.80,
        "black": -0.002,
        "fog_sub": 0.58,
        "exposure": 1.06,
        "dmax_mult": 1.02,
        "sat_mult": 1.22,
        "wb_high_bias": (1.008, 1.000, 0.992),
        "wb_low_bias": (0.988, 1.003, 1.009),
    },
    "cinestill_800t": {
        "id": "cinestill_800t",
        "brand": "cine",
        "label": "CineStill 800T / Vision3 500T（电影夜景冷青）",
        "short_label": "CineStill 800T",
        "subtitle": "钨丝灯冷青 · 霓虹夜色",
        "description": "电影钨丝灯风格：冷青蓝色暗部与柔和霓虹高光滚降。",
        "film_stock": 1,
        "gamma": 3.24,
        "soft_clip": 0.79,
        "black": -0.002,
        "fog_sub": 0.57,
        "exposure": 1.07,
        "dmax_mult": 1.03,
        "sat_mult": 1.24,
        "wb_high_bias": (1.002, 1.000, 1.004),
        "wb_low_bias": (0.960, 1.000, 1.040),
    },
    "bw_negative": {
        "id": "bw_negative",
        "brand": "bw",
        "label": "Ilford HP5 Plus 400 / FP4（经典全阶调黑白）",
        "short_label": "Ilford HP5 / FP4",
        "subtitle": "经典英伦 · 丰富灰阶",
        "description": "伊尔福传统黑白银盐影调：中灰过渡绵密扎实，同时规避高光死白与暗部死黑。",
        "film_stock": 0,
        "gamma": 3.36,
        "soft_clip": 0.81,
        "black": 0.000,
        "fog_sub": 0.60,
        "exposure": 1.05,
        "dmax_mult": 1.01,
        "sat_mult": 0.0,
        "wb_high_bias": (1.000, 1.000, 1.000),
        "wb_low_bias": (1.000, 1.000, 1.000),
    },
    "kodak_trix_400": {
        "id": "kodak_trix_400",
        "brand": "bw",
        "label": "Kodak Tri-X 400 / Fuji Acros（纪实高反差黑白）",
        "short_label": "Kodak Tri-X / Acros",
        "subtitle": "纪实高反差 · 浓郁黑位",
        "description": "经典人文纪实高反差黑白：黑位厚重有力、银白高光硬朗通透，微反差强烈。",
        "film_stock": 0,
        "gamma": 3.66,
        "soft_clip": 0.83,
        "black": 0.004,
        "fog_sub": 0.65,
        "exposure": 1.04,
        "dmax_mult": 0.97,
        "sat_mult": 0.0,
        "wb_high_bias": (1.000, 1.000, 1.000),
        "wb_low_bias": (1.000, 1.000, 1.000),
    },
}


def list_film_stock_presets() -> list[dict[str, Any]]:
    """Return user-facing metadata for all built-in Darktable negadoctor film stock presets."""
    return [
        {
            "id": p["id"],
            "brand": p.get("brand", "auto"),
            "label": p["label"],
            "short_label": p["short_label"],
            "subtitle": p.get("subtitle", ""),
            "description": p["description"],
            "is_bw": p["film_stock"] == 0,
        }
        for p in FILM_STOCK_PRESETS.values()
    ]


def detect_darktable() -> dict[str, Any]:
    """Locate Darktable GUI and darktable-cli binaries on macOS / Linux / Windows."""
    gui_candidates: list[str | None] = [shutil.which("darktable")]
    cli_candidates: list[str | None] = [shutil.which("darktable-cli")]

    if sys.platform == "darwin":
        gui_candidates.extend(
            [
                "/Applications/darktable.app/Contents/MacOS/darktable",
                str(Path.home() / "Applications/darktable.app/Contents/MacOS/darktable"),
            ]
        )
        cli_candidates.extend(
            [
                "/Applications/darktable.app/Contents/MacOS/darktable-cli",
                str(Path.home() / "Applications/darktable.app/Contents/MacOS/darktable-cli"),
            ]
        )
    elif sys.platform.startswith("win"):
        gui_candidates.append(r"C:\Program Files\darktable\bin\darktable.exe")
        cli_candidates.append(r"C:\Program Files\darktable\bin\darktable-cli.exe")

    gui = next((p for p in gui_candidates if p and Path(p).is_file()), None)
    cli = next((p for p in cli_candidates if p and Path(p).is_file()), None)
    return {
        "installed": bool(gui or cli),
        "gui": gui,
        "cli": cli,
        "install_hint": "brew install --cask darktable" if sys.platform == "darwin" else "https://www.darktable.org/install/",
    }


def _read_linear_subsample(
    mosaic_tif: Path, max_width: int = 2000, *, max_side: int | None = None,
) -> tuple[np.ndarray, int, int]:
    """Read a subsampled float32 linear RGB array (nominal [0..1] for u16, raw linear for f32)."""
    try:
        im = tif.memmap(mosaic_tif, mode="r")
    except ValueError:
        im = tif.imread(mosaic_tif)
    h, w = im.shape[:2]
    step = max(1, round(max(h, w) / max_side) if max_side else w // max_width)
    raw = im[::step, ::step]
    if max_side and max(raw.shape[:2]) > max_side:
        scale = max_side / max(h, w)
        raw = cv.resize(raw, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)
    if raw.dtype.kind == "f":
        sub = np.maximum(raw.astype(np.float32), 0.0)
    elif raw.dtype == np.uint16:
        sub = raw.astype(np.float32) / 65535.0
    else:
        sub = raw.astype(np.float32) / 255.0
    del im
    return sub, int(w), int(h)


def pack_negadoctor_params(
    *,
    film_stock: int,
    dmin_rgb: tuple[float, float, float] | list[float],
    wb_high_rgb: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
    wb_low_rgb: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
    d_max: float = 1.6,
    offset: float = 0.0,
    black: float = -0.02,
    gamma: float = 2.3,
    soft_clip: float = 0.75,
    exposure: float = 1.0,
) -> str:
    """Pack Darktable 5.x negadoctor modversion=2 parameters into a 76-byte (152-hex-char) string.

    Note: Darktable's GUI slider soft-max for Dmin is 1.5, but the C float32 IOP accepts true
    unbounded linear radiance > 1.5 directly, which is essential for 32-bit HDR merged mosaics
    normalized to 0 EV where -EV frames recover film base above 1.0.
    """
    dmin = [float(np.clip(c, 1e-5, 64.0)) for c in dmin_rgb]
    wb_hi = [float(np.clip(c, 0.25, 2.0)) for c in wb_high_rgb]
    wb_lo = [float(np.clip(c, 0.25, 2.0)) for c in wb_low_rgb]
    packed = struct.pack(
        "<I18f",
        int(1 if film_stock else 0),
        dmin[0],
        dmin[1],
        dmin[2],
        1.0,
        wb_hi[0],
        wb_hi[1],
        wb_hi[2],
        1.0,
        wb_lo[0],
        wb_lo[1],
        wb_lo[2],
        1.0,
        float(np.clip(d_max, 0.1, 6.0)),
        float(np.clip(offset, -1.0, 1.0)),
        float(np.clip(black, -0.5, 0.5)),
        float(np.clip(gamma, 1.0, 8.0)),
        float(np.clip(soft_clip, 1e-4, 1.0)),
        float(np.clip(exposure, 0.5, 2.0)),
    )
    return packed.hex()


def build_negadoctor_xmp(params_hex: str) -> str:
    """Build a minimal, valid Darktable 5.x XMP sidecar enabling only negadoctor."""
    if len(params_hex) != 152:
        raise ValueError(f"negadoctor 参数长度无效（期望 152 hex 字符，实际 {len(params_hex)}）。")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="FilmDesk-Darktable-Negadoctor">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:darktable="http://darktable.sf.net/"
    darktable:xmp_version="5"
    darktable:raw_params="0"
    darktable:auto_presets_applied="1"
    darktable:history_end="1"
    darktable:iop_order_version="5">
   <darktable:history>
    <rdf:Seq>
     <rdf:li
      darktable:num="0"
      darktable:operation="negadoctor"
      darktable:enabled="1"
      darktable:modversion="2"
      darktable:params="{params_hex}"
      darktable:multi_name=""
      darktable:multi_priority="0"
      darktable:blendop_version="13"
      darktable:blendop_params="gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="/>
    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def estimate_negadoctor_params(
    mosaic_tif: str | Path,
    preset_id: str = "auto_color",
) -> dict[str, Any]:
    """Analyze a linear 16-bit or 32-bit mosaic.tif and compute Darktable negadoctor parameters."""
    if preset_id not in FILM_STOCK_PRESETS:
        raise ValueError(f"不支持的胶卷预设：{preset_id}（可选：{', '.join(FILM_STOCK_PRESETS)}）")
    preset = FILM_STOCK_PRESETS[preset_id]
    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接文件：{src}")

    sub, w, h = _read_linear_subsample(src, max_width=1600)
    lum = sub.mean(axis=2)
    valid = lum > 0.002
    if int(valid.sum()) < 100:
        raise ValueError("拼接图有效像素过少，无法估算胶片片基色罩。")

    sh, sw = sub.shape[:2]
    inner = np.zeros((sh, sw), dtype=bool)
    inner[int(sh * 0.03) : max(int(sh * 0.03) + 1, int(sh * 0.97)), int(sw * 0.03) : max(int(sw * 0.03) + 1, int(sw * 0.97))] = True
    # Exclude pure unmapped borders and clipped bare-backlight regions
    sub_peak = float(sub[valid].max())
    hi_cap = sub_peak * 0.985 if sub_peak > 1.05 else 0.96
    film_mask = inner & valid & (sub.max(axis=2) <= hi_cap)
    if int(film_mask.sum()) < 100:
        film_mask = inner & valid
    if int(film_mask.sum()) < 100:
        film_mask = valid

    # 1. Darktable 5.x `colorin` converts untagged linear TIFFs into its Linear Rec.2020
    #    working space BEFORE `negadoctor` runs! Pack `dmin_dt` in Rec.2020 for `negadoctor`
    #    while reporting raw TIFF-scale `dmin_tiff` in UI metadata.
    dmin_tiff = np.clip(
        np.array([float(np.percentile(sub[:, :, c][film_mask], 98.5)) for c in range(3)], dtype=np.float32),
        1e-4,
        64.0,
    )
    sub_dt = np.maximum(sub @ _SRGB_TO_2020.T, 0.0)
    dmin_raw = np.array(
        [float(np.percentile(sub_dt[:, :, c][film_mask], 98.5)) for c in range(3)],
        dtype=np.float32,
    )
    dmin = np.clip(dmin_raw, 1e-4, 64.0)

    # 2. Compute optical density D = log10(Dmin / I_2020) inside the central 15%..85% photo core
    #    so opaque film-holder borders never inflate D_max or skew highlight white balance.
    core_box = np.zeros((sh, sw), dtype=bool)
    cy0, cy1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
    cx0, cx1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
    core_box[cy0:cy1, cx0:cx1] = True
    core_mask = core_box & film_mask
    if int(core_mask.sum()) < 100:
        core_mask = film_mask

    trans = np.clip(sub_dt / dmin[None, None, :], 1e-5, 1.5)
    density = -np.log10(trans)

    # 3. Co-located neutral-highlight & per-channel shadow fog colorimetry in Rec.2020:
    #    Calibrated directly against Noritsu HS-1800 ground-truth scans.
    core_d = np.maximum(density[core_mask], 0.0)
    luma_d = core_d @ np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)

    hi_lo, hi_hi = np.percentile(luma_d, [86.0, 99.0])
    hi_band = core_d[(luma_d >= hi_lo) & (luma_d <= hi_hi)]
    if len(hi_band) >= 32:
        spread = hi_band.max(axis=1) - hi_band.min(axis=1)
        neutral_hi = hi_band[spread <= np.median(spread)]
        d_hi_vec = np.maximum(np.median(neutral_hi, axis=0).astype(np.float32), 0.12)
    else:
        d_hi_vec = np.maximum(np.percentile(core_d, 96.0, axis=0).astype(np.float32), 0.12)

    d_lo_vec = np.maximum(np.percentile(core_d, 2.5, axis=0).astype(np.float32), 0.0)
    fog_sub = float(preset.get("fog_sub", 0.62))

    if preset["film_stock"] == 0:
        wb_hi_auto = np.ones(3, dtype=np.float32)
        wb_high = np.ones(3, dtype=np.float32)
        mean_lo = float(np.mean(d_lo_vec))
        offset = float(np.clip(mean_lo * fog_sub, 0.0, 0.38))
        wb_lo_auto = np.ones(3, dtype=np.float32)
        wb_low = np.ones(3, dtype=np.float32)
    else:
        # 85% co-located highlight neutralization preserves natural overcast/sky coolness like Noritsu HS-1800
        hi_ratio = float(np.mean(d_hi_vec)) / d_hi_vec
        hi_ratio /= float(np.mean(hi_ratio))
        wb_hi_auto = np.clip(1.0 + 0.85 * (hi_ratio - 1.0), 0.76, 1.28)
        wb_hi_auto /= float(np.mean(wb_hi_auto))
        wb_high = np.clip(wb_hi_auto * np.array(preset["wb_high_bias"], dtype=np.float32), 0.25, 2.0)

        scaled_lo = wb_hi_auto * d_lo_vec
        mean_lo = float(np.mean(scaled_lo))
        offset = float(np.clip(mean_lo * fog_sub, 0.0, 0.38))
        if mean_lo > 0.012:
            raw_lo_ratio = scaled_lo / mean_lo
            wb_lo_auto = np.clip(1.0 + 0.90 * (raw_lo_ratio - 1.0), 0.75, 1.30)
        else:
            wb_lo_auto = np.ones(3, dtype=np.float32)
        wb_low = np.clip(wb_lo_auto * np.array(preset["wb_low_bias"], dtype=np.float32), 0.25, 2.0)

    p99_d = np.maximum(np.percentile(core_d, 99.0, axis=0).astype(np.float32), 0.15)
    net_hi = max(float(np.mean(wb_hi_auto * p99_d - wb_lo_auto * offset)), 0.22)
    d_max = float(np.clip(net_hi * 1.03 * float(preset["dmax_mult"]), 0.35, 4.5))

    params_hex = pack_negadoctor_params(
        film_stock=int(preset["film_stock"]),
        dmin_rgb=dmin.tolist(),
        wb_high_rgb=wb_high.tolist(),
        wb_low_rgb=wb_low.tolist(),
        d_max=d_max,
        offset=offset,
        black=float(preset["black"]),
        gamma=float(preset["gamma"]),
        soft_clip=float(preset["soft_clip"]),
        exposure=float(preset["exposure"]),
    )

    return {
        "preset_id": preset_id,
        "preset_label": preset["label"],
        "film_stock": int(preset["film_stock"]),
        "dmin_rgb": [round(float(x), 4) for x in dmin_tiff.tolist()],
        "dmin_work_rgb": [round(float(x), 4) for x in dmin.tolist()],
        "wb_high_rgb": [round(float(x), 4) for x in wb_high.tolist()],
        "wb_low_rgb": [round(float(x), 4) for x in wb_low.tolist()],
        "d_max": round(d_max, 4),
        "offset": round(offset, 4),
        "gamma": float(preset["gamma"]),
        "soft_clip": float(preset["soft_clip"]),
        "black": float(preset["black"]),
        "exposure": float(preset["exposure"]),
        "sat_mult": float(preset.get("sat_mult", 1.42)),
        "mosaic_size": [w, h],
        "params_hex": params_hex,
    }


def _compute_holder_keep_subsample(mosaic_tif: Path) -> tuple[np.ndarray | None, np.ndarray, int]:
    """Compute soft film-holder suppression mask & non-empty canvas mask on a ~1200px subsample."""
    sub, w, _ = _read_linear_subsample(mosaic_tif, max_width=1200)
    non_empty = sub.max(axis=-1) > 1e-5
    sh, sw = sub.shape[:2]
    if sh < 32 or sw < 32 or not non_empty.any():
        return None, non_empty, max(1, w // 1200)
    cy0, cy1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
    cx0, cx1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
    core_px = sub[cy0:cy1, cx0:cx1]
    core_valid = core_px[core_px.max(axis=-1) > 1e-5]
    if len(core_valid) < 64:
        return None, non_empty, max(1, w // 1200)
    core_p005 = np.percentile(core_valid, 0.5, axis=0).astype(np.float32)
    keep = _detect_holder_border_mask(sub, non_empty, core_p005)
    return keep, non_empty, max(1, w // 1200)


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power(np.maximum((srgb + 0.055) / 1.055, 0.0), 2.4),
    ).astype(np.float32, copy=False)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.clip(
        np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)


def _finish_graded_c41_deliverable(
    graded_path: Path,
    mosaic_src: Path,
    *,
    is_bw: bool,
    sat_mult: float,
    fmt: str,
) -> None:
    """Apply strip-streamed C-41 dye cross-talk unmixing, Oklab chroma restoration, and
    opaque film-holder border suppression in-place on Darktable's exported deliverable.
    """
    keep_sub, non_empty_sub, _ = _compute_holder_keep_subsample(mosaic_src)
    mask_sub = non_empty_sub.astype(np.float32)
    if keep_sub is not None:
        mask_sub = mask_sub * keep_sub

    if fmt == "tiff16":
        try:
            im = tif.memmap(graded_path, mode="r")
        except ValueError:
            im = tif.imread(graded_path)
        full_h, full_w = im.shape[:2]
        channels = im.shape[2] if im.ndim == 3 else 1
        if channels < 3:
            del im
            return
        out_arr = np.empty((full_h, full_w, 3), dtype=np.uint16)
        sh_sub = mask_sub.shape[0]
        for y in range(0, full_h, 256):
            y_end = min(y + 256, full_h)
            strip_u16 = im[y:y_end, :, :3]
            srgb = strip_u16.astype(np.float32) / 65535.0
            lin = _srgb_to_linear(srgb)
            if not is_bw and sat_mult > 0.0:
                lin = restore_c41_chroma_linear(lin, sat_mult=sat_mult, ref_white=1.0)
            sy0 = max(0, int(np.floor(y * sh_sub / full_h)))
            sy1 = min(sh_sub, int(np.ceil(y_end * sh_sub / full_h)) + 1)
            strip_mask = cv.resize(
                mask_sub[sy0:sy1],
                (full_w, y_end - y),
                interpolation=cv.INTER_LINEAR,
            )
            lin = np.clip(lin * strip_mask[..., None], 0.0, 1.0)
            out_arr[y:y_end] = np.rint(_linear_to_srgb(lin) * 65535.0).astype(np.uint16)
        del im
        with tempfile.NamedTemporaryFile(prefix=".graded-", suffix=".tif", dir=graded_path.parent, delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            tif.imwrite(tmp_path, out_arr, photometric="rgb", planarconfig="contig")
            os.replace(tmp_path, graded_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    else:
        bgr = cv.imread(str(graded_path), cv.IMREAD_COLOR)
        if bgr is None:
            return
        full_h, full_w = bgr.shape[:2]
        sh_sub = mask_sub.shape[0]
        out_bgr = np.empty_like(bgr)
        for y in range(0, full_h, 256):
            y_end = min(y + 256, full_h)
            srgb = bgr[y:y_end, :, ::-1].astype(np.float32) / 255.0
            lin = _srgb_to_linear(srgb)
            if not is_bw and sat_mult > 0.0:
                lin = restore_c41_chroma_linear(lin, sat_mult=sat_mult, ref_white=1.0)
            sy0 = max(0, int(np.floor(y * sh_sub / full_h)))
            sy1 = min(sh_sub, int(np.ceil(y_end * sh_sub / full_h)) + 1)
            strip_mask = cv.resize(
                mask_sub[sy0:sy1],
                (full_w, y_end - y),
                interpolation=cv.INTER_LINEAR,
            )
            lin = np.clip(lin * strip_mask[..., None], 0.0, 1.0)
            out_bgr[y:y_end] = np.rint(_linear_to_srgb(lin)[:, :, ::-1] * 255.0).astype(np.uint8)
        cv.imwrite(str(graded_path), out_bgr, [cv.IMWRITE_JPEG_QUALITY, 95])


def _write_preview_from_graded_tiff(graded_tif: Path, out_jpg: Path, max_width: int = 2000) -> Path:
    """Fast-downsample a Darktable-exported 16-bit sRGB TIFF (uncompressed or deflated) into a UI preview JPG."""
    try:
        im = tif.memmap(graded_tif, mode="r")
    except ValueError:
        im = tif.imread(graded_tif)
    h, w = im.shape[:2]
    step = max(1, w // max_width)
    sub = im[::step, ::step]
    if sub.dtype == np.uint16:
        rgb8 = (sub >> 8).astype(np.uint8)
    elif sub.dtype.kind == "f":
        rgb8 = np.clip(np.rint(sub * 255.0), 0, 255).astype(np.uint8)
    else:
        rgb8 = sub.astype(np.uint8)
    del im
    if rgb8.ndim == 2:
        bgr = cv.cvtColor(rgb8, cv.COLOR_GRAY2BGR)
    elif rgb8.shape[2] == 4:
        bgr = cv.cvtColor(rgb8[:, :, :3], cv.COLOR_RGB2BGR)
    else:
        bgr = cv.cvtColor(rgb8, cv.COLOR_RGB2BGR)
    cv.imwrite(str(out_jpg), bgr, [cv.IMWRITE_JPEG_QUALITY, 92])
    return out_jpg


def grade_with_darktable_preset(
    mosaic_tif: str | Path,
    preset_id: str = "auto_color",
    output_format: str = "tiff16",
    output_path: str | Path | None = None,
    write_sidecar: bool = True,
    scanner_profile: str = "noritsu_hs1800",
    flip_horizontal: bool = False,
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
    engine: str = "density",
    exposure_ev: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    auto_crop: bool = False,
    neutralize_highlights: bool = True,
    locked_recipe: dict[str, Any] | None = None,
    calibration_profile: str | Path | dict[str, Any] | None = None,
    spectral_prior_matrix: list[list[float]] | Any = None,
    spectral_prior_meta: dict[str, Any] | None = None,
    capture_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-touch automated film inversion & export using built-in film stock presets.

    By default (`engine="density"`), uses our fast physical Beer-Lambert density-domain engine
    supporting Noritsu HS-1800, Fujifilm Frontier SP-3000, and Hasselblad Flextight X5 profiles,
    roll-locked film base Dmin, and optional emulsion-up horizontal mirroring.
    Pass `engine="darktable"` to invoke headless Darktable 5.x `darktable-cli` negadoctor.
    """
    if engine == "density":
        from .density_engine import grade_with_density_engine

        return grade_with_density_engine(
            mosaic_tif,
            preset_id=preset_id,
            scanner_profile=scanner_profile,
            output_format=output_format,
            output_path=output_path,
            flip_horizontal=flip_horizontal,
            locked_dmin=locked_dmin,
            exposure_ev=exposure_ev, warmth=warmth, tint=tint, auto_crop=auto_crop,
            neutralize_highlights=neutralize_highlights,
            locked_recipe=locked_recipe,
            calibration_profile=calibration_profile,
            spectral_prior_matrix=spectral_prior_matrix,
            spectral_prior_meta=spectral_prior_meta,
            capture_binding=capture_binding,
        )

    info = detect_darktable()
    if not info["cli"]:
        raise RuntimeError(
            f"未检测到 darktable-cli。请先安装 Darktable（{info['install_hint']}）。"
        )
    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接文件：{src}")

    fmt = output_format.lower().strip()
    if fmt not in ("tiff16", "jpeg"):
        raise ValueError(f"不支持的输出格式：{output_format}（仅支持 tiff16 / jpeg）")

    est = estimate_negadoctor_params(src, preset_id=preset_id)
    xmp_text = build_negadoctor_xmp(est["params_hex"])

    xmp_file = src.with_name(f"negadoctor_{preset_id}.xmp")
    xmp_file.write_text(xmp_text, encoding="utf-8")

    # Optionally save sidecar next to mosaic.tif if none exists yet (non-destructive)
    if write_sidecar:
        sidecar = Path(str(src) + ".xmp")
        if not sidecar.exists():
            sidecar.write_text(xmp_text, encoding="utf-8")

    if output_path:
        dst = Path(output_path).expanduser().resolve()
    else:
        ext = ".tif" if fmt == "tiff16" else ".jpg"
        dst = src.with_name(f"graded_{preset_id}{ext}")

    # darktable-cli refuses to overwrite existing output files unless removed or renamed
    if dst.exists():
        dst.unlink()

    cmd = [info["cli"], str(src), str(xmp_file), str(dst)]
    if fmt == "tiff16":
        cmd.extend(["--core", "--conf", "plugins/imageio/format/tiff/bpp=16"])
    else:
        cmd.extend(["--core", "--conf", "plugins/imageio/format/jpeg/quality=95"])

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not dst.is_file():
        err_msg = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        raise RuntimeError(f"darktable-cli 自动去色罩出片失败：{err_msg}")

    _finish_graded_c41_deliverable(
        dst,
        src,
        is_bw=int(est["film_stock"]) == 0,
        sat_mult=float(est.get("sat_mult", 1.42)),
        fmt=fmt,
    )

    preview_path = src.with_name(f"graded_{preset_id}_preview.jpg")
    if fmt == "tiff16":
        _write_preview_from_graded_tiff(dst, preview_path, max_width=2000)
    else:
        bgr = cv.imread(str(dst))
        if bgr is not None and bgr.shape[1] > 2000:
            scale = 2000.0 / float(bgr.shape[1])
            bgr = cv.resize(bgr, (2000, max(1, round(bgr.shape[0] * scale))), interpolation=cv.INTER_AREA)
            cv.imwrite(str(preview_path), bgr, [cv.IMWRITE_JPEG_QUALITY, 92])
        else:
            shutil.copyfile(dst, preview_path)

    return {
        "ok": True,
        "preset_id": preset_id,
        "preset_label": est["preset_label"],
        "output": str(dst),
        "preview_path": str(preview_path),
        "xmp_path": str(xmp_file),
        "dmin_rgb": est["dmin_rgb"],
        "wb_high_rgb": est["wb_high_rgb"],
        "wb_low_rgb": est["wb_low_rgb"],
        "d_max": est["d_max"],
    }


def generate_quick_negative_preview(
    mosaic_tif: str | Path,
    out_jpg: str | Path | None = None,
    max_width: int = 2000,
    *,
    flip_horizontal: bool = False,
    rotation_deg: int = 0,
) -> dict[str, Any]:
    """Generate a quick orange-mask-removed positive preview JPG from a linear 16/32-bit mosaic.tif.

    Uses density inversion (D = -log10(I / Dmin)) with per-channel percentile estimation so the user
    can immediately inspect seams, framing, and colors before or alongside Darktable negadoctor.
    """
    from .calibration import apply_chart_orientation

    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接结果：{src}")

    sub, w, h = _read_linear_subsample(src, max_width=max_width)
    rot = int(rotation_deg) % 360
    if rot in (90, 270):
        w, h = h, w
    if rot != 0 or flip_horizontal:
        sub = apply_chart_orientation(sub, flip_horizontal=flip_horizontal, rotation_deg=rot)

    # Mask out pure black unmapped border AND clipped bare backlight pixels
    lum = sub.mean(axis=2)
    valid = lum > 0.002
    if int(valid.sum()) < 100:
        raise ValueError("拼接图有效像素过少，无法生成预览。")

    # Sample film statistics from inner 76% region excluding clipped bare-lamp highlights
    sh, sw = sub.shape[:2]
    inner = np.zeros((sh, sw), dtype=bool)
    inner[int(sh * 0.12) : int(sh * 0.88), int(sw * 0.12) : int(sw * 0.88)] = True
    hi_cap = float(np.percentile(sub[valid], 99.8)) * 1.05 if sub.max() > 1.0 else 0.96
    film_mask = inner & valid & (sub.max(axis=2) < hi_cap)
    if int(film_mask.sum()) < 100:
        film_mask = valid

    # Estimate film base Dmin (98.5% per channel inside the film area)
    dmin = np.array([float(np.percentile(sub[:, :, c][film_mask], 98.5)) for c in range(3)], dtype=np.float32)
    dmin = np.maximum(dmin, 1e-4)

    # Remove orange mask by dividing by Dmin, then convert transmittance -> optical density
    trans = np.clip(sub / dmin[None, None, :], 1e-4, 1.5)
    density = -np.log10(trans)

    # Per-channel robust black/white point stretch on inner core density + C-41 chroma restoration
    core = np.zeros((sh, sw), dtype=bool)
    core[int(sh * 0.15) : max(int(sh * 0.15) + 1, int(sh * 0.85)), int(sw * 0.15) : max(int(sw * 0.15) + 1, int(sw * 0.85))] = True
    core_mask = core & film_mask
    if int(core_mask.sum()) < 100:
        core_mask = film_mask

    lin_pos = np.zeros_like(density)
    for c in range(3):
        vals = density[:, :, c][core_mask]
        lo = float(np.percentile(vals, 1.5))
        hi = float(np.percentile(vals, 98.8))
        span = max(hi - lo, 0.05)
        norm_d = np.clip((density[:, :, c] - lo * 0.85) / span, 0.0, 1.15)
        lin_pos[:, :, c] = np.power(norm_d, 1.55)

    lin_pos = restore_c41_chroma_linear(lin_pos, sat_mult=1.42, ref_white=1.0)
    core_px = sub[core_mask]
    core_p005 = np.percentile(core_px, 0.5, axis=0).astype(np.float32)
    keep = _detect_holder_border_mask(sub, valid, core_p005)
    if keep is not None:
        lin_pos *= keep[..., None]
    lin_pos[~valid] = 0.0
    out = _linear_to_srgb(lin_pos)
    bgr = cv.cvtColor(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8), cv.COLOR_RGB2BGR)

    dst = Path(out_jpg) if out_jpg else src.with_name("preview_positive.jpg")
    cv.imwrite(str(dst), bgr, [cv.IMWRITE_JPEG_QUALITY, 90])

    return {
        "preview_path": str(dst),
        "mosaic_size": [w, h],
        "dmin_rgb": [round(float(x), 4) for x in dmin.tolist()],
    }


def open_in_darktable(mosaic_tif: str | Path, style_xmp: str | Path | None = None) -> dict[str, Any]:
    """Launch Darktable GUI directly on the stitched 16-bit mosaic.tif (optionally applying an XMP preset)."""
    info = detect_darktable()
    if not info["gui"]:
        raise RuntimeError(
            f"未检测到本机 Darktable。请先安装（macOS 可运行：{info['install_hint']}）后再一键调色。"
        )
    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接文件：{src}")

    if style_xmp:
        xmp_src = Path(style_xmp).expanduser().resolve()
        if not xmp_src.is_file():
            raise FileNotFoundError(f"找不到 XMP 风格文件：{xmp_src}")
        sidecar = Path(str(src) + ".xmp")
        if not sidecar.exists():
            shutil.copyfile(xmp_src, sidecar)

    if sys.platform == "darwin" and ".app/" in str(info["gui"]):
        app_bundle = str(info["gui"]).split(".app/")[0] + ".app"
        subprocess.Popen(["open", "-a", app_bundle, str(src)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.Popen([info["gui"], str(src)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"ok": True, "opened": str(src), "darktable": info["gui"]}


def export_with_darktable_cli(
    mosaic_tif: str | Path,
    style_xmp: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Headless Darktable CLI export using a user's custom negadoctor XMP preset."""
    info = detect_darktable()
    if not info["cli"]:
        raise RuntimeError(
            f"未检测到 darktable-cli。请先安装 Darktable（{info['install_hint']}）。"
        )
    src = Path(mosaic_tif).expanduser().resolve()
    xmp = Path(style_xmp).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接文件：{src}")
    if not xmp.is_file():
        raise FileNotFoundError(f"找不到 Darktable XMP 预设：{xmp}")

    dst = Path(output_path).expanduser().resolve() if output_path else src.with_name("graded_positive.tif")
    if dst.exists():
        dst.unlink()
    cmd = [info["cli"], str(src), str(xmp), str(dst), "--core", "--conf", "plugins/imageio/format/tiff/bpp=16"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"darktable-cli 导出失败：{res.stderr.strip() or res.stdout.strip()}")
    return dst
