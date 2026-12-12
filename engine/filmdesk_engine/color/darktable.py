"""Darktable integration (automated headless negadoctor film-stock presets,
GUI launch, CLI batch export) and fast linear negative inversion preview.
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import tifffile as tif


# Darktable 5.x negadoctor module (modversion=2, 76 bytes, little-endian <I18f):
#   uint32 film_stock (0 = B&W, 1 = Color)
#   float[4] Dmin     (linear film base RGB + 1.0)
#   float[4] wb_high  (highlights white balance RGB + 1.0)
#   float[4] wb_low   (shadows white balance RGB + 1.0)
#   float D_max, offset, black, gamma, soft_clip, exposure
FILM_STOCK_PRESETS: dict[str, dict[str, Any]] = {
    "auto_color": {
        "id": "auto_color",
        "label": "彩色负片 · 自动中性（推荐默认）",
        "short_label": "自动中性彩负",
        "description": "自动测算片基橙罩与高/暗部白平衡，还原自然中性色彩，适合绝大多数 C-41 彩负。",
        "film_stock": 1,
        "gamma": 2.05,
        "soft_clip": 0.75,
        "black": -0.01,
        "offset": -0.04,
        "exposure": 1.02,
        "dmax_mult": 1.00,
        "wb_high_bias": (1.00, 1.00, 1.00),
        "wb_low_bias": (1.00, 1.00, 1.00),
    },
    "kodak_portra": {
        "id": "kodak_portra",
        "label": "Kodak Portra 160 / 400（柔和人像）",
        "short_label": "Kodak Portra",
        "description": "柔和反差、宽容度优先、微暖肤色与细腻的高光滚降。",
        "film_stock": 1,
        "gamma": 1.85,
        "soft_clip": 0.68,
        "black": -0.02,
        "offset": -0.05,
        "exposure": 1.04,
        "dmax_mult": 1.06,
        "wb_high_bias": (1.02, 1.00, 0.98),
        "wb_low_bias": (1.02, 1.00, 0.98),
    },
    "kodak_gold": {
        "id": "kodak_gold",
        "label": "Kodak Gold 200 / UltraMax 400（暖调日光）",
        "short_label": "Kodak Gold",
        "description": "经典柯达金黄暖调高光、略强反差与怀旧日光质感。",
        "film_stock": 1,
        "gamma": 2.25,
        "soft_clip": 0.76,
        "black": 0.0,
        "offset": -0.03,
        "exposure": 1.02,
        "dmax_mult": 0.98,
        "wb_high_bias": (1.04, 1.01, 0.95),
        "wb_low_bias": (1.02, 1.00, 0.97),
    },
    "kodak_ektar": {
        "id": "kodak_ektar",
        "label": "Kodak Ektar 100（高反差风光）",
        "short_label": "Kodak Ektar",
        "description": "高反差、通透鲜艳、扎实暗部，适合晴天风光与色彩鲜明题材。",
        "film_stock": 1,
        "gamma": 2.45,
        "soft_clip": 0.80,
        "black": 0.01,
        "offset": -0.02,
        "exposure": 1.00,
        "dmax_mult": 0.95,
        "wb_high_bias": (1.02, 1.00, 0.98),
        "wb_low_bias": (0.99, 1.00, 1.02),
    },
    "fuji_c200": {
        "id": "fuji_c200",
        "label": "Fujifilm C200 / Superia 400（日系清新）",
        "short_label": "Fuji C200/Superia",
        "description": "日系清新通透、暗部微青绿、高光干净不发黄。",
        "film_stock": 1,
        "gamma": 2.10,
        "soft_clip": 0.74,
        "black": -0.01,
        "offset": -0.04,
        "exposure": 1.03,
        "dmax_mult": 1.00,
        "wb_high_bias": (0.99, 1.01, 1.01),
        "wb_low_bias": (0.96, 1.02, 1.02),
    },
    "cinestill_800t": {
        "id": "cinestill_800t",
        "label": "CineStill 800T / Vision3 500T（电影冷调）",
        "short_label": "CineStill 800T",
        "description": "电影钨丝灯风格：冷青暗部与柔和电影感高光滚降。",
        "film_stock": 1,
        "gamma": 1.90,
        "soft_clip": 0.65,
        "black": -0.02,
        "offset": -0.05,
        "exposure": 1.05,
        "dmax_mult": 1.06,
        "wb_high_bias": (1.01, 1.00, 1.01),
        "wb_low_bias": (0.94, 1.00, 1.06),
    },
    "bw_negative": {
        "id": "bw_negative",
        "label": "黑白负片（HP5 / Tri-X / T-Max）",
        "short_label": "黑白负片",
        "description": "纯黑白密度反转，层次扎实、自动规避高光死白与暗部死黑。",
        "film_stock": 0,
        "gamma": 2.15,
        "soft_clip": 0.75,
        "black": -0.01,
        "offset": -0.03,
        "exposure": 1.02,
        "dmax_mult": 1.00,
        "wb_high_bias": (1.00, 1.00, 1.00),
        "wb_low_bias": (1.00, 1.00, 1.00),
    },
}


def list_film_stock_presets() -> list[dict[str, Any]]:
    """Return user-facing metadata for all built-in Darktable negadoctor film stock presets."""
    return [
        {
            "id": p["id"],
            "label": p["label"],
            "short_label": p["short_label"],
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


def _read_linear_subsample(mosaic_tif: Path, max_width: int = 2000) -> tuple[np.ndarray, int, int]:
    """Read a subsampled float32 linear RGB array (nominal [0..1] for u16, raw linear for f32)."""
    try:
        im = tif.memmap(mosaic_tif, mode="r")
    except ValueError:
        im = tif.imread(mosaic_tif)
    h, w = im.shape[:2]
    step = max(1, w // max_width)
    raw = im[::step, ::step]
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

    # 1. Estimate linear Dmin on the exact pixel radiance scale of the TIFF on disk
    dmin_raw = np.array(
        [float(np.percentile(sub[:, :, c][film_mask], 98.5)) for c in range(3)],
        dtype=np.float32,
    )
    dmin = np.clip(dmin_raw, 1e-4, 64.0)

    # 2. Compute optical density D = log10(Dmin / I) inside the central 15%..85% photo core
    #    so opaque film-holder borders never inflate D_max or skew highlight white balance.
    core_box = np.zeros((sh, sw), dtype=bool)
    cy0, cy1 = int(sh * 0.15), max(int(sh * 0.15) + 1, int(sh * 0.85))
    cx0, cx1 = int(sw * 0.15), max(int(sw * 0.15) + 1, int(sw * 0.85))
    core_box[cy0:cy1, cx0:cx1] = True
    core_mask = core_box & film_mask
    if int(core_mask.sum()) < 100:
        core_mask = film_mask

    trans = np.clip(sub / dmin[None, None, :], 1e-5, 1.5)
    density = -np.log10(trans)

    p_hi = np.array([float(np.percentile(density[:, :, c][core_mask], 98.5)) for c in range(3)], dtype=np.float32)
    p_lo = np.array([float(np.percentile(density[:, :, c][core_mask], 5.0)) for c in range(3)], dtype=np.float32)
    p_hi = np.maximum(p_hi, 0.15)

    d_max = float(np.clip(float(np.mean(p_hi)) * 2.55 * float(preset["dmax_mult"]), 0.95, 4.5))

    if preset["film_stock"] == 0:
        # B&W negative: neutral monochrome balance
        wb_high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        wb_low = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    else:
        # 3. Gentle highlight trim: negadoctor already divides by Dmin internally, and wb_high
        #    acts as a linear display-RGB multiplier, so keep auto trim damped to avoid sepia casts.
        raw_ratio = float(np.mean(p_hi)) / p_hi
        raw_ratio /= float(np.mean(raw_ratio))
        wb_hi_auto = np.clip(1.0 + 0.25 * (raw_ratio - 1.0), 0.92, 1.08)
        wb_high = np.clip(wb_hi_auto * np.array(preset["wb_high_bias"], dtype=np.float32), 0.25, 2.0)

        # 4. Subtle shadow cast neutralization (prevents cool/blue muddy shadows)
        lo_diff = float(np.mean(p_lo)) - p_lo
        wb_lo_auto = np.clip(1.0 + lo_diff * 0.28, 0.92, 1.08)
        wb_low = np.clip(wb_lo_auto * np.array(preset["wb_low_bias"], dtype=np.float32), 0.25, 2.0)

    params_hex = pack_negadoctor_params(
        film_stock=int(preset["film_stock"]),
        dmin_rgb=dmin.tolist(),
        wb_high_rgb=wb_high.tolist(),
        wb_low_rgb=wb_low.tolist(),
        d_max=d_max,
        offset=float(preset["offset"]),
        black=float(preset["black"]),
        gamma=float(preset["gamma"]),
        soft_clip=float(preset["soft_clip"]),
        exposure=float(preset["exposure"]),
    )

    return {
        "preset_id": preset_id,
        "preset_label": preset["label"],
        "film_stock": int(preset["film_stock"]),
        "dmin_rgb": [round(float(x), 4) for x in dmin.tolist()],
        "wb_high_rgb": [round(float(x), 4) for x in wb_high.tolist()],
        "wb_low_rgb": [round(float(x), 4) for x in wb_low.tolist()],
        "d_max": round(d_max, 4),
        "gamma": float(preset["gamma"]),
        "soft_clip": float(preset["soft_clip"]),
        "black": float(preset["black"]),
        "exposure": float(preset["exposure"]),
        "mosaic_size": [w, h],
        "params_hex": params_hex,
    }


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
) -> dict[str, Any]:
    """Zero-touch headless Darktable 5.x negadoctor grading & export using a built-in film preset.

    Automatically estimates film base Dmin, dynamic range D_max, and highlight/shadow balance,
    generates a valid Darktable negadoctor XMP, runs darktable-cli headlessly, and produces both
    the full-resolution graded deliverable (16-bit TIFF or high-res JPG) and an instant UI preview.
    """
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
) -> dict[str, Any]:
    """Generate a quick orange-mask-removed positive preview JPG from a linear 16/32-bit mosaic.tif.

    Uses density inversion (D = -log10(I / Dmin)) with per-channel percentile estimation so the user
    can immediately inspect seams, framing, and colors before or alongside Darktable negadoctor.
    """
    src = Path(mosaic_tif).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到拼接结果：{src}")

    sub, w, h = _read_linear_subsample(src, max_width=max_width)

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

    # Per-channel robust black/white point stretch on inner film density (auto neutral balance)
    out = np.zeros_like(density)
    for c in range(3):
        vals = density[:, :, c][film_mask]
        lo = float(np.percentile(vals, 1.0))
        hi = float(np.percentile(vals, 99.0))
        span = max(hi - lo, 0.05)
        out[:, :, c] = np.clip((density[:, :, c] - lo) / span, 0.0, 1.0)

    # Gentle sRGB-like gamma + black border restoration
    out = np.power(out, 1.0 / 2.1)
    out[~valid] = 0.0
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
