"""Render linear RGB as 16-bit Rec.2020 / ST 2084 PNG with PNG 3 HDR metadata.

Unprofiled film inversion is rendered in a linear-sRGB working space, then
converted to Rec.2020. This is a rendering assumption, not camera calibration.
PNG metadata cannot itself guarantee HDR presentation in a particular viewer.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile as tif

# Linear sRGB (D65) -> linear BT.2020 (D65), before the PQ transfer function.
_SRGB_TO_2020 = np.array([
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
], dtype=np.float32)
_LUMA_2020 = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)
_GAMMA_FILM = 1.5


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


def export_xdr_pq_png(
    mosaic_tif: str | Path,
    out_png: str | Path | None = None,
    peak_nits: float = 1000.0,
    paper_white_nits: float = 203.0,
    negative: bool = True,
) -> dict:
    """Render HDR with 90th-percentile paper white and a smooth highlight shoulder.

    Float TIFF values are relative linear light (uint16 is divided by 65535).
    Negative film uses (Dmin / transmission)**1.5; empty canvas remains black.
    Positive input uses 1.0 as paper white. No gamma is applied before inversion.
    """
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
    sample = img[::stride, ::stride].astype(np.float32) / divisor
    if not np.isfinite(sample).all() or np.any(sample < 0):
        raise ValueError("线性 TIFF 含负值、NaN 或无穷值。")
    # Exclude empty canvas and clipped light-table pixels from film-base estimation.
    # For uint16/normalized [0..1] data, 0.96 excludes saturated bare lamp; for float32 HDR
    # normalized to 0 EV where -EV brackets recover radiance > 1.0, scale ceiling with peak.
    sample_peak = float(sample.max()) if sample.size else 1.0
    hi_cap = 0.96 if sample_peak <= 1.05 else sample_peak * 0.96
    non_empty = sample.max(axis=-1) > 1e-5
    valid = non_empty & (sample.max(axis=-1) <= hi_cap)
    if negative and not valid.any() and non_empty.any() and sample_peak > 1.05:
        valid = non_empty
    dmin = np.ones(3, dtype=np.float32)
    anchor = 1.0
    if negative:
        if not valid.any():
            raise ValueError("没有可用于估计片基的有效画幅（全黑或灯板触顶）。")
        dmin = np.percentile(sample[valid], 98, axis=0).astype(np.float32)
        sample_scene = (dmin / np.maximum(sample[valid], 1e-5)) ** _GAMMA_FILM
        sample_scene = sample_scene @ _SRGB_TO_2020.T
        anchor = max(float(np.percentile(sample_scene @ _LUMA_2020, 90)), 1e-8)

    encoded = np.empty(img.shape, dtype=np.uint16)
    max_nits = 0.0
    for y in range(0, img.shape[0], 128):
        linear = img[y:y + 128].astype(np.float32) / divisor
        if not np.isfinite(linear).all() or np.any(linear < 0):
            raise ValueError("线性 TIFF 含负值、NaN 或无穷值。")
        content = linear.max(axis=-1) > 1e-5
        scene = (dmin / np.maximum(linear, 1e-5)) ** _GAMMA_FILM if negative else linear
        rgb_nits = (scene @ _SRGB_TO_2020.T) * (paper_white_nits / anchor)
        # Scale RGB together to preserve chromaticity and avoid per-channel clipping.
        level = rgb_nits.max(axis=-1)
        excess = np.maximum(level - paper_white_nits, 0)
        shoulder = paper_white_nits + (peak_nits - paper_white_nits) * (-np.expm1(-excess / (peak_nits - paper_white_nits)))
        mapped = np.where(level <= paper_white_nits, level, shoulder)
        rgb_nits *= (mapped / np.maximum(level, 1e-8))[..., None]
        rgb_nits[~content] = 0
        max_nits = max(max_nits, float(np.max(rgb_nits @ _LUMA_2020)))
        encoded[y:y + 128] = np.rint(_pq_encode(rgb_nits) * 65535).astype(np.uint16)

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
    result = {'xdr_png': str(target), 'xdr_avif': '', 'peak_nits': peak_nits,
              'paper_white_nits': paper_white_nits, 'max_content_nits': max_nits,
              'dmin_rgb': dmin.tolist() if negative else None,
              'color_assumption': 'unprofiled linear sRGB working render -> Rec.2020'}
    try:
        avif = export_xdr_avif(target)
        result['xdr_avif'] = str(avif) if avif else ''
    except (OSError, subprocess.SubprocessError) as exc:
        # Optional AVIF failure must not hide a successfully published HDR PNG.
        result['avif_error'] = str(exc)
    return result
