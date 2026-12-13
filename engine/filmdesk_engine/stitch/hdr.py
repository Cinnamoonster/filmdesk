"""Exposure-normalized HDR fusion of native linear RAW tiles and rigid stitching."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tifffile as tif

from ..color.xdr import _validate_luminance, export_xdr_pq_png
from ..config import SUPPORTED_RAW_EXTS
from ..session import make_stamp, write_tile_configuration
from .linear import apply_flat_field_float, decode_linear_frame, load_flat_field
from .mosaic import stitch_tiff_folder


def merge_bracket_linear(
    frames: list[tuple[np.ndarray, float]],
    flat_field: np.ndarray | None = None,
) -> np.ndarray:
    """Fuse uint16 linear sensor RGB at the first frame's exposure (the 0-EV base).

    Weights are per channel on the raw sensor values (BEFORE flat-field gain):
    reject black noise, smoothly reject saturation, and favor longer usable
    exposures. Optional float32 flat-field gain is multiplied AFTER fusion so
    gains < 1.0 can never disguise saturated highlights as valid linear pixels.
    """
    if not frames:
        raise ValueError("HDR 融合至少需要一帧。")
    shape = frames[0][0].shape
    seconds = np.asarray([sec for _, sec in frames], dtype=np.float64)
    if not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("曝光秒数必须为有限正数。")
    if len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) == 0:
        raise ValueError("HDR 输入必须是非空 RGB 图像。")
    for img, _ in frames:
        if img.dtype != np.uint16 or img.shape != shape:
            raise ValueError("HDR 帧必须为同尺寸 uint16 RGB。")
    ratios = seconds / seconds[0]
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("曝光比超出有效范围。")
    # Scale all weights by the longest exposure to avoid unnecessary overflow.
    numerator = np.zeros(shape, dtype=np.float32)
    denominator = np.zeros(shape, dtype=np.float32)
    all_dark = np.ones(shape, dtype=bool)
    for (img, _), ratio in zip(frames, ratios):
        v = img.astype(np.float32) / 65535.0
        low = np.clip((v - 0.004) / 0.008, 0.0, 1.0)
        high = np.clip((0.98 - v) / 0.06, 0.0, 1.0)
        weight = (low * low * (3 - 2 * low)) * (high * high * (3 - 2 * high))
        weight *= float(ratio / ratios.max())
        numerator += weight * (v / float(ratio))
        denominator += weight
        all_dark &= v < 0.012
    shortest, longest = int(np.argmin(seconds)), int(np.argmax(seconds))
    fallback = frames[shortest][0].astype(np.float32) / 65535.0 / float(ratios[shortest])
    result = np.divide(numerator, denominator, out=fallback, where=denominator > 0)
    long_value = frames[longest][0].astype(np.float32) / 65535.0 / float(ratios[longest])
    result[all_dark] = long_value[all_dark]
    if flat_field is not None:
        result = apply_flat_field_float(result, flat_field)
    if not np.isfinite(result).all():
        raise ValueError("HDR 辐射值超出 float32 范围。")
    return np.maximum(result, 0).astype(np.float32, copy=False)


def process_hdr_stitch(
    folder: str | Path,
    notify: Callable[[str], None] = print,
    peak_nits: float = 1000.0,
    preset_id: str | None = None,
    scanner_profile: str = "noritsu_hs1800",
    flip_horizontal: bool = False,
    locked_dmin: list[float] | tuple[float, float, float] | None = None,
    flat_field_path: str | Path | None = None,
    exposure_ev: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    auto_crop: bool = False,
    neutralize_highlights: bool = True,
    locked_recipe: dict | None = None,
    export_pq: bool = True,
    spectral_prior_matrix: list[list[float]] | np.ndarray | None = None,
    spectral_prior_meta: dict[str, Any] | None = None,
    capture_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Decode every bracket, fuse native float32 tiles, stitch, and render HDR PNG."""
    _validate_luminance(float(peak_nits))
    src = Path(folder).expanduser().resolve()
    history = json.loads((src / 'shots.json').read_text(encoding='utf-8'))
    plan = json.loads((src / 'plan.json').read_text(encoding='utf-8'))
    if not 2 <= len(history) <= 120:
        raise ValueError("HDR 拼接需要 2–120 格已拍摄 RAW。")
    if plan.get('scan_mode', 'grid') != 'free' and len(history) != len(plan.get('points', [])):
        raise ValueError("固定网格组尚未全部拍完。")
    width_mm = float(plan['mm'])
    if not math.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("画幅宽度无效。")
    groups = []
    for rec in history:
        bracket = rec.get('brackets') or []
        if bracket:
            # capture_bracket emits base first; also accept reordered persisted records.
            bracket = sorted(bracket, key=lambda b: b['file'] != rec['file'])
            if bracket[0]['file'] != rec['file']:
                raise ValueError("包围记录缺少基准曝光原片。")
        entries = bracket or [{'file': rec['file'], 'seconds': 1.0}]
        group = []
        for entry in entries:
            filename = entry['file']
            path = src / filename
            if (Path(filename).name != filename or path.is_symlink()
                    or path.suffix.upper() not in SUPPORTED_RAW_EXTS or not path.is_file()):
                raise ValueError(f"缺少当前组内完整 RAW 原片：{filename}")
            sec = float(entry['seconds'])
            if not math.isfinite(sec) or sec <= 0:
                raise ValueError(f"曝光秒数无效：{filename}")
            group.append((path, sec))
        pos = np.asarray(rec['pos'], dtype=float)
        if pos.shape != (2,) or not np.isfinite(pos).all():
            raise ValueError("图块坐标无效。")
        groups.append(group)

    out = src / f'hdr-{make_stamp()}'
    out.mkdir()
    flat = load_flat_field(flat_field_path)
    size = None
    for idx, group in enumerate(groups, 1):
        frames = []
        for n, (path, sec) in enumerate(group, 1):
            notify(f'HDR 格 {idx}/{len(groups)} · 线性解码 {n}/{len(group)}：{path.name}')
            pic = decode_linear_frame(path, expected_size=size)
            if size is None:
                h, w = pic.shape[:2]
                size = (w, h)
                need = w * h * 12 * len(groups) + 250_000_000
                if shutil.disk_usage(out).free < need:
                    raise OSError("磁盘空间不足以保存 float32 HDR 图块。")
            frames.append((pic, sec))
        if len(frames) > 1:
            tile = merge_bracket_linear(frames, flat_field=flat)
        else:
            tile = apply_flat_field_float(frames[0][0].astype(np.float32) / 65535.0, flat)
        temp = out / f'tile_{idx:03d}.part'
        tif.imwrite(temp, tile, dtype='<f4', byteorder='<', photometric='rgb',
                    planarconfig='contig', compression=None, metadata=None)
        os.replace(temp, out / f'tile_{idx:03d}.tif')
        del frames, tile, pic
    assert size is not None
    write_tile_configuration(out, history, width_mm, *size)
    mosaic = stitch_tiff_folder(out, notify=notify)
    hdr_mosaic = out / 'mosaic_hdr_linear.tif'
    mosaic.rename(hdr_mosaic)
    if not export_pq:
        notify('32-bit HDR 线性母版拼接完成（当前启用 SDR 实测标定，已跳过未标定的经验 PQ PNG 导出）')
        return {
            'hdr_mosaic': str(hdr_mosaic),
            'xdr_png': '',
            'xdr_avif': '',
            'pq_skipped': True,
            'pq_skipped_reason': 'calibrated_sdr_active',
        }
    notify('32-bit HDR 拼接完成，正在输出 Rec.2020 PQ…')
    exported = export_xdr_pq_png(
        hdr_mosaic,
        peak_nits=peak_nits,
        preset_id=preset_id,
        scanner_profile=scanner_profile,
        flip_horizontal=flip_horizontal,
        locked_dmin=locked_dmin,
        exposure_ev=exposure_ev, warmth=warmth, tint=tint, auto_crop=auto_crop,
        neutralize_highlights=neutralize_highlights,
        locked_recipe=locked_recipe,
        spectral_prior_matrix=spectral_prior_matrix,
        spectral_prior_meta=spectral_prior_meta,
        capture_binding=capture_binding,
    )
    if exported.get('avif_error'):
        notify(f"PNG 已完成；可选 AVIF 失败：{exported['avif_error']}")
    return {
        'hdr_mosaic': str(hdr_mosaic),
        'xdr_png': exported['xdr_png'],
        'xdr_avif': exported['xdr_avif'],
        'xdr_recipe': exported.get('recipe_path', ''),
        'pq_skipped': False,
    }
