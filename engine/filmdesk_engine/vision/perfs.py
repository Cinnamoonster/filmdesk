"""135 film perforation scale calibration and Bayer RAW per-channel exposure diagnostics."""
from __future__ import annotations

import math
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _chains(mask: np.ndarray):
    """Find nearly identical complete perforations aligned along a common horizontal axis."""
    h, w = mask.shape
    pts = []
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if x < 2 or y < 2 or x + bw > w - 2 or y + bh > h - 2:
            continue
        if not (max(7, 0.018 * w) <= bw <= 0.25 * w and bh >= 9):
            continue
        (cx, cy), (a, b), _ = cv2.minAreaRect(c)
        a, b = sorted((a, b))
        if a < 6 or bh < bw or not (0.54 <= a / b <= 0.84):
            continue
        if cv2.contourArea(c) < 0.79 * a * b:
            continue
        pts.append((cx, cy, a + 1, b + 1))

    if not 3 <= len(pts) <= 100:
        return
    pts.sort()

    for idx, first in enumerate(pts[:-2]):
        x0, y0, w0, h0 = first
        for j in range(idx + 1, len(pts) - 1):
            x1, y1, w1, h1 = pts[j]
            dx, dy = x1 - x0, y1 - y0
            if dx > 3.2 * w0:
                break
            if dx < 1.8 * w0 or abs(dy) > 0.29 * dx:
                continue
            pitch_px = math.hypot(dx, dy)

            def similar(pt) -> bool:
                return (
                    0.337 <= pt[2] / pitch_px <= 0.49
                    and 0.506 <= pt[3] / pitch_px <= 0.68
                    and abs(pt[2] - w0) <= max(2.0, 0.09 * w0)
                    and abs(pt[3] - h0) <= max(2.0, 0.09 * h0)
                )

            if not (similar(first) and similar(pts[j])):
                continue

            chain = [first, pts[j]]
            for nxt in pts[j + 1 :]:
                u, v = chain[-1][:2]
                tol = max(0.035 * pitch_px, 1.8)
                if nxt[0] > u + dx + tol:
                    break
                if similar(nxt) and math.hypot(nxt[0] - u - dx, nxt[1] - v - dy) <= tol:
                    chain.append(nxt)
            if len(chain) < 3:
                continue

            loc = np.array(chain)[:, :2]
            t = np.arange(len(chain)) - (len(chain) - 1) / 2.0
            d = (t @ loc) / (t @ t)
            fitted = loc.mean(axis=0) + t[:, None] * d
            err = float(np.linalg.norm(loc - fitted, axis=1).max())
            if err <= max(1.1, 0.013 * pitch_px):
                yield loc, float(err / pitch_px)


def detect_perforations(
    gray: np.ndarray,
    pitch: float = 4.75,
    sensor_width_mm: float = 36.0,
) -> dict[str, Any] | None:
    """Estimate horizontal FOV width (mm) and optical magnification from >=3 complete holes."""
    pitch = float(pitch)
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("齿孔节距必须为正数")
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        return None
    h, w = gray.shape
    if w < 64 or h < 32:
        return None

    work = gray
    if w > 1440:
        work = cv2.resize(gray, (1440, round(h * 1440 / w)), interpolation=cv2.INTER_AREA)
    H, W = work.shape
    reduced = work[:: max(1, H // 240), :: max(1, W // 360)]
    lo, hi = np.percentile(reduced, (4, 99.7))
    if hi - lo < 7:
        return None

    im = cv2.GaussianBlur(work, (5, 5), 1.1)
    levels = {int(round(hi - q * (hi - lo))) for q in (0.022, 0.05, 0.105, 0.2, 0.34, 0.51)}
    levels.add(int(cv2.threshold(im, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]))

    solutions = []
    for level in sorted(levels):
        mask = cv2.threshold(im, level, 255, cv2.THRESH_BINARY)[1]
        for loc, err in _chains(mask):
            solutions.append((loc, err, level))
    if not solutions:
        return None

    best = None
    for a, err, _ in solutions:
        tol = max(1.5, 0.02 * (a[1, 0] - a[0, 0]))
        peers = [x for x, _, _ in solutions if x.shape == a.shape and np.max(np.abs(a - x)) < tol]
        rank = (len(a), len(peers), -err)
        if len(peers) >= 2 and (best is None or rank > best[0]):
            best = (rank, np.median(np.stack(peers), axis=0))
    if best is None:
        return None

    loc = (best[1] + 0.5) * (w / W, h / H) - 0.5
    t = np.arange(len(loc)) - (len(loc) - 1) / 2.0
    du, dv = (t @ loc) / (t @ t)
    px_pitch = math.hypot(du, dv)
    width_mm = w * pitch / px_pitch
    return {
        "centers": loc.tolist(),
        "px_pitch": float(px_pitch),
        "tilt": math.degrees(math.atan2(dv, du)),
        "width_mm": float(width_mm),
        "mag": float(sensor_width_mm / width_mm),
    }


def read_raw_exif_exposure(raw_path: str | Path) -> dict[str, Any]:
    """Read hardware ExposureTime (tag 33434) & ISO (tag 34855) directly from TIFF/CR2 EXIF header."""
    try:
        data = Path(raw_path).read_bytes()[:65536]
        if len(data) < 16 or data[:2] not in (b"II", b"MM"):
            return {}
        endian = "<" if data[:2] == b"II" else ">"
        ifd0_off = struct.unpack_from(endian + "I", data, 4)[0]
        if ifd0_off + 2 > len(data):
            return {}

        def _read_ifd(off: int) -> dict[int, tuple[int, int, int, int]]:
            if off + 2 > len(data):
                return {}
            cnt = struct.unpack_from(endian + "H", data, off)[0]
            tags: dict[int, tuple[int, int, int, int]] = {}
            for i in range(min(cnt, 256)):
                e = off + 2 + i * 12
                if e + 12 > len(data):
                    break
                tag, typ, count, val_off = struct.unpack_from(endian + "HHII", data, e)
                tags[tag] = (typ, count, val_off, e + 8)
            return tags

        ifd0 = _read_ifd(ifd0_off)
        exif_off = ifd0.get(34665, (0, 0, 0, 0))[2]
        if not exif_off:
            return {}
        exif = _read_ifd(exif_off)
        out: dict[str, Any] = {}
        if 33434 in exif:  # ExposureTime (RATIONAL)
            ro = exif[33434][2]
            if ro + 8 <= len(data):
                num, den = struct.unpack_from(endian + "II", data, ro)
                if num > 0 and den > 0:
                    sec = num / den
                    out["exif_exposure_sec"] = round(sec, 6)
                    if sec < 0.29 and num == 1:
                        out["exif_shutter"] = f"1/{den}"
                    elif sec < 0.29:
                        out["exif_shutter"] = f"1/{round(1.0 / sec)}"
                    else:
                        out["exif_shutter"] = f"{round(sec, 2):g}"
        if 34855 in exif:  # ISOSpeedRatings (SHORT/LONG)
            typ, _cnt, _voff, inline_off = exif[34855]
            if inline_off + 4 <= len(data):
                iso = struct.unpack_from(endian + ("H" if typ == 3 else "I"), data, inline_off)[0]
                if iso > 0:
                    out["exif_iso"] = int(iso)
        return out
    except Exception:
        return {}


def raw_channel_stats(
    path: str | Path,
    pitch: float = 4.75,
    sensor_width_mm: float = 36.0,
) -> dict[str, Any]:
    """Inspect a full-resolution Bayer RAW frame without demosaicing or auto brightness."""
    import rawpy

    with rawpy.imread(str(path)) as raw:
        image = raw.raw_image_visible
        pattern = raw.raw_pattern
        if image is None or pattern is None or pattern.shape != (2, 2):
            raise ValueError("需原尺寸 Bayer RAW，不能使用 sRAW、JPEG 或非 2×2 CFA 布局")
        h, w = image.shape
        desc = bytes(raw.color_desc).decode("ascii")
        black = raw.black_level_per_channel
        levels = raw.camera_white_level_per_channel
        color = raw.raw_colors_visible[:2, :2].copy()

        grouped = defaultdict(list)
        proxy = np.zeros((h // 2, w // 2), dtype=np.float32)
        for iy, ix in np.ndindex(2, 2):
            k = int(color[iy, ix])
            ch = desc[k]
            b = int(black[k])
            cam_wl = int(levels[k]) if (levels is not None and levels[k]) else 0
            raw_wl = int(raw.white_level) if raw.white_level else 0
            # Use the tighter real sensor saturation white_level (e.g. 5D2 clips at ~15600, not 16383)
            if cam_wl > b and raw_wl > b:
                v = min(cam_wl, raw_wl)
            else:
                v = raw_wl or cam_wl
            if v <= b:
                raise ValueError("RAW 黑白电平无效")
            plane = image[iy::2, ix::2]
            hist = np.bincount(plane.reshape(-1))
            grouped[ch].append((hist, b, v))
            proxy += (plane[: h // 2, : w // 2].astype(np.float32) - b) * (0.25 / (v - b))

        channels: dict[str, Any] = {}
        for ch, sets in grouped.items():
            total = near = clip = 0
            norm_hist = np.zeros(10001, dtype=np.int64)
            for hist, b, v in sets:
                total += int(hist.sum())
                near += int(hist[math.ceil(b + 0.98 * (v - b)) :].sum())
                clip += int(hist[v:].sum())
                idx = np.clip(np.rint((np.arange(len(hist)) - b) * 10000 / (v - b)), 0, 10000)
                np.add.at(norm_hist, idx.astype(np.int32), hist)

            def avg_level(index: int) -> float:
                return round(sum(z[index] for z in sets) / len(sets), 2)

            csum = norm_hist.cumsum()
            channels[ch] = {
                "near_pct": 100.0 * near / total,
                "clip_pct": 100.0 * clip / total,
                "p50": float(np.searchsorted(csum, 0.50 * total) / 100.0),
                "p92": float(np.searchsorted(csum, 0.92 * total) / 100.0),
                "p99": float(np.searchsorted(csum, 0.99 * total) / 100.0),
                "p999": float(np.searchsorted(csum, 0.999 * total) / 100.0),
                "black": avg_level(1),
                "white": avg_level(2),
            }

        proxy_w = min(w // 2, 1440)
        proxy_h = max(1, round(proxy_w * h / w))
        proxy = cv2.resize(proxy, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
        scale = max(float(np.percentile(proxy, 99.95)), 1e-5)
        holes = detect_perforations(
            np.clip(proxy * (250.0 / scale), 0.0, 255.0).astype(np.uint8),
            pitch=pitch,
            sensor_width_mm=sensor_width_mm,
        )
        if holes:
            sx, sy = w / proxy.shape[1], h / proxy.shape[0]
            holes["centers"] = [[(x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5] for x, y in holes["centers"]]
            holes["px_pitch"] *= sx

        max_p999 = max(ch["p999"] for ch in channels.values())
        max_clip = max(ch["clip_pct"] for ch in channels.values())
        if max_clip > 0.5:
            advice = f"严重过曝（最高通道削波 {max_clip:.2f}%），请至少缩短快门 -1.5 到 -2.5 EV 后复测！"
        elif max_p999 > 96.0:
            advice = f"偏亮接近饱和（P99.9 达 {max_p999:.1f}%），建议缩短快门 -0.7 到 -1.0 EV。"
        elif max_p999 < 55.0:
            advice = f"偏暗（P99.9 仅 {max_p999:.1f}%），可适当延长快门 +0.7 到 +1.0 EV 提升暗部信噪比。"
        else:
            advice = f"基准曝光健康（最高通道 P99.9 = {max_p999:.1f}%，削波 {max_clip:.3f}%），适合作为 0 EV 基准！"

        exif_info = read_raw_exif_exposure(path)
        return {
            "width": int(w),
            "height": int(h),
            "channels": channels,
            "near_threshold": 0.98,
            "exposure_advice": advice,
            "perfs": holes,
            **exif_info,
        }
