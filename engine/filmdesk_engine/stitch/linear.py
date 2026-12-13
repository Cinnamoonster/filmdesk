"""Native linear, unprofiled 16-bit sensor RGB conversion and trial stitching."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable

import cv2 as cv
import numpy as np
import rawpy
import tifffile

from ..config import SUPPORTED_RAW_EXTS
from .mosaic import stitch_tiff_folder


def build_flat_field(source_path: str | Path, output_path: str | Path | None = None) -> np.ndarray:
    """Measure each sensor channel independently in the unrotated linear frame."""
    src = Path(source_path).expanduser()
    if src.suffix.lower() in (".tif", ".tiff"):
        flat = tifffile.imread(src)
        if flat.ndim != 3 or flat.shape[2] != 3 or flat.dtype not in (np.uint16, np.float32):
            raise ValueError("平场 TIFF 必须是 16-bit 或 float32 线性 RGB。")
        if not np.isfinite(flat).all() or flat.min() < 0:
            raise ValueError("平场 TIFF 含无效亮度。")
    elif src.suffix.upper() in SUPPORTED_RAW_EXTS:
        flat = decode_linear_frame(src)
    else:
        raise ValueError("请使用空白灯板 RAW 或线性 TIFF。")

    # Area-average before the wide Gaussian so its cost stays bounded on camera RAWs.
    h, w = flat.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    small = cv.resize(flat, (sw, sh), interpolation=cv.INTER_AREA).astype(np.float32)
    smooth = cv.GaussianBlur(small, (0, 0), max(2.0, min(sh, sw) * 0.025))
    dy, dx = sh * 2 // 5, sw * 2 // 5
    center = np.median(smooth[dy:sh - dy, dx:sw - dx], axis=(0, 1))
    if not np.isfinite(center).all() or np.any(center <= 0):
        raise ValueError("平场中心过暗，请检查灯板和曝光。")
    gain = np.clip(center / np.maximum(smooth, center * 0.5), 0.5, 2.0)
    gain = cv.resize(gain, (w, h), interpolation=cv.INTER_LINEAR)
    np.clip(gain, 0.5, 2.0, out=gain)
    if output_path is not None:
        dst = Path(output_path)
        with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".flat-") as work:
            tmp = Path(work) / "flat_field.npy"
            np.save(tmp, gain, allow_pickle=False)
            os.replace(tmp, dst)
    return gain


def load_flat_field(path: str | Path | None) -> np.ndarray | None:
    """Ignore missing, corrupt or incompatible calibration files."""
    if not path or not Path(path).is_file() or Path(path).is_symlink():
        return None
    try:
        gain = np.load(path, allow_pickle=False, mmap_mode="r")
        if (isinstance(gain, np.ndarray) and gain.dtype == np.float32
                and gain.ndim == 3 and gain.shape[2] == 3 and gain.size
                and gain.min() >= 0.5 and gain.max() <= 2.0):
            return gain
    except (OSError, ValueError, EOFError):
        pass
    return None


def apply_flat_field_float(img: np.ndarray, flat_field: np.ndarray | None) -> np.ndarray:
    """Apply float32 flat-field gain in radiance space without uint16 saturation clipping."""
    arr = img.astype(np.float32, copy=False)
    if flat_field is None:
        return arr
    h, w = arr.shape[:2]
    gain = flat_field
    if gain.shape[:2] != (h, w):
        gain = cv.resize(gain, (w, h), interpolation=cv.INTER_LINEAR)
    out = np.maximum(arr * gain.astype(np.float32, copy=False), 0.0)
    return out.astype(np.float32, copy=False)


def decode_linear_frame(
    path: Path,
    expected_size: tuple[int, int] | None = None,
    flat_field: np.ndarray | None = None,
) -> np.ndarray:
    """Decode one full-resolution Bayer RAW into 16-bit linear RGB with unity channel gains."""
    with rawpy.imread(str(path)) as raw:
        if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
            raise ValueError(f"{path.name} 不是原尺寸 2×2 Bayer RAW，无法线性解码。")
        pix = raw.postprocess(
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            gamma=(1.0, 1.0),
            no_auto_bright=True,
            adjust_maximum_thr=0.0,
            use_camera_wb=False,
            use_auto_wb=False,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            user_flip=0,
            half_size=False,
        )

    h, w = pix.shape[:2]
    if pix.ndim != 3 or pix.shape[2] != 3 or pix.dtype != np.uint16:
        raise ValueError(f"{path.name} 解码输出格式异常：{pix.shape} {pix.dtype}")

    # Support 5D2 nominal crop (5616x3744) when decoder includes small sensor margins,
    # while remaining dynamic for any other camera resolution.
    if expected_size is not None:
        tw, th = expected_size
        if tw <= w <= tw + 96 and th <= h <= th + 96:
            x0, y0 = (w - tw) // 2, (h - th) // 2
            pix = pix[y0 : y0 + th, x0 : x0 + tw]
        else:
            raise ValueError(f"{path.name} 解码尺寸 {w}×{h} 与本组基准 {tw}×{th} 不一致。")
    elif 5616 <= w <= 5680 and 3744 <= h <= 3808:
        x0, y0 = (w - 5616) // 2, (h - 3744) // 2
        pix = pix[y0 : y0 + 3744, x0 : x0 + 5616]

    if flat_field is not None:
        h, w = pix.shape[:2]
        if flat_field.shape[:2] != (h, w):
            flat_field = cv.resize(flat_field, (w, h), interpolation=cv.INTER_LINEAR)
        return cv.multiply(pix, flat_field, dtype=cv.CV_16U)

    return np.ascontiguousarray(pix)


def process_linear_stitch(
    folder: str | Path,
    notify: Callable[[str], None] = print,
    flat_field_path: str | Path | None = None,
) -> Path:
    """Decode all RAW tiles in a completed session to linear 16-bit TIFF and stitch them."""
    src = Path(folder).expanduser().resolve()
    history = json.loads((src / "shots.json").read_text(encoding="utf-8"))
    plan = json.loads((src / "plan.json").read_text(encoding="utf-8"))
    pts = plan.get("points", [])
    scan_mode = plan.get("scan_mode", "grid")

    if not (2 <= len(history) <= 120):
        raise ValueError("拼接需要 2–120 张已拍摄原片。")
    if scan_mode != "free" and len(history) != len(pts):
        raise ValueError("请先确认固定网格组已经全部拍完。")

    stems = [f"tile_{k + 1:03d}" for k in range(len(history))]
    raw_files: list[Path] = []
    for rec, stem in zip(history, stems):
        fname = rec["file"]
        f = src / fname
        if Path(fname).stem != stem or f.suffix.upper() not in SUPPORTED_RAW_EXTS:
            raise ValueError(f"仅支持对 RAW 原片执行线性试拼，检测到非 RAW 文件：{fname}")
        if not f.is_file() or f.is_symlink():
            raise ValueError(f"缺少完整的实拍原片：{fname}")
        if rec.get("after") not in ("预览一致", "OK"):
            notify(f"提示：{fname} 在拍后复核中标记为「{rec.get('after')}」，请重点检查接缝。")
        raw_files.append(f)

    cfg = src / "TileConfiguration.txt"
    rows = re.findall(r"^(tile_\d{3})\.tif\s*;", cfg.read_text(encoding="utf-8"), re.M)
    if rows != stems:
        raise ValueError("TileConfiguration.txt 坐标行与拍摄记录未一一对应。")

    # Calibrated tiles must never be reused after switching or clearing a master.
    flat = load_flat_field(flat_field_path)
    reusable_dir: Path | None = None
    for cand in sorted(src.glob("linear-*"), reverse=True):
        if flat is not None or cand.name.startswith("linear-flat-"):
            continue
        if not cand.is_dir() or (cand / "mosaic.tif").exists():
            continue
        if all((cand / f"{stem}.tif").is_file() for stem in stems):
            reusable_dir = cand
            break

    if reusable_dir is not None:
        notify(f"复用已有线性缓存目录 {reusable_dir.name}，跳过重复 RAW 解码…")
        out = reusable_dir
        # Refresh TileConfiguration.txt in case shots were updated
        with tifffile.TiffFile(out / f"{stems[0]}.tif") as f0:
            th, tw = f0.pages[0].shape[:2]
        px_per_mm = tw / float(plan["mm"])
        lines = [f"# FilmDesk Linear | unrotated {tw} by {th} pixels", "dim = 2", ""]
        for k, rec in enumerate(history):
            x_mm, y_mm = rec["pos"]
            lines.append(f"tile_{k + 1:03d}.tif; ; ({x_mm * px_per_mm:.2f}, {y_mm * px_per_mm:.2f})")
        (out / "TileConfiguration.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        notify(f"{out.name} · 正在配准与融合 16-bit 拼接图…")
        return stitch_tiff_folder(out, notify=notify)

    # Probe first frame to obtain dynamic target size & disk space requirement.
    notify("正在解析首张 RAW 尺寸与空间需求…")
    first_pic = decode_linear_frame(raw_files[0], flat_field=flat)
    th, tw = first_pic.shape[:2]
    need = tw * th * 6 * len(stems) + 250_000_000
    if shutil.disk_usage(src).free < need:
        raise OSError(f"中间 TIFF 与结果预计需要约 {need / 1e9:.1f} GB 可用空间，请先清理磁盘。")

    out = Path(tempfile.mkdtemp(prefix="linear-flat-" if flat is not None else "linear-", dir=src))
    # Rewrite TileConfiguration.txt in linear subfolder using exact decoded width so initial guesses match.
    px_per_mm = tw / float(plan["mm"])
    lines = [f"# FilmDesk Linear | unrotated {tw} by {th} pixels", "dim = 2", ""]
    for k, rec in enumerate(history):
        x_mm, y_mm = rec["pos"]
        lines.append(f"tile_{k + 1:03d}.tif; ; ({x_mm * px_per_mm:.2f}, {y_mm * px_per_mm:.2f})")
    (out / "TileConfiguration.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "README-LINEAR.txt").write_text(
        "未反相。相机原生空间，等增益 [1,1,1,1]，线性 16 位 RGB，无 ICC。\n"
        "普通看图软件打开偏暗属正常现象，仅用于检查接缝与无损进入后期流程。\n",
        encoding="utf-8",
    )

    for idx, (stem, raw_path) in enumerate(zip(stems, raw_files), 1):
        notify(f"{out.name} · 线性解码 {idx} / {len(stems)}")
        pic = first_pic if idx == 1 else decode_linear_frame(raw_path, expected_size=(tw, th), flat_field=flat)
        tmp = out / f"{stem}.part"
        tifffile.imwrite(tmp, pic, photometric="rgb", planarconfig="contig", metadata=None)
        os.replace(tmp, out / f"{stem}.tif")
        if idx == 1:
            first_pic = None  # release memory immediately
        del pic

    notify(f"{out.name} · 正在配准与融合 16-bit 拼接图…")
    return stitch_tiff_folder(out, notify=notify)
