"""ColorChecker Classic 24-patch calibration, regularized density-to-exposure fitting, and CIEDE2000 evaluation.

Implements target-based film scanner characterization in logarithmic optical density space:
    linear sensor RGB I, measured blank film base B
      -> relative optical density D = -log10(I / B)
      -> design features Phi(D) (matrix3x3 affine or poly2 quadratic)
      -> log10 scene-referred linear sRGB Y = Phi(D) @ W
      -> linear sRGB positive = clip(10^Y, 0, 1)

References:
- R. S. Berns & M. J. Shyu (1994/1995), Colorimetric characterization of a desktop drum scanner.
- E. J. Giorgianni & T. E. Madden (2008), Digital Color Management: Encoding Solutions.
- ISO/CIE 11664-6 (CIEDE2000), Luo et al. (2001), Sharma et al. (2005).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import tifffile as tif

from .colorimetry import (
    COLORCHECKER_PATCH_NAMES,
    NEUTRAL_PATCH_INDICES,
    SKIN_PATCH_INDICES,
    ciede2000,
    load_colorchecker_reference,
    reference_from_profile_dict,
    srgb_linear_to_lab,
)

CALIB_SCHEMA_VERSION = 2
_RIDGE_GRID = (1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0)
_BUILTIN_REF_IDS = ("cc24_after2014", "cc24_before2014", "builtin_srgb_nominal_d65")


def apply_chart_orientation(
    img: np.ndarray,
    *,
    flip_horizontal: bool = False,
    rotation_deg: int = 0,
) -> np.ndarray:
    """Apply canonical clockwise rotation (0/90/180/270) followed by optional horizontal flip."""
    rot = int(rotation_deg) % 360
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"rotation_deg 仅支持 0 / 90 / 180 / 270，收到：{rotation_deg}")
    out = img
    if rot == 90:
        out = cv.rotate(out, cv.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv.rotate(out, cv.ROTATE_180)
    elif rot == 270:
        out = cv.rotate(out, cv.ROTATE_90_COUNTERCLOCKWISE)
    if flip_horizontal:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using chunked streaming."""
    h = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def profile_sha256(profile: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a calibration profile payload."""
    canonical = json.dumps(profile, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _read_linear_float32(path: str | Path) -> np.ndarray:
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"找不到线性 TIFF 文件：{src}")
    arr = tif.imread(src)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"{src.name} 不是三通道 RGB TIFF。")
    arr = arr[:, :, :3]
    if arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    elif arr.dtype in (np.float32, np.float64):
        out = arr.astype(np.float32)
    else:
        raise ValueError(f"不支持的 TIFF 数据类型：{arr.dtype}")
    if not np.isfinite(out).all():
        raise ValueError(f"{src.name} 含无效 NaN/Inf 像素。")
    return np.maximum(out, 0.0)


def parse_corners_str(spec: str) -> list[tuple[float, float]]:
    """Parse 'x0,y0;x1,y1;x2,y2;x3,y3' clockwise corners [TL, TR, BR, BL]."""
    parts = [p.strip() for p in spec.strip().split(";") if p.strip()]
    if len(parts) != 4:
        raise ValueError("角点坐标必须提供 4 个点，格式为 'x0,y0;x1,y1;x2,y2;x3,y3'（顺时针左上起）。")
    pts: list[tuple[float, float]] = []
    for part in parts:
        xy = [v.strip() for v in part.split(",")]
        if len(xy) != 2:
            raise ValueError(f"无效角点格式：{part}")
        pts.append((float(xy[0]), float(xy[1])))
    return pts


def sample_film_base_roi(
    tif_path: str | Path,
    box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Measure unexposed film-base linear RGB (median + std) from a blank frame or explicit ROI."""
    img = _read_linear_float32(tif_path)
    h, w = img.shape[:2]
    if box is not None:
        x0, y0, x1, y1 = box
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            raise ValueError("片基采样框过小或超出图像范围。")
        roi = img[y0:y1, x0:x1]
    else:
        roi = img[int(h * 0.20) : max(int(h * 0.20) + 1, int(h * 0.80)),
                  int(w * 0.20) : max(int(w * 0.20) + 1, int(w * 0.80))]
    flat = roi.reshape(-1, 3)
    valid = flat[flat.max(axis=1) > 1e-4]
    if len(valid) < 16:
        raise ValueError("空白片基区域过暗或无效，无法采样片基。")
    med = np.median(valid, axis=0).astype(np.float64)
    std = np.std(valid, axis=0).astype(np.float64)
    return {
        "dmin": [round(float(x), 6) for x in med.tolist()],
        "std": [round(float(x), 6) for x in std.tolist()],
        "pixels": int(len(valid)),
        "source": str(Path(tif_path).expanduser().resolve()),
    }


def _validate_chart_corners(pts: np.ndarray, img_w: int, img_h: int) -> None:
    """Reject degenerate, out-of-bounds, non-convex, or counter-clockwise chart quadrilaterals."""
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("corners 必须是 4×2 有限浮点坐标 [TL, TR, BR, BL]。")
    if np.any(pts[:, 0] < -1.0) or np.any(pts[:, 0] > img_w + 1.0) or np.any(pts[:, 1] < -1.0) or np.any(pts[:, 1] > img_h + 1.0):
        raise ValueError(f"色卡角点超出图像边界（图像尺寸 {img_w}×{img_h}）。")

    edges = np.roll(pts, -1, axis=0) - pts
    edge_lens = np.hypot(edges[:, 0], edges[:, 1])
    if float(edge_lens.min()) < 24.0:
        raise ValueError("色卡角点过近或重合（最短边长需 ≥ 24 px），无法可靠采样 24 个色块。")

    # Cross products of consecutive edges in image coordinates (y downwards):
    # strictly clockwise convex quad has all cross > 0.
    crosses = []
    for i in range(4):
        e1 = edges[i]
        e2 = edges[(i + 1) % 4]
        crosses.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    if not (all(c > 0.0 for c in crosses) or all(c < 0.0 for c in crosses)):
        raise ValueError("色卡四个角点未构成严格凸四边形，请按顺时针顺序标注（左上、右上、右下、左下）。")
    if all(c < 0.0 for c in crosses):
        raise ValueError("色卡四个角点顺序为逆时针，请按顺时针顺序标注（左上、右上、右下、左下）。")

    # Shoelace area check
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 0.005 * float(img_w * img_h):
        raise ValueError("色卡标定区域面积过小（低于画面 0.5%），请核对角点坐标。")


def validate_colorchecker_samples(medians: np.ndarray, stds: np.ndarray) -> None:
    """Validate that sampled 24 patches represent a real, properly oriented negative ColorChecker.

    Checks per-channel dynamic range across patches (rejects uniform blank orange frames),
    grey-ramp monotonicity (#19 White densest -> #24 Black clearest), intra-patch uniformity,
    and clipped/dead patch counts.
    """
    med = np.asarray(medians, dtype=np.float64)
    sd = np.asarray(stds, dtype=np.float64)
    if med.shape != (24, 3) or sd.shape != (24, 3):
        raise ValueError("采样结果尺寸必须为 24×3。")
    if not np.isfinite(med).all() or not np.isfinite(sd).all():
        raise ValueError("色块采样含无效 NaN/Inf 数值。")

    # 1. Per-channel cross-patch dynamic range (catches uniform orange film base where only R vs B differs)
    ch_names = ("R", "G", "B")
    for c in range(3):
        ch = med[:, c]
        span = float(np.ptp(ch))
        scale = max(float(np.max(ch)), 1e-4)
        if span < 5e-4 or span / scale < 0.02:
            raise ValueError(
                f"色卡校验失败：{ch_names[c]} 通道在 24 个色块间几乎无变化（跨度 {span:.5f}），"
                "疑似空白片基或纯色画面，请确认所选文件包含真实 ColorChecker 24 色卡。"
            )

    # 2. Clipped / dead patch ratio check
    clipped = int(np.sum(np.any(med >= 0.999, axis=1) | np.all(med <= 1e-5, axis=1)))
    if clipped > 12:
        raise ValueError(
            f"色卡校验失败：有 {clipped}/24 个色块处于削波或全黑状态，无法可靠拟合标定模型。"
        )

    # 3. Grey-ramp (#19 White .. #24 Black, indices 18..23) monotonicity on a negative:
    # White patch (#19) is densest (lowest transmission), Black patch (#24) is clearest (highest transmission).
    grey_lum = med[18:24].mean(axis=1)
    if grey_lum[5] <= grey_lum[0] * 1.15:
        raise ValueError(
            "色卡方向或内容校验失败：底行灰阶（#19 纯白 → #24 纯黑）透射亮度未呈负片递增趋势。"
            "请检查是否开启了正确的「水平镜像（药膜面朝上）」/ 旋转，或角点是否从左上 #1 深肤色起顺时针点选。"
        )
    inc_steps = sum(1 for i in range(5) if grey_lum[i + 1] >= grey_lum[i] * 0.995)
    if inc_steps < 4:
        raise ValueError(
            "色卡灰阶单调性校验失败（#19→#24 灰阶顺序异常），请检查四角定位框是否准确落入色块内部。"
        )

    # 4. Intra-patch uniformity (catches severe misalignment / non-chart textured photos)
    rel_std = sd / np.maximum(med, 1e-4)
    med_rel_std = float(np.median(rel_std))
    if med_rel_std > 0.35:
        raise ValueError(
            f"色块内部离散度过高（中位相对标准差 {med_rel_std:.2f} > 0.35），"
            "疑似采样框跨过边框或画面并非色卡，请重新核对四角位置。"
        )


def sample_colorchecker_patches(
    tif_path: str | Path,
    corners: list[tuple[float, float]] | np.ndarray,
    *,
    inner_margin: float = 0.25,
    flip_horizontal: bool = False,
    rotation_deg: int = 0,
    validate_chart: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 24 ColorChecker Classic patches (4 rows x 6 cols) via 4-corner perspective rectification.

    Validates convex clockwise quadrilateral geometry, bounds, minimum area, and real ColorChecker
    signal characteristics before returning patch medians and intra-patch stds.
    """
    if not (0.05 <= inner_margin <= 0.42):
        raise ValueError("inner_margin 必须在 [0.05, 0.42] 范围内。")
    pts = np.asarray(corners, dtype=np.float32)

    img = apply_chart_orientation(
        _read_linear_float32(tif_path),
        flip_horizontal=flip_horizontal,
        rotation_deg=rotation_deg,
    )
    h, w = img.shape[:2]
    _validate_chart_corners(pts, w, h)

    cell = 100
    out_w, out_h = 6 * cell, 4 * cell
    dst_pts = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    H = cv.getPerspectiveTransform(pts, dst_pts)
    warped = cv.warpPerspective(img, H, (out_w, out_h), flags=cv.INTER_LINEAR)

    m = max(2, int(round(cell * inner_margin)))
    medians = np.empty((24, 3), dtype=np.float64)
    stds = np.empty((24, 3), dtype=np.float64)
    idx = 0
    for r in range(4):
        for c in range(6):
            y0, y1 = r * cell + m, (r + 1) * cell - m
            x0, x1 = c * cell + m, (c + 1) * cell - m
            patch = warped[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
            medians[idx] = np.median(patch, axis=0)
            stds[idx] = np.std(patch, axis=0)
            idx += 1
    if validate_chart:
        validate_colorchecker_samples(medians, stds)
    elif float(np.max(medians) - np.min(medians)) < 1e-4:
        raise ValueError("采样到的 24 个色块几乎无亮度差异，请检查色卡角点或输入图像。")
    return medians, stds


def _density_from_linear(rgb: np.ndarray, dmin: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    base = np.maximum(np.asarray(dmin, dtype=np.float64), 1e-5)
    trans = np.clip(arr / base, 1e-5, 2.0)
    return -np.log10(trans)


def _design_matrix(dens: np.ndarray, model: str) -> np.ndarray:
    """Build regression features Phi(D) from optical density D (..., 3)."""
    r = dens[..., 0]
    g = dens[..., 1]
    b = dens[..., 2]
    ones = np.ones_like(r)
    if model == "matrix3x3":
        return np.stack([ones, r, g, b], axis=-1)
    if model == "poly2":
        return np.stack(
            [ones, r, g, b, r * r, g * g, b * b, r * g, r * b, g * b],
            axis=-1,
        )
    raise ValueError(f"不支持的标定模型：{model}（可选：matrix3x3 / poly2）")


def _fit_ridge(X: np.ndarray, Y: np.ndarray, ridge: float) -> np.ndarray:
    """Solve regularized least squares (intercept column 0 is unpenalized)."""
    p = X.shape[1]
    reg = np.eye(p, dtype=np.float64) * float(ridge)
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ Y)


def _predict_linear_unclipped(dens: np.ndarray, weights: np.ndarray, model: str) -> np.ndarray:
    """Predict unbounded float64 linear sRGB exposure before [0, 1] display clipping."""
    phi = _design_matrix(dens, model)
    log_lin = np.clip(phi @ weights, -5.0, 2.0)
    return np.power(10.0, log_lin)


def _predict_linear_from_weights(dens: np.ndarray, weights: np.ndarray, model: str) -> np.ndarray:
    return np.clip(_predict_linear_unclipped(dens, weights, model), 0.0, 1.0)


def _resolve_reference(
    reference: dict[str, Any] | str | Path | None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(reference, dict) and "ref_linear" in reference and "ref_lab_d65" in reference:
        return reference
    if reference is None and isinstance(profile, dict):
        restored = reference_from_profile_dict(profile.get("reference"))
        if restored is not None:
            return restored
    return load_colorchecker_reference(reference if not isinstance(reference, dict) else None)


def resolve_calibration_dmin(
    profile: dict[str, Any],
    current_roll_dmin: list[float] | tuple[float, float, float] | np.ndarray | None = None,
    *,
    ratio_spread_tol: float = 0.03,
) -> dict[str, Any]:
    """Resolve effective Dmin for calibrated rendering while distinguishing linear gain vs spectral shift.

    When `current_roll_dmin` is provided:
    - Computes per-channel ratios r_c = B_roll,c / B_calib,c and spread = max(r)/min(r) - 1.
    - If spread <= ratio_spread_tol (default 3%): confirms a pure linear digitization flux/gain
      change (e.g. lamp brightness or shutter scaling) and normalizes using `current_roll_dmin`
      so -log10(I/B) remains strictly invariant.
    - If spread > ratio_spread_tol: preserves `calibration_dmin` and emits an explicit warning
      because spectral/emulsion/processing shifts cannot be solved by scalar Dmin substitution.
    """
    calib_arr = np.asarray(profile["dmin"], dtype=np.float64)
    calib_list = [round(float(x), 6) for x in calib_arr.tolist()]
    if current_roll_dmin is None:
        return {
            "calibration_dmin": calib_list,
            "current_roll_dmin": None,
            "effective_dmin": calib_list,
            "dmin_policy": "calibration_default",
            "linear_gain_factor": 1.0,
            "channel_ratio_spread": 0.0,
            "warning": "",
        }
    roll_arr = np.asarray(current_roll_dmin, dtype=np.float64)
    if roll_arr.shape != (3,) or not np.isfinite(roll_arr).all() or np.any(roll_arr <= 1e-5):
        return {
            "calibration_dmin": calib_list,
            "current_roll_dmin": None,
            "effective_dmin": calib_list,
            "dmin_policy": "calibration_default",
            "linear_gain_factor": 1.0,
            "channel_ratio_spread": 0.0,
            "warning": "",
        }
    roll_list = [round(float(x), 6) for x in roll_arr.tolist()]
    ratios = roll_arr / np.maximum(calib_arr, 1e-6)
    gain_k = float(np.exp(np.mean(np.log(ratios))))
    spread = float(np.max(ratios) / np.min(ratios) - 1.0)
    if spread <= float(ratio_spread_tol):
        return {
            "calibration_dmin": calib_list,
            "current_roll_dmin": roll_list,
            "effective_dmin": roll_list,
            "dmin_policy": "linear_gain_normalized",
            "linear_gain_factor": round(gain_k, 6),
            "channel_ratio_spread": round(spread, 6),
            "warning": "",
        }
    return {
        "calibration_dmin": calib_list,
        "current_roll_dmin": roll_list,
        "effective_dmin": calib_list,
        "dmin_policy": "calibration_dmin_preserved_mismatch_warning",
        "linear_gain_factor": round(gain_k, 6),
        "channel_ratio_spread": round(spread, 6),
        "warning": (
            f"本卷实测片基与标定片基的 RGB 通道比差异达 {spread * 100:.1f}%（超过 {ratio_spread_tol * 100:.0f}% 纯线性增益容差），"
            "说明灯板光谱、胶卷批次或冲洗条件可能已偏移，无法仅靠替换片基消除；当前已保留原标定片基，请先用色卡验证或重新标定。"
        ),
    }


def fit_calibration_profile(
    patches_rgb: np.ndarray,
    dmin_rgb: list[float] | np.ndarray,
    *,
    model: str = "poly2",
    ridge: float | None = None,
    film_stock: str = "",
    camera_model: str = "",
    light_source: str = "",
    scene_illuminant: str = "",
    scan_backlight: str = "",
    notes: str = "",
    reference: dict[str, Any] | str | Path | None = None,
    capture_conditions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a regularized density-to-linear-sRGB calibration profile from 24 ColorChecker patches."""
    if model not in ("matrix3x3", "poly2"):
        raise ValueError(f"不支持的标定模型：{model}（可选：matrix3x3 / poly2）")
    obs = np.asarray(patches_rgb, dtype=np.float64)
    if obs.shape != (24, 3):
        raise ValueError(f"需要 24×3 色块读数，实际为 {obs.shape}。")
    dmin = np.asarray(dmin_rgb, dtype=np.float64)
    if dmin.shape != (3,) or np.any(dmin <= 1e-5):
        raise ValueError("dmin_rgb 必须为 3 个正数。")

    ref = _resolve_reference(reference)
    ref_lin = ref["ref_linear"]
    ref_lab = ref["ref_lab_d65"]
    Y = np.log10(np.clip(ref_lin, 1e-4, 1.0))
    dens = _density_from_linear(obs, dmin)
    X = _design_matrix(dens, model)
    min_rank = 4 if model == "matrix3x3" else 6
    rank = int(np.linalg.matrix_rank(X))
    if rank < min_rank:
        raise ValueError(
            f"色卡密度设计矩阵退化（有效秩 {rank} < {min_rank}），色块缺乏足够色彩与灰阶变化，无法拟合 {model} 模型。"
        )

    if ridge is not None:
        best_ridge = float(ridge)
        best_loocv = float("nan")
    else:
        best_ridge = _RIDGE_GRID[0]
        best_loocv = float("inf")
        n = len(X)
        for cand in _RIDGE_GRID:
            preds = np.empty((n, 3), dtype=np.float64)
            for i in range(n):
                mask = np.arange(n) != i
                w_cv = _fit_ridge(X[mask], Y[mask], cand)
                preds[i] = _predict_linear_from_weights(dens[i : i + 1], w_cv, model)[0]
            de_cv = float(np.mean(ciede2000(srgb_linear_to_lab(preds), ref_lab)))
            if de_cv < best_loocv:
                best_loocv = de_cv
                best_ridge = cand

    W = _fit_ridge(X, Y, best_ridge)
    backlight = scan_backlight or light_source
    ref_payload: dict[str, Any] = {
        "reference_id": ref["reference_id"],
        "reference_sha256": ref["reference_sha256"],
        "illuminant": ref["illuminant"],
        "adaptation_method": ref["adaptation_method"],
        "gamut_linear_floor": float(ref.get("gamut_linear_floor", 0.002)),
    }
    if ref["reference_id"] not in _BUILTIN_REF_IDS:
        ref_payload["source"] = str(ref.get("source") or "")
        ref_payload["ref_lab_d65"] = [[round(float(v), 6) for v in row] for row in ref_lab.tolist()]
        ref_payload["ref_linear"] = [[round(float(v), 6) for v in row] for row in ref_lin.tolist()]
        if "ref_lab_input" in ref:
            ref_payload["ref_lab_input"] = [
                [round(float(v), 6) for v in row] for row in np.asarray(ref["ref_lab_input"]).tolist()
            ]
    profile: dict[str, Any] = {
        "schema_version": CALIB_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "ridge": float(best_ridge),
        "loocv_mean_de00": round(best_loocv, 4) if np.isfinite(best_loocv) else None,
        "dmin": [round(float(x), 6) for x in dmin.tolist()],
        "weights": [[round(float(v), 8) for v in row] for row in W.tolist()],
        "train_patches_rgb": [[round(float(v), 6) for v in row] for row in obs.tolist()],
        "reference": ref_payload,
        "metadata": {
            "film_stock": film_stock,
            "camera_model": camera_model,
            "scene_illuminant": scene_illuminant,
            "scan_backlight": backlight,
            "light_source": backlight,
            "notes": notes,
        },
        "capture_conditions": capture_conditions or {},
    }
    train_eval = evaluate_calibration_patches(obs, profile, reference=ref)
    profile["train_metrics"] = {
        k: v for k, v in train_eval.items() if k != "per_patch"
    }
    return profile


def apply_calibration_profile(
    linear_strip: np.ndarray,
    profile: dict[str, Any],
    *,
    effective_dmin: list[float] | tuple[float, float, float] | np.ndarray | None = None,
) -> np.ndarray:
    """Apply a fitted calibration profile to a linear float32 negative RGB strip -> linear sRGB [0, 1]."""
    dmin = np.asarray(effective_dmin if effective_dmin is not None else profile["dmin"], dtype=np.float32)
    weights = np.asarray(profile["weights"], dtype=np.float32)
    model = str(profile["model"])
    trans = np.clip(linear_strip.astype(np.float32, copy=False) / np.maximum(dmin[None, None, :], 1e-5), 1e-5, 2.0)
    dens = -np.log10(trans)
    r, g, b = dens[..., 0], dens[..., 1], dens[..., 2]
    ones = np.ones_like(r)
    if model == "matrix3x3":
        phi = np.stack([ones, r, g, b], axis=-1)
    elif model == "poly2":
        phi = np.stack([ones, r, g, b, r * r, g * g, b * b, r * g, r * b, g * b], axis=-1)
    else:
        raise ValueError(f"不支持的标定模型：{model}")
    log_lin = np.clip(phi @ weights, -5.0, 1.0)
    return np.clip(np.power(10.0, log_lin), 0.0, 1.0).astype(np.float32, copy=False)


def _summarize_de00(de00: np.ndarray) -> dict[str, float]:
    return {
        "mean_de00": round(float(np.mean(de00)), 4),
        "median_de00": round(float(np.median(de00)), 4),
        "p95_de00": round(float(np.percentile(de00, 95)), 4),
        "max_de00": round(float(np.max(de00)), 4),
        "neutral_mean_de00": round(float(np.mean(de00[list(NEUTRAL_PATCH_INDICES)])), 4),
        "skin_mean_de00": round(float(np.mean(de00[list(SKIN_PATCH_INDICES)])), 4),
    }


def evaluate_calibration_patches(
    patches_rgb: np.ndarray,
    profile: dict[str, Any],
    *,
    exposure_ev_offset: float = 0.0,
    exposure_source: str = "recorded",
    reference: dict[str, Any] | str | Path | None = None,
    current_roll_dmin: list[float] | tuple[float, float, float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a calibration profile on 24 measured ColorChecker patches using CIEDE2000.

    When `reference` is omitted, restores the exact reference table stored in `profile["reference"]`.
    Reports both fixed-output raw metrics and pre-clip EV-normalized metrics (dividing unbounded
    predicted linear exposure by 2^exposure_ev_offset BEFORE [0, 1] display clipping) plus
    out-of-gamut patch count and Dmin resolution provenance.
    """
    obs = np.asarray(patches_rgb, dtype=np.float64)
    if obs.shape != (24, 3):
        raise ValueError(f"需要 24×3 色块读数，实际为 {obs.shape}。")
    dmin_res = resolve_calibration_dmin(profile, current_roll_dmin=current_roll_dmin)
    dmin = np.asarray(dmin_res["effective_dmin"], dtype=np.float64)
    weights = np.asarray(profile["weights"], dtype=np.float64)
    model = str(profile["model"])

    ref = _resolve_reference(reference, profile=profile)
    ref_lab = ref["ref_lab_d65"]

    dens = _density_from_linear(obs, dmin)
    pred_unclipped = _predict_linear_unclipped(dens, weights, model)
    out_of_gamut_patches = int(np.sum(np.any((pred_unclipped < 0.0) | (pred_unclipped > 1.0), axis=1)))

    pred_lin = np.clip(pred_unclipped, 0.0, 1.0)
    pred_lab = srgb_linear_to_lab(pred_lin)
    de00_raw = ciede2000(pred_lab, ref_lab)

    ev_scale = float(2.0 ** float(exposure_ev_offset))
    pred_norm_lin = np.clip(pred_unclipped / ev_scale, 0.0, 1.0)
    pred_norm_lab = srgb_linear_to_lab(pred_norm_lin)
    de00_norm = ciede2000(pred_norm_lab, ref_lab)

    per_patch = []
    for i, name in enumerate(COLORCHECKER_PATCH_NAMES):
        per_patch.append({
            "index": i + 1,
            "name": name,
            "de00": round(float(de00_raw[i]), 4),
            "ev_normalized_de00": round(float(de00_norm[i]), 4),
            "out_of_gamut": bool(np.any((pred_unclipped[i] < 0.0) | (pred_unclipped[i] > 1.0))),
            "pred_lab": [round(float(v), 2) for v in pred_lab[i].tolist()],
            "ref_lab": [round(float(v), 2) for v in ref_lab[i].tolist()],
        })

    return {
        **_summarize_de00(de00_raw),
        "out_of_gamut_patches": out_of_gamut_patches,
        "exposure_ev_offset": float(exposure_ev_offset),
        "exposure_source": str(exposure_source),
        "ev_normalized": _summarize_de00(de00_norm),
        "reference_id": ref["reference_id"],
        "reference_sha256": ref["reference_sha256"],
        "dmin_resolution": dmin_res,
        "per_patch": per_patch,
    }


def load_calibration_profile(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load and validate a .filmdesk_calib.json profile from path or dict."""
    if isinstance(source, dict):
        data = source
    else:
        p = Path(source).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"找不到标定配置文件：{p}")
        data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("标定配置文件格式无效。")
    model = data.get("model")
    if model not in ("matrix3x3", "poly2"):
        raise ValueError(f"标定配置包含未知模型：{model}")
    dmin = data.get("dmin")
    weights = data.get("weights")
    expected_rows = 4 if model == "matrix3x3" else 10
    if not isinstance(dmin, list) or len(dmin) != 3 or any(float(x) <= 1e-5 for x in dmin):
        raise ValueError("标定配置 dmin 无效。")
    if not isinstance(weights, list) or len(weights) != expected_rows or any(len(r) != 3 for r in weights):
        raise ValueError(f"标定配置权重尺寸应为 {expected_rows}×3。")
    return data


def save_calibration_profile(profile: dict[str, Any], path: str | Path) -> Path:
    dst = Path(path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=".calib-", suffix=".json", dir=dst.parent, delete=False,
    ) as tf:
        tmp = Path(tf.name)
        json.dump(profile, tf, ensure_ascii=False, indent=2)
    try:
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def format_calibration_report_md(
    profile: dict[str, Any],
    train_eval: dict[str, Any],
    val_eval: dict[str, Any] | None = None,
) -> str:
    meta = profile.get("metadata") or {}
    ref_meta = profile.get("reference") or {}
    scene_light = meta.get("scene_illuminant") or "unspecified"
    scan_light = meta.get("scan_backlight") or meta.get("light_source") or "unspecified"
    lines = [
        "# FilmDesk Calibration & CIEDE2000 Evaluation Report",
        "",
        f"- **Model**: `{profile['model']}` (ridge $\\lambda = {profile['ridge']}$, LOOCV mean $\\Delta E_{{00}} = {profile.get('loocv_mean_de00')}$)",
        f"- **Profile SHA-256**: `{profile_sha256(profile)[:16]}...`",
        f"- **Measured Film Base ($B_c$)**: `{profile['dmin']}`",
        f"- **Film Stock**: {meta.get('film_stock') or 'unspecified'}",
        f"- **Camera**: {meta.get('camera_model') or 'unspecified'}",
        f"- **Scene Illuminant (Chart Capture)**: {scene_light}",
        f"- **Scan Backlight (Digitization)**: {scan_light}",
        f"- **Reference Table**: `{ref_meta.get('reference_id', 'builtin_srgb_nominal_d65')}` (`{str(ref_meta.get('reference_sha256', ''))[:12]}`, adapt=`{ref_meta.get('adaptation_method', 'none')}`)",
        "",
        "## Summary Metrics (CIEDE2000 $\\Delta E_{00}$)",
        "",
        "| Split | Mean | Median | P95 | Max | Neutral 6 | Skin 2 | OOG Patches |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Train (fixed) | {train_eval['mean_de00']:.3f} | {train_eval['median_de00']:.3f} | {train_eval['p95_de00']:.3f} | {train_eval['max_de00']:.3f} | {train_eval['neutral_mean_de00']:.3f} | {train_eval['skin_mean_de00']:.3f} | {train_eval.get('out_of_gamut_patches', 0)} |",
    ]
    if val_eval is not None:
        lines.append(
            f"| Validation (fixed) | {val_eval['mean_de00']:.3f} | {val_eval['median_de00']:.3f} | {val_eval['p95_de00']:.3f} | {val_eval['max_de00']:.3f} | {val_eval['neutral_mean_de00']:.3f} | {val_eval['skin_mean_de00']:.3f} | {val_eval.get('out_of_gamut_patches', 0)} |"
        )
        ev_off = float(val_eval.get("exposure_ev_offset", 0.0))
        ev_norm = val_eval.get("ev_normalized")
        if ev_norm is not None and abs(ev_off) > 1e-6:
            lines.append(
                f"| Validation (pre-clip {ev_off:+.2f} EV norm) | {ev_norm['mean_de00']:.3f} | {ev_norm['median_de00']:.3f} | {ev_norm['p95_de00']:.3f} | {ev_norm['max_de00']:.3f} | {ev_norm['neutral_mean_de00']:.3f} | {ev_norm['skin_mean_de00']:.3f} | — |"
            )
    target_eval = val_eval if val_eval is not None else train_eval
    split_title = "Validation" if val_eval is not None else "Train"
    lines.extend([
        "",
        f"## Per-Patch Breakdown ({split_title})",
        "",
        "| # | Patch | $\\Delta E_{00}$ (fixed) | $\\Delta E_{00}$ (EV-norm) | Pred Lab | Ref Lab |",
        "| :---: | :--- | ---: | ---: | :--- | :--- |",
    ])
    for row in target_eval["per_patch"]:
        lines.append(
            f"| {row['index']} | {row['name']} | {row['de00']:.3f} | {row.get('ev_normalized_de00', row['de00']):.3f} | `{row['pred_lab']}` | `{row['ref_lab']}` |"
        )
    return "\n".join(lines) + "\n"
