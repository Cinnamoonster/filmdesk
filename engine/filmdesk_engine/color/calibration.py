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
    colorchecker_reference_lab,
    colorchecker_reference_linear,
    srgb_linear_to_lab,
)

CALIB_SCHEMA_VERSION = 1
_RIDGE_GRID = (1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0)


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


def sample_colorchecker_patches(
    tif_path: str | Path,
    corners: list[tuple[float, float]] | np.ndarray,
    *,
    inner_margin: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 24 ColorChecker Classic patches (4 rows x 6 cols) via 4-corner perspective rectification.

    Returns:
        patches_rgb: (24, 3) float64 median linear RGB per patch
        patches_std: (24, 3) float64 per-channel std within each patch
    """
    if not (0.05 <= inner_margin <= 0.42):
        raise ValueError("inner_margin 必须在 [0.05, 0.42] 范围内。")
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("corners 必须是 4×2 有限浮点坐标 [TL, TR, BR, BL]。")

    img = _read_linear_float32(tif_path)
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


def _predict_linear_from_weights(dens: np.ndarray, weights: np.ndarray, model: str) -> np.ndarray:
    phi = _design_matrix(dens, model)
    log_lin = phi @ weights
    return np.clip(np.power(10.0, np.clip(log_lin, -5.0, 1.0)), 0.0, 1.0)


def fit_calibration_profile(
    patches_rgb: np.ndarray,
    dmin_rgb: list[float] | np.ndarray,
    *,
    model: str = "poly2",
    ridge: float | None = None,
    film_stock: str = "",
    camera_model: str = "",
    light_source: str = "",
    notes: str = "",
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

    ref_lin = colorchecker_reference_linear()
    ref_lab = colorchecker_reference_lab()
    Y = np.log10(np.clip(ref_lin, 1e-4, 1.0))
    dens = _density_from_linear(obs, dmin)
    X = _design_matrix(dens, model)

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
    profile: dict[str, Any] = {
        "schema_version": CALIB_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "ridge": float(best_ridge),
        "loocv_mean_de00": round(best_loocv, 4) if np.isfinite(best_loocv) else None,
        "dmin": [round(float(x), 6) for x in dmin.tolist()],
        "weights": [[round(float(v), 8) for v in row] for row in W.tolist()],
        "metadata": {
            "film_stock": film_stock,
            "camera_model": camera_model,
            "light_source": light_source,
            "notes": notes,
        },
    }
    train_eval = evaluate_calibration_patches(obs, profile)
    profile["train_metrics"] = {
        k: v for k, v in train_eval.items() if k != "per_patch"
    }
    return profile


def apply_calibration_profile(
    linear_strip: np.ndarray,
    profile: dict[str, Any],
) -> np.ndarray:
    """Apply a fitted calibration profile to a linear float32 negative RGB strip -> linear sRGB [0, 1]."""
    dmin = np.asarray(profile["dmin"], dtype=np.float32)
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


def evaluate_calibration_patches(
    patches_rgb: np.ndarray,
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a calibration profile on 24 measured ColorChecker patches using CIEDE2000."""
    obs = np.asarray(patches_rgb, dtype=np.float64)
    if obs.shape != (24, 3):
        raise ValueError(f"需要 24×3 色块读数，实际为 {obs.shape}。")
    dmin = np.asarray(profile["dmin"], dtype=np.float64)
    weights = np.asarray(profile["weights"], dtype=np.float64)
    model = str(profile["model"])

    dens = _density_from_linear(obs, dmin)
    pred_lin = _predict_linear_from_weights(dens, weights, model)
    pred_lab = srgb_linear_to_lab(pred_lin)
    ref_lab = colorchecker_reference_lab()
    de00 = ciede2000(pred_lab, ref_lab)

    per_patch = []
    for i, name in enumerate(COLORCHECKER_PATCH_NAMES):
        per_patch.append({
            "index": i + 1,
            "name": name,
            "de00": round(float(de00[i]), 4),
            "pred_lab": [round(float(v), 2) for v in pred_lab[i].tolist()],
            "ref_lab": [round(float(v), 2) for v in ref_lab[i].tolist()],
        })

    return {
        "mean_de00": round(float(np.mean(de00)), 4),
        "median_de00": round(float(np.median(de00)), 4),
        "p95_de00": round(float(np.percentile(de00, 95)), 4),
        "max_de00": round(float(np.max(de00)), 4),
        "neutral_mean_de00": round(float(np.mean(de00[list(NEUTRAL_PATCH_INDICES)])), 4),
        "skin_mean_de00": round(float(np.mean(de00[list(SKIN_PATCH_INDICES)])), 4),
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
    lines = [
        "# FilmDesk Calibration & CIEDE2000 Evaluation Report",
        "",
        f"- **Model**: `{profile['model']}` (ridge $\\lambda = {profile['ridge']}$, LOOCV mean $\\Delta E_{{00}} = {profile.get('loocv_mean_de00')}$)",
        f"- **Measured Film Base ($B_c$)**: `{profile['dmin']}`",
        f"- **Film Stock**: {meta.get('film_stock') or 'unspecified'}",
        f"- **Camera / Light**: {meta.get('camera_model') or 'unspecified'} / {meta.get('light_source') or 'unspecified'}",
        "",
        "## Summary Metrics (CIEDE2000 $\\Delta E_{00}$)",
        "",
        "| Split | Mean | Median | P95 | Max | Neutral 6 | Skin 2 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Train | {train_eval['mean_de00']:.3f} | {train_eval['median_de00']:.3f} | {train_eval['p95_de00']:.3f} | {train_eval['max_de00']:.3f} | {train_eval['neutral_mean_de00']:.3f} | {train_eval['skin_mean_de00']:.3f} |",
    ]
    if val_eval is not None:
        lines.append(
            f"| Validation | {val_eval['mean_de00']:.3f} | {val_eval['median_de00']:.3f} | {val_eval['p95_de00']:.3f} | {val_eval['max_de00']:.3f} | {val_eval['neutral_mean_de00']:.3f} | {val_eval['skin_mean_de00']:.3f} |"
        )
    target_eval = val_eval if val_eval is not None else train_eval
    split_title = "Validation" if val_eval is not None else "Train"
    lines.extend([
        "",
        f"## Per-Patch Breakdown ({split_title})",
        "",
        "| # | Patch | $\\Delta E_{00}$ | Pred Lab | Ref Lab |",
        "| :---: | :--- | ---: | :--- | :--- |",
    ])
    for row in target_eval["per_patch"]:
        lines.append(
            f"| {row['index']} | {row['name']} | {row['de00']:.3f} | `{row['pred_lab']}` | `{row['ref_lab']}` |"
        )
    return "\n".join(lines) + "\n"
