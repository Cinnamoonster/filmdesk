"""Physics-based spectral unmixing prior generator from measured camera SSFs and CIE illuminants.

Uses real measured camera spectral sensitivity functions S_k(lambda) (52 cameras from
AcademySoftwareFoundation/rawtoaces-data, Apache-2.0) and CIE 015:2018 standard illuminant
spectral power distributions L(lambda) (from colour-science/colour, BSD-3-Clause) to numerically
integrate the Beer-Lambert transmission equation over 380-780 nm (5 nm step):

    I_k(c) = sum_lambda L(lambda) * S_k(lambda) * 10^{-(D_base(lambda) + c_C a_C + c_M a_M + c_Y a_Y)}

IMPORTANT SCIENTIFIC BOUNDARY:
Outputs from this module are explicitly tagged as `kind="theoretical_prior"` (generic C-41 dye
absorption basis combined with real camera SSF and standard illuminant SPD). They provide a
physically grounded starting matrix and white-LED vs narrowband-RGB crosstalk diagnostic, and
MUST NOT be confused with a measured real-film ColorChecker calibration (`measured_calib`).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=1)
def _load_camera_ssf_bundle() -> dict[str, Any]:
    return json.loads((_DATA_DIR / "camera_ssfs_380_780_5.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_illuminant_bundle() -> dict[str, Any]:
    return json.loads((_DATA_DIR / "illuminants_380_780_5.json").read_text(encoding="utf-8"))


def list_camera_ssfs() -> list[dict[str, str]]:
    """Return metadata for all bundled camera spectral sensitivity functions."""
    bundle = _load_camera_ssf_bundle()
    out = []
    for cid, entry in bundle["cameras"].items():
        out.append({
            "id": cid,
            "manufacturer": entry.get("manufacturer", ""),
            "model": entry.get("model", ""),
            "document_creator": entry.get("document_creator", ""),
            "license": entry.get("license", "Apache-2.0"),
        })
    return out


def list_illuminants() -> list[dict[str, str]]:
    """Return metadata for all bundled CIE 015:2018 standard illuminant SPDs."""
    bundle = _load_illuminant_bundle()
    return [{"id": k, "label": v["label"]} for k, v in bundle["illuminants"].items()]


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


_CAMERA_ALIASES: dict[str, str] = {
    "5d2": "Canon_EOS_5D_Mark_II",
    "eos5d2": "Canon_EOS_5D_Mark_II",
    "canon5d2": "Canon_EOS_5D_Mark_II",
    "canoneos5d2": "Canon_EOS_5D_Mark_II",
    "5dii": "Canon_EOS_5D_Mark_II",
    "5dmk2": "Canon_EOS_5D_Mark_II",
    "5dmkii": "Canon_EOS_5D_Mark_II",
    "canoneos5dmk2": "Canon_EOS_5D_Mark_II",
    "canoneos5dmkii": "Canon_EOS_5D_Mark_II",
    "5d3": "Canon_EOS_5D_Mark_III",
    "eos5d3": "Canon_EOS_5D_Mark_III",
    "canon5d3": "Canon_EOS_5D_Mark_III",
    "canoneos5d3": "Canon_EOS_5D_Mark_III",
    "5dmk3": "Canon_EOS_5D_Mark_III",
    "5dmkiii": "Canon_EOS_5D_Mark_III",
    "5d4": "Canon_EOS_5D_Mark_IV",
    "eos5d4": "Canon_EOS_5D_Mark_IV",
    "canon5d4": "Canon_EOS_5D_Mark_IV",
    "canoneos5d4": "Canon_EOS_5D_Mark_IV",
    "5dmk4": "Canon_EOS_5D_Mark_IV",
    "5dmkiv": "Canon_EOS_5D_Mark_IV",
    "canoneosr5markii": "Canon_EOS_R5m2",
    "canoneosr5ii": "Canon_EOS_R5m2",
    "canoneosr6markii": "Canon_EOS_R6m2",
    "canoneosr6ii": "Canon_EOS_R6m2",
    "sonya7iii": "Sony_ILCE-7M3",
    "sonya7m3": "Sony_ILCE-7M3",
    "sonya7iv": "Sony_ILCE-7M4",
    "sonya7m4": "Sony_ILCE-7M4",
    "sonya7rii": "Sony_ILCE-7RM2",
    "sonya7riii": "Sony_ILCE-7RM3",
    "sonya7riv": "Sony_ILCE-7RM4",
    "sonya7sii": "Sony_ILCE-7SM2",
    "sonya7siii": "Sony_ILCE-7SM3",
    "sonya7cii": "Sony_ILCE-7CM2",
    "sonya6400": "Sony_ILCE-6400",
    "sonya9": "Sony_ILCE-9",
}


def match_camera_ssf(query: str) -> str | None:
    """Strictly match a camera model string to a bundled SSF ID without false-positive substring hits.

    Avoids ambiguous prefix/substring fallbacks (e.g. 'Canon EOS R50' must NOT match 'Canon_EOS_R5',
    'Nikon D80' must NOT match 'Nikon_D800E', and 'Canon EOS 5D2' maps to 'Canon_EOS_5D_Mark_II'
    rather than original 'Canon_EOS_5D').
    """
    if not query or not query.strip():
        return None
    bundle = _load_camera_ssf_bundle()
    cameras = bundle["cameras"]
    if query in cameras:
        return query
    q = _norm_key(query)
    if not q:
        return None
    if q in _CAMERA_ALIASES and _CAMERA_ALIASES[q] in cameras:
        return _CAMERA_ALIASES[q]
    # Exact normalized match on id, manufacturer+model, or model
    for cid, entry in cameras.items():
        full = f"{entry.get('manufacturer', '')} {entry.get('model', '')}"
        if q in (_norm_key(cid), _norm_key(full), _norm_key(entry.get("model", ""))):
            return cid
    # Try stripping common corporate suffixes (e.g. "Canon Inc. EOS 5D Mark II")
    cleaned = re.sub(r"\b(inc|corp|corporation|co|ltd|imaging)\b", " ", query.lower())
    qc = _norm_key(cleaned)
    if qc and qc != q:
        if qc in _CAMERA_ALIASES and _CAMERA_ALIASES[qc] in cameras:
            return _CAMERA_ALIASES[qc]
        for cid, entry in cameras.items():
            full = f"{entry.get('manufacturer', '')} {entry.get('model', '')}"
            if qc in (_norm_key(cid), _norm_key(full), _norm_key(entry.get("model", ""))):
                return cid
    return None


def _generic_c41_dye_basis(wavelengths_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generic analytical C-41 dye absorption curves (C, M, Y) and orange base mask on 380-780 nm.

    Modeled as smooth Gaussian mixtures reflecting characteristic C-41 chromogenic dye peaks
    (Cyan ~655 nm with green/blue secondary absorption, Magenta ~545 nm with blue secondary
    absorption, Yellow ~442 nm) and an orange masking coupler base.
    """
    wl = wavelengths_nm.astype(np.float64)

    def gauss(mu: float, sigma: float) -> np.ndarray:
        return np.exp(-0.5 * np.square((wl - mu) / sigma))

    a_c = 1.00 * gauss(655.0, 44.0) + 0.16 * gauss(550.0, 40.0) + 0.08 * gauss(435.0, 32.0)
    a_m = 1.00 * gauss(545.0, 35.0) + 0.24 * gauss(435.0, 36.0) + 0.05 * gauss(635.0, 38.0)
    a_y = 1.00 * gauss(442.0, 35.0) + 0.12 * gauss(515.0, 30.0)

    # Normalize each dye peak to 1.0
    a_c /= float(a_c.max())
    a_m /= float(a_m.max())
    a_y /= float(a_y.max())

    # Characteristic C-41 orange-masking base density (higher absorption in blue & green)
    d_base = 0.08 + 0.62 * gauss(435.0, 48.0) + 0.28 * gauss(530.0, 45.0)
    return np.stack([a_c, a_m, a_y], axis=0), d_base


def compute_spectral_unmix_prior(
    camera_query: str,
    backlight_id: str = "LED-B5",
    *,
    method: str = "row_normalized",
    strength: float = 1.0,
) -> dict[str, Any]:
    """Compute a camera-and-backlight-specific theoretical 3x3 density unmixing matrix.

    Integrates L(lambda) * S_k(lambda) * 10^{-D(lambda)} over a 5x5x5 dye-concentration grid,
    fits the linear integral-to-analytical density inverse, and ensures row sums strictly equal
    1.0 so neutral densities (D_R == D_G == D_B) remain invariant.

    Args:
        method:
            - "row_normalized" (default): unconstrained least squares followed by row-sum
              normalization (better robustness under default damped strength 0.35).
            - "constrained_ls" (experimental): closed-form KKT least squares with M @ 1 = 1
              enforced directly during fitting.
        strength: Optional damping strength in [0, 1] used to also report `blended_rms_d`.
    """
    if method not in ("row_normalized", "constrained_ls"):
        raise ValueError(f"不支持的拟合方式：{method}（可选：row_normalized / constrained_ls）")
    cam_id = match_camera_ssf(camera_query)
    if cam_id is None:
        raise ValueError(f"未在内置 52 款相机光谱库中找到匹配机身：{camera_query}")

    cam_bundle = _load_camera_ssf_bundle()
    ill_bundle = _load_illuminant_bundle()
    if backlight_id not in ill_bundle["illuminants"]:
        opts = ", ".join(ill_bundle["illuminants"].keys())
        raise ValueError(f"不支持的标准光源：{backlight_id}（可选：{opts}）")

    wl = np.asarray(cam_bundle["wavelengths_nm"], dtype=np.float64)
    cam_entry = cam_bundle["cameras"][cam_id]
    ssf = np.maximum(np.asarray(cam_entry["rgb"], dtype=np.float64), 0.0)  # (81, 3)
    ill_entry = ill_bundle["illuminants"][backlight_id]
    spd = np.maximum(np.asarray(ill_entry["spd"], dtype=np.float64), 0.0)  # (81,)

    dyes, d_base = _generic_c41_dye_basis(wl)  # (3, 81), (81,)
    # Effective channel weighting through unexposed orange film base
    w_base = (spd[:, None] * ssf) * np.power(10.0, -d_base[:, None])  # (81, 3)
    base_rgb = np.sum(w_base, axis=0)
    if np.any(base_rgb <= 1e-12):
        raise ValueError(f"光源 {backlight_id} 与相机 {cam_id} 在某通道无有效光谱重叠。")

    # 5x5x5 physical dye concentration grid (excluding all-zero base point for fitting)
    levels = np.array([0.0, 0.45, 0.90, 1.35, 1.80], dtype=np.float64)
    grid = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1).reshape(-1, 3)
    non_zero = np.any(grid > 0.0, axis=1)
    c_mat = grid[non_zero]  # (124, 3)

    # Integral transmission for each concentration triple
    d_dyes = c_mat @ dyes  # (124, 81)
    trans = np.power(10.0, -d_dyes)  # (124, 81)
    obs_rgb = trans @ w_base  # (124, 3)
    dens_obs = -np.log10(np.clip(obs_rgb / base_rgb[None, :], 1e-8, 2.0))  # (124, 3)

    # Unconstrained least squares: dens_obs @ M^T ≈ c_mat (no intercept, since D=0 => c=0)
    m_t_ls, _, _, _ = np.linalg.lstsq(dens_obs, c_mat, rcond=None)
    raw_ls_rms = float(np.sqrt(np.mean(np.square(dens_obs @ m_t_ls - c_mat))))

    if method == "constrained_ls":
        # Exact KKT solution for min ||D w - c||^2 s.t. 1^T w = 1 per dye column
        gram = dens_obs.T @ dens_obs
        ones = np.ones((3, 1), dtype=np.float64)
        g_inv_ones = np.linalg.solve(gram, ones)  # (3, 1)
        denom = float((ones.T @ g_inv_ones)[0, 0])
        col_sums = np.sum(m_t_ls, axis=0, keepdims=True)  # (1, 3)
        m_t = m_t_ls + g_inv_ones @ ((1.0 - col_sums) / denom)
        mat = m_t.T.copy()
    else:
        # Row-normalize M so neutral density vector [1, 1, 1] maps strictly to [1, 1, 1]
        mat = m_t_ls.T.copy()
        row_sums = np.sum(mat, axis=1, keepdims=True)
        mat = mat / np.where(np.abs(row_sums) > 1e-9, row_sums, 1.0)

    returned_rms = float(np.sqrt(np.mean(np.square(dens_obs @ mat.T - c_mat))))
    alpha = float(np.clip(float(strength), 0.0, 1.0))
    blended_arr = np.asarray(blend_unmix_matrix(mat, alpha), dtype=np.float64)
    blended_rms = float(np.sqrt(np.mean(np.square(dens_obs @ blended_arr.T - c_mat))))

    off_diag = mat - np.diag(np.diag(mat))
    off_diag_energy = float(np.linalg.norm(off_diag, ord="fro"))

    return {
        "kind": "theoretical_prior",
        "calibrated_on_real_film": False,
        "fit_method": method,
        "camera_id": cam_id,
        "camera_label": f"{cam_entry.get('manufacturer', '')} {cam_entry.get('model', '')}".strip(),
        "camera_source": f"{cam_bundle['source']} ({cam_entry.get('document_creator', '')}, {cam_entry.get('license', 'Apache-2.0')})",
        "backlight_id": backlight_id,
        "backlight_label": ill_entry["label"],
        "backlight_source": f"{ill_bundle['source']} ({ill_bundle['license']})",
        "dye_model": "generic_c41_gaussian_basis",
        "density_matrix": [[round(float(v), 5) for v in row] for row in mat.tolist()],
        "row_sums": [round(float(x), 6) for x in np.sum(mat, axis=1).tolist()],
        "off_diagonal_energy": round(off_diag_energy, 5),
        "raw_ls_rms_d": round(raw_ls_rms, 5),
        "nonlinearity_rms_d": round(returned_rms, 5),
        "blended_strength": round(alpha, 4),
        "blended_rms_d": round(blended_rms, 5),
    }


def blend_unmix_matrix(
    matrix: list[list[float]] | np.ndarray,
    strength: float,
) -> list[list[float]]:
    """Damp a theoretical 3x3 unmixing matrix toward identity while keeping row sums strictly 1.0."""
    alpha = float(np.clip(float(strength), 0.0, 1.0))
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError("光谱先验矩阵必须为 3×3 有限数值。")
    blended = np.eye(3, dtype=np.float64) + alpha * (m - np.eye(3, dtype=np.float64))
    row_sums = np.sum(blended, axis=1, keepdims=True)
    blended = blended / np.where(np.abs(row_sums) > 1e-9, row_sums, 1.0)
    return [[round(float(v), 6) for v in row] for row in blended.tolist()]


def compute_optical_diagnostics(
    camera_query: str | None,
    backlight_id: str = "LED-B5",
) -> dict[str, Any]:
    """Estimate theoretical unexposed orange-mask R:G:B ratios and separated blue-channel EV metrics."""
    ill_bundle = _load_illuminant_bundle()
    if backlight_id not in ill_bundle["illuminants"]:
        backlight_id = "LED-B5"
    ill_entry = ill_bundle["illuminants"][backlight_id]
    cam_id = match_camera_ssf(camera_query or "")
    if cam_id is None:
        return {
            "matched_camera_id": "",
            "camera_label": "",
            "backlight_id": backlight_id,
            "backlight_label": ill_entry["label"],
            "base_rgb_ratio": None,
            "blue_vs_red_ev": None,
            "blue_vs_max_channel_ev": None,
            "base_blue_transmission_loss_ev": None,
            "blue_loss_ev": None,
            "advice": "当前机身尚未命中内置 52 款相机光谱库，可手动选择相近传感器型号或继续使用默认密度引擎。",
        }

    cam_bundle = _load_camera_ssf_bundle()
    wl = np.asarray(cam_bundle["wavelengths_nm"], dtype=np.float64)
    cam_entry = cam_bundle["cameras"][cam_id]
    ssf = np.maximum(np.asarray(cam_entry["rgb"], dtype=np.float64), 0.0)
    spd = np.maximum(np.asarray(ill_entry["spd"], dtype=np.float64), 0.0)
    _, d_base = _generic_c41_dye_basis(wl)
    empty_rgb = np.sum(spd[:, None] * ssf, axis=0)
    base_rgb = np.sum((spd[:, None] * ssf) * np.power(10.0, -d_base[:, None]), axis=0)

    r_val = max(float(base_rgb[0]), 1e-12)
    b_val = max(float(base_rgb[2]), 1e-12)
    max_val = max(float(np.max(base_rgb)), 1e-12)
    empty_b = max(float(empty_rgb[2]), 1e-12)

    ratio = [round(float(base_rgb[c] / r_val), 4) for c in range(3)]
    blue_vs_red_ev = float(np.log2(r_val / b_val))
    blue_vs_max_ev = float(np.log2(max_val / b_val))
    base_blue_loss_ev = float(np.log2(empty_b / b_val))

    if blue_vs_max_ev >= 2.2:
        advice = (
            f"当前标准光源 {backlight_id} 偏暖：穿片蓝通道相对最强通道低 {blue_vs_max_ev:.2f} EV"
            f"（相对空灯板蓝光透射损失 {base_blue_loss_ev:.2f} EV），暗部易噪；"
            "建议改用日光色温白光灯板或开启 HDR 3 档包围，实际翻拍请以同曝光未削波 RAW 通道余量为准。"
        )
    else:
        advice = (
            f"理论估算（通用片基）：相对空灯板蓝光损失 {base_blue_loss_ev:.2f} EV，"
            f"穿片红/蓝比 {blue_vs_red_ev:.2f} EV，最强通道/蓝比 {blue_vs_max_ev:.2f} EV；"
            "实际曝光请以同曝光未削波实拍 RAW 的 Bayer 通道余量为准。"
        )

    return {
        "matched_camera_id": cam_id,
        "camera_label": f"{cam_entry.get('manufacturer', '')} {cam_entry.get('model', '')}".strip(),
        "backlight_id": backlight_id,
        "backlight_label": ill_entry["label"],
        "base_rgb_ratio": ratio,
        "blue_vs_red_ev": round(blue_vs_red_ev, 3),
        "blue_vs_max_channel_ev": round(blue_vs_max_ev, 3),
        "base_blue_transmission_loss_ev": round(base_blue_loss_ev, 3),
        "blue_loss_ev": round(base_blue_loss_ev, 3),
        "advice": advice,
    }
