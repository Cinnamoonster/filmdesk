"""Pure-NumPy CIE colorimetry, ISO/CIE 11664-6 CIEDE2000, and ColorChecker Classic 24 references.

References:
- M. R. Luo, G. Cui, & B. Rigg (2001), "The Development of the CIE 2000 Colour-Difference Formula:
  CIEDE2000", Color Research & Application, 26(5), 340-350.
- G. Sharma, W. Wu, & E. N. Dalal (2005), "The CIEDE2000 Color-Difference Formula: Implementation
  Notes, Supplementary Test Data, and Mathematical Observations", Color Research & Application,
  30(1), 21-30.
- IEC 61966-2-1 (sRGB D65 2-degree standard observer).
- ColorChecker Classic 24-patch D65 sRGB reference values (Macbeth / X-Rite / BabelColor).
"""
from __future__ import annotations

import numpy as np

# CIE D65 2-degree standard illuminant white point (Y = 1.0)
D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# IEC 61966-2-1 linear sRGB <-> CIE XYZ (D65)
_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

_XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=np.float64)

# Standard ColorChecker Classic 24 patches (row-major 4x6, D65 sRGB 8-bit nominal values)
# Source: Pascale / BabelColor & X-Rite post-Nov-2014 D65 sRGB reference dataset.
COLORCHECKER_PATCH_NAMES: tuple[str, ...] = (
    "Dark Skin",
    "Light Skin",
    "Blue Sky",
    "Foliage",
    "Blue Flower",
    "Bluish Green",
    "Orange",
    "Purplish Blue",
    "Moderate Red",
    "Purple",
    "Yellow Green",
    "Orange Yellow",
    "Blue",
    "Green",
    "Red",
    "Yellow",
    "Magenta",
    "Cyan",
    "White 9.5 (.05 D)",
    "Neutral 8 (.23 D)",
    "Neutral 6.5 (.44 D)",
    "Neutral 5 (.70 D)",
    "Neutral 3.5 (1.05 D)",
    "Black 2 (1.50 D)",
)

COLORCHECKER_SRGB_U8 = np.array([
    [115, 82, 68],
    [194, 150, 130],
    [98, 122, 157],
    [87, 108, 67],
    [133, 128, 177],
    [103, 189, 170],
    [214, 126, 44],
    [80, 91, 166],
    [193, 90, 99],
    [94, 60, 108],
    [157, 188, 64],
    [224, 163, 46],
    [56, 61, 150],
    [70, 148, 73],
    [175, 54, 60],
    [231, 199, 31],
    [187, 86, 149],
    [8, 133, 161],
    [243, 243, 242],
    [200, 200, 200],
    [160, 160, 160],
    [122, 122, 121],
    [85, 85, 85],
    [52, 52, 52],
], dtype=np.float64)

SKIN_PATCH_INDICES: tuple[int, ...] = (0, 1)
NEUTRAL_PATCH_INDICES: tuple[int, ...] = (18, 19, 20, 21, 22, 23)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] to linear light [0, 1] (IEC 61966-2-1)."""
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Convert linear light [0, 1] to sRGB [0, 1] (IEC 61966-2-1)."""
    c = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def srgb_linear_to_xyz(rgb_lin: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_lin, dtype=np.float64)
    return arr @ _SRGB_TO_XYZ.T


def xyz_to_srgb_linear(xyz: np.ndarray) -> np.ndarray:
    arr = np.asarray(xyz, dtype=np.float64)
    return arr @ _XYZ_TO_SRGB.T


def xyz_to_lab(xyz: np.ndarray, white_xyz: np.ndarray = D65_WHITE_XYZ) -> np.ndarray:
    """Convert CIE XYZ (Y in [0, 1]) to CIE 1976 L*a*b*."""
    arr = np.asarray(xyz, dtype=np.float64)
    ratio = np.maximum(arr / white_xyz, 0.0)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(ratio > eps, np.cbrt(ratio), (kappa * ratio + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def srgb_linear_to_lab(rgb_lin: np.ndarray) -> np.ndarray:
    return xyz_to_lab(srgb_linear_to_xyz(np.clip(rgb_lin, 0.0, 1.0)))


def colorchecker_reference_linear() -> np.ndarray:
    """Return (24, 3) linear sRGB reference values for ColorChecker Classic 24."""
    return srgb_to_linear(COLORCHECKER_SRGB_U8 / 255.0)


def colorchecker_reference_lab() -> np.ndarray:
    """Return (24, 3) D65 CIELAB reference values for ColorChecker Classic 24."""
    return srgb_linear_to_lab(colorchecker_reference_linear())


def ciede2000(
    lab1: np.ndarray,
    lab2: np.ndarray,
    *,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> np.ndarray:
    """Compute ISO/CIE 11664-6 CIEDE2000 color difference (Delta E 00).

    Accepts shapes (..., 3) and returns (...) float64 array.
    Verified against Sharma, Wu, & Dalal (2005) reference test pairs.
    """
    a1 = np.asarray(lab1, dtype=np.float64)
    a2 = np.asarray(lab2, dtype=np.float64)
    L1, aa1, bb1 = a1[..., 0], a1[..., 1], a1[..., 2]
    L2, aa2, bb2 = a2[..., 0], a2[..., 1], a2[..., 2]

    C1 = np.hypot(aa1, bb1)
    C2 = np.hypot(aa2, bb2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7.0)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + np.power(25.0, 7.0))))

    a1_p = (1.0 + G) * aa1
    a2_p = (1.0 + G) * aa2
    C1_p = np.hypot(a1_p, bb1)
    C2_p = np.hypot(a2_p, bb2)

    h1_p = np.degrees(np.arctan2(bb1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(bb2, a2_p)) % 360.0
    h1_p = np.where((a1_p == 0.0) & (bb1 == 0.0), 0.0, h1_p)
    h2_p = np.where((a2_p == 0.0) & (bb2 == 0.0), 0.0, h2_p)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    c_prod_zero = (C1_p * C2_p) == 0.0
    dh_diff = h2_p - h1_p
    dh_p = np.where(
        c_prod_zero,
        0.0,
        np.where(
            np.abs(dh_diff) <= 180.0,
            dh_diff,
            np.where(dh_diff > 180.0, dh_diff - 360.0, dh_diff + 360.0),
        ),
    )
    dH_p = 2.0 * np.sqrt(C1_p * C2_p) * np.sin(np.radians(dh_p * 0.5))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        c_prod_zero,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-np.square((h_bar_p - 275.0) / 25.0))
    C_bar_p7 = np.power(C_bar_p, 7.0)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + np.power(25.0, 7.0)))
    L_m50_sq = np.square(L_bar_p - 50.0)
    S_L = 1.0 + (0.015 * L_m50_sq) / np.sqrt(20.0 + L_m50_sq)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_p / (kL * S_L)
    term_C = dC_p / (kC * S_C)
    term_H = dH_p / (kH * S_H)
    return np.sqrt(np.maximum(0.0, term_L * term_L + term_C * term_C + term_H * term_H + R_T * term_C * term_H))
