"""High-precision uint16/float32 TIFF mosaic stitching with rigid alignment.

Reads UTF-8 Fiji 2D TileConfiguration.txt and single-page uncompressed contiguous
uint16 or float32 RGB TIFF tiles with consistent dimensions, dtype and ICC profile.
Supports both regular grids and hand-pushed free-scan layouts with natural in-plane
rotation (+/-5 deg):
  1. Pairwise multi-scale feature matching (SIFT + CLAHE + RANSAC rigid/similarity)
     with optional fine template verification on near-zero-rotation pairs.
  2. Global least-squares rotation solve (on the largest connected component or full graph)
     followed by global least-squares translation solve in the common upright frame.
  3. Low-memory 128-row streaming Lanczos4 affine warp + 15% feathered blending into
     a lossless RGB mosaic.tif in the input dtype (preserving ICC if present).
"""
from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable

import cv2 as cv
import numpy as np
import tifffile as tif


def _read_tiles(folder: Path):
    names: list[str] = []
    xy: list[tuple[float, float]] = []
    ims = []
    profile = None
    has_dim = False

    cfg = folder / "TileConfiguration.txt"
    if not cfg.is_file():
        raise ValueError("目录下缺少 TileConfiguration.txt 坐标文件。")

    for line in cfg.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if re.fullmatch(r"dim\s*=\s*2", s, re.I):
            has_dim = True
            continue
        m = re.fullmatch(r"([^/\\;:]+?\.tiff?)\s*;\s*;\s*\(\s*([^,]+),\s*([^,]+)\)", s, re.I)
        if not m:
            raise ValueError(f"无法识别二维坐标行：{s[:100]}")
        name = m[1]
        p = (folder / name).resolve()
        if p.parent != folder or not p.is_file() or name.lower() in names or name.lower() == "mosaic.tif":
            raise ValueError(f"{name} 缺失、名称重复或不在当前目录。")

        with tif.TiffFile(p) as f:
            page = f.pages[0]
            if (
                len(f.pages) != 1
                or page.dtype not in (np.dtype('uint16'), np.dtype('float32'))
                or len(page.shape) != 3
                or page.shape[-1] != 3
                or page.photometric != 2
                or page.compression != 1
                or page.planarconfig != 1
                or page.tags.valueof("Orientation", 1) != 1
            ):
                raise ValueError(f"{name} 请导出方向 1、单页交错 RGB、uint16 或 float32 无压缩 TIFF（无透明通道）。")
            if min(page.shape[:2]) < 256 or max(page.shape[:2]) > 14000:
                raise ValueError(f"{name} 单块宽高需在 256–14000 像素之间。")
            icc = page.tags.valueof(34675)
            if not ims:
                profile = icc
            elif page.shape != ims[0].shape or page.dtype != ims[0].dtype or icc != profile:
                raise ValueError(f"{name} 尺寸、dtype 或 ICC 与首张不同，请先统一显影导出。")
            if not page.is_memmappable:
                raise ValueError(f"{name} 无法直接内存映射，请关闭分块压缩并导出连续条带无压缩 TIFF。")

        ims.append(tif.memmap(p, mode="r"))
        names.append(name.lower())
        xy.append((float(m[2]), float(m[3])))

    if not has_dim or not (2 <= len(ims) <= 120) or not np.isfinite(xy).all() or np.max(np.abs(xy)) > 1e6:
        raise ValueError("请检查 dim = 2、坐标值与图块数量（2–120 张）。")
    return names, np.asarray(xy, dtype=np.float64), ims, profile


def _neighbors(xy: np.ndarray, wh: np.ndarray):
    """Build overlap adjacency pairs supporting both regular grids and arbitrary free-scan layouts."""
    n = len(xy)
    candidates: dict[int, list[tuple[float, int]]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            diff = np.abs(xy[j] - xy[i])
            frac = diff / wh
            if np.max(frac) < 0.03:
                # Nearly identical position; still allow connecting so it doesn't become an orphan
                ov = 1.0 - frac
            else:
                ov = 1.0 - frac
            if ov[0] >= 0.16 and ov[1] >= 0.16:
                area = float(ov[0] * ov[1])
                candidates[i].append((area, j))
                candidates[j].append((area, i))

    edges: set[tuple[int, int]] = set()
    for i in range(n):
        candidates[i].sort(key=lambda item: -item[0])
        for _area, j in candidates[i][:6]:
            a, b = (i, j) if i < j else (j, i)
            edges.add((a, b))
    return sorted(edges)


def _prepare_gray_u8(rgb_u16: np.ndarray, target_w: int = 1600) -> tuple[np.ndarray, float]:
    """Stretch linear uint16/float32 RGB for matching without changing source pixels."""
    is_float = rgb_u16.dtype.kind == 'f'
    native_dtype = '=f4' if is_float else '=u2'
    h, w = rgb_u16.shape[:2]
    scale = min(1.0, float(target_w) / float(w))
    if scale < 1.0:
        small = cv.resize(
            rgb_u16.astype(native_dtype, copy=False),
            (max(64, round(w * scale)), max(64, round(h * scale))),
            interpolation=cv.INTER_AREA,
        )
    else:
        small = rgb_u16.astype(native_dtype, copy=False)
    gray16 = cv.cvtColor(small, cv.COLOR_RGB2GRAY).astype(np.float32)
    if is_float:
        if not np.isfinite(gray16).all():
            raise ValueError("float32 图块包含 NaN 或无穷值。")
        gray16 = np.log1p(np.maximum(gray16, 0.0))
    # Robust percentile stretch handles dark linear RAWs cleanly
    lo, hi = np.percentile(gray16, (1.0, 99.5))
    denom = max(hi - lo, 1e-8 if is_float else 1.0)
    norm = np.clip((gray16 - lo) * (255.0 / denom), 0.0, 255.0).astype(np.uint8)
    clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(norm)
    return clahe, scale


def _extract_sift_features(gray_u8: np.ndarray):
    sift = cv.SIFT_create(nfeatures=4500, contrastThreshold=0.025, edgeThreshold=14)
    kps, desc = sift.detectAndCompute(gray_u8, None)
    if not kps or desc is None:
        return np.empty((0, 2), dtype=np.float32), None
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    return pts, desc


def _align_pair_rigid(
    feat_i: tuple[np.ndarray, np.ndarray | None],
    feat_j: tuple[np.ndarray, np.ndarray | None],
    scale: float,
    wh: np.ndarray,
    guess_xy: np.ndarray,
) -> tuple[float, np.ndarray, int, float] | None:
    """Estimate rigid transform mapping tile j pixels into tile i coordinates:
    p_i = R(dtheta) @ p_j + t_ij  (where p_i, p_j are in full-resolution pixel coords).

    Returns (dtheta_rad, t_ij_fullpx, inlier_count, reproj_err_fullpx) or None.
    """
    pts_i, desc_i = feat_i
    pts_j, desc_j = feat_j
    if desc_i is None or desc_j is None or len(desc_i) < 16 or len(desc_j) < 16:
        return None

    # FLANN or BF L2 matcher for SIFT
    matcher = cv.BFMatcher(cv.NORM_L2)
    knn = matcher.knnMatch(desc_j, desc_i, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.74 * n.distance:
            good.append(m)
    if len(good) < 12:
        return None

    src_j = pts_j[[m.queryIdx for m in good]] / scale
    dst_i = pts_i[[m.trainIdx for m in good]] / scale

    # Estimate similarity transform p_i = M @ [p_j, 1], then enforce near-unity scale
    M, mask = cv.estimateAffinePartial2D(
        src_j,
        dst_i,
        method=cv.RANSAC,
        ransacReprojThreshold=max(4.0, 2.2 / scale),
        maxIters=2500,
        confidence=0.995,
        refineIters=15,
    )
    if M is None or mask is None:
        return None

    inliers = mask.ravel() > 0
    count = int(inliers.sum())
    if count < 12:
        return None

    # Validate scale & rotation are physically plausible for hand-pushed film scanning
    est_scale = math.hypot(M[0, 0], M[1, 0])
    dtheta = math.atan2(M[1, 0], M[0, 0])
    if abs(est_scale - 1.0) > 0.035 or abs(math.degrees(dtheta)) > 8.0:
        return None

    # Re-fit pure rigid (scale=1.0) on inliers via Kabsch/SVD for zero cumulative scale drift
    pj = src_j[inliers]
    pi = dst_i[inliers]
    cj = pj.mean(axis=0)
    ci = pi.mean(axis=0)
    pj0 = pj - cj
    pi0 = pi - ci
    H = pj0.T @ pi0
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    dtheta_rigid = math.atan2(R[1, 0], R[0, 0])
    t_rigid = ci - R @ cj

    pred_i = (pj @ R.T) + t_rigid
    err_px = float(np.median(np.linalg.norm(pred_i - pi, axis=1)))
    if err_px > max(4.5, 2.5 / scale):
        return None

    # Sanity check against rough initial guess (generous 22% frame tolerance for hand push)
    center = wh * 0.5
    est_center_shift = (R @ center + t_rigid) - center
    if np.linalg.norm(est_center_shift - guess_xy) > 0.25 * float(wh.max()):
        return None

    return float(dtheta_rigid), t_rigid.astype(np.float64), count, err_px


def _rot_mat(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _solve_rigid_poses(names, xy, ims, notify: Callable[[str], None]) -> tuple[np.ndarray, np.ndarray]:
    """Solve global (theta_i, tx_i, ty_i) for every tile so p_world = R(theta_i) @ p_i + t_i."""
    n = len(ims)
    wh = np.array(ims[0].shape[1::-1], dtype=np.float64)
    pairs = list(_neighbors(xy, wh))
    if len(pairs) < n - 1:
        raise ValueError("图块初始重叠不足以连通，请确保每张照片与相邻照片有足够重叠。")

    notify(f"正在提取 {n} 张 {ims[0].dtype} 图块的多尺度特征…")
    feats = []
    scales = []
    for idx, im in enumerate(ims, 1):
        gray_u8, sc = _prepare_gray_u8(im, target_w=1600)
        feats.append(_extract_sift_features(gray_u8))
        scales.append(sc)
        if idx % 4 == 0 or idx == n:
            notify(f"特征提取进度 {idx} / {n}")

    scale = scales[0]
    valid_edges: list[tuple[int, int, float, np.ndarray, int, float]] = []
    for k, (i, j) in enumerate(pairs):
        guess = xy[j] - xy[i]
        res = _align_pair_rigid(feats[i], feats[j], scale, wh, guess)
        if res is None:
            continue
        dtheta, t_ij, count, err_px = res
        valid_edges.append((i, j, dtheta, t_ij, count, err_px))
        notify(
            f"配准 [{k + 1}/{len(pairs)}] {names[i]} ↔ {names[j]} · "
            f"Δθ={math.degrees(dtheta):+.2f}° · {count} 内点 · 误差 {err_px:.2f}px"
        )

    # Fallback: if graph isn't connected yet, try all remaining pairs with relaxed spatial guess
    def _is_connected(edge_list) -> bool:
        if len(edge_list) < n - 1:
            return False
        mat = np.zeros((len(edge_list), n), dtype=np.float64)
        for idx, (a, b, *_rest) in enumerate(edge_list):
            mat[idx, a], mat[idx, b] = -1.0, 1.0
        return int(np.linalg.matrix_rank(mat[:, 1:])) == n - 1

    if not _is_connected(valid_edges):
        existing = {(a, b) for a, b, *_ in valid_edges}
        notify("部分图块未连通，正在扩大邻域检索潜在重叠边…")
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in existing:
                    continue
                guess = xy[j] - xy[i]
                if np.max(np.abs(guess) / wh) > 0.92:
                    continue
                res = _align_pair_rigid(feats[i], feats[j], scale, wh, guess)
                if res is not None:
                    dtheta, t_ij, count, err_px = res
                    valid_edges.append((i, j, dtheta, t_ij, count, err_px))
                    notify(
                        f"补连 {names[i]} ↔ {names[j]} · "
                        f"Δθ={math.degrees(dtheta):+.2f}° · {count} 内点"
                    )

    if not _is_connected(valid_edges):
        # Report exact disconnected tile numbers so the user knows which tile(s) need a patch
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b, *_ in valid_edges:
            parent[find(a)] = find(b)
        groups: dict[int, list[str]] = {}
        for idx in range(n):
            groups.setdefault(find(idx), []).append(names[idx])
        ordered = sorted(groups.values(), key=len, reverse=True)
        isolated = "；".join(", ".join(g) for g in ordered[1:])
        raise ValueError(
            f"仍有图块无法与主拼图连通（孤立分组：{isolated}）。"
            "请检查这些位置是否有足够重叠纹理，或退回/补拍桥接图块。"
        )

    # 1) Weighted global least-squares rotation solve: theta_j - theta_i = dtheta_ij (theta_0 = 0)
    m_edges = len(valid_edges)
    A = np.zeros((m_edges, n - 1), dtype=np.float64)
    b_rot = np.zeros(m_edges, dtype=np.float64)
    weights = np.zeros(m_edges, dtype=np.float64)
    for k, (i, j, dtheta, _t_ij, count, err_px) in enumerate(valid_edges):
        w_k = math.sqrt(max(1.0, count) / max(0.5, err_px))
        weights[k] = w_k
        if i > 0:
            A[k, i - 1] = -w_k
        if j > 0:
            A[k, j - 1] = w_k
        b_rot[k] = w_k * dtheta

    theta_free, *_ = np.linalg.lstsq(A, b_rot, rcond=None)
    thetas = np.concatenate(([0.0], theta_free))
    # Center mean rotation to 0 so the final mosaic stays maximally upright
    thetas -= float(np.mean(thetas))

    # 2) Weighted global least-squares translation solve:
    # Since p_i = R(dtheta) @ p_j + t_ij, transforming by R(theta_i) gives:
    # t_j - t_i = R(theta_i) @ t_ij  (with t_0 = [0, 0])
    b_tx = np.zeros(m_edges, dtype=np.float64)
    b_ty = np.zeros(m_edges, dtype=np.float64)
    for k, (i, j, _dtheta, t_ij, _count, _err_px) in enumerate(valid_edges):
        w_k = weights[k]
        dt_world = _rot_mat(thetas[i]) @ t_ij
        b_tx[k] = w_k * dt_world[0]
        b_ty[k] = w_k * dt_world[1]

    tx_free, *_ = np.linalg.lstsq(A, b_tx, rcond=None)
    ty_free, *_ = np.linalg.lstsq(A, b_ty, rcond=None)
    translations = np.column_stack((np.concatenate(([0.0], tx_free)), np.concatenate(([0.0], ty_free))))

    # Check global loop closure residual
    residuals = []
    for k, (i, j, _dtheta, t_ij, _count, _err_px) in enumerate(valid_edges):
        dt_world = _rot_mat(thetas[i]) @ t_ij
        err = float(np.linalg.norm((translations[j] - translations[i]) - dt_world))
        residuals.append(err)
    med_res = float(np.median(residuals))
    max_res = float(np.max(residuals))
    notify(
        f"全局刚体平差完成（{m_edges} 条边，最大转角 {math.degrees(np.max(np.abs(thetas))):.2f}°，"
        f"中位残差 {med_res:.2f} px，最大 {max_res:.2f} px）"
    )
    if med_res > 8.0:
        raise ValueError(f"全局配准闭环中位残差过高（{med_res:.2f} px），请复核拍摄序列与片面平整度。")

    return thetas, translations


def _compute_canvas_bounds(ims, thetas: np.ndarray, translations: np.ndarray) -> tuple[int, int, np.ndarray]:
    h, w = ims[0].shape[:2]
    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
    all_pts = []
    for theta, t in zip(thetas, translations):
        R = _rot_mat(theta)
        pts = (corners @ R.T) + t
        all_pts.append(pts)
    stacked = np.vstack(all_pts)
    min_xy = np.floor(stacked.min(axis=0))
    max_xy = np.ceil(stacked.max(axis=0))
    shifted_t = translations - min_xy
    out_w = int(max_xy[0] - min_xy[0])
    out_h = int(max_xy[1] - min_xy[1])
    return out_w, out_h, shifted_t


def _blend_strips_rigid(
    ims,
    thetas: np.ndarray,
    translations: np.ndarray,
    width: int,
    height: int,
    rows: int,
    notify: Callable[[str], None],
):
    """Stream 128-row strips using zero-interpolation copy for near-zero rotation
    and exact inverse-mapped affine Lanczos4 + center-priority smoothstep feathering.
    """
    h, w = ims[0].shape[:2]
    is_float = ims[0].dtype.kind == "f"

    def smooth_ramp(length: int) -> np.ndarray:
        u = np.arange(length, dtype=np.float32) + 0.5
        # Narrower 10% cosine-eased edge ramp minimizes lens-corner contribution
        r = np.minimum(1.0, np.minimum(u, length - u) / (0.10 * length))
        return 0.5 - 0.5 * np.cos(np.pi * r)

    wx, wy = smooth_ramp(w), smooth_ramp(h)
    # Mild radial center-field preference so sharp lens centers outweight softer corners in overlaps
    nx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ny = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    center_pref = np.maximum(0.25, 1.0 - 0.35 * (ny[:, None] ** 2 + nx[None, :] ** 2))
    weight_tile = (wy[:, None] * wx[None, :] * center_pref).astype(np.float32)

    # Precompute bounding box & world->tile inverse affine matrices for each tile
    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
    tile_meta = []
    for im, theta, t in zip(ims, thetas, translations):
        R = _rot_mat(theta)
        world_c = (corners @ R.T) + t
        x_min = max(0, int(math.floor(world_c[:, 0].min())))
        y_min = max(0, int(math.floor(world_c[:, 1].min())))
        x_max = min(width, int(math.ceil(world_c[:, 0].max())))
        y_max = min(height, int(math.ceil(world_c[:, 1].max())))
        # Forward affine (tile -> world): p_w = R @ p_t + t
        M_fwd = np.hstack((R, t[:, None]))
        # Detect near-zero rotation & integer translation for lossless zero-interpolation copy
        tx_int = int(round(float(t[0])))
        ty_int = int(round(float(t[1])))
        is_pure_int_shift = (
            abs(float(theta)) < math.radians(0.03)
            and abs(float(t[0]) - tx_int) < 0.05
            and abs(float(t[1]) - ty_int) < 0.05
        )
        tile_meta.append((im, M_fwd, x_min, y_min, x_max, y_max, is_pure_int_shift, tx_int, ty_int))

    total_strips = math.ceil(height / rows)
    for strip_idx, y0 in enumerate(range(0, height, rows), 1):
        y1 = min(y0 + rows, height)
        sh = y1 - y0
        color = np.zeros((sh, width, 3), dtype=np.float32)
        weights = np.zeros((sh, width), dtype=np.float32)

        for im, M_fwd, x_min, y_min, x_max, y_max, is_pure_int_shift, tx_int, ty_int in tile_meta:
            if y_max <= y0 or y_min >= y1 or x_max <= x_min:
                continue

            if is_pure_int_shift:
                # Lossless direct slice copy (zero interpolation, zero ringing)
                dy0 = max(y0, ty_int)
                dy1 = min(y1, ty_int + h)
                dx0 = max(0, tx_int)
                dx1 = min(width, tx_int + w)
                if dy1 <= dy0 or dx1 <= dx0:
                    continue
                sy0, sy1 = dy0 - ty_int, dy1 - ty_int
                sx0, sx1 = dx0 - tx_int, dx1 - tx_int
                src_patch = im[sy0:sy1, sx0:sx1].astype(np.float32, copy=False)
                w_patch = weight_tile[sy0:sy1, sx0:sx1]
                rgb = np.maximum(src_patch, 0.0) if is_float else np.clip(src_patch, 0.0, 65535.0)
                color[dy0 - y0 : dy1 - y0, dx0:dx1] += rgb * w_patch[:, :, None]
                weights[dy0 - y0 : dy1 - y0, dx0:dx1] += w_patch
                continue

            bx0, bx1 = x_min, x_max
            bw = bx1 - bx0
            # Shift forward matrix into local strip ROI [bx0:bx1, y0:y1]
            M_local = M_fwd.copy()
            M_local[0, 2] -= bx0
            M_local[1, 2] -= y0

            # Compute tight source row range needed from memmap to keep memory low
            roi_corners = np.array([[0.0, 0.0], [bw, 0.0], [bw, sh], [0.0, sh]], dtype=np.float64)
            M_inv = cv.invertAffineTransform(M_local)
            src_c = (roi_corners @ M_inv[:, :2].T) + M_inv[:, 2]
            sy0 = max(0, int(math.floor(src_c[:, 1].min())) - 6)
            sy1 = min(h, int(math.ceil(src_c[:, 1].max())) + 6)
            if sy1 <= sy0:
                continue

            src_slice = im[sy0:sy1].astype("=f4" if is_float else "=u2", copy=False)
            w_slice = weight_tile[sy0:sy1]
            # Adjust M_local because src_slice starts at row sy0:
            # p_roi = R @ (p_slice + [0, sy0]) + t_local
            M_slice = M_local.copy()
            M_slice[:, 2] += M_local[:, 1] * sy0

            warped_rgb = cv.warpAffine(
                src_slice,
                M_slice,
                (bw, sh),
                flags=cv.INTER_LANCZOS4,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            ).astype(np.float32)
            warped_w = cv.warpAffine(
                w_slice,
                M_slice,
                (bw, sh),
                flags=cv.INTER_LINEAR,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=0.0,
            )
            # Zero out Lanczos ringing outside valid warped mask
            valid_mask = warped_w > 1e-4
            warped_w = np.where(valid_mask, warped_w, 0.0)
            rgb = np.maximum(warped_rgb, 0.0) if is_float else np.clip(warped_rgb, 0.0, 65535.0)
            color[:, bx0:bx1] += rgb * warped_w[:, :, None]
            weights[:, bx0:bx1] += warped_w

        np.divide(color, np.maximum(weights, 1e-12)[:, :, None], out=color)
        if strip_idx % 20 == 0 or strip_idx == total_strips:
            notify(f"融合输出进度 {strip_idx} / {total_strips} 条带…")
        if is_float:
            yield np.maximum(color, 0.0).astype("<f4").tobytes()
        else:
            yield np.clip(np.rint(color), 0, 65535).astype("<u2").tobytes()


def stitch_tiff_folder(
    folder: str | Path,
    notify: Callable[[str], None] = print,
) -> Path:
    """Stitch all TIFF tiles referenced by TileConfiguration.txt into mosaic.tif."""
    folder = Path(folder).expanduser().resolve()
    target = folder / "mosaic.tif"
    if target.exists() or target.is_symlink():
        raise FileExistsError("mosaic.tif 已存在，请先移走或重命名旧结果。")

    names, xy, ims, icc = _read_tiles(folder)
    thetas, translations = _solve_rigid_poses(names, xy, ims, notify=notify)
    out_w, out_h, shifted_t = _compute_canvas_bounds(ims, thetas, translations)

    is_float = ims[0].dtype.kind == 'f'
    out_dtype = np.dtype('<f4' if is_float else '<u2')
    output_bytes = out_w * out_h * 3 * out_dtype.itemsize
    if not is_float and output_bytes >= 3_900_000_000:
        raise ValueError("输出接近常规 TIFF 的 4 GB 上限，请分段拼接或等待 BigTIFF 支持。")
    if shutil.disk_usage(folder).free < output_bytes + 50_000_000:
        raise OSError("目标磁盘剩余空间不足。")

    notify(f"开始融合输出 {out_w} × {out_h} px · {out_dtype.name} RGB…")
    fd, path = tempfile.mkstemp(prefix=".filmjoin-", suffix=".tmp", dir=folder)
    os.close(fd)
    temp = Path(path)
    try:
        rows = 128
        tif.imwrite(
            temp,
            _blend_strips_rigid(ims, thetas, shifted_t, out_w, out_h, rows, notify),
            shape=(out_h, out_w, 3),
            dtype=out_dtype,
            bigtiff=is_float and output_bytes >= 3_800_000_000,
            byteorder="<",
            rowsperstrip=rows,
            photometric="rgb",
            planarconfig="contig",
            extratags=[(34675, 7, len(icc), icc, False)] if icc else (),
            metadata=None,
            software="FilmDesk",
        )
        with tif.TiffFile(temp) as f:
            page = f.pages[0]
            if (
                page.shape != (out_h, out_w, 3)
                or page.dtype != out_dtype
                or page.tags.valueof(34675) != icc
                or temp.stat().st_size < output_bytes
            ):
                raise OSError("输出 TIFF 核验失败。")
        with target.open("xb"):
            pass
        try:
            os.replace(temp, target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    finally:
        temp.unlink(missing_ok=True)

    notify(f"拼接完成：{target.name}（{out_w} × {out_h} px）")
    return target
