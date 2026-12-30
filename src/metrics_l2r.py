"""统一呼吸形变配准评测引擎：覆盖 Learn2Reg LungCT 与 Learn2Reg 2026 (Learn2Breath) 核心指标。"""
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates


def compute_jacobian_determinant_3d(disp_zyx_mm: np.ndarray, spacing_zyx: Tuple[float, float, float]) -> np.ndarray:
    """
    计算 3D 位移场 u=(dz, dy, dx)（单位 mm）的物理空间 Jacobian 行列式 det(I + du/dx)。
    disp_zyx_mm: shape (3, Z, Y, X) or (Z, Y, X, 3)
    """
    if disp_zyx_mm.shape[-1] == 3 and disp_zyx_mm.ndim == 4:
        disp = np.moveaxis(disp_zyx_mm, -1, 0)
    else:
        disp = disp_zyx_mm
    sz, sy, sx = [float(s) for s in spacing_zyx]
    uz, uy, ux = disp[0], disp[1], disp[2]

    dz_dz, dz_dy, dz_dx = np.gradient(uz, sz, sy, sx)
    dy_dz, dy_dy, dy_dx = np.gradient(uy, sz, sy, sx)
    dx_dz, dx_dy, dx_dx = np.gradient(ux, sz, sy, sx)

    j00 = 1.0 + dz_dz
    j01 = dz_dy
    j02 = dz_dx
    j10 = dy_dz
    j11 = 1.0 + dy_dy
    j12 = dy_dx
    j20 = dx_dz
    j21 = dx_dy
    j22 = 1.0 + dx_dx

    det = (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )
    return det.astype(np.float64)


def compute_regularity_metrics(
    disp_zyx_mm: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    lung_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """计算肺掩膜（或全图）内 %NDV（detJ <= 0 比例）与 SDlogJ。"""
    det = compute_jacobian_determinant_3d(disp_zyx_mm, spacing_zyx)
    if lung_mask is not None and np.any(lung_mask > 0):
        vals = det[lung_mask > 0]
    else:
        vals = det.reshape(-1)
    ndv_pct = float(100.0 * np.mean(vals <= 0.0))
    clipped = np.clip(vals, 1e-6, None)
    sdlogj = float(np.std(np.log(clipped)))
    return {
        "NDV_pct": ndv_pct,
        "SDlogJ": sdlogj,
        "min_detJ": float(np.min(vals)),
        "p01_detJ": float(np.percentile(vals, 1.0)),
    }


def compute_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    inter = float(np.logical_and(a, b).sum())
    denom = float(a.sum() + b.sum())
    if denom <= 0.0:
        return 1.0
    return 2.0 * inter / denom


def _extract_surface_points_mm(mask: np.ndarray, spacing_zyx: Tuple[float, float, float]) -> np.ndarray:
    m = mask > 0
    if not np.any(m):
        return np.zeros((0, 3), dtype=np.float64)
    eroded = binary_erosion(m, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    surf = np.logical_xor(m, eroded)
    coords = np.argwhere(surf).astype(np.float64)
    coords *= np.asarray(spacing_zyx, dtype=np.float64)[None, :]
    return coords


def extract_costophrenic_roi_mask(fixed_lung_mask: np.ndarray, caudal_fraction: float = 0.28) -> np.ndarray:
    """
    Lowest `caudal_fraction` of the lung height (lung base and costophrenic recess).

    All volumes in this project are stored with z increasing towards the head (NIfTI RAS/LPS), so the base is always
    at low z. An earlier version guessed the direction from the cross-section area of the two ends. The diaphragm domes
    reduce the area at the base, and the guess selected the lung apex in some cases (LungCT_0002, 4D-CT P107 and P113,
    several NLST patients). `ROI_ASD_mm` and `ROI_HD95_mm` in logs written before this fix are therefore invalid; they
    are not used in the manuscript. TRE, Dice, %NDV and SDlogJ never used this function.
    """
    m = fixed_lung_mask > 0
    roi = np.zeros_like(m, dtype=bool)
    if not np.any(m):
        return roi
    zs = np.where(m.any(axis=(1, 2)))[0]
    z_min, z_max = int(zs.min()), int(zs.max())
    cut = max(1, int(round(caudal_fraction * (z_max - z_min + 1))))
    roi[z_min : z_min + cut] = True
    return roi


def compute_surface_distances_mm(
    warped_mask: np.ndarray,
    fixed_mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    roi_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """计算 ASD 与 HD95 (mm)；支持在 Costophrenic ROI 内局部计算。"""
    w = warped_mask > 0
    f = fixed_mask > 0
    if roi_mask is not None:
        w = np.logical_and(w, roi_mask > 0)
        f = np.logical_and(f, roi_mask > 0)

    if not np.any(w) or not np.any(f):
        return {"ASD_mm": float("nan"), "HD95_mm": float("nan")}

    dt_f = distance_transform_edt(~f, sampling=spacing_zyx)
    dt_w = distance_transform_edt(~w, sampling=spacing_zyx)

    surf_w = np.logical_xor(w, binary_erosion(w, structure=np.ones((3, 3, 3), dtype=bool), border_value=0))
    surf_f = np.logical_xor(f, binary_erosion(f, structure=np.ones((3, 3, 3), dtype=bool), border_value=0))

    d_w2f = dt_f[surf_w]
    d_f2w = dt_w[surf_f]
    all_d = np.concatenate([d_w2f, d_f2w], axis=0)
    asd = 0.5 * (float(np.mean(d_w2f)) + float(np.mean(d_f2w)))
    hd95 = float(np.percentile(all_d, 95.0))
    return {"ASD_mm": asd, "HD95_mm": hd95}


def warp_landmarks_with_disp(
    landmarks_fixed_zyx: np.ndarray,
    disp_f2m_zyx_mm: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> np.ndarray:
    """
    给定 Fixed -> Moving 位移场 disp_f2m_zyx_mm (3, Z, Y, X)（物理 mm），
    将固定相关键点坐标（体素索引 z,y,x）变换至移动相并计算 TRE (mm)。
    """
    if disp_f2m_zyx_mm.shape[-1] == 3 and disp_f2m_zyx_mm.ndim == 4:
        disp = np.moveaxis(disp_f2m_zyx_mm, -1, 0)
    else:
        disp = disp_f2m_zyx_mm
    pts = np.asarray(landmarks_fixed_zyx, dtype=np.float64)
    coords = pts.T  # (3, K)
    sz, sy, sx = [float(s) for s in spacing_zyx]
    dz = map_coordinates(disp[0], coords, order=1, mode="nearest")
    dy = map_coordinates(disp[1], coords, order=1, mode="nearest")
    dx = map_coordinates(disp[2], coords, order=1, mode="nearest")
    disp_vox = np.stack([dz / sz, dy / sy, dx / sx], axis=-1)
    return pts + disp_vox


def compute_tre_mm(
    landmarks_fixed_zyx: np.ndarray,
    landmarks_moving_zyx: np.ndarray,
    disp_f2m_zyx_mm: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> Dict[str, float]:
    pred_moving = warp_landmarks_with_disp(landmarks_fixed_zyx, disp_f2m_zyx_mm, spacing_zyx)
    diff_mm = (pred_moving - np.asarray(landmarks_moving_zyx, dtype=np.float64)) * np.asarray(spacing_zyx)[None, :]
    errs = np.linalg.norm(diff_mm, axis=-1)
    return {
        "TRE_mean_mm": float(np.mean(errs)),
        "TRE_std_mm": float(np.std(errs)),
        "TRE_median_mm": float(np.median(errs)),
        "TRE_p90_mm": float(np.percentile(errs, 90.0)),
    }
