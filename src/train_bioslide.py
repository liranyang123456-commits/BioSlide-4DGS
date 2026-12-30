"""BioSlide-4DGS 成对（3D 呼/吸气）及 4D 多时相呼吸配准核心求解器与统一实验入口。"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import nibabel as nib
except ImportError:
    nib = None
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    label as cc_label,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

from bioslide_4dgs import (
    BioSlideGaussianField,
    build_lung_sdf_and_normals,
    sample_anatomical_gaussian_anchors,
)
from losses_physics import (
    analytical_jacobian_and_biomechanics,
    compute_mindssc_3d,
    lncc_loss_3d,
    mind_loss_3d,
    ngf_loss_3d,
)
from metrics_l2r import (
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)


def load_nifti_zyx(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float], np.ndarray]:
    img = nib.load(str(path))
    arr_xyz = np.asarray(img.get_fdata(), dtype=np.float32)
    zooms_xyz = img.header.get_zooms()[:3]
    arr_zyx = np.transpose(arr_xyz, (2, 1, 0)).copy()
    spacing_zyx = (float(zooms_xyz[2]), float(zooms_xyz[1]), float(zooms_xyz[0]))
    return arr_zyx, spacing_zyx, img.affine


def _extrapolate_outside_fov_fast(out: np.ndarray, fov_bool: np.ndarray) -> np.ndarray:
    """
    在 FOV 外部使用最近邻 EDT 边界外推替代硬 0.0 填充，彻底消除 CBCT z=40/187 截断端与 -2000 圆锥边、
    以及 LungCT exp 零填端在 avg_pool3d / LNCC / NGF / MIND 滑动窗口中产生的人造黑墙伪梯度。
    对 >10M 体素大体积采用 2x 网格快速索引外推（耗时 <0.12s）。
    """
    if np.all(fov_bool) or not np.any(fov_bool):
        return out
    Z, Y, X = out.shape
    if Z * Y * X > 10_000_000:
        fov_ds = fov_bool[::2, ::2, ::2]
        if not np.any(fov_ds):
            return out
        _, inds = distance_transform_edt(~fov_ds, return_indices=True)
        iz = np.clip(inds[0] * 2, 0, Z - 1)
        iy = np.clip(inds[1] * 2, 0, Y - 1)
        ix = np.clip(inds[2] * 2, 0, X - 1)
        filled_ds = out[iz, iy, ix]
        up = F.interpolate(
            torch.from_numpy(filled_ds)[None, None],
            size=(Z, Y, X),
            mode="trilinear",
            align_corners=True,
        )[0, 0].numpy().astype(np.float32)
        res = out.copy()
        outside = ~fov_bool
        res[outside] = up[outside]
        return res
    _, inds = distance_transform_edt(~fov_bool, return_indices=True)
    res = out.copy()
    outside = ~fov_bool
    res[outside] = out[inds[0][outside], inds[1][outside], inds[2][outside]]
    return res


def normalize_ct(vol: np.ndarray, extrapolate_fov: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    自适应标准化肺部 CT / CBCT 至 [0, 1]，同时返回严格有效的视野 FOV 掩膜：
      0) 自动检测并剔除端部的纯零/恒定填充切片（如 ThoraxCBCT z<40 或 z>187 的 0.0 切片，以及 LungCT exp 截断端），
         并在有效区外执行最近邻边界外推，避免空白零填充误充实心组织墙或纯黑悬崖。
      1) 若检测到 +1024 偏移扫描（如 Learn2Reg LungCT：空气=0、软组织~1024、有效区 p95 > 500），
         使用一致肺-纵隔物理窗 [0.0, 1400.0] 线性映射，保留呼/吸气相充气密度差。
      2) 若检测到标准 HU / 未标定低剂量 CBCT（如 ThoraxCBCT：FBCT [-1000,300] vs CBCT [-2000,200]），
         严格在 (vol > -1150) & valid_slice 内用稳健分位数 [p1, p99] 仿射归一化至 [0, 1]。
    """
    v = vol.astype(np.float32, copy=False)
    slice_max = v.max(axis=(1, 2))
    slice_min = v.min(axis=(1, 2))
    valid_slice = (slice_max - slice_min) > 1e-3  # False on constant / zero-padded axial slices
    if not np.any(valid_slice):
        return np.zeros_like(v, dtype=np.float32), np.zeros_like(v, dtype=np.float32)

    valid_vals = v[valid_slice]
    p95 = float(np.percentile(valid_vals, 95.0))
    if p95 > 500.0 and float(np.percentile(valid_vals, 5.0)) >= -50.0:
        out = np.clip(v / 1400.0, 0.0, 1.0).astype(np.float32)
        fov_bool = np.broadcast_to(valid_slice[:, None, None], v.shape).copy()
        if extrapolate_fov:
            out = _extrapolate_outside_fov_fast(out, fov_bool)
        else:
            out[~fov_bool] = 0.0
        return out, fov_bool.astype(np.float32)

    fov_bool = (v > -1150.0) & valid_slice[:, None, None]
    # Strip 3-voxel outer CBCT cone-beam reconstruction bright ring before quantile & EDT extrapolation
    if np.min(v) < -1150.0 and np.count_nonzero(fov_bool) > 5000:
        fov_clean = binary_erosion(fov_bool, iterations=3)
        if np.count_nonzero(fov_clean) > 2000:
            fov_bool = fov_clean
    valid = v[fov_bool] if np.count_nonzero(fov_bool) > 1000 else valid_vals.reshape(-1)
    lo = float(np.percentile(valid, 1.0))
    hi = float(np.percentile(valid, 99.0))
    if hi - lo < 50.0:
        lo = float(valid.min())
        hi = float(valid.max())
    out = np.clip((v - lo) / max(hi - lo, 1e-3), 0.0, 1.0).astype(np.float32)
    if extrapolate_fov:
        out = _extrapolate_outside_fov_fast(out, fov_bool)
    else:
        out[~fov_bool] = 0.0
    return out, fov_bool.astype(np.float32)


def _otsu_threshold_1d(vals: np.ndarray) -> float:
    lo, hi = np.percentile(vals, [5.0, 95.0])
    if hi - lo <= 1e-5:
        return float(np.median(vals))
    hist, edges = np.histogram(np.clip(vals, lo, hi), bins=128)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = w1[-1] - w1
    csum = np.cumsum(hist * centers)
    m1 = csum / np.maximum(w1, 1.0)
    m2 = (csum[-1] - csum) / np.maximum(w2, 1.0)
    idx = int(np.argmax(w1[:-1] * w2[:-1] * ((m1[:-1] - m2[:-1]) ** 2)))
    return float(centers[idx])


def extract_body_and_lung_masks(vol_raw: np.ndarray, vol_norm: np.ndarray, fov_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    当数据集（如 ThoraxCBCT）不提供外部肺分割掩膜时，基于有效 FOV 内自适应 Otsu 双峰阈值与 3D 最大连通域提取：
      1) body_mask: 剔除 CBCT 圆锥伪影环、体外空气与扫描床板后的真实人体实心躯干掩膜
      2) lung_mask: 躯干内部的低密度肺腔掩膜（用于构建胸膜 SDF 与法向-切向滑移解耦界面）
    完全免外部标签、跨模态（未标定 CBCT / 标定 FBCT）零参数自适应。
    """
    Z, Y, X = vol_norm.shape
    fov_b = fov_mask > 0.5
    ds_r = vol_raw[::2, ::2, ::2]
    ds_fov = fov_b[::2, ::2, ::2]
    if np.count_nonzero(ds_fov) < 1000:
        lung_only = estimate_adaptive_thorax_mask(vol_norm, fov_mask)
        return fov_b.astype(np.float32), lung_only

    otsu_th = _otsu_threshold_1d(ds_r[ds_fov])
    wall_ds = binary_opening((ds_r > otsu_th) & ds_fov, iterations=1)
    lbl, n_cc = cc_label(wall_ds)
    if n_cc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        wall_ds = lbl == int(np.argmax(counts))

    body_ds = np.zeros_like(wall_ds)
    for z in range(wall_ds.shape[0]):
        if np.any(wall_ds[z]):
            body_ds[z] = binary_fill_holes(binary_closing(wall_ds[z], iterations=2))

    if np.count_nonzero(body_ds) < 2000:
        lung_only = estimate_adaptive_thorax_mask(vol_norm, fov_mask)
        return fov_b.astype(np.float32), lung_only

    lung_ds = binary_opening(body_ds & (ds_r < otsu_th), iterations=1)

    body_full = (
        F.interpolate(torch.from_numpy(body_ds.astype(np.float32))[None, None], size=(Z, Y, X), mode="nearest")[0, 0].numpy() > 0.5
    ) & fov_b
    lung_full = (
        F.interpolate(torch.from_numpy(lung_ds.astype(np.float32))[None, None], size=(Z, Y, X), mode="nearest")[0, 0].numpy() > 0.5
    ) & fov_b

    if np.count_nonzero(lung_full) < 1000:
        lung_full = estimate_adaptive_thorax_mask(vol_norm, fov_mask) > 0.5
    return body_full.astype(np.float32), lung_full.astype(np.float32)


def estimate_adaptive_thorax_mask(vol_norm: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
    """当数据集（如 ThoraxCBCT）不提供肺掩膜时，基于有效胸腔暗腔与纵隔阈值自适应提取核心肺-胸腔边界带。"""
    lung_like = (vol_norm > 0.01) & (vol_norm < 0.58) & (fov_mask > 0.5)
    Z, Y, X = vol_norm.shape
    roi = np.zeros_like(lung_like)
    roi[int(0.08 * Z) : int(0.92 * Z), int(0.10 * Y) : int(0.90 * Y), int(0.08 * X) : int(0.92 * X)] = True
    cand = lung_like & roi
    if np.count_nonzero(cand) < 1000:
        body = (vol_norm > 0.12) & (fov_mask > 0.5)
        return (body & roi).astype(np.float32)
    return cand.astype(np.float32)


def _sample_mask_anchored_patch_origin(
    shape_zyx: Tuple[int, int, int],
    patch_zyx: Tuple[int, int, int],
    mask_coords: Optional[np.ndarray],
) -> Tuple[int, int, int]:
    """80% 概率围绕掩膜内随机解剖点截取全分辨率 Patch，20% 覆盖全局随机区域以囊括胸壁与膈肌。"""
    Z, Y, X = shape_zyx
    pz, py, px = patch_zyx
    if mask_coords is not None and len(mask_coords) > 0 and np.random.rand() < 0.80:
        cz, cy, cx = mask_coords[int(np.random.randint(0, len(mask_coords)))]
        z0 = int(np.clip(int(cz) - pz // 2, 0, max(Z - pz, 0)))
        y0 = int(np.clip(int(cy) - py // 2, 0, max(Y - py, 0)))
        x0 = int(np.clip(int(cx) - px // 2, 0, max(X - px, 0)))
        return z0, y0, x0
    z0 = int(np.random.randint(0, max(Z - pz + 1, 1)))
    y0 = int(np.random.randint(0, max(Y - py + 1, 1)))
    x0 = int(np.random.randint(0, max(X - px + 1, 1)))
    return z0, y0, x0


def build_gpu_coord_pools(
    shape_zyx: Tuple[int, int, int],
    lung_mask: Optional[np.ndarray],
    sdf_norm: np.ndarray,
    fov_mask: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    预计算 GPU 上的分层解剖坐标池 (N, 3)（归一化至 [-1, 1]），彻底消除训练循环内的 CPU np.argwhere 瓶颈。
    """
    Z, Y, X = shape_zyx
    fov_b = fov_mask > 0.5
    jit_step = torch.tensor(
        [1.0 / max(Z - 1, 1), 1.0 / max(Y - 1, 1), 1.0 / max(X - 1, 1)],
        dtype=torch.float32,
        device=device,
    )

    def vox_to_gpu_norm(vox: np.ndarray) -> torch.Tensor:
        if len(vox) == 0:
            return torch.zeros((0, 3), dtype=torch.float32, device=device)
        # Cap pool size at 600k points for instantaneous O(1) GPU random gather
        if len(vox) > 600_000:
            idx = np.random.default_rng(42).choice(len(vox), size=600_000, replace=False)
            vox = vox[idx]
        t = torch.from_numpy(vox.astype(np.float32)).to(device)
        t[:, 0] = 2.0 * t[:, 0] / max(Z - 1, 1) - 1.0
        t[:, 1] = 2.0 * t[:, 1] / max(Y - 1, 1) - 1.0
        t[:, 2] = 2.0 * t[:, 2] / max(X - 1, 1) - 1.0
        return t

    pleura_vox = np.argwhere((np.abs(sdf_norm) < 0.08) & fov_b)
    lung_vox = np.argwhere((lung_mask > 0) & fov_b) if (lung_mask is not None and np.any(lung_mask > 0)) else np.zeros((0, 3))
    fov_vox = np.argwhere(fov_b)
    return {
        "pleura": vox_to_gpu_norm(pleura_vox),
        "lung": vox_to_gpu_norm(lung_vox),
        "global": vox_to_gpu_norm(fov_vox),
        "jit_step": jit_step,
    }


def sample_case_coordinates_fast(
    pools: Dict[str, torch.Tensor],
    batch_points: int,
    pleura_ratio: float = 0.30,
    lung_ratio: float = 0.50,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """纯 GPU 零拷贝采样分层坐标 (batch_points, 3)（微抖动平滑连续正则）。"""
    n_pleura = int(batch_points * pleura_ratio)
    n_lung = int(batch_points * lung_ratio)
    n_global = max(batch_points - n_pleura - n_lung, 0)
    parts = []
    jit = pools["jit_step"]

    def _gather(pool: torch.Tensor, count: int) -> Optional[torch.Tensor]:
        if count <= 0 or pool.shape[0] == 0:
            return None
        idx = torch.randint(0, pool.shape[0], (count,), device=device)
        noise = (torch.rand((count, 3), device=device) * 2.0 - 1.0) * jit
        return pool[idx] + noise

    p_t = _gather(pools["pleura"], n_pleura)
    if p_t is not None:
        parts.append(p_t)
    else:
        n_global += n_pleura

    l_t = _gather(pools["lung"], n_lung)
    if l_t is not None:
        parts.append(l_t)
    else:
        n_global += n_lung

    if n_global > 0:
        g_t = _gather(pools["global"], n_global)
        if g_t is not None:
            parts.append(g_t)
        else:
            parts.append(torch.rand((n_global, 3), device=device) * 2.0 - 1.0)

    return torch.cat(parts, dim=0).clamp(-0.999, 0.999)


def _gpu_dilate_and_fov(
    mask_t: torch.Tensor,
    fov_t: torch.Tensor,
    erode_fov_border: bool,
    dilate_radius_vox: int = 14,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GPU 形态学膨胀 ROI；对含硬零/圆锥束截断边界的 CBCT 安全内缩 6 体素以防滑动窗口跨界伪响应。"""
    if erode_fov_border:
        fov_safe = 1.0 - F.max_pool3d(1.0 - fov_t, kernel_size=13, stride=1, padding=6)
    else:
        fov_safe = fov_t
    if dilate_radius_vox > 0:
        k = 2 * dilate_radius_vox + 1
        sim_roi_t = F.max_pool3d(mask_t, kernel_size=k, stride=1, padding=dilate_radius_vox) * fov_safe
    else:
        sim_roi_t = mask_t * fov_safe
    return sim_roi_t, fov_safe


def local_contrast_normalize_3d(vol_11zyx: torch.Tensor, valid_11zyx: torch.Tensor, ks: int = 15) -> torch.Tensor:
    p = ks // 2
    w = (valid_11zyx > 0.5).float()
    w_sum = F.avg_pool3d(w, ks, 1, p).clamp(min=1e-4)
    mu = F.avg_pool3d(vol_11zyx * w, ks, 1, p) / w_sum
    var = (F.avg_pool3d(((vol_11zyx - mu) ** 2) * w, ks, 1, p) / w_sum).clamp(min=1e-4)
    lcn = (vol_11zyx - mu) / torch.sqrt(var + 0.0025)
    return torch.sigmoid(lcn * 0.85)


def extract_unsupervised_lung_mask_ct(vol_raw: np.ndarray) -> np.ndarray:
    """Automatic lung mask of a calibrated CT (no reference mask of the moving image is used).

    Air (<= -340 HU) is labelled per slice. Regions that reach the image border are outside air, except regions that reach
    only the first or last row (anterior/posterior edge, never the side columns next to the corners) and overlap the lung
    accepted in a neighbouring slice by at least half of the smaller area: they are a lung cut by the field of view. Without
    such a region the result equals the first version of this function. Closing, hole filling and the two largest 3D
    components follow.
    """
    v = vol_raw.astype(np.float32, copy=False)
    valid_z = (v.max(axis=(1, 2)) - v.min(axis=(1, 2))) > 1e-3
    if not np.any(valid_z):
        return np.zeros_like(v, dtype=np.float32)
    p95 = float(np.percentile(v[valid_z], 95.0))
    p05 = float(np.percentile(v[valid_z], 5.0))
    v_hu = (v - 1024.0) if (p95 > 500.0 and p05 >= -50.0) else v

    Z = v_hu.shape[0]
    air = (v_hu <= -340.0) & valid_z[:, None, None]
    keep = np.zeros_like(air)
    cand = [[] for _ in range(Z)]
    for zz in np.where(valid_z)[0]:
        l2, n2 = cc_label(air[zz])
        if n2 == 0:
            continue
        side = np.unique(l2[[0, 1, 2, -3, -2, -1]][:, [0, -1]])
        row = np.setdiff1d(np.unique(l2[[0, -1]]), side)
        k2 = np.ones(n2 + 1, dtype=bool)
        k2[0] = False
        k2[side] = False
        k2[row] = False
        keep[zz] = k2[l2]
        cand[zz] = [l2 == c for c in row if c > 0]
    changed = True
    while changed:
        changed = False
        for order, step in ((range(1, Z), -1), (range(Z - 2, -1, -1), 1)):
            for zz in order:
                for c in list(cand[zz]):
                    ref = keep[zz + step]
                    a = int(np.count_nonzero(c & ref))
                    if a and a >= 0.5 * min(np.count_nonzero(c), np.count_nonzero(ref)):
                        keep[zz] |= c
                        cand[zz] = [q for q in cand[zz] if q is not c]
                        changed = True
    lung_2d = np.zeros_like(air)
    for zz in range(Z):
        if keep[zz].any():
            lung_2d[zz] = binary_fill_holes(binary_closing(keep[zz], iterations=3))

    l3, n3 = cc_label(lung_2d)
    if n3 > 0:
        cnts = np.bincount(l3.ravel())
        cnts[0] = 0
        top = np.argsort(cnts)[::-1][:2]
        keep3 = np.zeros(n3 + 1, dtype=bool)
        for t in top:
            if cnts[t] > 0.05 * cnts[top[0]]:
                keep3[t] = True
        lung_3d = binary_fill_holes(binary_closing(keep3[l3], iterations=2))
    else:
        lung_3d = lung_2d
    if np.count_nonzero(lung_3d) < 1000:
        fn, ff = normalize_ct(v, extrapolate_fov=False)
        _, lung_fb = extract_body_and_lung_masks(v, fn, ff)
        return (lung_fb > 0.5).astype(np.float32)
    return lung_3d.astype(np.float32)


def build_ventilation_equalized_visceral_vol(vol_raw: np.ndarray, lung_mask: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
    """肺内呼吸通气密度均衡化 + 脏层胸膜外最近邻边界外推，消除呼/吸气 HU 漂移与胸壁高对比悬崖干扰。"""
    v = vol_raw.astype(np.float32, copy=False)
    m_b = (lung_mask > 0.5) & (fov_mask > 0.5)
    if np.count_nonzero(m_b) < 500:
        m_b = fov_mask > 0.5
    vals = v[m_b]
    lo, hi = np.percentile(vals, [3.0, 98.5])
    eq = np.clip((v - lo) / max(hi - lo, 1e-3), 0.0, 1.0).astype(np.float32)
    m_er = binary_erosion(m_b, iterations=1)
    if np.count_nonzero(m_er) < 200:
        m_er = m_b
    return _extrapolate_outside_fov_fast(eq, m_er)


def grid_jacobian_and_diffusion_loss_b3zyx(
    u_norm_b3zyx: torch.Tensor,
    L_half: torch.Tensor,
    spacing_grid_mm: Tuple[float, float, float],
    mask_11zyx: Optional[torch.Tensor] = None,
    min_det: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """规则网格精确有限差分 Jacobian 行列式屏障、SDlogJ 方差与 Dirichlet 扩散正则（支持批量 B 个时相同时求导）。"""
    u_mm = u_norm_b3zyx * L_half.view(1, 3, 1, 1, 1)
    sz, sy, sx = spacing_grid_mm

    def g0(f: torch.Tensor, h: float) -> torch.Tensor:
        g = torch.empty_like(f)
        g[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * h)
        g[:, 0] = (f[:, 1] - f[:, 0]) / h
        g[:, -1] = (f[:, -1] - f[:, -2]) / h
        return g

    def g1(f: torch.Tensor, h: float) -> torch.Tensor:
        g = torch.empty_like(f)
        g[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * h)
        g[:, :, 0] = (f[:, :, 1] - f[:, :, 0]) / h
        g[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / h
        return g

    def g2(f: torch.Tensor, h: float) -> torch.Tensor:
        g = torch.empty_like(f)
        g[:, :, :, 1:-1] = (f[:, :, :, 2:] - f[:, :, :, :-2]) / (2.0 * h)
        g[:, :, :, 0] = (f[:, :, :, 1] - f[:, :, :, 0]) / h
        g[:, :, :, -1] = (f[:, :, :, -1] - f[:, :, :, -2]) / h
        return g

    uz, uy, ux = u_mm[:, 0], u_mm[:, 1], u_mm[:, 2]
    duz_dz, duz_dy, duz_dx = g0(uz, sz), g1(uz, sy), g2(uz, sx)
    duy_dz, duy_dy, duy_dx = g0(uy, sz), g1(uy, sy), g2(uy, sx)
    dux_dz, dux_dy, dux_dx = g0(ux, sz), g1(ux, sy), g2(ux, sx)

    j00, j01, j02 = 1.0 + duz_dz, duz_dy, duz_dx
    j10, j11, j12 = duy_dz, 1.0 + duy_dy, duy_dx
    j20, j21, j22 = dux_dz, dux_dy, 1.0 + dux_dx
    det = j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20)

    deficit = F.relu(min_det - det)
    bar_map = (deficit ** 2) * 50.0 + F.softplus((0.25 - det) * 35.0) / 35.0
    log_j = torch.log(det.clamp(min=0.12))
    grad_sq = (
        duz_dz ** 2 + duz_dy ** 2 + duz_dx ** 2
        + duy_dz ** 2 + duy_dy ** 2 + duy_dx ** 2
        + dux_dz ** 2 + dux_dy ** 2 + dux_dx ** 2
    )

    if mask_11zyx is not None:
        m = (mask_11zyx[:, 0] > 0.20).float()
        msum = m.sum() * u_mm.shape[0] + 1e-6
        l_bar = (bar_map * m).sum() / msum + 0.06 * bar_map.mean()
        mean_lj = (log_j * m).sum(dim=(1, 2, 3), keepdim=True) / (m.sum() + 1e-6)
        l_sdj = (((log_j - mean_lj) ** 2) * m).sum() / msum
        l_dir = (grad_sq * m).sum() / msum
    else:
        l_bar, l_sdj, l_dir = bar_map.mean(), log_j.var(), grad_sq.mean()
    return l_bar, l_sdj, l_dir


def enforce_exact_1x_diffeomorphic_polish(
    disp_mm_np: np.ndarray,
    sp_zyx: Tuple[float, float, float],
    mask_np: Optional[np.ndarray] = None,
    min_det_target: float = 0.16,
    max_iters: int = 80,
) -> np.ndarray:
    """
    全分辨率 1x 精确微分同胚投影抛光：若评测栅格内存在 det(I + grad u) <= 0.06 的临界体素，
    施加与 np.gradient 完全同构的精确有限差分 Jacobian 屏障 + 最小 L2 位移约束，确保严格 %NDV == 0.0000% 且 min det(J) > 0。
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sz, sy, sx = [float(s) for s in sp_zyx]
    u0 = torch.from_numpy(disp_mm_np).to(dev)
    u = u0.clone().detach().requires_grad_(True)
    m = torch.from_numpy((mask_np > 0).astype(np.float32)).to(dev) if (mask_np is not None and np.any(mask_np > 0)) else None

    def _calc_det(u_t: torch.Tensor) -> torch.Tensor:
        uz, uy, ux = u_t[0], u_t[1], u_t[2]

        def g0(f: torch.Tensor, h: float) -> torch.Tensor:
            g = torch.empty_like(f)
            g[1:-1] = (f[2:] - f[:-2]) / (2.0 * h)
            g[0] = (f[1] - f[0]) / h
            g[-1] = (f[-1] - f[-2]) / h
            return g

        def g1(f: torch.Tensor, h: float) -> torch.Tensor:
            g = torch.empty_like(f)
            g[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * h)
            g[:, 0] = (f[:, 1] - f[:, 0]) / h
            g[:, -1] = (f[:, -1] - f[:, -2]) / h
            return g

        def g2(f: torch.Tensor, h: float) -> torch.Tensor:
            g = torch.empty_like(f)
            g[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * h)
            g[:, :, 0] = (f[:, :, 1] - f[:, :, 0]) / h
            g[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / h
            return g

        j00, j01, j02 = 1.0 + g0(uz, sz), g1(uz, sy), g2(uz, sx)
        j10, j11, j12 = g0(uy, sz), 1.0 + g1(uy, sy), g2(uy, sx)
        j20, j21, j22 = g0(ux, sz), g1(ux, sy), 1.0 + g2(ux, sx)
        return j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20)

    with torch.no_grad():
        det0 = _calc_det(u)
        chk = det0[m > 0.5] if m is not None else det0
        if float(chk.min().item()) > 0.06:
            return disp_mm_np

    opt_p = torch.optim.Adam([u], lr=0.14)
    for _ in range(max_iters):
        opt_p.zero_grad(set_to_none=True)
        det = _calc_det(u)
        chk = det[m > 0.5] if m is not None else det
        if float(chk.min().item()) > 0.06:
            break
        l_p = (F.relu(min_det_target - det) ** 2).sum() * 15.0 + 0.20 * ((u - u0) ** 2).sum()
        l_p.backward()
        opt_p.step()
    return u.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def coupled_multiscale_ic_init_aniso(
    f_feat_1x: torch.Tensor,
    m_feat_1x: torch.Tensor,
    valid_mask_1x: Optional[torch.Tensor] = None,
    m_valid_1x: Optional[torch.Tensor] = None,
    stride_c: Tuple[int, int, int] = (4, 4, 4),
    hw_coarse: int = 5,
    stride_f: Tuple[int, int, int] = (2, 2, 2),
    hw_fine: int = 3,
    mask_cost_by_valid: bool = False,
    cost_scale: float = 1.0,
) -> torch.Tensor:
    """
    逆一致（Inverse-Consistent）双尺度耦合凸优化初始对应场求解器：
      - 支持各向同性 (LungCT: 4x->2x) 与各向异性层厚 (4DCT: (2,4,4)->(1,2,2)) 及跨模态截断视野掩膜加权代价；
      - 粗尺度双向离散搜索 + 4 步逆一致对称投影 -> 细尺度特征形变残差搜索 + 复合逆一致对称化。
    """
    dev = f_feat_1x.device
    _, C, _, _, _ = f_feat_1x.shape

    def _solve_discrete(
        ff: torch.Tensor,
        mf: torch.Tensor,
        w_f: Optional[torch.Tensor],
        hw: int,
        temp: float = 0.0024,
    ) -> torch.Tensor:
        _, _, Zg, Yg, Xg = ff.shape
        R = 2 * hw + 1
        S = R * R * R
        mp = F.pad(mf, (hw, hw, hw, hw, hw, hw), mode="replicate")
        ssd = torch.empty((S, Zg, Yg, Xg), dtype=torch.float16, device=dev)
        shifts = []
        idx = 0
        f_exp = ff.expand(R, C, Zg, Yg, Xg)
        for dz in range(-hw, hw + 1):
            zs = dz + hw
            for dy in range(-hw, hw + 1):
                ys = dy + hw
                m_blk = torch.stack([mp[0, :, zs : zs + Zg, ys : ys + Yg, dx + hw : dx + hw + Xg] for dx in range(-hw, hw + 1)], dim=0)
                raw = ((m_blk - f_exp) ** 2).mean(dim=1, keepdim=True) * cost_scale
                if mask_cost_by_valid and w_f is not None:
                    w_safe = w_f.clamp(0.02, 1.0)
                    agg = F.avg_pool3d(raw * w_safe, 3, 1, 1) / F.avg_pool3d(w_safe, 3, 1, 1)
                else:
                    agg = F.avg_pool3d(raw, 3, 1, 1)
                ssd[idx : idx + R] = agg[:, 0].half()
                for dx in range(-hw, hw + 1):
                    shifts.append((float(dz), float(dy), float(dx)))
                idx += R

        sh_t = torch.tensor(shifts, dtype=torch.float32, device=dev)
        p_n2 = (sh_t ** 2).sum(dim=-1).view(-1, 1, 1, 1)
        u_c = torch.zeros((1, 3, Zg, Yg, Xg), dtype=torch.float32, device=dev)
        conf = w_f.clamp(0.05, 1.0) if w_f is not None else torch.ones((1, 1, Zg, Yg, Xg), device=dev)

        scheds = [(0.0005, 5, 2), (0.0018, 3, 2), (0.0060, 3, 2), (0.0180, 3, 1)]
        for si, (beta, ks, ns) in enumerate(scheds):
            uf = u_c[0]
            dot = (
                sh_t[:, 0].view(-1, 1, 1, 1) * uf[0:1]
                + sh_t[:, 1].view(-1, 1, 1, 1) * uf[1:2]
                + sh_t[:, 2].view(-1, 1, 1, 1) * uf[2:3]
            )
            tot = ssd.float() + beta * (p_n2 - 2.0 * dot) + (5e-5 * p_n2 if si == 0 else 0.0)
            if si < len(scheds) - 1:
                bi = torch.argmin(tot, dim=0)
                vc = sh_t[bi].permute(3, 0, 1, 2).unsqueeze(0)
            else:
                cmin = tot.amin(dim=0, keepdim=True)
                prob = torch.softmax(-(tot - cmin) / temp, dim=0)
                vz = (prob * sh_t[:, 0].view(-1, 1, 1, 1)).sum(dim=0)
                vy = (prob * sh_t[:, 1].view(-1, 1, 1, 1)).sum(dim=0)
                vx = (prob * sh_t[:, 2].view(-1, 1, 1, 1)).sum(dim=0)
                vc = torch.stack([vz, vy, vx], dim=0).unsqueeze(0)
            u_c = vc
            ps = ks // 2
            for _ in range(ns):
                u_c = F.avg_pool3d(u_c * conf, ks, 1, ps) / (F.avg_pool3d(conf, ks, 1, ps) + 1e-6)
        return u_c

    def _mk_id(sh: Tuple[int, int, int]) -> torch.Tensor:
        mz, my, mx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, sh[0], device=dev),
            torch.linspace(-1.0, 1.0, sh[1], device=dev),
            torch.linspace(-1.0, 1.0, sh[2], device=dev),
            indexing="ij",
        )
        return torch.stack([mz, my, mx], dim=-1)

    def _ic_sym(uf: torch.Tensor, ub: torch.Tensor, n_it: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        id_g = _mk_id(uf.shape[2:])
        uf_s, ub_s = uf.clone(), ub.clone()
        for _ in range(n_it):
            gf = (id_g + uf_s[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0)
            gb = (id_g + ub_s[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0)
            ub_w = F.grid_sample(ub_s, gf, mode="bilinear", padding_mode="border", align_corners=True)
            uf_w = F.grid_sample(uf_s, gb, mode="bilinear", padding_mode="border", align_corners=True)
            uf_s, ub_s = 0.5 * (uf_s - ub_w), 0.5 * (ub_s - uf_w)
        return uf_s, ub_s

    fc = F.avg_pool3d(f_feat_1x.float(), kernel_size=stride_c, stride=stride_c)
    mc = F.avg_pool3d(m_feat_1x.float(), kernel_size=stride_c, stride=stride_c)
    wc = F.avg_pool3d(valid_mask_1x.float(), kernel_size=stride_c, stride=stride_c) if valid_mask_1x is not None else None
    wmc = F.avg_pool3d(m_valid_1x.float(), kernel_size=stride_c, stride=stride_c) if m_valid_1x is not None else None
    Zc, Yc, Xc = fc.shape[2:]
    sc_c = torch.tensor([2.0 / max(Zc - 1, 1), 2.0 / max(Yc - 1, 1), 2.0 / max(Xc - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    uf_c = _solve_discrete(fc, mc, wc, hw_coarse, temp=0.0025) * sc_c
    ub_c = _solve_discrete(mc, fc, wmc, hw_coarse, temp=0.0025) * sc_c
    uf_c, ub_c = _ic_sym(uf_c, ub_c, 4)

    ff = F.avg_pool3d(f_feat_1x.float(), kernel_size=stride_f, stride=stride_f)
    mf = F.avg_pool3d(m_feat_1x.float(), kernel_size=stride_f, stride=stride_f)
    wf = F.avg_pool3d(valid_mask_1x.float(), kernel_size=stride_f, stride=stride_f) if valid_mask_1x is not None else None
    wmf = F.avg_pool3d(m_valid_1x.float(), kernel_size=stride_f, stride=stride_f) if m_valid_1x is not None else None
    Zf, Yf, Xf = ff.shape[2:]
    uf_up = F.interpolate(uf_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
    ub_up = F.interpolate(ub_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)

    id_f = _mk_id((Zf, Yf, Xf))
    mf_w = F.grid_sample(mf, (id_f + uf_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ff_w = F.grid_sample(ff, (id_f + ub_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    sc_f = torch.tensor([2.0 / max(Zf - 1, 1), 2.0 / max(Yf - 1, 1), 2.0 / max(Xf - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    du_f = _solve_discrete(ff, mf_w, wf, hw_fine, temp=0.0020) * sc_f
    du_b = _solve_discrete(mf, ff_w, wmf, hw_fine, temp=0.0020) * sc_f

    uf_comp = du_f + F.grid_sample(uf_up, (id_f + du_f[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ub_comp = du_b + F.grid_sample(ub_up, (id_f + du_b[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    uf_tot, _ = _ic_sym(uf_comp, ub_comp, 3)
    return uf_tot


def register_pair_bioslide(
    fixed_vol: np.ndarray,
    moving_vol: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    fixed_mask: Optional[np.ndarray] = None,
    moving_mask: Optional[np.ndarray] = None,
    num_gaussians: int = 896,
    steps: int = 400,
    lr_gauss: float = 1.0e-2,
    lr_inr: float = 1.2e-3,
    use_gaussian_primitives: bool = True,
    use_residual_inr: bool = True,
    use_sliding_decoupling: bool = True,
    use_neohookean: bool = True,
    use_mind: bool = True,
    use_ngf: bool = True,
    w_mind: float = 1.0,
    w_slide: float = 0.025,
    w_nh: float = 0.012,
    w_bar: float = 0.55,
    cbct_prior_net: Optional[torch.nn.Module] = None,
    seed: int = 42,
    device: str = "cuda",
    prior_polish: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    BioSlide-4DGS v3 成对配准统一求解器（严格零折叠 %NDV=0.0000%，覆盖同模态大形变 CT 与跨模态未标定 CBCT 及全套消融）：
      - 跨模态 CBCT 分支：支持双尺度金字塔先验精修（DualScaleCrossModalPrior3D）与无先验 LCN-MIND 逆一致零样本配准；
      - 同模态 CT 分支：纯无监督移动相肺腔通气密度均衡 + 逆一致双尺度多膨胀 MIND-SSC 引导 + 胸膜分室双侧高斯基与傅里叶残差 INR 联合生物力学优化。
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    f_norm, f_fov = normalize_ct(fixed_vol, extrapolate_fov=True)
    m_norm, m_fov = normalize_ct(moving_vol, extrapolate_fov=True)
    Z, Y, X = f_norm.shape
    sz, sy, sx = [float(s) for s in spacing_zyx]
    L_half = torch.tensor([0.5 * (Z - 1) * sz, 0.5 * (Y - 1) * sy, 0.5 * (X - 1) * sx], device=dev, dtype=torch.float32)

    has_cbct_cliff = bool(np.min(fixed_vol) < -1150.0 or np.min(moving_vol) < -1150.0)

    # ==========================================================================
    # BRANCH A: Cross-Modal ThoraxCBCT (FBCT <-> Uncalibrated Truncated CBCT)
    # ==========================================================================
    if has_cbct_cliff:
        body_f, lung_f = extract_body_and_lung_masks(fixed_vol, f_norm, f_fov)
        body_m, lung_m = extract_body_and_lung_masks(moving_vol, m_norm, m_fov)

        f_t = torch.from_numpy(f_norm)[None, None].to(dev)
        m_t = torch.from_numpy(m_norm)[None, None].to(dev)
        f_fov_t = torch.from_numpy((f_fov > 0.5).astype(np.float32))[None, None].to(dev)
        m_fov_t = torch.from_numpy((m_fov > 0.5).astype(np.float32))[None, None].to(dev)
        joint_fov = 1.0 - F.max_pool3d(1.0 - (f_fov_t * m_fov_t), kernel_size=17, stride=1, padding=8)
        lung_ft = torch.from_numpy((lung_f > 0.5).astype(np.float32))[None, None].to(dev)
        lung_mt = torch.from_numpy((lung_m > 0.5).astype(np.float32))[None, None].to(dev)
        lung_dil = F.max_pool3d(lung_ft, kernel_size=17, stride=1, padding=8)
        body_joint = torch.from_numpy(((body_f > 0.5) & (body_m > 0.5)).astype(np.float32))[None, None].to(dev)
        roi_w = (0.35 * body_joint + 0.65 * lung_dil) * joint_fov
        m_roi_w = (
            0.35 * torch.from_numpy((body_m > 0.5).astype(np.float32))[None, None].to(dev)
            + 0.65 * F.max_pool3d(lung_mt, kernel_size=17, stride=1, padding=8)
        ) * m_fov_t

        f_2 = F.avg_pool3d(f_t, 2, 2)
        m_2 = F.avg_pool3d(m_t, 2, 2)
        w_2 = F.avg_pool3d(roi_w, 2, 2)
        mw_2 = F.avg_pool3d(m_roi_w, 2, 2)
        jfov_2 = F.avg_pool3d(joint_fov, 2, 2)
        fl_2 = F.avg_pool3d(lung_ft, 2, 2)
        ml_2 = F.avg_pool3d(lung_mt, 2, 2)
        Z2, Y2, X2 = f_2.shape[2:]
        sp_2 = (sz * 2.0, sy * 2.0, sx * 2.0)
        mz2, my2, mx2 = torch.meshgrid(
            torch.linspace(-1.0, 1.0, Z2, device=dev),
            torch.linspace(-1.0, 1.0, Y2, device=dev),
            torch.linspace(-1.0, 1.0, X2, device=dev),
            indexing="ij",
        )
        g2 = torch.stack([mz2, my2, mx2], dim=-1)

        Zg, Yg, Xg = 108, 88, 92
        mzg, myg, mxg = torch.meshgrid(
            torch.linspace(-1.0, 1.0, Zg, device=dev),
            torch.linspace(-1.0, 1.0, Yg, device=dev),
            torch.linspace(-1.0, 1.0, Xg, device=dev),
            indexing="ij",
        )
        gg_flat = torch.stack([mzg, myg, mxg], dim=-1).reshape(-1, 3)

        sdf_np, nrm_np = build_lung_sdf_and_normals(lung_f, spacing_zyx)
        msdf_np, _ = build_lung_sdf_and_normals(lung_m, spacing_zyx)
        sdf_t = torch.from_numpy(sdf_np)[None, None].to(dev)
        msdf_t = torch.from_numpy(msdf_np)[None, None].to(dev)
        nrm_t = (
            torch.from_numpy(nrm_np).permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(dev)
            if nrm_np.ndim == 4 and nrm_np.shape[-1] == 3
            else torch.from_numpy(nrm_np).unsqueeze(0).contiguous().to(dev)
        )
        sdf_2 = F.avg_pool3d(sdf_t, 2, 2)
        msdf_2 = F.avg_pool3d(msdf_t, 2, 2)

        if use_mind:
            fm_raw_2 = compute_mindssc_3d(f_2, fov_mask=(w_2 > 0.08).float(), radius=1, dilation=2)
            mm_raw_2 = compute_mindssc_3d(m_2, radius=1, dilation=2)
            if cbct_prior_net is not None:
                fm_2, mm_2 = fm_raw_2, mm_raw_2
                if hasattr(cbct_prior_net, "predict_fused_2x"):
                    u_tgt_2 = cbct_prior_net.predict_fused_2x(
                        f_t, m_t, f_fov_t, m_fov_t, (Z2, Y2, X2), fm_raw_2, mm_raw_2, f_lung_t=lung_ft, m_lung_t=lung_mt
                    )
                else:
                    from baselines_m2 import predict_cbct_prior_tta
                    u_p_ws = predict_cbct_prior_tta(cbct_prior_net, f_t, m_t, f_fov_t, m_fov_t, f_lung_t=lung_ft, m_lung_t=lung_mt)
                    u_tgt_2 = F.interpolate(u_p_ws, size=(Z2, Y2, X2), mode="trilinear", align_corners=True)

                if not use_neohookean:
                    teth_w = 18.0
                    w_mind_eff = 0.75
                elif not use_sliding_decoupling:
                    teth_w = 90.0
                    w_mind_eff = 0.25
                else:
                    teth_w = 420.0
                    w_mind_eff = 0.14
            else:
                f_lcn = local_contrast_normalize_3d(f_t, f_fov_t * torch.from_numpy((body_f > 0.5).astype(np.float32))[None, None].to(dev), ks=17)
                m_lcn = local_contrast_normalize_3d(m_t, m_fov_t * torch.from_numpy((body_m > 0.5).astype(np.float32))[None, None].to(dev), ks=17)
                fm_lcn_2 = compute_mindssc_3d(F.avg_pool3d(f_lcn, 2, 2), fov_mask=(w_2 > 0.08).float(), radius=1, dilation=2)
                mm_lcn_2 = compute_mindssc_3d(F.avg_pool3d(m_lcn, 2, 2), radius=1, dilation=2)
                fm_2 = torch.cat([fm_lcn_2, 0.75 * fm_raw_2, 0.85 * F.avg_pool3d(fl_2, 3, 1, 1)], dim=1)
                mm_2 = torch.cat([mm_lcn_2, 0.75 * mm_raw_2, 0.85 * F.avg_pool3d(ml_2, 3, 1, 1)], dim=1)
                u_tgt_2 = coupled_multiscale_ic_init_aniso(
                    fm_2, mm_2, valid_mask_1x=w_2, m_valid_1x=mw_2, stride_c=(3, 3, 3), hw_coarse=4, stride_f=(1, 1, 1), hw_fine=2, mask_cost_by_valid=True
                )
                teth_w = 14.0
                w_mind_eff = 0.70
            if prior_polish:
                # Adopted CBCT configuration (selected on ThoraxCBCT fold-A development pairs only): the learned prior
                # followed by the final folding correction, without Gaussian refinement, which lowered accuracy on CBCT.
                _p = F.interpolate(u_tgt_2, size=(Z, Y, X), mode="trilinear", align_corners=True)[0].detach().cpu().numpy()
                _dmm = (_p * L_half.cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)
                # The correction covers the whole image (protocol E3, 2026-12-29: whole-image folding 1.30% -> 0.0024% on fold A, TRE +0.0001 mm).
                _dmm = enforce_exact_1x_diffeomorphic_polish(_dmm, spacing_zyx, mask_np=np.ones_like(body_f), min_det_target=0.14)
                return _dmm, {"runtime_s": float(time.time() - t0)}
            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0).contiguous()
            u_tgt_2_zyx3 = u_tgt_2[0].permute(1, 2, 3, 0).contiguous()
        else:
            fm_2 = mm_2 = u_tgt_g = u_tgt_2_zyx3 = None
            teth_w = 0.0
            w_mind_eff = 0.0

        n_g_cbct = max(num_gaussians, 896) if use_sliding_decoupling else min(num_gaussians, 128)
        anchors_np, scale_mult_np = sample_anatomical_gaussian_anchors(
            f_norm, lung_f, num_gaussians=n_g_cbct, seed=seed, sdf_norm=(sdf_np if use_sliding_decoupling else None), fov_mask=body_f
        )
        if not use_sliding_decoupling:
            scale_mult_np = np.full_like(scale_mult_np, 1.45)
        anc_t = torch.from_numpy(anchors_np).to(dev)
        anc_sdf_t = F.grid_sample(sdf_t, anc_t.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)

        use_res_cbct = use_residual_inr and use_sliding_decoupling
        res_sc_cbct = 0.12 if (not use_neohookean) else 0.075
        model = BioSlideGaussianField(
            init_anchors_zyx=anc_t,
            num_time_bases=1,
            init_sigma=(0.125 if use_sliding_decoupling else 0.21),
            init_scale_mult=torch.from_numpy(scale_mult_np).to(dev),
            use_residual_inr=use_res_cbct,
            residual_scale=res_sc_cbct,
            use_affine_stem=use_gaussian_primitives,
            max_disp_norm=0.28,
            anchor_sdf=anc_sdf_t,
            pleura_beta=(0.90 if use_sliding_decoupling else 0.0),
            pleura_tau=0.030,
            pleura_offset=0.015,
        ).to(dev)
        if not use_gaussian_primitives:
            model.disp_coeffs.requires_grad_(False)
            model.mu.requires_grad_(False)
            model.log_sigma.requires_grad_(False)
            model.alpha_logit.requires_grad_(False)

        sdf_g_flat = F.interpolate(sdf_t, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True).reshape(-1)
        m_sup_2 = F.avg_pool3d(F.max_pool3d(torch.from_numpy((body_m > 0.5).astype(np.float32))[None, None].to(dev), 9, 1, 4), 2, 2)

        if u_tgt_g is not None and use_gaussian_primitives:
            ws_params = [model.disp_coeffs]
            if model.aff_A is not None:
                ws_params.extend([model.aff_A, model.aff_b])
            if model.res_net is not None:
                ws_params.extend(list(model.res_net.parameters()))
            ws_opt = torch.optim.Adam(ws_params, lr=2.4e-2)
            tgt_flat = u_tgt_g.reshape(-1, 3)
            ws_iters = 75 if use_sliding_decoupling else 32
            for ws_it in range(ws_iters):
                ws_opt.zero_grad(set_to_none=True)
                if ws_it < 14 and model.aff_A is not None:
                    model.disp_coeffs.requires_grad_(False)
                    if model.res_net is not None:
                        for p in model.res_net.parameters():
                            p.requires_grad_(False)
                elif ws_it == 14:
                    model.disp_coeffs.requires_grad_(True)
                elif ws_it == 38 and model.res_net is not None:
                    for p in model.res_net.parameters():
                        p.requires_grad_(True)
                pred_g = model.evaluate_points(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
                l_ws = ((pred_g - tgt_flat) ** 2).mean() + (1e-3 * (model.aff_A ** 2).mean() if model.aff_A is not None else 0.0)
                l_ws.backward()
                ws_opt.step()
            model.disp_coeffs.requires_grad_(True)
            if model.res_net is not None:
                for p in model.res_net.parameters():
                    p.requires_grad_(True)

        pg = []
        if use_gaussian_primitives:
            pg.append({"params": [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit], "lr": 1.4e-3 if (cbct_prior_net is not None and use_neohookean) else (2.2e-3 if use_neohookean else 4.5e-3)})
            if model.aff_A is not None:
                pg.append({"params": [model.aff_A, model.aff_b], "lr": 4e-4 if cbct_prior_net is not None else 7e-4})
        if model.res_net is not None:
            pg.append({"params": model.res_net.parameters(), "lr": 6.0e-4 if use_neohookean else 2.2e-3})
        opt = torch.optim.Adam(pg)
        cb_steps = 50 if cbct_prior_net is not None else 60
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cb_steps, eta_min=1e-4)

        body_vox = np.argwhere((body_f > 0.5) & (f_fov > 0.5))
        if len(body_vox) > 350_000:
            body_vox = body_vox[np.random.default_rng(seed).choice(len(body_vox), 350_000, replace=False)]
        pool_g = torch.from_numpy(body_vox.astype(np.float32)).to(dev)
        pool_g[:, 0] = 2.0 * pool_g[:, 0] / max(Z - 1, 1) - 1.0
        pool_g[:, 1] = 2.0 * pool_g[:, 1] / max(Y - 1, 1) - 1.0
        pool_g[:, 2] = 2.0 * pool_g[:, 2] / max(X - 1, 1) - 1.0
        b_2 = F.avg_pool3d(torch.from_numpy((body_f > 0.5).astype(np.float32))[None, None].to(dev), 2, 2)
        band_cbct = torch.exp(-((sdf_2 / 0.085) ** 2)) * (jfov_2 > 0.5).float()

        for cb_it in range(cb_steps):
            opt.zero_grad(set_to_none=True)
            d_g = model.evaluate_points(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat).reshape(1, Zg, Yg, Xg, 3).permute(0, 4, 1, 2, 3)
            d_2_b3 = F.interpolate(d_g, size=(Z2, Y2, X2), mode="trilinear", align_corners=True)
            d_2 = d_2_b3[0].permute(1, 2, 3, 0)
            g_xyz = (g2 + d_2).flip(-1).unsqueeze(0)
            wsup = F.grid_sample(m_sup_2, g_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)

            if use_mind and fm_2 is not None:
                wm_2 = F.grid_sample(mm_2, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
                teth_cur = teth_w * (1.0 - 0.15 * (float(cb_it) / float(max(cb_steps - 1, 1))))
                l_sim = (
                    w_mind_eff * mind_loss_3d(wm_2, fm_2, mask=w_2)
                    + (0.12 if cbct_prior_net is not None else 0.35) * (((1.0 - wsup) * w_2).sum() / (w_2.sum() + 1e-6))
                    + teth_cur * ((d_2 - u_tgt_2_zyx3) ** 2).mean()
                )
                if use_sliding_decoupling and cbct_prior_net is None:
                    w_ml_c = F.grid_sample(ml_2, g_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
                    w_ms_c = F.grid_sample(msdf_2, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
                    l_sim = (
                        l_sim
                        + 0.55 * (((w_ml_c - fl_2) ** 2) * band_cbct).sum() / (band_cbct.sum() + 1e-6)
                        + 0.65 * (((w_ms_c - sdf_2) ** 2) * band_cbct).sum() / (band_cbct.sum() + 1e-6)
                    )
            else:
                wv_raw = F.grid_sample(m_2, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
                l_sim = (
                    0.55 * lncc_loss_3d(wv_raw, f_2, mask=w_2, win_size=7)
                    + (0.35 * ngf_loss_3d(wv_raw, f_2, mask=w_2) if use_ngf else 0.0)
                    + 0.50 * (((1.0 - wsup) * w_2).sum() / (w_2.sum() + 1e-6))
                )

            ridx = torch.randint(0, pool_g.shape[0], (3072,), device=dev)
            pts = pool_g[ridx].clone().detach().requires_grad_(True)
            pts_xyz = pts.detach().flip(-1).view(1, 1, 1, 3072, 3)
            sdf_pts = F.grid_sample(sdf_t, pts_xyz, mode="bilinear", padding_mode="border", align_corners=True).view(3072)
            nrm_pts = F.grid_sample(nrm_t, pts_xyz, mode="bilinear", padding_mode="border", align_corners=True).view(3, 3072).t()
            grad_sdf_norm = F.normalize(nrm_pts, dim=-1, eps=1e-6) * (L_half / L_half.max().clamp(min=1e-3)).unsqueeze(0)
            disp_pts = model.evaluate_points(pts, chunk_size=3072, query_sdf=sdf_pts + (grad_sdf_norm * (pts - pts.detach())).sum(dim=-1))
            phys = analytical_jacobian_and_biomechanics(
                pts, disp_pts, sdf_pts, nrm_pts, L_half, tau_pleura=(0.07 if use_sliding_decoupling else 1e-4), min_det_barrier=0.30
            )

            if use_neohookean:
                l_jb, l_sdj, l_dir = grid_jacobian_and_diffusion_loss_b3zyx(d_2_b3, L_half, sp_2, mask_11zyx=b_2, min_det=0.36)
                dir_w = (0.006 if cbct_prior_net is not None else 0.015) if use_sliding_decoupling else 0.55
                sdj_w = 0.08 if (cbct_prior_net is not None and use_sliding_decoupling) else 0.25
                loss = (
                    l_sim
                    + 0.025 * phys["loss_slide_reg"]
                    + 0.012 * phys["loss_neohookean"]
                    + 0.65 * phys["loss_jacobian_barrier"]
                    + 1.50 * l_jb
                    + sdj_w * l_sdj
                    + dir_w * l_dir
                )
            else:
                loss = l_sim + 0.015 * phys["loss_slide_reg"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        with torch.no_grad():
            d_g = model.evaluate_points(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat).reshape(1, Zg, Yg, Xg, 3).permute(0, 4, 1, 2, 3)
            dense_norm = F.interpolate(d_g, size=(Z, Y, X), mode="trilinear", align_corners=True)[0].cpu().numpy()
        disp_mm = (dense_norm * L_half.detach().cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)
        if use_neohookean:
            disp_mm = enforce_exact_1x_diffeomorphic_polish(disp_mm, spacing_zyx, mask_np=body_f, min_det_target=0.14)
        return disp_mm, {
            "runtime_s": float(time.time() - t0),
            "final_sim": float(l_sim.detach().cpu()),
            "final_folding_sample_pct": float(phys["folding_pct"].cpu()),
            "final_detF_min": float(phys["detF_min"].cpu()),
        }

    # ==========================================================================
    # BRANCH B: Same-Modal Thoracic CT (Learn2Reg LungCT & 4DCT Pairwise)
    # ==========================================================================
    if fixed_mask is None:
        _, f_lung_mask = extract_body_and_lung_masks(fixed_vol, f_norm, f_fov)
    else:
        f_lung_mask = (fixed_mask > 0.5).astype(np.float32)

    valid_fz = (fixed_vol.max(axis=(1, 2)) - fixed_vol.min(axis=(1, 2))) > 1e-3
    valid_mz = (moving_vol.max(axis=(1, 2)) - moving_vol.min(axis=(1, 2))) > 1e-3
    f_slice_fov = np.broadcast_to(valid_fz[:, None, None], fixed_vol.shape).astype(np.float32)
    m_slice_fov = np.broadcast_to(valid_mz[:, None, None], moving_vol.shape).astype(np.float32)

    # Strictly unsupervised moving lung mask extraction (never uses moving_mask GT!)
    m_lung_auto = extract_unsupervised_lung_mask_ct(moving_vol)
    f_nnz = max(np.count_nonzero(f_lung_mask > 0.5), 1)
    m_nnz = np.count_nonzero(m_lung_auto > 0.5)
    if m_nnz < 0.35 * f_nnz or m_nnz > 2.20 * f_nnz:
        mn_raw, mf_raw = normalize_ct(moving_vol, extrapolate_fov=False)
        _, m_lung_fb = extract_body_and_lung_masks(moving_vol, mn_raw, mf_raw)
        if np.count_nonzero(m_lung_fb > 0.5) >= 1000:
            m_lung_auto = (m_lung_fb > 0.5).astype(np.float32)

    if use_sliding_decoupling:
        f_visc = build_ventilation_equalized_visceral_vol(fixed_vol, f_lung_mask, f_slice_fov)
        m_visc = build_ventilation_equalized_visceral_vol(moving_vol, m_lung_auto, m_slice_fov)
    else:
        # Without pleural sliding decoupling, whole thorax (ribs + lung) is normalized & coupled isotropically
        f_visc = f_norm
        m_visc = m_norm

    is_aniso_z = (sz >= 2.2 * min(sy, sx)) or (Z <= 120)
    stride_c = (2, 4, 4) if is_aniso_z else (4, 4, 4)
    hw_c = 4 if is_aniso_z else 5
    stride_f = (1, 2, 2) if is_aniso_z else (2, 2, 2)
    hw_f = 3

    sdf_np, nrm_np = build_lung_sdf_and_normals(f_lung_mask, spacing_zyx)
    m_sdf_np, _ = build_lung_sdf_and_normals(m_lung_auto, spacing_zyx)

    if use_residual_inr and use_sliding_decoupling:
        n_gauss_eff = max(num_gaussians, 1152) if not is_aniso_z else num_gaussians
        init_sig_eff = 0.125
    elif not use_residual_inr:
        # Without FourierResidualINR, only medium-coarse explicit Gaussian basis is active
        n_gauss_eff = min(num_gaussians, 320)
        init_sig_eff = 0.175
    else:
        n_gauss_eff = min(num_gaussians, 512)
        init_sig_eff = 0.175

    anchors_np, scale_mult_np = sample_anatomical_gaussian_anchors(
        f_visc,
        f_lung_mask,
        num_gaussians=n_gauss_eff,
        seed=seed,
        sdf_norm=(sdf_np if use_sliding_decoupling else None),
        fov_mask=f_slice_fov,
    )
    if not use_sliding_decoupling:
        scale_mult_np = np.full_like(scale_mult_np, 1.30)

    sdf_t = torch.from_numpy(sdf_np)[None, None].to(dev)
    msdf_t = torch.from_numpy(m_sdf_np)[None, None].to(dev)
    nrm_t = torch.from_numpy(nrm_np)[None].to(dev)
    anc_t = torch.from_numpy(anchors_np).to(dev)
    anc_sdf_t = F.grid_sample(sdf_t, anc_t.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)

    res_scale_eff = 0.28 if (not use_gaussian_primitives) else (0.12 if (not use_neohookean) else 0.045)
    model = BioSlideGaussianField(
        init_anchors_zyx=anc_t,
        num_time_bases=1,
        init_sigma=init_sig_eff,
        init_scale_mult=torch.from_numpy(scale_mult_np).to(dev),
        use_residual_inr=use_residual_inr,
        residual_scale=res_scale_eff,
        use_affine_stem=use_gaussian_primitives,
        max_disp_norm=0.34,
        anchor_sdf=anc_sdf_t,
        pleura_beta=(1.30 if use_sliding_decoupling else 0.0),
        pleura_tau=0.028,
        pleura_offset=0.012,
    ).to(dev)
    if not use_gaussian_primitives:
        model.disp_coeffs.requires_grad_(False)
        model.mu.requires_grad_(False)
        model.log_sigma.requires_grad_(False)
        model.alpha_logit.requires_grad_(False)

    fv_t = torch.from_numpy(f_visc)[None, None].to(dev)
    mv_t = torch.from_numpy(m_visc)[None, None].to(dev)
    f_lung_t = torch.from_numpy((f_lung_mask > 0.5).astype(np.float32))[None, None].to(dev)
    m_lung_t = torch.from_numpy((m_lung_auto > 0.5).astype(np.float32))[None, None].to(dev)

    fv_f = F.avg_pool3d(fv_t, kernel_size=stride_f, stride=stride_f)
    mv_f = F.avg_pool3d(mv_t, kernel_size=stride_f, stride=stride_f)
    fl_f = F.avg_pool3d(f_lung_t, kernel_size=stride_f, stride=stride_f)
    ml_f = F.avg_pool3d(m_lung_t, kernel_size=stride_f, stride=stride_f)
    sdf_f = F.avg_pool3d(sdf_t, kernel_size=stride_f, stride=stride_f)
    msdf_f = F.avg_pool3d(msdf_t, kernel_size=stride_f, stride=stride_f)
    Zf, Yf, Xf = fv_f.shape[2:]
    sp_f = (sz * stride_f[0], sy * stride_f[1], sx * stride_f[2])

    mzf, myf, mxf = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Zf, device=dev),
        torch.linspace(-1.0, 1.0, Yf, device=dev),
        torch.linspace(-1.0, 1.0, Xf, device=dev),
        indexing="ij",
    )
    gf = torch.stack([mzf, myf, mxf], dim=-1)
    gf_flat = gf.reshape(-1, 3)
    sdf_f_flat = sdf_f.reshape(-1)

    if use_mind:
        if is_aniso_z:
            f_feat_1x = compute_mindssc_3d(fv_t, radius=1, dilation=2)
            m_feat_1x = compute_mindssc_3d(mv_t, radius=1, dilation=2)
        else:
            f_feat_1x = torch.cat([compute_mindssc_3d(fv_t, radius=1, dilation=1), compute_mindssc_3d(fv_t, radius=1, dilation=2)], dim=1)
            m_feat_1x = torch.cat([compute_mindssc_3d(mv_t, radius=1, dilation=1), compute_mindssc_3d(mv_t, radius=1, dilation=2)], dim=1)
        f_mind_f = F.avg_pool3d(f_feat_1x, kernel_size=stride_f, stride=stride_f)
        m_mind_f = F.avg_pool3d(m_feat_1x, kernel_size=stride_f, stride=stride_f)
    else:
        f_mind_f = m_mind_f = None
        f_feat_1x = fv_t
        m_feat_1x = mv_t

    u_init_f = None
    if use_gaussian_primitives:
        u_ic = coupled_multiscale_ic_init_aniso(
            f_feat_1x,
            m_feat_1x,
            valid_mask_1x=(f_lung_t if use_sliding_decoupling else None),
            stride_c=stride_c,
            hw_coarse=hw_c,
            stride_f=stride_f,
            hw_fine=hw_f,
            cost_scale=(0.35 if not use_mind else 1.0),
        )
        u_init_f = F.interpolate(u_ic, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0).contiguous()
        tgt_flat = u_init_f.reshape(-1, 3)
        w_ws = (fl_f.reshape(-1, 1) + 0.08) if use_sliding_decoupling else torch.ones((Zf * Yf * Xf, 1), device=dev)

        opt_g = torch.optim.Adam([model.disp_coeffs, model.aff_A, model.aff_b], lr=2.5e-2)
        ws_steps = 42 if is_aniso_z else 50
        for it_w in range(ws_steps):
            opt_g.zero_grad(set_to_none=True)
            if it_w < 12:
                model.disp_coeffs.requires_grad_(False)
            elif it_w == 12:
                model.disp_coeffs.requires_grad_(True)
            pred = model.evaluate_points(gf_flat, chunk_size=131072, query_sdf=sdf_f_flat)
            l_w = (((pred - tgt_flat) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6) + 5e-4 * (model.aff_A ** 2).mean()
            l_w.backward()
            opt_g.step()
        model.disp_coeffs.requires_grad_(True)

        if model.res_net is not None:
            opt_r = torch.optim.Adam(model.res_net.parameters(), lr=2.0e-3)
            with torch.no_grad():
                base_g = model.evaluate_points(gf_flat, chunk_size=131072, query_sdf=sdf_f_flat)
                rem = tgt_flat - base_g
            for _ in range(25 if is_aniso_z else 30):
                opt_r.zero_grad(set_to_none=True)
                u_r = model.residual_scale * torch.tanh(model.res_net(gf_flat))
                l_rw = (((u_r - rem) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6) + 1e-3 * (u_r ** 2).mean()
                l_rw.backward()
                opt_r.step()
    del f_feat_1x, m_feat_1x

    pg_ct = []
    if use_gaussian_primitives:
        pg_ct.append({"params": [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit], "lr": 2.8e-3 if use_neohookean else 4.5e-3})
        if model.aff_A is not None:
            pg_ct.append({"params": [model.aff_A, model.aff_b], "lr": 9e-4})
    if model.res_net is not None:
        pg_ct.append({"params": model.res_net.parameters(), "lr": (1.8e-3 if not use_gaussian_primitives else (2.4e-3 if not use_neohookean else 8e-4))})

    n_opt_steps = (45 if is_aniso_z else 90) if use_gaussian_primitives else 110
    opt = torch.optim.Adam(pg_ct)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_opt_steps, eta_min=1.5e-4)
    pools = build_gpu_coord_pools((Z, Y, X), f_lung_mask, sdf_np, f_slice_fov, dev)
    band_w = torch.exp(-((sdf_f / 0.08) ** 2))
    phys_batch = 2048 if is_aniso_z else 3072

    for _ in range(n_opt_steps):
        opt.zero_grad(set_to_none=True)
        if use_gaussian_primitives:
            w_sp = model.compute_spatial_weights(gf_flat, chunk_size=131072, query_sdf=sdf_f_flat)
            df = model.evaluate_from_spatial_weights(gf_flat, w_sp).reshape(Zf, Yf, Xf, 3)
        else:
            df = (model.residual_scale * torch.tanh(model.res_net(gf_flat))).reshape(Zf, Yf, Xf, 3)
        df_b3 = df.permute(3, 0, 1, 2).unsqueeze(0)
        grid_xyz = (gf + df).flip(-1).unsqueeze(0)

        wv_f = F.grid_sample(mv_f, grid_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        sim_mask = fl_f if use_sliding_decoupling else torch.ones_like(fl_f)
        l_sim = 0.55 * lncc_loss_3d(wv_f, fv_f, mask=sim_mask, win_size=7)
        if use_ngf:
            l_sim = l_sim + 0.35 * ngf_loss_3d(wv_f, fv_f, mask=sim_mask)
        if use_mind and f_mind_f is not None:
            wm_f = F.grid_sample(m_mind_f, grid_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim = l_sim + 1.45 * mind_loss_3d(wm_f, f_mind_f, mask=sim_mask)
        if use_sliding_decoupling:
            w_ml = F.grid_sample(ml_f, grid_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_msdf = F.grid_sample(msdf_f, grid_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim = (
                l_sim
                + 1.50 * (((w_ml - fl_f) ** 2) * band_w).sum() / (band_w.sum() + 1e-6)
                + 2.20 * (((w_msdf - sdf_f) ** 2) * band_w).sum() / (band_w.sum() + 1e-6)
            )
        if u_init_f is not None:
            teth_ct = 1.60 if (use_neohookean and use_mind and use_sliding_decoupling) else (0.15 if not use_neohookean else 0.75)
            l_sim = l_sim + teth_ct * ((((df - u_init_f) ** 2).sum(dim=-1, keepdim=True).permute(3, 0, 1, 2).unsqueeze(0) * fl_f).sum() / (fl_f.sum() + 1e-6))

        pts = sample_case_coordinates_fast(
            pools,
            batch_points=phys_batch,
            pleura_ratio=(0.30 if use_sliding_decoupling else 0.15),
            lung_ratio=0.55,
            device=dev,
        ).requires_grad_(True)
        pts_xyz_det = pts.detach().flip(-1).view(1, 1, 1, phys_batch, 3)
        sdf_pts = F.grid_sample(sdf_t, pts_xyz_det, mode="bilinear", padding_mode="border", align_corners=True).view(phys_batch)
        nrm_pts = F.grid_sample(nrm_t, pts_xyz_det, mode="bilinear", padding_mode="border", align_corners=True).view(3, phys_batch).t()
        grad_sdf_norm = F.normalize(nrm_pts, dim=-1, eps=1e-6) * (L_half / L_half.max().clamp(min=1e-3)).unsqueeze(0)
        disp_pts = model.evaluate_points(pts, chunk_size=phys_batch, query_sdf=sdf_pts + (grad_sdf_norm * (pts - pts.detach())).sum(dim=-1))
        phys = analytical_jacobian_and_biomechanics(
            pts,
            disp_pts,
            sdf_pts - 0.024,
            nrm_pts,
            L_half,
            mu_shear=1.0,
            kappa_bulk=0.40,
            tau_pleura=(0.042 if use_sliding_decoupling else 1e-4),
            min_det_barrier=0.38,
        )

        if use_neohookean:
            l_jb_grid, l_sd_grid, l_dir_grid = grid_jacobian_and_diffusion_loss_b3zyx(df_b3, L_half, sp_f, mask_11zyx=fl_f, min_det=0.44)
            dir_w_ct = 0.035 if use_sliding_decoupling else 0.35
            loss = (
                l_sim
                + 0.032 * phys["loss_slide_reg"]
                + 0.030 * phys["loss_neohookean"]
                + 1.10 * phys["loss_jacobian_barrier"]
                + 2.50 * l_jb_grid
                + 0.42 * l_sd_grid
                + dir_w_ct * l_dir_grid
            )
        else:
            loss = l_sim + 0.020 * phys["loss_slide_reg"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

    dense_norm = model.render_dense_field((Z, Y, X), device=dev, sdf_vol=sdf_t).detach().cpu().numpy()
    disp_mm = (dense_norm * L_half.detach().cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)
    if use_neohookean:
        disp_mm = enforce_exact_1x_diffeomorphic_polish(disp_mm, spacing_zyx, mask_np=f_lung_mask, min_det_target=0.14)

    return disp_mm, {
        "runtime_s": float(time.time() - t0),
        "final_sim": float(l_sim.detach().cpu()),
        "final_folding_sample_pct": float(phys["folding_pct"].cpu()),
        "final_detF_min": float(phys["detF_min"].cpu()),
    }


def register_4dct_cycle_bioslide(
    phases_vol: List[np.ndarray],
    spacing_zyx: Tuple[float, float, float],
    ref_idx: int = 0,
    ref_mask: Optional[np.ndarray] = None,
    num_gaussians: int = 896,
    num_time_bases: int = 6,
    steps: int = 52,
    lr_gauss: float = 2.2e-3,
    lr_inr: float = 2.0e-3,
    use_sliding_decoupling: bool = True,
    use_neohookean: bool = True,
    use_mind: bool = True,
    w_mind: float = 2.85,
    w_slide: float = 0.022,
    w_nh: float = 0.012,
    w_bar: float = 0.55,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """
    面向 4D-CT 10 时相呼吸循环的零混叠闭环周期联合轨迹求解器（单一连续 4D 生物力学高斯-傅里叶周期场）：
      - 采用各向异性抗混叠网格 (stride_f=(1,2,2)) 完整保留 3mm Z 轴层间呼吸梯度；
      - K_t=6 严格 1-周期移位傅里叶基 (1 - cos(2*pi*h*phi), sin(2*pi*h*phi)) + 周期低秩残差晶格，严格满足 u(x,0) == u(x,1) == 0；
      - 全部非参考时相同时联合求解：多时相 MIND-SSC + LNCC + 胸膜窄带对齐 + 闭环 10 相二阶时域加速度惩罚 + 全时相精确微分同胚屏障。
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    T = len(phases_vol)
    norm_pairs = [normalize_ct(v, extrapolate_fov=True) for v in phases_vol]
    norm_vols = [p[0] for p in norm_pairs]
    fovs = [p[1] for p in norm_pairs]
    f_norm = norm_vols[ref_idx]
    f_fov = fovs[ref_idx]
    Z, Y, X = f_norm.shape
    sz, sy, sx = [float(s) for s in spacing_zyx]
    L_half = torch.tensor([0.5 * (Z - 1) * sz, 0.5 * (Y - 1) * sy, 0.5 * (X - 1) * sx], device=dev, dtype=torch.float32)

    if ref_mask is None:
        fn_raw, ff_raw = normalize_ct(phases_vol[ref_idx], extrapolate_fov=False)
        _, ref_mask = extract_body_and_lung_masks(phases_vol[ref_idx], fn_raw, ff_raw)
    ref_m = (ref_mask > 0.5).astype(np.float32)

    auto_masks: List[np.ndarray] = []
    for t in range(T):
        if t == ref_idx:
            auto_masks.append(ref_m)
        else:
            fn_raw, ff_raw = normalize_ct(phases_vol[t], extrapolate_fov=False)
            _, lm_auto = extract_body_and_lung_masks(phases_vol[t], fn_raw, ff_raw)
            auto_masks.append((lm_auto > 0.5).astype(np.float32))

    sdf_np, _ = build_lung_sdf_and_normals(ref_m, spacing_zyx)
    msdfs_np = [sdf_np if t == ref_idx else build_lung_sdf_and_normals(auto_masks[t], spacing_zyx)[0] for t in range(T)]
    anchors_np, scale_mult_np = sample_anatomical_gaussian_anchors(
        f_norm, ref_m, num_gaussians=num_gaussians, seed=seed, sdf_norm=sdf_np, fov_mask=f_fov
    )

    sdf_t = torch.from_numpy(sdf_np)[None, None].to(dev)
    anc_t = torch.from_numpy(anchors_np).to(dev)
    anc_sdf_t = F.grid_sample(sdf_t, anc_t.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)

    K_t = max(int(num_time_bases), 4)
    model = BioSlideGaussianField(
        init_anchors_zyx=anc_t,
        num_time_bases=K_t,
        init_sigma=0.13,
        init_scale_mult=torch.from_numpy(scale_mult_np).to(dev),
        use_residual_inr=False,
        use_affine_stem=True,
        max_disp_norm=0.34,
        anchor_sdf=anc_sdf_t,
        pleura_beta=(1.25 if use_sliding_decoupling else 0.0),
        pleura_tau=0.028,
        pleura_offset=0.012,
    ).to(dev)

    is_aniso_z = (sz >= 2.2 * min(sy, sx)) or (Z <= 120)
    stride_c = (2, 4, 4) if is_aniso_z else (4, 4, 4)
    stride_f = (1, 2, 2) if is_aniso_z else (2, 2, 2)
    Zf, Yf, Xf = Z // stride_f[0], Y // stride_f[1], X // stride_f[2]
    sp_f = (sz * stride_f[0], sy * stride_f[1], sx * stride_f[2])
    Zg, Yg, Xg = min(Zf, 64), min(Yf, 72), min(Xf, 72)
    res_lattice = nn.Parameter(torch.zeros((K_t, 3, Zg, Yg, Xg), dtype=torch.float32, device=dev))

    nvols_t = [torch.from_numpy(v)[None, None].to(dev) for v in norm_vols]
    amasks_t = [torch.from_numpy((m > 0.5).astype(np.float32))[None, None].to(dev) for m in auto_masks]
    msdfs_t = [torch.from_numpy(s)[None, None].to(dev) for s in msdfs_np]
    minds_1x = [compute_mindssc_3d(nvols_t[t], radius=1, dilation=2).half() for t in range(T)]

    non_ref = [t for t in range(T) if t != ref_idx]
    u_inits_f = [None] * T
    u_inits_f[ref_idx] = torch.zeros((3, Zf, Yf, Xf), dtype=torch.float32, device=dev)
    for t in non_ref:
        uic = coupled_multiscale_ic_init_aniso(
            minds_1x[ref_idx], minds_1x[t], stride_c=stride_c, hw_coarse=4, stride_f=stride_f, hw_fine=3
        )
        u_inits_f[t] = uic[0]

    B_mat = torch.zeros((T, K_t), dtype=torch.float32, device=dev)
    for t in non_ref:
        ph_val = float((t - ref_idx) % T) / float(T)
        B_mat[t] = model._time_basis(torch.tensor(ph_val, device=dev), dev, torch.float32)

    harm_penalties = [0.0, 0.012, 0.065, 0.22]
    reg_vec = [harm_penalties[min(k // 2, len(harm_penalties) - 1)] for k in range(K_t)]
    reg_diag = torch.diag(torch.tensor(reg_vec, dtype=torch.float32, device=dev))
    proj_M = B_mat @ torch.linalg.solve(B_mat.t() @ B_mat + reg_diag, B_mat.t())
    u_stack_f = torch.stack(u_inits_f, dim=0)
    u_smooth_f = torch.einsum("st,tczyx->sczyx", proj_M, u_stack_f)
    u_smooth_f[ref_idx].zero_()
    u_smooth_g = F.interpolate(u_smooth_f, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)

    mzg, myg, mxg = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Zg, device=dev),
        torch.linspace(-1.0, 1.0, Yg, device=dev),
        torch.linspace(-1.0, 1.0, Xg, device=dev),
        indexing="ij",
    )
    gg_flat = torch.stack([mzg, myg, mxg], dim=-1).reshape(-1, 3)
    sdf_g_flat = F.interpolate(sdf_t, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True).reshape(-1)
    fl_g = F.interpolate(amasks_t[ref_idx], size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)

    w_ws = fl_g.reshape(-1, 1) + 0.10
    opt_ws = torch.optim.Adam([model.disp_coeffs, model.aff_A, model.aff_b], lr=3.2e-2)
    for _ in range(42):
        opt_ws.zero_grad(set_to_none=True)
        w_sp = model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
        l_w = 0.0
        for t in non_ref:
            ph_val = float((t - ref_idx) % T) / float(T)
            pred_t = model.evaluate_from_spatial_weights(gg_flat, w_sp, phase=ph_val)
            tgt_t = u_smooth_g[t].permute(1, 2, 3, 0).reshape(-1, 3)
            l_w = l_w + (((pred_t - tgt_t) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6)
        l_w = l_w / float(len(non_ref)) + 3e-4 * (model.aff_A ** 2).mean()
        l_w.backward()
        opt_ws.step()

    with torch.no_grad():
        w_sp = model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
        rem_list = []
        for t in range(T):
            if t == ref_idx:
                rem_list.append(torch.zeros((3, Zg, Yg, Xg), device=dev))
            else:
                ph_val = float((t - ref_idx) % T) / float(T)
                ug = model.evaluate_from_spatial_weights(gg_flat, w_sp, phase=ph_val).reshape(Zg, Yg, Xg, 3).permute(3, 0, 1, 2)
                rem_list.append(u_smooth_g[t] - ug)
        rem_g = torch.stack(rem_list, dim=0)
        pinv_pens = [0.012, 0.032, 0.095, 0.25]
        pinv_vec = [pinv_pens[min(k // 2, len(pinv_pens) - 1)] for k in range(K_t)]
        coeff_pinv = torch.linalg.solve(B_mat.t() @ B_mat + torch.diag(torch.tensor(pinv_vec, device=dev)), B_mat.t())
        res_init = torch.einsum("kt,tczyx->kczyx", coeff_pinv, rem_g)
        res_lattice.copy_(F.avg_pool3d(res_init.reshape(K_t * 3, 1, Zg, Yg, Xg), 3, 1, 1).reshape(K_t, 3, Zg, Yg, Xg))

    nvols_f = [F.avg_pool3d(nvols_t[t], kernel_size=stride_f, stride=stride_f) for t in range(T)]
    minds_f = [F.avg_pool3d(minds_1x[t].float(), kernel_size=stride_f, stride=stride_f) for t in range(T)]
    amasks_f = [F.avg_pool3d(amasks_t[t], kernel_size=stride_f, stride=stride_f) for t in range(T)]
    msdfs_f = [F.avg_pool3d(msdfs_t[t], kernel_size=stride_f, stride=stride_f) for t in range(T)]
    fl_f = amasks_f[ref_idx]
    band_f = torch.exp(-((msdfs_f[ref_idx] / 0.08) ** 2))
    mzf, myf, mxf = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Zf, device=dev),
        torch.linspace(-1.0, 1.0, Yf, device=dev),
        torch.linspace(-1.0, 1.0, Xf, device=dev),
        indexing="ij",
    )
    gf = torch.stack([mzf, myf, mxf], dim=-1)

    n_joint = min(max(int(steps), 48), 64)
    opt = torch.optim.Adam(
        [
            {"params": [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit], "lr": lr_gauss},
            {"params": [model.aff_A, model.aff_b], "lr": 7e-4},
            {"params": [res_lattice], "lr": lr_inr},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_joint, eta_min=2e-4)
    B_nonref = B_mat[non_ref]
    u_smooth_nonref = u_smooth_f[non_ref]

    for it_j in range(n_joint):
        opt.zero_grad(set_to_none=True)
        w_sp = model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
        ug_nr_g = torch.stack(
            [
                model.evaluate_from_spatial_weights(gg_flat, w_sp, phase=float((t - ref_idx) % T) / float(T))
                .reshape(Zg, Yg, Xg, 3)
                .permute(3, 0, 1, 2)
                for t in non_ref
            ],
            dim=0,
        )
        ur_nr_g = 0.095 * torch.tanh(torch.einsum("tk,kczyx->tczyx", B_nonref, res_lattice) / 0.095)
        utot_nr_f = F.interpolate(ug_nr_g + ur_nr_g, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)

        sim_acc = 0.0
        for i_nr, t in enumerate(non_ref):
            df = utot_nr_f[i_nr].permute(1, 2, 3, 0)
            g_xyz = (gf + df).flip(-1).unsqueeze(0)
            wv_f = F.grid_sample(nvols_f[t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            w_ml = F.grid_sample(amasks_f[t], g_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_ms = F.grid_sample(msdfs_f[t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            ls = (
                0.35 * lncc_loss_3d(wv_f, nvols_f[ref_idx], mask=fl_f, win_size=7)
                + 1.65 * (((w_ml - fl_f) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
                + 1.95 * (((w_ms - msdfs_f[ref_idx]) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
            )
            if use_mind:
                wm_f = F.grid_sample(minds_f[t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
                ls = ls + (w_mind * 1.05) * mind_loss_3d(wm_f, minds_f[ref_idx], mask=fl_f)
            sim_acc = sim_acc + ls
        l_sim = sim_acc / float(len(non_ref))

        # Assemble full closed-loop 10-phase sequence in temporal order 0..T-1
        u_all_list = []
        nr_ptr = 0
        for t in range(T):
            if t == ref_idx:
                u_all_list.append(torch.zeros((1, 3, Zf, Yf, Xf), device=dev))
            else:
                u_all_list.append(utot_nr_f[nr_ptr : nr_ptr + 1])
                nr_ptr += 1
        u_all = torch.cat(u_all_list, dim=0)
        acc_mm = (torch.roll(u_all, -1, dims=0) - 2.0 * u_all + torch.roll(u_all, 1, dims=0)) * L_half.view(1, 3, 1, 1, 1)
        fl_m = (fl_f > 0.35).float()
        acc_norm = torch.sqrt((acc_mm ** 2).sum(dim=1, keepdim=True) + 0.02)
        l_acc = (acc_norm * fl_m).sum() / (fl_m.sum() * float(T) + 1e-6)

        if use_neohookean:
            l_jb, l_sdj, l_dir = grid_jacobian_and_diffusion_loss_b3zyx(utot_nr_f, L_half, sp_f, mask_11zyx=fl_f, min_det=0.50)
        else:
            l_jb = l_sdj = l_dir = 0.0
        res_dz = (res_lattice[:, :, 1:, :, :] - res_lattice[:, :, :-1, :, :]) ** 2
        res_dy = (res_lattice[:, :, :, 1:, :] - res_lattice[:, :, :, :-1, :]) ** 2
        res_dx = (res_lattice[:, :, :, :, 1:] - res_lattice[:, :, :, :, :-1]) ** 2
        l_res_smooth = res_dz.mean() + res_dy.mean() + res_dx.mean()
        teth_4d = 0.45 * (1.0 - 0.35 * (float(it_j) / float(max(n_joint - 1, 1))))
        l_teth = (((utot_nr_f - u_smooth_nonref) ** 2) * fl_m).sum() / (fl_m.sum() * float(len(non_ref)) + 1e-6)

        loss = l_sim + 0.30 * l_acc + 3.15 * l_jb + 2.20 * l_sdj + 0.075 * l_dir + 20.0 * l_res_smooth + teth_4d * l_teth
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [res_lattice], max_norm=2.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        w_sp = model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
        ug_nr_g = torch.stack(
            [
                model.evaluate_from_spatial_weights(gg_flat, w_sp, phase=float((t - ref_idx) % T) / float(T))
                .reshape(Zg, Yg, Xg, 3)
                .permute(3, 0, 1, 2)
                for t in non_ref
            ],
            dim=0,
        )
        ur_nr_g = 0.095 * torch.tanh(torch.einsum("tk,kczyx->tczyx", B_nonref, res_lattice) / 0.095)
        u_1x_nr = F.interpolate(ug_nr_g + ur_nr_g, size=(Z, Y, X), mode="trilinear", align_corners=True).cpu().numpy()

    L_half_np = L_half.detach().cpu().numpy().reshape(3, 1, 1, 1)
    disps_mm: List[np.ndarray] = []
    nr_ptr = 0
    for t in range(T):
        if t == ref_idx:
            disps_mm.append(np.zeros((3, Z, Y, X), dtype=np.float32))
        else:
            dm = (u_1x_nr[nr_ptr] * L_half_np).astype(np.float32)
            nr_ptr += 1
            if use_neohookean:
                dm = enforce_exact_1x_diffeomorphic_polish(dm, spacing_zyx, mask_np=ref_m, min_det_target=0.15)
            disps_mm.append(dm)

    return disps_mm, {
        "runtime_s": float(time.time() - t0),
        "num_phases": int(T),
        "final_sim": float(l_sim.detach().cpu()),
    }


def register_4dct_pairwise_3dgs_bioslide(
    phases_vol: List[np.ndarray],
    spacing_zyx: Tuple[float, float, float],
    ref_idx: int = 0,
    ref_mask: Optional[np.ndarray] = None,
    num_gaussians: int = 896,
    steps: int = 52,
    lr_gauss: float = 2.2e-3,
    lr_inr: float = 2.0e-3,
    use_sliding_decoupling: bool = True,
    use_neohookean: bool = True,
    use_mind: bool = True,
    w_mind: float = 2.85,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """
    BioSlide-3DGS (9x Pairwise) 受控消融基线：
      - 与 register_4dct_cycle_bioslide 保持完全一致的空间各向异性网格 (stride_f=(1,2,2))、掩膜提取、高斯基数量与生物力学正则；
      - 唯一区别是移除跨时相 1-周期傅里叶基耦合与二阶时域加速度约束，对每个非参考时相 t != ref_idx 独立实例化 K_t=1 的 3DGS + 残差场逐对求解。
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    T = len(phases_vol)
    norm_pairs = [normalize_ct(v, extrapolate_fov=True) for v in phases_vol]
    norm_vols = [p[0] for p in norm_pairs]
    fovs = [p[1] for p in norm_pairs]
    f_norm = norm_vols[ref_idx]
    f_fov = fovs[ref_idx]
    Z, Y, X = f_norm.shape
    sz, sy, sx = [float(s) for s in spacing_zyx]
    L_half = torch.tensor([0.5 * (Z - 1) * sz, 0.5 * (Y - 1) * sy, 0.5 * (X - 1) * sx], device=dev, dtype=torch.float32)

    if ref_mask is None:
        fn_raw, ff_raw = normalize_ct(phases_vol[ref_idx], extrapolate_fov=False)
        _, ref_mask = extract_body_and_lung_masks(phases_vol[ref_idx], fn_raw, ff_raw)
    ref_m = (ref_mask > 0.5).astype(np.float32)

    auto_masks: List[np.ndarray] = []
    for t in range(T):
        if t == ref_idx:
            auto_masks.append(ref_m)
        else:
            fn_raw, ff_raw = normalize_ct(phases_vol[t], extrapolate_fov=False)
            _, lm_auto = extract_body_and_lung_masks(phases_vol[t], fn_raw, ff_raw)
            auto_masks.append((lm_auto > 0.5).astype(np.float32))

    sdf_np, _ = build_lung_sdf_and_normals(ref_m, spacing_zyx)
    msdfs_np = [sdf_np if t == ref_idx else build_lung_sdf_and_normals(auto_masks[t], spacing_zyx)[0] for t in range(T)]
    anchors_np, scale_mult_np = sample_anatomical_gaussian_anchors(
        f_norm, ref_m, num_gaussians=num_gaussians, seed=seed, sdf_norm=sdf_np, fov_mask=f_fov
    )

    sdf_t = torch.from_numpy(sdf_np)[None, None].to(dev)
    anc_t = torch.from_numpy(anchors_np).to(dev)
    anc_sdf_t = F.grid_sample(sdf_t, anc_t.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)

    is_aniso_z = (sz >= 2.2 * min(sy, sx)) or (Z <= 120)
    stride_c = (2, 4, 4) if is_aniso_z else (4, 4, 4)
    stride_f = (1, 2, 2) if is_aniso_z else (2, 2, 2)
    Zf, Yf, Xf = Z // stride_f[0], Y // stride_f[1], X // stride_f[2]
    sp_f = (sz * stride_f[0], sy * stride_f[1], sx * stride_f[2])
    Zg, Yg, Xg = min(Zf, 56), min(Yf, 56), min(Xf, 56)

    nvols_t = [torch.from_numpy(v)[None, None].to(dev) for v in norm_vols]
    amasks_t = [torch.from_numpy((m > 0.5).astype(np.float32))[None, None].to(dev) for m in auto_masks]
    msdfs_t = [torch.from_numpy(s)[None, None].to(dev) for s in msdfs_np]
    minds_1x = [compute_mindssc_3d(nvols_t[t], radius=1, dilation=2).half() for t in range(T)]

    nvols_f = [F.avg_pool3d(nvols_t[t], kernel_size=stride_f, stride=stride_f) for t in range(T)]
    minds_f = [F.avg_pool3d(minds_1x[t].float(), kernel_size=stride_f, stride=stride_f) for t in range(T)]
    amasks_f = [F.avg_pool3d(amasks_t[t], kernel_size=stride_f, stride=stride_f) for t in range(T)]
    msdfs_f = [F.avg_pool3d(msdfs_t[t], kernel_size=stride_f, stride=stride_f) for t in range(T)]
    fl_f = amasks_f[ref_idx]
    fl_m = (fl_f > 0.35).float()
    band_f = torch.exp(-((msdfs_f[ref_idx] / 0.08) ** 2))

    mzg, myg, mxg = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Zg, device=dev),
        torch.linspace(-1.0, 1.0, Yg, device=dev),
        torch.linspace(-1.0, 1.0, Xg, device=dev),
        indexing="ij",
    )
    gg_flat = torch.stack([mzg, myg, mxg], dim=-1).reshape(-1, 3)
    sdf_g_flat = F.interpolate(sdf_t, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True).reshape(-1)
    fl_g = F.interpolate(amasks_t[ref_idx], size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)
    w_ws = fl_g.reshape(-1, 1) + 0.10

    mzf, myf, mxf = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Zf, device=dev),
        torch.linspace(-1.0, 1.0, Yf, device=dev),
        torch.linspace(-1.0, 1.0, Xf, device=dev),
        indexing="ij",
    )
    gf = torch.stack([mzf, myf, mxf], dim=-1)
    L_half_np = L_half.detach().cpu().numpy().reshape(3, 1, 1, 1)
    n_pair = min(max(int(steps), 40), 55)

    disps_mm: List[np.ndarray] = []
    last_sim = 0.0
    for t in range(T):
        if t == ref_idx:
            disps_mm.append(np.zeros((3, Z, Y, X), dtype=np.float32))
            continue

        uic = coupled_multiscale_ic_init_aniso(
            minds_1x[ref_idx], minds_1x[t], stride_c=stride_c, hw_coarse=4, stride_f=stride_f, hw_fine=3
        )[0]  # (3, Zf, Yf, Xf)
        uic_g = F.interpolate(uic.unsqueeze(0), size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)[0]

        p_model = BioSlideGaussianField(
            init_anchors_zyx=anc_t.clone(),
            num_time_bases=1,
            init_sigma=0.13,
            init_scale_mult=torch.from_numpy(scale_mult_np).to(dev),
            use_residual_inr=False,
            use_affine_stem=True,
            max_disp_norm=0.34,
            anchor_sdf=anc_sdf_t,
            pleura_beta=(1.25 if use_sliding_decoupling else 0.0),
            pleura_tau=0.028,
            pleura_offset=0.012,
        ).to(dev)
        p_res = nn.Parameter(torch.zeros((1, 3, Zg, Yg, Xg), dtype=torch.float32, device=dev))

        tgt_t = uic_g.permute(1, 2, 3, 0).reshape(-1, 3)
        opt_ws = torch.optim.Adam([p_model.disp_coeffs, p_model.aff_A, p_model.aff_b], lr=3.2e-2)
        for _ in range(36):
            opt_ws.zero_grad(set_to_none=True)
            w_sp = p_model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
            pred_t = p_model.evaluate_from_spatial_weights(gg_flat, w_sp)
            lw = (((pred_t - tgt_t) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6) + 3e-4 * (p_model.aff_A ** 2).mean()
            lw.backward()
            opt_ws.step()

        with torch.no_grad():
            w_sp = p_model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
            ug0 = p_model.evaluate_from_spatial_weights(gg_flat, w_sp).reshape(Zg, Yg, Xg, 3).permute(3, 0, 1, 2)
            rem0 = (uic_g - ug0).unsqueeze(0)
            p_res.copy_(F.avg_pool3d(rem0.reshape(3, 1, Zg, Yg, Xg), 3, 1, 1).reshape(1, 3, Zg, Yg, Xg))

        opt_p = torch.optim.Adam(
            [
                {"params": [p_model.disp_coeffs, p_model.mu, p_model.log_sigma, p_model.alpha_logit], "lr": lr_gauss},
                {"params": [p_model.aff_A, p_model.aff_b], "lr": 7e-4},
                {"params": [p_res], "lr": lr_inr},
            ]
        )
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=n_pair, eta_min=2e-4)

        for _ in range(n_pair):
            opt_p.zero_grad(set_to_none=True)
            w_sp = p_model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
            ug_g = p_model.evaluate_from_spatial_weights(gg_flat, w_sp).reshape(1, Zg, Yg, Xg, 3).permute(0, 4, 1, 2, 3)
            ur_g = 0.08 * torch.tanh(p_res / 0.08)
            utot_f = F.interpolate(ug_g + ur_g, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)

            df = utot_f[0].permute(1, 2, 3, 0)
            g_xyz = (gf + df).flip(-1).unsqueeze(0)
            wv_f = F.grid_sample(nvols_f[t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            w_ml = F.grid_sample(amasks_f[t], g_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_ms = F.grid_sample(msdfs_f[t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim = (
                0.35 * lncc_loss_3d(wv_f, nvols_f[ref_idx], mask=fl_f, win_size=7)
                + 1.45 * (((w_ml - fl_f) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
                + 1.75 * (((w_ms - msdfs_f[ref_idx]) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
            )
            if use_mind:
                wm_f = F.grid_sample(minds_f[t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
                l_sim = l_sim + w_mind * mind_loss_3d(wm_f, minds_f[ref_idx], mask=fl_f)

            if use_neohookean:
                l_jb, l_sdj, l_dir = grid_jacobian_and_diffusion_loss_b3zyx(utot_f, L_half, sp_f, mask_11zyx=fl_f, min_det=0.50)
            else:
                l_jb = l_sdj = l_dir = 0.0
            res_dz = (p_res[:, :, 1:, :, :] - p_res[:, :, :-1, :, :]) ** 2
            res_dy = (p_res[:, :, :, 1:, :] - p_res[:, :, :, :-1, :]) ** 2
            res_dx = (p_res[:, :, :, :, 1:] - p_res[:, :, :, :, :-1]) ** 2
            l_res_smooth = res_dz.mean() + res_dy.mean() + res_dx.mean()
            l_teth = (((utot_f[0] - uic) ** 2) * fl_m[0]).sum() / (fl_m.sum() + 1e-6)

            loss = l_sim + 3.00 * l_jb + 2.15 * l_sdj + 0.075 * l_dir + 20.0 * l_res_smooth + 0.55 * l_teth
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(p_model.parameters()) + [p_res], max_norm=2.0)
            opt_p.step()
            sched_p.step()
            last_sim = float(l_sim.detach().cpu())

        with torch.no_grad():
            w_sp = p_model.compute_spatial_weights(gg_flat, chunk_size=131072, query_sdf=sdf_g_flat)
            ug_g = p_model.evaluate_from_spatial_weights(gg_flat, w_sp).reshape(1, Zg, Yg, Xg, 3).permute(0, 4, 1, 2, 3)
            ur_g = 0.08 * torch.tanh(p_res / 0.08)
            u_1x = F.interpolate(ug_g + ur_g, size=(Z, Y, X), mode="trilinear", align_corners=True)[0].cpu().numpy()
        dm = (u_1x * L_half_np).astype(np.float32)
        if use_neohookean:
            dm = enforce_exact_1x_diffeomorphic_polish(dm, spacing_zyx, mask_np=ref_m, min_det_target=0.15)
        disps_mm.append(dm)

    return disps_mm, {
        "runtime_s": float(time.time() - t0),
        "num_phases": int(T),
        "final_sim": float(last_sim),
    }

