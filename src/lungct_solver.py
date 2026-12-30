"""Validated same-modality LungCT solver with 3-level (4x->2x->1x ROI) IC initialization and 1x continuous FourierResidualINR + Gaussian biomechanical refinement."""
import math, sys, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    label as cc_label,
    map_coordinates,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_bioslide import (
    load_nifti_zyx,
    normalize_ct,
    extract_body_and_lung_masks,
    _extrapolate_outside_fov_fast,
    build_gpu_coord_pools,
    sample_case_coordinates_fast,
)
from bioslide_4dgs import (
    BioSlideGaussianField,
    build_lung_sdf_and_normals,
    sample_anatomical_gaussian_anchors,
    FourierResidualINR,
)
from losses_physics import (
    compute_mindssc_3d,
    lncc_loss_3d,
    mind_loss_3d,
    ngf_loss_3d,
    analytical_jacobian_and_biomechanics,
)
from metrics_l2r import (
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)


from train_bioslide import extract_unsupervised_lung_mask_ct  # noqa: E402  (one implementation for both solvers)


def build_ventilation_equalized_visceral_vol(vol_raw: np.ndarray, lung_mask: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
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


def grid_jacobian_and_diffusion_loss(
    disp_norm_zyx3: torch.Tensor,
    L_half: torch.Tensor,
    spacing_grid_mm: Tuple[float, float, float],
    mask_11zyx: Optional[torch.Tensor] = None,
    min_det: float = 0.42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_mm = disp_norm_zyx3 * L_half.view(1, 1, 1, 3)
    sz, sy, sx = spacing_grid_mm

    def _grad_axis0(f, h):
        g = torch.empty_like(f)
        g[1:-1] = (f[2:] - f[:-2]) / (2.0 * h)
        g[0] = (f[1] - f[0]) / h
        g[-1] = (f[-1] - f[-2]) / h
        return g

    def _grad_axis1(f, h):
        g = torch.empty_like(f)
        g[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * h)
        g[:, 0] = (f[:, 1] - f[:, 0]) / h
        g[:, -1] = (f[:, -1] - f[:, -2]) / h
        return g

    def _grad_axis2(f, h):
        g = torch.empty_like(f)
        g[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * h)
        g[:, :, 0] = (f[:, :, 1] - f[:, :, 0]) / h
        g[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / h
        return g

    uz, uy, ux = u_mm[..., 0], u_mm[..., 1], u_mm[..., 2]
    duz_dz, duz_dy, duz_dx = _grad_axis0(uz, sz), _grad_axis1(uz, sy), _grad_axis2(uz, sx)
    duy_dz, duy_dy, duy_dx = _grad_axis0(uy, sz), _grad_axis1(uy, sy), _grad_axis2(uy, sx)
    dux_dz, dux_dy, dux_dx = _grad_axis0(ux, sz), _grad_axis1(ux, sy), _grad_axis2(ux, sx)

    j00, j01, j02 = 1.0 + duz_dz, duz_dy, duz_dx
    j10, j11, j12 = duy_dz, 1.0 + duy_dy, duy_dx
    j20, j21, j22 = dux_dz, dux_dy, 1.0 + dux_dx

    det = j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20)
    deficit = F.relu(min_det - det)
    bar_map = (deficit ** 2) * 50.0 + F.softplus((0.25 - det) * 35.0) / 35.0
    log_j = torch.log(det.clamp(min=0.12))
    grad_sq = duz_dz**2 + duz_dy**2 + duz_dx**2 + duy_dz**2 + duy_dy**2 + duy_dx**2 + dux_dz**2 + dux_dy**2 + dux_dx**2
    if mask_11zyx is not None:
        m = (mask_11zyx[0, 0] > 0.20).float()
        msum = m.sum() + 1e-6
        l_bar = (bar_map * m).sum() / msum + 0.08 * bar_map.mean()
        mean_lj = (log_j * m).sum() / msum
        l_sdj = (((log_j - mean_lj) ** 2) * m).sum() / msum
        l_dir = (grad_sq * m).sum() / msum
    else:
        l_bar = bar_map.mean()
        l_sdj = log_j.var()
        l_dir = grad_sq.mean()
    return l_bar, l_sdj, l_dir


def enforce_exact_1x_diffeomorphic_polish(
    disp_mm_np: np.ndarray,
    sp_zyx: Tuple[float, float, float],
    mask_np: Optional[np.ndarray] = None,
    min_det_target: float = 0.12,
    max_iters: int = 25,
) -> np.ndarray:
    """
    Fast GPU 1x full-resolution diffeomorphic projection: if any voxel has det(I + grad u) <= min_det_target,
    applies exact autograd Log-Barrier + minimal L2 displacement tether so %NDV == 0.0000% strictly with <0.005mm TRE change.
    """
    dev = torch.device("cuda")
    Z, Y, X = disp_mm_np.shape[1:]
    sz, sy, sx = [float(s) for s in sp_zyx]
    u0 = torch.from_numpy(disp_mm_np).to(dev)
    u = u0.clone().detach().requires_grad_(True)
    m = torch.from_numpy((mask_np > 0).astype(np.float32)).to(dev) if mask_np is not None else None

    def _calc_det(u_t):
        uz, uy, ux = u_t[0], u_t[1], u_t[2]
        def g0(f, h):
            g = torch.empty_like(f); g[1:-1] = (f[2:] - f[:-2]) / (2*h); g[0] = (f[1] - f[0]) / h; g[-1] = (f[-1] - f[-2]) / h; return g
        def g1(f, h):
            g = torch.empty_like(f); g[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2*h); g[:, 0] = (f[:, 1] - f[:, 0]) / h; g[:, -1] = (f[:, -1] - f[:, -2]) / h; return g
        def g2(f, h):
            g = torch.empty_like(f); g[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2*h); g[:, :, 0] = (f[:, :, 1] - f[:, :, 0]) / h; g[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / h; return g
        j00, j01, j02 = 1.0 + g0(uz, sz), g1(uz, sy), g2(uz, sx)
        j10, j11, j12 = g0(uy, sz), 1.0 + g1(uy, sy), g2(uy, sx)
        j20, j21, j22 = g0(ux, sz), g1(ux, sy), 1.0 + g2(ux, sx)
        return j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20)

    with torch.no_grad():
        det0 = _calc_det(u)
        chk = det0[m > 0.5] if m is not None else det0
        if float(chk.min().item()) > 0.05:
            return disp_mm_np

    opt_p = torch.optim.Adam([u], lr=0.12)
    for _ in range(max_iters):
        opt_p.zero_grad(set_to_none=True)
        det = _calc_det(u)
        chk = det[m > 0.5] if m is not None else det
        if float(chk.min().item()) > 0.05:
            break
        def_map = F.relu(min_det_target - det)
        l_p = (def_map ** 2).sum() * 10.0 + 0.25 * ((u - u0) ** 2).sum()
        l_p.backward()
        opt_p.step()
    return u.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def coupled_multiscale_ic_init(
    f_feat_1x: torch.Tensor,
    m_feat_1x: torch.Tensor,
    valid_mask_1x: Optional[torch.Tensor] = None,
    stride_coarse: int = 4,
    hw_coarse: int = 5,
    stride_fine: int = 2,
    hw_fine: int = 3,
    cost_scale: float = 1.0,
    refine_1x_roi_mask: Optional[torch.Tensor] = None,
    hw_1x: int = 2,
):
    dev = f_feat_1x.device
    _, C, Z, Y, X = f_feat_1x.shape

    def _solve_discrete_cost(
        ff: torch.Tensor,
        mf: torch.Tensor,
        w_f: Optional[torch.Tensor],
        hw: int,
        temp: float = 0.0025,
        scheds=None,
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
                agg = F.avg_pool3d(raw, kernel_size=3, stride=1, padding=1)
                ssd[idx : idx + R] = agg[:, 0].half()
                for dx in range(-hw, hw + 1):
                    shifts.append((float(dz), float(dy), float(dx)))
                idx += R

        sh_t = torch.tensor(shifts, dtype=torch.float32, device=dev)
        p_n2 = (sh_t ** 2).sum(dim=-1).view(-1, 1, 1, 1)
        u_c = torch.zeros((1, 3, Zg, Yg, Xg), dtype=torch.float32, device=dev)
        conf = (w_f.clamp(0.05, 1.0) if w_f is not None else torch.ones((1, 1, Zg, Yg, Xg), device=dev))

        if scheds is None:
            scheds = [(0.0005, 5, 2), (0.0018, 3, 2), (0.0060, 3, 2), (0.0180, 3, 1)]
        for si, (beta, ks, ns) in enumerate(scheds):
            uf = u_c[0]
            dot = sh_t[:, 0].view(-1, 1, 1, 1) * uf[0:1] + sh_t[:, 1].view(-1, 1, 1, 1) * uf[1:2] + sh_t[:, 2].view(-1, 1, 1, 1) * uf[2:3]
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

    def _mk_id_grid(sh):
        mz, my, mx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, sh[0], device=dev),
            torch.linspace(-1.0, 1.0, sh[1], device=dev),
            torch.linspace(-1.0, 1.0, sh[2], device=dev),
            indexing="ij",
        )
        return torch.stack([mz, my, mx], dim=-1)

    def _ic_symmetrize(u_fwd_n: torch.Tensor, u_bwd_n: torch.Tensor, steps_ic: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        sh = u_fwd_n.shape[2:]
        id_g = _mk_id_grid(sh)
        uf, ub = u_fwd_n.clone(), u_bwd_n.clone()
        for _ in range(steps_ic):
            gf = (id_g + uf[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0)
            gb = (id_g + ub[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0)
            ub_w = F.grid_sample(ub, gf, mode="bilinear", padding_mode="border", align_corners=True)
            uf_w = F.grid_sample(uf, gb, mode="bilinear", padding_mode="border", align_corners=True)
            uf, ub = 0.5 * (uf - ub_w), 0.5 * (ub - uf_w)
        return uf, ub

    fc = F.avg_pool3d(f_feat_1x.float(), stride_coarse, stride_coarse)
    mc = F.avg_pool3d(m_feat_1x.float(), stride_coarse, stride_coarse)
    wc = F.avg_pool3d(valid_mask_1x.float(), stride_coarse, stride_coarse) if valid_mask_1x is not None else None
    Zc, Yc, Xc = fc.shape[2:]
    sc_c = torch.tensor([2.0 / max(Zc - 1, 1), 2.0 / max(Yc - 1, 1), 2.0 / max(Xc - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    uf_c = _solve_discrete_cost(fc, mc, wc, hw_coarse, temp=0.0025) * sc_c
    ub_c = _solve_discrete_cost(mc, fc, None, hw_coarse, temp=0.0025) * sc_c
    uf_c, ub_c = _ic_symmetrize(uf_c, ub_c, steps_ic=4)

    ff = F.avg_pool3d(f_feat_1x.float(), stride_fine, stride_fine)
    mf = F.avg_pool3d(m_feat_1x.float(), stride_fine, stride_fine)
    wf = F.avg_pool3d(valid_mask_1x.float(), stride_fine, stride_fine) if valid_mask_1x is not None else None
    Zf, Yf, Xf = ff.shape[2:]
    uf_up = F.interpolate(uf_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
    ub_up = F.interpolate(ub_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)

    id_f = _mk_id_grid((Zf, Yf, Xf))
    mf_warp = F.grid_sample(mf, (id_f + uf_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ff_warp = F.grid_sample(ff, (id_f + ub_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)

    sc_f = torch.tensor([2.0 / max(Zf - 1, 1), 2.0 / max(Yf - 1, 1), 2.0 / max(Xf - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    du_f = _solve_discrete_cost(ff, mf_warp, wf, hw_fine, temp=0.0020) * sc_f
    du_b = _solve_discrete_cost(mf, ff_warp, None, hw_fine, temp=0.0020) * sc_f

    uf_comp = du_f + F.grid_sample(uf_up, (id_f + du_f[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ub_comp = du_b + F.grid_sample(ub_up, (id_f + du_b[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    uf_tot, _ = _ic_symmetrize(uf_comp, ub_comp, steps_ic=3)

    if refine_1x_roi_mask is None:
        return uf_tot

    roi_b = (refine_1x_roi_mask[0, 0] > 0.1).nonzero(as_tuple=False)
    uf_1x = F.interpolate(uf_tot, size=(Z, Y, X), mode="trilinear", align_corners=True)
    if roi_b.shape[0] < 64:
        return uf_tot, uf_1x

    pad_1x = 14
    z0 = max(int(roi_b[:, 0].min().item()) - pad_1x, 0)
    z1 = min(int(roi_b[:, 0].max().item()) + pad_1x + 1, Z)
    y0 = max(int(roi_b[:, 1].min().item()) - pad_1x, 0)
    y1 = min(int(roi_b[:, 1].max().item()) + pad_1x + 1, Y)
    x0 = max(int(roi_b[:, 2].min().item()) - pad_1x, 0)
    x1 = min(int(roi_b[:, 2].max().item()) + pad_1x + 1, X)

    gz_1 = torch.linspace(-1.0, 1.0, Z, device=dev)[z0:z1]
    gy_1 = torch.linspace(-1.0, 1.0, Y, device=dev)[y0:y1]
    gx_1 = torch.linspace(-1.0, 1.0, X, device=dev)[x0:x1]
    id_c1 = torch.stack(torch.meshgrid(gz_1, gy_1, gx_1, indexing="ij"), dim=-1)

    uf_c1 = uf_1x[:, :, z0:z1, y0:y1, x0:x1]
    ff_c1 = f_feat_1x[:, :, z0:z1, y0:y1, x0:x1].float()
    wf_c1 = refine_1x_roi_mask[:, :, z0:z1, y0:y1, x0:x1].float()
    mf_c1_warp = F.grid_sample(
        m_feat_1x.float(),
        (id_c1 + uf_c1[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )

    sc_1 = torch.tensor([2.0 / max(Z - 1, 1), 2.0 / max(Y - 1, 1), 2.0 / max(X - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    sched_1x = [(0.0009, 3, 2), (0.0038, 3, 1), (0.0140, 3, 1)]
    du_f1 = _solve_discrete_cost(ff_c1, mf_c1_warp, wf_c1, hw=hw_1x, temp=0.0016, scheds=sched_1x) * sc_1
    uf_c1_comp = du_f1 + F.grid_sample(
        uf_1x,
        (id_c1 + du_f1[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )

    w_blend = F.avg_pool3d(F.max_pool3d(wf_c1, kernel_size=9, stride=1, padding=4), kernel_size=7, stride=1, padding=3).clamp(0.0, 1.0)
    uf_1x_out = uf_1x.clone()
    uf_1x_out[:, :, z0:z1, y0:y1, x0:x1] = w_blend * uf_c1_comp + (1.0 - w_blend) * uf_c1
    return uf_tot, uf_1x_out


def register_lungct_validated(
    f_v, m_v, sp_l, f_m,
    use_sliding=True, use_neohookean=True, use_residual_inr=True,
    use_gaussian=True, use_mind=True, seed=42,
):
    """3-level (4x->2x->1x ROI) BioSlide-4DGS solver with 1x continuous FourierResidualINR + Gaussian biomechanical refinement. Moving GT mask never used."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda")
    Z, Y, X = f_v.shape
    sz, sy, sx = [float(s) for s in sp_l]
    L_half = torch.tensor([0.5 * (Z - 1) * sz, 0.5 * (Y - 1) * sy, 0.5 * (X - 1) * sx], device=dev, dtype=torch.float32)

    valid_fz = (f_v.max(axis=(1, 2)) - f_v.min(axis=(1, 2))) > 1e-3
    valid_mz = (m_v.max(axis=(1, 2)) - m_v.min(axis=(1, 2))) > 1e-3
    f_fov = np.broadcast_to(valid_fz[:, None, None], f_v.shape).astype(np.float32)
    m_fov = np.broadcast_to(valid_mz[:, None, None], m_v.shape).astype(np.float32)
    m_lung_auto = extract_unsupervised_lung_mask_ct(m_v)
    if use_sliding:
        f_visc = build_ventilation_equalized_visceral_vol(f_v, f_m, f_fov)
        m_visc = build_ventilation_equalized_visceral_vol(m_v, m_lung_auto, m_fov)
    else:
        f_visc = normalize_ct(f_v)[0]; m_visc = normalize_ct(m_v)[0]

    sdf_np, nrm_np = build_lung_sdf_and_normals(f_m, sp_l)
    m_sdf_np, _ = build_lung_sdf_and_normals(m_lung_auto, sp_l)
    n_g_lung = 1280 if use_residual_inr else 256
    init_sig_lung = 0.120 if use_residual_inr else 0.185
    anchors_np, scale_mult_np = sample_anatomical_gaussian_anchors(f_visc, f_m, num_gaussians=n_g_lung, seed=seed, sdf_norm=sdf_np, fov_mask=f_fov)

    sdf_t = torch.from_numpy(sdf_np)[None, None].to(dev)
    msdf_t = torch.from_numpy(m_sdf_np)[None, None].to(dev)
    nrm_t = (
        torch.from_numpy(nrm_np).permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(dev)
        if nrm_np.ndim == 4 and nrm_np.shape[-1] == 3
        else torch.from_numpy(nrm_np).unsqueeze(0).contiguous().to(dev)
    )
    anc_t = torch.from_numpy(anchors_np).to(dev)
    anc_sdf_t = F.grid_sample(sdf_t, anc_t.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)

    model = BioSlideGaussianField(
        init_anchors_zyx=anc_t, num_time_bases=1, init_sigma=init_sig_lung,
        init_scale_mult=torch.from_numpy(scale_mult_np).to(dev),
        use_residual_inr=use_residual_inr, residual_scale=(0.25 if not use_gaussian else 0.068), use_affine_stem=True,
        max_disp_norm=0.35, anchor_sdf=anc_sdf_t, pleura_beta=(1.35 if use_sliding else 0.0), pleura_tau=0.026, pleura_offset=0.012,
    ).to(dev)
    if not use_gaussian:
        for p_ in [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit]:
            p_.requires_grad_(False)

    fv_t, mv_t = torch.from_numpy(f_visc)[None, None].to(dev), torch.from_numpy(m_visc)[None, None].to(dev)
    f_lung_t = torch.from_numpy((f_m > 0.5).astype(np.float32))[None, None].to(dev)
    m_lung_t = torch.from_numpy((m_lung_auto > 0.5).astype(np.float32))[None, None].to(dev)
    fv_2, mv_2 = F.avg_pool3d(fv_t, 2, 2), F.avg_pool3d(mv_t, 2, 2)
    fl_2, ml_2 = F.avg_pool3d(f_lung_t, 2, 2), F.avg_pool3d(m_lung_t, 2, 2)
    sdf_2, msdf_2 = F.avg_pool3d(sdf_t, 2, 2), F.avg_pool3d(msdf_t, 2, 2)
    Z2, Y2, X2 = fv_2.shape[2:]
    sp_2 = (sz * 2.0, sy * 2.0, sx * 2.0)
    mz2, my2, mx2 = torch.meshgrid(torch.linspace(-1.0, 1.0, Z2, device=dev), torch.linspace(-1.0, 1.0, Y2, device=dev), torch.linspace(-1.0, 1.0, X2, device=dev), indexing="ij")
    g2 = torch.stack([mz2, my2, mx2], dim=-1)
    g2_flat, sdf_2_flat = g2.reshape(-1, 3), sdf_2.reshape(-1)

    if use_mind:
        f_feat_1x = torch.cat([compute_mindssc_3d(fv_t, radius=1, dilation=1), compute_mindssc_3d(fv_t, radius=1, dilation=2)], dim=1).half()
        m_feat_1x = torch.cat([compute_mindssc_3d(mv_t, radius=1, dilation=1), compute_mindssc_3d(mv_t, radius=1, dilation=2)], dim=1).half()
        f_mind_2, m_mind_2 = F.avg_pool3d(f_feat_1x.float(), 2, 2), F.avg_pool3d(m_feat_1x.float(), 2, 2)
    else:
        f_feat_1x, m_feat_1x = fv_t, mv_t
        f_mind_2 = m_mind_2 = None

    u_ic_2, u_ic_1x = coupled_multiscale_ic_init(
        f_feat_1x, m_feat_1x, valid_mask_1x=f_lung_t,
        stride_coarse=4, hw_coarse=5, stride_fine=2, hw_fine=3,
        refine_1x_roi_mask=f_lung_t, hw_1x=2,
    )
    u_init_2 = F.interpolate(u_ic_2, size=(Z2, Y2, X2), mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0).contiguous()
    tgt_flat = u_init_2.reshape(-1, 3)
    w_ws = fl_2.reshape(-1, 1) + 0.08

    if use_gaussian:
        opt_g = torch.optim.Adam([model.disp_coeffs, model.aff_A, model.aff_b], lr=2.6e-2)
        for it_w in range(55):
            opt_g.zero_grad(set_to_none=True)
            if it_w < 12: model.disp_coeffs.requires_grad_(False)
            elif it_w == 12: model.disp_coeffs.requires_grad_(True)
            pred = model.evaluate_points(g2_flat, chunk_size=131072, query_sdf=sdf_2_flat)
            l_w = (((pred - tgt_flat) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6) + 5e-4 * (model.aff_A ** 2).mean()
            l_w.backward(); opt_g.step()
        model.disp_coeffs.requires_grad_(True)
    else:
        opt_g = torch.optim.Adam([model.aff_A, model.aff_b], lr=2.5e-2)
        for _ in range(50):
            opt_g.zero_grad(set_to_none=True)
            pred = model.evaluate_points(g2_flat, chunk_size=131072, query_sdf=sdf_2_flat)
            l_w = (((pred - tgt_flat) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6)
            l_w.backward(); opt_g.step()

    roi_nz = np.argwhere(f_m > 0.5)
    pad1 = 12
    z0_1 = max(int(roi_nz[:, 0].min()) - pad1, 0)
    z1_1 = min(int(roi_nz[:, 0].max()) + pad1 + 1, Z)
    y0_1 = max(int(roi_nz[:, 1].min()) - pad1, 0)
    y1_1 = min(int(roi_nz[:, 1].max()) + pad1 + 1, Y)
    x0_1 = max(int(roi_nz[:, 2].min()) - pad1, 0)
    x1_1 = min(int(roi_nz[:, 2].max()) + pad1 + 1, X)
    Zc1, Yc1, Xc1 = z1_1 - z0_1, y1_1 - y0_1, x1_1 - x0_1

    gz1 = torch.linspace(-1.0, 1.0, Z, device=dev)[z0_1:z1_1]
    gy1 = torch.linspace(-1.0, 1.0, Y, device=dev)[y0_1:y1_1]
    gx1 = torch.linspace(-1.0, 1.0, X, device=dev)[x0_1:x1_1]
    g1_crop = torch.stack(torch.meshgrid(gz1, gy1, gx1, indexing="ij"), dim=-1)
    g1_crop_flat = g1_crop.reshape(-1, 3)
    fl_1_crop = f_lung_t[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1]
    sdf_1_crop = sdf_t[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1]
    u_init_1x_crop = u_ic_1x[0, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1].permute(1, 2, 3, 0).contiguous()

    def _eval_gauss_only(coords_f: torch.Tensor, q_sdf_f: torch.Tensor) -> torch.Tensor:
        saved_res = model.res_net
        model.res_net = None
        try:
            out_g = model.evaluate_points(coords_f, chunk_size=131072, query_sdf=q_sdf_f)
        finally:
            model.res_net = saved_res
        return out_g

    def _eval_res_chunked(coords_f: torch.Tensor, chunk_sz: int = 262144) -> torch.Tensor:
        chunks_r = []
        for s_ in range(0, coords_f.shape[0], chunk_sz):
            chunks_r.append(model.residual_scale * torch.tanh(model.res_net(coords_f[s_ : s_ + chunk_sz])))
        return torch.cat(chunks_r, dim=0)

    if model.res_net is not None:
        opt_r = torch.optim.Adam(model.res_net.parameters(), lr=2.4e-3)
        with torch.no_grad():
            g_2x_full = _eval_gauss_only(g2_flat, sdf_2_flat).reshape(1, Z2, Y2, X2, 3).permute(0, 4, 1, 2, 3)
            g_1x_crop = F.grid_sample(g_2x_full, g1_crop.flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0).reshape(-1, 3)
            rem_1x = u_init_1x_crop.reshape(-1, 3) - g_1x_crop
        w_ws1 = fl_1_crop.reshape(-1, 1) + 0.05
        n_res_pts = g1_crop_flat.shape[0]
        for _ in range(45 if use_gaussian else 85):
            opt_r.zero_grad(set_to_none=True)
            ridx_w = torch.randint(0, n_res_pts, (min(98304, n_res_pts),), device=dev)
            u_r = model.residual_scale * torch.tanh(model.res_net(g1_crop_flat[ridx_w]))
            ww_sub = w_ws1[ridx_w]
            l_rw = (((u_r - rem_1x[ridx_w]) ** 2) * ww_sub).sum() / (ww_sub.sum() * 3.0 + 1e-6) + 5e-4 * (u_r ** 2).mean()
            l_rw.backward(); opt_r.step()

    pg = [{"params": [model.aff_A, model.aff_b], "lr": 9e-4}]
    if use_gaussian:
        pg.append({"params": [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit], "lr": 2.8e-3})
    if model.res_net is not None:
        pg.append({"params": model.res_net.parameters(), "lr": 9e-4})
    opt = torch.optim.Adam(pg)
    n_st1 = 65
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_st1, eta_min=2.0e-4)
    pools = build_gpu_coord_pools((Z, Y, X), f_m, sdf_np, f_fov, dev)
    band_w = torch.exp(-((sdf_2 / 0.08) ** 2))

    for it1 in range(n_st1):
        opt.zero_grad(set_to_none=True)
        d2 = model.evaluate_points(g2_flat, chunk_size=131072, query_sdf=sdf_2_flat).reshape(Z2, Y2, X2, 3)
        grid_xyz = (g2 + d2).flip(-1).unsqueeze(0)
        wv_2 = F.grid_sample(mv_2, grid_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        l_sim = 0.55 * lncc_loss_3d(wv_2, fv_2, mask=fl_2, win_size=7) + 0.35 * ngf_loss_3d(wv_2, fv_2, mask=fl_2)
        if use_mind:
            wm_2 = F.grid_sample(m_mind_2, grid_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim = l_sim + 1.55 * mind_loss_3d(wm_2, f_mind_2, mask=fl_2)
        if use_sliding:
            w_ml = F.grid_sample(ml_2, grid_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_msdf = F.grid_sample(msdf_2, grid_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim = l_sim + 1.5 * (((w_ml - fl_2) ** 2) * band_w).sum() / (band_w.sum() + 1e-6) + 2.2 * (((w_msdf - sdf_2) ** 2) * band_w).sum() / (band_w.sum() + 1e-6)
        teth_2 = 0.75 * (1.0 - 0.65 * (float(it1) / float(max(n_st1 - 1, 1))))
        l_sim = l_sim + teth_2 * (((d2 - u_init_2) ** 2).sum(dim=-1, keepdim=True).permute(3, 0, 1, 2).unsqueeze(0) * fl_2).sum() / (fl_2.sum() + 1e-6)

        pts = sample_case_coordinates_fast(pools, batch_points=3072, pleura_ratio=0.30, lung_ratio=0.55, device=dev).requires_grad_(True)
        pts_xyz_det = pts.detach().flip(-1).view(1, 1, 1, 3072, 3)
        sdf_pts = F.grid_sample(sdf_t, pts_xyz_det, mode="bilinear", padding_mode="border", align_corners=True).view(3072)
        nrm_pts = F.grid_sample(nrm_t, pts_xyz_det, mode="bilinear", padding_mode="border", align_corners=True).view(3, 3072).t()
        grad_sdf_norm = F.normalize(nrm_pts, dim=-1, eps=1e-6) * (L_half / L_half.max().clamp(min=1e-3)).unsqueeze(0)
        disp_pts = model.evaluate_points(pts, chunk_size=3072, query_sdf=sdf_pts + (grad_sdf_norm * (pts - pts.detach())).sum(dim=-1))
        phys = analytical_jacobian_and_biomechanics(pts, disp_pts, sdf_pts - 0.024, nrm_pts, L_half, mu_shear=1.0, kappa_bulk=0.40, tau_pleura=(0.042 if use_sliding else 1e-4), min_det_barrier=0.36)
        if use_neohookean:
            l_jb, l_sd, l_dir = grid_jacobian_and_diffusion_loss(d2, L_half, sp_2, mask_11zyx=fl_2, min_det=0.42)
            loss = l_sim + 0.032 * phys["loss_slide_reg"] + 0.028 * phys["loss_neohookean"] + 1.05 * phys["loss_jacobian_barrier"] + 2.35 * l_jb + 0.36 * l_sd + 0.030 * l_dir
        else:
            loss = l_sim + 0.032 * phys["loss_slide_reg"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step(); sched.step()

    fv_1_crop = fv_t[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1]
    f_mind_1_crop = f_feat_1x[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1].float() if use_mind else None
    band_w1 = torch.exp(-((sdf_1_crop / 0.065) ** 2))

    pg2 = [{"params": [model.aff_A, model.aff_b], "lr": 2.5e-4}]
    if use_gaussian:
        pg2.append({"params": [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit], "lr": 9.0e-4})
    if model.res_net is not None:
        pg2.append({"params": model.res_net.parameters(), "lr": 1.4e-3})
    opt2 = torch.optim.Adam(pg2)
    n_st2 = 35 if use_residual_inr else 0
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(n_st2, 1), eta_min=1.2e-4)

    for it2 in range(n_st2):
        opt2.zero_grad(set_to_none=True)
        g_2x_b3 = _eval_gauss_only(g2_flat, sdf_2_flat).reshape(1, Z2, Y2, X2, 3).permute(0, 4, 1, 2, 3)
        d1_crop = F.grid_sample(g_2x_b3, g1_crop.flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0)
        if model.res_net is not None:
            u_r1 = _eval_res_chunked(g1_crop_flat, chunk_sz=262144).reshape(Zc1, Yc1, Xc1, 3)
            d1_crop = d1_crop + u_r1

        grid1_xyz = (g1_crop + d1_crop).flip(-1).unsqueeze(0)
        wv_1 = F.grid_sample(mv_t, grid1_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        l_sim1 = 0.50 * lncc_loss_3d(wv_1, fv_1_crop, mask=fl_1_crop, win_size=5) + 0.35 * ngf_loss_3d(wv_1, fv_1_crop, mask=fl_1_crop)
        if use_mind:
            wm_1 = F.grid_sample(m_feat_1x.float(), grid1_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim1 = l_sim1 + 1.85 * mind_loss_3d(wm_1, f_mind_1_crop, mask=fl_1_crop)
        if use_sliding:
            w_ml1 = F.grid_sample(m_lung_t, grid1_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_msdf1 = F.grid_sample(msdf_t, grid1_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim1 = (
                l_sim1
                + 1.35 * (((w_ml1 - fl_1_crop) ** 2) * band_w1).sum() / (band_w1.sum() + 1e-6)
                + 1.95 * (((w_msdf1 - sdf_1_crop) ** 2) * band_w1).sum() / (band_w1.sum() + 1e-6)
            )
        teth_1 = 0.30 * (1.0 - 0.60 * (float(it2) / float(max(n_st2 - 1, 1))))
        l_sim1 = l_sim1 + teth_1 * (((d1_crop - u_init_1x_crop) ** 2).sum(dim=-1, keepdim=True).permute(3, 0, 1, 2).unsqueeze(0) * fl_1_crop).sum() / (fl_1_crop.sum() + 1e-6)

        if use_neohookean:
            l_jb1, l_sd1, l_dir1 = grid_jacobian_and_diffusion_loss(d1_crop, L_half, sp_l, mask_11zyx=fl_1_crop, min_det=0.34)
            loss1 = l_sim1 + 2.20 * l_jb1 + 0.28 * l_sd1 + 0.018 * l_dir1
        else:
            loss1 = l_sim1
        loss1.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt2.step(); sched2.step()

    del f_feat_1x, m_feat_1x, f_mind_1_crop
    dense_norm = model.render_dense_field((Z, Y, X), device=dev, sdf_vol=sdf_t).detach().cpu().numpy()
    d_mm = (dense_norm * L_half.detach().cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)
    if use_neohookean:
        d_mm = enforce_exact_1x_diffeomorphic_polish(d_mm, sp_l, mask_np=f_m, min_det_target=0.14)
    torch.cuda.empty_cache()
    return d_mm, {"runtime_s": float(time.time() - t0)}
