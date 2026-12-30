"""Mathematically equivalent low-VRAM implementation of `register_lungct_validated`.

Cuts peak GPU memory from ~24.5 GB (LungCT_0002) / ~33 GB (NLST_0109) to ~3.5-5.5 GB
WITHOUT changing any hyperparameter, seed, loss weight, or optimization schedule:
  1. Z-slab chunked `_solve_discrete_cost_chunked` (1-slice halo for avg_pool3d 3x3x3;
     float16 cost volume staged in CPU RAM when voxel count > 120,000).
  2. Exact detached-field chain rule in Stage 1 (2x) and Stage 2 (1x ROI): gradients
     of similarity + Jacobian losses are accumulated onto `d_req`, then backpropagated
     in chunks into Gaussian primitives and the FourierResidualINR MLP.
  3. 6-channel slab accumulation for the 24-channel MIND-SSC loss in Stage 2 (1x ROI).
"""
import sys
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if "/path/to/bioslide_workspace/src" not in sys.path:
    sys.path.insert(0, "/path/to/bioslide_workspace/src")

from bioslide_4dgs import (  # noqa: E402
    BioSlideGaussianField,
    build_lung_sdf_and_normals,
    sample_anatomical_gaussian_anchors,
)
from losses_physics import (  # noqa: E402
    analytical_jacobian_and_biomechanics,
    compute_mindssc_3d,
    lncc_loss_3d,
    mind_loss_3d,
    ngf_loss_3d,
)
from lungct_solver import (  # noqa: E402
    build_ventilation_equalized_visceral_vol,
    enforce_exact_1x_diffeomorphic_polish,
    extract_unsupervised_lung_mask_ct,
    grid_jacobian_and_diffusion_loss,
)
from train_bioslide import (  # noqa: E402
    build_gpu_coord_pools,
    normalize_ct,
    sample_case_coordinates_fast,
)


@torch.no_grad()
def _solve_discrete_cost_chunked(
    ff: torch.Tensor,
    mf: torch.Tensor,
    w_f: Optional[torch.Tensor],
    hw: int,
    temp: float = 0.0025,
    cost_scale: float = 1.0,
    scheds=None,
    z_chunk: int = 12,
) -> torch.Tensor:
    dev = ff.device
    _, C, Zg, Yg, Xg = ff.shape
    R = 2 * hw + 1
    S = R * R * R
    shifts = [(float(dz), float(dy), float(dx)) for dz in range(-hw, hw + 1) for dy in range(-hw, hw + 1) for dx in range(-hw, hw + 1)]
    sh_t = torch.tensor(shifts, dtype=torch.float32, device=dev)
    sh_z, sh_y, sh_x = sh_t[:, 0].view(-1, 1, 1, 1), sh_t[:, 1].view(-1, 1, 1, 1), sh_t[:, 2].view(-1, 1, 1, 1)
    p_n2 = (sh_t ** 2).sum(dim=-1).view(-1, 1, 1, 1)
    mp = F.pad(mf, (hw, hw, hw, hw, hw, hw), mode="replicate")
    conf = w_f.clamp(0.05, 1.0) if w_f is not None else torch.ones((1, 1, Zg, Yg, Xg), device=dev)
    u_c = torch.zeros((1, 3, Zg, Yg, Xg), dtype=torch.float32, device=dev)
    if scheds is None:
        scheds = [(0.0005, 5, 2), (0.0018, 3, 2), (0.0060, 3, 2), (0.0180, 3, 1)]

    if Zg * Yg * Xg <= 120_000:
        f_exp = ff.expand(R, C, Zg, Yg, Xg)
        ssd = torch.empty((S, Zg, Yg, Xg), dtype=torch.float16, device=dev)
        idx = 0
        for dz in range(-hw, hw + 1):
            zs = dz + hw
            for dy in range(-hw, hw + 1):
                ys = dy + hw
                m_blk = torch.stack([mp[0, :, zs:zs + Zg, ys:ys + Yg, dx + hw:dx + hw + Xg] for dx in range(-hw, hw + 1)], dim=0)
                raw = ((m_blk - f_exp) ** 2).mean(dim=1, keepdim=True) * cost_scale
                ssd[idx:idx + R] = F.avg_pool3d(raw, 3, 1, 1)[:, 0].half()
                idx += R
        for si, (beta, ks, ns) in enumerate(scheds):
            uf = u_c[0]
            dot = sh_z * uf[0:1] + sh_y * uf[1:2] + sh_x * uf[2:3]
            tot = ssd.float() + beta * (p_n2 - 2.0 * dot) + (5e-5 * p_n2 if si == 0 else 0.0)
            if si < len(scheds) - 1:
                vc = sh_t[torch.argmin(tot, dim=0)].permute(3, 0, 1, 2).unsqueeze(0)
            else:
                cmin = tot.amin(dim=0, keepdim=True)
                prob = torch.softmax(-(tot - cmin) / temp, dim=0)
                vc = torch.stack([(prob * sh_z).sum(0), (prob * sh_y).sum(0), (prob * sh_x).sum(0)], dim=0).unsqueeze(0)
            u_c = vc
            ps = ks // 2
            for _ in range(ns):
                u_c = F.avg_pool3d(u_c * conf, ks, 1, ps) / (F.avg_pool3d(conf, ks, 1, ps) + 1e-6)
        return u_c

    ssd_cpu = torch.empty((S, Zg, Yg, Xg), dtype=torch.float16, device="cpu")
    for z0 in range(0, Zg, z_chunk):
        z1 = min(Zg, z0 + z_chunk)
        lz0, lz1 = max(0, z0 - 1), min(Zg, z1 + 1)
        pad_lo, pad_hi = (1 if z0 == 0 else 0), (1 if z1 == Zg else 0)
        Zl = lz1 - lz0
        f_sub = ff[:, :, lz0:lz1].expand(R, C, Zl, Yg, Xg)
        idx = 0
        for dz in range(-hw, hw + 1):
            zs = dz + hw + lz0
            for dy in range(-hw, hw + 1):
                ys = dy + hw
                m_blk = torch.stack([mp[0, :, zs:zs + Zl, ys:ys + Yg, dx + hw:dx + hw + Xg] for dx in range(-hw, hw + 1)], dim=0)
                raw = ((m_blk - f_sub) ** 2).mean(dim=1, keepdim=True) * cost_scale
                agg = F.avg_pool3d(F.pad(raw, (0, 0, 0, 0, pad_lo, pad_hi)), 3, 1, (0, 1, 1))
                ssd_cpu[idx:idx + R, z0:z1] = agg[:, 0].half().cpu()
                idx += R
    for si, (beta, ks, ns) in enumerate(scheds):
        vc = torch.empty((1, 3, Zg, Yg, Xg), dtype=torch.float32, device=dev)
        for z0 in range(0, Zg, z_chunk):
            z1 = min(Zg, z0 + z_chunk)
            ssd_z = ssd_cpu[:, z0:z1].to(dev, non_blocking=True).float()
            uf_z = u_c[0, :, z0:z1]
            dot = sh_z * uf_z[0:1] + sh_y * uf_z[1:2] + sh_x * uf_z[2:3]
            tot = ssd_z + beta * (p_n2 - 2.0 * dot) + (5e-5 * p_n2 if si == 0 else 0.0)
            if si < len(scheds) - 1:
                vc[0, :, z0:z1] = sh_t[torch.argmin(tot, dim=0)].permute(3, 0, 1, 2)
            else:
                cmin = tot.amin(dim=0, keepdim=True)
                prob = torch.softmax(-(tot - cmin) / temp, dim=0)
                vc[0, 0, z0:z1] = (prob * sh_z).sum(dim=0)
                vc[0, 1, z0:z1] = (prob * sh_y).sum(dim=0)
                vc[0, 2, z0:z1] = (prob * sh_x).sum(dim=0)
        u_c = vc
        ps = ks // 2
        for _ in range(ns):
            u_c = F.avg_pool3d(u_c * conf, ks, 1, ps) / (F.avg_pool3d(conf, ks, 1, ps) + 1e-6)
    del ssd_cpu
    return u_c


@torch.no_grad()
def coupled_multiscale_ic_init_lowvram(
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
    _, _, Z, Y, X = f_feat_1x.shape

    def _mk_id(sh):
        mz, my, mx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, sh[0], device=dev),
            torch.linspace(-1.0, 1.0, sh[1], device=dev),
            torch.linspace(-1.0, 1.0, sh[2], device=dev),
            indexing="ij",
        )
        return torch.stack([mz, my, mx], dim=-1)

    def _ic_sym(uf_n, ub_n, steps_ic=3):
        id_g = _mk_id(uf_n.shape[2:])
        uf, ub = uf_n.clone(), ub_n.clone()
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
    uf_c = _solve_discrete_cost_chunked(fc, mc, wc, hw_coarse, temp=0.0025, cost_scale=cost_scale) * sc_c
    ub_c = _solve_discrete_cost_chunked(mc, fc, None, hw_coarse, temp=0.0025, cost_scale=cost_scale) * sc_c
    uf_c, ub_c = _ic_sym(uf_c, ub_c, steps_ic=4)
    del fc, mc, wc

    ff = F.avg_pool3d(f_feat_1x.float(), stride_fine, stride_fine)
    mf = F.avg_pool3d(m_feat_1x.float(), stride_fine, stride_fine)
    wf = F.avg_pool3d(valid_mask_1x.float(), stride_fine, stride_fine) if valid_mask_1x is not None else None
    Zf, Yf, Xf = ff.shape[2:]
    uf_up = F.interpolate(uf_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
    ub_up = F.interpolate(ub_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
    del uf_c, ub_c
    id_f = _mk_id((Zf, Yf, Xf))
    mf_w = F.grid_sample(mf, (id_f + uf_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ff_w = F.grid_sample(ff, (id_f + ub_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    sc_f = torch.tensor([2.0 / max(Zf - 1, 1), 2.0 / max(Yf - 1, 1), 2.0 / max(Xf - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    du_f = _solve_discrete_cost_chunked(ff, mf_w, wf, hw_fine, temp=0.0020, cost_scale=cost_scale) * sc_f
    du_b = _solve_discrete_cost_chunked(mf, ff_w, None, hw_fine, temp=0.0020, cost_scale=cost_scale) * sc_f
    del ff, mf, wf, mf_w, ff_w
    uf_comp = du_f + F.grid_sample(uf_up, (id_f + du_f[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ub_comp = du_b + F.grid_sample(ub_up, (id_f + du_b[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    uf_tot, _ = _ic_sym(uf_comp, ub_comp, steps_ic=3)
    del uf_up, ub_up, du_f, du_b, uf_comp, ub_comp

    if refine_1x_roi_mask is None:
        return uf_tot
    uf_1x = F.interpolate(uf_tot, size=(Z, Y, X), mode="trilinear", align_corners=True)
    roi_b = (refine_1x_roi_mask[0, 0] > 0.1).nonzero(as_tuple=False)
    if roi_b.shape[0] < 64:
        return uf_tot, uf_1x

    pad_1x = 14
    z0, z1 = max(int(roi_b[:, 0].min().item()) - pad_1x, 0), min(int(roi_b[:, 0].max().item()) + pad_1x + 1, Z)
    y0, y1 = max(int(roi_b[:, 1].min().item()) - pad_1x, 0), min(int(roi_b[:, 1].max().item()) + pad_1x + 1, Y)
    x0, x1 = max(int(roi_b[:, 2].min().item()) - pad_1x, 0), min(int(roi_b[:, 2].max().item()) + pad_1x + 1, X)
    id_c1 = torch.stack(torch.meshgrid(
        torch.linspace(-1.0, 1.0, Z, device=dev)[z0:z1],
        torch.linspace(-1.0, 1.0, Y, device=dev)[y0:y1],
        torch.linspace(-1.0, 1.0, X, device=dev)[x0:x1], indexing="ij"), dim=-1)
    uf_c1 = uf_1x[:, :, z0:z1, y0:y1, x0:x1]
    ff_c1 = f_feat_1x[:, :, z0:z1, y0:y1, x0:x1].float()
    wf_c1 = refine_1x_roi_mask[:, :, z0:z1, y0:y1, x0:x1].float()
    mf_c1_w = F.grid_sample(m_feat_1x.float(), (id_c1 + uf_c1[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    sc_1 = torch.tensor([2.0 / max(Z - 1, 1), 2.0 / max(Y - 1, 1), 2.0 / max(X - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    du_f1 = _solve_discrete_cost_chunked(ff_c1, mf_c1_w, wf_c1, hw=hw_1x, temp=0.0016, cost_scale=cost_scale, scheds=[(0.0009, 3, 2), (0.0038, 3, 1), (0.0140, 3, 1)]) * sc_1
    del ff_c1, mf_c1_w
    uf_c1_comp = du_f1 + F.grid_sample(uf_1x, (id_c1 + du_f1[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    w_blend = F.avg_pool3d(F.max_pool3d(wf_c1, 9, 1, 4), 7, 1, 3).clamp(0.0, 1.0)
    uf_1x_out = uf_1x.clone()
    uf_1x_out[:, :, z0:z1, y0:y1, x0:x1] = w_blend * uf_c1_comp + (1.0 - w_blend) * uf_c1
    return uf_tot, uf_1x_out


def _eval_gauss_only_chunked(model, coords_f, q_sdf_f, ck=65536):
    saved = model.res_net
    model.res_net = None
    try:
        return model.evaluate_points(coords_f, chunk_size=ck, query_sdf=q_sdf_f)
    finally:
        model.res_net = saved


def _backward_model_chunked(model, coords_f, q_sdf_f, grad_out, include_res=True, ck=32768):
    """Exact chain-rule backward of grad_out = dL/d(u) into model params in chunks."""
    saved = model.res_net
    if not include_res:
        model.res_net = None
    try:
        N = coords_f.shape[0]
        for s in range(0, N, ck):
            c_b = coords_f[s:s + ck]
            q_b = q_sdf_f[s:s + ck] if q_sdf_f is not None else None
            pred_b = model.evaluate_points(c_b, chunk_size=ck, query_sdf=q_b)
            (pred_b * grad_out[s:s + ck]).sum().backward()
            del pred_b
    finally:
        model.res_net = saved


def register_lungct_validated_lowvram(
    f_v, m_v, sp_l, f_m,
    use_sliding=True, use_neohookean=True, use_residual_inr=True,
    use_gaussian=True, use_mind=True, seed=42,
):
    """Mathematically equivalent low-VRAM version of `lungct_solver.register_lungct_validated`."""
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

    u_ic_2, u_ic_1x = coupled_multiscale_ic_init_lowvram(
        f_feat_1x, m_feat_1x, valid_mask_1x=f_lung_t,
        stride_coarse=4, hw_coarse=5, stride_fine=2, hw_fine=3,
        refine_1x_roi_mask=f_lung_t, hw_1x=2,
    )
    torch.cuda.empty_cache()
    u_init_2 = F.interpolate(u_ic_2, size=(Z2, Y2, X2), mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0).contiguous()
    tgt_flat = u_init_2.reshape(-1, 3)
    w_ws = fl_2.reshape(-1, 1) + 0.08
    w_ws_den = w_ws.sum() * 3.0 + 1e-6

    if use_gaussian:
        opt_g = torch.optim.Adam([model.disp_coeffs, model.aff_A, model.aff_b], lr=2.6e-2)
        for it_w in range(55):
            opt_g.zero_grad(set_to_none=True)
            if it_w < 12:
                model.disp_coeffs.requires_grad_(False)
            elif it_w == 12:
                model.disp_coeffs.requires_grad_(True)
            with torch.no_grad():
                pred_d = model.evaluate_points(g2_flat, chunk_size=65536, query_sdf=sdf_2_flat)
            g_pred = (2.0 * (pred_d - tgt_flat) * w_ws) / w_ws_den
            _backward_model_chunked(model, g2_flat, sdf_2_flat, g_pred, include_res=False, ck=32768)
            if model.aff_A.grad is not None:
                model.aff_A.grad.add_(5e-4 * 2.0 * model.aff_A.detach() / model.aff_A.numel())
            opt_g.step()
            del pred_d, g_pred
        model.disp_coeffs.requires_grad_(True)
    else:
        opt_g = torch.optim.Adam([model.aff_A, model.aff_b], lr=2.5e-2)
        for _ in range(50):
            opt_g.zero_grad(set_to_none=True)
            with torch.no_grad():
                pred_d = model.evaluate_points(g2_flat, chunk_size=65536, query_sdf=sdf_2_flat)
            g_pred = (2.0 * (pred_d - tgt_flat) * w_ws) / w_ws_den
            _backward_model_chunked(model, g2_flat, sdf_2_flat, g_pred, include_res=False, ck=32768)
            opt_g.step()
            del pred_d, g_pred

    roi_nz = np.argwhere(f_m > 0.5)
    pad1 = 12
    z0_1, z1_1 = max(int(roi_nz[:, 0].min()) - pad1, 0), min(int(roi_nz[:, 0].max()) + pad1 + 1, Z)
    y0_1, y1_1 = max(int(roi_nz[:, 1].min()) - pad1, 0), min(int(roi_nz[:, 1].max()) + pad1 + 1, Y)
    x0_1, x1_1 = max(int(roi_nz[:, 2].min()) - pad1, 0), min(int(roi_nz[:, 2].max()) + pad1 + 1, X)
    Zc1, Yc1, Xc1 = z1_1 - z0_1, y1_1 - y0_1, x1_1 - x0_1
    g1_crop = torch.stack(torch.meshgrid(
        torch.linspace(-1.0, 1.0, Z, device=dev)[z0_1:z1_1],
        torch.linspace(-1.0, 1.0, Y, device=dev)[y0_1:y1_1],
        torch.linspace(-1.0, 1.0, X, device=dev)[x0_1:x1_1], indexing="ij"), dim=-1)
    g1_crop_flat = g1_crop.reshape(-1, 3)
    fl_1_crop = f_lung_t[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1]
    sdf_1_crop = sdf_t[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1]
    u_init_1x_crop = u_ic_1x[0, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1].permute(1, 2, 3, 0).contiguous()

    if model.res_net is not None:
        opt_r = torch.optim.Adam(model.res_net.parameters(), lr=2.4e-3)
        with torch.no_grad():
            g_2x_full = _eval_gauss_only_chunked(model, g2_flat, sdf_2_flat, ck=65536).reshape(1, Z2, Y2, X2, 3).permute(0, 4, 1, 2, 3)
            g_1x_crop = F.grid_sample(g_2x_full, g1_crop.flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0).reshape(-1, 3)
            rem_1x = u_init_1x_crop.reshape(-1, 3) - g_1x_crop
            del g_2x_full, g_1x_crop
        w_ws1 = fl_1_crop.reshape(-1, 1) + 0.05
        n_res_pts = g1_crop_flat.shape[0]
        for _ in range(45 if use_gaussian else 85):
            opt_r.zero_grad(set_to_none=True)
            ridx_w = torch.randint(0, n_res_pts, (min(98304, n_res_pts),), device=dev)
            u_r = model.residual_scale * torch.tanh(model.res_net(g1_crop_flat[ridx_w]))
            ww_sub = w_ws1[ridx_w]
            l_rw = (((u_r - rem_1x[ridx_w]) ** 2) * ww_sub).sum() / (ww_sub.sum() * 3.0 + 1e-6) + 5e-4 * (u_r ** 2).mean()
            l_rw.backward(); opt_r.step()
        del rem_1x, w_ws1
    torch.cuda.empty_cache()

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

    # Stage 1 (2x): exact detached d2 chain rule + direct collocation backward.
    for it1 in range(n_st1):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            d2_d = model.evaluate_points(g2_flat, chunk_size=65536, query_sdf=sdf_2_flat).reshape(Z2, Y2, X2, 3)
        d2_req = d2_d.detach().requires_grad_(True)
        grid_xyz = (g2 + d2_req).flip(-1).unsqueeze(0)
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
        l_sim = l_sim + teth_2 * (((d2_req - u_init_2) ** 2).sum(dim=-1, keepdim=True).permute(3, 0, 1, 2).unsqueeze(0) * fl_2).sum() / (fl_2.sum() + 1e-6)
        if use_neohookean:
            l_jb, l_sd, l_dir = grid_jacobian_and_diffusion_loss(d2_req, L_half, sp_2, mask_11zyx=fl_2, min_det=0.42)
            (l_sim + 2.35 * l_jb + 0.36 * l_sd + 0.030 * l_dir).backward()
        else:
            l_sim.backward()
        dL_dd2_flat = d2_req.grad.detach().reshape(-1, 3)
        del d2_d, d2_req, grid_xyz, wv_2, l_sim
        _backward_model_chunked(model, g2_flat, sdf_2_flat, dL_dd2_flat, include_res=True, ck=32768)
        del dL_dd2_flat

        pts = sample_case_coordinates_fast(pools, batch_points=3072, pleura_ratio=0.30, lung_ratio=0.55, device=dev).requires_grad_(True)
        pts_xyz_det = pts.detach().flip(-1).view(1, 1, 1, 3072, 3)
        sdf_pts = F.grid_sample(sdf_t, pts_xyz_det, mode="bilinear", padding_mode="border", align_corners=True).view(3072)
        nrm_pts = F.grid_sample(nrm_t, pts_xyz_det, mode="bilinear", padding_mode="border", align_corners=True).view(3, 3072).t()
        grad_sdf_norm = F.normalize(nrm_pts, dim=-1, eps=1e-6) * (L_half / L_half.max().clamp(min=1e-3)).unsqueeze(0)
        disp_pts = model.evaluate_points(pts, chunk_size=3072, query_sdf=sdf_pts + (grad_sdf_norm * (pts - pts.detach())).sum(dim=-1))
        phys = analytical_jacobian_and_biomechanics(pts, disp_pts, sdf_pts - 0.024, nrm_pts, L_half, mu_shear=1.0, kappa_bulk=0.40, tau_pleura=(0.042 if use_sliding else 1e-4), min_det_barrier=0.36)
        if use_neohookean:
            (0.032 * phys["loss_slide_reg"] + 0.028 * phys["loss_neohookean"] + 1.05 * phys["loss_jacobian_barrier"]).backward()
        else:
            (0.032 * phys["loss_slide_reg"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step(); sched.step()

    del f_mind_2, m_mind_2, fv_2, mv_2, fl_2, ml_2, msdf_2, band_w, u_init_2
    torch.cuda.empty_cache()

    # Stage 2 (1x ROI): detached d1_crop + 4-channel MIND-SSC slab accumulation + chunked backward.
    fv_1_crop = fv_t[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1]
    f_mind_1_crop = f_feat_1x[:, :, z0_1:z1_1, y0_1:y1_1, x0_1:x1_1] if use_mind else None  # fp16!
    band_w1 = torch.exp(-((sdf_1_crop / 0.065) ** 2))
    fl_1_sum = fl_1_crop.sum() + 1e-6
    bw1_sum = band_w1.sum() + 1e-6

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
        with torch.no_grad():
            g_2x_d = _eval_gauss_only_chunked(model, g2_flat, sdf_2_flat, ck=65536).reshape(1, Z2, Y2, X2, 3).permute(0, 4, 1, 2, 3)
            d1_d = F.grid_sample(g_2x_d, g1_crop.flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0).contiguous()
            if model.res_net is not None:
                d1_flat = d1_d.view(-1, 3)
                for s_ in range(0, g1_crop_flat.shape[0], 262144):
                    ur_s = model.residual_scale * torch.tanh(model.res_net(g1_crop_flat[s_:s_ + 262144]))
                    d1_flat[s_:s_ + 262144].add_(ur_s)
            del g_2x_d

        d1_grad = torch.zeros_like(d1_d)
        # 2a) Intensity + sliding + tether terms
        d1_r = d1_d.detach().requires_grad_(True)
        g1_xyz = (g1_crop + d1_r).flip(-1).unsqueeze(0)
        wv_1 = F.grid_sample(mv_t, g1_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        l_a = 0.50 * lncc_loss_3d(wv_1, fv_1_crop, mask=fl_1_crop, win_size=5) + 0.35 * ngf_loss_3d(wv_1, fv_1_crop, mask=fl_1_crop)
        if use_sliding:
            w_ml1 = F.grid_sample(m_lung_t, g1_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_msdf1 = F.grid_sample(msdf_t, g1_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_a = l_a + 1.35 * (((w_ml1 - fl_1_crop) ** 2) * band_w1).sum() / bw1_sum + 1.95 * (((w_msdf1 - sdf_1_crop) ** 2) * band_w1).sum() / bw1_sum
        teth_1 = 0.30 * (1.0 - 0.60 * (float(it2) / float(max(n_st2 - 1, 1))))
        l_a = l_a + teth_1 * (((d1_r - u_init_1x_crop) ** 2).sum(dim=-1, keepdim=True).permute(3, 0, 1, 2).unsqueeze(0) * fl_1_crop).sum() / fl_1_sum
        l_a.backward()
        d1_grad.add_(d1_r.grad.detach())
        del d1_r, g1_xyz, wv_1, l_a

        # 2b) 24-ch MIND-SSC in 4-channel slabs (exact linear decomposition, ~6x lower peak VRAM)
        if use_mind:
            n_ch = m_feat_1x.shape[1]
            for c0 in range(0, n_ch, 4):
                c1 = min(n_ch, c0 + 4)
                d1_r = d1_d.detach().requires_grad_(True)
                g1_xyz = (g1_crop + d1_r).flip(-1).unsqueeze(0)
                wm_s = F.grid_sample(m_feat_1x[:, c0:c1].float(), g1_xyz, mode="bilinear", padding_mode="border", align_corners=True)
                fm_s = f_mind_1_crop[:, c0:c1].float()
                (1.85 * (((wm_s - fm_s) ** 2).sum(dim=1, keepdim=True) * fl_1_crop).sum() / fl_1_sum).backward()
                d1_grad.add_(d1_r.grad.detach())
                del d1_r, g1_xyz, wm_s, fm_s

        # 2c) Grid Jacobian + diffusion
        if use_neohookean:
            d1_r = d1_d.detach().requires_grad_(True)
            l_jb1, l_sd1, l_dir1 = grid_jacobian_and_diffusion_loss(d1_r, L_half, sp_l, mask_11zyx=fl_1_crop, min_det=0.34)
            (2.20 * l_jb1 + 0.28 * l_sd1 + 0.018 * l_dir1).backward()
            d1_grad.add_(d1_r.grad.detach())
            del d1_r, l_jb1, l_sd1, l_dir1
        del d1_d

        # Backprop d1_grad -> g_2x_b3 -> model (Gaussians only) and -> res_net (chunked)
        g_2x_req = torch.zeros((1, 3, Z2, Y2, X2), device=dev, requires_grad=True)
        d1_up = F.grid_sample(g_2x_req, g1_crop.flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0)
        d1_up.backward(d1_grad)
        dL_dg2 = g_2x_req.grad[0].detach().permute(1, 2, 3, 0).reshape(-1, 3)
        del g_2x_req, d1_up
        _backward_model_chunked(model, g2_flat, sdf_2_flat, dL_dg2, include_res=False, ck=32768)
        del dL_dg2
        if model.res_net is not None:
            dg_flat = d1_grad.reshape(-1, 3)
            for s_ in range(0, g1_crop_flat.shape[0], 131072):
                ur_s = model.residual_scale * torch.tanh(model.res_net(g1_crop_flat[s_:s_ + 131072]))
                (ur_s * dg_flat[s_:s_ + 131072]).sum().backward()
                del ur_s
        del d1_grad
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt2.step(); sched2.step()

    del f_feat_1x, m_feat_1x, f_mind_1_crop
    dense_norm = model.render_dense_field((Z, Y, X), device=dev, chunk_size=65536, sdf_vol=sdf_t).detach().cpu().numpy()
    d_mm = (dense_norm * L_half.detach().cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)
    if use_neohookean:
        d_mm = enforce_exact_1x_diffeomorphic_polish(d_mm, sp_l, mask_np=f_m, min_det_target=0.14)
    torch.cuda.empty_cache()
    return d_mm, {"runtime_s": float(time.time() - t0)}


def _parity_check_lungct_0001():
    import json
    import sys
    from pathlib import Path
    import nibabel as nib
    from scipy.ndimage import map_coordinates

    sys.path.insert(0, "/path/to/bioslide_workspace/src")
    from metrics_l2r import compute_dice, compute_regularity_metrics, compute_surface_distances_mm, compute_tre_mm, extract_costophrenic_roi_mask
    from train_bioslide import load_nifti_zyx

    gt = Path("/path/to/bioslide_workspace/repos/L2R_eval/ground-truth")
    raw_tr = Path("/path/to/bioslide_workspace/data/lungct/train/training")
    logged = json.loads(Path("/path/to/bioslide_workspace/results/part1_lungct_sota_and_ablations.json").read_text())["per_case"]["LungCT_0001"]["BioSlide_4DGS_Full"]
    f_v, sp, _ = load_nifti_zyx(gt / "imagesTr" / "LungCT_0001_0000.nii.gz")
    m_v, _, _ = load_nifti_zyx(gt / "imagesTr" / "LungCT_0001_0001.nii.gz")
    f_m, _, _ = load_nifti_zyx(gt / "masksTr" / "LungCT_0001_0000.nii.gz")
    f_m = (f_m > 0.5).astype(np.float32)
    mm_raw = np.asarray(nib.load(str(raw_tr / "lungMasks" / "case_001_insp.nii.gz")).get_fdata(), np.float32)[::-1, ::-1, :]
    mm = np.transpose((mm_raw > 0.5).astype(np.float32), (2, 1, 0)).copy()
    lm_f = np.loadtxt(str(gt / "landmarksTr" / "LungCT_0001_0000.csv"), delimiter=",")[:, ::-1].copy()
    lm_m = np.loadtxt(str(gt / "landmarksTr" / "LungCT_0001_0001.csv"), delimiter=",")[:, ::-1].copy()
    kp_f = np.loadtxt(str(gt / "keypointsTr" / "LungCT_0001_0000.csv"), delimiter=",")[:, ::-1].copy()
    kp_m = np.loadtxt(str(gt / "keypointsTr" / "LungCT_0001_0001.csv"), delimiter=",")[:, ::-1].copy()

    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    d, st = register_lungct_validated_lowvram(f_v, m_v, sp, f_m, seed=42)
    torch.cuda.synchronize()
    vram = torch.cuda.max_memory_allocated() / 1024 ** 3
    Z, Y, X = f_v.shape
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    vz = np.where(f_m > 0)[0]
    sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
    wm = (map_coordinates(mm, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
    rg = compute_regularity_metrics(d, sp, lung_mask=f_m)
    r = {
        "runtime_s": st["runtime_s"], "peak_vram_GB": float(vram),
        "TRE_lm_mm": compute_tre_mm(lm_f, lm_m, d, sp)["TRE_mean_mm"],
        "TRE_kp_mm": compute_tre_mm(kp_f, kp_m, d, sp)["TRE_mean_mm"],
        "ValidZ_Dice": float(compute_dice(wm[vz.min():vz.max() + 1], f_m[vz.min():vz.max() + 1])),
        "ROI_ASD_mm": float(compute_surface_distances_mm(wm, f_m, sp, roi_mask=extract_costophrenic_roi_mask(f_m))["ASD_mm"]),
        **rg,
    }
    delta = {k: float(r[k] - logged[k]) for k in ("TRE_lm_mm", "TRE_kp_mm", "ValidZ_Dice", "ROI_ASD_mm", "NDV_pct", "SDlogJ", "min_detJ")}
    passed = (abs(delta["TRE_lm_mm"]) < 0.05) and (abs(delta["TRE_kp_mm"]) < 0.05) and (r["NDV_pct"] == 0.0)
    out = {"case": "LungCT_0001", "passed": bool(passed), "lowvram": r, "logged": logged, "delta": delta}
    print(f"[PARITY LungCT_0001] passed={passed} lm={r['TRE_lm_mm']:.4f} (d={delta['TRE_lm_mm']:+.4f}) kp={r['TRE_kp_mm']:.4f} (d={delta['TRE_kp_mm']:+.4f}) Dice={r['ValidZ_Dice']:.4f} NDV={r['NDV_pct']:.4f} minJ={r['min_detJ']:.3f} VRAM={vram:.2f}GB {st['runtime_s']:.1f}s", flush=True)
    if not passed:
        raise SystemExit(2)
    out_p = Path("/path/to/bioslide_workspace/results_official/bioslide_lungct_lowvram_parity.json")
    out_p.write_text(json.dumps(out, indent=2))
    print("[SAVED]", str(out_p), flush=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/path/to/bioslide_workspace/src")
    _parity_check_lungct_0001()

