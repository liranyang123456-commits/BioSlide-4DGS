"""Low-VRAM, mathematically equivalent 5-breath 4D-CT runner (MP1..MP5 x P112, P107, P113).

Reduces peak GPU memory from ~19.5 GB to ~3.5-5.0 GB without changing ANY algorithm parameter,
seed, or mathematical operation:
  1. Z-slab chunking (with 1-slice halo for avg_pool3d 3x3x3) inside `_solve_discrete`
     (runs under torch.no_grad()), cutting the (343, Z, Y, X) cost volume allocation by ~6-8x.
  2. CPU staging of the 10 full-resolution phase volumes/masks/SDFs/MIND tensors (server has >700 GB RAM).
  3. Gradient checkpointing per non-reference phase during the joint periodic 4DGS optimization loop.

Writes checkpoints after every cycle to:
  /path/to/bioslide_workspace/results_official/4dct_multibreath_5breaths.json
(or _lowvram_verify.json when EXT_VERIFY=1).
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from baselines_m2 import _ensure_repo_paths  # noqa: E402
from bioslide_4dgs import BioSlideGaussianField, build_lung_sdf_and_normals, sample_anatomical_gaussian_anchors  # noqa: E402
from losses_physics import compute_mindssc_3d, lncc_loss_3d, mind_loss_3d  # noqa: E402
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import (  # noqa: E402
    enforce_exact_1x_diffeomorphic_polish,
    extract_body_and_lung_masks,
    grid_jacobian_and_diffusion_loss_b3zyx,
    normalize_ct,
)

VERIFY = os.environ.get("EXT_VERIFY", "0") == "1"
SIX = os.environ.get("SIX") == "1"        # all six patients, with the error at the corrField correspondences
sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
from ct4d_tre import tre4d  # noqa: E402
CUR = {"key": None}
Z_CHUNK = int(os.environ.get("LOWVRAM_ZCHUNK", "8"))
RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@torch.no_grad()
def _solve_discrete_chunked(
    ff: torch.Tensor,
    mf: torch.Tensor,
    w_f: Optional[torch.Tensor],
    hw: int,
    temp: float = 0.0024,
    mask_cost_by_valid: bool = False,
    cost_scale: float = 1.0,
    z_chunk: int = Z_CHUNK,
) -> torch.Tensor:
    """Mathematically equivalent Z-chunked version of `_solve_discrete` in train_bioslide.py."""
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
    scheds = [(0.0005, 5, 2), (0.0018, 3, 2), (0.0060, 3, 2), (0.0180, 3, 1)]

    if Zg * Yg * Xg <= 120_000:
        f_exp = ff.expand(R, C, Zg, Yg, Xg)
        ssd = torch.empty((S, Zg, Yg, Xg), dtype=torch.float16, device=dev)
        idx = 0
        for dz in range(-hw, hw + 1):
            zs = dz + hw
            for dy in range(-hw, hw + 1):
                ys = dy + hw
                m_blk = torch.stack([mp[0, :, zs : zs + Zg, ys : ys + Yg, dx + hw : dx + hw + Xg] for dx in range(-hw, hw + 1)], dim=0)
                raw = ((m_blk - f_exp) ** 2).mean(dim=1, keepdim=True) * cost_scale
                if mask_cost_by_valid and w_f is not None:
                    ws = w_f.clamp(0.02, 1.0)
                    agg = F.avg_pool3d(raw * ws, 3, 1, 1) / F.avg_pool3d(ws, 3, 1, 1)
                else:
                    agg = F.avg_pool3d(raw, 3, 1, 1)
                ssd[idx : idx + R] = agg[:, 0].half()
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

    # Large fine grid: cache aggregated float16 cost volume on CPU RAM (709 GB available).
    ssd_cpu = torch.empty((S, Zg, Yg, Xg), dtype=torch.float16, device="cpu")
    for z0 in range(0, Zg, z_chunk):
        z1 = min(Zg, z0 + z_chunk)
        lz0, lz1 = max(0, z0 - 1), min(Zg, z1 + 1)
        pad_lo = 1 if z0 == 0 else 0
        pad_hi = 1 if z1 == Zg else 0
        Zl = lz1 - lz0
        f_sub = ff[:, :, lz0:lz1].expand(R, C, Zl, Yg, Xg)
        w_sub = w_f[:, :, lz0:lz1].clamp(0.02, 1.0) if (mask_cost_by_valid and w_f is not None) else None
        idx = 0
        for dz in range(-hw, hw + 1):
            zs = dz + hw + lz0
            for dy in range(-hw, hw + 1):
                ys = dy + hw
                m_blk = torch.stack([mp[0, :, zs : zs + Zl, ys : ys + Yg, dx + hw : dx + hw + Xg] for dx in range(-hw, hw + 1)], dim=0)
                raw = ((m_blk - f_sub) ** 2).mean(dim=1, keepdim=True) * cost_scale
                if w_sub is not None:
                    num = F.pad(raw * w_sub, (0, 0, 0, 0, pad_lo, pad_hi))
                    den = F.pad(w_sub, (0, 0, 0, 0, pad_lo, pad_hi))
                    agg = F.avg_pool3d(num, 3, 1, (0, 1, 1)) / F.avg_pool3d(den, 3, 1, (0, 1, 1))
                else:
                    agg = F.avg_pool3d(F.pad(raw, (0, 0, 0, 0, pad_lo, pad_hi)), 3, 1, (0, 1, 1))
                ssd_cpu[idx : idx + R, z0:z1] = agg[:, 0].half().cpu()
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
def coupled_ic_chunked(
    f_feat_1x: torch.Tensor,
    m_feat_1x: torch.Tensor,
    stride_c: Tuple[int, int, int],
    hw_coarse: int,
    stride_f: Tuple[int, int, int],
    hw_fine: int,
) -> torch.Tensor:
    """Exact low-VRAM counterpart of `coupled_multiscale_ic_init_aniso` for 4D-CT."""
    dev = f_feat_1x.device

    def _mk_id(sh: Tuple[int, int, int]) -> torch.Tensor:
        mz, my, mx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, sh[0], device=dev),
            torch.linspace(-1.0, 1.0, sh[1], device=dev),
            torch.linspace(-1.0, 1.0, sh[2], device=dev),
            indexing="ij",
        )
        return torch.stack([mz, my, mx], dim=-1)

    def _ic_sym(uf: torch.Tensor, ub: torch.Tensor, n_it: int) -> Tuple[torch.Tensor, torch.Tensor]:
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
    Zc, Yc, Xc = fc.shape[2:]
    sc_c = torch.tensor([2.0 / max(Zc - 1, 1), 2.0 / max(Yc - 1, 1), 2.0 / max(Xc - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    uf_c = _solve_discrete_chunked(fc, mc, None, hw_coarse, temp=0.0025) * sc_c
    ub_c = _solve_discrete_chunked(mc, fc, None, hw_coarse, temp=0.0025) * sc_c
    uf_c, ub_c = _ic_sym(uf_c, ub_c, 4)

    ff = F.avg_pool3d(f_feat_1x.float(), kernel_size=stride_f, stride=stride_f)
    mf = F.avg_pool3d(m_feat_1x.float(), kernel_size=stride_f, stride=stride_f)
    Zf, Yf, Xf = ff.shape[2:]
    uf_up = F.interpolate(uf_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
    ub_up = F.interpolate(ub_c, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
    del fc, mc, uf_c, ub_c

    id_f = _mk_id((Zf, Yf, Xf))
    mf_w = F.grid_sample(mf, (id_f + uf_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ff_w = F.grid_sample(ff, (id_f + ub_up[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    sc_f = torch.tensor([2.0 / max(Zf - 1, 1), 2.0 / max(Yf - 1, 1), 2.0 / max(Xf - 1, 1)], device=dev).view(1, 3, 1, 1, 1)
    du_f = _solve_discrete_chunked(ff, mf_w, None, hw_fine, temp=0.0020) * sc_f
    du_b = _solve_discrete_chunked(mf, ff_w, None, hw_fine, temp=0.0020) * sc_f
    del ff, mf, mf_w, ff_w

    uf_comp = du_f + F.grid_sample(uf_up, (id_f + du_f[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    ub_comp = du_b + F.grid_sample(ub_up, (id_f + du_b[0].permute(1, 2, 3, 0)).flip(-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    uf_tot, _ = _ic_sym(uf_comp, ub_comp, 3)
    return uf_tot


def _mind_cpu(vol_np: np.ndarray, dev: torch.device) -> torch.Tensor:
    vt = torch.from_numpy(vol_np)[None, None].to(dev)
    m = compute_mindssc_3d(vt, radius=1, dilation=2).half().cpu()
    del vt
    return m


def _pool_cpu(t_cpu: torch.Tensor, stride_f: Tuple[int, int, int], to_float: bool = False) -> torch.Tensor:
    x = t_cpu.float() if to_float else t_cpu
    return F.avg_pool3d(x, kernel_size=stride_f, stride=stride_f)


def _prepare_4dct(phases_vol: List[np.ndarray], spacing_zyx: Tuple[float, float, float], ref_idx: int, ref_mask: np.ndarray, num_gaussians: int, seed: int, dev: torch.device):
    T = len(phases_vol)
    norm_pairs = [normalize_ct(v, extrapolate_fov=True) for v in phases_vol]
    norm_vols = [p[0] for p in norm_pairs]
    fovs = [p[1] for p in norm_pairs]
    f_norm, f_fov = norm_vols[ref_idx], fovs[ref_idx]
    Z, Y, X = f_norm.shape
    sz, sy, sx = [float(s) for s in spacing_zyx]
    L_half = torch.tensor([0.5 * (Z - 1) * sz, 0.5 * (Y - 1) * sy, 0.5 * (X - 1) * sx], device=dev, dtype=torch.float32)
    ref_m = (ref_mask > 0.5).astype(np.float32)
    auto_masks = []
    for t in range(T):
        if t == ref_idx:
            auto_masks.append(ref_m)
        else:
            fn_r, ff_r = normalize_ct(phases_vol[t], extrapolate_fov=False)
            _, lm = extract_body_and_lung_masks(phases_vol[t], fn_r, ff_r)
            auto_masks.append((lm > 0.5).astype(np.float32))
    sdf_np, _ = build_lung_sdf_and_normals(ref_m, spacing_zyx)
    msdfs_np = [sdf_np if t == ref_idx else build_lung_sdf_and_normals(auto_masks[t], spacing_zyx)[0] for t in range(T)]
    anchors_np, scale_mult_np = sample_anatomical_gaussian_anchors(f_norm, ref_m, num_gaussians=num_gaussians, seed=seed, sdf_norm=sdf_np, fov_mask=f_fov)
    sdf_t = torch.from_numpy(sdf_np)[None, None].to(dev)
    anc_t = torch.from_numpy(anchors_np).to(dev)
    anc_sdf_t = F.grid_sample(sdf_t, anc_t.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).view(-1)
    is_aniso_z = (sz >= 2.2 * min(sy, sx)) or (Z <= 120)
    stride_c = (2, 4, 4) if is_aniso_z else (4, 4, 4)
    stride_f = (1, 2, 2) if is_aniso_z else (2, 2, 2)
    Zf, Yf, Xf = Z // stride_f[0], Y // stride_f[1], X // stride_f[2]
    sp_f = (sz * stride_f[0], sy * stride_f[1], sx * stride_f[2])
    # Keep full-res MIND on CPU RAM; compute strided tensors on CPU then stage compact tensors to GPU.
    minds_1x_cpu = [_mind_cpu(norm_vols[t], dev) for t in range(T)]
    nvols_f = [_pool_cpu(torch.from_numpy(norm_vols[t])[None, None], stride_f).to(dev) for t in range(T)]
    minds_f = [_pool_cpu(minds_1x_cpu[t], stride_f, to_float=True).to(dev) for t in range(T)]
    amasks_f = [_pool_cpu(torch.from_numpy((auto_masks[t] > 0.5).astype(np.float32))[None, None], stride_f).to(dev) for t in range(T)]
    msdfs_f = [_pool_cpu(torch.from_numpy(msdfs_np[t])[None, None], stride_f).to(dev) for t in range(T)]
    return dict(T=T, Z=Z, Y=Y, X=X, Zf=Zf, Yf=Yf, Xf=Xf, stride_c=stride_c, stride_f=stride_f, sp_f=sp_f,
                L_half=L_half, ref_m=ref_m, sdf_t=sdf_t, anc_t=anc_t, anc_sdf_t=anc_sdf_t,
                scale_mult_np=scale_mult_np, minds_1x_cpu=minds_1x_cpu, nvols_f=nvols_f,
                minds_f=minds_f, amasks_f=amasks_f, msdfs_f=msdfs_f)


def _fit_4dgs_lowvram(phases_vol, spacing_zyx, ref_idx=0, ref_mask=None, num_gaussians=896, num_time_bases=6, steps=56, seed=42, lr_gauss=2.2e-3, lr_inr=2.0e-3, precomputed_u_inits=None, precomputed_p=None):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    p = precomputed_p if precomputed_p is not None else _prepare_4dct(phases_vol, spacing_zyx, ref_idx, ref_mask, num_gaussians, seed, DEV)
    T, Z, Y, X, Zf, Yf, Xf = p["T"], p["Z"], p["Y"], p["X"], p["Zf"], p["Yf"], p["Xf"]
    Zg, Yg, Xg = min(Zf, 64), min(Yf, 72), min(Xf, 72)
    K_t = max(int(num_time_bases), 4)
    model = BioSlideGaussianField(
        init_anchors_zyx=p["anc_t"], num_time_bases=K_t, init_sigma=0.13,
        init_scale_mult=torch.from_numpy(p["scale_mult_np"]).to(DEV), use_residual_inr=False,
        use_affine_stem=True, max_disp_norm=0.34, anchor_sdf=p["anc_sdf_t"],
        pleura_beta=1.25, pleura_tau=0.028, pleura_offset=0.012,
    ).to(DEV)
    res_lattice = nn.Parameter(torch.zeros((K_t, 3, Zg, Yg, Xg), dtype=torch.float32, device=DEV))
    non_ref = [t for t in range(T) if t != ref_idx]
    if precomputed_u_inits is not None:
        u_inits_cpu = precomputed_u_inits
    else:
        ref_mind_gpu = p["minds_1x_cpu"][ref_idx].to(DEV)
        u_inits_cpu = [torch.zeros((3, Zf, Yf, Xf), dtype=torch.float32)] * T
        for t in non_ref:
            tm = p["minds_1x_cpu"][t].to(DEV)
            u_inits_cpu[t] = coupled_ic_chunked(ref_mind_gpu, tm, p["stride_c"], 4, p["stride_f"], 3)[0].cpu()
            del tm
        del ref_mind_gpu
        torch.cuda.empty_cache()

    B_mat = torch.zeros((T, K_t), dtype=torch.float32, device=DEV)
    for t in non_ref:
        B_mat[t] = model._time_basis(torch.tensor(float((t - ref_idx) % T) / float(T), device=DEV), DEV, torch.float32)
    reg_vec = [[0.0, 0.012, 0.065, 0.22][min(k // 2, 3)] for k in range(K_t)]
    proj_M = (B_mat @ torch.linalg.solve(B_mat.t() @ B_mat + torch.diag(torch.tensor(reg_vec, device=DEV)), B_mat.t())).cpu()
    u_smooth_cpu = torch.einsum("st,tczyx->sczyx", proj_M, torch.stack(u_inits_cpu, dim=0))
    u_smooth_cpu[ref_idx].zero_()
    u_smooth_g = F.interpolate(u_smooth_cpu, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True).to(DEV)
    u_smooth_nr = u_smooth_cpu[non_ref].to(DEV)
    del u_inits_cpu, u_smooth_cpu

    mzg, myg, mxg = torch.meshgrid(torch.linspace(-1, 1, Zg, device=DEV), torch.linspace(-1, 1, Yg, device=DEV), torch.linspace(-1, 1, Xg, device=DEV), indexing="ij")
    gg_flat = torch.stack([mzg, myg, mxg], dim=-1).reshape(-1, 3)
    sdf_g_flat = F.interpolate(p["sdf_t"], size=(Zg, Yg, Xg), mode="trilinear", align_corners=True).reshape(-1)
    fl_g = F.interpolate(p["amasks_f"][ref_idx], size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)
    w_ws = fl_g.reshape(-1, 1) + 0.10
    opt_ws = torch.optim.Adam([model.disp_coeffs, model.aff_A, model.aff_b], lr=3.2e-2)
    with torch.no_grad():
        w_sp_ws = model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
    for _ in range(42):
        opt_ws.zero_grad(set_to_none=True)
        l_w = 0.0
        for t in non_ref:
            ph = float((t - ref_idx) % T) / float(T)
            pred_t = model.evaluate_from_spatial_weights(gg_flat, w_sp_ws, phase=ph)
            tgt_t = u_smooth_g[t].permute(1, 2, 3, 0).reshape(-1, 3)
            l_w = l_w + (((pred_t - tgt_t) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6)
        (l_w / float(len(non_ref)) + 3e-4 * (model.aff_A ** 2).mean()).backward()
        opt_ws.step()
    del w_sp_ws

    with torch.no_grad():
        w_sp = model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
        rem_list = [torch.zeros((3, Zg, Yg, Xg), device=DEV) if t == ref_idx else
                    (u_smooth_g[t] - model.evaluate_from_spatial_weights(gg_flat, w_sp, phase=float((t - ref_idx) % T) / float(T)).reshape(Zg, Yg, Xg, 3).permute(3, 0, 1, 2))
                    for t in range(T)]
        pinv_vec = [[0.012, 0.032, 0.095, 0.25][min(k // 2, 3)] for k in range(K_t)]
        coeff_pinv = torch.linalg.solve(B_mat.t() @ B_mat + torch.diag(torch.tensor(pinv_vec, device=DEV)), B_mat.t())
        res_init = torch.einsum("kt,tczyx->kczyx", coeff_pinv, torch.stack(rem_list, dim=0))
        res_lattice.copy_(F.avg_pool3d(res_init.reshape(K_t * 3, 1, Zg, Yg, Xg), 3, 1, 1).reshape(K_t, 3, Zg, Yg, Xg))
        del rem_list, res_init, u_smooth_g, w_sp
    torch.cuda.empty_cache()

    fl_f, msdf_ref = p["amasks_f"][ref_idx], p["msdfs_f"][ref_idx]
    band_f = torch.exp(-((msdf_ref / 0.08) ** 2))
    fl_m = (fl_f > 0.35).float()
    nvol_ref, mind_ref = p["nvols_f"][ref_idx], p["minds_f"][ref_idx]
    mzf, myf, mxf = torch.meshgrid(torch.linspace(-1, 1, Zf, device=DEV), torch.linspace(-1, 1, Yf, device=DEV), torch.linspace(-1, 1, Xf, device=DEV), indexing="ij")
    gf = torch.stack([mzf, myf, mxf], dim=-1)
    B_nr = B_mat[non_ref]
    n_nr = len(non_ref)
    n_joint = min(max(int(steps), 48), 64)
    opt = torch.optim.Adam([{"params": [model.disp_coeffs, model.mu, model.log_sigma, model.alpha_logit], "lr": lr_gauss},
                            {"params": [model.aff_A, model.aff_b], "lr": 7e-4},
                            {"params": [res_lattice], "lr": lr_inr}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_joint, eta_min=2e-4)

    # Exact per-phase checkpointed backward: identical loss & gradients as stacked loop, ~6x lower activation VRAM.
    def _phase_terms(u_f_1, nv_t, am_t, ms_t, md_t, u_sm_1):
        df = u_f_1[0].permute(1, 2, 3, 0)
        g_xyz = (gf + df).flip(-1).unsqueeze(0)
        wv_f = F.grid_sample(nv_t, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        w_ml = F.grid_sample(am_t, g_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
        w_ms = F.grid_sample(ms_t, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        wm_f = F.grid_sample(md_t, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
        ls = (0.35 * lncc_loss_3d(wv_f, nvol_ref, mask=fl_f, win_size=7)
              + 1.65 * (((w_ml - fl_f) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
              + 1.95 * (((w_ms - msdf_ref) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
              + (2.85 * 1.05) * mind_loss_3d(wm_f, mind_ref, mask=fl_f))
        jb, sdj, dr = grid_jacobian_and_diffusion_loss_b3zyx(u_f_1, p["L_half"], p["sp_f"], mask_11zyx=fl_f, min_det=0.50)
        teth = (((u_f_1 - u_sm_1) ** 2) * fl_m).sum() / (fl_m.sum() * float(n_nr) + 1e-6)
        return ls, jb, sdj, dr, teth

    for it_j in range(n_joint):
        opt.zero_grad(set_to_none=True)
        # Compute detached ug_nr_g + ur_nr_g ONCE per iter (exact same math, 10x fewer spatial-weight passes).
        with torch.no_grad():
            w_sp_d = model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
            ug_nr_d = torch.stack([model.evaluate_from_spatial_weights(gg_flat, w_sp_d, phase=float((t - ref_idx) % T) / float(T)).reshape(Zg, Yg, Xg, 3).permute(3, 0, 1, 2) for t in non_ref], dim=0)
            ur_nr_d = 0.095 * torch.tanh(torch.einsum("tk,kczyx->tczyx", B_nr, res_lattice) / 0.095)
            u_g_nr_d = ug_nr_d + ur_nr_d
            uf_nr_d = F.interpolate(u_g_nr_d, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
            del w_sp_d, ug_nr_d, ur_nr_d
        u_all_d = []
        ptr = 0
        for t in range(T):
            u_all_d.append(torch.zeros((1, 3, Zf, Yf, Xf), device=DEV) if t == ref_idx else uf_nr_d[ptr:ptr + 1])
            ptr += (0 if t == ref_idx else 1)
        u_all_req = torch.cat(u_all_d, dim=0).detach().requires_grad_(True)
        acc_mm = (torch.roll(u_all_req, -1, 0) - 2.0 * u_all_req + torch.roll(u_all_req, 1, 0)) * p["L_half"].view(1, 3, 1, 1, 1)
        l_acc = (torch.sqrt((acc_mm ** 2).sum(1, keepdim=True) + 0.02) * fl_m).sum() / (fl_m.sum() * float(T) + 1e-6)
        (0.30 * l_acc).backward()
        dL_duf_nr = u_all_req.grad[non_ref].detach()
        del u_all_req, u_all_d, uf_nr_d, acc_mm

        teth_4d = 0.45 * (1.0 - 0.35 * (float(it_j) / float(max(n_joint - 1, 1))))
        # Exact chain rule: reuse u_g_nr_d and fold dL_duf_nr into a single backward through interpolate.
        dL_dug_g = torch.zeros((n_nr, 3, Zg, Yg, Xg), device=DEV)
        for i_nr, t in enumerate(non_ref):
            u_g_req = u_g_nr_d[i_nr:i_nr + 1].detach().requires_grad_(True)
            u_f_1 = F.interpolate(u_g_req, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
            ls, jb, sdj, dr, teth = _phase_terms(u_f_1, p["nvols_f"][t], p["amasks_f"][t], p["msdfs_f"][t], p["minds_f"][t], u_smooth_nr[i_nr:i_nr + 1])
            l_part = (ls / float(n_nr)) + (3.15 * jb + 2.20 * sdj + 0.075 * dr) / float(n_nr) + teth_4d * teth
            l_part.backward()
            u_f_tmp = u_g_req.detach().requires_grad_(True)
            u_f_up = F.interpolate(u_f_tmp, size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
            u_f_up.backward(dL_duf_nr[i_nr:i_nr + 1])
            dL_dug_g[i_nr] = u_g_req.grad[0] + u_f_tmp.grad[0]
            del u_g_req, u_f_1, u_f_tmp, u_f_up, ls, jb, sdj, dr, teth, l_part
        del u_g_nr_d

        # Backprop dL_dug_g into res_lattice (cheap) and into model params in Z-chunks (tiny VRAM!).
        lin_r = torch.einsum("tk,kczyx->tczyx", B_nr, res_lattice)
        ur_nr_g = 0.095 * torch.tanh(lin_r / 0.095)
        ur_nr_g.backward(dL_dug_g)
        del lin_r, ur_nr_g
        # Smoothness reg on res_lattice
        l_res = ((res_lattice[:, :, 1:] - res_lattice[:, :, :-1]) ** 2).mean() + ((res_lattice[:, :, :, 1:] - res_lattice[:, :, :, :-1]) ** 2).mean() + ((res_lattice[:, :, :, :, 1:] - res_lattice[:, :, :, :, :-1]) ** 2).mean()
        (20.0 * l_res).backward()
        # Chunked exact backward into model parameters (mu, log_sigma, alpha_logit, disp_coeffs, aff_A, aff_b)
        N_g = gg_flat.shape[0]
        dL_dflat = dL_dug_g.permute(0, 2, 3, 4, 1).reshape(n_nr, N_g, 3)
        ck = 32768
        for s in range(0, N_g, ck):
            c_b = gg_flat[s:s + ck]
            q_b = sdf_g_flat[s:s + ck]
            w_b = model.compute_spatial_weights(c_b, chunk_size=ck, query_sdf=q_b)
            loss_chk = 0.0
            for i_nr, t in enumerate(non_ref):
                pr_b = model.evaluate_from_spatial_weights(c_b, w_b, phase=float((t - ref_idx) % T) / float(T))
                loss_chk = loss_chk + (pr_b * dL_dflat[i_nr, s:s + ck]).sum()
            loss_chk.backward()
            del w_b, loss_chk
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [res_lattice], max_norm=2.0)
        opt.step(); sched.step()

    with torch.no_grad():
        w_sp = model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
        ug_nr_g = torch.stack([model.evaluate_from_spatial_weights(gg_flat, w_sp, phase=float((t - ref_idx) % T) / float(T)).reshape(Zg, Yg, Xg, 3).permute(3, 0, 1, 2) for t in non_ref], dim=0)
        ur_nr_g = 0.095 * torch.tanh(torch.einsum("tk,kczyx->tczyx", B_nr, res_lattice) / 0.095)
        u_1x_nr = F.interpolate(ug_nr_g + ur_nr_g, size=(Z, Y, X), mode="trilinear", align_corners=True).cpu().numpy()
        del w_sp, ug_nr_g, ur_nr_g
    L_half_np = p["L_half"].detach().cpu().numpy().reshape(3, 1, 1, 1)
    disps, ptr = [], 0
    for t in range(T):
        if t == ref_idx:
            disps.append(np.zeros((3, Z, Y, X), dtype=np.float32))
        else:
            dm = enforce_exact_1x_diffeomorphic_polish((u_1x_nr[ptr] * L_half_np).astype(np.float32), spacing_zyx, mask_np=p["ref_m"], min_det_target=0.15)
            disps.append(dm); ptr += 1
    return disps, {"runtime_s": float(time.time() - t0)}


def _fit_3dgs_lowvram(phases_vol, spacing_zyx, ref_idx=0, ref_mask=None, num_gaussians=896, steps=52, seed=42, lr_gauss=2.2e-3, lr_inr=2.0e-3, precomputed_u_inits=None, precomputed_p=None):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    p = precomputed_p if precomputed_p is not None else _prepare_4dct(phases_vol, spacing_zyx, ref_idx, ref_mask, num_gaussians, seed, DEV)
    T, Z, Y, X, Zf, Yf, Xf = p["T"], p["Z"], p["Y"], p["X"], p["Zf"], p["Yf"], p["Xf"]
    Zg, Yg, Xg = min(Zf, 56), min(Yf, 56), min(Xf, 56)
    fl_f, msdf_ref = p["amasks_f"][ref_idx], p["msdfs_f"][ref_idx]
    fl_m = (fl_f > 0.35).float()
    band_f = torch.exp(-((msdf_ref / 0.08) ** 2))
    nvol_ref, mind_ref = p["nvols_f"][ref_idx], p["minds_f"][ref_idx]
    mzg, myg, mxg = torch.meshgrid(torch.linspace(-1, 1, Zg, device=DEV), torch.linspace(-1, 1, Yg, device=DEV), torch.linspace(-1, 1, Xg, device=DEV), indexing="ij")
    gg_flat = torch.stack([mzg, myg, mxg], dim=-1).reshape(-1, 3)
    sdf_g_flat = F.interpolate(p["sdf_t"], size=(Zg, Yg, Xg), mode="trilinear", align_corners=True).reshape(-1)
    fl_g = F.interpolate(fl_f, size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)
    w_ws = fl_g.reshape(-1, 1) + 0.10
    mzf, myf, mxf = torch.meshgrid(torch.linspace(-1, 1, Zf, device=DEV), torch.linspace(-1, 1, Yf, device=DEV), torch.linspace(-1, 1, Xf, device=DEV), indexing="ij")
    gf = torch.stack([mzf, myf, mxf], dim=-1)
    L_half_np = p["L_half"].detach().cpu().numpy().reshape(3, 1, 1, 1)
    n_pair = min(max(int(steps), 40), 55)
    ref_mind_gpu = p["minds_1x_cpu"][ref_idx].to(DEV) if precomputed_u_inits is None else None
    disps = []
    for t in range(T):
        if t == ref_idx:
            disps.append(np.zeros((3, Z, Y, X), dtype=np.float32)); continue
        if precomputed_u_inits is not None:
            uic = precomputed_u_inits[t].to(DEV)
        else:
            tm = p["minds_1x_cpu"][t].to(DEV)
            uic = coupled_ic_chunked(ref_mind_gpu, tm, p["stride_c"], 4, p["stride_f"], 3)[0]
            del tm
        uic_g = F.interpolate(uic.unsqueeze(0), size=(Zg, Yg, Xg), mode="trilinear", align_corners=True)[0]
        p_model = BioSlideGaussianField(
            init_anchors_zyx=p["anc_t"].clone(), num_time_bases=1, init_sigma=0.13,
            init_scale_mult=torch.from_numpy(p["scale_mult_np"]).to(DEV), use_residual_inr=False,
            use_affine_stem=True, max_disp_norm=0.34, anchor_sdf=p["anc_sdf_t"],
            pleura_beta=1.25, pleura_tau=0.028, pleura_offset=0.012,
        ).to(DEV)
        p_res = nn.Parameter(torch.zeros((1, 3, Zg, Yg, Xg), dtype=torch.float32, device=DEV))
        tgt_t = uic_g.permute(1, 2, 3, 0).reshape(-1, 3)
        opt_ws = torch.optim.Adam([p_model.disp_coeffs, p_model.aff_A, p_model.aff_b], lr=3.2e-2)
        with torch.no_grad():
            w_sp_ws = p_model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
        for _ in range(36):
            opt_ws.zero_grad(set_to_none=True)
            pred_t = p_model.evaluate_from_spatial_weights(gg_flat, w_sp_ws)
            ((((pred_t - tgt_t) ** 2) * w_ws).sum() / (w_ws.sum() * 3.0 + 1e-6) + 3e-4 * (p_model.aff_A ** 2).mean()).backward()
            opt_ws.step()
        with torch.no_grad():
            ug0 = p_model.evaluate_from_spatial_weights(gg_flat, w_sp_ws).reshape(Zg, Yg, Xg, 3).permute(3, 0, 1, 2)
            p_res.copy_(F.avg_pool3d((uic_g - ug0).unsqueeze(0).reshape(3, 1, Zg, Yg, Xg), 3, 1, 1).reshape(1, 3, Zg, Yg, Xg))
        del w_sp_ws
        opt_p = torch.optim.Adam([{"params": [p_model.disp_coeffs, p_model.mu, p_model.log_sigma, p_model.alpha_logit], "lr": lr_gauss},
                                  {"params": [p_model.aff_A, p_model.aff_b], "lr": 7e-4},
                                  {"params": [p_res], "lr": lr_inr}])
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=n_pair, eta_min=2e-4)
        for _ in range(n_pair):
            opt_p.zero_grad(set_to_none=True)
            w_sp = p_model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
            ug_g = p_model.evaluate_from_spatial_weights(gg_flat, w_sp).reshape(1, Zg, Yg, Xg, 3).permute(0, 4, 1, 2, 3)
            utot_f = F.interpolate(ug_g + 0.08 * torch.tanh(p_res / 0.08), size=(Zf, Yf, Xf), mode="trilinear", align_corners=True)
            df = utot_f[0].permute(1, 2, 3, 0)
            g_xyz = (gf + df).flip(-1).unsqueeze(0)
            wv_f = F.grid_sample(p["nvols_f"][t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            w_ml = F.grid_sample(p["amasks_f"][t], g_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
            w_ms = F.grid_sample(p["msdfs_f"][t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            wm_f = F.grid_sample(p["minds_f"][t], g_xyz, mode="bilinear", padding_mode="border", align_corners=True)
            l_sim = (0.35 * lncc_loss_3d(wv_f, nvol_ref, mask=fl_f, win_size=7)
                     + 1.45 * (((w_ml - fl_f) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
                     + 1.75 * (((w_ms - msdf_ref) ** 2) * band_f).sum() / (band_f.sum() + 1e-6)
                     + 2.85 * mind_loss_3d(wm_f, mind_ref, mask=fl_f))
            l_jb, l_sdj, l_dir = grid_jacobian_and_diffusion_loss_b3zyx(utot_f, p["L_half"], p["sp_f"], mask_11zyx=fl_f, min_det=0.50)
            l_rs = ((p_res[:, :, 1:] - p_res[:, :, :-1]) ** 2).mean() + ((p_res[:, :, :, 1:] - p_res[:, :, :, :-1]) ** 2).mean() + ((p_res[:, :, :, :, 1:] - p_res[:, :, :, :, :-1]) ** 2).mean()
            l_teth = (((utot_f[0] - uic) ** 2) * fl_m[0]).sum() / (fl_m.sum() + 1e-6)
            (l_sim + 3.00 * l_jb + 2.15 * l_sdj + 0.075 * l_dir + 20.0 * l_rs + 0.55 * l_teth).backward()
            torch.nn.utils.clip_grad_norm_(list(p_model.parameters()) + [p_res], max_norm=2.0)
            opt_p.step(); sched_p.step()
        with torch.no_grad():
            w_sp = p_model.compute_spatial_weights(gg_flat, chunk_size=65536, query_sdf=sdf_g_flat)
            ug_g = p_model.evaluate_from_spatial_weights(gg_flat, w_sp).reshape(1, Zg, Yg, Xg, 3).permute(0, 4, 1, 2, 3)
            u_1x = F.interpolate(ug_g + 0.08 * torch.tanh(p_res / 0.08), size=(Z, Y, X), mode="trilinear", align_corners=True)[0].cpu().numpy()
        disps.append(enforce_exact_1x_diffeomorphic_polish((u_1x * L_half_np).astype(np.float32), spacing_zyx, mask_np=p["ref_m"], min_det_target=0.15))
        del p_model, p_res, uic, uic_g
        torch.cuda.empty_cache()
    del ref_mind_gpu
    return disps, {"runtime_s": float(time.time() - t0)}


def main():
    _ensure_repo_paths()
    from convexAdam.convex_adam_MIND import convex_adam_pt
    unp = Path("/path/to/bioslide_workspace/data/multibreath_4dct/unpacked")
    CA_CFG = dict(lambda_weight=0.65, grid_sp=4, disp_hw=6, selected_niter=50, selected_smooth=3)

    def load_ds2(path):
        im = sitk.ReadImage(str(path))
        a = sitk.GetArrayFromImage(im).astype(np.float32)
        sx, sy, sz = im.GetSpacing()
        a = 0.25 * (a[:, 0::2, 0::2] + a[:, 1::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 1::2])
        return a.astype(np.float32), (float(sz), float(sy) * 2.0, float(sx) * 2.0)

    def lung_mask(v):
        fn, ff = normalize_ct(v, extrapolate_fov=False)
        _, lm = extract_body_and_lung_masks(v, fn, ff)
        return (lm > 0.5).astype(np.float32)

    def convexadam_pair(f_v, m_v, sp):
        d = convex_adam_pt(img_fixed=torch.from_numpy(np.transpose(f_v, (2, 1, 0)).copy()),
                           img_moving=torch.from_numpy(np.transpose(m_v, (2, 1, 0)).copy()),
                           mind_r=1, mind_d=2, grid_sp_adam=2, ic=True, use_mask=False, **CA_CFG)
        return np.stack([d[..., 2].transpose(2, 1, 0) * sp[0], d[..., 1].transpose(2, 1, 0) * sp[1],
                         d[..., 0].transpose(2, 1, 0) * sp[2]], 0).astype(np.float32)

    def evaluate(vols, masks, sp, disps, rt, vram):
        ref_m = masks[0]
        Z, Y, X = vols[0].shape
        zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
        roi = extract_costophrenic_roi_mask(ref_m)
        ref_mind = compute_mindssc_3d(torch.from_numpy(normalize_ct(vols[0])[0])[None, None].to(DEV), radius=1, dilation=2)
        dices, asds, merr, ndv, sdl, mins = [], [], [], [], [], []
        for t in range(1, 10):
            d = disps[t]
            sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
            wm = (map_coordinates(masks[t], sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
            dices.append(compute_dice(wm, ref_m))
            asds.append(compute_surface_distances_mm(wm, ref_m, sp, roi_mask=roi)["ASD_mm"])
            wv = map_coordinates(normalize_ct(vols[t])[0], sc, order=1, mode="nearest").astype(np.float32)
            wmind = compute_mindssc_3d(torch.from_numpy(wv)[None, None].to(DEV), radius=1, dilation=2)
            merr.append(float((((wmind - ref_mind) ** 2).sum(dim=1)[0].cpu().numpy()[ref_m > 0.5]).mean()))
            rg = compute_regularity_metrics(d, sp, lung_mask=ref_m)
            ndv.append(rg["NDV_pct"]); sdl.append(rg["SDlogJ"]); mins.append(rg["min_detJ"])
        li = ref_m > 0.5
        acc = [float(np.mean(np.linalg.norm(disps[(k + 1) % 10][:, li] - 2.0 * disps[k][:, li] + disps[(k - 1) % 10][:, li], axis=0))) for k in range(10)]
        return {"cycle_runtime_s": rt, "peak_vram_GB": vram, "MultiPhase_Dice": float(np.mean(dices)),
                "PeakInsp_ph5_Dice": float(dices[4]), "ROI_ASD_mm": float(np.nanmean(asds)),
                "MIND_SSD_Lung": float(np.mean(merr)), "Temporal_Accel_mm_ph2": float(np.mean(acc)),
                "NDV_pct": float(np.mean(ndv)), "SDlogJ": float(np.mean(sdl)), "min_detJ": float(np.min(mins)), **(tre4d(disps, sp, CUR["key"]) if SIX else {})}

    def profiled(fn, *a, **kw):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        out = fn(*a, **kw); torch.cuda.synchronize()
        return out, time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3

    out_path = RES / ("4dct_multibreath_5breaths_lowvram_verify.json" if VERIFY else ("4dct_six_ours.json" if SIX else "4dct_multibreath_5breaths.json"))
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    # Seed P112_MP1 from the verified low-VRAM run if not already written.
    ver_p = RES / "4dct_multibreath_5breaths_lowvram_verify.json"
    if (not VERIFY) and (not SIX) and ("P112_MP1" not in results) and ver_p.exists():
        results.update(json.loads(ver_p.read_text()))
        out_path.write_text(json.dumps(results, indent=2))
        log("[SEED] copied verified P112_MP1 from lowvram_verify.json")
    only_one = os.environ.get("ONLY_ONE_CYCLE", "0") == "1"
    jobs = [("P112", 1)] if VERIFY else [(p, b) for p in os.environ.get("PIDS", "P112,P107,P113").split(",") for b in [int(x) for x in os.environ.get("BREATHS", "1,2,3,4,5").split(",")]]
    ran_any = False
    for pid, b in jobs:
        key = f"{pid}_MP{b}"
        if key in results:
            log(f"skip {key} (done)"); continue
        if only_one and ran_any:
            break
        CUR["key"] = key
        files = [unp / pid / f"MP{b}_ph{ph}_masked.mha" for ph in range(10)]
        vols, sp = [], None
        for f in files:
            v, sp = load_ds2(f); vols.append(v)
        masks = [lung_mask(v) for v in vols]
        Z, Y, X = vols[0].shape
        res = {"Identity": evaluate(vols, masks, sp, [np.zeros((3, Z, Y, X), np.float32)] * 10, 0.0, 0.0)}
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        ca = [np.zeros((3, Z, Y, X), np.float32)] + [convexadam_pair(vols[0], vols[t], sp) for t in range(1, 10)]
        torch.cuda.synchronize()
        res["convexAdam_9xPairwise"] = evaluate(vols, masks, sp, ca, time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3)
        del ca; torch.cuda.empty_cache()
        # Compute shared prep + IC init ONCE and reuse identically for both 3DGS and 4DGS (~2x faster).
        t_prep0 = time.time()
        p_shared = _prepare_4dct(vols, sp, 0, masks[0], 896, 42, DEV)
        ref_mind_gpu = p_shared["minds_1x_cpu"][0].to(DEV)
        u_inits_shared = [torch.zeros((3, p_shared["Zf"], p_shared["Yf"], p_shared["Xf"]), dtype=torch.float32)] * p_shared["T"]
        for t_i in range(1, p_shared["T"]):
            tm_i = p_shared["minds_1x_cpu"][t_i].to(DEV)
            u_inits_shared[t_i] = coupled_ic_chunked(ref_mind_gpu, tm_i, p_shared["stride_c"], 4, p_shared["stride_f"], 3)[0].cpu()
            del tm_i
        del ref_mind_gpu; torch.cuda.empty_cache()
        prep_dt = time.time() - t_prep0
        (d3, _), rt3, vr3 = profiled(_fit_3dgs_lowvram, vols, sp, ref_idx=0, ref_mask=masks[0], num_gaussians=896, steps=52, seed=42, precomputed_u_inits=u_inits_shared, precomputed_p=p_shared)
        res["BioSlide_3DGS_9xPairwise"] = evaluate(vols, masks, sp, d3, rt3 + prep_dt, vr3)
        del d3; torch.cuda.empty_cache()
        (d4, _), rt4, vr4 = profiled(_fit_4dgs_lowvram, vols, sp, ref_idx=0, ref_mask=masks[0], num_gaussians=896, num_time_bases=6, steps=56, seed=42, precomputed_u_inits=u_inits_shared, precomputed_p=p_shared)
        res["BioSlide_4DGS_JointPeriodic"] = evaluate(vols, masks, sp, d4, rt4 + prep_dt, vr4)
        del d4, u_inits_shared, p_shared; torch.cuda.empty_cache()
        results[key] = res
        ran_any = True
        out_path.write_text(json.dumps(results, indent=2))
        log(f"{key}: " + " | ".join(f"{m} D={r['MultiPhase_Dice']:.4f} ph5={r['PeakInsp_ph5_Dice']:.4f} A={r['Temporal_Accel_mm_ph2']:.3f} minJ={r['min_detJ']:.3f} NDV={r['NDV_pct']:.4f} VRAM={r['peak_vram_GB']:.2f}G {r['cycle_runtime_s']:.1f}s" for m, r in res.items() if m != "Identity"))
    log("[DONE]", str(out_path))


if __name__ == "__main__":
    main()
