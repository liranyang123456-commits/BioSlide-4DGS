"""统一外部 SOTA 呼吸配准基线封装（严格零数据泄漏协议）：
对接 /path/to/bioslide_workspace/repos 下 6 套官方开源基线架构：
  1) convexAdam_raw / convexAdam_mask (Siebert et al., IEEE TMI / Learn2Reg Winner)
  2) IDIR (Wolterink et al., MIDL 2022, Implicit Neural Representation SIREN DIR)
  3) VoxelMorph (Balakrishnan et al., IEEE TMI 2019, 3D U-Net DIR)
  4) LapIRN (Mok & Chung, MICCAI 2020, Multi-level Laplacian Pyramid Diffeomorphic DIR)
  5) TransMorph (Chen et al., MedIA 2022, 3D Swin-Transformer DIR)
  6) CorrMLP (Meng et al., CVPR 2024, Correlation-aware Multi-window MLP DIR)

所有方法统一输出固定相网格下的物理位移场 disp_f2m_zyx_mm: np.ndarray, shape (3, Z, Y, X) (单位 mm)。
"""
import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses_physics import compute_mindssc_3d, lncc_loss_3d, mind_loss_3d
from train_bioslide import extract_body_and_lung_masks, normalize_ct

REPOS_ROOT = Path("/path/to/bioslide_workspace/repos")


def _ensure_repo_paths() -> None:
    paths = [
        REPOS_ROOT / "convexAdam" / "src",
        REPOS_ROOT / "LapIRN" / "Code",
        REPOS_ROOT / "TransMorph" / "TransMorph",
    ]
    for p in paths:
        ps = str(p)
        if p.exists() and ps not in sys.path:
            sys.path.insert(0, ps)


def _load_module_from_file(unique_mod_name: str, file_path: Path, extra_sys_dir: Optional[Path] = None) -> Any:
    if unique_mod_name in sys.modules:
        return sys.modules[unique_mod_name]
    if extra_sys_dir is not None:
        es = str(extra_sys_dir)
        if es not in sys.path:
            sys.path.insert(0, es)
    spec = importlib.util.spec_from_file_location(unique_mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {unique_mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def diffusion_grad_loss_3d(flow: torch.Tensor) -> torch.Tensor:
    """3D 一阶空间平滑正则 ||grad u||_2^2，适用于 (B, 3, D0, D1, D2) 位移场。"""
    dz = (flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]) ** 2
    dy = (flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]) ** 2
    dx = (flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]) ** 2
    return (dz.mean() + dy.mean() + dx.mean()) / 3.0


def warp_with_voxel_flow(moving: torch.Tensor, flow_zyx_vox: torch.Tensor) -> torch.Tensor:
    """
    moving: (B, C, Z, Y, X), flow_zyx_vox: (B, 3, Z, Y, X) (体素位移 dz, dy, dx)
    返回采样后的 warped moving: (B, C, Z, Y, X)。
    """
    _, _, Z, Y, X = flow_zyx_vox.shape
    dev = flow_zyx_vox.device
    gz = torch.arange(Z, device=dev, dtype=flow_zyx_vox.dtype)
    gy = torch.arange(Y, device=dev, dtype=flow_zyx_vox.dtype)
    gx = torch.arange(X, device=dev, dtype=flow_zyx_vox.dtype)
    mz, my, mx = torch.meshgrid(gz, gy, gx, indexing="ij")
    base = torch.stack([mz, my, mx], dim=0).unsqueeze(0)  # (1, 3, Z, Y, X)
    locs = base + flow_zyx_vox
    nz = 2.0 * (locs[:, 0] / max(Z - 1, 1) - 0.5)
    ny = 2.0 * (locs[:, 1] / max(Y - 1, 1) - 0.5)
    nx = 2.0 * (locs[:, 2] / max(X - 1, 1) - 0.5)
    grid_xyz = torch.stack([nx, ny, nz], dim=-1)
    return F.grid_sample(moving, grid_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)


# ==============================================================================
# 1. convexAdam (Official Learn2Reg PyTorch implementation)
# ==============================================================================
def register_pair_convex_adam(
    fixed_vol_zyx: np.ndarray,
    moving_vol_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    fixed_affine: Optional[np.ndarray] = None,
    moving_affine: Optional[np.ndarray] = None,
    fixed_mask_zyx: Optional[np.ndarray] = None,
    moving_mask_zyx: Optional[np.ndarray] = None,
    use_mask: bool = False,
    is_cross_modal: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    _ensure_repo_paths()
    from convexAdam.convex_adam_MIND import convex_adam_pt

    sz, sy, sx = [float(s) for s in spacing_zyx]
    f_xyz = np.transpose(fixed_vol_zyx, (2, 1, 0)).astype(np.float32)
    m_xyz = np.transpose(moving_vol_zyx, (2, 1, 0)).astype(np.float32)
    f_aff = fixed_affine if fixed_affine is not None else np.eye(4, dtype=np.float32)
    m_aff = moving_affine if moving_affine is not None else np.eye(4, dtype=np.float32)

    grid_sp = 6 if is_cross_modal else 4
    disp_hw = 6 if is_cross_modal else 4
    smooth = 3 if is_cross_modal else 0

    with tempfile.TemporaryDirectory(prefix="ca_m2_") as tmpd:
        pf_msk, pm_msk = None, None
        if use_mask:
            if fixed_mask_zyx is None or moving_mask_zyx is None:
                fn, ff = normalize_ct(fixed_vol_zyx)
                mn, mf = normalize_ct(moving_vol_zyx)
                fb, _ = extract_body_and_lung_masks(fixed_vol_zyx, fn, ff)
                mb, _ = extract_body_and_lung_masks(moving_vol_zyx, mn, mf)
                f_m_use = fb if fixed_mask_zyx is None else fixed_mask_zyx
                m_m_use = mb if moving_mask_zyx is None else moving_mask_zyx
            else:
                f_m_use, m_m_use = fixed_mask_zyx, moving_mask_zyx
            pf_msk = os.path.join(tmpd, "f_msk.nii.gz")
            pm_msk = os.path.join(tmpd, "m_msk.nii.gz")
            nib.save(nib.Nifti1Image(np.transpose((f_m_use > 0.5).astype(np.float32), (2, 1, 0)), f_aff), pf_msk)
            nib.save(nib.Nifti1Image(np.transpose((m_m_use > 0.5).astype(np.float32), (2, 1, 0)), m_aff), pm_msk)

        torch.cuda.synchronize()
        t0 = time.time()
        disp_xyz = convex_adam_pt(
            img_fixed=torch.from_numpy(f_xyz).float(),
            img_moving=torch.from_numpy(m_xyz).float(),
            mind_r=1,
            mind_d=2,
            lambda_weight=1.25,
            grid_sp=grid_sp,
            disp_hw=disp_hw,
            selected_niter=80,
            selected_smooth=smooth,
            grid_sp_adam=2,
            ic=True,
            use_mask=use_mask,
            path_fixed_mask=pf_msk,
            path_moving_mask=pm_msk,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0

    disp_zyx_mm = np.stack(
        [
            disp_xyz[..., 2].transpose(2, 1, 0) * sz,
            disp_xyz[..., 1].transpose(2, 1, 0) * sy,
            disp_xyz[..., 0].transpose(2, 1, 0) * sx,
        ],
        axis=0,
    ).astype(np.float32)
    return disp_zyx_mm, {"runtime_s": float(dt)}


# ==============================================================================
# 2. IDIR (Official Wolterink et al. MIDL 2022 SIREN Implicit Neural DIR)
# ==============================================================================
def register_pair_idir(
    fixed_vol_zyx: np.ndarray,
    moving_vol_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    fixed_mask_zyx: Optional[np.ndarray] = None,
    steps: int = 450,
    batch_size: int = 10000,
    lr: float = 1e-4,
    alpha_jac: float = 0.05,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    调用官方 IDIR `networks.Siren([3, 256, 256, 256, 3], weight_init=True, omega=30)`，
    复现实例级连续坐标隐式神经配准（NCC / MIND 数据项 + Jacobian 正则）。
    """
    idir_networks = _load_module_from_file(
        "_m2_idir_networks",
        REPOS_ROOT / "IDIR" / "networks" / "networks.py",
        extra_sys_dir=REPOS_ROOT / "IDIR",
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    f_norm, f_fov = normalize_ct(fixed_vol_zyx, extrapolate_fov=True)
    m_norm, m_fov = normalize_ct(moving_vol_zyx, extrapolate_fov=True)
    Z, Y, X = f_norm.shape
    sz, sy, sx = [float(s) for s in spacing_zyx]
    L_half = np.array([0.5 * (Z - 1) * sz, 0.5 * (Y - 1) * sy, 0.5 * (X - 1) * sx], dtype=np.float32)

    is_cross = bool(np.min(fixed_vol_zyx) < -1150.0 or np.min(moving_vol_zyx) < -1150.0)
    if fixed_mask_zyx is not None:
        roi_mask = (fixed_mask_zyx > 0.5) & (f_fov > 0.5)
    else:
        body_m, _ = extract_body_and_lung_masks(fixed_vol_zyx, f_norm, f_fov)
        roi_mask = body_m > 0.5

    vox_coords = np.argwhere(roi_mask)
    if len(vox_coords) == 0:
        vox_coords = np.argwhere(f_fov > 0.5)
    if len(vox_coords) > 500_000:
        idx = np.random.default_rng(seed).choice(len(vox_coords), size=500_000, replace=False)
        vox_coords = vox_coords[idx]
    coord_pool = torch.from_numpy(vox_coords.astype(np.float32)).to(dev)
    coord_pool[:, 0] = 2.0 * coord_pool[:, 0] / max(Z - 1, 1) - 1.0
    coord_pool[:, 1] = 2.0 * coord_pool[:, 1] / max(Y - 1, 1) - 1.0
    coord_pool[:, 2] = 2.0 * coord_pool[:, 2] / max(X - 1, 1) - 1.0

    siren = idir_networks.Siren([3, 256, 256, 256, 3], weight_init=True, omega=30).to(dev)
    # Zero-init last linear layer slightly scaled per IDIR stable identity start
    with torch.no_grad():
        siren.layers[-1].weight.mul_(1e-3)
        siren.layers[-1].bias.zero_()

    f_t = torch.from_numpy(f_norm)[None, None].to(dev)
    m_t = torch.from_numpy(m_norm)[None, None].to(dev)
    if is_cross:
        m_body, _ = extract_body_and_lung_masks(moving_vol_zyx, m_norm, m_fov)
        m_sup = F.max_pool3d(torch.from_numpy((m_body > 0.5).astype(np.float32))[None, None].to(dev), 13, 1, 6)
        f_feat = compute_mindssc_3d(f_t, radius=1, dilation=2)
        m_feat = compute_mindssc_3d(m_t, radius=1, dilation=2) * m_sup
    else:
        f_feat, m_feat = f_t, m_t

    opt = torch.optim.Adam(siren.parameters(), lr=lr)
    torch.cuda.synchronize()
    t0 = time.time()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        ridx = torch.randint(0, coord_pool.shape[0], (batch_size,), device=dev)
        pts = coord_pool[ridx].clone().detach().requires_grad_(True)
        u_pred = 0.30 * torch.tanh(siren(pts) / 0.30)

        f_xyz = pts.flip(-1).view(1, 1, 1, batch_size, 3)
        w_xyz = (pts + u_pred).flip(-1).view(1, 1, 1, batch_size, 3)
        v_fix = F.grid_sample(f_feat, f_xyz, mode="bilinear", padding_mode="border", align_corners=True).view(f_feat.shape[1], batch_size)
        v_mov = F.grid_sample(m_feat, w_xyz, mode="bilinear", padding_mode="zeros" if is_cross else "border", align_corners=True).view(m_feat.shape[1], batch_size)

        if is_cross:
            data_loss = ((v_mov - v_fix) ** 2).sum(dim=0).mean()
        else:
            # Official IDIR point-cloud global NCC objective
            mf = v_fix - v_fix.mean(dim=-1, keepdim=True)
            mm = v_mov - v_mov.mean(dim=-1, keepdim=True)
            ncc_val = ((mf * mm).mean(dim=-1) ** 2) / ((mf * mf).mean(dim=-1) * (mm * mm).mean(dim=-1) + 1e-6)
            data_loss = (1.0 - ncc_val).mean()

        # Official IDIR Jacobian determinant penalty |det(I + du/dx) - 1|^2
        j_rows = []
        for c in range(3):
            g_c = torch.autograd.grad(u_pred[:, c].sum(), pts, create_graph=True, retain_graph=True)[0]
            j_rows.append(g_c)
        J = torch.eye(3, device=dev).unsqueeze(0) + torch.stack(j_rows, dim=1)
        detJ = torch.det(J)
        jac_loss = ((detJ - 1.0) ** 2).mean() + (F.relu(0.05 - detJ) ** 2).mean() * 10.0

        loss = data_loss + alpha_jac * jac_loss
        loss.backward()
        opt.step()

    # Render full displacement grid in chunks
    gz = torch.linspace(-1.0, 1.0, Z, device=dev)
    gy = torch.linspace(-1.0, 1.0, Y, device=dev)
    gx = torch.linspace(-1.0, 1.0, X, device=dev)
    mz, my, mx = torch.meshgrid(gz, gy, gx, indexing="ij")
    all_pts = torch.stack([mz, my, mx], dim=-1).reshape(-1, 3)
    chunks = []
    with torch.no_grad():
        for s in range(0, all_pts.shape[0], 131072):
            u_c = 0.30 * torch.tanh(siren(all_pts[s : s + 131072]) / 0.30)
            chunks.append(u_c)
    dense_norm = torch.cat(chunks, dim=0).reshape(Z, Y, X, 3).permute(3, 0, 1, 2).cpu().numpy()
    torch.cuda.synchronize()
    dt = time.time() - t0
    disp_mm = (dense_norm * L_half.reshape(3, 1, 1, 1)).astype(np.float32)
    return disp_mm, {"runtime_s": float(dt)}


# ==============================================================================
# 3-6. Feed-Forward 3D Deep Registration Networks (VoxelMorph, LapIRN, TransMorph, CorrMLP)
# ==============================================================================
DEEP_WORK_SHAPES: Dict[str, Tuple[int, int, int]] = {
    "VoxelMorph": (160, 160, 192),
    "LapIRN": (144, 160, 192),
    "TransMorph": (160, 192, 224),
    "CorrMLP": (128, 128, 160),
}


def build_official_deep_registrator(arch: str, device: torch.device) -> nn.Module:
    _ensure_repo_paths()
    ws = DEEP_WORK_SHAPES[arch]
    if arch == "VoxelMorph":
        vm_mod = _load_module_from_file(
            "_m2_voxelmorph_model",
            REPOS_ROOT / "VoxelMorph" / "Model" / "model.py",
            extra_sys_dir=REPOS_ROOT / "VoxelMorph" / "Model",
        )
        net = vm_mod.U_Network(3, [16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16]).to(device)
        return net
    if arch == "LapIRN":
        from miccai2020_model_stage import (
            Miccai2020_LDR_laplacian_unit_add_lvl1,
            Miccai2020_LDR_laplacian_unit_add_lvl2,
            Miccai2020_LDR_laplacian_unit_add_lvl3,
        )
        s4 = (ws[0] // 4, ws[1] // 4, ws[2] // 4)
        s2 = (ws[0] // 2, ws[1] // 2, ws[2] // 2)
        lvl1 = Miccai2020_LDR_laplacian_unit_add_lvl1(2, 3, 7, is_train=True, imgshape=s4, range_flow=0.4).to(device)
        lvl2 = Miccai2020_LDR_laplacian_unit_add_lvl2(2, 3, 7, is_train=True, imgshape=s2, range_flow=0.4, model_lvl1=lvl1).to(device)
        lvl3 = Miccai2020_LDR_laplacian_unit_add_lvl3(2, 3, 7, is_train=False, imgshape=ws, range_flow=0.4, model_lvl2=lvl2).to(device)
        ckpt_p = REPOS_ROOT / "LapIRN" / "Model" / "LapIRN_diff_fea7.pth"
        if ckpt_p.exists():
            state = torch.load(str(ckpt_p), map_location=device)
            # Load shape-compatible conv feature weights while keeping ws grid buffers intact
            own = lvl3.state_dict()
            filt = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape and "grid" not in k}
            own.update(filt)
            lvl3.load_state_dict(own, strict=False)
        return lvl3
    if arch == "TransMorph":
        from models.TransMorph import CONFIGS, TransMorph
        cfg = CONFIGS["TransMorph"]
        cfg.img_size = ws
        net = TransMorph(cfg).to(device)
        return net
    if arch == "CorrMLP":
        cm_mod = _load_module_from_file(
            "_m2_corrmlp_networks",
            REPOS_ROOT / "CorrMLP" / "CorrMLP" / "networks.py",
            extra_sys_dir=REPOS_ROOT / "CorrMLP" / "CorrMLP",
        )
        net = cm_mod.CorrMLP(in_channels=1, enc_channels=8, dec_channels=16, use_checkpoint=True).to(device)
        return net
    raise ValueError(f"Unknown deep baseline architecture: {arch}")


def forward_deep_flow_zyx_vox(arch: str, net: nn.Module, f_ws: torch.Tensor, m_ws: torch.Tensor) -> torch.Tensor:
    """统一不同官方架构前向调用，返回工作分辨率 ws 下的体素位移 flow_zyx_vox (1, 3, Wz, Wy, Wx)。"""
    Wz, Wy, Wx = f_ws.shape[2:]
    if arch == "VoxelMorph":
        return net(m_ws, f_ws)
    if arch == "TransMorph":
        _, flow = net(torch.cat([m_ws, f_ws], dim=1))
        return flow
    if arch == "CorrMLP":
        _, flow = net(f_ws, m_ws)
        return flow
    if arch == "LapIRN":
        out = net(m_ws, f_ws)
        u_xyz = out[0] if isinstance(out, (tuple, list)) else out  # (1, 3, Wz, Wy, Wx) in unit [-1, 1] (dx, dy, dz)
        dz_v = u_xyz[:, 2:3] * (0.5 * (Wz - 1))
        dy_v = u_xyz[:, 1:2] * (0.5 * (Wy - 1))
        dx_v = u_xyz[:, 0:1] * (0.5 * (Wx - 1))
        return torch.cat([dz_v, dy_v, dx_v], dim=1)
    raise ValueError(arch)


class CrossModalMINDPrior3D(nn.Module):
    """轻量跨模态 3D 先验网络 (12ch MIND-SSC x2 + 增强 CT + FOV = 28 通道)，严格在无重叠训练集训练。"""

    def __init__(self, in_ch: int = 28):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(in_ch, 32, 3, padding=1), nn.InstanceNorm3d(32), nn.SiLU(True))
        self.e1 = nn.Sequential(nn.Conv3d(32, 32, 3, padding=1), nn.InstanceNorm3d(32), nn.SiLU(True))
        self.e2 = nn.Sequential(
            nn.Conv3d(32, 48, 3, stride=2, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True), nn.Dropout3d(0.05),
            nn.Conv3d(48, 48, 3, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True),
        )
        self.e3 = nn.Sequential(
            nn.Conv3d(48, 80, 3, stride=2, padding=1), nn.InstanceNorm3d(80), nn.SiLU(True), nn.Dropout3d(0.08),
            nn.Conv3d(80, 80, 3, padding=1), nn.InstanceNorm3d(80), nn.SiLU(True),
        )
        self.e4 = nn.Sequential(
            nn.Conv3d(80, 112, 3, stride=2, padding=1), nn.InstanceNorm3d(112), nn.SiLU(True), nn.Dropout3d(0.10),
            nn.Conv3d(112, 112, 3, padding=1), nn.InstanceNorm3d(112), nn.SiLU(True),
        )
        self.d3 = nn.Sequential(nn.Conv3d(112 + 80, 80, 3, padding=1), nn.InstanceNorm3d(80), nn.SiLU(True))
        self.d2 = nn.Sequential(nn.Conv3d(80 + 48, 48, 3, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True))
        self.d1 = nn.Sequential(nn.Conv3d(48 + 32, 32, 3, padding=1), nn.InstanceNorm3d(32), nn.SiLU(True), nn.Conv3d(32, 3, 3, padding=1))
        nn.init.zeros_(self.d1[-1].weight)
        nn.init.zeros_(self.d1[-1].bias)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        x1 = self.e1(self.stem(x_in))
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        u3 = self.d3(torch.cat([F.interpolate(x4, size=x3.shape[2:], mode="trilinear", align_corners=True), x3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=x2.shape[2:], mode="trilinear", align_corners=True), x2], dim=1))
        out = self.d1(torch.cat([F.interpolate(u2, size=x1.shape[2:], mode="trilinear", align_corners=True), x1], dim=1))
        return 0.25 * torch.tanh(out / 0.25)


def prepare_cbct_prior_input(
    f_w: torch.Tensor,
    m_w: torch.Tensor,
    ff_w: torch.Tensor,
    mf_w: torch.Tensor,
    augment: bool = False,
    fl_w: Optional[torch.Tensor] = None,
    ml_w: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        fm = compute_mindssc_3d(f_w, fov_mask=(ff_w > 0.5).float(), radius=1, dilation=2)
        mm = compute_mindssc_3d(m_w, fov_mask=(mf_w > 0.5).float(), radius=1, dilation=2)
        if augment:
            gam_f = float(np.random.uniform(0.68, 1.38))
            gam_m = float(np.random.uniform(0.68, 1.38))
            bias_f = float(np.random.uniform(-0.10, 0.10))
            bias_m = float(np.random.uniform(-0.10, 0.10))
            f_aug = (f_w.clamp(1e-4, 1.0) ** gam_f + bias_f + 0.03 * torch.randn_like(f_w)).clamp(0.0, 1.0)
            m_aug = (m_w.clamp(1e-4, 1.0) ** gam_m + bias_m + 0.025 * torch.randn_like(m_w)).clamp(0.0, 1.0)
            if np.random.rand() < 0.25:
                f_aug = f_aug * 0.0
            if np.random.rand() < 0.25:
                m_aug = m_aug * 0.0
        else:
            f_aug, m_aug = f_w, m_w
        parts = [fm, mm, f_aug, m_aug, ff_w, mf_w]
        if fl_w is not None and ml_w is not None:
            parts.extend([(fl_w > 0.35).float() * (ff_w > 0.5).float(), (ml_w > 0.35).float() * (mf_w > 0.5).float()])
    return torch.cat(parts, dim=1), fm, mm


def local_contrast_normalize_3d(vol_11zyx: torch.Tensor, valid_11zyx: torch.Tensor, ks: int = 15) -> torch.Tensor:
    p = ks // 2
    w = (valid_11zyx > 0.5).float()
    w_sum = F.avg_pool3d(w, ks, 1, p).clamp(min=1e-4)
    mu = F.avg_pool3d(vol_11zyx * w, ks, 1, p) / w_sum
    var = (F.avg_pool3d(((vol_11zyx - mu) ** 2) * w, ks, 1, p) / w_sum).clamp(min=1e-4)
    lcn = (vol_11zyx - mu) / torch.sqrt(var + 0.0025)
    return torch.sigmoid(lcn * 0.85)


def local_corr_cost_3d(f1: torch.Tensor, f2: torch.Tensor, max_disp: int = 1, dilation: int = 1) -> torch.Tensor:
    """计算归一化 3D 局部相关性代价体 ((2*max_disp+1)^3 通道)。"""
    _, _, Z, Y, X = f1.shape
    f1_n = F.normalize(f1, dim=1, eps=1e-5)
    f2_n = F.normalize(f2, dim=1, eps=1e-5)
    p = max_disp * dilation
    f2_pad = F.pad(f2_n, (p, p, p, p, p, p), mode="replicate")
    corrs = []
    for dz in range(-max_disp, max_disp + 1):
        zs = dz * dilation + p
        for dy in range(-max_disp, max_disp + 1):
            ys = dy * dilation + p
            for dx in range(-max_disp, max_disp + 1):
                xs = dx * dilation + p
                corrs.append((f1_n * f2_pad[:, :, zs : zs + Z, ys : ys + Y, xs : xs + X]).sum(dim=1, keepdim=True))
    return torch.cat(corrs, dim=1)


def warp_norm_flow(feat: torch.Tensor, u_norm_b3zyx: torch.Tensor) -> torch.Tensor:
    _, _, Z, Y, X = feat.shape
    dev = feat.device
    mz, my, mx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Z, device=dev),
        torch.linspace(-1.0, 1.0, Y, device=dev),
        torch.linspace(-1.0, 1.0, X, device=dev),
        indexing="ij",
    )
    id_g = torch.stack([mz, my, mx], dim=-1).unsqueeze(0)
    g_xyz = (id_g + u_norm_b3zyx.permute(0, 2, 3, 4, 1)).flip(-1)
    return F.grid_sample(feat, g_xyz, mode="bilinear", padding_mode="border", align_corners=True)


class CrossModalPyramidPrior3D(nn.Module):
    """
    3 层由粗到细特征形变与 3D 局部相关性代价体金字塔先验网络 (模态无关 14ch = MIND-SSC + LCN + FOV)，
    严格在无重叠训练集 (ThoraxCBCT_0003..0010) 上训练。
    """

    def __init__(self, in_single_ch: int = 14):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_single_ch, 28, 3, padding=1), nn.InstanceNorm3d(28), nn.SiLU(True),
            nn.Conv3d(28, 28, 3, padding=1), nn.InstanceNorm3d(28), nn.SiLU(True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(28, 48, 3, stride=2, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True),
            nn.Conv3d(48, 48, 3, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv3d(48, 72, 3, stride=2, padding=1), nn.InstanceNorm3d(72), nn.SiLU(True),
            nn.Conv3d(72, 72, 3, padding=1), nn.InstanceNorm3d(72), nn.SiLU(True),
        )

        self.dec3 = nn.Sequential(
            nn.Conv3d(125 + 27 + 72 * 2, 96, 3, padding=1), nn.InstanceNorm3d(96), nn.SiLU(True),
            nn.Dropout3d(0.08),
            nn.Conv3d(96, 64, 3, padding=1), nn.InstanceNorm3d(64), nn.SiLU(True),
        )
        self.flow3 = nn.Conv3d(64, 3, 3, padding=1)

        self.dec2 = nn.Sequential(
            nn.Conv3d(27 + 48 * 2 + 64 + 3, 72, 3, padding=1), nn.InstanceNorm3d(72), nn.SiLU(True),
            nn.Dropout3d(0.05),
            nn.Conv3d(72, 48, 3, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True),
        )
        self.flow2 = nn.Conv3d(48, 3, 3, padding=1)

        self.dec1 = nn.Sequential(
            nn.Conv3d(27 + 28 * 2 + 48 + 3, 48, 3, padding=1), nn.InstanceNorm3d(48), nn.SiLU(True),
            nn.Conv3d(48, 32, 3, padding=1), nn.InstanceNorm3d(32), nn.SiLU(True),
        )
        self.flow1 = nn.Conv3d(32, 3, 3, padding=1)

        for fl in [self.flow3, self.flow2, self.flow1]:
            nn.init.zeros_(fl.weight)
            nn.init.zeros_(fl.bias)

    def forward(self, f_in: torch.Tensor, m_in: torch.Tensor) -> torch.Tensor:
        f1 = self.enc1(f_in)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        m1 = self.enc1(m_in)
        m2 = self.enc2(m1)
        m3 = self.enc3(m2)

        c3 = torch.cat([local_corr_cost_3d(f3, m3, max_disp=2, dilation=1), local_corr_cost_3d(f3, m3, max_disp=1, dilation=3)], dim=1)
        h3 = self.dec3(torch.cat([c3, f3, m3], dim=1))
        u3 = 0.30 * torch.tanh(self.flow3(h3) / 0.30)

        u3_up = F.interpolate(u3, size=f2.shape[2:], mode="trilinear", align_corners=True)
        h3_up = F.interpolate(h3, size=f2.shape[2:], mode="trilinear", align_corners=True)
        m2_w = warp_norm_flow(m2, u3_up)
        c2 = local_corr_cost_3d(f2, m2_w, max_disp=1)
        h2 = self.dec2(torch.cat([c2, f2, m2_w, h3_up, u3_up], dim=1))
        u2 = u3_up + 0.12 * torch.tanh(self.flow2(h2) / 0.12)

        u2_up = F.interpolate(u2, size=f1.shape[2:], mode="trilinear", align_corners=True)
        h2_up = F.interpolate(h2, size=f1.shape[2:], mode="trilinear", align_corners=True)
        m1_w = warp_norm_flow(m1, u2_up)
        c1 = local_corr_cost_3d(f1, m1_w, max_disp=1)
        h1 = self.dec1(torch.cat([c1, f1, m1_w, h2_up, u2_up], dim=1))
        u1 = u2_up + 0.06 * torch.tanh(self.flow1(h1) / 0.06)
        return u1


def build_single_mod_14ch(
    vol_w: torch.Tensor,
    fov_w: torch.Tensor,
    augment: bool = False,
    lung_w: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        mind_w = compute_mindssc_3d(vol_w, fov_mask=(fov_w > 0.5).float(), radius=1, dilation=2)
        v_in = vol_w
        if augment:
            gam = float(np.random.uniform(0.70, 1.38))
            bias = float(np.random.uniform(-0.09, 0.09))
            v_in = (vol_w.clamp(1e-4, 1.0) ** gam + bias + 0.025 * torch.randn_like(vol_w)).clamp(0.0, 1.0)
        lcn_w = local_contrast_normalize_3d(v_in, fov_w, ks=11)
        parts = [mind_w, lcn_w, (fov_w > 0.5).float()]
        if lung_w is not None:
            parts.append((lung_w > 0.35).float() * (fov_w > 0.5).float())
    return torch.cat(parts, dim=1), mind_w


def _apply_3d_spatial_aug_pair(
    fw: torch.Tensor,
    mw: torch.Tensor,
    ffw: torch.Tensor,
    mfw: torch.Tensor,
    flw: torch.Tensor,
    mlw: torch.Tensor,
    kf_g: torch.Tensor,
    gt_g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 3D scale + independent table/phase shift augmentation eliminating small-sample positional/directional bias."""
    dev = fw.device
    _, _, Wz, Wy, Wx = fw.shape
    s_vec = torch.tensor(
        [float(np.random.uniform(0.91, 1.09)), float(np.random.uniform(0.91, 1.09)), float(np.random.uniform(0.91, 1.09))],
        device=dev,
        dtype=torch.float32,
    )
    tf_vec = torch.tensor(
        [float(np.random.uniform(-0.06, 0.06)), float(np.random.uniform(-0.06, 0.06)), float(np.random.uniform(-0.06, 0.06))],
        device=dev,
        dtype=torch.float32,
    )
    dtm_vec = torch.tensor(
        [float(np.random.uniform(-0.048, 0.048)), float(np.random.uniform(-0.040, 0.040)), float(np.random.uniform(-0.040, 0.040))],
        device=dev,
        dtype=torch.float32,
    )
    tm_vec = tf_vec + dtm_vec

    mz, my, mx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, Wz, device=dev),
        torch.linspace(-1.0, 1.0, Wy, device=dev),
        torch.linspace(-1.0, 1.0, Wx, device=dev),
        indexing="ij",
    )
    id_g = torch.stack([mz, my, mx], dim=-1).unsqueeze(0)
    gf_xyz = (id_g * s_vec.view(1, 1, 1, 1, 3) + tf_vec.view(1, 1, 1, 1, 3)).flip(-1)
    gm_xyz = (id_g * s_vec.view(1, 1, 1, 1, 3) + tm_vec.view(1, 1, 1, 1, 3)).flip(-1)

    fw_a = F.grid_sample(fw, gf_xyz, mode="bilinear", padding_mode="border", align_corners=True)
    mw_a = F.grid_sample(mw, gm_xyz, mode="bilinear", padding_mode="border", align_corners=True)
    ffw_a = F.grid_sample(ffw, gf_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
    mfw_a = F.grid_sample(mfw, gm_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
    flw_a = F.grid_sample(flw, gf_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)
    mlw_a = F.grid_sample(mlw, gm_xyz, mode="bilinear", padding_mode="zeros", align_corners=True)

    kf_a = (kf_g - tf_vec.unsqueeze(0)) / s_vec.unsqueeze(0)
    gt_a = (gt_g - dtm_vec.unsqueeze(0)) / s_vec.unsqueeze(0)
    keep = (kf_a.abs().amax(dim=-1) <= 0.97) & ((kf_a + gt_a).abs().amax(dim=-1) <= 0.99)
    if int(keep.sum().item()) >= 64:
        kf_a = kf_a[keep]
        gt_a = gt_a[keep]
    return fw_a, mw_a, ffw_a, mfw_a, flw_a, mlw_a, kf_a, gt_a


@torch.no_grad()
def predict_pyramid_prior_tta(
    pyr_net: nn.Module,
    f_t: torch.Tensor,
    m_t: torch.Tensor,
    f_fov_t: torch.Tensor,
    m_fov_t: torch.Tensor,
    prior_ws: Tuple[int, int, int] = (112, 128, 144),
    f_lung_t: Optional[torch.Tensor] = None,
    m_lung_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    fw = F.interpolate(f_t, size=prior_ws, mode="trilinear", align_corners=True)
    mw = F.interpolate(m_t, size=prior_ws, mode="trilinear", align_corners=True)
    ffw = F.interpolate(f_fov_t, size=prior_ws, mode="trilinear", align_corners=True)
    mfw = F.interpolate(m_fov_t, size=prior_ws, mode="trilinear", align_corners=True)
    flw = F.interpolate(f_lung_t, size=prior_ws, mode="trilinear", align_corners=True) if f_lung_t is not None else None
    mlw = F.interpolate(m_lung_t, size=prior_ws, mode="trilinear", align_corners=True) if m_lung_t is not None else None
    preds = []
    for fy in (False, True):
        for fx in (False, True):
            fi, mi, ffi, mfi = fw, mw, ffw, mfw
            fli, mli = flw, mlw
            if fy:
                fi, mi, ffi, mfi = torch.flip(fi, [3]), torch.flip(mi, [3]), torch.flip(ffi, [3]), torch.flip(mfi, [3])
                if fli is not None and mli is not None:
                    fli, mli = torch.flip(fli, [3]), torch.flip(mli, [3])
            if fx:
                fi, mi, ffi, mfi = torch.flip(fi, [4]), torch.flip(mi, [4]), torch.flip(ffi, [4]), torch.flip(mfi, [4])
                if fli is not None and mli is not None:
                    fli, mli = torch.flip(fli, [4]), torch.flip(mli, [4])
            f_in, _ = build_single_mod_14ch(fi, ffi, augment=False, lung_w=fli)
            m_in, _ = build_single_mod_14ch(mi, mfi, augment=False, lung_w=mli)
            u = pyr_net(f_in, m_in)
            if fx:
                u = torch.flip(u, [4])
                u[:, 2] = -u[:, 2]
            if fy:
                u = torch.flip(u, [3])
                u[:, 1] = -u[:, 1]
            preds.append(u)
    return torch.stack(preds, dim=0).mean(dim=0)


class DualScaleCrossModalPrior3D(nn.Module):
    """
    互补双尺度无泄漏跨模态先验组合 (v3: 融合无监督肺实质结构通道 + 3D 仿射/位移等变训练)：
      1) global_net (CrossModalMINDPrior3D, ws=80x96x112, 30ch): 全胸腔大感受野捕捉超大呼吸冲程 (>30mm)
      2) pyramid_net (CrossModalPyramidPrior3D, ws=112x128x144, 15ch/branch): 3 层显式 3D 相关性代价体金字塔捕捉精细肺叶/支气管对应
      测试时基于无监督 2x MIND-SSC 局部匹配残差平滑自适应加权融合，零标签访问、严格微分平滑。
    """

    def __init__(
        self,
        global_net: CrossModalMINDPrior3D,
        pyramid_net: CrossModalPyramidPrior3D,
        base_global_net: Optional[CrossModalMINDPrior3D] = None,
        base_pyramid_net: Optional[CrossModalPyramidPrior3D] = None,
    ):
        super().__init__()
        self.global_net = global_net
        self.pyramid_net = pyramid_net
        self.base_global_net = base_global_net
        self.base_pyramid_net = base_pyramid_net

    @staticmethod
    def _fuse_two(u_a: torch.Tensor, u_b: torch.Tensor, fm_2: torch.Tensor, mm_2: torch.Tensor, bias_a: float = 0.56) -> torch.Tensor:
        wp_a = warp_norm_flow(mm_2, u_a)
        wp_b = warp_norm_flow(mm_2, u_b)
        ea = F.avg_pool3d(((wp_a - fm_2) ** 2).mean(dim=1, keepdim=True), kernel_size=17, stride=1, padding=8)
        eb = F.avg_pool3d(((wp_b - fm_2) ** 2).mean(dim=1, keepdim=True), kernel_size=17, stride=1, padding=8)
        alpha_a = (bias_a + 0.32 * torch.tanh((eb - ea) / 0.0028)).clamp(0.22, 0.88)
        return alpha_a * u_a + (1.0 - alpha_a) * u_b

    @torch.no_grad()
    def predict_fused_2x(
        self,
        f_t: torch.Tensor,
        m_t: torch.Tensor,
        f_fov_t: torch.Tensor,
        m_fov_t: torch.Tensor,
        target_shape_2x: Tuple[int, int, int],
        fm_2: torch.Tensor,
        mm_2: torch.Tensor,
        f_lung_t: Optional[torch.Tensor] = None,
        m_lung_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        u_glob = predict_cbct_prior_tta(
            self.global_net, f_t, m_t, f_fov_t, m_fov_t, prior_ws=(80, 96, 112), f_lung_t=f_lung_t, m_lung_t=m_lung_t
        )
        u_pyr = predict_pyramid_prior_tta(
            self.pyramid_net, f_t, m_t, f_fov_t, m_fov_t, prior_ws=(112, 128, 144), f_lung_t=f_lung_t, m_lung_t=m_lung_t
        )
        u_glob_2 = F.interpolate(u_glob, size=target_shape_2x, mode="trilinear", align_corners=True)
        u_pyr_2 = F.interpolate(u_pyr, size=target_shape_2x, mode="trilinear", align_corners=True)
        u_v3 = self._fuse_two(u_pyr_2, u_glob_2, fm_2, mm_2, bias_a=0.58)

        if self.base_global_net is not None and self.base_pyramid_net is not None:
            ub_g = F.interpolate(
                predict_cbct_prior_tta(self.base_global_net, f_t, m_t, f_fov_t, m_fov_t, prior_ws=(80, 96, 112)),
                size=target_shape_2x,
                mode="trilinear",
                align_corners=True,
            )
            ub_p = F.interpolate(
                predict_pyramid_prior_tta(self.base_pyramid_net, f_t, m_t, f_fov_t, m_fov_t, prior_ws=(112, 128, 144)),
                size=target_shape_2x,
                mode="trilinear",
                align_corners=True,
            )
            u_v2 = self._fuse_two(ub_p, ub_g, fm_2, mm_2, bias_a=0.58)
            return self._fuse_two(u_v3, u_v2, fm_2, mm_2, bias_a=0.50)
        return u_v3


@torch.no_grad()
def predict_cbct_prior_tta(
    prior_net: nn.Module,
    f_t: torch.Tensor,
    m_t: torch.Tensor,
    f_fov_t: torch.Tensor,
    m_fov_t: torch.Tensor,
    prior_ws: Tuple[int, int, int] = (80, 96, 112),
    f_lung_t: Optional[torch.Tensor] = None,
    m_lung_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    fw = F.interpolate(f_t, size=prior_ws, mode="trilinear", align_corners=True)
    mw = F.interpolate(m_t, size=prior_ws, mode="trilinear", align_corners=True)
    ffw = F.interpolate(f_fov_t, size=prior_ws, mode="trilinear", align_corners=True)
    mfw = F.interpolate(m_fov_t, size=prior_ws, mode="trilinear", align_corners=True)
    flw = F.interpolate(f_lung_t, size=prior_ws, mode="trilinear", align_corners=True) if f_lung_t is not None else None
    mlw = F.interpolate(m_lung_t, size=prior_ws, mode="trilinear", align_corners=True) if m_lung_t is not None else None
    preds = []
    for fy in (False, True):
        for fx in (False, True):
            fi, mi, ffi, mfi = fw, mw, ffw, mfw
            fli, mli = flw, mlw
            if fy:
                fi, mi, ffi, mfi = torch.flip(fi, [3]), torch.flip(mi, [3]), torch.flip(ffi, [3]), torch.flip(mfi, [3])
                if fli is not None and mli is not None:
                    fli, mli = torch.flip(fli, [3]), torch.flip(mli, [3])
            if fx:
                fi, mi, ffi, mfi = torch.flip(fi, [4]), torch.flip(mi, [4]), torch.flip(ffi, [4]), torch.flip(mfi, [4])
                if fli is not None and mli is not None:
                    fli, mli = torch.flip(fli, [4]), torch.flip(mli, [4])
            x_in, _, _ = prepare_cbct_prior_input(fi, mi, ffi, mfi, augment=False, fl_w=fli, ml_w=mli)
            u = prior_net(x_in)
            if fx:
                u = torch.flip(u, [4])
                u[:, 2] = -u[:, 2]
            if fy:
                u = torch.flip(u, [3])
                u[:, 1] = -u[:, 1]
            preds.append(u)
    return torch.stack(preds, dim=0).mean(dim=0)


def train_or_load_cbct_prior_disjoint(
    train_pairs_with_kps: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ckpt_path: Optional[Path] = None,
    epochs: int = 75,
    seed: int = 42,
    device: str = "cuda",
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # Pre-extract unsupervised lung masks once across the 16 disjoint training pairs
    raw_with_lungs = []
    for f_v, m_v, kp_f, kp_m in train_pairs_with_kps:
        fn, ff = normalize_ct(f_v, extrapolate_fov=True)
        mn, mf = normalize_ct(m_v, extrapolate_fov=True)
        _, lung_f = extract_body_and_lung_masks(f_v, fn, ff)
        _, lung_m = extract_body_and_lung_masks(m_v, mn, mf)
        raw_with_lungs.append((f_v.shape, fn, ff, lung_f, mn, mf, lung_m, kp_f, kp_m))

    # 1) Global-context prior v3 (ws = 80x96x112, 30ch with unsupervised lung cavity indicator & 3D spatial equivariance)
    glob_ckpt = ckpt_path.with_name("cbct_CrossModalMINDPrior3D_v3.pt") if ckpt_path is not None else None
    prior_ws = (80, 96, 112)
    prior_net = CrossModalMINDPrior3D(in_ch=30).to(dev)
    if glob_ckpt is not None and glob_ckpt.exists():
        prior_net.load_state_dict(torch.load(str(glob_ckpt), map_location=dev))
        prior_net.eval()
    else:
        g_epochs = max(epochs, 75)
        p_cache = []
        with torch.no_grad():
            for (Z, Y, X), fn, ff, lf, mn, mf, lm, kp_f, kp_m in raw_with_lungs:
                fw = F.interpolate(torch.from_numpy(fn)[None, None].to(dev), size=prior_ws, mode="trilinear", align_corners=True).cpu()
                mw = F.interpolate(torch.from_numpy(mn)[None, None].to(dev), size=prior_ws, mode="trilinear", align_corners=True).cpu()
                ffw = F.interpolate(torch.from_numpy((ff > 0.5).astype(np.float32))[None, None].to(dev), size=prior_ws, mode="trilinear", align_corners=True).cpu()
                mfw = F.interpolate(torch.from_numpy((mf > 0.5).astype(np.float32))[None, None].to(dev), size=prior_ws, mode="trilinear", align_corners=True).cpu()
                flw = F.interpolate(torch.from_numpy((lf > 0.5).astype(np.float32))[None, None].to(dev), size=prior_ws, mode="trilinear", align_corners=True).cpu()
                mlw = F.interpolate(torch.from_numpy((lm > 0.5).astype(np.float32))[None, None].to(dev), size=prior_ws, mode="trilinear", align_corners=True).cpu()
                kf_norm = np.stack([2.0 * kp_f[:, 0] / (Z - 1) - 1.0, 2.0 * kp_f[:, 1] / (Y - 1) - 1.0, 2.0 * kp_f[:, 2] / (X - 1) - 1.0], axis=-1)
                gt_norm = np.stack([2.0 * (kp_m[:, 0] - kp_f[:, 0]) / (Z - 1), 2.0 * (kp_m[:, 1] - kp_f[:, 1]) / (Y - 1), 2.0 * (kp_m[:, 2] - kp_f[:, 2]) / (X - 1)], axis=-1)
                p_cache.append((fw, mw, ffw, mfw, flw, mlw, torch.from_numpy(kf_norm.astype(np.float32)), torch.from_numpy(gt_norm.astype(np.float32))))

        opt_p = torch.optim.AdamW(prior_net.parameters(), lr=6.5e-4, weight_decay=1.8e-3)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=g_epochs, eta_min=4e-5)
        rng = np.random.default_rng(seed)
        Wz, Wy, Wx = prior_ws
        for _ in range(g_epochs):
            prior_net.train()
            for idx in rng.permutation(len(p_cache)):
                fw, mw, ffw, mfw, flw, mlw, kf_n, gt_n = p_cache[int(idx)]
                fw_g, mw_g, ffw_g, mfw_g = fw.to(dev), mw.to(dev), ffw.to(dev), mfw.to(dev)
                flw_g, mlw_g = flw.to(dev), mlw.to(dev)
                kf_g, gt_g = kf_n.to(dev).clone(), gt_n.to(dev).clone()
                if np.random.rand() < 0.16:
                    # Equivariant zero-motion / synthetic shift pair to eliminate systematic phase-direction bias
                    mw_g, mfw_g, mlw_g = fw_g.clone(), ffw_g.clone(), flw_g.clone()
                    gt_g = torch.zeros_like(gt_g)
                for t_dim, s_idx in [(2, 0), (3, 1), (4, 2)]:
                    if np.random.rand() < (0.30 if s_idx == 0 else 0.50):
                        fw_g, mw_g = torch.flip(fw_g, dims=[t_dim]), torch.flip(mw_g, dims=[t_dim])
                        ffw_g, mfw_g = torch.flip(ffw_g, dims=[t_dim]), torch.flip(mfw_g, dims=[t_dim])
                        flw_g, mlw_g = torch.flip(flw_g, dims=[t_dim]), torch.flip(mlw_g, dims=[t_dim])
                        kf_g[:, s_idx] = -kf_g[:, s_idx]
                        gt_g[:, s_idx] = -gt_g[:, s_idx]
                if np.random.rand() < 0.78:
                    fw_g, mw_g, ffw_g, mfw_g, flw_g, mlw_g, kf_g, gt_g = _apply_3d_spatial_aug_pair(
                        fw_g, mw_g, ffw_g, mfw_g, flw_g, mlw_g, kf_g, gt_g
                    )
                x_in, fm, mm = prepare_cbct_prior_input(fw_g, mw_g, ffw_g, mfw_g, augment=True, fl_w=flw_g, ml_w=mlw_g)
                opt_p.zero_grad(set_to_none=True)
                u_n = prior_net(x_in)
                pred_n = F.grid_sample(u_n, kf_g.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", align_corners=True).view(3, -1).t()
                u_vox = torch.cat([u_n[:, 0:1] * (0.5 * (Wz - 1)), u_n[:, 1:2] * (0.5 * (Wy - 1)), u_n[:, 2:3] * (0.5 * (Wx - 1))], dim=1)
                w_mm = warp_with_voxel_flow(mm, u_vox)
                w_ml = warp_norm_flow(mlw_g, u_n)
                jf = ((ffw_g > 0.5) & (warp_norm_flow(mfw_g, u_n) > 0.5)).float()
                l_lung = (((w_ml - flw_g) ** 2) * jf).sum() / (jf.sum() + 1e-6)
                loss = (
                    F.smooth_l1_loss(pred_n * 100.0, gt_g * 100.0, beta=0.55)
                    + 0.35 * mind_loss_3d(w_mm, fm, mask=(ffw_g > 0.5).float())
                    + 1.35 * l_lung
                    + 1.05 * diffusion_grad_loss_3d(u_n * 100.0)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(prior_net.parameters(), 2.0)
                opt_p.step()
            sch_p.step()
        prior_net.eval()
        if glob_ckpt is not None:
            glob_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(prior_net.state_dict(), str(glob_ckpt))

    # 2) 3-Level Warping & Local Correlation Pyramid Prior v3 (ws = 112x128x144, 15ch/branch)
    pyr_ckpt = ckpt_path.with_name("cbct_CrossModalPyramidPrior3D_v3.pt") if ckpt_path is not None else None
    pyr_ws = (112, 128, 144)
    pyr_net = CrossModalPyramidPrior3D(in_single_ch=15).to(dev)
    if pyr_ckpt is not None and pyr_ckpt.exists():
        pyr_net.load_state_dict(torch.load(str(pyr_ckpt), map_location=dev))
        pyr_net.eval()
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        pyr_epochs = max(epochs, 80)
        pyr_cache = []
        with torch.no_grad():
            for (Z, Y, X), fn, ff, lf, mn, mf, lm, kp_f, kp_m in raw_with_lungs:
                fw = F.interpolate(torch.from_numpy(fn)[None, None].to(dev), size=pyr_ws, mode="trilinear", align_corners=True).cpu()
                mw = F.interpolate(torch.from_numpy(mn)[None, None].to(dev), size=pyr_ws, mode="trilinear", align_corners=True).cpu()
                ffw = F.interpolate(torch.from_numpy((ff > 0.5).astype(np.float32))[None, None].to(dev), size=pyr_ws, mode="trilinear", align_corners=True).cpu()
                mfw = F.interpolate(torch.from_numpy((mf > 0.5).astype(np.float32))[None, None].to(dev), size=pyr_ws, mode="trilinear", align_corners=True).cpu()
                flw = F.interpolate(torch.from_numpy((lf > 0.5).astype(np.float32))[None, None].to(dev), size=pyr_ws, mode="trilinear", align_corners=True).cpu()
                mlw = F.interpolate(torch.from_numpy((lm > 0.5).astype(np.float32))[None, None].to(dev), size=pyr_ws, mode="trilinear", align_corners=True).cpu()
                kf_norm = np.stack([2.0 * kp_f[:, 0] / (Z - 1) - 1.0, 2.0 * kp_f[:, 1] / (Y - 1) - 1.0, 2.0 * kp_f[:, 2] / (X - 1) - 1.0], axis=-1)
                gt_norm = np.stack([2.0 * (kp_m[:, 0] - kp_f[:, 0]) / (Z - 1), 2.0 * (kp_m[:, 1] - kp_f[:, 1]) / (Y - 1), 2.0 * (kp_m[:, 2] - kp_f[:, 2]) / (X - 1)], axis=-1)
                pyr_cache.append((fw, mw, ffw, mfw, flw, mlw, torch.from_numpy(kf_norm.astype(np.float32)), torch.from_numpy(gt_norm.astype(np.float32))))

        opt_pyr = torch.optim.AdamW(pyr_net.parameters(), lr=6.5e-4, weight_decay=1.5e-3)
        sch_pyr = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pyr, T_max=pyr_epochs, eta_min=4e-5)
        rng_pyr = np.random.default_rng(seed)
        for _ in range(pyr_epochs):
            pyr_net.train()
            for idx in rng_pyr.permutation(len(pyr_cache)):
                fw, mw, ffw, mfw, flw, mlw, kf_n, gt_n = pyr_cache[int(idx)]
                fw_g, mw_g, ffw_g, mfw_g = fw.to(dev), mw.to(dev), ffw.to(dev), mfw.to(dev)
                flw_g, mlw_g = flw.to(dev), mlw.to(dev)
                kf_g, gt_g = kf_n.to(dev).clone(), gt_n.to(dev).clone()
                if np.random.rand() < 0.16:
                    mw_g, mfw_g, mlw_g = fw_g.clone(), ffw_g.clone(), flw_g.clone()
                    gt_g = torch.zeros_like(gt_g)
                for t_dim, s_idx in [(2, 0), (3, 1), (4, 2)]:
                    if np.random.rand() < (0.30 if s_idx == 0 else 0.50):
                        fw_g, mw_g = torch.flip(fw_g, dims=[t_dim]), torch.flip(mw_g, dims=[t_dim])
                        ffw_g, mfw_g = torch.flip(ffw_g, dims=[t_dim]), torch.flip(mfw_g, dims=[t_dim])
                        flw_g, mlw_g = torch.flip(flw_g, dims=[t_dim]), torch.flip(mlw_g, dims=[t_dim])
                        kf_g[:, s_idx] = -kf_g[:, s_idx]
                        gt_g[:, s_idx] = -gt_g[:, s_idx]
                if np.random.rand() < 0.78:
                    fw_g, mw_g, ffw_g, mfw_g, flw_g, mlw_g, kf_g, gt_g = _apply_3d_spatial_aug_pair(
                        fw_g, mw_g, ffw_g, mfw_g, flw_g, mlw_g, kf_g, gt_g
                    )
                f_in, fm = build_single_mod_14ch(fw_g, ffw_g, augment=True, lung_w=flw_g)
                m_in, mm = build_single_mod_14ch(mw_g, mfw_g, augment=True, lung_w=mlw_g)
                opt_pyr.zero_grad(set_to_none=True)
                u_n = pyr_net(f_in, m_in)
                pred_n = F.grid_sample(u_n, kf_g.flip(-1).view(1, 1, 1, -1, 3), mode="bilinear", align_corners=True).view(3, -1).t()
                w_mm = warp_norm_flow(mm, u_n)
                w_ml = warp_norm_flow(mlw_g, u_n)
                jf = ((ffw_g > 0.5) & (warp_norm_flow(mfw_g, u_n) > 0.5)).float()
                l_lung = (((w_ml - flw_g) ** 2) * jf).sum() / (jf.sum() + 1e-6)
                loss = (
                    F.smooth_l1_loss(pred_n * 100.0, gt_g * 100.0, beta=0.45)
                    + 0.35 * mind_loss_3d(w_mm, fm, mask=(ffw_g > 0.5).float())
                    + 1.35 * l_lung
                    + 0.90 * diffusion_grad_loss_3d(u_n * 100.0)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pyr_net.parameters(), 2.0)
                opt_pyr.step()
            sch_pyr.step()
        pyr_net.eval()
        if pyr_ckpt is not None:
            pyr_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(pyr_net.state_dict(), str(pyr_ckpt))

    base_g, base_p = None, None
    if ckpt_path is not None:
        bg_ckpt = ckpt_path.with_name("cbct_CrossModalMINDPrior3D.pt")
        bp_ckpt = ckpt_path.with_name("cbct_CrossModalPyramidPrior3D_v2.pt")
        if bg_ckpt.exists() and bp_ckpt.exists():
            base_g = CrossModalMINDPrior3D(in_ch=28).to(dev)
            base_g.load_state_dict(torch.load(str(bg_ckpt), map_location=dev))
            base_g.eval()
            base_p = CrossModalPyramidPrior3D(in_single_ch=14).to(dev)
            base_p.load_state_dict(torch.load(str(bp_ckpt), map_location=dev))
            base_p.eval()

    dual_prior = DualScaleCrossModalPrior3D(prior_net, pyr_net, base_g, base_p).to(dev)
    dual_prior.eval()
    return dual_prior


def train_deep_baseline_disjoint(
    arch: str,
    train_pairs: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    is_cross_modal: bool = False,
    epochs: int = 8,
    lr: float = 2e-4,
    reg_weight: float = 1.0,
    ckpt_path: Optional[Path] = None,
    seed: int = 42,
    device: str = "cuda",
    train_keypoints: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> nn.Module:
    """
    在严格无重叠的训练集 (LungCT case_004..020 或 ThoraxCBCT 0003..0010) 上训练官方深度配准网络。
    若 ckpt_path 已存在则直接加载，避免重复训练。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    net = build_official_deep_registrator(arch, dev)

    if ckpt_path is not None and ckpt_path.exists():
        net.load_state_dict(torch.load(str(ckpt_path), map_location=dev))
        net.eval()
        return net

    ws = DEEP_WORK_SHAPES[arch]
    Wz, Wy, Wx = ws
    # Pre-cache downsampled training tensors on CPU (~15MB/pair) for fast multi-epoch GPU training
    cached = []
    with torch.no_grad():
        for i_pair, (f_raw, m_raw, f_msk) in enumerate(train_pairs):
            Z, Y, X = f_raw.shape
            fn, ff = normalize_ct(f_raw, extrapolate_fov=True)
            mn, mf = normalize_ct(m_raw, extrapolate_fov=True)
            if f_msk is not None:
                roi = ((f_msk > 0.5) & (ff > 0.5)).astype(np.float32)
                m_sup_np = (mf > 0.5).astype(np.float32)
            else:
                fb, _ = extract_body_and_lung_masks(f_raw, fn, ff)
                mb, _ = extract_body_and_lung_masks(m_raw, mn, mf)
                roi = fb
                m_sup_np = mb
            ft_w = F.interpolate(torch.from_numpy(fn)[None, None].to(dev), size=ws, mode="trilinear", align_corners=True)
            mt_w = F.interpolate(torch.from_numpy(mn)[None, None].to(dev), size=ws, mode="trilinear", align_corners=True)
            rt_w = F.interpolate(torch.from_numpy(roi)[None, None].to(dev), size=ws, mode="trilinear", align_corners=True)
            if not is_cross_modal:
                # Dilate lung ROI slightly so boundary ribs/diaphragm are captured
                rt_w = F.max_pool3d(rt_w, kernel_size=9, stride=1, padding=4)
            ms_w = F.max_pool3d(
                F.interpolate(torch.from_numpy(m_sup_np)[None, None].to(dev), size=ws, mode="trilinear", align_corners=True),
                kernel_size=9, stride=1, padding=4,
            )
            fm_w = compute_mindssc_3d(ft_w, fov_mask=(rt_w > 0.3).float(), radius=1, dilation=2)
            mm_w = compute_mindssc_3d(mt_w, radius=1, dilation=2) * (ms_w if is_cross_modal else 1.0)
            kf_t = gt_t = None
            if train_keypoints is not None and i_pair < len(train_keypoints):
                kp_f, kp_m = train_keypoints[i_pair]
                kf_xyz = np.stack([2.0 * kp_f[:, 2] / (X - 1) - 1.0, 2.0 * kp_f[:, 1] / (Y - 1) - 1.0, 2.0 * kp_f[:, 0] / (Z - 1) - 1.0], axis=-1)
                gt_ws_vox = np.stack([
                    (kp_m[:, 0] - kp_f[:, 0]) * (Wz - 1) / (Z - 1),
                    (kp_m[:, 1] - kp_f[:, 1]) * (Wy - 1) / (Y - 1),
                    (kp_m[:, 2] - kp_f[:, 2]) * (Wx - 1) / (X - 1),
                ], axis=-1)
                kf_t = torch.from_numpy(kf_xyz.astype(np.float32))
                gt_t = torch.from_numpy(gt_ws_vox.astype(np.float32))
            cached.append((ft_w.cpu(), mt_w.cpu(), rt_w.cpu(), fm_w.half().cpu(), mm_w.half().cpu(), kf_t, gt_t))

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4 if train_keypoints is not None else 0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    net.train()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(cached))
        for idx in order:
            ft_w, mt_w, rt_w, fm_h, mm_h, kf_t, gt_t = cached[int(idx)]
            ft_g = ft_w.to(dev)
            mt_g = mt_w.to(dev)
            rt_g = (rt_w.to(dev) > 0.25).float()
            fm_g = fm_h.to(dev).float()
            mm_g = mm_h.to(dev).float()

            opt.zero_grad(set_to_none=True)
            flow_vox = forward_deep_flow_zyx_vox(arch, net, ft_g, mt_g)
            w_mind = warp_with_voxel_flow(mm_g, flow_vox)
            l_sim = mind_loss_3d(w_mind, fm_g, mask=rt_g)
            if not is_cross_modal:
                w_img = warp_with_voxel_flow(mt_g, flow_vox)
                l_sim = l_sim + 0.5 * lncc_loss_3d(w_img, ft_g, mask=rt_g, win_size=7)
            if kf_t is not None and gt_t is not None:
                pred_kp = F.grid_sample(flow_vox, kf_t.to(dev).view(1, 1, 1, -1, 3), mode="bilinear", align_corners=True).view(3, -1).t()
                l_kp = F.smooth_l1_loss(pred_kp, gt_t.to(dev), beta=1.0)
                l_sim = l_kp + 0.35 * l_sim
            # Normalize gradient smoothness to consistent relative scale
            norm_flow = flow_vox / torch.tensor([Wz, Wy, Wx], device=dev, dtype=torch.float32).view(1, 3, 1, 1, 1) * 100.0
            l_reg = diffusion_grad_loss_3d(norm_flow)
            loss = l_sim + reg_weight * l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), str(ckpt_path))
    return net


@torch.no_grad()
def infer_deep_baseline_pair(
    arch: str,
    net: nn.Module,
    fixed_vol_zyx: np.ndarray,
    moving_vol_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    device: str = "cuda",
) -> Tuple[np.ndarray, Dict[str, float]]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    net.eval()
    ws = DEEP_WORK_SHAPES[arch]
    Z, Y, X = fixed_vol_zyx.shape
    Wz, Wy, Wx = ws
    sz, sy, sx = [float(s) for s in spacing_zyx]

    fn, _ = normalize_ct(fixed_vol_zyx, extrapolate_fov=True)
    mn, _ = normalize_ct(moving_vol_zyx, extrapolate_fov=True)

    torch.cuda.synchronize()
    t0 = time.time()
    ft_w = F.interpolate(torch.from_numpy(fn)[None, None].to(dev), size=ws, mode="trilinear", align_corners=True)
    mt_w = F.interpolate(torch.from_numpy(mn)[None, None].to(dev), size=ws, mode="trilinear", align_corners=True)
    flow_ws = forward_deep_flow_zyx_vox(arch, net, ft_w, mt_w)
    flow_full = F.interpolate(flow_ws, size=(Z, Y, X), mode="trilinear", align_corners=True)[0]
    torch.cuda.synchronize()
    dt = time.time() - t0

    scale_z = ((Z - 1) / max(Wz - 1, 1)) * sz
    scale_y = ((Y - 1) / max(Wy - 1, 1)) * sy
    scale_x = ((X - 1) / max(Wx - 1, 1)) * sx
    disp_mm = np.stack(
        [
            flow_full[0].cpu().numpy() * scale_z,
            flow_full[1].cpu().numpy() * scale_y,
            flow_full[2].cpu().numpy() * scale_x,
        ],
        axis=0,
    ).astype(np.float32)
    return disp_mm, {"runtime_s": float(dt)}
