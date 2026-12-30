"""BioSlide-4DGS 物理与相似性损失模块：
1. 变密度鲁棒局部互相关 (LNCC) + 归一化梯度场 (NGF)
2. 解析形变梯度 Jacobian 与可压缩 Neo-Hookean 超弹性应变能
3. 基于肺掩膜有向距离场的法向连续 / 切向滑移解耦正则 (Pleural Sliding Decoupling)
4. 微分同胚对数屏障防折叠正则 (Log-Barrier Jacobian Regularity)
"""
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def compute_mindssc_3d(
    vol: torch.Tensor,
    fov_mask: Optional[torch.Tensor] = None,
    radius: int = 1,
    dilation: int = 2,
) -> torch.Tensor:
    """
    可微/预计算的 12 通道 3D MIND-SSC 结构自相似特征描述符 (1, 12, Z, Y, X)。
    对肺部呼-吸充气密度变化与 CBCT/FBCT 跨模态强度偏移具有强局部结构不变性。
    """
    device = vol.device
    vol_f = vol.float()
    kernel_size = radius * 2 + 1
    six_nbr = torch.tensor(
        [[0, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 2], [2, 1, 1], [1, 2, 1]],
        dtype=torch.float32,
        device=device,
    )
    sq = (six_nbr ** 2).sum(dim=1, keepdim=True)
    dist = (sq + sq.t() - 2.0 * (six_nbr @ six_nbr.t())).clamp(min=0.0)
    ii, jj = torch.meshgrid(torch.arange(6, device=device), torch.arange(6, device=device), indexing="ij")
    pair_mask = (ii > jj).reshape(-1) & (dist.round().reshape(-1) == 2.0)

    six_l = six_nbr.long()
    idx1 = six_l.unsqueeze(1).repeat(1, 6, 1).view(-1, 3)[pair_mask]
    idx2 = six_l.unsqueeze(0).repeat(6, 1, 1).view(-1, 3)[pair_mask]

    m1 = torch.zeros((12, 1, 3, 3, 3), dtype=torch.float32, device=device)
    m2 = torch.zeros((12, 1, 3, 3, 3), dtype=torch.float32, device=device)
    m1[torch.arange(12, device=device), 0, idx1[:, 0], idx1[:, 1], idx1[:, 2]] = 1.0
    m2[torch.arange(12, device=device), 0, idx2[:, 0], idx2[:, 1], idx2[:, 2]] = 1.0

    rpad1 = nn.ReplicationPad3d(dilation)
    rpad2 = nn.ReplicationPad3d(radius)
    p1 = rpad1(vol_f)
    diff = F.conv3d(p1, m1, dilation=dilation) - F.conv3d(p1, m2, dilation=dilation)
    ssd = F.avg_pool3d(rpad2(diff * diff), kernel_size, stride=1)

    mind = ssd - ssd.amin(dim=1, keepdim=True)
    mind_var = mind.mean(dim=1, keepdim=True)
    if fov_mask is not None and (fov_mask > 0.5).any():
        ref_mean = float(mind_var[fov_mask > 0.5].mean().item())
    else:
        ref_mean = float(mind_var.mean().item())
    ref_mean = max(ref_mean, 1e-6)
    mind_var = mind_var.clamp(min=ref_mean * 1e-3, max=ref_mean * 1e3)
    mind = torch.exp(-mind / mind_var)
    return mind


def mind_loss_3d(
    warped_mind: torch.Tensor,
    fixed_mind: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """12 通道 MIND-SSC 描述符的加权平方差损失（尺度 ~0.2-1.5）。"""
    err = ((warped_mind - fixed_mind) ** 2).sum(dim=1, keepdim=True)
    if mask is not None:
        return (err * mask).sum() / (mask.sum() + 1e-6)
    return err.mean()


def compute_spatial_gradient_3d(field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对 (B, C, Z, Y, X) 计算归一化体素中心差分梯度。"""
    dz = F.pad(field[:, :, 2:, :, :] - field[:, :, :-2, :, :], (0, 0, 0, 0, 1, 1), mode="replicate") * 0.5
    dy = F.pad(field[:, :, :, 2:, :] - field[:, :, :, :-2, :], (0, 0, 1, 1, 0, 0), mode="replicate") * 0.5
    dx = F.pad(field[:, :, :, :, 2:] - field[:, :, :, :, :-2], (1, 1, 0, 0, 0, 0), mode="replicate") * 0.5
    return dz, dy, dx


def ngf_loss_3d(
    warped: torch.Tensor,
    fixed: torch.Tensor,
    mask: torch.Tensor = None,
    eps: float = 5e-3,
) -> torch.Tensor:
    """
    Normalized Gradient Fields (NGF): 对吸气相 CT 肺充气带来的 HU 密度偏移保持结构边界不变性。
    warped, fixed: (B, 1, Z, Y, X) 归一化强度图像
    """
    wz, wy, wx = compute_spatial_gradient_3d(warped)
    fz, fy, fx = compute_spatial_gradient_3d(fixed)

    gw = torch.cat([wz, wy, wx], dim=1)
    gf = torch.cat([fz, fy, fx], dim=1)

    nw = torch.sqrt((gw ** 2).sum(dim=1, keepdim=True) + eps * eps)
    nf = torch.sqrt((gf ** 2).sum(dim=1, keepdim=True) + eps * eps)

    dot = (gw * gf).sum(dim=1, keepdim=True) / (nw * nf)
    loss_map = 1.0 - dot * dot
    if mask is not None:
        return (loss_map * mask).sum() / (mask.sum() + 1e-6)
    return loss_map.mean()


def lncc_loss_3d(
    warped: torch.Tensor,
    fixed: torch.Tensor,
    mask: torch.Tensor = None,
    win_size: int = 9,
    eps: float = 1e-5,
) -> torch.Tensor:
    """3D 局部归一化互相关 (LNCC) 损失。"""
    pad = win_size // 2
    sum_w = F.avg_pool3d(warped, kernel_size=win_size, stride=1, padding=pad)
    sum_f = F.avg_pool3d(fixed, kernel_size=win_size, stride=1, padding=pad)
    sum_w2 = F.avg_pool3d(warped * warped, kernel_size=win_size, stride=1, padding=pad)
    sum_f2 = F.avg_pool3d(fixed * fixed, kernel_size=win_size, stride=1, padding=pad)
    sum_wf = F.avg_pool3d(warped * fixed, kernel_size=win_size, stride=1, padding=pad)

    var_w = (sum_w2 - sum_w * sum_w).clamp(min=0.0)
    var_f = (sum_f2 - sum_f * sum_f).clamp(min=0.0)
    cov_wf = sum_wf - sum_w * sum_f

    cc = (cov_wf * cov_wf) / (var_w * var_f + eps)
    loss_map = 1.0 - cc.clamp(0.0, 1.0)
    if mask is not None:
        return (loss_map * mask).sum() / (mask.sum() + 1e-6)
    return loss_map.mean()


def analytical_jacobian_and_biomechanics(
    coords_norm: torch.Tensor,
    disp_norm: torch.Tensor,
    sdf_vals: torch.Tensor,
    normal_vecs: torch.Tensor,
    spacing_scale_ratio: torch.Tensor,
    mu_shear: float = 1.0,
    kappa_bulk: float = 0.25,
    tau_pleura: float = 0.08,
    min_det_barrier: float = 0.20,
) -> Dict[str, torch.Tensor]:
    """
    在连续采样点 coords_norm (N, 3)（需 requires_grad=True）上解析求取无网格离散误差的
    形变梯度张量 F = I + d u_mm / d x_mm，并同时计算：
      1) 可压缩 Neo-Hookean 超弹性应变能
      2) Log-Barrier 微分同胚正定屏障（抑制 %NDV 折叠）
      3) 基于胸膜边界距离场 SDF 与法向 normal_vecs 的滑移解耦正则：
         - 内部肺实质：各向同性光滑应变能约束
         - 胸膜窄带 (|sdf| < tau_pleura)：仅强约束法向分量 n^T (grad u) 防穿插/脱空，
           大幅衰减切向分量 (I - n n^T)(grad u) 以释放肺-胸壁切向滑动自由度！
    coords_norm: (N, 3) 归一化坐标 [-1, 1]
    disp_norm: (N, 3) 归一化坐标空间位移
    spacing_scale_ratio: (3,) 将归一化坐标轴转为一致毫米尺度的缩放因子 (L_z/2, L_y/2, L_x/2)
    """
    # Convert disp and coords to consistent millimeter scale for true physical Jacobian F
    # Note: u_mm = disp_norm * L_half; x_mm = coords_norm * L_half
    # Therefore du_mm/dx_mm = diag(L_half) @ (du_norm/dx_norm) @ diag(1/L_half)
    jac_rows = []
    for c in range(3):
        grad_c = torch.autograd.grad(
            outputs=disp_norm[:, c].sum(),
            inputs=coords_norm,
            create_graph=True,
            retain_graph=True,
        )[0]
        jac_rows.append(grad_c)
    jac_norm = torch.stack(jac_rows, dim=1)  # (N, 3, 3): [row=u_c, col=x_d]

    ratio = spacing_scale_ratio.view(1, 3, 1) / spacing_scale_ratio.view(1, 1, 3)
    grad_u = jac_norm * ratio  # physical displacement gradient du_mm / dx_mm, shape (N, 3, 3)

    eye = torch.eye(3, device=grad_u.device, dtype=grad_u.dtype).unsqueeze(0)
    F_mat = eye + grad_u
    detF = torch.det(F_mat)

    # 1) Pleural sliding-decoupled smoothness regularization
    # Normal gate w_pleura in [0, 1], peaking at pleural interface (sdf == 0)
    w_pleura = torch.exp(-(sdf_vals.abs() / max(tau_pleura, 1e-4)) ** 2).view(-1, 1, 1)
    n = F.normalize(normal_vecs, dim=-1, eps=1e-6).unsqueeze(-1)  # (N, 3, 1)
    P_n = torch.bmm(n, n.transpose(1, 2))  # (N, 3, 3) normal projector
    P_t = eye - P_n                        # (N, 3, 3) tangential projector

    # Decompose displacement gradient orthogonally wrt pleural surface normal n:
    # 1) Normal-displacement gradient P_n @ grad_u: enforces normal continuity across chest wall (anti-penetration/gap)
    # 2) In-plane tangential membrane coherence (P_t @ grad_u) @ P_t: keeps sliding surface smooth tangentially
    # 3) Cross-interface sliding shear (P_t @ grad_u) @ P_n: captures tangential jump across the pleural normal;
    #    attenuated right in the pleural narrow band (|sdf| < tau_pleura) to permit true lung-wall sliding!
    grad_normal = torch.bmm(P_n, grad_u)
    grad_tan = torch.bmm(P_t, grad_u)
    grad_tan_inplane = torch.bmm(grad_tan, P_t)
    grad_tan_cross_normal = torch.bmm(grad_tan, P_n)

    shear_release = 1.0 - 0.98 * w_pleura.view(-1)   # 1.0 inside, 0.02 on pleural interface
    inplane_weight = 1.0 - 0.40 * w_pleura.view(-1)  # 1.0 inside, 0.60 along membrane
    loss_slide_reg = (
        (grad_normal ** 2).sum(dim=(1, 2))
        + inplane_weight * (grad_tan_inplane ** 2).sum(dim=(1, 2))
        + shear_release * (grad_tan_cross_normal ** 2).sum(dim=(1, 2))
    ).mean()

    # 2) Compressible Neo-Hookean Hyperelastic Energy inside lung parenchyma
    # Psi(F) = (mu/2)*(I1 - 3 - 2*ln J) + (kappa/2)*(J - 1)^2, evaluated smoothly on safe J
    inside_lung = (sdf_vals <= 0.0).float()
    J_safe = detF.clamp(min=1e-4)
    # Right Cauchy-Green trace I1 = tr(F^T F) = ||F||_F^2
    I1 = (F_mat ** 2).sum(dim=(1, 2))
    psi_nh = 0.5 * mu_shear * (I1 - 3.0 - 2.0 * torch.log(J_safe)) + 0.5 * kappa_bulk * ((J_safe - 1.0) ** 2)
    # Scale down hyperelastic bulk penalty right on the sliding boundary itself so interface slip stays crisp
    interior_mask = inside_lung * (1.0 - 0.8 * w_pleura.view(-1))
    loss_neohookean = (psi_nh * interior_mask).sum() / (interior_mask.sum() + 1e-6)

    # 3) Smooth Log-Barrier Jacobian Diffeomorphic Guard against folding (detF <= 0)
    deficit = F.relu(min_det_barrier - detF)
    barrier_term = F.softplus((0.05 - detF) * 20.0) / 20.0
    loss_jacobian_barrier = ((deficit ** 2) * 10.0 + barrier_term).mean()

    return {
        "loss_slide_reg": loss_slide_reg,
        "loss_neohookean": loss_neohookean,
        "loss_jacobian_barrier": loss_jacobian_barrier,
        "detF_min": detF.min().detach(),
        "folding_pct": (detF <= 0.0).float().mean().detach() * 100.0,
    }
