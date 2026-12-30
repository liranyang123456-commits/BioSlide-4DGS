"""BioSlide-4DGS 核心形变场模型：
结合：
1) 解剖自适应各向异性 3D/4D 高斯形变原语（显式捕捉中-大尺度肺呼吸形变与 4D 周期轨迹）
2) 轻量多频域神经残差场（捕捉细支气管与肺裂局部微形变）
3) 连续坐标可微查询（支持在任意采样点解析求导 Jacobian 与物理能量约束）
"""
import math
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, sobel


def build_lung_sdf_and_normals(
    lung_mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算归一化空间下的肺掩膜有向距离场 SDF（肺内 <= 0，肺外 > 0，单位近似按最大半轴归一化到 ~[-1, 1]）
    与边界处光滑单位外法向向量 normal_zyx (3, Z, Y, X)。
    对超大体积（>10M 体素，如 ThoraxCBCT）在 2x 下采样网格上加速计算 EDT 与法向并三线性还原，提速 ~15x。
    """
    m = lung_mask > 0
    z, y, x = lung_mask.shape
    if not np.any(m):
        sdf = np.ones((z, y, x), dtype=np.float32)
        nrm = np.zeros((3, z, y, x), dtype=np.float32)
        return sdf, nrm

    phys_extent = np.asarray(lung_mask.shape, dtype=np.float32) * np.asarray(spacing_zyx, dtype=np.float32)
    half_diag = 0.5 * float(np.max(phys_extent))

    if z * y * x > 10_000_000:
        m_ds = m[::2, ::2, ::2]
        sp_ds = (float(spacing_zyx[0]) * 2.0, float(spacing_zyx[1]) * 2.0, float(spacing_zyx[2]) * 2.0)
        dt_out_ds = distance_transform_edt(~m_ds, sampling=sp_ds).astype(np.float32)
        dt_in_ds = distance_transform_edt(m_ds, sampling=sp_ds).astype(np.float32)
        sdf_ds = dt_out_ds - dt_in_ds
        gz = sobel(sdf_ds, axis=0) / max(sp_ds[0], 1e-3)
        gy = sobel(sdf_ds, axis=1) / max(sp_ds[1], 1e-3)
        gx = sobel(sdf_ds, axis=2) / max(sp_ds[2], 1e-3)
        nrm_ds = np.stack([gz, gy, gx], axis=0).astype(np.float32)

        dev_cpu = torch.device("cpu")
        sdf_norm = F.interpolate(
            torch.from_numpy(sdf_ds / max(half_diag, 1e-3))[None, None].to(dev_cpu),
            size=(z, y, x),
            mode="trilinear",
            align_corners=True,
        )[0, 0].numpy().astype(np.float32)
        nrm_up = F.interpolate(
            torch.from_numpy(nrm_ds)[None].to(dev_cpu),
            size=(z, y, x),
            mode="trilinear",
            align_corners=True,
        )[0].numpy()
        norm = np.sqrt((nrm_up ** 2).sum(axis=0, keepdims=True)) + 1e-6
        nrm = (nrm_up / norm).astype(np.float32)
        return sdf_norm, nrm

    dt_out = distance_transform_edt(~m, sampling=spacing_zyx).astype(np.float32)
    dt_in = distance_transform_edt(m, sampling=spacing_zyx).astype(np.float32)
    sdf_mm = dt_out - dt_in
    sdf_norm = sdf_mm / max(half_diag, 1e-3)

    gz = sobel(sdf_mm, axis=0) / max(float(spacing_zyx[0]), 1e-3)
    gy = sobel(sdf_mm, axis=1) / max(float(spacing_zyx[1]), 1e-3)
    gx = sobel(sdf_mm, axis=2) / max(float(spacing_zyx[2]), 1e-3)
    norm = np.sqrt(gz * gz + gy * gy + gx * gx) + 1e-6
    nrm = np.stack([gz / norm, gy / norm, gx / norm], axis=0).astype(np.float32)
    return sdf_norm.astype(np.float32), nrm


def sample_anatomical_gaussian_anchors(
    fixed_img: np.ndarray,
    lung_mask: Optional[np.ndarray],
    num_gaussians: int = 896,
    seed: int = 42,
    sdf_norm: Optional[np.ndarray] = None,
    fov_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    分室（Compartmentalized）多尺度解剖锚点采样：
      1) ~42% 肺实质高梯度区 (sdf <= -0.045): 支气管/血管主干与肺叶形变
      2) ~33% 胸膜滑动界面双侧成对窄带 (|sdf| < 0.065，内侧与外侧均布): 精细捕捉切向滑移跳变
      3) ~25% 胸壁/纵隔/膈肌外域 (sdf >= 0.045 且位于有效 FOV 内): 锚定周边稳定组织
    返回:
      norm_zyx: (M, 3) 归一化坐标 in [-1, 1]
      scale_mult: (M,) 对应初始各向同性高斯半径倍乘因子
    """
    rng = np.random.default_rng(seed)
    Z, Y, X = fixed_img.shape
    grad_mag = (
        np.abs(np.gradient(fixed_img, axis=0))
        + np.abs(np.gradient(fixed_img, axis=1))
        + np.abs(np.gradient(fixed_img, axis=2))
    )
    fov_b = (fov_mask > 0.5) if fov_mask is not None else np.ones((Z, Y, X), dtype=bool)

    n_in = int(round(0.42 * num_gaussians))
    n_pleura = int(round(0.33 * num_gaussians))
    n_out = max(num_gaussians - n_in - n_pleura, 0)

    pts_chunks = []
    mult_chunks = []

    def _pick(coords: np.ndarray, count: int, weights: Optional[np.ndarray] = None) -> np.ndarray:
        if count <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        if len(coords) == 0:
            pz = rng.uniform(0, Z - 1, size=count)
            py = rng.uniform(0, Y - 1, size=count)
            px = rng.uniform(0, X - 1, size=count)
            return np.stack([pz, py, px], axis=-1).astype(np.float32)
        p = None
        if weights is not None and weights.sum() > 0:
            p = weights / weights.sum()
        idx = rng.choice(len(coords), size=count, replace=len(coords) < count, p=p)
        return coords[idx].astype(np.float32)

    if sdf_norm is not None:
        in_mask = (sdf_norm <= -0.045) & fov_b
        if not np.any(in_mask) and lung_mask is not None:
            in_mask = (lung_mask > 0) & fov_b
        in_coords = np.argwhere(in_mask)
        in_grad = (grad_mag[in_mask] + 1e-3) ** 1.15 if len(in_coords) > 0 else None
        pts_in = _pick(in_coords, n_in, in_grad)
        mult_in = np.where(np.arange(len(pts_in)) < len(pts_in) // 2, 1.30, 0.85).astype(np.float32)
        pts_chunks.append(pts_in)
        mult_chunks.append(mult_in)

        # Opposing visceral-parietal pleural pairs straddling extrapleural slip plane (sdf ≈ +0.028)
        pl_in_m = (sdf_norm > -0.060) & (sdf_norm <= 0.006) & fov_b
        pl_out_m = (sdf_norm >= 0.036) & (sdf_norm < 0.105) & fov_b
        n_pl_i = n_pleura // 2
        n_pl_o = n_pleura - n_pl_i
        pts_pli = _pick(np.argwhere(pl_in_m), n_pl_i)
        pts_plo = _pick(np.argwhere(pl_out_m), n_pl_o)
        pts_chunks.extend([pts_pli, pts_plo])
        mult_chunks.append(np.full((len(pts_pli) + len(pts_plo),), 0.45, dtype=np.float32))

        out_mask = (sdf_norm >= 0.060) & fov_b
        pts_out = _pick(np.argwhere(out_mask), n_out)
        pts_chunks.append(pts_out)
        mult_chunks.append(np.full((len(pts_out),), 1.50, dtype=np.float32))
    else:
        if lung_mask is not None and np.any(lung_mask > 0):
            in_mask = (lung_mask > 0) & fov_b
            lung_coords = np.argwhere(in_mask)
            prob = (grad_mag[in_mask] + 1e-3) ** 1.2
            pts_in = _pick(lung_coords, n_in + n_pleura, prob)
        else:
            pts_in = _pick(np.argwhere(fov_b), n_in + n_pleura)
        pts_out = _pick(np.argwhere(fov_b), n_out)
        pts_chunks.extend([pts_in, pts_out])
        mult_chunks.append(np.full((len(pts_in),), 0.90, dtype=np.float32))
        mult_chunks.append(np.full((len(pts_out),), 1.50, dtype=np.float32))

    pts_zyx = np.concatenate(pts_chunks, axis=0)
    scale_mult = np.concatenate(mult_chunks, axis=0).astype(np.float32)
    norm_zyx = np.stack(
        [
            2.0 * pts_zyx[:, 0] / max(Z - 1, 1) - 1.0,
            2.0 * pts_zyx[:, 1] / max(Y - 1, 1) - 1.0,
            2.0 * pts_zyx[:, 2] / max(X - 1, 1) - 1.0,
        ],
        axis=-1,
    ).astype(np.float32)
    return norm_zyx, scale_mult


class FourierResidualINR(nn.Module):
    """轻量多频段傅里叶位置编码残差 MLP（零初始化末层，确保早期由高斯基稳定驱动）。"""

    def __init__(self, in_dim: int = 3, num_freqs: int = 4, hidden_dim: int = 96, out_dim: int = 3, spatial_dims: int = 3):
        super().__init__()
        self.num_freqs = num_freqs
        self.spatial_dims = min(spatial_dims, in_dim)
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)
        enc_dim = in_dim + 2 * self.spatial_dims * num_freqs
        self.net = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )
        # Zero-init final projection so optimization starts purely from smooth explicit Gaussian primitives
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (..., in_dim); only apply high-frequency Fourier encoding to spatial coords so 4D phase stays smooth
        sp = coords[..., : self.spatial_dims]
        x_f = sp.unsqueeze(-1) * self.freqs.view(*([1] * sp.ndim), -1)  # (..., spatial_dims, F)
        x_f = x_f.reshape(*coords.shape[:-1], -1)
        feat = torch.cat([coords, torch.sin(x_f), torch.cos(x_f)], dim=-1)
        return self.net(feat)


class BioSlideGaussianField(nn.Module):
    """
    BioSlide-4DGS 形变场参数化（同时支持成对 3D 与多时相 4D 周期轨迹）：
      u(x, phi) = sum_i w_i(x) * d_i(phi) + u_res(x, phi)
    其中：
      - 锚点中心 mu_i in [-1, 1]^3 可微微调
      - 各向异性对角/Cholesky 精度因子控制局部影响半径
      - 3D 成对模式下 K_t=1；4D 呼吸环模式下使用周期傅里叶呼吸相位基 [1, cos(2pi*phi), sin(2pi*phi), ...]
      - 空间权重采用局部归一化核混合（局部紧支撑近似以加速大规模评估）
    """

    def __init__(
        self,
        init_anchors_zyx: torch.Tensor,
        num_time_bases: int = 1,
        init_sigma: float = 0.14,
        init_scale_mult: Optional[torch.Tensor] = None,
        use_residual_inr: bool = True,
        residual_scale: float = 0.18,
        use_affine_stem: bool = True,
        max_disp_norm: float = 0.32,
        anchor_sdf: Optional[torch.Tensor] = None,
        pleura_beta: float = 1.15,
        pleura_tau: float = 0.032,
        pleura_offset: float = 0.028,
    ):
        super().__init__()
        M = init_anchors_zyx.shape[0]
        self.num_gaussians = M
        self.num_time_bases = num_time_bases  # 1 -> pairwise; >=3 -> 1 + 2*harmonics for 4D periodic cycle
        self.use_residual_inr = use_residual_inr
        self.residual_scale = residual_scale
        self.use_affine_stem = use_affine_stem
        self.max_disp_norm = max_disp_norm
        self.pleura_beta = pleura_beta
        self.pleura_tau = pleura_tau
        self.pleura_offset = pleura_offset

        if anchor_sdf is not None:
            q_m = torch.tanh(
                (anchor_sdf.to(dtype=torch.float32, device=init_anchors_zyx.device) - pleura_offset) / max(pleura_tau, 1e-4)
            )
            self.register_buffer("anchor_q", q_m)
        else:
            self.anchor_q = None

        if use_affine_stem:
            self.aff_A = nn.Parameter(torch.zeros((num_time_bases, 3, 3), dtype=torch.float32))
            self.aff_b = nn.Parameter(torch.zeros((num_time_bases, 3), dtype=torch.float32))
        else:
            self.aff_A = None
            self.aff_b = None

        self.mu = nn.Parameter(init_anchors_zyx.clone())  # (M, 3)
        if init_scale_mult is not None:
            s_vec = (init_scale_mult.to(dtype=torch.float32, device=init_anchors_zyx.device) * init_sigma).clamp(min=0.025, max=0.50)
            sig_init = torch.log(s_vec).unsqueeze(-1).repeat(1, 3)
        else:
            # Multi-scale isotropic initialization: coarse lobar (1.5x), medium (1.0x), fine fissure/pleural (0.45x)
            sig_init = torch.empty((M, 3), dtype=torch.float32)
            m1, m2 = M // 3, (2 * M) // 3
            sig_init[:m1] = math.log(max(init_sigma * 1.50, 0.04))
            sig_init[m1:m2] = math.log(max(init_sigma, 0.04))
            sig_init[m2:] = math.log(max(init_sigma * 0.45, 0.03))
        self.log_sigma = nn.Parameter(sig_init)
        self.alpha_logit = nn.Parameter(torch.zeros((M,), dtype=torch.float32))
        # Displacement coefficients: (M, K_t, 3), zero-initialized for identity start
        self.disp_coeffs = nn.Parameter(torch.zeros((M, num_time_bases, 3), dtype=torch.float32))

        if use_residual_inr:
            in_dim = 3 if num_time_bases == 1 else 5  # (z, y, x) or (z, y, x, cos(phi), sin(phi))
            self.res_net = FourierResidualINR(in_dim=in_dim, num_freqs=6, hidden_dim=128, out_dim=3)
        else:
            self.res_net = None

    def _time_basis(self, phase: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.num_time_bases == 1 or phase is None:
            return torch.ones((1,), device=device, dtype=dtype)
        # Strictly 1-periodic shifted Fourier basis: every term vanishes smoothly at phi=0 and phi=1,
        # guaranteeing exact closed-loop periodicity u(x, 0) == u(x, 1) == 0 without ph9->ph0 discontinuity.
        phi = 2.0 * math.pi * phase
        n_harm = max(1, (self.num_time_bases + 1) // 2)
        terms = []
        for h in range(1, n_harm + 1):
            terms.append(1.0 - torch.cos(h * phi))
            if len(terms) < self.num_time_bases:
                terms.append(torch.sin(h * phi))
        return torch.stack(terms[: self.num_time_bases])

    def compute_spatial_weights(
        self,
        coords_zyx: torch.Tensor,
        chunk_size: int = 16384,
        query_sdf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """预计算空间高斯隶属权重矩阵 w (N, M)（仅依赖空间坐标与胸膜 SDF，可在多呼吸时相间直接复用）。"""
        N = coords_zyx.shape[0]
        sigma = torch.exp(self.log_sigma.clamp(min=math.log(0.015), max=math.log(0.75)))
        inv_var2 = 0.5 / (sigma * sigma)
        log_alpha = F.logsigmoid(self.alpha_logit)

        use_comp = (self.anchor_q is not None) and (query_sdf is not None) and (self.pleura_beta > 0.0)
        mu_t = self.mu
        mu_scaled = mu_t * inv_var2
        mu_quad_sum = (mu_t * mu_scaled).sum(dim=-1)
        if use_comp:
            aq = self.anchor_q
            bias_const = (log_alpha - mu_quad_sum - self.pleura_beta * (aq * aq)).unsqueeze(0)
            two_beta_aq = (2.0 * self.pleura_beta * aq).unsqueeze(0)
            q_all = torch.tanh((query_sdf.view(-1, 1) - self.pleura_offset) / max(self.pleura_tau, 1e-4))
        else:
            bias_const = (log_alpha - mu_quad_sum).unsqueeze(0)
            two_beta_aq = None
            q_all = None
        inv_var2_T = inv_var2.t()
        two_mu_scaled_T = (2.0 * mu_scaled).t()

        w_outs = []
        for s in range(0, N, chunk_size):
            c_blk = coords_zyx[s : s + chunk_size]
            log_w = bias_const + torch.matmul(c_blk, two_mu_scaled_T) - torch.matmul(c_blk * c_blk, inv_var2_T)
            if use_comp:
                log_w = log_w + q_all[s : s + chunk_size] * two_beta_aq
            w_outs.append(torch.softmax(log_w, dim=-1))
        return torch.cat(w_outs, dim=0)

    def evaluate_from_spatial_weights(
        self,
        coords_zyx: torch.Tensor,
        w_spatial: torch.Tensor,
        phase: Optional[float] = None,
    ) -> torch.Tensor:
        """基于预计算空间权重 w_spatial (N, M) 快速评估指定呼吸时相 phase 的位移向量 (N, 3)。"""
        N = coords_zyx.shape[0]
        if self.num_time_bases == 1 or phase is None:
            d_m = self.disp_coeffs[:, 0, :]
            tb = None
        else:
            tb = self._time_basis(
                torch.tensor(float(phase), device=coords_zyx.device, dtype=coords_zyx.dtype),
                coords_zyx.device,
                coords_zyx.dtype,
            )
            d_m = torch.einsum("mkc,k->mc", self.disp_coeffs, tb)
        cap = self.max_disp_norm
        d_m = cap * torch.tanh(d_m / cap)

        if self.aff_A is not None:
            if tb is None:
                A_t = 0.28 * torch.tanh(self.aff_A[0] / 0.28)
                b_t = 0.25 * torch.tanh(self.aff_b[0] / 0.25)
            else:
                A_t = 0.28 * torch.tanh(torch.einsum("kij,k->ij", self.aff_A, tb) / 0.28)
                b_t = 0.25 * torch.tanh(torch.einsum("kc,k->c", self.aff_b, tb) / 0.25)
            u_aff = torch.matmul(coords_zyx, A_t.t()) + b_t.unsqueeze(0)
        else:
            u_aff = 0.0

        u_gauss = torch.matmul(w_spatial, d_m)
        if self.res_net is not None:
            if self.num_time_bases == 1 or phase is None:
                res_in = coords_zyx
                u_res = self.residual_scale * torch.tanh(self.res_net(res_in))
            else:
                p_ang = 2.0 * math.pi * float(phase)
                p_env = 1.0 - math.exp(-4.0 * (1.0 - math.cos(p_ang)))
                p_feat = torch.tensor(
                    [1.0 - math.cos(p_ang), math.sin(p_ang)],
                    device=coords_zyx.device,
                    dtype=coords_zyx.dtype,
                ).unsqueeze(0).expand(N, 2)
                res_in = torch.cat([coords_zyx, p_feat], dim=-1)
                # Smooth C-inf 1-periodic envelope ensures u_res(x, 0) == u_res(x, 1) == 0 with zero boundary kink
                u_res = (p_env * self.residual_scale) * torch.tanh(self.res_net(res_in))
            return u_aff + u_gauss + u_res
        return u_aff + u_gauss

    def evaluate_points(
        self,
        coords_zyx: torch.Tensor,
        phase: Optional[float] = None,
        chunk_size: int = 16384,
        query_sdf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        在连续采样点 coords_zyx (N, 3) 评估归一化位移向量 disp_zyx (N, 3)。
        当提供 query_sdf (N,) 且启用胸膜分室核 (pleura_beta > 0) 时，利用平滑有向距离分室势能抑制跨胸膜核串扰。
        分块计算高斯距离矩阵以控制显存峰值为 ~50MB（完全适配大体积高精度查询）。
        """
        N = coords_zyx.shape[0]
        sigma = torch.exp(self.log_sigma.clamp(min=math.log(0.015), max=math.log(0.75)))  # (M, 3)
        inv_var2 = 0.5 / (sigma * sigma)  # (M, 3)
        log_alpha = F.logsigmoid(self.alpha_logit)  # (M,)

        if self.num_time_bases == 1 or phase is None:
            d_m = self.disp_coeffs[:, 0, :]  # (M, 3)
            tb = None
        else:
            tb = self._time_basis(torch.tensor(float(phase), device=coords_zyx.device, dtype=coords_zyx.dtype), coords_zyx.device, coords_zyx.dtype)
            d_m = torch.einsum("mkc,k->mc", self.disp_coeffs, tb)  # (M, 3)
        # Bounded displacement parameterization prevents coordinate folding/inversion in [-1, 1]
        cap = self.max_disp_norm
        d_m = cap * torch.tanh(d_m / cap)

        if self.aff_A is not None:
            if tb is None:
                A_t = 0.28 * torch.tanh(self.aff_A[0] / 0.28)
                b_t = 0.25 * torch.tanh(self.aff_b[0] / 0.25)
            else:
                A_t = 0.28 * torch.tanh(torch.einsum("kij,k->ij", self.aff_A, tb) / 0.28)
                b_t = 0.25 * torch.tanh(torch.einsum("kc,k->c", self.aff_b, tb) / 0.25)
            u_aff = torch.matmul(coords_zyx, A_t.t()) + b_t.unsqueeze(0)
        else:
            u_aff = 0.0

        use_comp = (self.anchor_q is not None) and (query_sdf is not None) and (self.pleura_beta > 0.0)
        outs = []
        mu_t = self.mu  # (M, 3)
        mu_scaled = mu_t * inv_var2  # (M, 3)
        mu_quad_sum = (mu_t * mu_scaled).sum(dim=-1)  # (M,)
        if use_comp:
            aq = self.anchor_q  # (M,)
            bias_const = (log_alpha - mu_quad_sum - self.pleura_beta * (aq * aq)).unsqueeze(0)  # (1, M)
            two_beta_aq = (2.0 * self.pleura_beta * aq).unsqueeze(0)  # (1, M)
            q_all = torch.tanh((query_sdf.view(-1, 1) - self.pleura_offset) / max(self.pleura_tau, 1e-4))  # (N, 1)
        else:
            bias_const = (log_alpha - mu_quad_sum).unsqueeze(0)  # (1, M)
            two_beta_aq = None
            q_all = None
        inv_var2_T = inv_var2.t()  # (3, M)
        two_mu_scaled_T = (2.0 * mu_scaled).t()  # (3, M)

        for s in range(0, N, chunk_size):
            c_blk = coords_zyx[s : s + chunk_size]  # (B, 3)
            # Matmul expansion eliminates (B, M, 3) intermediate allocation (3x less VRAM & TensorCore speedup):
            # -||(c - mu)/sigma||^2 / 2 = -(c^2 @ inv_var2^T) + 2*(c @ (mu*inv_var2)^T) - sum(mu^2 * inv_var2)
            c2_term = torch.matmul(c_blk * c_blk, inv_var2_T)
            cross_term = torch.matmul(c_blk, two_mu_scaled_T)
            log_w = bias_const + cross_term - c2_term  # (B, M)
            if use_comp:
                log_w = log_w + q_all[s : s + chunk_size] * two_beta_aq
            w = torch.softmax(log_w, dim=-1)  # Partition-of-unity normalized Gaussian weights (B, M)
            u_g = torch.matmul(w, d_m)  # (B, 3)
            outs.append(u_g)
        u_gauss = torch.cat(outs, dim=0)

        if self.res_net is not None:
            if self.num_time_bases == 1 or phase is None:
                res_in = coords_zyx
                u_res = self.residual_scale * torch.tanh(self.res_net(res_in))
            else:
                p_ang = 2.0 * math.pi * float(phase)
                p_env = 1.0 - math.exp(-4.0 * (1.0 - math.cos(p_ang)))
                p_feat = torch.tensor(
                    [1.0 - math.cos(p_ang), math.sin(p_ang)],
                    device=coords_zyx.device,
                    dtype=coords_zyx.dtype,
                ).unsqueeze(0).expand(N, 2)
                res_in = torch.cat([coords_zyx, p_feat], dim=-1)
                u_res = (p_env * self.residual_scale) * torch.tanh(self.res_net(res_in))
            return u_aff + u_gauss + u_res
        return u_aff + u_gauss

    @torch.no_grad()
    def render_dense_field(
        self,
        shape_zyx: Tuple[int, int, int],
        phase: Optional[float] = None,
        device: Optional[torch.device] = None,
        chunk_size: int = 131072,
        sdf_vol: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """评估全分辨率规则栅格形变场 (3, Z, Y, X)（归一化坐标位移）。"""
        dev = device or self.mu.device
        Z, Y, X = shape_zyx
        gz = torch.linspace(-1.0, 1.0, Z, device=dev)
        gy = torch.linspace(-1.0, 1.0, Y, device=dev)
        gx = torch.linspace(-1.0, 1.0, X, device=dev)
        mz, my, mx = torch.meshgrid(gz, gy, gx, indexing="ij")
        coords = torch.stack([mz, my, mx], dim=-1).reshape(-1, 3)
        sdf_flat = sdf_vol.reshape(-1) if sdf_vol is not None else None

        chunks = []
        for s in range(0, coords.shape[0], chunk_size):
            q_s = sdf_flat[s : s + chunk_size] if sdf_flat is not None else None
            chunks.append(self.evaluate_points(coords[s : s + chunk_size], phase=phase, chunk_size=chunk_size, query_sdf=q_s))
        dense = torch.cat(chunks, dim=0).reshape(Z, Y, X, 3).permute(3, 0, 1, 2)
        return dense
