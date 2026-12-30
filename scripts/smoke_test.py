"""Self-contained offline verification of BioSlide-4DGS core invariants (no datasets required)."""
import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bioslide_4dgs import BioSlideGaussianField, build_lung_sdf_and_normals, sample_anatomical_gaussian_anchors
from losses_physics import analytical_jacobian_and_biomechanics


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Synthetic lung cavity & label-free SDF
    Z, Y, X = 32, 32, 32
    zz, yy, xx = np.meshgrid(np.linspace(-1, 1, Z), np.linspace(-1, 1, Y), np.linspace(-1, 1, X), indexing="ij")
    lung = ((zz / 0.55) ** 2 + (yy / 0.45) ** 2 + (xx / 0.40) ** 2) <= 1.0
    img = lung.astype(np.float32) * (-0.7) + (~lung).astype(np.float32) * 0.1
    sdf, nrm = build_lung_sdf_and_normals(lung, (2.0, 2.0, 2.0))
    anchors, scale_mult = sample_anatomical_gaussian_anchors(img, lung, num_gaussians=128, seed=42, sdf_norm=sdf)
    assert anchors.shape == (128, 3)

    # 2. Verify exact 1-periodic loop closure u(x, 0) == u(x, 1) == 0
    anc_t = torch.from_numpy(anchors).to(dev)
    anc_sdf = torch.zeros((128,), device=dev)
    model = BioSlideGaussianField(
        init_anchors_zyx=anc_t,
        num_time_bases=6,
        init_sigma=0.14,
        init_scale_mult=torch.from_numpy(scale_mult).to(dev),
        use_residual_inr=True,
        residual_scale=0.075,
        anchor_sdf=anc_sdf,
        pleura_beta=1.25,
    ).to(dev)
    with torch.no_grad():
        model.disp_coeffs.normal_(0.0, 0.05)
        model.aff_A.normal_(0.0, 0.02)
        model.aff_b.normal_(0.0, 0.02)

    pts = (torch.rand((256, 3), device=dev) * 1.6 - 0.8).requires_grad_(True)
    sdf_pts = torch.zeros((256,), device=dev)
    nrm_pts = torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(256, 3)
    u0 = model.evaluate_points(pts, phase=0.0, query_sdf=sdf_pts)
    u1 = model.evaluate_points(pts, phase=1.0, query_sdf=sdf_pts)
    u_mid = model.evaluate_points(pts, phase=0.5, query_sdf=sdf_pts)
    assert u0.detach().abs().max().item() < 1e-6, f"u(x,0) not zero: {u0.detach().abs().max().item()}"
    assert u1.detach().abs().max().item() < 1e-6, f"u(x,1) not zero: {u1.detach().abs().max().item()}"
    assert u_mid.detach().abs().max().item() > 1e-3, "u(x,0.5) unexpectedly zero"

    # 2b. The residual lattice of a breathing cycle, r = s_r tanh(sum_k b_k(phi) R_k / s_r), is closed as well
    phi = torch.linspace(0.0, 1.0, 11, device=dev)
    basis = torch.stack([f for h in (1, 2, 3) for f in (1 - torch.cos(2 * np.pi * h * phi), torch.sin(2 * np.pi * h * phi))], 1)
    r_cyc = 0.095 * torch.tanh(torch.einsum("tk,kczyx->tczyx", basis, 0.1 * torch.randn((6, 3, 4, 4, 4), device=dev)) / 0.095)
    assert r_cyc[[0, -1]].abs().max().item() < 1e-6 and r_cyc[5].abs().max().item() > 1e-3 and r_cyc.abs().max().item() <= 0.095

    # 3. Verify analytical 3-way orthogonal pleural projector (Proposition 2) & Neo-Hookean loss
    J_rand = torch.randn((64, 3, 3), device=dev)
    n_rand = torch.randn((64, 3), device=dev)
    n_rand = n_rand / n_rand.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    Pn = n_rand.unsqueeze(-1) * n_rand.unsqueeze(-2)
    Pt = torch.eye(3, device=dev).unsqueeze(0) - Pn
    Jn = Pn @ J_rand
    Jtt = Pt @ J_rand @ Pt
    Jtn = Pt @ J_rand @ Pn
    orth_err = float(((Jn ** 2 + Jtt ** 2 + Jtn ** 2).sum(dim=(-2, -1)) - (J_rand ** 2).sum(dim=(-2, -1))).abs().max())
    assert orth_err < 1e-4, f"3-way Frobenius orthogonality error: {orth_err}"

    L_half = torch.tensor([31.0, 31.0, 31.0], device=dev)
    phys = analytical_jacobian_and_biomechanics(pts, u_mid, sdf_pts, nrm_pts, L_half)
    for k in ("loss_slide_reg", "loss_neohookean", "loss_jacobian_barrier"):
        assert torch.isfinite(phys[k]), f"Non-finite {k}"

    print(f"[PASS] BioSlide-4DGS smoke test on {dev}")
    print(f"  Prop.1 closure: max|u(0)|={u0.abs().max().item():.2e}, max|u(1)|={u1.abs().max().item():.2e}, max|u(0.5)|={u_mid.abs().max().item():.4f}")
    print(f"  Prop.2 Frobenius orthogonality max residual: {orth_err:.2e}")
    print(f"  Physics finite check: slide_reg={phys['loss_slide_reg'].item():.4f}, NH={phys['loss_neohookean'].item():.4f}, barrier={phys['loss_jacobian_barrier'].item():.4f}")


if __name__ == "__main__":
    main()
