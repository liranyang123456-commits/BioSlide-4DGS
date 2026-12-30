"""Register one image pair with BioSlide-4DGS, with the settings of the paper.

Command line:
    python bioslide_register.py --fixed F.nii.gz --moving M.nii.gz --out disp.nii.gz
                                [--fixed-mask FM.nii.gz] [--moving-mask MM.nii.gz] [--mode auto|ct|cbct] [--seed 42] [--cbct-refine]
                                [--warped W.nii.gz]

Python:
    from bioslide_register import register
    disp_mm, info = register(fixed_zyx, moving_zyx, spacing_zyx, fixed_mask=None, moving_mask=None, mode="auto", seed=42)

Modes
    ct    CT to CT of the same breathing cycle (LungCT, NLST, Lung-DIR-QA). The lung mask of the moving image is computed
          automatically (extract_unsupervised_lung_mask_ct, as on LungCT and NLST) unless moving_mask is given; Lung-DIR-QA
          used lung_mask_ct(hole_limit=0.03, in_body=True) of experiments/lung_mask_truncation.py, computed before cropping
          (experiments/ldq_prepare.py). The fixed mask is optional; without it, it is also computed automatically (the
          "automatic masks of both images" setting of the paper). Uses the memory-saving solver (about 5 GB of GPU memory).
    cbct  Planning CT (moving) to a CBCT (fixed), with the learned prior in weights/cbct_prior. The prior was trained on
          ThoraxCBCT training patients 0003-0010 only; images from other scanners or protocols were never tested.
          Default: the prior followed by the final folding correction (the adopted configuration, chosen on the
          development patients 0000-0002). cbct_refine=True (--cbct-refine) adds the Gaussian refinement of the first
          submission, which was less accurate on CBCT.
    auto  cbct if either image has values below -1150 (the CBCT field-of-view border of ThoraxCBCT), as in the solver.

Output
    disp_mm has shape (3, Z, Y, X): the displacement in mm along the array axes (z, y, x) of the fixed image, defined
    at every fixed voxel and pointing to the corresponding position in the moving image (x_moving = x_fixed + u).
    The NIfTI file stores it as (X, Y, Z, 3) with components (u_x, u_y, u_z) in voxel-axis order and the affine of the
    fixed image. Arrays are (Z, Y, X) as returned by load_nifti_zyx, i.e. the transposed NIfTI data array.

A CUDA GPU is required. Check the volume ratio of the two automatic lung masks before trusting a CT result (README).
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src"), str(HERE / "experiments")]
WEIGHTS = HERE / "weights" / "cbct_prior"
CBCT_CLIFF = -1150.0


def _verify(folder: Path) -> None:
    sums = folder / "SHA256SUMS"
    if not sums.exists():
        raise FileNotFoundError(f"{sums} not found")
    for line in sums.read_text().split("\n"):
        if not line.strip():
            continue
        digest, name = line.split()
        p = folder / name
        if not p.exists():
            raise FileNotFoundError(f"weight file {p} missing")
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum of {p} does not match SHA256SUMS")


def load_cbct_prior(device="cuda", folder: Path = WEIGHTS):
    """The dual-scale CBCT prior of the paper (four state dicts; checked against SHA256SUMS)."""
    import torch
    from baselines_m2 import CrossModalMINDPrior3D, CrossModalPyramidPrior3D, DualScaleCrossModalPrior3D
    _verify(folder)
    dev = torch.device(device)

    def net(cls, file, **kw):
        m = cls(**kw).to(dev)
        m.load_state_dict(torch.load(str(folder / file), map_location=dev, weights_only=True))
        return m.eval()

    g = net(CrossModalMINDPrior3D, "cbct_CrossModalMINDPrior3D_v3.pt", in_ch=30)
    p = net(CrossModalPyramidPrior3D, "cbct_CrossModalPyramidPrior3D_v3.pt", in_single_ch=15)
    bg = net(CrossModalMINDPrior3D, "cbct_CrossModalMINDPrior3D.pt", in_ch=28)
    bp = net(CrossModalPyramidPrior3D, "cbct_CrossModalPyramidPrior3D_v2.pt", in_single_ch=14)
    return DualScaleCrossModalPrior3D(g, p, bg, bp).to(dev).eval()


def register(fixed, moving, spacing, fixed_mask=None, moving_mask=None, mode="auto", seed=42, prior=None, cbct_refine=False):
    """Return (disp_mm, info); see the module docstring for conventions."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("BioSlide-4DGS needs a CUDA GPU")
    fixed = np.ascontiguousarray(fixed, np.float32)
    moving = np.ascontiguousarray(moving, np.float32)
    spacing = tuple(float(s) for s in spacing)
    if fixed.shape != moving.shape:
        raise ValueError(f"fixed {fixed.shape} and moving {moving.shape} must be on the same grid (resample first)")
    if mode == "auto":
        mode = "cbct" if min(fixed.min(), moving.min()) < CBCT_CLIFF else "ct"
    t0 = time.time()
    import train_bioslide as TB        # release versions of the solvers, imported before the experiment module
    import lungct_solver  # noqa: F401
    if mode == "ct":
        import bioslide_lungct_lowvram as LV
        auto_fixed = fixed_mask is None
        fm = TB.extract_unsupervised_lung_mask_ct(fixed) if auto_fixed else (np.asarray(fixed_mask) > 0.5).astype(np.float32)
        mm = TB.extract_unsupervised_lung_mask_ct(moving) if moving_mask is None else (np.asarray(moving_mask) > 0.5).astype(np.float32)
        orig = LV.extract_unsupervised_lung_mask_ct
        LV.extract_unsupervised_lung_mask_ct = lambda v, _m=mm: _m.copy()     # the solver computes the moving mask itself
        try:
            d, st = LV.register_lungct_validated_lowvram(fixed, moving, spacing, fm, seed=seed)
        finally:
            LV.extract_unsupervised_lung_mask_ct = orig
        vol = float(np.prod(spacing)) / 1e3
        info = dict(mode="ct", fixed_mask="automatic" if auto_fixed else "given", moving_mask="automatic" if moving_mask is None else "given", lung_ml_fixed=float(fm.sum()) * vol,
                    lung_ml_moving=float(mm.sum()) * vol, lung_volume_ratio=float(mm.sum() / max(fm.sum(), 1.0)))
    elif mode == "cbct":
        prior = prior or load_cbct_prior()
        if fixed_mask is not None or moving_mask is not None:
            print("note: the CBCT branch computes its own masks; the given masks are ignored", file=sys.stderr)
        d, st = TB.register_pair_bioslide(fixed, moving, spacing, fixed_mask=None, num_gaussians=640, steps=180, seed=seed, cbct_prior_net=prior,
                                          prior_polish=not cbct_refine)
        info = dict(mode="cbct", cbct_refine=bool(cbct_refine))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    from metrics_l2r import compute_regularity_metrics
    reg = compute_regularity_metrics(d, spacing, lung_mask=None)
    info.update(seed=seed, runtime_s=float(time.time() - t0), NDV_image_pct=reg["NDV_pct"], min_detJ_image=reg["min_detJ"], SDlogJ_image=reg["SDlogJ"])
    return np.asarray(d, np.float32), info


def warp(moving, disp_mm, spacing, order=1):
    """Moving image resampled on the fixed grid: W(x) = M(x + u(x))."""
    from scipy.ndimage import map_coordinates
    grid = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in moving.shape], indexing="ij")
    coords = [g + disp_mm[i] / float(spacing[i]) for i, g in enumerate(grid)]
    return map_coordinates(moving, coords, order=order, mode="nearest").astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fixed", required=True, type=Path)
    ap.add_argument("--moving", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="displacement field, NIfTI (X, Y, Z, 3) in mm")
    ap.add_argument("--fixed-mask", type=Path, help="lung mask of the fixed image (CT mode only)")
    ap.add_argument("--moving-mask", type=Path, help="lung mask of the moving image (CT mode; default: automatic)")
    ap.add_argument("--mode", default="auto", choices=("auto", "ct", "cbct"))
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--cbct-refine", action="store_true", help="add the Gaussian refinement on CBCT (first-submission setting)")
    ap.add_argument("--warped", type=Path, help="optional: moving image warped to the fixed grid")
    a = ap.parse_args(argv)
    import nibabel as nib
    from train_bioslide import load_nifti_zyx
    f, sp, aff = load_nifti_zyx(a.fixed)
    m, sp_m, _ = load_nifti_zyx(a.moving)
    if not np.allclose(sp, sp_m, atol=1e-3):
        raise SystemExit(f"spacing differs: fixed {sp}, moving {sp_m}; resample the moving image to the fixed grid first")
    fm = load_nifti_zyx(a.fixed_mask)[0] if a.fixed_mask else None
    mmk = load_nifti_zyx(a.moving_mask)[0] if a.moving_mask else None
    d, info = register(f, m, sp, fixed_mask=fm, moving_mask=mmk, mode=a.mode, seed=a.seed, cbct_refine=a.cbct_refine)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.transpose(d[::-1], (3, 2, 1, 0)).copy(), aff), str(a.out))
    if a.warped:
        nib.save(nib.Nifti1Image(np.transpose(warp(m, d, sp), (2, 1, 0)).copy(), aff), str(a.warped))
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()))
    if info["mode"] == "ct" and not 0.6 <= info["lung_volume_ratio"] <= 2.0:
        print("WARNING: the moving/fixed lung volume ratio is outside 0.6-2.0; check the automatic lung masks", file=sys.stderr)
    return info


if __name__ == "__main__":
    main()
