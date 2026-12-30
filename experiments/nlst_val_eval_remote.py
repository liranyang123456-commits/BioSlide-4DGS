"""External zero-shot validation on Learn2Reg NLST-val (NLST_0101..0110, 10 patients, 21,349 keypoints).

No method is trained or tuned on NLST-val; every solver runs with its fixed published / LungCT configuration:
  - Identity
  - convexAdam_raw   : official L2R2021 lung config (lambda=0.65, grid_sp=4, disp_hw=6, niter=50, smooth=3)
  - convexAdam_mask  : same config with dual-GT* fixed & moving lung masks (masksTr)
  - GaussianDIR      : unmodified official worker (2000 steps, K=20, global NCC, TV=8.0, fixed lung mask)
  - BioSlide_4DGS    : exact register_lungct_validated (fixed lung mask ONLY; NO moving GT mask; seed=42)

Also supports NLST_STAGE in {all, ca, gdir, bioslide, ug} so each stage can run under its own VRAM guard.
Checkpoints after every case to /path/to/bioslide_workspace/results_official/nlst_val_benchmark.json.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/src")
sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
from baselines_m2 import _ensure_repo_paths  # noqa: E402
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import extract_unsupervised_lung_mask_ct, load_nifti_zyx, normalize_ct  # noqa: E402

STAGE = os.environ.get("NLST_STAGE", "all")
SMOKE = os.environ.get("NLST_SMOKE", "0") == "1"
NLST_ROOT = Path("/path/to/bioslide_workspace/data/nlst/NLST")
RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)
OUT = RES / ("nlst_val_benchmark_smoke.json" if SMOKE else "nlst_val_benchmark.json")
GDIR_REPO = Path("/path/to/bioslide_workspace/repos/GaussianDIR")
GDIR_WORKER = "/path/to/bioslide_workspace/tools_official/gaussiandir_official_worker.py"
CA_CFG = dict(lambda_weight=0.65, grid_sp=4, disp_hw=6, selected_niter=50, selected_smooth=3)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_case(idx):
    cid = f"NLST_{idx:04d}"
    f_v, sp, f_af = load_nifti_zyx(NLST_ROOT / "imagesTr" / f"{cid}_0000.nii.gz")
    m_v, _, m_af = load_nifti_zyx(NLST_ROOT / "imagesTr" / f"{cid}_0001.nii.gz")
    f_m, _, _ = load_nifti_zyx(NLST_ROOT / "masksTr" / f"{cid}_0000.nii.gz")
    m_m, _, _ = load_nifti_zyx(NLST_ROOT / "masksTr" / f"{cid}_0001.nii.gz")
    f_m = (f_m > 0.5).astype(np.float32)
    m_m = (m_m > 0.5).astype(np.float32)
    kp_f = np.loadtxt(str(NLST_ROOT / "keypointsTr" / f"{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
    kp_m = np.loadtxt(str(NLST_ROOT / "keypointsTr" / f"{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
    return cid, f_v, m_v, sp, f_af, m_af, f_m, m_m, kp_f, kp_m


def eval_case(f_m, m_m, kp_f, kp_m, sp, d, rt, vram=0.0):
    Z, Y, X = f_m.shape
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    vz = np.where(f_m > 0)[0]
    z0, z1 = int(vz.min()), int(vz.max())
    roi_c = extract_costophrenic_roi_mask(f_m)
    t_kp = compute_tre_mm(kp_f, kp_m, d, sp)
    sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
    wm = (map_coordinates(m_m, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
    vd = compute_dice(wm[z0:z1 + 1], f_m[z0:z1 + 1])
    rs = compute_surface_distances_mm(wm, f_m, sp, roi_mask=roi_c)
    rg = compute_regularity_metrics(d, sp, lung_mask=f_m)
    return {
        "runtime_s": float(rt),
        "peak_vram_GB": float(vram),
        "TRE_kp_mm": t_kp["TRE_mean_mm"],
        "TRE_kp_median_mm": t_kp["TRE_median_mm"],
        "TRE_kp_p90_mm": t_kp["TRE_p90_mm"],
        "ValidZ_Dice": float(vd),
        "ROI_ASD_mm": float(rs["ASD_mm"]),
        "ROI_HD95_mm": float(rs["HD95_mm"]),
        **rg,
    }


def run_convexadam(f_v, m_v, sp, f_af, m_af, f_m=None, m_m=None, use_mask=False):
    _ensure_repo_paths()
    from convexAdam.convex_adam_MIND import convex_adam_pt
    f_xyz = np.transpose(f_v, (2, 1, 0)).astype(np.float32)
    m_xyz = np.transpose(m_v, (2, 1, 0)).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix="ca_nlst_") as td:
        pf = pm = None
        if use_mask:
            pf, pm = os.path.join(td, "f.nii.gz"), os.path.join(td, "m.nii.gz")
            nib.save(nib.Nifti1Image(np.transpose((f_m > 0.5).astype(np.float32), (2, 1, 0)), f_af), pf)
            nib.save(nib.Nifti1Image(np.transpose((m_m > 0.5).astype(np.float32), (2, 1, 0)), m_af), pm)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        d = convex_adam_pt(
            img_fixed=torch.from_numpy(f_xyz), img_moving=torch.from_numpy(m_xyz),
            mind_r=1, mind_d=2, grid_sp_adam=2, ic=True,
            use_mask=use_mask, path_fixed_mask=pf, path_moving_mask=pm, **CA_CFG
        )
        torch.cuda.synchronize()
        dt, vr = time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3
    disp = np.stack([
        d[..., 2].transpose(2, 1, 0) * sp[0],
        d[..., 1].transpose(2, 1, 0) * sp[1],
        d[..., 0].transpose(2, 1, 0) * sp[2],
    ], 0).astype(np.float32)
    return disp, dt, vr


def run_gdir(f_v, m_v, sp, f_m):
    fn, _ = normalize_ct(f_v, extrapolate_fov=True)
    mn, _ = normalize_ct(m_v, extrapolate_fov=True)
    with tempfile.TemporaryDirectory(prefix="gdir_nlst_") as td:
        np.save(f"{td}/f.npy", fn.astype(np.float32))
        np.save(f"{td}/m.npy", mn.astype(np.float32))
        np.save(f"{td}/mask.npy", (f_m > 0.5).astype(np.float32))
        np.save(f"{td}/spacing_zyx.npy", np.asarray(sp, np.float64))
        r = subprocess.run([sys.executable, GDIR_WORKER, td], cwd=str(GDIR_REPO), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("GaussianDIR failed:\n" + r.stdout[-1500:] + r.stderr[-2500:])
        u = np.load(f"{td}/u_vox_zyx.npy")
        t = open(f"{td}/time.txt").read().split()
    d = (u * np.asarray(sp, np.float32).reshape(3, 1, 1, 1)).astype(np.float32)
    return d, float(t[0]), float(t[2])


def summarize_all(per_case):
    methods = sorted({m for c in per_case.values() for m in c})
    out = {}
    for m in methods:
        cs = [c for c in per_case if m in per_case[c]]
        if not cs:
            continue
        keys = [k for k, v in per_case[cs[0]][m].items() if isinstance(v, (int, float))]
        out[m] = {"n_cases": len(cs)}
        for k in keys:
            vals = [float(per_case[c][m][k]) for c in cs]
            out[m][k + "_mean"] = float(np.mean(vals))
            out[m][k + "_std"] = float(np.std(vals))
    return out


def main():
    data = json.loads(OUT.read_text()) if OUT.exists() else {
        "protocol": {"convexAdam_cfg": CA_CFG, "dataset": "Learn2Reg NLST-val (0101..0110)", "moving_gt_note": "Only convexAdam_mask uses moving masksTr; BioSlide-4DGS uses fixed masksTr only."},
        "per_case": {}, "summary": {}, "summary_ex0106": {},
    }
    per = data["per_case"]
    idxs = [101] if SMOKE else list(range(101, 111))
    for idx in idxs:
        cid, f_v, m_v, sp, f_af, m_af, f_m, m_m, kp_f, kp_m = load_case(idx)
        cur = per.get(cid, {})
        if "Identity" not in cur:
            Z, Y, X = f_m.shape
            cur["Identity"] = eval_case(f_m, m_m, kp_f, kp_m, sp, np.zeros((3, Z, Y, X), np.float32), 0.0, 0.0)
            per[cid] = cur
            log(f"{cid} [Identity] kp={cur['Identity']['TRE_kp_mm']:.3f} med={cur['Identity']['TRE_kp_median_mm']:.2f} Dice={cur['Identity']['ValidZ_Dice']:.4f}")

        if STAGE in ("all", "ca"):
            for nm, um in (("convexAdam_raw", False), ("convexAdam_mask", True)):
                if nm in cur:
                    continue
                d, rt, vr = run_convexadam(f_v, m_v, sp, f_af, m_af, f_m, m_m, use_mask=um)
                cur[nm] = eval_case(f_m, m_m, kp_f, kp_m, sp, d, rt, vr)
                log(f"{cid} [{nm}] kp={cur[nm]['TRE_kp_mm']:.3f} med={cur[nm]['TRE_kp_median_mm']:.2f} Dice={cur[nm]['ValidZ_Dice']:.4f} NDV={cur[nm]['NDV_pct']:.4f} minJ={cur[nm]['min_detJ']:.3f} VRAM={vr:.2f}G {rt:.1f}s")
                del d; torch.cuda.empty_cache()

        if STAGE in ("all", "gdir") and "GaussianDIR" not in cur:
            d, rt, vr = run_gdir(f_v, m_v, sp, f_m)
            cur["GaussianDIR"] = eval_case(f_m, m_m, kp_f, kp_m, sp, d, rt, vr)
            log(f"{cid} [GaussianDIR] kp={cur['GaussianDIR']['TRE_kp_mm']:.3f} med={cur['GaussianDIR']['TRE_kp_median_mm']:.2f} Dice={cur['GaussianDIR']['ValidZ_Dice']:.4f} NDV={cur['GaussianDIR']['NDV_pct']:.4f} minJ={cur['GaussianDIR']['min_detJ']:.3f} VRAM={vr:.2f}G {rt:.1f}s")
            del d; torch.cuda.empty_cache()

        if STAGE in ("all", "bioslide") and "BioSlide_4DGS_Full" not in cur:
            if os.environ.get("NLST_LOWVRAM", "0") == "1":
                from bioslide_lungct_lowvram import register_lungct_validated_lowvram as _reg_fn
            else:
                from lungct_solver import register_lungct_validated as _reg_fn
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            d, st = _reg_fn(f_v, m_v, sp, f_m, seed=42)
            torch.cuda.synchronize()
            vr = torch.cuda.max_memory_allocated() / 1024 ** 3
            cur["BioSlide_4DGS_Full"] = eval_case(f_m, m_m, kp_f, kp_m, sp, d, st["runtime_s"], vr)
            log(f"{cid} [BioSlide_4DGS] kp={cur['BioSlide_4DGS_Full']['TRE_kp_mm']:.3f} med={cur['BioSlide_4DGS_Full']['TRE_kp_median_mm']:.2f} Dice={cur['BioSlide_4DGS_Full']['ValidZ_Dice']:.4f} NDV={cur['BioSlide_4DGS_Full']['NDV_pct']:.4f} minJ={cur['BioSlide_4DGS_Full']['min_detJ']:.3f} VRAM={vr:.2f}G {st['runtime_s']:.1f}s")
            del d; torch.cuda.empty_cache()

        per[cid] = cur
        data["summary"] = summarize_all(per)
        data["summary_ex0106"] = summarize_all({k: v for k, v in per.items() if k != "NLST_0106"})
        OUT.write_text(json.dumps(data, indent=2))
    log("[DONE]", str(OUT), "stage=" + STAGE)


if __name__ == "__main__":
    main()
