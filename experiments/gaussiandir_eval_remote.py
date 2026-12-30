"""GaussianDIR (official code, default configuration) on the LungCT and ThoraxCBCT evaluation cases of the
BioSlide-4DGS CMPB revision. Same inputs, masks and metric code as the other optimisation-based baseline (IDIR)
in official_baselines_remote.py. Writes ONLY /path/to/bioslide_workspace/results_official/gaussiandir_official.json.
Env: GDIR_SMOKE=1 -> one LungCT case with 50 steps.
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
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import extract_body_and_lung_masks, load_nifti_zyx, normalize_ct  # noqa: E402

SMOKE = os.environ.get("GDIR_SMOKE", "0") == "1"
REPO = Path("/path/to/bioslide_workspace/repos/GaussianDIR")
WORKER = "/path/to/bioslide_workspace/tools_official/gaussiandir_official_worker.py"
RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_gdir(f_v, m_v, sp, roi):
    fn, _ = normalize_ct(f_v, extrapolate_fov=True)
    mn, _ = normalize_ct(m_v, extrapolate_fov=True)
    with tempfile.TemporaryDirectory(prefix="gdir_off_") as td:
        np.save(f"{td}/f.npy", fn.astype(np.float32))
        np.save(f"{td}/m.npy", mn.astype(np.float32))
        np.save(f"{td}/mask.npy", (roi > 0.5).astype(np.float32))
        np.save(f"{td}/spacing_zyx.npy", np.asarray(sp, np.float64))
        env = dict(os.environ)
        if SMOKE:
            env["GDIR_STEPS"] = "50"
        r = subprocess.run([sys.executable, WORKER, td], cwd=str(REPO), capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError("GaussianDIR worker failed:\n" + r.stdout[-2000:] + r.stderr[-4000:])
        u = np.load(f"{td}/u_vox_zyx.npy")
        t = open(f"{td}/time.txt").read().split()
        cfg_used = open(f"{td}/config_used.yaml").read()
    d = (u * np.asarray(sp, np.float32).reshape(3, 1, 1, 1)).astype(np.float32)
    return d, {"runtime_s": float(t[0]), "n_gaussians_final": int(t[1]), "peak_vram_gb": float(t[2])}, cfg_used


def summarize(per_case):
    keys = [k for k, v in next(iter(per_case.values())).items() if isinstance(v, (int, float))]
    return {k + s: float(f([per_case[c][k] for c in per_case])) for k in keys for s, f in (("_mean", np.mean), ("_std", np.std))}


out = {"method": "GaussianDIR (official code MedAPT-group/GaussianDIR@master, default configs/gaussian.yaml)",
       "adaptations": ["pytorch3d.ops.knn_points replaced by exact torch brute-force kNN", "wandb no-op",
                       "in-memory loader; intensities normalised as for IDIR (p1/p99, FOV extrapolation)",
                       "ROI = fixed lung mask (LungCT, as DIR-Lab only_lung) / fixed body-FOV mask (ThoraxCBCT)",
                       "dense field queried at all voxels"],
       "smoke": SMOKE}

# ----------------------------------------------------------------------------- LungCT
raw_train = Path("/path/to/bioslide_workspace/data/lungct/train/training")
gt_root = Path("/path/to/bioslide_workspace/repos/L2R_eval/ground-truth")
lung = {}
for idx in ([1] if SMOKE else [1, 2, 3]):
    cid = f"000{idx}"
    f_v, sp_l, f_af = load_nifti_zyx(gt_root / "imagesTr" / f"LungCT_{cid}_0000.nii.gz")
    m_v, _, m_af = load_nifti_zyx(gt_root / "imagesTr" / f"LungCT_{cid}_0001.nii.gz")
    f_m, _, _ = load_nifti_zyx(gt_root / "masksTr" / f"LungCT_{cid}_0000.nii.gz")
    f_m = (f_m > 0.5).astype(np.float32)
    mm_raw = np.asarray(nib.load(str(raw_train / "lungMasks" / f"case_00{idx}_insp.nii.gz")).get_fdata(), np.float32)[::-1, ::-1, :]
    mm_zyx = np.transpose((mm_raw > 0.5).astype(np.float32), (2, 1, 0)).copy()
    lm_f = np.loadtxt(str(gt_root / "landmarksTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
    lm_m = np.loadtxt(str(gt_root / "landmarksTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
    kp_f = np.loadtxt(str(gt_root / "keypointsTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
    kp_m = np.loadtxt(str(gt_root / "keypointsTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
    Zl, Yl, Xl = f_v.shape
    zz, yy, xx = np.meshgrid(np.arange(Zl), np.arange(Yl), np.arange(Xl), indexing="ij")
    vz = np.where(f_m > 0)[0]
    z0, z1 = int(vz.min()), int(vz.max())
    roi_c = extract_costophrenic_roi_mask(f_m)
    d, st, cfg_used = run_gdir(f_v, m_v, sp_l, f_m)
    t_lm = compute_tre_mm(lm_f, lm_m, d, sp_l)
    t_kp = compute_tre_mm(kp_f, kp_m, d, sp_l)
    sc = np.stack([zz + d[0] / sp_l[0], yy + d[1] / sp_l[1], xx + d[2] / sp_l[2]], 0)
    wm = (map_coordinates(mm_zyx, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
    vd = compute_dice(wm[z0:z1 + 1], f_m[z0:z1 + 1])
    rs = compute_surface_distances_mm(wm, f_m, sp_l, roi_mask=roi_c)
    rg = compute_regularity_metrics(d, sp_l, lung_mask=f_m)
    r = {**st, "TRE_lm_mm": t_lm["TRE_mean_mm"], "TRE_lm_median_mm": t_lm["TRE_median_mm"], "TRE_kp_mm": t_kp["TRE_mean_mm"],
         "ValidZ_Dice": vd, "ROI_ASD_mm": rs["ASD_mm"], "ROI_HD95_mm": rs["HD95_mm"], **rg}
    log(f"LungCT_{cid} [GaussianDIR] lm {r['TRE_lm_mm']:.2f} kp {r['TRE_kp_mm']:.2f} Dice {vd:.4f} NDV {rg['NDV_pct']:.4f} "
        f"SDlogJ {rg['SDlogJ']:.4f} ({st['runtime_s']:.1f}s, {st['n_gaussians_final']} G, {st['peak_vram_gb']:.2f} GB)")
    lung[f"LungCT_{cid}"] = r
out["config_used"] = cfg_used
out["lungct_per_case"] = lung
out["lungct_summary"] = summarize(lung)
(RES / ("gaussiandir_official" + ("_smoke" if SMOKE else "") + ".json")).write_text(json.dumps(out, indent=2))
log("[SAVED] lungct part")

# ----------------------------------------------------------------------------- ThoraxCBCT
if not SMOKE:
    tb = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")
    cb = {}
    for sid, fmod in [(s, m) for s in ("0000", "0001", "0002") for m in ("0001", "0002")]:
        tag = f"ThoraxCBCT_{sid}_{fmod[-2:]}"
        kp_dir = "keypoints01Tr" if fmod == "0001" else "keypoints02Tr"
        f_v, sp_c, f_af = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_{fmod}.nii.gz")
        m_v, _, m_af = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        kp_f = np.loadtxt(str(tb / kp_dir / f"ThoraxCBCT_{sid}_{fmod}.csv"), delimiter=",")[:, ::-1].copy()
        kp_m = np.loadtxt(str(tb / kp_dir / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        fn_c, ff_c = normalize_ct(f_v)
        body_c, _ = extract_body_and_lung_masks(f_v, fn_c, ff_c)
        d, st, _ = run_gdir(f_v, m_v, sp_c, body_c)
        tre = compute_tre_mm(kp_f, kp_m, d, sp_c)
        rg = compute_regularity_metrics(d, sp_c, lung_mask=body_c)
        log(f"{tag} [GaussianDIR] TRE {tre['TRE_mean_mm']:.3f} NDV {rg['NDV_pct']:.4f} SDlogJ {rg['SDlogJ']:.4f} "
            f"({st['runtime_s']:.1f}s, {st['n_gaussians_final']} G)")
        cb[tag] = {**st, **tre, **rg}
    out["cbct_per_pair"] = cb
    out["cbct_summary_6pairs"] = summarize(cb)
    (RES / "gaussiandir_official.json").write_text(json.dumps(out, indent=2))
    log("[SAVED] gaussiandir_official")
log("DONE")
