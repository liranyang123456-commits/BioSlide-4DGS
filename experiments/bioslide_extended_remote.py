"""BioSlide-4DGS reproducibility re-run, peak-GPU-memory profiling, and extended 5-breath 4D-CT evaluation.

Writes ONLY new files in /path/to/bioslide_workspace/results_official/ :
  bioslide_repro_lungct.json   re-run of BioSlide-4DGS Full on LungCT_0001..0003 (+ peak VRAM, runtime)
  bioslide_repro_cbct.json     re-run on the 6 ThoraxCBCT pairs (pre-trained prior loaded read-only)
  4dct_multibreath_5breaths.json   Identity / convexAdam 9x (official lung cfg) / BioSlide-3DGS 9x / BioSlide-4DGS
                                   on ALL 5 breaths MP1..MP5 of P112, P107, P113 (MP1 = the original cohort)
No method parameter is changed with respect to the published runs (run_m2_full_experiments.py).
Env: EXT_STAGE in {all, repro_lungct, repro_cbct, 4d}; EXT_SMOKE=1 for a tiny dry run.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from baselines_m2 import _ensure_repo_paths, train_or_load_cbct_prior_disjoint  # noqa: E402
from losses_physics import compute_mindssc_3d  # noqa: E402
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import (  # noqa: E402
    extract_body_and_lung_masks,
    load_nifti_zyx,
    normalize_ct,
    register_4dct_cycle_bioslide,
    register_4dct_pairwise_3dgs_bioslide,
    register_pair_bioslide,
)
from lungct_solver import register_lungct_validated  # noqa: E402

STAGE = os.environ.get("EXT_STAGE", "all")
SMOKE = os.environ.get("EXT_SMOKE", "0") == "1"
RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda")
SUF = "_smoke" if SMOKE else ""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def profiled(fn, *args, **kw):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = fn(*args, **kw)
    torch.cuda.synchronize()
    return out, time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3


# ============================================================================= LungCT reproducibility
if STAGE in ("all", "repro_lungct"):
    log("=== LungCT BioSlide-4DGS reproducibility + VRAM")
    gt = Path("/path/to/bioslide_workspace/repos/L2R_eval/ground-truth")
    raw_train = Path("/path/to/bioslide_workspace/data/lungct/train/training")
    logged = json.loads(Path("/path/to/bioslide_workspace/results/part1_lungct_sota_and_ablations.json").read_text())["per_case"]
    out = {}
    for idx in ([1, 2, 3] if not SMOKE else [1]):
        cid = f"000{idx}"
        f_v, sp, _ = load_nifti_zyx(gt / "imagesTr" / f"LungCT_{cid}_0000.nii.gz")
        m_v, _, _ = load_nifti_zyx(gt / "imagesTr" / f"LungCT_{cid}_0001.nii.gz")
        f_m, _, _ = load_nifti_zyx(gt / "masksTr" / f"LungCT_{cid}_0000.nii.gz")
        f_m = (f_m > 0.5).astype(np.float32)
        mm_raw = np.asarray(nib.load(str(raw_train / "lungMasks" / f"case_00{idx}_insp.nii.gz")).get_fdata(), np.float32)[::-1, ::-1, :]
        mm = np.transpose((mm_raw > 0.5).astype(np.float32), (2, 1, 0)).copy()
        lm_f = np.loadtxt(str(gt / "landmarksTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        lm_m = np.loadtxt(str(gt / "landmarksTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
        kp_f = np.loadtxt(str(gt / "keypointsTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        kp_m = np.loadtxt(str(gt / "keypointsTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
        (d, st), rt, vram = profiled(register_lungct_validated, f_v, m_v, sp, f_m, seed=42)
        Z, Y, X = f_v.shape
        zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
        vz = np.where(f_m > 0)[0]
        sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
        wm = (map_coordinates(mm, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
        rg = compute_regularity_metrics(d, sp, lung_mask=f_m)
        r = {"runtime_s": rt, "peak_vram_GB": vram,
             "TRE_lm_mm": compute_tre_mm(lm_f, lm_m, d, sp)["TRE_mean_mm"],
             "TRE_kp_mm": compute_tre_mm(kp_f, kp_m, d, sp)["TRE_mean_mm"],
             "ValidZ_Dice": compute_dice(wm[vz.min():vz.max() + 1], f_m[vz.min():vz.max() + 1]),
             "ROI_ASD_mm": compute_surface_distances_mm(wm, f_m, sp, roi_mask=extract_costophrenic_roi_mask(f_m))["ASD_mm"], **rg}
        lg = logged[f"LungCT_{cid}"]["BioSlide_4DGS_Full"]
        r["delta_vs_logged"] = {k: r[k] - lg[k] for k in ("TRE_lm_mm", "TRE_kp_mm", "ValidZ_Dice", "ROI_ASD_mm", "NDV_pct", "SDlogJ", "min_detJ")}
        out[f"LungCT_{cid}"] = r
        log(f"LungCT_{cid} lm {r['TRE_lm_mm']:.3f} (logged {lg['TRE_lm_mm']:.3f}) kp {r['TRE_kp_mm']:.3f} "
            f"(logged {lg['TRE_kp_mm']:.3f}) NDV {rg['NDV_pct']:.4f} minJ {rg['min_detJ']:.3f} VRAM {vram:.2f}GB {rt:.1f}s")
        torch.cuda.empty_cache()
    (RES / f"bioslide_repro_lungct{SUF}.json").write_text(json.dumps(out, indent=2))
    log("[SAVED] bioslide_repro_lungct")


# ============================================================================= ThoraxCBCT reproducibility
if STAGE in ("all", "repro_cbct"):
    log("=== ThoraxCBCT BioSlide-4DGS reproducibility + VRAM")
    tb = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")
    logged = json.loads(Path("/path/to/bioslide_workspace/results/part2_thoraxcbct_sota_and_ablations.json").read_text())["per_pair"]
    prior_raw = []
    for sidx in range(3, 11):
        sid = f"{sidx:04d}"
        m_arr, _, _ = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        for mod, kd in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr")):
            fp = tb / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz"
            if fp.exists():
                f_arr, _, _ = load_nifti_zyx(fp)
                kf = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_{mod}.csv"), delimiter=",")[:, ::-1].copy().astype(np.float32)
                km = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy().astype(np.float32)
                prior_raw.append((f_arr, m_arr, kf, km))
    # existing checkpoints are only LOADED (they exist, so nothing is retrained)
    prior = train_or_load_cbct_prior_disjoint(prior_raw, ckpt_path=Path("/path/to/bioslide_workspace/checkpoints/cbct_CrossModalMINDPrior3D_v3.pt"), epochs=75, seed=42)
    del prior_raw
    out = {}
    pairs = [(s, m) for s in ("0000", "0001", "0002") for m in ("0001", "0002")]
    for sid, fmod in (pairs if not SMOKE else pairs[:1]):
        tag = f"ThoraxCBCT_{sid}_{fmod[-2:]}"
        kd = "keypoints01Tr" if fmod == "0001" else "keypoints02Tr"
        f_v, sp, _ = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_{fmod}.nii.gz")
        m_v, _, _ = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        kp_f = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_{fmod}.csv"), delimiter=",")[:, ::-1].copy()
        kp_m = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        fn, ff = normalize_ct(f_v)
        body, _ = extract_body_and_lung_masks(f_v, fn, ff)
        (d, st), rt, vram = profiled(register_pair_bioslide, f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180,
                                     cbct_prior_net=prior, seed=42)
        tre = compute_tre_mm(kp_f, kp_m, d, sp)
        rg = compute_regularity_metrics(d, sp, lung_mask=body)
        r = {"runtime_s": rt, "peak_vram_GB": vram, **tre, **rg}
        lg = logged[tag]["BioSlide_4DGS_Full"]
        r["delta_vs_logged"] = {k: r[k] - lg[k] for k in ("TRE_mean_mm", "TRE_median_mm", "NDV_pct", "SDlogJ", "min_detJ")}
        out[tag] = r
        log(f"{tag} TRE {tre['TRE_mean_mm']:.3f} (logged {lg['TRE_mean_mm']:.3f}) NDV {rg['NDV_pct']:.4f} "
            f"minJ {rg['min_detJ']:.3f} VRAM {vram:.2f}GB {rt:.1f}s")
        torch.cuda.empty_cache()
    (RES / f"bioslide_repro_cbct{SUF}.json").write_text(json.dumps(out, indent=2))
    log("[SAVED] bioslide_repro_cbct")


# ============================================================================= 5-breath 4D-CT
if STAGE in ("all", "4d"):
    _ensure_repo_paths()
    from convexAdam.convex_adam_MIND import convex_adam_pt

    log("=== 4D-CT on all 5 breaths (MP1..MP5) x 3 patients")
    unp = Path("/path/to/bioslide_workspace/data/multibreath_4dct/unpacked")
    CA_CFG = dict(lambda_weight=0.65, grid_sp=4, disp_hw=6, selected_niter=50, selected_smooth=3)

    def load_ds2(p):
        im = sitk.ReadImage(str(p))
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
        acc = [float(np.mean(np.linalg.norm(disps[(k + 1) % 10][:, li] - 2.0 * disps[k][:, li] + disps[(k - 1) % 10][:, li], axis=0)))
               for k in range(10)]
        return {"cycle_runtime_s": rt, "peak_vram_GB": vram, "MultiPhase_Dice": float(np.mean(dices)),
                "PeakInsp_ph5_Dice": float(dices[4]), "ROI_ASD_mm": float(np.nanmean(asds)),
                "MIND_SSD_Lung": float(np.mean(merr)), "Temporal_Accel_mm_ph2": float(np.mean(acc)),
                "NDV_pct": float(np.mean(ndv)), "SDlogJ": float(np.mean(sdl)), "min_detJ": float(np.min(mins))}

    out_path = RES / f"4dct_multibreath_5breaths{SUF}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for pid in (["P112", "P107", "P113"] if not SMOKE else ["P112"]):
        for b in (range(1, 6) if not SMOKE else [1]):
            key = f"{pid}_MP{b}"
            if key in results:
                log(f"skip {key} (done)")
                continue
            files = [unp / pid / f"MP{b}_ph{ph}_masked.mha" for ph in range(10)]
            vols, sp = [], None
            for f in files:
                v, sp = load_ds2(f)
                vols.append(v)
            masks = [lung_mask(v) for v in vols]
            Z, Y, X = vols[0].shape
            res = {"Identity": evaluate(vols, masks, sp, [np.zeros((3, Z, Y, X), np.float32)] * 10, 0.0, 0.0)}
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            ca = [np.zeros((3, Z, Y, X), np.float32)] + [convexadam_pair(vols[0], vols[t], sp) for t in range(1, 10)]
            torch.cuda.synchronize()
            res["convexAdam_9xPairwise"] = evaluate(vols, masks, sp, ca, time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3)
            del ca
            (d3, _), rt, vr = profiled(register_4dct_pairwise_3dgs_bioslide, vols, sp, ref_idx=0, ref_mask=masks[0],
                                       num_gaussians=896, steps=52, seed=42)
            res["BioSlide_3DGS_9xPairwise"] = evaluate(vols, masks, sp, d3, rt, vr)
            del d3
            (d4, _), rt, vr = profiled(register_4dct_cycle_bioslide, vols, sp, ref_idx=0, ref_mask=masks[0],
                                       num_gaussians=896, num_time_bases=6, steps=56, seed=42)
            res["BioSlide_4DGS_JointPeriodic"] = evaluate(vols, masks, sp, d4, rt, vr)
            del d4
            results[key] = res
            out_path.write_text(json.dumps(results, indent=2))  # checkpoint after every cycle
            log(f"{key}: " + " | ".join(f"{m} Dice {r['MultiPhase_Dice']:.4f} Acc {r['Temporal_Accel_mm_ph2']:.3f} "
                                       f"NDV {r['NDV_pct']:.4f}" for m, r in res.items() if m != "Identity"))
            torch.cuda.empty_cache()
    log("[SAVED] 4dct_multibreath_5breaths")

log("DONE")
