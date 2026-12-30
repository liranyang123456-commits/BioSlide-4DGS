"""Official uniGradICON & multiGradICON evaluation on LungCT, ThoraxCBCT, and Multi-breath 4D-CT (MP1).

Runs inside /path/to/bioslide_workspace/venv_ug/bin/python with official downloaded release weights:
  /path/to/bioslide_workspace/checkpoints_official/ug_weights/unigradicon_Step_2_final.trch
  /path/to/bioslide_workspace/checkpoints_official/ug_weights/multigradicon_Step_2_final.trch

Domain-aligned protocols (matching the official uniGradICON / multiGradICON papers):
  - LungCT: lung-masked inputs (--input_masking). We report BOTH:
      * *_masked_auto : fixed GT mask + BioSlide Stage-I unsupervised moving lung mask (Dice 0.9794 vs GT; NO moving GT)
      * *_masked_GT   : fixed GT mask + Learn2Reg moving GT lung mask (dual-GT*, like convexAdam GT*)
  - ThoraxCBCT: unmasked raw CT/CBCT (official CLI default; note multiGradICON fine-tuning INCLUDED
      L2R-ThoraxCBCT-train [14 patients], so multiGradICON is in-corpus/leaked on ThoraxCBCT!).
  - 4D-CT MP1: lung-masked inputs using automatic lung masks (uniGradICON & multiGradICON).

Checkpoints after every (config, case) so shared-GPU OOM retries never redo completed work.
Writes /path/to/bioslide_workspace/results_official/unigradicon_official.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import itk
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
import unigradicon
from icon_registration import itk_wrapper
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import extract_body_and_lung_masks, extract_unsupervised_lung_mask_ct, load_nifti_zyx, normalize_ct  # noqa: E402

W_DIR = Path("/path/to/bioslide_workspace/checkpoints_official/ug_weights")
RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)
SIX = os.environ.get("SIX") == "1"        # all six patients, with the error at the corrField correspondences
sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
from ct4d_tre import tre4d  # noqa: E402
CUR = {"key": None}
OUT = RES / "unigradicon_official.json"
SEC4 = "4dct_mp1_six" if SIX else "4dct_mp1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _to_itk_mask(arr_zyx, ref_itk):
    im = itk.image_from_array((arr_zyx > 0.5).astype(np.int16))
    im.CopyInformation(ref_itk)
    return im


def phi_to_disp_zyx_mm(phi_ab, fixed_itk, moving_itk, sp_zyx):
    """Convert ITK CompositeTransform (fixed physical -> moving physical) to d_f2m_zyx_mm matching metrics_l2r."""
    arr_ref = np.asarray(fixed_itk)
    Z, Y, X = arr_ref.shape
    flt = itk.TransformToDisplacementFieldFilter[itk.Image[itk.Vector[itk.F, 3], 3], itk.D].New()
    flt.SetTransform(phi_ab)
    flt.SetReferenceImage(fixed_itk)
    flt.UseReferenceImageOn()
    flt.Update()
    disp_phys_xyz = np.asarray(flt.GetOutput(), dtype=np.float32)
    m_dir = np.asarray(moving_itk.GetDirection(), dtype=np.float64).reshape(3, 3)
    m_sp = np.asarray(list(moving_itk.GetSpacing()), dtype=np.float64)
    f_dir = np.asarray(fixed_itk.GetDirection(), dtype=np.float64).reshape(3, 3)
    f_sp = np.asarray(list(fixed_itk.GetSpacing()), dtype=np.float64)
    f_org = np.asarray(list(fixed_itk.GetOrigin()), dtype=np.float64)
    m_org = np.asarray(list(moving_itk.GetOrigin()), dtype=np.float64)
    inv_m = np.linalg.inv(m_dir @ np.diag(m_sp))
    if np.allclose(f_org, m_org, atol=1e-4) and np.allclose(f_dir, m_dir, atol=1e-4) and np.allclose(f_sp, m_sp, atol=1e-4):
        d_idx_xyz = np.einsum("ij,zyxj->zyxi", inv_m, disp_phys_xyz)
    else:
        zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
        idx_f = np.stack([xx, yy, zz], axis=-1).astype(np.float64)
        p_f = f_org + np.einsum("ij,zyxj->zyxi", f_dir @ np.diag(f_sp), idx_f)
        p_m = p_f + disp_phys_xyz
        idx_m = np.einsum("ij,zyxj->zyxi", inv_m, p_m - m_org)
        d_idx_xyz = idx_m - idx_f
    d_vox_zyx = d_idx_xyz[..., [2, 1, 0]].transpose(3, 0, 1, 2)
    return (d_vox_zyx * np.asarray(sp_zyx, dtype=np.float32).reshape(3, 1, 1, 1)).astype(np.float32)


def load_net(name, io_sim):
    sim = unigradicon.make_sim(io_sim)
    if name == "uniGradICON":
        return unigradicon.get_unigradicon(loss_fn=sim, weights_location=str(W_DIR / "unigradicon_Step_2_final.trch"))
    if name == "multiGradICON":
        return unigradicon.get_multigradicon(loss_fn=sim, weights_location=str(W_DIR / "multigradicon_Step_2_final.trch"))
    raise ValueError(name)


def run_pair(net, fixed_itk, moving_itk, sp_zyx, io_steps, fixed_mask_itk=None, moving_mask_itk=None, io_lr=2e-5):
    fp = unigradicon.preprocess(fixed_itk, modality="ct", mask=fixed_mask_itk)
    mp = unigradicon.preprocess(moving_itk, modality="ct", mask=moving_mask_itk)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    phi_ab, _ = itk_wrapper.register_pair(net, mp, fp, finetune_steps=io_steps, learning_rate=io_lr)
    torch.cuda.synchronize()
    rt = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 1024 ** 3
    d = phi_to_disp_zyx_mm(phi_ab, fixed_itk, moving_itk, sp_zyx)
    return d, rt, vram


def summarize(per_case):
    keys = [k for k, v in next(iter(per_case.values())).items() if isinstance(v, (int, float))]
    return {k + s: float(f([per_case[c][k] for c in per_case])) for k in keys for s, f in (("_mean", np.mean), ("_std", np.std))}


def save(data):
    OUT.write_text(json.dumps(data, indent=2))


def main():
    data = json.loads(OUT.read_text()) if OUT.exists() else {
        "complete": False,
        "note": "multiGradICON fine-tuning included L2R-ThoraxCBCT-train (14 patients); treat multiGradICON on ThoraxCBCT as in-corpus/leaked.",
        "lungct_masked_auto": {}, "lungct_masked_GT": {}, "cbct": {}, "4dct_mp1": {},
    }
    all_configs = [
        ("uniGradICON_noIO", "uniGradICON", "lncc", None),
        ("uniGradICON_IO50", "uniGradICON", "lncc", 50),
        ("multiGradICON_noIO", "multiGradICON", "lncc2", None),
        ("multiGradICON_IO50", "multiGradICON", "lncc2", 50),
    ]
    filt = os.environ.get("UG_FILTER", "all").strip()
    if filt == "noIO":
        configs = [c for c in all_configs if c[3] is None]
    elif filt == "IO50":
        configs = [c for c in all_configs if c[3] is not None]
    elif filt in ("all", ""):
        configs = all_configs
    else:
        want = {x.strip() for x in filt.split(",") if x.strip()}
        configs = [c for c in all_configs if c[0] in want]
    gt = Path("/path/to/bioslide_workspace/repos/L2R_eval/ground-truth")
    raw_tr = Path("/path/to/bioslide_workspace/data/lungct/train/training")
    tb = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")
    unp4 = Path("/path/to/bioslide_workspace/data/multibreath_4dct/unpacked")

    for tag, mname, iosim, iosteps in configs:
        need_l_a = len(data["lungct_masked_auto"].get(tag, {}).get("per_case", {})) < 3
        need_l_g = len(data["lungct_masked_GT"].get(tag, {}).get("per_case", {})) < 3
        need_cb = len(data["cbct"].get(tag, {}).get("per_pair", {})) < 6
        need_4d = any(p not in data.setdefault(SEC4, {}).get(tag, {}).get("per_patient", {}) for p in os.environ.get("PIDS", "P112,P107,P113").split(","))
        if not (need_l_a or need_l_g or need_cb or need_4d):
            log(f"skip {tag} (all complete)")
            continue
        log(f"=== Loading {tag} ({mname}, sim={iosim}, io={iosteps}) ===")
        net = load_net(mname, iosim)

        # --- 1) LungCT (official lung-masked protocol: auto-moving AND GT*-moving) ---
        for sec, use_gt_mov in (("lungct_masked_auto", False), ("lungct_masked_GT", True)):
            per = data[sec].get(tag, {}).get("per_case", {})
            for idx in (1, 2, 3):
                cid = f"000{idx}"
                ck = f"LungCT_{cid}"
                if ck in per:
                    continue
                fp = str(gt / "imagesTr" / f"LungCT_{cid}_0000.nii.gz")
                mp = str(gt / "imagesTr" / f"LungCT_{cid}_0001.nii.gz")
                fi, mi = itk.imread(fp), itk.imread(mp)
                f_v, sp_l, _ = load_nifti_zyx(Path(fp))
                m_v, _, _ = load_nifti_zyx(Path(mp))
                f_m, _, _ = load_nifti_zyx(gt / "masksTr" / f"LungCT_{cid}_0000.nii.gz")
                f_m = (f_m > 0.5).astype(np.float32)
                mm_raw = np.asarray(nib.load(str(raw_tr / "lungMasks" / f"case_00{idx}_insp.nii.gz")).get_fdata(), np.float32)[::-1, ::-1, :]
                mm_gt = np.transpose((mm_raw > 0.5).astype(np.float32), (2, 1, 0)).copy()
                mm_in = mm_gt if use_gt_mov else extract_unsupervised_lung_mask_ct(m_v)
                lm_f = np.loadtxt(str(gt / "landmarksTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
                lm_m = np.loadtxt(str(gt / "landmarksTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
                kp_f = np.loadtxt(str(gt / "keypointsTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
                kp_m = np.loadtxt(str(gt / "keypointsTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
                d, rt, vr = run_pair(net, fi, mi, sp_l, iosteps, _to_itk_mask(f_m, fi), _to_itk_mask(mm_in, mi))
                Z, Y, X = f_v.shape
                zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
                vz = np.where(f_m > 0)[0]
                sc = np.stack([zz + d[0] / sp_l[0], yy + d[1] / sp_l[1], xx + d[2] / sp_l[2]], 0)
                wm = (map_coordinates(mm_gt, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
                rs = compute_surface_distances_mm(wm, f_m, sp_l, roi_mask=extract_costophrenic_roi_mask(f_m))
                rg = compute_regularity_metrics(d, sp_l, lung_mask=f_m)
                r = {"runtime_s": rt, "peak_vram_GB": vr,
                     "TRE_lm_mm": compute_tre_mm(lm_f, lm_m, d, sp_l)["TRE_mean_mm"],
                     "TRE_lm_median_mm": compute_tre_mm(lm_f, lm_m, d, sp_l)["TRE_median_mm"],
                     "TRE_kp_mm": compute_tre_mm(kp_f, kp_m, d, sp_l)["TRE_mean_mm"],
                     "ValidZ_Dice": compute_dice(wm[vz.min():vz.max() + 1], f_m[vz.min():vz.max() + 1]),
                     "ROI_ASD_mm": rs["ASD_mm"], "ROI_HD95_mm": rs["HD95_mm"], **rg}
                per[ck] = r
                data[sec][tag] = {"per_case": per, "summary": summarize(per) if len(per) == 3 else {}}
                save(data)
                log(f"{tag} [{sec}] {ck}: lm={r['TRE_lm_mm']:.2f} kp={r['TRE_kp_mm']:.2f} Dice={r['ValidZ_Dice']:.4f} ASD={r['ROI_ASD_mm']:.2f} NDV={rg['NDV_pct']:.4f} SDJ={rg['SDlogJ']:.4f} minJ={rg['min_detJ']:.3f} VRAM={vr:.2f}G {rt:.1f}s")
                torch.cuda.empty_cache()

        # --- 2) ThoraxCBCT (unmasked official CLI) ---
        per_cb = data["cbct"].get(tag, {}).get("per_pair", {})
        for sid, fmod in [(s, m) for s in ("0000", "0001", "0002") for m in ("0001", "0002")]:
            ptag = f"ThoraxCBCT_{sid}_{fmod[-2:]}"
            if ptag in per_cb:
                continue
            kd = "keypoints01Tr" if fmod == "0001" else "keypoints02Tr"
            fp = str(tb / "imagesTr" / f"ThoraxCBCT_{sid}_{fmod}.nii.gz")
            mp = str(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
            fi, mi = itk.imread(fp), itk.imread(mp)
            f_v, sp_c, _ = load_nifti_zyx(Path(fp))
            kp_f = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_{fmod}.csv"), delimiter=",")[:, ::-1].copy()
            kp_m = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
            fn_c, ff_c = normalize_ct(f_v)
            body_c, _ = extract_body_and_lung_masks(f_v, fn_c, ff_c)
            d, rt, vr = run_pair(net, fi, mi, sp_c, iosteps)
            r = {"runtime_s": rt, "peak_vram_GB": vr, **compute_tre_mm(kp_f, kp_m, d, sp_c), **compute_regularity_metrics(d, sp_c, lung_mask=body_c)}
            per_cb[ptag] = r
            data["cbct"][tag] = {"per_pair": per_cb, "summary_6pairs": summarize(per_cb) if len(per_cb) == 6 else {}}
            save(data)
            log(f"{tag} {ptag}: TRE={r['TRE_mean_mm']:.3f} med={r['TRE_median_mm']:.2f} NDV={r['NDV_pct']:.4f} SDJ={r['SDlogJ']:.4f} minJ={r['min_detJ']:.3f} VRAM={vr:.2f}G {rt:.1f}s")
            torch.cuda.empty_cache()

        # --- 3) 4D-CT MP1 (auto lung-masked) ---
        per_4d = data.setdefault(SEC4, {}).get(tag, {}).get("per_patient", {})
        for pid in os.environ.get("PIDS", "P112,P107,P113").split(","):
            if pid in per_4d:
                continue
            files = [unp4 / pid / f"MP1_ph{ph}_masked.mha" for ph in range(10)]
            vols, sp, itks = [], None, []
            for f in files:
                im = sitk.ReadImage(str(f))
                a = sitk.GetArrayFromImage(im).astype(np.float32)
                sx, sy, sz = im.GetSpacing()
                a = 0.25 * (a[:, 0::2, 0::2] + a[:, 1::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 1::2])
                vols.append(a); sp = (float(sz), float(sy) * 2.0, float(sx) * 2.0)
                im_i = itk.image_from_array(a.astype(np.float32)); im_i.SetSpacing((sp[2], sp[1], sp[0]))
                itks.append(im_i)
            masks = [(extract_body_and_lung_masks(v, *normalize_ct(v, extrapolate_fov=False))[1] > 0.5).astype(np.float32) for v in vols]
            Z, Y, X = vols[0].shape
            disps = [np.zeros((3, Z, Y, X), np.float32)]
            tot_rt, max_vr = 0.0, 0.0
            for t in range(1, 10):
                d, rt, vr = run_pair(net, itks[0], itks[t], sp, iosteps, _to_itk_mask(masks[0], itks[0]), _to_itk_mask(masks[t], itks[t]))
                disps.append(d); tot_rt += rt; max_vr = max(max_vr, vr)
            ref_m = masks[0]
            zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
            roi = extract_costophrenic_roi_mask(ref_m)
            dices, asds, ndv, sdl, mins = [], [], [], [], []
            for t in range(1, 10):
                sc = np.stack([zz + disps[t][0] / sp[0], yy + disps[t][1] / sp[1], xx + disps[t][2] / sp[2]], 0)
                wm = (map_coordinates(masks[t], sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
                dices.append(compute_dice(wm, ref_m))
                asds.append(compute_surface_distances_mm(wm, ref_m, sp, roi_mask=roi)["ASD_mm"])
                rg = compute_regularity_metrics(disps[t], sp, lung_mask=ref_m)
                ndv.append(rg["NDV_pct"]); sdl.append(rg["SDlogJ"]); mins.append(rg["min_detJ"])
            li = ref_m > 0.5
            acc = [float(np.mean(np.linalg.norm(disps[(k + 1) % 10][:, li] - 2.0 * disps[k][:, li] + disps[(k - 1) % 10][:, li], axis=0))) for k in range(10)]
            per_4d[pid] = {"cycle_runtime_s": tot_rt, "peak_vram_GB": max_vr,
                           "MultiPhase_Dice": float(np.mean(dices)), "PeakInsp_ph5_Dice": float(dices[4]),
                           "ROI_ASD_mm": float(np.nanmean(asds)), "Temporal_Accel_mm_ph2": float(np.mean(acc)),
                           "NDV_pct": float(np.mean(ndv)), "SDlogJ": float(np.mean(sdl)), "min_detJ": float(np.min(mins)), **(tre4d(disps, sp, f"{pid}_MP1") if SIX else {})}
            data.setdefault(SEC4, {})[tag] = {"per_patient": per_4d, "summary": summarize(per_4d) if len(per_4d) == 3 else {}}
            save(data)
            log(f"{tag} 4DCT {pid}_MP1: Dice={per_4d[pid]['MultiPhase_Dice']:.4f} ph5={per_4d[pid]['PeakInsp_ph5_Dice']:.4f} Acc={per_4d[pid]['Temporal_Accel_mm_ph2']:.3f} NDV={per_4d[pid]['NDV_pct']:.4f} minJ={per_4d[pid]['min_detJ']:.3f} {tot_rt:.1f}s")
        del net
        torch.cuda.empty_cache()

    if filt in ("all", "") or all(
        len(data["lungct_masked_auto"].get(t, {}).get("per_case", {})) == 3
        and len(data["lungct_masked_GT"].get(t, {}).get("per_case", {})) == 3
        and len(data["cbct"].get(t, {}).get("per_pair", {})) == 6
        and len(data.setdefault(SEC4, {}).get(t, {}).get("per_patient", {})) == 3
        for t, _, _, _ in all_configs
    ):
        data["complete"] = True
    save(data)
    log("[DONE]", str(OUT), "filter=" + filt, "complete=" + str(data.get("complete")))


if __name__ == "__main__":
    main()
