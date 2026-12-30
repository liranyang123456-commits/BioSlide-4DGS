"""Official uniGradICON & multiGradICON zero-shot evaluation on Learn2Reg NLST-val (NLST_0101..0110).

Both foundation models have 0% training / fine-tuning overlap with L2R-NLST-val (verified from
multiGradICON arXiv:2408.00221 tables/datasets.tex). Runs inside /path/to/bioslide_workspace/venv_ug/bin/python.
Evaluates both lung-masked protocols matching our LungCT evaluation:
  - *_masked_auto : fixed GT masksTr + BioSlide Stage-I unsupervised moving lung mask (NO moving GT)
  - *_masked_GT   : fixed GT masksTr + moving GT masksTr (dual-GT*)

Env: UG_FILTER in {all, noIO, IO50}. Checkpoints after every case to:
  /path/to/bioslide_workspace/results_official/unigradicon_nlst_val.json
"""
import json
import os
import sys
import time
from pathlib import Path

import itk
import numpy as np
import torch
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
sys.path.insert(0, "/path/to/bioslide_workspace/src")
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import extract_unsupervised_lung_mask_ct, load_nifti_zyx  # noqa: E402
from unigradicon_eval_remote import _to_itk_mask, load_net, run_pair, summarize  # noqa: E402

NLST_ROOT = Path("/path/to/bioslide_workspace/data/nlst/NLST")
RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)
OUT = RES / "unigradicon_nlst_val.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(data):
    OUT.write_text(json.dumps(data, indent=2))


def summarize_ex(per_case):
    return summarize({k: v for k, v in per_case.items() if k != "NLST_0106"}) if len([k for k in per_case if k != "NLST_0106"]) > 0 else {}


def main():
    data = json.loads(OUT.read_text()) if OUT.exists() else {
        "complete": False,
        "dataset": "Learn2Reg NLST-val (0101..0110, 10 patients, 21,349 keypoints)",
        "leakage_note": "Unseen (0% train / 0% finetune) for both uniGradICON and multiGradICON.",
        "nlst_masked_auto": {},
        "nlst_masked_GT": {},
    }
    all_configs = [
        ("uniGradICON_noIO", "uniGradICON", "lncc", None),
        ("multiGradICON_noIO", "multiGradICON", "lncc2", None),
        ("uniGradICON_IO50", "uniGradICON", "lncc", 50),
        ("multiGradICON_IO50", "multiGradICON", "lncc2", 50),
    ]
    filt = os.environ.get("UG_FILTER", "all").strip()
    if filt == "noIO":
        configs = [c for c in all_configs if c[3] is None]
    elif filt == "IO50":
        configs = [c for c in all_configs if c[3] is not None]
    else:
        configs = all_configs

    for tag, mname, iosim, iosteps in configs:
        need_a = len(data["nlst_masked_auto"].get(tag, {}).get("per_case", {})) < 10
        need_g = len(data["nlst_masked_GT"].get(tag, {}).get("per_case", {})) < 10
        if not (need_a or need_g):
            log(f"skip {tag} (all 10/10 done)")
            continue
        log(f"=== Loading {tag} ({mname}, sim={iosim}, io={iosteps}) ===")
        net = load_net(mname, iosim)

        for sec, use_gt_mov in (("nlst_masked_auto", False), ("nlst_masked_GT", True)):
            per = data[sec].get(tag, {}).get("per_case", {})
            for idx in range(101, 111):
                cid = f"NLST_{idx:04d}"
                if cid in per:
                    continue
                fp = str(NLST_ROOT / "imagesTr" / f"{cid}_0000.nii.gz")
                mp = str(NLST_ROOT / "imagesTr" / f"{cid}_0001.nii.gz")
                fi, mi = itk.imread(fp), itk.imread(mp)
                f_v, sp, _ = load_nifti_zyx(Path(fp))
                m_v, _, _ = load_nifti_zyx(Path(mp))
                f_m, _, _ = load_nifti_zyx(NLST_ROOT / "masksTr" / f"{cid}_0000.nii.gz")
                m_gt, _, _ = load_nifti_zyx(NLST_ROOT / "masksTr" / f"{cid}_0001.nii.gz")
                f_m = (f_m > 0.5).astype(np.float32)
                m_gt = (m_gt > 0.5).astype(np.float32)
                mm_in = m_gt if use_gt_mov else extract_unsupervised_lung_mask_ct(m_v)
                kp_f = np.loadtxt(str(NLST_ROOT / "keypointsTr" / f"{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
                kp_m = np.loadtxt(str(NLST_ROOT / "keypointsTr" / f"{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()

                d, rt, vr = run_pair(net, fi, mi, sp, iosteps, _to_itk_mask(f_m, fi), _to_itk_mask(mm_in, mi))
                Z, Y, X = f_m.shape
                zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
                vz = np.where(f_m > 0)[0]
                sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
                wm = (map_coordinates(m_gt, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
                rs = compute_surface_distances_mm(wm, f_m, sp, roi_mask=extract_costophrenic_roi_mask(f_m))
                rg = compute_regularity_metrics(d, sp, lung_mask=f_m)
                tk = compute_tre_mm(kp_f, kp_m, d, sp)
                r = {
                    "runtime_s": float(rt),
                    "peak_vram_GB": float(vr),
                    "TRE_kp_mm": tk["TRE_mean_mm"],
                    "TRE_kp_median_mm": tk["TRE_median_mm"],
                    "TRE_kp_p90_mm": tk["TRE_p90_mm"],
                    "ValidZ_Dice": float(compute_dice(wm[vz.min():vz.max() + 1], f_m[vz.min():vz.max() + 1])),
                    "ROI_ASD_mm": float(rs["ASD_mm"]),
                    "ROI_HD95_mm": float(rs["HD95_mm"]),
                    **rg,
                }
                per[cid] = r
                data[sec][tag] = {
                    "per_case": per,
                    "summary": summarize(per) if len(per) == 10 else {},
                    "summary_ex0106": summarize_ex(per) if len(per) >= 9 and all(f"NLST_{i:04d}" in per for i in range(101, 111) if i != 106) else {},
                }
                save(data)
                log(f"{tag} [{sec}] {cid}: kp={r['TRE_kp_mm']:.2f} med={r['TRE_kp_median_mm']:.2f} Dice={r['ValidZ_Dice']:.4f} ASD={r['ROI_ASD_mm']:.2f} NDV={rg['NDV_pct']:.4f} SDJ={rg['SDlogJ']:.4f} minJ={rg['min_detJ']:.3f} VRAM={vr:.2f}G {rt:.1f}s")
                torch.cuda.empty_cache()
        del net
        torch.cuda.empty_cache()

    if all(
        len(data["nlst_masked_auto"].get(t, {}).get("per_case", {})) == 10
        and len(data["nlst_masked_GT"].get(t, {}).get("per_case", {})) == 10
        for t, _, _, _ in all_configs
    ):
        data["complete"] = True
    save(data)
    log("[DONE]", str(OUT), "filter=" + filt, "complete=" + str(data.get("complete")))


if __name__ == "__main__":
    main()
